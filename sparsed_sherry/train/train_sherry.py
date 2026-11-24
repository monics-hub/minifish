"""
Two-stage training of Bot B on a GPU: linrock's bullet schedule, data and loss
(as Bot A's trainer, wide_ternary/train/train.py) with the Bot B network
(sherry_model.py: 736 inputs, 3:4 ternary feature transformer, Arenas).

  stage 1: S1 data, 100 superbatches, wdl 0, peak LR = lr_mult x 0.0015, weight decay 0.01
  stage 2: S2 data, 120 superbatches, resumed from stage 1 (weights and optimizer state),
           wdl 0 -> 0.1, peak LR = lr_mult x 0.000125, weight decay 0.01
  superbatch = 6104 batches of 16384 positions; LR decays linearly to 0 in each stage.
  Defaults = linrock's schedule (lr_mult 1, weight decay in both stages), because Bot B
  is built on the Level-0 reproduction. Bot A's QAT settings: --lr-mult 2.5 --wd-s2 0.

Arenas (spec item 4), updated every batch:
  stage 1: lambda = lambda_s1 * 0.5 * (1 + cos(pi * t / N)),  1.0 -> 0
  stage 2: restarts at lambda_s2 = 0.3 -> 0
  (t = batch number in the stage, 1..N; lambda is exactly 0 on the last batch of each stage,
  so both stage checkpoints are pure 3:4 networks). --lambda-s1 0 --lambda-s2 0 = ablation (a).
  --lambda-schedule linear for a linear decay.

Fake quantization from step 0. At the end of each stage the latent-weight histogram and the
weight-trapping indicators are written to <out>/stage<N>-hist.json (spec item 8).
Resumable like Bot A: rerun the same command and it continues from <out>/latest.pt.

    python3 train/train_sherry.py --out results/runs/B-hl240-seed1 --hidden 240 --seed 1 \
        --s1-data "/data/S1/*.bullet.bin*" --s2-data "/data/S2/*.bullet.bin*"
"""
import argparse
import importlib.util
import json
import math
import os
import random
import time

import numpy as np
import torch

from sherry_model import BOTA_TRAIN, BotB, ascii_histogram, latent_histogram, loss_fn

from data import device_loader, next_batch  # noqa: E402  (Bot A's loader and decoder)
from devices import default_device, synchronize  # noqa: E402

_spec = importlib.util.spec_from_file_location("bota_train", os.path.join(BOTA_TRAIN, "train.py"))
bota_train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bota_train)
LINROCK, expand, lr_at, save = bota_train.LINROCK, bota_train.expand, bota_train.lr_at, bota_train.save


def lambda_at(t, n, start, schedule):
    """Arenas coefficient on batch t (1..n) of a stage: start -> 0 at t = n."""
    frac = t / n
    if schedule == "linear":
        return start * (1.0 - frac)
    return start * 0.5 * (1.0 + math.cos(math.pi * frac))


def write_hist(model, out, stage):
    h = latent_histogram(model)
    with open(os.path.join(out, f"stage{stage}-hist.json"), "w") as f:
        json.dump(h, f)
    print(f"latent weights W/gamma after stage {stage}: bimodality u {h['bc_u']:.3f}, |u| {h['bc_abs_u']:.3f} "
          f"(5/9 = 0.556 suggests two modes, 1 = two values), within 5% of +-gamma {h['near_gamma']:.3f}")
    print(ascii_histogram(h), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--s1-data", nargs="+", default=[])
    p.add_argument("--s2-data", nargs="+", default=[])
    p.add_argument("--stages", default="1,2", help="1,2 (default), 1 or 2")
    p.add_argument("--init", help="start from this checkpoint (e.g. stage 2 from another run's stage 1)")
    p.add_argument("--hidden", type=int, default=320)
    p.add_argument("--quant", default="sherry", choices=["sherry", "atmost3", "none"],
                   help="sherry = Bot B (exact 3:4), atmost3 = ablation B', none = float control")
    p.add_argument("--activation", default="screlu", choices=["screlu", "crelu"])
    p.add_argument("--ste", default="identity", choices=["identity", "scaled"],
                   help="identity = dual STE of the spec; scaled = Bot A's estimator")
    p.add_argument("--delta-factor", type=float, default=0.75, help="B' TWN threshold factor")
    p.add_argument("--lambda-s1", type=float, default=1.0, help="Arenas lambda at the start of stage 1")
    p.add_argument("--lambda-s2", type=float, default=0.3, help="Arenas lambda at the start of stage 2")
    p.add_argument("--lambda-schedule", default="cosine", choices=["cosine", "linear"])
    p.add_argument("--lr-mult", type=float, default=1.0, help="peak LR = lr_mult x linrock's")
    p.add_argument("--lr-schedule", default="linear", choices=["linear", "cosine"])
    p.add_argument("--wd-s1", type=float, default=LINROCK["wd"])
    p.add_argument("--wd-s2", type=float, default=LINROCK["wd"])
    p.add_argument("--s1-sb", type=int, default=LINROCK["s1_sb"])
    p.add_argument("--s2-sb", type=int, default=LINROCK["s2_sb"])
    p.add_argument("--batch-size", type=int, default=LINROCK["batch_size"])
    p.add_argument("--batches-per-sb", type=int, default=LINROCK["batches_per_sb"])
    p.add_argument("--s2-wdl-end", type=float, default=LINROCK["s2_wdl_end"])
    p.add_argument("--save-rate", type=int, default=10, help="keep a checkpoint every N superbatches")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default=default_device())
    p.add_argument("--compile", action="store_true", help="torch.compile the model (faster on GPU)")
    p.add_argument("--benchmark", type=int, metavar="N",
                   help="time N batches of stage-1 data, print the projected training time, save nothing")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    latest = os.path.join(args.out, "latest.pt")
    stages = [int(s) for s in args.stages.split(",")]
    data = {1: expand(args.s1_data), 2: expand(args.s2_data)}
    for s in stages:
        if not data[s]:
            raise SystemExit(f"--s{s}-data is required for stage {s}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(args.device)
    model = BotB(args.hidden, args.quant, args.activation, args.ste, args.delta_factor).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=args.wd_s1)
    state = {"stage": stages[0], "sb_done": 0, "loader": {"file_index": 0, "offset": 0}}

    if os.path.exists(latest):
        ck = torch.load(latest, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        torch.set_rng_state(ck["rng"])
        print(f"resumed {latest}: stage {state['stage']}, superbatch {state['sb_done']}")
    elif args.init:
        ck = torch.load(args.init, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        print(f"initialised from {args.init}")
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    step_model = torch.compile(model) if args.compile else model
    if args.benchmark:
        loader = device_loader(data[stages[0]], args.batch_size, dev)
        model.set_lambda(0.5)
        for g in opt.param_groups:
            g["lr"] = 1e-6
        for i in range(args.benchmark + 5):
            if i == 5:
                synchronize(dev)
                t0 = time.time()
            f_us, f_them, score, result = next_batch(loader, dev)
            loss = loss_fn(step_model(f_us, f_them), score, result, 0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        synchronize(dev)
        rate = args.benchmark * args.batch_size / (time.time() - t0)
        total = (args.s1_sb + args.s2_sb) * args.batches_per_sb * args.batch_size
        print(f"{rate:,.0f} positions/s on {dev} (HL {args.hidden}, {args.quant}); "
              f"both stages ({total / 1e9:.1f} B positions) ~ {total / rate / 3600:.1f} h per run")
        loader.close()
        return
    log = open(os.path.join(args.out, "train_log.jsonl"), "a")

    for stage in stages:
        if stage < state["stage"]:
            continue
        total = args.s1_sb if stage == 1 else args.s2_sb
        peak = args.lr_mult * (LINROCK["s1_lr"] if stage == 1 else LINROCK["s2_lr"])
        wd = args.wd_s1 if stage == 1 else args.wd_s2
        lam0 = args.lambda_s1 if stage == 1 else args.lambda_s2
        n_steps = total * args.batches_per_sb
        for g in opt.param_groups:
            g["weight_decay"] = wd
        loader = device_loader(data[stage], args.batch_size, dev, **state["loader"])
        print(f"stage {stage}: {total} superbatches x {args.batches_per_sb} x {args.batch_size}, "
              f"peak lr {peak:g} ({args.lr_schedule}), weight decay {wd}, Arenas lambda {lam0:g} -> 0 "
              f"({args.lambda_schedule}), {len(data[stage])} data file(s)", flush=True)
        for sb in range(state["sb_done"] + 1, total + 1):
            lr = lr_at(sb, total, peak, args.lr_schedule)
            wdl = 0.0 if stage == 1 else args.s2_wdl_end * sb / total
            for g in opt.param_groups:
                g["lr"] = lr
            t0 = time.time()
            run_loss = torch.zeros((), device=dev)
            for b in range(args.batches_per_sb):
                lam = lambda_at((sb - 1) * args.batches_per_sb + b + 1, n_steps, lam0, args.lambda_schedule)
                model.set_lambda(lam)
                f_us, f_them, score, result = next_batch(loader, dev)
                loss = loss_fn(step_model(f_us, f_them), score, result, wdl)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                model.clip_weights()
                run_loss += loss.detach()
            pos_s = args.batches_per_sb * args.batch_size / (time.time() - t0)
            entry = {"stage": stage, "superbatch": sb, "loss": run_loss.item() / args.batches_per_sb,
                     "lr": lr, "wdl": wdl, "lambda": lam, "pos_per_s": round(pos_s), **model.quant_stats()}
            log.write(json.dumps(entry) + "\n")
            log.flush()
            print(" ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in entry.items()),
                  flush=True)
            state = {"stage": stage, "sb_done": sb, "loader": loader.state()}
            ck = {"model": model.state_dict(), "opt": opt.state_dict(), "state": state,
                  "rng": torch.get_rng_state(), "args": vars(args)}
            save(latest, ck)
            if sb % args.save_rate == 0 or sb == total:
                save(os.path.join(args.out, f"stage{stage}-sb{sb}.pt"), ck)
        loader.close()
        model.set_lambda(0.0)
        if args.quant != "none":
            write_hist(model, args.out, stage)
        state = {"stage": stage + 1, "sb_done": 0, "loader": {"file_index": 0, "offset": 0}}
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "state": state,
              "rng": torch.get_rng_state(), "args": vars(args)}
        save(latest, ck)
        save(os.path.join(args.out, f"stage{stage}-final.pt"), ck)
        print(f"stage {stage} done: {args.out}/stage{stage}-final.pt", flush=True)
    log.close()


if __name__ == "__main__":
    main()
