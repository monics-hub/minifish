"""
Two-stage training of Bot A on a GPU, following linrock's bullet schedule
(training/HL64-q96-q144-...rs) with the Bot A changes of the spec:

  stage 1: S1 data (Stockfish 5k-node scores), 100 superbatches, score only (wdl 0),
           peak LR = lr_mult x 0.0015, AdamW weight decay 0.01
  stage 2: S2 data (lc0 T77/T79), 120 superbatches, resumed from stage 1 (weights
           AND optimizer state, as bullet's load_from_checkpoint), wdl 0 -> 0.1,
           peak LR = lr_mult x 0.000125, weight decay 0 (spec: decay only in stage 1)
  superbatch = 6104 batches of 16384 positions (~100M positions)
  LR decays linearly to 0 within each stage (--lr-schedule cosine for cosine)

Fake quantization is active from step 0. `--quant none --lr-mult 1 --wd-s2 0.01
--hidden 64` reproduces linrock's float recipe in this trainer (Level-0 control).

Resumable: everything (weights, Adam state, stage, superbatch, data position, RNG)
is saved to <out>/latest.pt every superbatch; rerunning the same command
continues from there. Exports run at the end of each stage (export.py).

    python3 train.py --out runs/hl256-s1 --seed 1 --hidden 256 \
        --s1-data /data/S1/*.bullet.bin --s2-data /data/S2/*.bullet.bin
"""
import argparse
import glob
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import torch

from data import device_loader, next_batch
from devices import default_device, synchronize
from health import EXIT_STOP, HealthMonitor
from model import FT_CLIP, BotA, loss_fn

LINROCK = dict(s1_lr=0.0015, s2_lr=0.000125, s1_sb=100, s2_sb=120, batch_size=16384, batches_per_sb=6104,
               wd=0.01, s2_wdl_end=0.1)


def natural_key(path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", path)]


def expand(paths):
    """Glob patterns -> files in natural order (iter-2 before iter-10, as linrock's config
    lists them). When both x.bullet.bin and x.bullet.bin.zst exist, the plain file is used."""
    out = []
    for p in paths:
        out += sorted(glob.glob(p), key=natural_key) if any(c in p for c in "*?[") else [p]
    have = set(out)
    return [f for f in out if not (f.endswith(".zst") and f[:-4] in have)]


def lr_at(sb, total, peak, schedule):
    """LR during superbatch sb (1-based) of a stage: decays to 0 at the end of the stage."""
    frac = (sb - 1) / total            # 0 at the first superbatch, reaches 1 when the stage ends
    if schedule == "cosine":
        return peak * 0.5 * (1 + math.cos(math.pi * frac))
    return peak * (1 - frac)


def save(path, obj):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--s1-data", nargs="+", default=[])
    p.add_argument("--s2-data", nargs="+", default=[])
    p.add_argument("--stages", default="1,2", help="1,2 (default), 1 or 2")
    p.add_argument("--init", help="start stage 2 from this stage-1 checkpoint (other run)")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--quant", default="ternary", choices=["ternary", "none"])
    p.add_argument("--activation", default="screlu", choices=["screlu", "crelu"])
    p.add_argument("--delta-factor", type=float, default=0.75)
    p.add_argument("--export-aware", action="store_true",
                   help="also train with the export roundings of beta_i and T_i (straight-through)")
    p.add_argument("--ft-clip", type=float, default=FT_CLIP,
                   help="clip the latent ternary weights to +-this after every step (gamma <= ft_clip); "
                        "0 = no clip (the collapsed HL320 run)")
    p.add_argument("--lr-mult", type=float, default=2.5, help="peak LR = lr_mult x linrock's (spec: 2-3)")
    p.add_argument("--lr-schedule", default="linear", choices=["linear", "cosine"])
    p.add_argument("--wd-s1", type=float, default=LINROCK["wd"])
    p.add_argument("--wd-s2", type=float, default=0.0)
    p.add_argument("--s1-sb", type=int, default=LINROCK["s1_sb"])
    p.add_argument("--s2-sb", type=int, default=LINROCK["s2_sb"])
    p.add_argument("--batch-size", type=int, default=LINROCK["batch_size"])
    p.add_argument("--batches-per-sb", type=int, default=LINROCK["batches_per_sb"])
    p.add_argument("--s2-wdl-end", type=float, default=LINROCK["s2_wdl_end"])
    p.add_argument("--stop-after-sb", type=int, default=0, metavar="N",
                   help="pilot: stop after superbatch N of stage 1, with the FULL run's schedule (LR does not "
                        "decay to 0), so the full run can later resume from latest.pt; 0 = train everything")
    p.add_argument("--save-rate", type=int, default=10, help="keep a checkpoint every N superbatches")
    p.add_argument("--health", default="on", choices=["on", "off"],
                   help="health monitor after every superbatch (health.py): STOP.md + exit 42 on a training bug")
    p.add_argument("--health-val", type=int, default=65536, help="validation positions of the health monitor")
    p.add_argument("--health-rules", help="JSON file overriding health.DEFAULT_RULES entries")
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
    torch.backends.cuda.matmul.allow_tf32 = False      # keep fp32 everywhere (export fidelity)
    dev = torch.device(args.device)
    model = BotA(args.hidden, args.quant, args.activation, args.delta_factor, args.export_aware,
                 args.ft_clip).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=args.wd_s1)
    state = {"stage": stages[0], "sb_done": 0, "loader": {"file_index": 0, "offset": 0}}

    if os.path.exists(latest):
        ck = torch.load(latest, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        torch.set_rng_state(ck["rng"].cpu())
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
        for g in opt.param_groups:
            g["lr"] = 1e-6
        for i in range(args.benchmark + 5):
            if i == 5:                                   # after warm-up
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
    monitor = None
    if args.health == "on" and args.quant == "ternary":
        monitor = HealthMonitor(args.out, model, args, dev, args.health_val, args.health_rules)

    def stop(loader):
        loader.close()
        log.close()
        print(f"STOPPED by the health monitor: see {args.out}/STOP.md", flush=True)
        sys.exit(EXIT_STOP)

    for stage in stages:
        if stage < state["stage"]:
            continue
        total = args.s1_sb if stage == 1 else args.s2_sb
        peak = args.lr_mult * (LINROCK["s1_lr"] if stage == 1 else LINROCK["s2_lr"])
        wd = args.wd_s1 if stage == 1 else args.wd_s2
        for g in opt.param_groups:
            g["weight_decay"] = wd
        loader = device_loader(data[stage], args.batch_size, dev, **state["loader"])
        if monitor and any(lv == "stop" for lv, _ in monitor.set_stage(stage, data[stage])):
            stop(loader)
        print(f"stage {stage}: {total} superbatches x {args.batches_per_sb} x {args.batch_size}, "
              f"peak lr {peak:g} ({args.lr_schedule}), weight decay {wd}, {len(data[stage])} data file(s)",
              flush=True)
        for sb in range(state["sb_done"] + 1, total + 1):
            lr = lr_at(sb, total, peak, args.lr_schedule)
            wdl = 0.0 if stage == 1 else args.s2_wdl_end * sb / total
            for g in opt.param_groups:
                g["lr"] = lr
            t0 = time.time()
            run_loss = torch.zeros((), device=dev)
            grad_norms = {}
            for b in range(args.batches_per_sb):
                f_us, f_them, score, result = next_batch(loader, dev)
                loss = loss_fn(step_model(f_us, f_them), score, result, wdl)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if monitor and b == args.batches_per_sb - 1:       # last batch: gradient norms
                    grad_norms = {f"grad_norm_{n.replace('.', '_')}": q.grad.norm().item()
                                  for n, q in model.named_parameters() if q.grad is not None}
                opt.step()
                model.clip_weights()
                run_loss += loss.detach()
            pos_s = args.batches_per_sb * args.batch_size / (time.time() - t0)
            entry = {"stage": stage, "superbatch": sb, "loss": run_loss.item() / args.batches_per_sb,
                     "lr": lr, "wdl": wdl, "pos_per_s": round(pos_s), **model.quant_stats()}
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
            if monitor:
                nonfinite = any(not math.isfinite(v) for v in grad_norms.values())
                if monitor.after_superbatch(stage, sb, entry["loss"], lr, wdl, entry["pos_per_s"], grad_norms,
                                            nonfinite) == "STOP":
                    stop(loader)
            if args.stop_after_sb and stage == 1 and sb >= args.stop_after_sb and sb < total:
                print(f"pilot: stopped after stage 1 superbatch {sb} (resume with the same command "
                      f"without --stop-after-sb)", flush=True)
                loader.close()
                log.close()
                return
        loader.close()
        state = {"stage": stage + 1, "sb_done": 0, "loader": {"file_index": 0, "offset": 0}}
        ck["state"] = state
        save(latest, ck)
        save(os.path.join(args.out, f"stage{stage}-final.pt"), ck)
        print(f"stage {stage} done: {args.out}/stage{stage}-final.pt", flush=True)
    log.close()


if __name__ == "__main__":
    main()
