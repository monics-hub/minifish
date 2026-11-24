"""
Bot D binary fine-tuning (spec item 3), and the from-scratch control (spec item 7).

    from the split (Bot D):
      python3 train/train_botd.py --init results/split/<name>/split.pt --out results/runs/botd-hl288-seed1 \
          --data "/data/S2/*.bullet.bin*"
    control, binary from scratch with the same recipe:
      python3 train/train_botd.py --scratch --mother-hidden 144 --out results/runs/scratch-hl288-seed1 \
          --data "/data/S2/*.bullet.bin*"

Recipe (defaults):
  data      linrock's stage-2 data (lc0 T77/T79), read sequentially like bullet
  budget    24 superbatches x 6,104 batches x 16,384 positions = 20% of linrock's 120-superbatch stage 2
  loss      linrock's: |sigmoid(out) - target|^2.6, target = wdl * result + (1 - wdl) * sigmoid(score / 340),
            score + WDL with wdl = 0.1 (linrock's final stage-2 value)
  LR        1/4 of linrock's stage-2 peak = 0.00003125, linear decay to 0 over the run, AdamW (0.9, 0.999)
  decay     0 (the latent binary weights are clamped instead; --wd to change)
  quantizer sign(W - alpha_r), g_r = mean |W - alpha_r| with gradient (Bi-Real), clipped STE (|W| <= 1),
            latent weights clamped to [-1, 1] after every step (BinaryConnect); output layer as linrock's
            (clipped to +-1.98, int8 at export)
Resumable: rerun the same command to continue <out>/latest.pt. Writes <out>/final.pt and a
log line per superbatch (loss, halves still cancelling, scales, latent weights at the clamp,
sign flips since the previous superbatch).
"""
import argparse
import importlib.util
import json
import os
import random
import time

import numpy as np
import torch

from botd_model import BOTA_TRAIN, BotD, loss_fn
from data import device_loader, next_batch  # noqa: E402  (Bot A)
from devices import default_device, synchronize  # noqa: E402

_spec = importlib.util.spec_from_file_location("bota_train", os.path.join(BOTA_TRAIN, "train.py"))
bota_train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bota_train)
LINROCK, expand, lr_at, save = bota_train.LINROCK, bota_train.expand, bota_train.lr_at, bota_train.save


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--data", nargs="+", required=True, help="stage-2 data files (globs)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--init", help="Bot D checkpoint to start from (split.pt from train/split.py)")
    src.add_argument("--scratch", action="store_true", help="random binary network (control)")
    p.add_argument("--mother-hidden", type=int, default=144, help="--scratch: neurons (binary width = 2x)")
    p.add_argument("--center", default="learned", choices=["learned", "mean", "none"], help="--scratch only")
    p.add_argument("--activation", default="screlu", choices=["screlu", "crelu"], help="--scratch only")
    p.add_argument("--sb", type=int, default=24, help="superbatches (24 = 20%% of linrock's stage 2)")
    p.add_argument("--batch-size", type=int, default=LINROCK["batch_size"])
    p.add_argument("--batches-per-sb", type=int, default=LINROCK["batches_per_sb"])
    p.add_argument("--lr", type=float, default=LINROCK["s2_lr"] / 4)
    p.add_argument("--lr-schedule", default="linear", choices=["linear", "cosine"])
    p.add_argument("--wdl", type=float, default=LINROCK["s2_wdl_end"])
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--save-rate", type=int, default=4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default=default_device())
    p.add_argument("--benchmark", type=int, metavar="N", help="time N batches, print hours, save nothing")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    latest = os.path.join(args.out, "latest.pt")
    files = expand(args.data)
    if not files:
        raise SystemExit("no data files")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(args.device)

    if args.init:
        ck0 = torch.load(args.init, map_location="cpu", weights_only=False)
        a0 = ck0["args"]
        model = BotD(a0["mother_hidden"], a0["activation"], a0["center"], a0.get("clipped_ste", True))
        model.load_state_dict(ck0["model"])
        model_args = dict(a0)
    else:
        model = BotD(args.mother_hidden, args.activation, args.center)
        model_args = {"mother_hidden": args.mother_hidden, "activation": args.activation, "center": args.center,
                      "clipped_ste": True, "mother": None}
    model.to(dev)
    model.clip_weights()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.wd)
    state = {"sb_done": 0, "loader": {"file_index": 0, "offset": 0}}
    if os.path.exists(latest):
        ck = torch.load(latest, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        torch.set_rng_state(ck["rng"])
        print(f"resumed {latest}: superbatch {state['sb_done']}")
    run_args = {**model_args, "train": vars(args)}
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(run_args, f, indent=2)
    print(f"Bot D: binary width {model.width} (mother {model.mother_hidden}), center {model.center_mode}, "
          f"start {'split ' + args.init if args.init else 'random (control)'}", flush=True)

    if args.benchmark:
        loader = device_loader(files, args.batch_size, dev)
        for g in opt.param_groups:
            g["lr"] = 1e-9
        for i in range(args.benchmark + 5):
            if i == 5:
                synchronize(dev)
                t0 = time.time()
            f_us, f_them, score, result = next_batch(loader, dev)
            loss = loss_fn(model(f_us, f_them), score, result, args.wdl)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        synchronize(dev)
        rate = args.benchmark * args.batch_size / (time.time() - t0)
        total = args.sb * args.batches_per_sb * args.batch_size
        print(f"{rate:,.0f} positions/s on {dev}; {args.sb} superbatches ({total / 1e9:.1f} B positions) "
              f"~ {total / rate / 3600:.1f} h")
        loader.close()
        return

    def ck_of(st):
        return {"model": model.state_dict(), "opt": opt.state_dict(), "state": st, "rng": torch.get_rng_state(),
                "args": model_args, "train_args": vars(args)}

    log = open(os.path.join(args.out, "train_log.jsonl"), "a")
    loader = device_loader(files, args.batch_size, dev, **state["loader"])
    prev_signs = model.binary_parts()[0].detach().clone()
    print(f"{args.sb} superbatches x {args.batches_per_sb} x {args.batch_size}, lr {args.lr:g} -> 0 "
          f"({args.lr_schedule}), wdl {args.wdl}, weight decay {args.wd}, {len(files)} data file(s)", flush=True)
    for sb in range(state["sb_done"] + 1, args.sb + 1):
        lr = lr_at(sb, args.sb, args.lr, args.lr_schedule)
        for g in opt.param_groups:
            g["lr"] = lr
        t0 = time.time()
        run_loss = torch.zeros((), device=dev)
        for _ in range(args.batches_per_sb):
            f_us, f_them, score, result = next_batch(loader, dev)
            loss = loss_fn(model(f_us, f_them), score, result, args.wdl)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            model.clip_weights()
            run_loss += loss.detach()
        signs = model.binary_parts()[0].detach()
        flips = (signs != prev_signs)[:, model.valid].float().mean().item()
        prev_signs = signs.clone()
        entry = {"superbatch": sb, "loss": run_loss.item() / args.batches_per_sb, "lr": lr,
                 "pos_per_s": round(args.batches_per_sb * args.batch_size / (time.time() - t0)),
                 "sign_flips": flips, **model.stats()}
        log.write(json.dumps(entry) + "\n")
        log.flush()
        print(" ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in entry.items()), flush=True)
        state = {"sb_done": sb, "loader": loader.state()}
        save(latest, ck_of(state))
        if sb % args.save_rate == 0:
            save(os.path.join(args.out, f"sb{sb}.pt"), ck_of(state))
    loader.close()
    save(os.path.join(args.out, "final.pt"), ck_of(state))
    print(f"done: {args.out}/final.pt", flush=True)
    log.close()


if __name__ == "__main__":
    main()
