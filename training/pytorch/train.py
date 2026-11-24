"""Scaled-down CPU replica of linrock's two-stage bullet training.

Faithful to training/HL64-q96-q144-hm--S2-...rs in architecture, loss,
schedules and data format -- scaled down in data volume and superbatch count
(full scale: S1 100 SB + S2 120 SB of 100M positions each, GPU-weeks).

Examples (inside the minifish-train container):
  # stage 1 style (pure score), tiny smoke run:
  python3 train.py --data /data/s1-sample.bullet.bin --superbatches 2 \
      --positions-per-sb 1000000 --lr 0.0015 --wdl-start 0 --wdl-end 0 \
      --out checkpoints/s1-smoke

  # stage 2 style (resume, wdl 0->0.1, low lr):
  python3 train.py --data /data/s2-sample.bullet.bin --superbatches 2 \
      --positions-per-sb 1000000 --lr 0.000125 --wdl-start 0 --wdl-end 0.1 \
      --resume checkpoints/s1-smoke/final.pt --out checkpoints/s2-smoke

Then: python3 export.py checkpoints/s2-smoke/final.pt out.nnue
"""
import argparse
import os
import time

import numpy as np
import torch

from bulletdata import BulletData
from model import NNUE, loss_fn


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True, help=".bullet.bin file(s)")
    p.add_argument("--out", required=True, help="checkpoint output directory")
    p.add_argument("--resume", default=None, help="checkpoint to resume from")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=16384)
    p.add_argument("--superbatches", type=int, default=10)
    p.add_argument("--positions-per-sb", type=int, default=100_000_000,
                   help="bullet uses 6104*16384 ~= 100M; lower for smoke runs")
    p.add_argument("--lr", type=float, default=0.0015)
    p.add_argument("--final-lr", type=float, default=0.0)
    p.add_argument("--wdl-start", type=float, default=0.0)
    p.add_argument("--wdl-end", type=float, default=0.0)
    p.add_argument("--save-rate", type=int, default=10)
    p.add_argument("--threads", type=int, default=os.cpu_count())
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    datasets = [BulletData(f) for f in args.data]
    sizes = np.array([len(d) for d in datasets])
    total = sizes.sum()
    print(f"data: {total:,} positions in {len(datasets)} file(s)")

    model = NNUE(hidden=args.hidden)
    if args.resume:
        state = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(state["model"] if "model" in state else state)
        print(f"resumed from {args.resume}")

    # bullet: AdamW decay 0.01, betas (0.9, 0.999), weight clip +/-1.98
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01,
                            betas=(0.9, 0.999))

    batches_per_sb = max(1, args.positions_per_sb // args.batch_size)
    total_sb = args.superbatches
    for sb in range(1, total_sb + 1):
        # linear LR decay / linear WDL ramp across superbatches (as in config)
        frac = sb / total_sb
        lr = args.lr + (args.final_lr - args.lr) * frac
        wdl = args.wdl_start + (args.wdl_end - args.wdl_start) * frac
        for g in opt.param_groups:
            g["lr"] = lr

        t0 = time.time()
        running = 0.0
        for b in range(batches_per_sb):
            d = rng.integers(len(datasets)) if len(datasets) > 1 else 0
            idx = rng.integers(0, sizes[d], size=args.batch_size)
            stm, nstm, score, result = datasets[d].batch(idx)

            pred = model(stm, nstm)
            loss = loss_fn(pred, score, result, wdl)
            opt.zero_grad()
            loss.backward()
            opt.step()
            model.clip_weights()
            running += loss.item()

        pos_s = batches_per_sb * args.batch_size / (time.time() - t0)
        print(f"superbatch {sb}/{total_sb}  loss {running / batches_per_sb:.5f}  "
              f"lr {lr:.6f}  wdl {wdl:.3f}  {pos_s:,.0f} pos/s", flush=True)

        if sb % args.save_rate == 0 or sb == total_sb:
            path = os.path.join(args.out, f"sb{sb}.pt")
            torch.save({"model": model.state_dict(), "superbatch": sb}, path)

    final = os.path.join(args.out, "final.pt")
    torch.save({"model": model.state_dict(), "superbatch": total_sb}, final)
    print(f"saved {final}")


if __name__ == "__main__":
    main()
