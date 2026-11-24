"""
xnorchess's xnor_1x24_fp_ends network trained with linrock's data and training recipe.

Purpose: is linrock's solution the strongest because of its architecture (NNUE + alpha-beta)
or because of how it is trained? Here the architecture is exactly your xnor bot (built by
xnorchess/alpha_net.py from the config; binary residual body, int8 first conv, 1x1
full-precision policy conv, played by the C MCTS engine) and the training is linrock's:

  value head  : linrock's data (S1 then S2, ~22 B positions), linrock's loss on the value
                output v = tanh(z), read as a win probability p = (v + 1) / 2 = sigmoid(2z):
                    loss = |p - target|^2.6,  target = wdl * result + (1 - wdl) * sigmoid(score / 340)
                (bullet's SigmoidMPE(2.6) with output 2z), wdl 0 in stage 1, 0 -> 0.1 in stage 2
  policy head : linrock's data has no moves, so the policy is trained as before on the
                CCRL positions of xnorchess (prepared train.bin): cross-entropy on the played
                move, one CCRL batch (default 256) next to every linrock batch (16,384)
  schedule    : linrock's: stage 1 100 superbatches, stage 2 120 superbatches, 6,104 batches
                each; AdamW (0.9, 0.999), weight decay 0.01, peak LR 0.0015 then 0.000125,
                linear decay to 0 in each stage, optimizer state carried into stage 2
  clipping    : like bullet, full-precision conv/linear weights are clipped to +-1.98 after
                every step (binary layers keep XNOR-Net's own [-1, 1] clamp)
  XNOR rule   : unchanged (xnor_cnn.update_gradient after backward; the shadow weights
                sign(W) * alpha are not optimised)

One forward pass per step on the concatenated batch [linrock | CCRL]: the body and its
batch norms see both, the value head only the linrock part, the policy head only the CCRL
part. Loss = value loss + policy_weight * policy cross-entropy. --detach-policy keeps the
policy gradient out of the body (the body is then shaped by linrock's data alone).

Castling: linrock's records have no castling rights (planes 12-15 are always 0), so the
first convolution's weights on those planes are kept at zero; the network ignores castling
at play time too and the C engine needs no change (--keep-castling to disable).

Checkpoints are xnorchess checkpoints ("model" + "arch"), plus the optimizer and data
position for resuming: rerun the same command to continue <out>/latest.pt. Stage ends:
<out>/stage1-final.pt, <out>/stage2-final.pt. A CCRL validation (value MSE vs game result,
policy cross-entropy, move accuracy: the numbers of xnorchess's history.jsonl) runs after
every superbatch.

    python3 train/train_xnor.py --out results/runs/xnor_linrock-seed1 --seed 1 \
        --s1-data "/data/S1/*.bullet.bin*" --s2-data "/data/S2/*.bullet.bin*"
"""
import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
XNOR_DIR = os.path.dirname(HERE)
XNORCHESS = os.path.normpath(os.path.join(XNOR_DIR, "..", "..", "xnorchess"))
BOTA_TRAIN = os.path.normpath(os.path.join(XNOR_DIR, "..", "wide_ternary", "train"))
DEFAULT_CONFIG = os.path.join(XNOR_DIR, "configs", "xnor_linrock.yml")


def _config_from_argv():
    """xnorchess reads its config when `settings` is imported: choose it first."""
    cfg = DEFAULT_CONFIG
    for i, a in enumerate(sys.argv):
        if a == "--config" and i + 1 < len(sys.argv):
            cfg = sys.argv[i + 1]
        elif a.startswith("--config="):
            cfg = a.split("=", 1)[1]
    os.environ["XNORCHESS_CONFIG"] = os.path.abspath(cfg)


_config_from_argv()
sys.path.insert(0, XNORCHESS)
sys.path.append(BOTA_TRAIN)

import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from settings import config  # noqa: E402  (xnorchess)
from model_io import arch, build_model  # noqa: E402
from xnor_cnn import XNORConv2d, XNORLinear, shadow_weights, xnor_layers  # noqa: E402
from CCRLDataset import PreparedPositions  # noqa: E402
from planes import decode_planes  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bota_data = _load("bota_data", os.path.join(BOTA_TRAIN, "data.py"))
bota_train = _load("bota_train", os.path.join(BOTA_TRAIN, "train.py"))
device_loader, next_batch = bota_data.device_loader, bota_data.next_batch
from devices import default_device, synchronize  # noqa: E402  (Bot A's train/ folder)
LINROCK, expand, lr_at, save = bota_train.LINROCK, bota_train.expand, bota_train.lr_at, bota_train.save

EVAL_SCALE = 340.0
LOSS_POW = 2.6
WEIGHT_CLIP = 1.98
CASTLING = slice(12, 16)


# ---- network pieces ------------------------------------------------------------------------
def fp_layers(model):
    """Full-precision conv / linear layers (not the inner layer of a binary one)."""
    inner = {id(m.conv if isinstance(m, XNORConv2d) else m.linear) for m in xnor_layers(model)}
    return [m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear)) and id(m) not in inner]


def zero_castling(model):
    with torch.no_grad():
        model.conv.weight[:, CASTLING] = 0.0


def clip_weights(model):
    with torch.no_grad():
        for m in fp_layers(model):
            m.weight.clamp_(-WEIGHT_CLIP, WEIGHT_CLIP)
            if m.bias is not None:
                m.bias.clamp_(-WEIGHT_CLIP, WEIGHT_CLIP)


def forward_split(model, x, n_value, detach_policy=False):
    """AlphaZeroNet.forward_raw on one batch, with the value head on x[:n_value] only and
    the policy head on x[n_value:] only. Returns (value [n_value, 1], logits [rest, 4608])."""
    if model.signed_input:
        x = x * 2.0 - 1.0
    x = model.relu(model.bn(model.conv(x)))
    for index, block in enumerate(model.residualBlocks):
        x = block(index, x)
    value = model.valueHead(x[:n_value])
    rest = x[n_value:]
    policy = model.policyHead(rest.detach() if detach_policy else rest) if rest.shape[0] else None
    return value, policy


def value_loss(value, score, result, wdl):
    """linrock's loss on v = tanh(z): p = (v + 1) / 2 = sigmoid(2z)."""
    p = (value.squeeze(1) + 1.0) * 0.5
    target = wdl * result + (1.0 - wdl) * torch.sigmoid(score / EVAL_SCALE)
    return (p - target).abs().pow(LOSS_POW).mean()


def make_optimizer(model, weight_decay):
    shadows = {id(t) for t in shadow_weights(model)}
    params = [p for p in model.parameters() if id(p) not in shadows]
    return torch.optim.AdamW(params, lr=1e-3, betas=(0.9, 0.999), weight_decay=weight_decay)


class CCRL:
    """Random batches of xnorchess's prepared CCRL positions (policy targets)."""

    def __init__(self, path, batch, seed):
        self.data = PreparedPositions(path)
        self.batch = batch
        self.rng = np.random.default_rng(seed)

    def next(self):
        pos, policy, value = self.data.batch(self.rng.integers(0, len(self.data), self.batch))
        return pos, policy, value


def train_step(model, opt, lin, ccrl_batch, wdl, policy_weight, dev, detach_policy=False, keep_castling=False):
    """One optimisation step. lin: decoded linrock batch (planes, score, result) on dev (next_batch);
    ccrl_batch: (planes, move, result) or None. Returns (value loss, policy loss or nan)."""
    planes, score, result = lin
    n = planes.shape[0]
    if ccrl_batch is not None:
        x = torch.cat([planes, ccrl_batch[0].to(dev, non_blocking=True)], 0)
        target = ccrl_batch[1].to(dev, non_blocking=True)
    else:
        x = planes
    model.train()
    model.zero_grad(set_to_none=True)                   # also clears the shadow-weight gradients
    value, logits = forward_split(model, x, n, detach_policy)
    vloss = value_loss(value, score, result, wdl)
    loss = vloss
    ploss = torch.full((), float("nan"), device=dev)
    if logits is not None:
        ploss = F.cross_entropy(logits, target)
        loss = loss + policy_weight * ploss
    loss.backward()
    for layer in xnor_layers(model):
        layer.update_gradient()
    opt.step()
    clip_weights(model)
    if not keep_castling:
        zero_castling(model)
    return vloss.detach(), ploss.detach()


@torch.no_grad()
def validate(model, data, n, dev, batch=4096):
    """xnorchess's validation numbers on the first n CCRL test positions."""
    if data is None:
        return None
    model.eval()
    n = min(n, len(data))
    sums = np.zeros(3)
    for start in range(0, n, batch):
        idx = np.arange(start, min(n, start + batch))
        pos, move, res = data.batch(idx)
        value, logits = model.forward_raw(pos.to(dev))
        move, res = move.to(dev), res.to(dev)
        k = len(idx)
        sums += [F.mse_loss(value, res).item() * k, F.cross_entropy(logits, move).item() * k,
                 (logits.argmax(1) == move).float().sum().item()]
    model.train()
    return {k: float(v) for k, v in zip(("value_mse", "policy_ce", "policy_top1"), sums / n)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=DEFAULT_CONFIG, help="xnorchess config (architecture, CCRL data)")
    p.add_argument("--out", required=True)
    p.add_argument("--s1-data", nargs="+", default=[])
    p.add_argument("--s2-data", nargs="+", default=[])
    p.add_argument("--stages", default="1,2")
    p.add_argument("--init", help="start from this checkpoint (weights, and optimizer if present)")
    p.add_argument("--ccrl-train", default=None, help="CCRL policy data (default: <prepared_dir>/train.bin)")
    p.add_argument("--ccrl-test", default=None, help="CCRL validation (default: <prepared_dir>/test.bin)")
    p.add_argument("--ccrl-batch", type=int, default=256, help="CCRL positions per step (0 = no policy)")
    p.add_argument("--policy-weight", type=float, default=1.0)
    p.add_argument("--detach-policy", action="store_true", help="policy gradient does not reach the body")
    p.add_argument("--keep-castling", action="store_true", help="do not zero the castling-plane weights")
    p.add_argument("--val-positions", type=int, default=20000)
    p.add_argument("--lr-mult", type=float, default=1.0, help="peak LR = lr_mult x linrock's")
    p.add_argument("--lr-schedule", default="linear", choices=["linear", "cosine"])
    p.add_argument("--wd", type=float, default=LINROCK["wd"])
    p.add_argument("--s1-sb", type=int, default=LINROCK["s1_sb"])
    p.add_argument("--s2-sb", type=int, default=LINROCK["s2_sb"])
    p.add_argument("--batch-size", type=int, default=LINROCK["batch_size"])
    p.add_argument("--batches-per-sb", type=int, default=LINROCK["batches_per_sb"])
    p.add_argument("--s2-wdl-end", type=float, default=LINROCK["s2_wdl_end"])
    p.add_argument("--save-rate", type=int, default=10)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default=default_device())
    p.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch (0 = default)")
    p.add_argument("--benchmark", type=int, metavar="N", help="time N steps, print hours per run, save nothing")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    latest = os.path.join(args.out, "latest.pt")
    stages = [int(s) for s in args.stages.split(",")]
    data = {1: expand(args.s1_data), 2: expand(args.s2_data)}
    for s in stages:
        if not data[s]:
            raise SystemExit(f"--s{s}-data is required for stage {s}")
    ccrl_train = args.ccrl_train or os.path.join(config["prepared_dir"], "train.bin")
    ccrl_test = args.ccrl_test or os.path.join(config["prepared_dir"], "test.bin")
    if args.ccrl_batch and not os.path.exists(ccrl_train):
        raise SystemExit(f"CCRL policy data {ccrl_train} not found (xnorchess prepare_ccrl.py), "
                         f"or pass --ccrl-batch 0 to train the value head only")

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(args.device)
    model = build_model().to(dev)
    if not isinstance(model.conv, nn.Conv2d) and not args.keep_castling:
        raise SystemExit("the first convolution is binary (full_precision_first_last False): castling planes "
                         "cannot be zeroed; use the fp_ends config or --keep-castling")
    if not args.keep_castling:
        zero_castling(model)
    opt = make_optimizer(model, args.wd)
    ccrl = CCRL(ccrl_train, args.ccrl_batch, args.seed) if args.ccrl_batch else None
    val_data = PreparedPositions(ccrl_test) if os.path.exists(ccrl_test) else None
    state = {"stage": stages[0], "sb_done": 0, "loader": {"file_index": 0, "offset": 0}}

    if os.path.exists(latest):
        ck = torch.load(latest, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        torch.set_rng_state(ck["rng"])
        if ccrl and ck.get("ccrl_rng"):
            ccrl.rng.bit_generator.state = ck["ccrl_rng"]
        print(f"resumed {latest}: stage {state['stage']}, superbatch {state['sb_done']}")
    elif args.init:
        ck = torch.load(args.init, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        print(f"initialised from {args.init}")
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump({**vars(args), "config_file": config["_config_file"], "arch": arch()}, f, indent=2)
    n_params = sum(t.numel() for t in model.parameters()) - sum(t.numel() for t in shadow_weights(model))
    print(f"network: {config['num_blocks']}x{config['num_filters']}, xnor={config['xnor_net']}, "
          f"fp_ends={config.get('full_precision_first_last')}, policy kernel {config['policy_conv_kernel_size']}, "
          f"{n_params:,} trainable values; config {config['_config_file']}")

    def checkpoint(st, val=None):
        return {"model": model.state_dict(), "arch": arch(), "opt": opt.state_dict(), "state": st,
                "rng": torch.get_rng_state(), "ccrl_rng": ccrl.rng.bit_generator.state if ccrl else None,
                "args": vars(args), "validation": val}

    if args.benchmark:
        loader = device_loader(data[stages[0]], args.batch_size, dev, decoder=decode_planes)
        for g in opt.param_groups:
            g["lr"] = 1e-6
        for i in range(args.benchmark + 5):
            if i == 5:
                synchronize(dev)
                t0 = time.time()
            train_step(model, opt, next_batch(loader, dev), ccrl.next() if ccrl else None, 0.0, args.policy_weight, dev,
                       args.detach_policy, args.keep_castling)
        synchronize(dev)
        rate = args.benchmark * args.batch_size / (time.time() - t0)
        total = (args.s1_sb + args.s2_sb) * args.batches_per_sb * args.batch_size
        print(f"{rate:,.0f} linrock positions/s on {dev} (+ {args.ccrl_batch} CCRL positions per step); "
              f"both stages ({total / 1e9:.1f} B positions) ~ {total / rate / 3600:.1f} h per run")
        loader.close()
        return
    log = open(os.path.join(args.out, "train_log.jsonl"), "a")

    for stage in stages:
        if stage < state["stage"]:
            continue
        total = args.s1_sb if stage == 1 else args.s2_sb
        peak = args.lr_mult * (LINROCK["s1_lr"] if stage == 1 else LINROCK["s2_lr"])
        loader = device_loader(data[stage], args.batch_size, dev, decoder=decode_planes, **state["loader"])
        print(f"stage {stage}: {total} superbatches x {args.batches_per_sb} x ({args.batch_size} linrock + "
              f"{args.ccrl_batch} CCRL), peak lr {peak:g} ({args.lr_schedule}), weight decay {args.wd}, "
              f"{len(data[stage])} data file(s)", flush=True)
        for sb in range(state["sb_done"] + 1, total + 1):
            lr = lr_at(sb, total, peak, args.lr_schedule)
            wdl = 0.0 if stage == 1 else args.s2_wdl_end * sb / total
            for g in opt.param_groups:
                g["lr"] = lr
            t0 = time.time()
            vsum = torch.zeros((), device=dev)
            psum = torch.zeros((), device=dev)
            for _ in range(args.batches_per_sb):
                v, pl = train_step(model, opt, next_batch(loader, dev), ccrl.next() if ccrl else None, wdl,
                                   args.policy_weight, dev, args.detach_policy, args.keep_castling)
                vsum += v
                psum += pl
            pos_s = args.batches_per_sb * args.batch_size / (time.time() - t0)
            val = validate(model, val_data, args.val_positions, dev)
            entry = {"stage": stage, "superbatch": sb, "value_loss": vsum.item() / args.batches_per_sb,
                     "policy_ce": psum.item() / args.batches_per_sb, "lr": lr, "wdl": wdl,
                     "pos_per_s": round(pos_s), **({f"val_{k}": v for k, v in val.items()} if val else {})}
            log.write(json.dumps(entry) + "\n")
            log.flush()
            print(" ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in entry.items()),
                  flush=True)
            state = {"stage": stage, "sb_done": sb, "loader": loader.state()}
            ck = checkpoint(state, val)
            save(latest, ck)
            if sb % args.save_rate == 0 or sb == total:
                save(os.path.join(args.out, f"stage{stage}-sb{sb}.pt"), ck)
        loader.close()
        state = {"stage": stage + 1, "sb_done": 0, "loader": {"file_index": 0, "offset": 0}}
        ck = checkpoint(state, validate(model, val_data, args.val_positions, dev))
        save(latest, ck)
        save(os.path.join(args.out, f"stage{stage}-final.pt"), ck)
        print(f"stage {stage} done: {args.out}/stage{stage}-final.pt", flush=True)
    log.close()


if __name__ == "__main__":
    main()
