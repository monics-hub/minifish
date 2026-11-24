"""
Unit tests of the xnor adaptation to linrock's pipeline (CPU, about a minute).

  planes   1. linrock records -> 16 planes == xnorchess encoder.encodePosition of the same
              position (side to move mirrored like encodeTrainingPoint, castling planes
              aside), for positions from random legal games, white and black to move
           2. on real training data: the planes agree with Bot A's decoder (features
              verified against linrock's shipped network), mirroring undone
  network  3. forward_split (value head on the linrock part, policy head on the CCRL part)
              == AlphaZeroNet.forward_raw
           4. with the castling weights zeroed, castling rights no longer change the outputs
           5. value loss = bullet's SigmoidMPE(2.6) on output 2z (v = tanh z)
  training 6. one train_step: binary layers keep sign(W) * alpha weights, shadow weights are
              not optimised, fp_weights move, full-precision weights clipped to +-1.98,
              castling weights stay zero, --detach-policy keeps the policy out of the body
  tools    7. a checkpoint written like the trainer's loads with xnorchess's model_io.load_model,
              packs with export_weights.pack and plays the same moves after unpacking

    xnor/run.sh cpu python3 tests/test_xnor.py [--data /data]
"""
import argparse
import glob
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "train"))
sys.argv += [] if "--config" in sys.argv else []

import train_xnor as tx  # noqa: E402  (sets up xnorchess with configs/xnor_linrock.yml)

import chess  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import encoder  # noqa: E402  (xnorchess)
from model_io import build_model, load_model  # noqa: E402
from planes import decode_planes, encode_record  # noqa: E402
from xnor_cnn import shadow_weights, xnor_layers  # noqa: E402

FENS = [
    chess.STARTING_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "8/PPPk4/8/8/8/8/4Kppp/8 b - - 0 1",
]
fails = 0


def check(ok, msg):
    global fails
    print(f"{'PASS' if ok else 'FAIL'}  {msg}")
    fails += not ok


def random_boards(n, seed=1):
    rnd = random.Random(seed)
    out = []
    while len(out) < n:
        b = chess.Board(rnd.choice(FENS))
        for _ in range(rnd.randint(1, 100)):
            legal = list(b.legal_moves)
            if not legal:
                break
            b.push(rnd.choice(legal))
            out.append(b.copy(stack=False))
    return out[:n]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="/data")
    ap.add_argument("--positions", type=int, default=5000)
    ap.add_argument("--config", default=tx.DEFAULT_CONFIG)
    args = ap.parse_args()
    torch.manual_seed(0)

    # 1. planes vs xnorchess encoder
    boards = random_boards(args.positions)
    raw = torch.tensor(np.frombuffer(b"".join(encode_record(b) for b in boards), np.uint8).reshape(-1, 32))
    planes, score, result = decode_planes(raw)
    ref = np.stack([encoder.encodePosition(b if b.turn else b.mirror()) for b in boards])
    ref[:, 12:16] = 0
    blacks = sum(not b.turn for b in boards)
    check(np.array_equal(planes.numpy(), ref), f"{len(boards):,} positions ({blacks:,} black to move): linrock "
          f"record planes == xnorchess encodePosition (mirrored to the side to move; castling planes 0)")
    check(torch.all(score == 0) and torch.all(result == 0.5), "score / result fields decoded")

    # 2. real data vs Bot A's decoder
    files = sorted(glob.glob(os.path.join(args.data, "**", "*.bullet.bin"), recursive=True))
    if not files:
        print(f"SKIP  no .bullet.bin under {args.data}")
    for path in files:
        with open(path, "rb") as f:
            buf = f.read(100000 * 32)
        x = torch.frombuffer(bytearray(buf), dtype=torch.uint8).view(-1, 32)
        pl, sc, rs = decode_planes(x)
        f_us, _, sc2, rs2 = tx.bota_data.decode(x)
        hm = torch.where(x[:, 27].long() % 8 > 3, 7, 0).unsqueeze(1)
        occ = f_us < 768
        their, pt, s = f_us // 384, (f_us % 384) // 64, (f_us % 64) ^ hm
        enc = torch.tensor([0, 3, 2, 1, 4, 5])
        idx = 2 * enc[pt.clamp(max=5)] + their
        rebuilt = torch.zeros(x.shape[0], 16 * 64 + 1)
        rebuilt.scatter_(1, torch.where(occ, idx * 64 + s, 1024), 1.0)
        ok = torch.equal(rebuilt[:, :1024].view(-1, 16, 8, 8), pl) and torch.equal(sc, sc2) and torch.equal(rs, rs2)
        check(ok, f"{x.shape[0]:,} records of {os.path.basename(path)}: planes, score, result == Bot A's decoder")

    # 3. forward_split
    model = build_model()
    model.eval()
    x = torch.from_numpy(ref[:300])
    with torch.no_grad():
        v_ref, p_ref = model.forward_raw(x)
        v, p = tx.forward_split(model, x, 200)
    check(torch.allclose(v, v_ref[:200], atol=1e-6) and torch.allclose(p, p_ref[200:], atol=1e-5),
          "forward_split (value on the first part, policy on the rest) == forward_raw")

    # 4. castling
    check(isinstance(model.conv, nn.Conv2d), "fp_ends: the first convolution is full precision")
    with torch.no_grad():
        model.conv.weight[:, 12:16].normal_(0, 0.5)
        x2 = x.clone()
        x2[:, 12:16] = 1.0
        changed = not torch.allclose(model.forward_raw(x)[0], model.forward_raw(x2)[0])
        tx.zero_castling(model)
        same = torch.allclose(model.forward_raw(x)[0], model.forward_raw(x2)[0]) and \
            torch.allclose(model.forward_raw(x)[1], model.forward_raw(x2)[1])
    check(changed and same, "castling weights zeroed: castling rights no longer change value or policy")

    # 5. loss
    z = torch.randn(64, 1)
    sc, rs = torch.randn(64) * 300, torch.randint(0, 3, (64,)).float() / 2
    for wdl in (0.0, 0.1):
        bullet = (torch.sigmoid(2 * z.squeeze(1)) - (wdl * rs + (1 - wdl) * torch.sigmoid(sc / 340))).abs().pow(2.6).mean()
        check(torch.allclose(tx.value_loss(torch.tanh(z), sc, rs, wdl), bullet, atol=1e-6),
              f"value loss == bullet SigmoidMPE(2.6) on output 2z (wdl {wdl})")

    # 6. one training step
    model = build_model()
    tx.zero_castling(model)
    opt = tx.make_optimizer(model, 0.01)
    for g in opt.param_groups:
        g["lr"] = 1e-3
    with torch.no_grad():
        model.policyHead.conv.weight[0, 0] = 5.0
    opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    check(not any(id(t) in opt_ids for t in shadow_weights(model)), "shadow (sign x alpha) weights not optimised")
    fp_before = [m.fp_weights.detach().clone() for m in xnor_layers(model)]
    ccrl = (torch.from_numpy(ref[:64]), torch.randint(0, 4608, (64,)), torch.zeros(64, 1))
    v, pl = tx.train_step(model, opt, decode_planes(raw[:256]), ccrl, 0.0, 1.0, torch.device("cpu"))
    moved = all(not torch.equal(a, m.fp_weights) for a, m in zip(fp_before, xnor_layers(model)))
    w = model.residualBlocks[0].conv1.conv.weight
    alpha = w.abs().view(w.shape[0], -1).max(1).values
    binary = torch.allclose(w.abs().view(w.shape[0], -1), alpha.unsqueeze(1).expand(-1, w[0].numel()))
    check(moved and binary and torch.isfinite(v) and torch.isfinite(pl),
          f"train step: losses finite (value {v:.4f}, policy {pl:.3f}), every fp_weights moved, binary layers "
          f"still sign(W) x alpha")
    check(model.policyHead.conv.weight.abs().max() <= tx.WEIGHT_CLIP and
          model.conv.weight[:, 12:16].abs().max() == 0, "full-precision weights clipped to 1.98, castling stays 0")
    model2 = build_model()
    body = [p.detach().clone() for p in model2.residualBlocks.parameters()]
    opt2 = tx.make_optimizer(model2, 0.0)
    for g in opt2.param_groups:
        g["lr"] = 0.0
    model2.zero_grad()
    x3 = torch.cat([decode_planes(raw[:32])[0], ccrl[0][:32]])
    _, logits = tx.forward_split(model2, x3, 32, detach_policy=True)
    torch.nn.functional.cross_entropy(logits, ccrl[1][:32]).backward()
    no_body_grad = all(p.grad is None or p.grad.abs().sum() == 0 for p in model2.residualBlocks.parameters())
    check(no_body_grad and model2.policyHead.conv.weight.grad.abs().sum() > 0,
          "--detach-policy: policy loss trains the policy conv only, no gradient in the body")
    del body

    # 7. xnorchess tools
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ck.pt")
        tx.save(path, {"model": model.state_dict(), "arch": tx.arch(), "opt": opt.state_dict(),
                       "state": {"stage": 2, "sb_done": 0, "loader": {"file_index": 0, "offset": 0}},
                       "rng": torch.get_rng_state(), "ccrl_rng": np.random.default_rng(1).bit_generator.state,
                       "args": {"out": d, "s1_data": ["x"], "init": None}, "validation": {"value_mse": 0.5}})
        loaded = load_model(path)
        same = all(torch.equal(a, b) for a, b in zip(loaded.state_dict().values(), model.state_dict().values()))
        check(same, "trainer checkpoint loads with xnorchess model_io.load_model (weights_only, arch check)")
        sys.argv = [sys.argv[0], "--config", args.config]
        import export_weights as ew   # noqa: E402  (xnorchess; parses --config at import)
        payload, _ = ew.pack(loaded)
        dv, same_move = ew.compare(loaded, ew.unpack_into(loaded, payload))
        check(len(payload) > 0 and same_move > 0.9 and payload[:4] == b"XNC1",
              f"export_weights.pack: {len(payload):,} bytes, packed network same best move on "
              f"{same_move:.0%} of positions (int8 rounding), max value difference {dv:.4f}")
    print("all xnor tests passed" if fails == 0 else f"{fails} xnor test(s) FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
