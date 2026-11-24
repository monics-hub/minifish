"""
Device portability checks (CUDA, Apple MPS, CPU) for the four trainers' shared pieces.

  0. decode (uint8/int32 arithmetic) == decode_reference (the original int64 decoder, verified
     against linrock's network) on 1M real records, and its speed
  1. ft_sum: the dense one-hot path (used on MPS) == embedding_bag, values and gradients
  2. device_loader: batches decoded in the prefetch thread (every device except CUDA) == decode()
     of the same raw records, and the loader position (resume state) is the same
  3. on the best available accelerator (MPS on a Mac, CUDA on NVIDIA): forward + backward of
     Bot A, Bot B and Bot D on that device == on the CPU (float tolerance), and one optimizer
     step runs; skipped when only the CPU exists

    python3 tests/test_devices.py [--data <a .bullet.bin>]
"""
import argparse
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(WT, "train"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import devices  # noqa: E402
from data import PAD, SequentialLoader, decode, decode_reference, device_loader, next_batch  # noqa: E402

fails = 0


def check(ok, msg):
    global fails
    print(f"{'PASS' if ok else 'FAIL'}  {msg}")
    fails += not ok


def feats(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = torch.randint(0, 768, (n, 32), generator=g)
    k = torch.randint(1, 33, (n,), generator=g)
    return f.masked_fill(torch.arange(32) >= k.unsqueeze(1), PAD)


def models():
    out = []
    from model import BotA
    out.append(("Bot A", lambda: BotA(64, "ternary")))
    sys.path.insert(0, os.path.join(WT, "..", "sparsed_sherry", "train"))
    from sherry_model import BotB
    out.append(("Bot B", lambda: BotB(64, "sherry")))
    sys.path.insert(0, os.path.join(WT, "..", "wide_binary", "train"))
    from botd_model import BotD
    out.append(("Bot D", lambda: BotD(32)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="a plain .bullet.bin (default: the first one under ../training/data or /data)")
    args = ap.parse_args()
    print(f"default device: {devices.default_device()}  (torch {torch.__version__})")

    # 1. ft_sum
    torch.manual_seed(0)
    idx = feats(512)
    table = torch.cat([torch.randn(768, 40), torch.zeros(1, 40)]).requires_grad_(True)
    a = F.embedding_bag(idx, table, mode="sum", padding_idx=PAD)
    ga = torch.autograd.grad((a * a).sum(), table)[0]
    os.environ["NNUE_DENSE_FT"] = "1"
    b = devices.ft_sum(idx, table, PAD)
    gb = torch.autograd.grad((b * b).sum(), table)[0]
    del os.environ["NNUE_DENSE_FT"]
    check(torch.allclose(a, b, atol=1e-5) and torch.allclose(ga[:768], gb[:768], atol=1e-4),
          "ft_sum dense one-hot path == embedding_bag (values and gradients)")

    # 2. loader
    path = args.data
    if not path:
        cands = sorted(glob.glob(os.path.join(WT, "..", "training", "data", "*.bullet.bin"))) + \
            sorted(glob.glob("/data/*.bullet.bin"))
        path = cands[0] if cands else None
    if path:
        import time
        with open(path, "rb") as fh:
            raw = torch.frombuffer(bytearray(fh.read(1 << 25)), dtype=torch.uint8).view(-1, 32)
        same = all(torch.equal(x, y) for i in range(0, raw.shape[0], 65536)
                   for x, y in zip(decode(raw[i:i + 65536]), decode_reference(raw[i:i + 65536])))
        t = time.time()
        for i in range(0, 16 * 16384, 16384):
            decode(raw[i:i + 16384])
        fast = 16 * 16384 / (time.time() - t)
        t = time.time()
        for i in range(0, 16 * 16384, 16384):
            decode_reference(raw[i:i + 16384])
        slow = 16 * 16384 / (time.time() - t)
        check(same, f"decode == decode_reference on {raw.shape[0]:,} records; CPU speed {fast:,.0f} vs "
                    f"{slow:,.0f} positions/s ({torch.get_num_threads()} threads)")
        plain = SequentialLoader([path], 4096)
        host = device_loader([path], 4096, "cpu")
        ok = True
        for _ in range(3):
            ref = decode(plain.next())
            got = next_batch(host, torch.device("cpu"))
            ok &= all(torch.equal(x, y) for x, y in zip(ref, got))
        ok &= plain.state() == host.state()
        plain.close()
        host.close()
        check(ok, f"device_loader (decoding in the prefetch thread) == decode(), same resume position ({os.path.basename(path)})")
    else:
        print("SKIP  no .bullet.bin found for the loader check")

    # 3. accelerator vs CPU
    acc = devices.default_device()
    if acc == "cpu":
        print("SKIP  no GPU here (on the Mac this compares MPS with the CPU)")
    else:
        dev = torch.device(acc)
        fu, ft = feats(256, 1), feats(256, 2)
        for name, make in models():
            torch.manual_seed(3)
            m_cpu = make()
            m_dev = make()
            m_dev.load_state_dict(m_cpu.state_dict())
            m_dev.to(dev)
            y0 = m_cpu(fu, ft)
            y1 = m_dev(fu.to(dev), ft.to(dev))
            (y0 * y0).sum().backward()
            (y1 * y1).sum().backward()
            g0 = m_cpu.ft_weight.grad
            g1 = m_dev.ft_weight.grad.cpu()
            close = torch.allclose(y0, y1.cpu(), atol=1e-4, rtol=1e-3) and \
                torch.allclose(g0, g1, atol=1e-4 * max(1.0, g0.abs().max().item()), rtol=1e-3)
            opt = torch.optim.AdamW(m_dev.parameters(), lr=1e-3)
            opt.step()
            m_dev.clip_weights()
            check(close, f"{name}: forward and backward on {acc} == CPU; optimizer step and clipping run")
    print("device checks passed" if fails == 0 else f"{fails} device check(s) FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
