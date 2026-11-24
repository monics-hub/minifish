#!/usr/bin/env python3
"""
Test (ii) and HL choice (spec item 1): submission sizes, B_net and bits/weight.

    python3 wide_ternary/tests/size_report.py net_hl192.wtn net_hl224.wtn net_hl256.wtn [--out DIR]
    python3 wide_ternary/tests/size_report.py net.wts --engine-src sparsed_sherry/engine --label "Bot B"

Builds (in the minifish-dev-trixie container, clang 19, like src/tar_gz_prep_v2.sh:
minimal profile-build, 7z BCJ2/LZMA inside, zopfli .tar.gz outside):
    linrock's engine with his shipped network, and with an all-zero network
    the Bot A engine (or --engine-src) with an all-zero network of each width, and with each network
and reports
    B_net        = 65,536 - submission(engine with all-zero network)
    net bytes    = submission(with network) - submission(all-zero network): what the
                   network adds inside the 7z payload
    bits/weight  = net bytes * 8 / reachable weights, against the entropy
                   H(z) = h(z) + (1 - z) of a ternary code with zero fraction z
    choice       = the largest HL whose full submission is <= 65,536 bytes
Standard library only (runs on the host).
"""
import argparse
import json
import math
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import ROOT, WT, build  # noqa: E402

LIMIT = 65536
PAWN_SQ = 0x00FFFFFFFFFFFF00          # pawns never on ranks 1/8
KING_AD = 0x0F0F0F0F0F0F0F0F          # our king always on files A-D (king mirroring)


def net_stats(path):
    raw = open(path, "rb").read()
    hl = struct.unpack_from("<H", raw, 4)[0]
    if raw[:4] == b"WTB1":                                    # Bot D: binary, 1 bit per weight
        return hl, 704 * hl, 0.0, 1.0
    if raw[:4] == b"WTS1":                                    # Bot B: 3:4 code, 5 bits per 4 weights
        reachable = (48 * 2 + 64 * 2 * 4 + 32 + 64) * hl      # the 8 never-active king blocks excluded
        return hl, reachable, 0.25, 1.25
    per = 1 if raw[7] == 2 else 2                             # layout 2: one nonzero word per neuron
    words = struct.unpack_from(f"<{per * 6 * 2 * hl}Q", raw, 20 + 6 * hl)
    nonzero = 0
    for idx, w in enumerate(words):
        pt, pov = idx // (2 * per * hl), (idx // (per * hl)) % 2
        mask = PAWN_SQ if pt == 0 else (KING_AD if (pt == 5 and pov == 0) else (1 << 64) - 1)
        nonzero += bin(w & mask).count("1")
    reachable = (48 * 2 + 64 * 2 * 4 + 32 + 64) * hl
    z = 1 - nonzero / reachable
    h = 0.0 if z in (0, 1) else -(z * math.log2(z) + (1 - z) * math.log2(1 - z))
    return hl, reachable, z, h + (1 - z)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nets", nargs="*", help="exported .wtn (Bot A, B'), .wts (Bot B) or .wtb (Bot D) networks")
    ap.add_argument("--engine-src", default=os.path.join(WT, "engine"),
                    help="engine sources for the networks (sparsed_sherry/engine for .wts)")
    ap.add_argument("--label", default="Bot A")
    ap.add_argument("--out", default=os.path.join(WT, "results", "size"))
    ap.add_argument("--zopfli-iter", default="1000", help="linrock used 10000 (slower, a few bytes smaller)")
    args = ap.parse_args()
    env = {"ZOPFLI_ITER": args.zopfli_iter}
    src = os.path.abspath(args.engine_src)

    print("building linrock's submission (shipped network, and all-zero network) ...")
    l_full = build(os.path.join(ROOT, "src"), os.path.join(args.out, "linrock_full"), None, env)
    l_empty = build(os.path.join(ROOT, "src"), os.path.join(args.out, "linrock_empty"), "empty", env)
    report = {"linrock_submission": l_full["submission_bytes"],
              "linrock_engine_only": l_empty["submission_bytes"],
              "linrock_net_bytes": l_full["submission_bytes"] - l_empty["submission_bytes"],
              "B_net_linrock_engine": LIMIT - l_empty["submission_bytes"], "nets": []}

    empties = {}
    for net in args.nets:
        hl, reach, z, H = net_stats(net)
        if hl not in empties:
            print(f"building the {args.label} engine with an all-zero HL{hl} network ...")
            empties[hl] = build(src, os.path.join(args.out, f"empty_hl{hl}"), "empty",
                                {**env, "EMPTY_HL": hl})["submission_bytes"]
        print(f"building the {args.label} submission with {net} ...")
        full = build(src, os.path.join(args.out, os.path.splitext(os.path.basename(net))[0]),
                     net, env)["submission_bytes"]
        net_bytes = full - empties[hl]
        report["nets"].append({"net": net, "hidden": hl, "zero_fraction": z, "entropy_bits": H,
                               "entropy_bytes": H * reach / 8, "net_bytes_in_7z": net_bytes,
                               "bits_per_weight_7z": net_bytes * 8 / reach, "submission_bytes": full,
                               "B_net": LIMIT - empties[hl], "margin": LIMIT - full, "fits": full <= LIMIT})

    print(f"\nlinrock: submission {report['linrock_submission']:,} B, engine alone {report['linrock_engine_only']:,} B,"
          f" network {report['linrock_net_bytes']:,} B in the 7z payload, B_net {report['B_net_linrock_engine']:,} B")
    if report["nets"]:
        print(f"\n{'network':34s} {'HL':>4s} {'z':>6s} {'H(z)':>6s} {'7z b/w':>7s} {'net B':>7s} {'B_net':>7s}"
              f" {'submission':>11s} {'margin':>7s}")
        for n in report["nets"]:
            print(f"{os.path.basename(n['net']):34s} {n['hidden']:4d} {n['zero_fraction']:6.3f} "
                  f"{n['entropy_bits']:6.3f} {n['bits_per_weight_7z']:7.3f} {n['net_bytes_in_7z']:7,d} "
                  f"{n['B_net']:7,d} {n['submission_bytes']:11,d} {n['margin']:7,d}  "
                  f"{'PASS' if n['fits'] else 'FAIL'}")
        fitting = [n for n in report["nets"] if n["fits"]]
        if fitting:
            best = max(fitting, key=lambda n: n["hidden"])
            report["chosen_hidden"] = best["hidden"]
            print(f"\nlargest HL that fits: {best['hidden']} ({os.path.basename(best['net'])})")
        else:
            print("\nno network fits in 64 KiB")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "size_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwritten {os.path.join(args.out, 'size_report.json')}")


if __name__ == "__main__":
    main()
