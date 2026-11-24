#!/usr/bin/env python3
"""
Bot B report (spec items 8 and 9): every trained run in results/runs/<variant>-hl<HL>-seed<s>/,
grouped by variant and width:

    size      submission bytes, margin to 64 KiB, bits/weight inside the 7z payload, zero fraction
    trapping  bimodality of the latent weights u = W/gamma and of |u| (5/9 = 0.556 suggests two
              modes, 1 = collapse onto two values) and the share within 5% of +-gamma, after stage 2
    SPRTs     vs Level 0 and vs Bot A, at 50k nodes ([0, 5]) and 10 s + 0.1 s ([-5, 0]):
              Elo +/- error, LLR, verdict (results/sprt/<run>-vs-{l0,bota}-{nodes,tc}.txt)
and per group the best seed (highest fixed-nodes Elo vs Level 0) and the mean over seeds.

    python3 eval/report.py [--seeds 1 2 3]
Standard library only.
"""
import argparse
import glob
import importlib.util
import json
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
BB = os.path.dirname(HERE)
_spec = importlib.util.spec_from_file_location("bota_report", os.path.join(BB, "..", "wide_ternary", "eval", "report.py"))
bota_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bota_report)
parse_fastchess, fnum = bota_report.parse_fastchess, bota_report.fnum

MATCHES = [("l0", "nodes"), ("l0", "tc"), ("bota", "nodes"), ("bota", "tc")]


def jload(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    args = ap.parse_args()

    groups = {}
    for run in sorted(glob.glob(os.path.join(BB, "results", "runs", "*-hl*-seed*"))):
        m = re.match(r"(.+)-hl(\d+)-seed(\d+)$", os.path.basename(run))
        if not m or int(m.group(3)) not in args.seeds:
            continue
        v, hl, seed = m.group(1), int(m.group(2)), int(m.group(3))
        net = jload(os.path.join(run, "stage2-final.json"))
        size = (jload(os.path.join(run, "size", "size_report.json")).get("nets") or [{}])[0]
        hist = jload(os.path.join(run, "stage2-hist.json"))
        row = {"seed": seed, "z": size.get("zero_fraction", net.get("zero_fraction")),
               "bpw": size.get("bits_per_weight_7z"), "submission": size.get("submission_bytes"),
               "margin": size.get("margin"), "one_zero": net.get("every_block_one_zero"),
               "bc_u": hist.get("bc_u"), "bc_abs_u": hist.get("bc_abs_u"), "near_gamma": hist.get("near_gamma")}
        for base, mode in MATCHES:
            row[f"{base}-{mode}"] = parse_fastchess(
                os.path.join(BB, "results", "sprt", f"{v}-hl{hl}-seed{seed}-vs-{base}-{mode}.txt"))
        groups.setdefault((v, hl), []).append(row)
    if not groups:
        print("no runs in results/runs/ yet")
        return

    def show(x, f="{:.3f}"):
        return f.format(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else "-"

    def match(r):
        if not r:
            return "-"
        return f"{r.get('elo', '-')}+/-{r.get('elo_err', '-')} {r.get('result', '-')}"

    for (v, hl), rows in sorted(groups.items()):
        print(f"\n== {v}, HL {hl} ==")
        print(f"{'seed':>4} {'submission':>10} {'margin':>7} {'7z b/w':>6} {'z':>5} {'1 zero':>6} "
              f"{'BC(u)':>6} {'BC|u|':>6} {'~gam':>5} | " + " | ".join(f"{b} {m:>5}" + " " * 16 for b, m in MATCHES))
        for r in rows:
            print(f"{r['seed']:>4} {show(r['submission'], '{:,}'):>10} {show(r['margin'], '{:,}'):>7} "
                  f"{show(r['bpw']):>6} {show(r['z'], '{:.2f}'):>5} {str(r['one_zero'] if r['one_zero'] is not None else '-'):>6} "
                  f"{show(r['bc_u']):>6} {show(r['bc_abs_u']):>6} {show(r['near_gamma'], '{:.2f}'):>5} | "
                  + " | ".join(f"{match(r[f'{b}-{m}']):>27}" for b, m in MATCHES))
        scored = [r for r in rows if fnum(r["l0-nodes"].get("elo")) is not None]
        if scored:
            best = max(scored, key=lambda r: fnum(r["l0-nodes"]["elo"]))
            print(f"best seed (fixed-nodes Elo vs Level 0): {best['seed']}  "
                  + ", ".join(f"vs {b} {m}: {match(best[f'{b}-{m}'])}" for b, m in MATCHES))
        for b, m in MATCHES:
            vals = [fnum(r[f"{b}-{m}"].get("elo")) for r in rows if fnum(r[f"{b}-{m}"].get("elo")) is not None]
            if vals:
                print(f"mean over {len(vals)} seed(s) vs {b} {m}: {statistics.mean(vals):+.1f} Elo")
        traps = [r["bc_u"] for r in rows if r["bc_u"] is not None]
        if traps and max(traps) > 5 / 9:
            print(f"WARNING: bimodal latent weights (BC(u) up to {max(traps):.3f} > 0.556): possible weight trapping")
    out = os.path.join(BB, "results", "report.json")
    with open(out, "w") as f:
        json.dump({f"{v}-hl{hl}": rows for (v, hl), rows in groups.items()}, f, indent=2)
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
