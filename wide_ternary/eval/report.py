#!/usr/bin/env python3
"""
Spec item 8 report: for every seed of Bot A at width HL, and for the best seed and
the mean over seeds,
    SPRT vs Level 0 at fixed nodes ([0, 5]) and at 10 s + 0.1 s ([-5, 0]): result, Elo, games
    zero fraction z, bits/weight achieved by 7z inside the submission vs entropy H(z),
    submission size and margin.

    python3 eval/report.py <HL> [--seeds 1 2 3]

Reads results/runs/hl<HL>-seed<s>/ (net .json from export.py, size_report.json) and
results/sprt/hl<HL>-seed<s>-{nodes,tc}.txt (eval/sprt.sh output). Standard library only.
"""
import argparse
import json
import os
import re
import statistics

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_fastchess(path):
    """Last Elo / LLR / games / verdict reported in a fastchess log (format tolerant)."""
    if not os.path.exists(path):
        return {}
    text = open(path, errors="replace").read()
    out = {}
    elo = re.findall(r"(?<!n)Elo:\s*(-?[\d.]+|-?inf)\s*\+/-\s*([\d.]+|nan|inf)", text)   # not "nElo:"
    if elo:
        out["elo"], out["elo_err"] = elo[-1]
    # fastchess: "LLR: 2.95 (100.0%) (-2.94, 2.94) [0.00, 5.00]"
    llr = re.findall(r"LLR:\s*(-?[\d.]+)\s*\([^)]*\)\s*\((-?[\d.]+),\s*(-?[\d.]+)\)", text)
    if llr:
        v, lo, hi = (float(x) for x in llr[-1])
        out["llr"] = v
        out["result"] = "H1 accepted" if v >= hi else "H0 accepted" if v <= lo else "running"
    games = re.findall(r"Games:\s*(\d+)", text)
    if games:
        out["games"] = int(games[-1])
    if re.search(r"H1 was accepted", text):              # cutechess-style output
        out["result"] = "H1 accepted"
    elif re.search(r"H0 was accepted", text):
        out["result"] = "H0 accepted"
    return out


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hidden", type=int)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    args = ap.parse_args()

    rows = []
    for s in args.seeds:
        run = os.path.join(WT, "results", "runs", f"hl{args.hidden}-seed{s}")
        net = {}
        for name in ("stage2-final.json",):
            p = os.path.join(run, name)
            if os.path.exists(p):
                net = json.load(open(p))
        size = {}
        p = os.path.join(run, "size", "size_report.json")
        if os.path.exists(p):
            nets = json.load(open(p)).get("nets", [])
            size = nets[0] if nets else {}
        nodes = parse_fastchess(os.path.join(WT, "results", "sprt", f"hl{args.hidden}-seed{s}-nodes.txt"))
        tc = parse_fastchess(os.path.join(WT, "results", "sprt", f"hl{args.hidden}-seed{s}-tc.txt"))
        rows.append(dict(seed=s, z=size.get("zero_fraction", net.get("zero_fraction")),
                         H=size.get("entropy_bits", net.get("entropy_bits_per_weight")),
                         bpw=size.get("bits_per_weight_7z"), submission=size.get("submission_bytes"),
                         margin=size.get("margin"), nodes=nodes, tc=tc))

    def show(v, f="{:.3f}"):
        return f.format(v) if isinstance(v, (int, float)) else "-"

    print(f"Bot A, HL {args.hidden}\n")
    print(f"{'seed':>4} {'z':>6} {'H(z)':>6} {'7z b/w':>7} {'submission':>11} {'margin':>7} | "
          f"{'nodes Elo':>14} {'LLR':>6} {'result':>12} | {'10+0.1 Elo':>14} {'LLR':>6} {'result':>12}")
    for r in rows:
        n, t = r["nodes"], r["tc"]
        print(f"{r['seed']:>4} {show(r['z']):>6} {show(r['H']):>6} {show(r['bpw']):>7} "
              f"{show(r['submission'], '{:,}'):>11} {show(r['margin'], '{:,}'):>7} | "
              f"{(n.get('elo', '-') + ' +/- ' + n.get('elo_err', '-')) if n else '-':>14} "
              f"{show(n.get('llr'), '{:.2f}'):>6} {n.get('result', '-'):>12} | "
              f"{(t.get('elo', '-') + ' +/- ' + t.get('elo_err', '-')) if t else '-':>14} "
              f"{show(t.get('llr'), '{:.2f}'):>6} {t.get('result', '-'):>12}")

    elos = [(r, fnum(r["nodes"].get("elo"))) for r in rows if fnum(r["nodes"].get("elo")) is not None]
    if elos:
        best = max(elos, key=lambda x: x[1])[0]
        print(f"\nbest seed (fixed-nodes Elo): {best['seed']}  nodes {best['nodes'].get('elo')} "
              f"({best['nodes'].get('result', '-')}), 10+0.1 {best['tc'].get('elo', '-')} "
              f"({best['tc'].get('result', '-')})")
    for key, label in (("nodes", "fixed nodes"), ("tc", "10+0.1")):
        vals = [fnum(r[key].get("elo")) for r in rows if fnum(r[key].get("elo")) is not None]
        if vals:
            print(f"mean over {len(vals)} seed(s), {label}: {statistics.mean(vals):+.1f} Elo")
    zs = [r["z"] for r in rows if r["z"] is not None]
    bw = [r["bpw"] for r in rows if r["bpw"] is not None]
    hs = [r["H"] for r in rows if r["H"] is not None]
    if zs:
        print(f"mean z {statistics.mean(zs):.3f}, H(z) {statistics.mean(hs):.3f} bits/weight"
              + (f", 7z {statistics.mean(bw):.3f} bits/weight ({statistics.mean(bw) / statistics.mean(hs):.2f} x entropy)"
                 if bw else ""))
    out = os.path.join(WT, "results", f"report_hl{args.hidden}.json")
    json.dump(rows, open(out, "w"), indent=2)
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
