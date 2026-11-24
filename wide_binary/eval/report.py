#!/usr/bin/env python3
"""
Bot D report: the Hessian diagnostic (spec 0), the split (spec 1-2), every run in
results/runs/ (size, halves still cancelling, last training loss, diagnostics) and the SPRTs
(results/sprt/<run>-vs-{mother,bota,l0}-{nodes,tc}.txt and botd-...-vs-scratch).

    python3 eval/report.py
Standard library only.
"""
import glob
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
WB = os.path.dirname(HERE)
_spec = importlib.util.spec_from_file_location("bota_report", os.path.join(WB, "..", "wide_ternary", "eval", "report.py"))
bota_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bota_report)


def jload(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def last_line(path):
    try:
        lines = [l for l in open(path) if l.strip()]
        return json.loads(lines[-1]) if lines else {}
    except OSError:
        return {}


def f(v, fmt="{:.3f}"):
    return fmt.format(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else "-"


def main():
    out = {}
    h = jload(os.path.join(WB, "results", "hessian.json"))
    if h:
        print(f"Hessian lambda_max ({h['positions']:,} positions, {h['iters']} iterations): float "
              f"{h['float']['lambda_max']:.4g}, ternary {h['ternary']['lambda_max']:.4g} "
              f"(x{h['ratio_ternary_to_float']:.2f}), binary {h['binary']['lambda_max']:.4g} "
              f"(x{h['ratio_binary_to_float']:.2f}); BinaryBERT: binary ~15x float\n")
        out["hessian"] = h
    for split in sorted(glob.glob(os.path.join(WB, "results", "split", "hl*", "split.json"))):
        s = jload(split)
        sw = s.get("split_wtb", {})
        print(f"split {os.path.dirname(split)}: mother HL {s.get('mother_hidden')}, zero fraction "
              f"{f(s.get('zero_fraction'))}, a in [{f(s.get('a_min'))}, {f(s.get('a_max'))}], "
              f"{sw.get('file_bytes', '-')} B file")
        out.setdefault("splits", {})[split] = s
    print(f"\n{'run':28s} {'submission':>10s} {'margin':>7s} {'7z b/w':>7s} {'cancel':>7s} {'loss':>9s} "
          f"{'pos-cancel':>10s} {'S1,S2 corr':>10s}")
    runs = {}
    for run in sorted(glob.glob(os.path.join(WB, "results", "runs", "*"))):
        name = os.path.basename(run)
        size = (jload(os.path.join(run, "size", "size_report.json")).get("nets") or [{}])[0]
        net = jload(os.path.join(run, "final.json"))
        last = last_line(os.path.join(run, "train_log.jsonl"))
        hv = jload(os.path.join(run, "halves.json")).get("finetuned", {})
        runs[name] = dict(size=size, net=net, last=last, halves=hv)
        print(f"{name:28s} {f(size.get('submission_bytes'), '{:,}'):>10s} {f(size.get('margin'), '{:,}'):>7s} "
              f"{f(size.get('bits_per_weight_7z')):>7s} {f(net.get('halves_cancel_frac')):>7s} "
              f"{f(last.get('loss'), '{:.6f}'):>9s} {f(hv.get('positions_cancel_frac')):>10s} "
              f"{f(hv.get('half_correlation_mean')):>10s}")
    out["runs"] = runs
    print("\nSPRTs (Elo of the first engine)")
    sprts = sorted(glob.glob(os.path.join(WB, "results", "sprt", "*.txt")))
    if not sprts:
        print("none yet (./pipeline.sh eval <run>)")
    for path in sprts:
        r = bota_report.parse_fastchess(path)
        name = os.path.basename(path)[:-4]
        out.setdefault("sprt", {})[name] = r
        print(f"{name:44s} {r.get('elo', '-'):>8s} +/- {r.get('elo_err', '-'):<7s} LLR {f(r.get('llr'), '{:.2f}'):>6s} "
              f"{r.get('result', '-'):>12s}  {r.get('games', '-')} games")
    os.makedirs(os.path.join(WB, "results"), exist_ok=True)
    with open(os.path.join(WB, "results", "report.json"), "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
