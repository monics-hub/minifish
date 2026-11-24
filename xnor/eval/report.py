#!/usr/bin/env python3
"""
Report of the xnor-with-linrock's-training experiment:

  matches   every results/matches/<name>-<mode>.txt (fastchess): Elo of the first engine
            +/- error, games
  networks  for each trained run and the CCRL baseline: CCRL validation (value MSE vs game
            result, policy cross-entropy, move accuracy: the numbers of xnorchess's
            history.jsonl), last training losses, submission size

    python3 eval/report.py
Standard library only.
"""
import glob
import importlib.util
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
XD = os.path.dirname(HERE)
_spec = importlib.util.spec_from_file_location("bota_report", os.path.join(XD, "..", "wide_ternary", "eval", "report.py"))
bota_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bota_report)


def last_json_line(path):
    try:
        with open(path) as f:
            lines = [l for l in f if l.strip()]
        return json.loads(lines[-1]) if lines else {}
    except OSError:
        return {}


def submission(dirpath):
    try:
        text = open(os.path.join(dirpath, "package.txt")).read()
        m = re.search(r"= (\d+) bytes", text)
        return int(m.group(1)) if m else None
    except OSError:
        return None


def main():
    rows = []
    base_hist = last_json_line(os.path.join(XD, "..", "..", "xnorchess", "models", "xnor_1x24_fp_ends", "history.jsonl"))
    val = base_hist.get("validation") or {}
    rows.append(("xnor_1x24_fp_ends (CCRL, xnorchess)", val.get("value_mse"), val.get("policy_ce"),
                 val.get("policy_top1"), None, submission(os.path.join(XD, "results", "baseline_ccrl", "engine"))))
    for run in sorted(glob.glob(os.path.join(XD, "results", "runs", "*"))):
        last = last_json_line(os.path.join(run, "train_log.jsonl"))
        if not last:
            continue
        rows.append((os.path.basename(run) + f" (stage {last['stage']} sb {last['superbatch']})",
                     last.get("val_value_mse"), last.get("val_policy_ce"), last.get("val_policy_top1"),
                     last.get("value_loss"), submission(os.path.join(run, "engine"))))
    f = lambda v, fmt="{:.4f}": fmt.format(v) if isinstance(v, (int, float)) else "-"
    print("networks (CCRL test positions; value MSE is vs the game result, as in xnorchess)\n")
    print(f"{'network':52s} {'value MSE':>9s} {'policy CE':>9s} {'top-1':>6s} {'linrock loss':>12s} {'submission':>10s}")
    for name, vm, pc, top, vl, sub in rows:
        print(f"{name:52s} {f(vm):>9s} {f(pc):>9s} {f(top, '{:.1%}'):>6s} {f(vl, '{:.6f}'):>12s} {f(sub, '{:,}'):>10s}")

    print("\nmatches (Elo of the first engine)\n")
    matches = sorted(glob.glob(os.path.join(XD, "results", "matches", "*.txt")))
    if not matches:
        print("none yet (./pipeline.sh eval)")
    out = {"networks": rows, "matches": {}}
    for path in matches:
        r = bota_report.parse_fastchess(path)
        name = os.path.basename(path)[:-4]
        out["matches"][name] = r
        print(f"{name:40s} {r.get('elo', '-'):>8s} +/- {r.get('elo_err', '-'):<7s} {r.get('games', '-')} games")
    with open(os.path.join(XD, "results", "report.json"), "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
