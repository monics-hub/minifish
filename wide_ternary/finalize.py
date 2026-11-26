#!/usr/bin/env python3
"""
After Bot A's full training: make the Kaggle submission, guarantee it fits 64 KiB, test it.

    python3 finalize.py --run results/bota/hl240-seed1 --val-data "/data/S2/<first file>"

  1. remove the neurons whose int8 output weights are both 0 (lossless: same integer eval)
  2. export layouts 0 and 2, build the real submission (engine + network, 7z, zopfli) with the
     smaller one
  3. over 65,536 B: remove the least important neurons (train/prune.py --drop), as many as the
     measured cost per neuron says plus 2, rebuild; up to 3 rounds. The validation loss before and
     after goes into the report
  4. bit-exact test (test (i), 300 positions): C engine == Python reference == PyTorch integer
     forward, and a full-UCI match engine (stockfish-bench) for local matches
  5. <run>/final/: submission.tar.gz, stockfish-bench, net.wtn, final.json, FINAL.md
A submission that cannot be made to fit, or a failed bit-exact test, is a bug: STOP.md + STOP.json
in <run>/final/ and exit code 42.
"""
import argparse
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LIMIT = 65536
EXIT_STOP = 42


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def run(cmd, logfile):
    log("$ " + " ".join(shlex.quote(c) for c in cmd))
    with open(logfile, "a") as f:
        return subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT).returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run folder (relative to wide_ternary/)")
    ap.add_argument("--checkpoint", default="stage2-final.pt")
    ap.add_argument("--val-data", required=True, help="data file for validation, as the containers see it")
    ap.add_argument("--py-runner", default="./run.sh gpu")
    ap.add_argument("--test-runner", default="./run.sh cpu", help="image that can run the built engine")
    ap.add_argument("--build-runner", default="./run.sh build")
    ap.add_argument("--positions", type=int, default=300)
    a = ap.parse_args()
    py, tst, bld = shlex.split(a.py_runner), shlex.split(a.test_runner), shlex.split(a.build_runner)
    fin = os.path.join(a.run, "final")
    os.makedirs(os.path.join(HERE, fin), exist_ok=True)
    lg = os.path.join(HERE, fin, "finalize.log")
    rep = {"run": a.run, "limit": LIMIT, "rounds": []}

    def stop(reason, detail=""):
        rep["stop"] = reason
        with open(os.path.join(HERE, fin, "STOP.json"), "w") as f:
            json.dump(rep, f, indent=2)
        tail = open(lg).read()[-6000:] if os.path.exists(lg) else ""
        with open(os.path.join(HERE, fin, "STOP.md"), "w") as f:
            f.write(f"# STOP: Bot A final check failed\n\n**{reason}**\n\n{detail}\n\n## Report\n\n```json\n"
                    f"{json.dumps(rep, indent=1)}\n```\n\n## End of finalize.log\n\n```\n{tail}\n```\n")
        log(f"STOP: {reason}")
        sys.exit(EXIT_STOP)

    def must(rc, what):
        if rc:
            stop(f"{what} failed (exit {rc})", f"See {fin}/finalize.log.")

    ck = os.path.join(a.run, a.checkpoint)
    cur = os.path.join(fin, "clean.pt")
    must(run(py + ["python3", "train/prune.py", ck, "--out", cur, "--val-data", a.val_data, "--drop-dead"], lg),
         "removing zero-output neurons")
    with open(os.path.join(HERE, fin, "clean.prune.json")) as f:
        rep["clean"] = json.load(f)
    dropped = 0
    for rnd in range(4):
        nets = {}
        for layout in (0, 2):
            net = os.path.join(fin, f"net.layout{layout}.wtn")
            must(run(py + ["python3", "train/export.py", cur, "--layout", str(layout), "--out", net], lg), "export")
            with open(os.path.join(HERE, os.path.splitext(net)[0] + ".json")) as f:
                info = json.load(f)
                nets[layout] = (info.get("7z_bytes") or info.get("xz_bytes") or 0, net)
        layout = min(nets, key=lambda l: nets[l][0])
        net = nets[layout][1]
        sub_dir = os.path.join(fin, f"submission_r{rnd}")
        hl = rep["clean"]["hidden"]
        must(run(bld + ["env", f"EMPTY_HL={hl}", "bash", "scripts/build_engine.sh", "engine", sub_dir, "submission",
                        net], lg), "submission build")
        with open(os.path.join(HERE, sub_dir, "sizes.json")) as f:
            size = json.load(f)["submission_bytes"]
        entry = {"round": rnd, "layout": layout, "submission_bytes": size, "removed_lossy_total": dropped}
        rep["rounds"].append(entry)
        log(f"round {rnd}: submission {size:,} B (layout {layout}), {dropped} neurons removed for size")
        if size <= LIMIT:
            break
        if rnd == 3:
            stop(f"the submission is {size - LIMIT:,} B over 64 KiB after removing {dropped} neurons")
        empty_dir = os.path.join(fin, "empty")
        if not os.path.exists(os.path.join(HERE, empty_dir, "sizes.json")):
            must(run(bld + ["env", f"EMPTY_HL={hl}", "bash", "scripts/build_engine.sh", "engine", empty_dir,
                            "submission", "empty"], lg), "empty build")
        with open(os.path.join(HERE, empty_dir, "sizes.json")) as f:
            e = json.load(f)["submission_bytes"]
        live = rep["clean"]["live_neurons"] - dropped
        per = (size - e) / max(live, 1)
        k = math.ceil((size - (LIMIT - 256)) / per) + 2
        dropped += k
        nxt = os.path.join(fin, f"pruned{dropped}.pt")
        must(run(py + ["python3", "train/prune.py", os.path.join(a.run, "final", "clean.pt"), "--out", nxt,
                       "--val-data", a.val_data, "--drop", str(dropped)], lg), "pruning")
        with open(os.path.join(HERE, os.path.splitext(nxt)[0] + ".prune.json")) as f:
            entry["prune"] = json.load(f)
        cur = nxt
    shutil.copy(os.path.join(HERE, sub_dir, "submission.tar.gz"), os.path.join(HERE, fin, "submission.tar.gz"))
    shutil.copy(os.path.join(HERE, net), os.path.join(HERE, fin, "net.wtn"))
    rep.update(submission_bytes=size, margin=LIMIT - size, layout=layout, removed_lossy=dropped, checkpoint=cur)

    # bit-exact test and a match engine
    must(run(bld + ["bash", "scripts/build_engine.sh", "engine", fin, "trace", net], lg), "trace build")
    must(run(bld + ["bash", "scripts/build_engine.sh", "engine", fin, "bench", net], lg), "bench build")
    rc = run(tst + ["python3", "tests/test_bitexact.py", "--engine", os.path.join(fin, "stockfish-trace"), "--net", net,
                    "--checkpoint", cur, "--positions", str(a.positions)], lg)
    tail = open(lg).read().splitlines()[-3:]
    rep["bitexact"] = {"exit": rc, "output": tail}
    if rc:
        stop("bit-exact test failed: the engine does not compute what the network computes", "\n".join(tail))
    with open(os.path.join(HERE, fin, "final.json"), "w") as f:
        json.dump(rep, f, indent=2)
    c = rep["clean"]
    md = ["# Bot A: final submission", "",
          f"- submission.tar.gz: **{size:,} B**, {LIMIT - size:,} B below 64 KiB (layout {layout})",
          f"- HL {c['hidden']}: {c['removed_dead']} zero-output neurons removed (lossless), "
          f"{dropped} more removed to fit" + (f" (validation loss {c['after']['val_loss_int']:.5f} -> "
                                               f"{rep['rounds'][-2]['prune']['after']['val_loss_int']:.5f})"
                                               if dropped else ""),
          f"- validation loss (integer network): {c['after']['val_loss_int']:.5f}, float network: "
          f"{c['after']['val_loss_float']:.5f}",
          f"- bit-exact test: {' '.join(tail[-2:])}",
          "- files: submission.tar.gz (Kaggle), stockfish-bench (full UCI, for matches), net.wtn", ""]
    with open(os.path.join(HERE, fin, "FINAL.md"), "w") as f:
        f.write("\n".join(md))
    log(f"final: {size:,} B, margin {LIMIT - size:,} B; {fin}/FINAL.md")


if __name__ == "__main__":
    main()
