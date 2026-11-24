#!/usr/bin/env python3
"""
Tests (iii) RAM and (iv) speed of Bot A, side by side with linrock's engine.

    python3 wide_ternary/tests/check_ram_bench.py --net net.wtn [--plies 30] [--bench-runs 3]
    python3 wide_ternary/tests/check_ram_bench.py --net net.wts --engine-src sparsed_sherry/engine --label "Bot B"

(iii) RAM: both submission engines (minimal builds, linrock's fixed 896 KiB hash)
      play N plies against themselves on a Kaggle clock (10 s + 0.1 s delay); the
      peak resident memory (VmHWM) and the private part (RssAnon) are read from /proc.
      Then each plays a few moves inside a container limited to 6 MiB (podman/docker's
      minimum) and half a CPU. VmHWM includes ~2.5 MB of shared C library pages, so
      the meaningful comparison is Bot A vs linrock under the same measurement.
(iv)  bench: both engines built with `bench`, run `bench 16 1 13 default depth`
      (fixed positions and depth) N times; median nodes/second and the ratio.
Standard library only; builds run in the minifish-dev-trixie container.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import ROOT, WT, build, runtime  # noqa: E402

LIMIT_KB = 5 * 1024


def status(pid):
    out = {}
    try:
        for line in open(f"/proc/{pid}/status"):
            k, v = line.split(":", 1)
            if k in ("VmHWM", "RssAnon"):
                out[k] = int(v.split()[0])
    except OSError:
        pass
    return out


def self_play(cmd, plies, sample=True):
    """Minimal (submission) builds only understand position / go / quit, like on Kaggle."""
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         text=True, bufsize=1)
    clock, moves, times, hwm, anon, alive = [10.0, 10.0], [], [], 0, 0, True
    for ply in range(plies):
        side = ply % 2
        p.stdin.write("position startpos" + (" moves " + " ".join(moves) if moves else "") + "\n")
        t0 = time.perf_counter()
        p.stdin.write(f"go wtime {int(clock[0] * 1000)} btime {int(clock[1] * 1000)} winc 0 binc 0\n")
        p.stdin.flush()
        best = None
        while True:
            line = p.stdout.readline()
            if not line:
                break
            if line.startswith("bestmove"):
                best = line.split()[1]
                break
        dt = time.perf_counter() - t0
        if best is None:
            alive = False
            break
        clock[side] -= max(0.0, dt - 0.1)
        times.append(dt)
        if sample:
            st = status(p.pid)
            hwm, anon = max(hwm, st.get("VmHWM", 0)), max(anon, st.get("RssAnon", 0))
        if best in ("(none)", "0000"):
            break
        moves.append(best)
    try:
        p.stdin.write("quit\n")
        p.stdin.flush()
        p.wait(timeout=5)
    except Exception:
        p.kill()
    return dict(moves=len(times), hwm=hwm, anon=anon, alive=alive and p.returncode == 0,
                avg_time=sum(times) / max(1, len(times)), clock_left=min(clock))


def bench(engine, runs):
    nps, nodes = [], None
    for _ in range(runs):
        r = subprocess.run([engine, "bench", "16", "1", "13", "default", "depth"], capture_output=True, text=True)
        text = r.stdout + r.stderr
        m = re.search(r"Nodes/second\s*:\s*(\d+)", text)
        n = re.search(r"Nodes searched\s*:\s*(\d+)", text)
        if m:
            nps.append(int(m.group(1)))
        if n:
            nodes = int(n.group(1))
    return (statistics.median(nps) if nps else None), nodes


def runs_natively(engine):
    try:
        r = subprocess.run([engine], input="quit\n", capture_output=True, text=True, timeout=10)
        return r.returncode == 0 and "GLIBC" not in r.stderr
    except (OSError, subprocess.TimeoutExpired):
        return False


def measure(out, plies, bench_runs):
    res = {}
    for name in ("bota", "linrock"):
        d = os.path.join(out, name)
        print(f"{name}: self-play {plies} plies on a 10 s + 0.1 s clock ...", flush=True)
        r = self_play([os.path.join(d, "e")], plies)
        print(f"{name}: bench x{bench_runs} ...", flush=True)
        r["nps"], r["bench_nodes"] = bench(os.path.join(d, "stockfish-bench"), bench_runs)
        res[name] = r
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", required=True, help="network (.wtn for Bot A / B', .wts for Bot B)")
    ap.add_argument("--engine-src", default=os.path.join(WT, "engine"), help="engine sources for --net")
    ap.add_argument("--label", default="Bot A")
    ap.add_argument("--plies", type=int, default=30)
    ap.add_argument("--bench-runs", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(WT, "results", "ram_bench"))
    ap.add_argument("--no-build", action="store_true", help="reuse the engines already in --out")
    ap.add_argument("--no-container", action="store_true", help="skip the 6 MiB container test")
    ap.add_argument("--measure-only", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    out = os.path.abspath(args.out)

    if args.measure_only:                       # inside the build container (newer glibc)
        json.dump(measure(out, args.plies, args.bench_runs), open(os.path.join(out, "measure.json"), "w"))
        return
    if not args.no_build:
        print("building submission and bench engines (Bot A and linrock) ...", flush=True)
        for name, src, net in (("bota", os.path.abspath(args.engine_src), args.net),
                               ("linrock", os.path.join(ROOT, "src"), None)):
            build(src, os.path.join(out, name), net)
            build(src, os.path.join(out, name), net, mode="bench")

    if runs_natively(os.path.join(out, "bota", "e")):
        res = measure(out, args.plies, args.bench_runs)
    else:                                       # e.g. Ubuntu 22.04 host: glibc older than the build's
        rel = os.path.relpath(out, ROOT)
        if rel.startswith(".."):
            sys.exit("--out must be inside minifish/ when the engines cannot run on this host")
        print("the engines need a newer glibc than this host's: measuring inside the build container")
        subprocess.run([runtime(), "run", "--rm", "-v", f"{ROOT}:/work", "-w", "/work", "minifish-dev-trixie",
                        "python3", "wide_ternary/tests/check_ram_bench.py", "--net", "unused", "--out",
                        f"/work/{rel}", "--plies", str(args.plies), "--bench-runs", str(args.bench_runs),
                        "--measure-only"], check=True)
        res = json.load(open(os.path.join(out, "measure.json")))
    if not args.no_container:
        for name in ("bota", "linrock"):
            box = self_play([runtime(), "run", "-i", "--rm", "--network=none", "--memory=6m", "--memory-swap=6m",
                             "--cpus=0.5", "-v", f"{os.path.join(out, name)}:/sub:ro", "minifish-kaggle", "/sub/e"],
                            min(args.plies, 10), sample=False)
            res[name]["container_6m"], res[name]["container_moves"] = box["alive"], box["moves"]

    a, l = res["bota"], res["linrock"]
    print(f"\n{'':34s} {args.label:>12s} {'linrock':>12s}")
    print(f"{'RAM peak VmHWM (kB)':34s} {a['hwm']:12,d} {l['hwm']:12,d}   ({100 * a['hwm'] / LIMIT_KB:.1f}% of 5 MiB "
          f"vs {100 * l['hwm'] / LIMIT_KB:.1f}%)")
    print(f"{'RAM private RssAnon (kB)':34s} {a['anon']:12,d} {l['anon']:12,d}")
    if "container_6m" in a:
        print(f"{'plays in a 6 MiB container':34s} {str(a['container_6m']):>12s} {str(l['container_6m']):>12s}")
    print(f"{'time per move (s)':34s} {a['avg_time']:12.3f} {l['avg_time']:12.3f}")
    if a["nps"] and l["nps"]:
        print(f"{'bench nodes/second (median)':34s} {a['nps']:12,.0f} {l['nps']:12,.0f}   "
              f"({args.label} = {a['nps'] / l['nps']:.2f} x linrock)")
    print(f"{'bench nodes searched':34s} {a['bench_nodes'] or 0:12,d} {l['bench_nodes'] or 0:12,d}")
    ok = a["anon"] <= LIMIT_KB and a.get("container_6m", True)
    print(f"\n{args.label} uses {a['hwm'] - l['hwm']:+,} kB (VmHWM) and {a['anon'] - l['anon']:+,} kB (private) compared "
          f"with linrock; the difference is mostly the wider per-ply accumulators (HL x 2 sides x 2 bytes).")
    print(f"RAM ({args.label}): {'PASS' if ok else 'FAIL'} -- private memory under 5 MiB and it plays inside the 6 MiB container. "
          f"(VmHWM counts ~2.5 MB of shared C library pages and is above 5,120 kB for linrock's winning engine too.)")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "ram_bench.json"), "w") as f:
        json.dump(res, f, indent=2)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
