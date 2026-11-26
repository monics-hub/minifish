#!/usr/bin/env python3
"""
Choose Bot A's hidden width (HL): the largest that keeps the whole Kaggle submission (engine +
network, 7z inside, zopfli .tar.gz outside) at or below 64 KiB at the END of training, and only
from pilots whose training is healthy.

    python3 hl_search.py --s1 "/data/S1/*.bin*" --s2 "/data/S2/*.bin*" [--guess auto] [--pilot-sb 8]

Algorithm
  1. Engine cost E(h): the submission with an all-zero network of width h (compresses to almost
     nothing), measured at two widths; E(h) is a line.
  2. Guess: the largest multiple of 16 with E(h) + h * c_prior <= limit - margin, where
     c_prior = 704 * b_prior / 8 + 4 bytes per neuron (704 reachable weights, b_prior bits each
     after 7z, default 1.35; 4 bytes for its T / beta / output weights).
  3. Pilot at that width: the first --pilot-sb superbatches of the REAL run (same schedule, same
     run folder: if this width is chosen, the full training resumes from it). The health monitor
     (train/health.py) watches it: a STOP (gamma too high, step neurons, rising loss, export gap,
     ...) ends the search with exit code 42 and STOP.md.
  4. Measure the real submission S(h) with the pilot network (the smaller of layouts 0 and 2):
     network bytes N = S - E(h), cost per neuron c = N / h.
  5. Drift: compressibility changes during training. The monitor logs LZMA bits/weight every
     superbatch; a fit b(sb) = a + k ln(sb) predicts the value at the end of training
     (--total-sb); rho = b_end / b_now, clamped to [1, --rho-max] (only ever more conservative).
     Health enters here too: a pilot whose gamma_max / step-neuron / structure-ratio readings are
     in the WARN zone (healthy enough to continue, but close to the HL320 failure, whose collapsed
     weights compressed artificially well) gets rho = --rho-max.
  6. Regression: projected final size P(h) = E(h) + rho * c(h) * h, with c(h) a line through the
     measured (h, c) points (one point: constant). The next width is the largest multiple of 16
     with P(h) <= limit - margin, at most --trust neurons beyond the measured range (and there
     c(h) is kept within 10% of the measured costs).
  7. Second pilot at that width (unless it equals the first), refit with both points, final
     width. If the final width is one of the pilots, the full run resumes from its checkpoint.

Writes <out>/hl_search.json and <out>/HL_SEARCH.md and prints `HL=<n>` and `RUN=<dir>` as its
last lines. Runs on the host (standard library only); training / export / builds go through
run.sh containers (override with --train-runner / --py-runner / --build-runner).
Exit codes: 0 chosen, 42 health STOP (STOP.md copied to <out>), 1 failure.
"""
import argparse
import glob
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
REACH_PER_NEURON = 704           # (48*2 + 64*2*4 + 32 + 64): reachable inputs per neuron
EXIT_STOP = 42
WARN_RULES = ("gamma_max_high", "step_neurons_warn", "structure_low", "latent_at_clip")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def run(cmd, logfile=None):
    log("$ " + " ".join(shlex.quote(c) for c in cmd))
    if logfile:
        with open(logfile, "a") as f:
            return subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT).returncode
    return subprocess.run(cmd, cwd=HERE).returncode


def r16(h):
    return int(h) // 16 * 16


class Search:
    def __init__(self, a):
        self.a = a
        self.out = os.path.join(HERE, a.out)
        os.makedirs(self.out, exist_ok=True)
        self.train_r = shlex.split(a.train_runner)
        self.py_r = shlex.split(a.py_runner)
        self.build_r = shlex.split(a.build_runner)
        self.state_path = os.path.join(self.out, "hl_search.json")
        self.state = {"limit": LIMIT, "margin": a.margin, "empty": {}, "pilots": {}, "decisions": []}
        if os.path.exists(self.state_path):          # resumable: keep finished measurements
            with open(self.state_path) as f:
                old = json.load(f)
            self.state["empty"] = old.get("empty", {})
            self.state["pilots"] = {k: v for k, v in old.get("pilots", {}).items() if "submission_bytes" in v}

    def save(self):
        with open(self.state_path, "w") as f:
            json.dump(self.state, f, indent=2)

    # ------------------------------------------------------------------ measurements
    def build(self, out, net, hl):
        """Real submission bytes (build_engine.sh submission) for net ("empty" or a .wtn path)."""
        os.makedirs(os.path.join(HERE, out), exist_ok=True)
        cmd = self.build_r + ["env", f"EMPTY_HL={hl}", f"ZOPFLI_ITER={self.a.zopfli_iter}", "bash",
                              "scripts/build_engine.sh", "engine", out, "submission", net]
        if run(cmd, os.path.join(self.out, "builds.log")):
            raise SystemExit(f"build failed ({out}): see {self.out}/builds.log")
        with open(os.path.join(HERE, out, "sizes.json")) as f:
            return json.load(f)["submission_bytes"]

    def empty(self, hl):
        k = str(hl)
        if k not in self.state["empty"]:
            self.state["empty"][k] = self.build(os.path.join(self.a.out, "size", f"empty_hl{hl}"), "empty", hl)
            self.save()
        return self.state["empty"][k]

    def engine_cost(self, h):
        """E(h): least-squares line through the measured all-zero submissions (they wobble by a few
        hundred bytes); a measured width uses its own measurement."""
        pts = sorted((int(k), v) for k, v in self.state["empty"].items())
        if str(h) in self.state["empty"]:
            return self.state["empty"][str(h)]
        if len(pts) == 1:
            return pts[0][1]
        n = len(pts)
        mx, my = sum(x for x, _ in pts) / n, sum(y for _, y in pts) / n
        slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
        return my + slope * (h - mx) + max(y - (my + slope * (x - mx)) for x, y in pts)   # + worst residual

    def run_dir(self, hl):
        return os.path.join(self.a.out, f"hl{hl}-seed{self.a.seed}")

    def pilot(self, hl):
        k = str(hl)
        if k in self.state["pilots"]:
            log(f"pilot HL {hl}: measured earlier")
            return self.state["pilots"][k]
        rd = self.run_dir(hl)
        cmd = self.train_r + ["python3", "train/train.py", "--out", rd, "--hidden", str(hl), "--seed", str(self.a.seed),
                              "--s1-data", self.a.s1, "--s2-data", self.a.s2, "--stop-after-sb", str(self.a.pilot_sb)]
        cmd += shlex.split(self.a.train_args)
        log(f"pilot HL {hl}: {self.a.pilot_sb} superbatches in {rd}")
        rc = run(cmd)
        stop = os.path.join(HERE, rd, "STOP.md")
        if rc == EXIT_STOP or os.path.exists(stop):
            for n in ("STOP.md", "STOP.json"):
                if os.path.exists(os.path.join(HERE, rd, n)):
                    shutil.copy(os.path.join(HERE, rd, n), os.path.join(self.out, n))
            self.state["decisions"].append(f"pilot HL {hl}: health STOP, search aborted")
            self.save()
            self.report(final=None)
            log(f"HEALTH STOP in the pilot at HL {hl}: {stop}")
            sys.exit(EXIT_STOP)
        if rc:
            raise SystemExit(f"pilot training at HL {hl} failed (exit {rc})")
        with open(os.path.join(HERE, rd, "health.jsonl")) as f:
            health = [json.loads(l) for l in f if l.strip()]
        h = health[-1]

        # export both layouts, build the smaller one (by 7z of the network file alone)
        nets = {}
        for layout in (0, 2):
            net = os.path.join(rd, f"pilot.layout{layout}.wtn")
            if run(self.py_r + ["python3", "train/export.py", os.path.join(rd, "latest.pt"), "--layout", str(layout),
                                "--out", net], os.path.join(self.out, "exports.log")):
                raise SystemExit(f"export failed: see {self.out}/exports.log")
            with open(os.path.join(HERE, os.path.splitext(net)[0] + ".json")) as f:
                info = json.load(f)
            nets[layout] = (info.get("7z_bytes") or info.get("xz_bytes") or 0, net, info)
        layout = min(nets, key=lambda l: nets[l][0])
        sub = self.build(os.path.join(self.a.out, "size", f"pilot_hl{hl}"), nets[layout][1], hl)
        e = self.empty(hl)
        net_bytes = sub - e

        # drift of compressibility over the pilot -> predicted at the end of training
        pts = [(x["superbatch"], x["bits_per_weight"]) for x in health
               if x.get("stage") == 1 and x.get("bits_per_weight") and x["superbatch"] >= 2]
        b_now = pts[-1][1] if pts else None
        slope, b_end = None, None
        if len(pts) >= 3:
            xs = [math.log(s) for s, _ in pts]
            ys = [b for _, b in pts]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
            b_end = my + slope * (math.log(self.a.total_sb) - mx)
        rho = 1.0 if not b_end or not b_now else min(max(b_end / b_now, 1.0), self.a.rho_max)
        warn = sorted({r for x in health[-3:] for r in x.get("fired", []) if r in WARN_RULES})
        if warn:
            rho = self.a.rho_max
        p = {"hl": hl, "run_dir": rd, "pilot_sb": h["superbatch"], "status": h["status"], "warn_rules": warn,
             "gamma_mean": h.get("gamma_mean"), "gamma_max": h.get("gamma_max"),
             "step_neuron_frac": h.get("step_neuron_frac"), "linear_frac_mean": h.get("linear_frac_mean"),
             "dead_neuron_frac": h.get("dead_neuron_frac"), "val_loss": h.get("val_loss"),
             "export_gap_median_cp": h.get("export_gap_median_cp"), "structure_ratio": h.get("structure_ratio"),
             "zero_fraction": h.get("zero_fraction"), "pos_per_s": h.get("pos_per_s"),
             "layout": layout, "net_7z_bytes": nets[layout][0], "submission_bytes": sub, "engine_bytes": e,
             "net_bytes": net_bytes, "bytes_per_neuron": net_bytes / hl,
             "bits_per_weight_submission": net_bytes * 8 / (REACH_PER_NEURON * hl),
             "lzma_bits_now": b_now, "lzma_log_slope": slope, "lzma_bits_end_pred": b_end, "rho": rho,
             "projected_final_bytes": e + rho * net_bytes}
        self.state["pilots"][k] = p
        self.save()
        log(f"pilot HL {hl}: submission {sub:,} B (engine {e:,} + network {net_bytes:,}), {p['bytes_per_neuron']:.1f} "
            f"B/neuron, rho {rho:.3f} -> projected {p['projected_final_bytes']:,.0f} B; gamma mean "
            f"{p['gamma_mean']:.3f} max {p['gamma_max']:.3f}; health {h['status']} {warn or ''}")
        return p

    # ------------------------------------------------------------------ regression
    def cost_line(self):
        """c(h) (bytes per neuron at the end of training) through the pilots: (intercept, slope)."""
        pts = sorted((p["hl"], p["rho"] * p["bytes_per_neuron"]) for p in self.state["pilots"].values())
        if len(pts) == 1:
            return pts[0][1], 0.0
        n = len(pts)
        mx = sum(h for h, _ in pts) / n
        my = sum(c for _, c in pts) / n
        sxx = sum((h - mx) ** 2 for h, _ in pts)
        slope = sum((h - mx) * (c - my) for h, c in pts) / sxx
        return my - slope * mx, slope

    def best_width(self, cost_fn, lo, hi):
        budget = LIMIT - self.a.margin
        best = None
        for h in range(16, 1025, 16):
            if h < lo or h > hi:
                continue
            if self.engine_cost(h) + cost_fn(h) * h <= budget:
                best = h
        return best

    def choose(self):
        a0, a1 = self.cost_line()
        hs = [p["hl"] for p in self.state["pilots"].values()]
        lo, hi = max(16, min(hs) - self.a.trust), max(hs) + self.a.trust
        cmin = min(p["rho"] * p["bytes_per_neuron"] for p in self.state["pilots"].values())
        cmax = max(p["rho"] * p["bytes_per_neuron"] for p in self.state["pilots"].values())
        # outside the measured range the line may not hold: keep c(h) within 10% of the measured costs
        cost = lambda h: min(max(a0 + a1 * h, 0.9 * cmin), 1.1 * cmax)
        h = self.best_width(cost, lo, hi)
        return h, {"c_intercept": a0, "c_slope": a1, "trust_range": [lo, hi]}

    # ------------------------------------------------------------------ main
    def go(self):
        a = self.a
        # 1. engine cost at two widths (no training)
        g0 = a.guess if a.guess != "auto" else None
        base = int(g0) if g0 else 256
        self.empty(base)
        self.empty(base + 64)
        # 2. guess
        if g0:
            h0 = r16(int(g0))
        else:
            c_prior = REACH_PER_NEURON * a.b_prior / 8 + 4
            h0 = self.best_width(lambda h: c_prior, 16, 1024)
            self.state["decisions"].append(f"guess: b_prior {a.b_prior} bits/weight -> {c_prior:.1f} B/neuron -> HL {h0}")
        log(f"guess HL {h0}")
        # 3-6. pilot, regression, second pilot
        tried = []
        h = h0
        for attempt in range(a.max_pilots):
            self.pilot(h)
            tried.append(h)
            nxt, fit = self.choose()
            self.state["decisions"].append(f"after pilot(s) {tried}: regression {fit} -> HL {nxt}")
            self.save()
            if nxt is None or nxt in tried:
                break
            h = nxt
        final, fit = self.choose()
        if final is None:
            final = r16(min(tried))
            self.state["decisions"].append(f"no width fits the projection: smallest pilot {final}")
        # prefer a measured pilot when it is within 16 neurons of the projection (resume, no new run)
        near = [t for t in tried if t <= final and final - t <= 16]
        if near and final not in tried:
            self.state["decisions"].append(f"HL {final} is within 16 of pilot {max(near)}: use the pilot (resume)")
            final = max(near)
        run_dir = self.run_dir(final)
        self.state.update(chosen_hidden=final, run_dir=run_dir, resume=final in tried, fit=fit,
                          projected_final_bytes=self.engine_cost(final) + (fit["c_intercept"] + fit["c_slope"] * final) * final)
        self.save()
        self.report(final)
        print(f"HL={final}\nRUN={run_dir}", flush=True)

    def report(self, final):
        s = self.state
        L = ["# Bot A: hidden width search", "",
             f"Limit {LIMIT:,} B, safety margin {s['margin']:,} B, pilots of {self.a.pilot_sb} superbatches "
             f"(the first superbatches of the real run), projection to superbatch {self.a.total_sb}.", ""]
        if final:
            L += [f"**Chosen HL {final}**: projected final submission {s.get('projected_final_bytes', 0):,.0f} B; "
                  + ("the full run resumes from its pilot." if s.get("resume") else "the full run starts fresh."), ""]
        else:
            L += ["**No width chosen**: a pilot was stopped by the health monitor (STOP.md).", ""]
        cols = ["hl", "status", "gamma_mean", "gamma_max", "step_neuron_frac", "linear_frac_mean", "val_loss",
                "structure_ratio", "layout", "engine_bytes", "net_bytes", "submission_bytes", "bytes_per_neuron",
                "rho", "projected_final_bytes", "pos_per_s"]
        L += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for p in sorted(s["pilots"].values(), key=lambda p: p["hl"]):
            L.append("| " + " | ".join(_fmt(p.get(c)) for c in cols) + " |")
        L += ["", "Engine alone (all-zero network): " + ", ".join(f"HL {k}: {v:,} B" for k, v in sorted(s["empty"].items())),
              "", "## Decisions", ""] + [f"- {d}" for d in s["decisions"]]
        if final and s["pilots"]:
            sp = [p["pos_per_s"] for p in s["pilots"].values() if p.get("pos_per_s")]
            if sp:
                ref = min(s["pilots"].values(), key=lambda p: abs(p["hl"] - final))
                pos = ref["pos_per_s"] * ref["hl"] / final
                total = self.a.total_sb * 6104 * 16384
                L += ["", f"Expected training time at HL {final}: ~{total / pos / 3600:.1f} h "
                          f"(from {ref['pos_per_s']:,} positions/s at HL {ref['hl']}, scaled by width)."]
        with open(os.path.join(self.out, "HL_SEARCH.md"), "w") as f:
            f.write("\n".join(L) + "\n")


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:,.4g}" if abs(v) < 100 else f"{v:,.0f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s1", required=True, help="stage-1 data glob, as the training container sees it")
    ap.add_argument("--s2", required=True, help="stage-2 data glob")
    ap.add_argument("--out", default="results/bota", help="folder (relative to wide_ternary/)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--guess", default="auto", help="first width, or auto (from --b-prior)")
    ap.add_argument("--b-prior", type=float, default=1.35, help="bits/weight assumed for the guess")
    ap.add_argument("--pilot-sb", type=int, default=8)
    ap.add_argument("--max-pilots", type=int, default=2)
    ap.add_argument("--total-sb", type=int, default=220, help="superbatches of the full run (both stages)")
    ap.add_argument("--margin", type=int, default=1024, help="bytes kept free below 64 KiB")
    ap.add_argument("--rho-max", type=float, default=1.10, help="largest drift factor applied")
    ap.add_argument("--trust", type=int, default=64, help="neurons the regression may go beyond the pilots")
    ap.add_argument("--zopfli-iter", default="1000")
    ap.add_argument("--train-args", default="", help="extra train.py arguments (same as the full run)")
    ap.add_argument("--train-runner", default="./run.sh gpu")
    ap.add_argument("--py-runner", default="./run.sh gpu")
    ap.add_argument("--build-runner", default="./run.sh build")
    Search(ap.parse_args()).go()


if __name__ == "__main__":
    main()
