"""
Training health monitor for Bot A: catches training bugs in the first superbatches instead of
after 10 GPU hours, and raises an alarm (STOP.md + STOP.json) the cloud pipeline uploads to
Hugging Face.

Why it exists: the HL320 run of Nov 2026 trained 10 h on an H100 although it was broken after
2 superbatches. The latent ternary weights were never clipped, AdamW grew them without bound,
gamma (the per-neuron ternary scale) went 0.03 -> 0.63 (superbatch 1) -> 1.57 (superbatch 3) ->
3.0 (end), every neuron became a 0/1 step, and the loss rose from 0.0121 (superbatch 3) to 0.017
and never came back. Each rule below would have fired after superbatch 1-6 of that run.

Every superbatch, on a fixed validation set (the first --health-val positions of the stage's
first data file; the stage-2 set is read when stage 2 starts), it measures

  loss        val loss with a score-only target (comparable across superbatches), its best value
              in the stage, train loss; correlation of the prediction with the target
  gamma       per-neuron ternary scale: min / median / mean / p99 / max; fraction of "step
              neurons" (gamma >= 2/3, so T = round(1/gamma) = 1: the activation is 0 or 1)
  latent W    max |W|, fraction of latent weights at the clip
  ternary     zero fraction, +1 / -1 balance, fraction of ternary weights that flipped since the
              last superbatch (0 = frozen, large = unstable)
  activations per neuron, over the validation positions (both perspectives): fraction dead
              (a <= 0), linear (0 < a < ceiling), saturated (a >= ceiling); neurons never active;
              neurons that are active but almost never in the linear region (steps)
  export      the integer network the engine will run (export.integerize: beta, T, int8 output)
              against the float forward: median / p95 |difference| in cp (the export bug of the
              HL320 run gave 104,000 cp)
  size        the exported .wtn compressed with LZMA (stdlib; a proxy for 7z in the submission):
              bits per weight, and the same against the i.i.d. entropy of its zero / sign
              fractions ("structure ratio": 0.54 for the collapsed HL320 net)
  output      max |output weight|, fraction at the +-1.98 clip; feature bias at the clip
  gradients   norms of the last batch's gradients; NaN / Inf anywhere
  speed       positions per second (a drop means the data stream or the GPU stalled)

and applies the rules of DEFAULT_RULES (override with --health-rules FILE.json). A rule with
level "stop" writes <out>/STOP.md (diagnosis, triggered rules, recent history, settings) and
<out>/STOP.json (every measurement so far) and makes the trainer exit with code 42 (EXIT_STOP),
which stops the cloud pipeline. Level "warn" only reports. <out>/health.jsonl has one line per
superbatch; <out>/HEALTH.md is the current summary (overwritten every superbatch).
"""
import json
import lzma
import math
import os
import platform
import time

import numpy as np
import torch
import torch.nn.functional as F

from data import PAD, RECORD_BYTES, _FileReader, board_fields, decode, reachable_mask
from model import EVAL_SCALE, LOSS_POW, WEIGHT_CLIP

EXIT_STOP = 42

# name: (level, metric, comparison, threshold, from superbatch, explanation)
#   comparison ">" fires when metric > threshold, "<" when metric < threshold
DEFAULT_RULES = {
    "nonfinite":          ("stop", "nonfinite", ">", 0, 1,
                           "NaN or Inf in the loss, the weights or the gradients"),
    "gamma_mean_high":    ("stop", "gamma_mean", ">", 0.5, 1,
                           "mean ternary scale gamma above 0.5 (linrock's float net: mean 0.18; the collapsed "
                           "HL320 run: 0.63 after superbatch 1, 3.0 at the end)"),
    "step_neurons":       ("stop", "step_neuron_frac", ">", 0.10, 1,
                           "more than 10% of neurons have gamma >= 2/3, i.e. T = round(1/gamma) = 1: the neuron "
                           "can only output 0 or 1 (HL320: 303 of 320 neurons)"),
    "loss_rising":        ("stop", "val_loss_vs_best", ">", 1.10, 3,
                           "validation loss more than 10% above the best of this stage for 2 superbatches in a row "
                           "while the learning rate decays (HL320: best 0.0121 at superbatch 3, 0.0145 at 6)"),
    "export_gap":         ("stop", "export_gap_median_cp", ">", 200.0, 2,
                           "the integer network the engine runs differs from the trained network by more than "
                           "200 cp (median); the HL320 export gave 104,000 cp"),
    "dead_neurons":       ("stop", "dead_neuron_frac", ">", 0.50, 2,
                           "more than half of the neurons are never active on the validation positions"),
    "collapsed_activations": ("stop", "linear_frac_mean", "<", 0.01, 3,
                              "fewer than 1% of the activations are in the linear region: the network is made of "
                              "0/1 steps"),
    "gamma_max_high":     ("warn", "gamma_max", ">", 0.9, 1,
                           "some neuron has gamma > 0.9 (linrock's largest: 0.95)"),
    "latent_at_clip":     ("warn", "latent_at_clip_frac", ">", 0.30, 2,
                           "more than 30% of the surviving latent weights sit at the clip"),
    "dead_neurons_warn":  ("warn", "dead_neuron_frac", ">", 0.20, 2,
                           "more than 20% of the neurons are never active"),
    "step_neurons_warn":  ("warn", "step_neuron_frac", ">", 0.02, 1, "more than 2% step neurons"),
    "export_gap_warn":    ("warn", "export_gap_median_cp", ">", 50.0, 2,
                           "export gap above 50 cp (median); train.py --export-aware trains through the roundings"),
    "loss_flat":          ("warn", "val_loss_vs_best", ">", 1.03, 3,
                           "validation loss 3% above the best of this stage for 2 superbatches in a row"),
    "output_at_clip":     ("warn", "out_at_clip_frac", ">", 0.20, 2,
                           "more than 20% of the output weights at the +-1.98 clip"),
    "frozen":             ("warn", "flip_frac", "<", 1e-6, 3, "no ternary weight changed in this superbatch"),
    "structure_low":      ("warn", "structure_ratio", "<", 0.65, 2,
                           "the weights compress far below their i.i.d. entropy (collapsed HL320: 0.54); the HL "
                           "choice may be too optimistic"),
    "gamma_trend":        ("warn", "gamma_mean_projected", ">", 0.5, 10,
                           "at its recent rate (last 5 superbatches, scaled by the decaying LR) mean gamma would pass 0.5 before the "
                           "stage ends"),
    "slow":               ("warn", "speed_vs_median", "<", 0.5, 3, "positions/s below half of the median so far"),
}
CONSECUTIVE = {"loss_rising": 2, "loss_flat": 2}         # rules that must hold this many superbatches in a row


def _h(p):
    return 0.0 if p <= 0 or p >= 1 else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def read_positions(path, n):
    """The first n positions of a .bullet.bin(.zst) file, raw uint8 [n, 32]."""
    r = _FileReader(path, 0)
    buf = r.read(n * RECORD_BYTES)
    r.close()
    n = len(buf) // RECORD_BYTES
    return torch.frombuffer(bytearray(buf[:n * RECORD_BYTES]), dtype=torch.uint8).view(n, RECORD_BYTES)


def int_forward(p, f_us, f_them):
    """export.torch_int_forward for a whole batch without its [B, 64, HL] int64 gather: the column
    sums go through embedding_bag in float64, which is exact for these small integers."""
    dev = f_us.device
    Wq = torch.from_numpy(p["Wq"].astype(np.float64)).to(dev)
    table = torch.cat([Wq.t(), torch.zeros(1, p["hl"], dtype=torch.float64, device=dev)])
    T = torch.from_numpy(p["T"].astype(np.int64)).to(dev)
    beta = torch.from_numpy(p["beta"].astype(np.int64)).to(dev)
    q = torch.from_numpy(p["q"].astype(np.int64)).to(dev)
    hl = p["hl"]
    s_us = F.embedding_bag(f_us, table, mode="sum", padding_idx=PAD).round().long() + beta
    s_them = F.embedding_bag(f_them, table, mode="sum", padding_idx=PAD).round().long() + beta
    c_us = torch.minimum(s_us.clamp(min=0), T)
    c_them = torch.minimum(s_them.clamp(min=0), T)
    if p["act"] == 1:
        total = (q[:hl] * c_us * c_us).sum(1) + (q[hl:] * c_them * c_them).sum(1)
    else:
        total = (q[:hl] * c_us).sum(1) + (q[hl:] * c_them).sum(1)
    return ((total + p["Bq"]) * p["M"]) >> p["SH"]


def data_check(raw):
    """Sanity of decoded training records: list of (level, message)."""
    occ, pt, their, ksq, opp, score, result = board_fields(raw)
    issues = []
    n = raw.shape[0]
    if n == 0:
        return [("stop", "no validation positions could be read")]
    pieces = occ.sum(1)
    kings = ((pt == 5) & occ)
    k_us = (kings & (their == 0)).sum(1)
    k_them = (kings & (their == 1)).sum(1)
    bad_res = ~((result == 0) | (result == 0.5) | (result == 1))
    checks = [
        (((pieces < 2) | (pieces > 32)).float().mean().item(), "positions with fewer than 2 or more than 32 pieces"),
        (((k_us != 1) | (k_them != 1)).float().mean().item(), "positions without exactly one king per side"),
        (((ksq > 63) | (opp > 63)).float().mean().item(), "king squares out of range"),
        (bad_res.float().mean().item(), "game results that are not 0, 1/2 or 1"),
        ((score.abs() > 32000).float().mean().item(), "scores beyond +-32000"),
    ]
    for frac, msg in checks:
        if frac > 0.001:
            issues.append(("stop", f"{frac:.1%} {msg}: the data or its decoder is broken"))
    if score.std().item() < 1.0:
        issues.append(("stop", "all scores are equal: the data or its decoder is broken"))
    for v in (0.0, 0.5, 1.0):
        if (result == v).float().mean().item() < 0.01:
            issues.append(("warn", f"fewer than 1% of the results are {v}"))
    return issues


class HealthMonitor:
    def __init__(self, out_dir, model, args, dev, n_val=65536, rules_file=None, chunk=8192):
        self.out, self.model, self.args, self.dev = out_dir, model, args, dev
        self.n_val, self.chunk = n_val, chunk
        self.rules = dict(DEFAULT_RULES)
        if rules_file:
            with open(rules_file) as f:
                for k, v in json.load(f).items():
                    self.rules[k] = tuple(v)
        self.valid = torch.from_numpy(reachable_mask()).to(dev)
        self.history = []
        path = os.path.join(out_dir, "health.jsonl")
        if os.path.exists(path):                       # resumed run: keep the history
            with open(path) as f:
                self.history = [json.loads(l) for l in f if l.strip()]
        self.val, self.val_stage, self.prev_wq = None, None, None
        self.streak = {}
        self.started = time.time()

    # ---------------------------------------------------------------- validation data
    def set_stage(self, stage, files):
        if self.val_stage == stage:
            return []
        raw = read_positions(files[0], self.n_val)
        issues = data_check(raw)
        f_us, f_them, score, result = decode(raw)
        self.val = (f_us, f_them, score, result)
        self.val_stage = stage
        print(f"health: {raw.shape[0]} validation positions from {os.path.basename(files[0])}"
              + "".join(f"\n  data {lv.upper()}: {m}" for lv, m in issues), flush=True)
        if any(lv == "stop" for lv, _ in issues):
            self.alarm([{"rule": "data_check", "level": "stop", "explanation": m} for lv, m in issues if lv == "stop"],
                       {"stage": stage, "superbatch": 0}, extra={"data_issues": issues})
            return issues
        return issues

    # ---------------------------------------------------------------- measurements
    @torch.no_grad()
    def measure(self, stage, sb, train_loss, lr, wdl, pos_s, grad_norms, nonfinite):
        from export import integerize, write_wtn   # export imports model: lazy
        m, dev = self.model, self.dev
        e = {"stage": stage, "superbatch": sb, "time_s": round(time.time() - self.started), "lr": lr, "wdl": wdl,
             "train_loss": train_loss, "pos_per_s": pos_s, **grad_norms}
        params_ok = all(torch.isfinite(p).all().item() for p in m.parameters())
        e["nonfinite"] = int(nonfinite or not params_ok or not math.isfinite(train_loss))
        if e["nonfinite"]:
            return e

        # gamma, latent weights, ternary pattern
        Wq, gamma, mask = m.ternary_parts()
        W = m.ft_weight[:, self.valid]
        g = gamma.double()
        e.update(gamma_min=g.min().item(), gamma_median=g.median().item(), gamma_mean=g.mean().item(),
                 gamma_p99=torch.quantile(g, 0.99).item(), gamma_max=g.max().item(),
                 step_neuron_frac=(g >= 2 / 3).double().mean().item(),
                 tiny_gamma_frac=(g < 1 / 255.5).double().mean().item(),
                 latent_absmax=W.abs().max().item(), latent_absmean=W.abs().mean().item())
        clip = getattr(m, "ft_clip", 0) or 0
        surv = W[mask[:, self.valid]]
        e["latent_at_clip_frac"] = (surv.abs() >= 0.999 * clip).double().mean().item() if clip > 0 and surv.numel() else 0.0
        wv = Wq[:, self.valid]
        n = wv.numel()
        plus, minus = (wv > 0).sum().item() / n, (wv < 0).sum().item() / n
        z = 1 - plus - minus
        e.update(zero_fraction=z, plus_frac=plus, minus_frac=minus,
                 sign_skew=abs(plus - minus) / max(plus + minus, 1e-12))
        wq8 = Wq.to(torch.int8)
        e["flip_frac"] = (wq8 != self.prev_wq).double().mean().item() if self.prev_wq is not None else None
        self.prev_wq = wq8.clone()

        # output layer
        ow = m.out.weight.reshape(-1)
        e.update(out_absmax=ow.abs().max().item(), out_at_clip_frac=(ow.abs() >= 0.999 * WEIGHT_CLIP).double().mean().item(),
                 ft_bias_at_clip_frac=(m.ft_bias.abs() >= 0.999 * WEIGHT_CLIP).double().mean().item())

        # validation: loss, activations, export gap
        f_us, f_them, score, result = self.val
        p = integerize(m)
        hl = m.hidden
        dead_cnt = torch.zeros(hl, dtype=torch.float64, device=dev)
        lin_cnt = torch.zeros_like(dead_cnt)
        sat_cnt = torch.zeros_like(dead_cnt)
        preds, ints = [], []
        for i in range(0, f_us.shape[0], self.chunk):
            a = f_us[i:i + self.chunk].to(dev), f_them[i:i + self.chunk].to(dev)
            a_us, a_them, ceil = m.accumulators(*a)
            for acc in (a_us, a_them):
                lin = (acc > 0) & (acc < ceil)
                dead_cnt += (acc <= 0).sum(0)
                lin_cnt += lin.sum(0)
                sat_cnt += (acc >= ceil).sum(0)
            h = torch.cat([m.act(a_us, ceil), m.act(a_them, ceil)], 1)
            preds.append(m.out(h).squeeze(1).double())
            ints.append(int_forward(p, *a).double())
        pred = torch.cat(preds)
        iv = torch.cat(ints).to(pred.device)
        score_d, result_d = score.to(pred.device).double(), result.to(pred.device).double()
        target = torch.sigmoid(score_d / EVAL_SCALE)
        sp = torch.sigmoid(pred)
        e["val_loss"] = (sp - target).abs().pow(LOSS_POW).mean().item()
        tw = wdl * result_d + (1 - wdl) * target
        e["val_loss_wdl"] = (sp - tw).abs().pow(LOSS_POW).mean().item()
        e["val_corr"] = float(np.corrcoef(sp.cpu().numpy(), target.cpu().numpy())[0, 1]) if sp.std() > 0 else 0.0
        fcp = pred * EVAL_SCALE
        gap = (iv - fcp).abs()
        e.update(eval_abs_median_cp=fcp.abs().median().item(), export_gap_median_cp=gap.median().item(),
                 export_gap_p95_cp=torch.quantile(gap, 0.95).item(),
                 val_loss_int=(torch.sigmoid(iv / EVAL_SCALE) - target).abs().pow(LOSS_POW).mean().item())
        total = 2 * f_us.shape[0]
        lin_frac = lin_cnt / total
        never = (dead_cnt == total)
        e.update(linear_frac_mean=lin_frac.mean().item(), dead_neuron_frac=never.double().mean().item(),
                 saturated_frac_mean=(sat_cnt / total).mean().item(),
                 step_activation_neurons=int(((~never) & (lin_frac < 0.005)).sum().item()))

        # compressed size proxy (LZMA of the .wtn) vs the i.i.d. entropy of its zero / sign fractions
        tmp = os.path.join(self.out, "health_probe.wtn")
        sizes = {}
        for layout in (0, 2):
            write_wtn(p, tmp, layout)
            with open(tmp, "rb") as f:
                sizes[layout] = len(lzma.compress(f.read(), preset=9 | lzma.PRESET_EXTREME))
        os.remove(tmp)
        reach = int(self.valid.sum().item()) * hl
        best = min(sizes, key=sizes.get)
        h_iid = _h(z) + (1 - z) * _h(plus / max(plus + minus, 1e-12))
        e.update(lzma_bytes_layout0=sizes[0], lzma_bytes_layout2=sizes[2], best_layout=best,
                 bits_per_weight=sizes[best] * 8 / reach, iid_bits_per_weight=h_iid,
                 structure_ratio=(sizes[best] * 8 / reach) / max(h_iid, 1e-9))
        return e

    # ---------------------------------------------------------------- rules
    def evaluate(self, e):
        stage_hist = [h for h in self.history if h.get("stage") == e["stage"] and "val_loss" in h]
        if "val_loss" in e:
            best = min([h["val_loss"] for h in stage_hist] + [e["val_loss"]])
            e["val_loss_best_stage"] = best
            e["val_loss_vs_best"] = e["val_loss"] / best if best > 0 else 1.0
        g = [(h["superbatch"], h["gamma_mean"]) for h in stage_hist if h.get("gamma_mean") is not None][-4:]
        if e.get("gamma_mean") is not None and len(g) >= 3:
            g.append((e["superbatch"], e["gamma_mean"]))
            xs, ys = np.array([x for x, _ in g], float), np.array([y for _, y in g], float)
            slope = np.polyfit(xs, ys, 1)[0]
            total = getattr(self.args, "s1_sb" if e["stage"] == 1 else "s2_sb", e["superbatch"])
            # growth taken proportional to the learning rate, which decays linearly to 0: half the
            # remaining superbatches at the current rate
            e["gamma_mean_projected"] = e["gamma_mean"] + max(slope, 0.0) * 0.5 * (total - e["superbatch"])
        speeds = [h["pos_per_s"] for h in self.history if h.get("pos_per_s")]
        if speeds and e.get("pos_per_s"):
            e["speed_vs_median"] = e["pos_per_s"] / float(np.median(speeds))
        fired = []
        for name, (level, metric, cmp, thr, from_sb, why) in self.rules.items():
            v = e.get(metric)
            if v is None or e["superbatch"] < from_sb:
                self.streak[name] = 0
                continue
            hit = v > thr if cmp == ">" else v < thr
            self.streak[name] = self.streak.get(name, 0) + 1 if hit else 0
            if hit and self.streak[name] >= CONSECUTIVE.get(name, 1):
                fired.append({"rule": name, "level": level, "metric": metric, "value": v,
                              "threshold": f"{cmp} {thr}", "explanation": why})
        e["status"] = "STOP" if any(f["level"] == "stop" for f in fired) else ("WARN" if fired else "OK")
        e["fired"] = [f["rule"] for f in fired]
        return fired

    def after_superbatch(self, stage, sb, train_loss, lr, wdl, pos_s, grad_norms=None, nonfinite=False):
        """Measure, log, apply the rules. Returns "OK", "WARN" or "STOP" (STOP files written)."""
        t0 = time.time()
        e = self.measure(stage, sb, train_loss, lr, wdl, pos_s, grad_norms or {}, nonfinite)
        fired = self.evaluate(e)
        e["health_seconds"] = round(time.time() - t0, 2)
        self.history.append(e)
        with open(os.path.join(self.out, "health.jsonl"), "a") as f:
            f.write(json.dumps(e) + "\n")
        self.write_summary()
        if fired:
            print("health " + e["status"] + ": " + "; ".join(
                f"{f['rule']} ({f['metric']} = {_fmt(f['value'])} {f['threshold']})" for f in fired), flush=True)
        if e["status"] == "STOP":
            self.alarm(fired, e)
        return e["status"]

    # ---------------------------------------------------------------- reports
    COLS = ["stage", "superbatch", "train_loss", "val_loss", "val_loss_vs_best", "gamma_mean", "gamma_max",
            "step_neuron_frac", "linear_frac_mean", "dead_neuron_frac", "flip_frac", "export_gap_median_cp",
            "bits_per_weight", "structure_ratio", "pos_per_s", "status"]

    def table(self, rows):
        out = ["| " + " | ".join(self.COLS) + " |", "|" + "---|" * len(self.COLS)]
        for r in rows:
            out.append("| " + " | ".join(_fmt(r.get(c)) for c in self.COLS) + " |")
        return "\n".join(out)

    def write_summary(self):
        last = self.history[-1]
        lines = [f"# Bot A training health: {last['status']}", "",
                 f"Run `{self.out}`, HL {self.model.hidden}, stage {last['stage']} superbatch {last['superbatch']}, "
                 f"updated {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}.", ""]
        if last.get("fired"):
            lines += ["Rules firing now: " + ", ".join(last["fired"]), ""]
        lines += [self.table(self.history[-25:]), ""]
        with open(os.path.join(self.out, "HEALTH.md"), "w") as f:
            f.write("\n".join(lines))

    def alarm(self, fired, e, extra=None):
        info = {"run": self.out, "hidden": self.model.hidden, "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
                "stage": e.get("stage"), "superbatch": e.get("superbatch"), "fired": fired, "last": e,
                "history": self.history, "args": vars(self.args), "rules": self.rules,
                "env": {"torch": torch.__version__, "python": platform.python_version(),
                        "device": str(self.dev),
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}
        info.update(extra or {})
        with open(os.path.join(self.out, "STOP.json"), "w") as f:
            json.dump(info, f, indent=1, default=str)
        md = [f"# STOP: Bot A training bug detected", "",
              f"**Do not continue this training.** The health monitor stopped `{self.out}` "
              f"(HL {self.model.hidden}) at stage {e.get('stage')} superbatch {e.get('superbatch')}, "
              f"{info['time_utc']} UTC. The trainer exited with code {EXIT_STOP}; the pipeline does not start "
              "any further GPU work. Destroy the droplet once the logs are on Hugging Face.", "",
              "## What fired", ""]
        for f in fired:
            v = f.get("value")
            md.append(f"- **{f['rule']}** ({f.get('level', 'stop')})"
                      + (f": `{f['metric']}` = {_fmt(v)}, rule {f['threshold']}" if "metric" in f else "")
                      + f". {f['explanation']}")
        md += ["", "## Recent superbatches", "", self.table(self.history[-20:]) if self.history else "(none)", "",
               "## All measurements of the last superbatch", "", "```json", json.dumps(e, indent=1, default=str), "```",
               "", "## Training settings", "", "```json", json.dumps(vars(self.args), indent=1, default=str), "```", "",
               "STOP.json next to this file has every measurement of every superbatch, the rules and the "
               "environment; health.jsonl and train_log.jsonl the raw logs.", ""]
        with open(os.path.join(self.out, "STOP.md"), "w") as f:
            f.write("\n".join(md))
        print(f"health: STOP written to {os.path.join(self.out, 'STOP.md')}", flush=True)


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.3g}"
        return f"{v:.4g}"
    return str(v)
