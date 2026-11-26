# Bot A (wide ternary NNUE): context, changes, and how to tell if training goes wrong

This file is written for a Claude session that has **none** of the history behind it. It explains the
project, what went wrong in the first H100 run, what was changed (commit `09f4027` on `main`), how the
cloud pipeline works, and above all **how to read the training measurements to decide whether a
run is healthy, and how to debug it when it is not**.

Ground rules for you, the reader:
- You cannot reach the droplet. The user gives you files downloaded from the private Hugging Face
  results repo (paths in section 6). Ask for the specific files you need (section 12).
- The GitHub token is read-only on purpose: the code that runs on the droplet is exactly the code in
  the repo. Any fix you propose has to be committed and pushed by the user, then the pipeline is
  relaunched. Never suggest editing code on the droplet.
- H100 time is paid from a limited budget. One full run costs ~8–10 h. When in doubt, **stop** the run
  (destroy the droplet) rather than let it continue: the logs are already on Hugging Face.

---

## 1. The project in brief

- **Competition:** FIDE & Google Efficient Chess AI Challenge (Kaggle). A submission is
  `submission.tar.gz` = `e.7z` (the engine binary, 7z-compressed, network embedded) + `main.py`, and
  must be **≤ 65,536 bytes (64 KiB)** after compression. RAM limit 5 MiB; 10 s per game + 0.1 s delay.
- **Reference ("linrock"):** the strongest public entry. Cfish alpha-beta search + an NNUE with
  **HL 64** hidden neurons per perspective, 8-bit weights, SCReLU activation, trained with bullet on
  ~22 B Stockfish/lc0-scored positions. His submission: 65,497 B. His engine alone (all-zero network):
  36,397 B. His network inside the 7z payload: 29,100 B.
- **Bot A (this experiment):** same engine, same data, same schedule, but the feature transformer is
  **ternary** ({−1, 0, +1} × one scale γ per neuron) instead of 8-bit. Ternary weights cost ~1–1.6
  bits instead of ~5 after compression, so the same ~29 KB can hold a **wider** layer (HL ~175–265
  instead of 64). **Research question: does a 3–4× wider ternary layer beat linrock's 8-bit HL 64?**
- Code: `minifish/wide_ternary/` (trainer `train/`, engine `engine/`, tests `tests/`, tools at the
  top level). Cloud pipeline: `minifish/cloud/bota/`.

## 2. The network and the quantities you will see in the logs

### 2.1 Architecture
- Inputs: 768 = 2 colours (ours/theirs) × 6 piece types × 64 squares, with horizontal king mirroring.
  Some inputs can never be active (pawns on ranks 1/8, our king on files E–H after mirroring), so each
  neuron has **704 reachable weights**.
- Feature transformer (FT): 768 → HL, shared by both perspectives. Output: 2·HL → 1.
- Activation **SCReLU**: `clamp(a, 0, 1)²`, where `a` is the neuron's accumulator.
- Loss: `mean |sigmoid(pred) − target|^2.6`, target = `wdl·result + (1−wdl)·sigmoid(score/340)`.
  Typical values: 0.012–0.02. Lower is better.

### 2.2 The ternary quantizer (per hidden neuron i), in `train/model.py`
```
latent weights W[i, j]          float32, trained by AdamW
delta_i = 0.75 · mean_j |W[i, j]|                      (over reachable j)
Wq[i, j] = sign(W[i, j]) · (|W[i, j]| > delta_i)       in {−1, 0, +1}
gamma_i  = mean |W[i, j]| over the surviving j          (the neuron's scale)
forward:  W_eff = Wq · gamma_i                          (straight-through gradient to W; gamma not detached)
accumulator a_i = gamma_i · s_i + b_i,   s_i = sum of Wq[i, j] over the active inputs (an integer)
```

### 2.3 Why γ is THE number to watch
The activation saturates at `a = 1`. With weights of size γ, a neuron needs about **1/γ** units of
input sum to go from 0 to saturated. The engine stores exactly that as an integer:
**T_i = round(1/γ_i)**, the number of distinct activation steps (clamped to [1, 255]).

| γ | T = round(1/γ) | what the neuron can express |
|---|---|---|
| 0.05 | 20 | 21 levels: a smooth, informative feature (healthy) |
| 0.13 | 8 | linrock-like scale (his median γ-equivalent) |
| 0.25 | 4 | coarse |
| 0.5 | 2 | 3 levels: very coarse |
| ≥ 2/3 | **1** | **only 0 or 1: a step function ("step neuron")** |
| 3.0 (HL320 mean) | 1 | a single active piece flips the neuron fully on |

A network made of step neurons is a crude piece counter: it compresses extremely well and plays badly.
**Reference values from linrock's float network** (γ-equivalent computed the same way on his trained
FT weights): median **0.13**, mean **0.18**, max **0.95**; mean |w| 0.112; 49% of weights below δ.

### 2.4 Export (what the C engine runs), `train/export.py`
- `T_i = round(1/γ_i)` clamped to [1, 255]; `β_i = round(b_i/γ_i)`; output weights folded as
  `v_i = w_i · min(γ_i, 1)²` (SCReLU), stored int8 `q_i = round(S·v_i)`, `S = 127 / max|v|`.
- File `.wtn`: header (T, β, q: 6 bytes per neuron) + bit planes. **Layout 0**: separate +1 and −1
  bitmaps. **Layout 2**: nonzero bitmap + 1 sign bit per nonzero weight (usually ~5–12% smaller after
  7z). The pipeline builds both and keeps the smaller.
- **Export gap:** `|integer engine eval − float network eval|` in centipawns, caused by rounding T, β
  and the int8 output. Healthy: a few to a few tens of cp.

### 2.5 Zero fraction and entropy
- **z (zero_fraction):** fraction of ternary weights that are 0. With δ = 0.75·mean|W| it typically
  sits around 0.3–0.55. It is set by the shape of the latent weight distribution, so on its own it
  says little (HL320 had a perfectly normal-looking 0.477).
- **H(z) (`entropy_bits` in `train_log.jsonl`):** bits per weight an ideal coder needs if weights were
  independent and signs balanced: `H(z) = h(z) + (1 − z)`, with `h` the binary entropy. Range ~1.45–1.585.
  **It did not reveal the HL320 bug** (it stayed at 1.52 the whole run) because it ignores sign
  imbalance and structure.
- **iid_bits_per_weight (health):** the same with the real sign balance:
  `h(z) + (1 − z)·h(p₊)`, p₊ = share of +1 among the nonzeros.
- **bits_per_weight (health):** the network file compressed with LZMA (a proxy for 7z), in bits per
  reachable weight (headers included).
- **structure_ratio = bits_per_weight / iid_bits_per_weight.** Around 0.9–1.05 means the weight
  pattern is close to random (normal early in training). Well below 1 means highly repetitive weights.
  A trained network can legitimately be somewhat structured, but **the collapsed HL320 net was at 0.62
  (0.87 bits vs 1.41)**. A low ratio together with high γ or step neurons means collapse, not
  learning. This matters for the size: a collapsed network looks like it fits in 64 KiB at a large
  HL, and a healthy one would not.
- **sign_skew = |p₊ − p₋| / (p₊ + p₋).** Healthy: close to 0 (0.01–0.1). HL320: **0.52** (−1 weights
  outnumbered +1 about 3 to 1; our-king weights were 68% −1 and 2% +1).

## 3. What went wrong in the first H100 run (HL 320, Nov 2026)

Settings: HL 320, peak LR 2.5× linrock's (0.00375), latent ternary weights **never clipped**, 220
superbatches (SB; 1 SB = 6,104 batches × 16,384 positions ≈ 100 M positions, ~2.2 min on the H100),
~10 h. Result: lost **0–9–1** to linrock in a 10-game match at the Kaggle time control.

`train_log.jsonl` of that run:

| SB | train loss | γ mean | γ max |
|---|---|---|---|
| 1 | 0.01242 | 0.63 | 2.8 |
| 3 | **0.01210 (best of the whole run)** | 1.57 | 6.5 |
| 5 | 0.01276 | 2.12 | 8.5 |
| 8 | 0.01592 | 2.20 | 8.9 |
| 100 (end of stage 1) | ~0.016 | 2.38 | 11.8 |
| 220 (end) | 0.01710 | 3.04 | 26.3 |

Mechanism: AdamW moves every latent weight by up to ~lr per step regardless of gradient size. Nothing
bounded the latent weights, so their magnitude (and therefore γ) grew. Once γ passed ~2/3, neurons
became 0/1 steps. A saturated or dead clamp passes no gradient, so the network could not recover, and
the loss got worse for the remaining ~9.8 h.

The health monitor (added afterwards) run on that final checkpoint gives the **collapsed reference
row** used throughout this guide:

| metric | collapsed HL320 | healthy (CPU test run, 3 SB, HL 128) |
|---|---|---|
| gamma_mean / gamma_median / gamma_max | 3.04 / 2.98 / 26.3 | 0.11 / 0.12 / 0.20 |
| step_neuron_frac (γ ≥ 2/3) | **0.947** | 0 |
| latent_absmax / latent_absmean | 87.3 / 2.20 | 0.40 / 0.087 |
| linear_frac_mean (0 < a < 1) | **0.0067** | 0.69 |
| saturated_frac_mean (a ≥ 1) | 0.021 | 0.018 |
| dead_neuron_frac (never active) | 0.081 | 0 |
| step_activation_neurons | 278 of 320 | 0 |
| ft_bias_at_clip_frac | 0.64 | 0 |
| zero_fraction / sign_skew | 0.477 / **0.52** | 0.345 / 0.015 |
| bits_per_weight / iid_bits / structure_ratio | 0.87 / 1.41 / **0.62** | 1.55 / 1.58 / 0.98 |
| export_gap median / p95 (cp, fixed fold) | 114 / 505 | 17 / 47 |
| val_loss float / integer | 0.0175 / 0.0212 | (tiny run, not comparable) |

Read the collapsed row this way: γ is huge, 95% of neurons are steps, almost no activation is in the
linear range (97% of the time a neuron is off, 2% fully on), 64% of the FT biases are pinned at the
±1.98 clip (the network is trying to set thresholds for step neurons), the weights are lopsided toward
−1, and they compress far below their entropy.

A second, separate bug: the export folded the output weights as `w·γ²` while the neuron's output was
capped at 1. With γ up to 26, engine evals came out around ±100,000 cp (far past mate scores), so the
original HL320 engine played almost blind. That is fixed (`min(γ, 1)`), and the fixed engine beat the
original export 4–0, but the network itself was still collapsed.

## 4. What changed (commit `09f4027`) and why

| file | change | why |
|---|---|---|
| `wide_ternary/train/model.py` | latent ternary weights clipped to ±`ft_clip` (default **1.0**) after every step; new `accumulators()` method | bounds γ ≤ 1 so it can never run away; `accumulators()` lets the monitor see pre-activations |
| `wide_ternary/train/train.py` | `--ft-clip`; `--stop-after-sb N`; health monitor after every SB (`--health on/off`, `--health-val`, `--health-rules`); **exit code 42** on a health STOP | pilots that are literally the first N SB of the real run (resumable); automatic stop on a bug |
| `wide_ternary/train/health.py` | **new**: the health monitor (section 5) | catch the HL320 failure after 1–2 SB instead of 220 |
| `wide_ternary/train/export.py` | fold uses `min(γ, 1)`; `torch_int_forward(..., p=)`; LZMA size fallback | the export bug above; reuse an integerized net; size when 7z is missing |
| `wide_ternary/train/prune.py` | **new**: remove zero-output neurons (lossless) or the least important ones | make a trained net fit 64 KiB without retraining |
| `wide_ternary/hl_search.py` | **new**: HL choice from real pilots (section 7) | the old pilot (fixed HL 192/224/256, "largest that fits") picked HL320 from a collapsed net |
| `wide_ternary/finalize.py` | **new**: final submission ≤ 64 KiB, bit-exact test, match engine | guarantee a valid Kaggle file at the end |
| `wide_ternary/level0/get_data.sh` | `ONLY=...` subset download | fetch the pilot's data file first |
| `cloud/hf_sync.py` | `--put LOCAL=PATH` | upload the alarm file immediately |
| `cloud/bota/` | **new pipeline**: `launch.sh`, `droplet.sh`, `README.md` | Bot A only, one command, alarm |
| default LR | `BOTA2_TRAIN_ARGS="--lr-mult 1"` (was 2.5) | CPU evidence below |

**Learning-rate evidence** (CPU, sample data, HL 256, batch 4,096, 3,300 Adam steps; early training
only, never verified on a full GPU run):

| config | loss | γ mean | γ max |
|---|---|---|---|
| 2.5× LR, no clip (the HL320 recipe) | 0.0135 | 0.31, rising | 0.76, rising |
| 2.5× LR, clip 1.0 | 0.0135 | 0.29, rising | 0.61 |
| **1× LR, clip 1.0 (new default)** | **0.0121** | **0.17** | 0.48, slowly rising |

The no-clip run follows the H100 trajectory (0.63 at 6,100 steps), so it reproduces the bug. The clip
alone bounds γ but does not fix the loss; the 2.5× LR was the driver. At 1× γ settles near linrock's
0.18. **Open question:** γ max was still creeping up at 1× after 3,300 steps (a full run has 1.3 M
steps). The monitor's `gamma_max_high` and `gamma_trend` warnings exist for exactly that.

## 5. The health monitor: every measurement, healthy range, and what a bad value means

Written once per SB to `health.jsonl` (one JSON line), summarized in `HEALTH.md` (last 25 SB), on a
fixed validation set: the first 65,536 positions of the current stage's first data file (S1 iter-1 in
stage 1, S2 iter-1 in stage 2). "Healthy" ranges below come from linrock's network, CPU test runs
and the logic of the architecture. **No healthy full H100 run exists yet: the first good run is the
real calibration.** Treat the ranges as expectations, not certainties.

### γ and the latent weights
| field | meaning | healthy (expected) | bad sign, and why |
|---|---|---|---|
| `gamma_mean` | mean per-neuron scale | 0.05–0.3 (linrock 0.18) | > 0.5 STOP: neurons are getting coarse; HL320 was 0.63 after SB 1 |
| `gamma_median`, `gamma_p99` | distribution | median ≈ mean; p99 < 0.8 | p99 near 1: a tail of neurons heading to steps |
| `gamma_max` | largest scale | < 0.9 (linrock 0.95) | > 0.9 WARN; with the clip it cannot pass 1.0, so a max pinned at ~1.0 means neurons are sitting at the clip |
| `gamma_min`, `tiny_gamma_frac` | smallest scale; share with γ < 1/255.5 | tiny_gamma_frac ≈ 0 | many tiny γ: neurons whose latent weights shrank to nothing (dead); T clamps to 255 |
| `step_neuron_frac` | share of neurons with γ ≥ 2/3 (T = 1) | 0 | > 0.02 WARN, > 0.10 STOP. HL320: 0.947 |
| `gamma_mean_projected` | γ mean at the end of the stage at the recent rate (×0.5 for the decaying LR), from SB 10 | < 0.5 | > 0.5 WARN: the run is drifting toward collapse; consider a lower LR or `--ft-clip 0.5` next time |
| `latent_absmax`, `latent_absmean` | size of the trained latent weights | absmax ≤ 1.0 (clip), absmean ~0.05–0.3 | absmax = 1.0 is normal for a few weights; HL320 (no clip): 87 |
| `latent_at_clip_frac` | share of surviving latent weights at ±ft_clip | < 0.1 | > 0.3 WARN: Adam keeps pushing weights outward; γ is being held only by the clip and the network is fighting it. Usually LR too high |

### Ternary pattern
| field | meaning | healthy | bad sign |
|---|---|---|---|
| `zero_fraction` | z | 0.3–0.55 | < 0.15 or > 0.8: odd latent distribution (check δ factor, init) |
| `plus_frac`, `minus_frac`, `sign_skew` | sign balance | skew < 0.15 | skew > 0.3: lopsided neurons (HL320: 0.52); they compress too well and are often counters |
| `flip_frac` | share of ternary weights that changed since the previous SB (`null` on the first SB after a start/resume) | ~0.05–0.15 early, decreasing as LR decays | < 1e-6 WARN (frozen: no learning); > 0.3 late in a stage: unstable |

### Activations (on the validation positions, both perspectives)
| field | meaning | healthy | bad sign |
|---|---|---|---|
| `linear_frac_mean` | share of (neuron, position) pairs with 0 < a < ceiling | ~0.3–0.8 (CPU test 0.69) | < 0.01 STOP (HL320: 0.0067): neurons only switch on/off |
| `saturated_frac_mean` | share with a ≥ ceiling | small (0.01–0.2) | large: neurons stuck on |
| `dead_neuron_frac` | share of neurons never active on any validation position | ~0 | > 0.2 WARN, > 0.5 STOP: wasted width (and wasted bytes) |
| `step_activation_neurons` | neurons active but in the linear range < 0.5% of the time | 0 | HL320: 278 of 320 |

### Loss and eval
| field | meaning | healthy | bad sign |
|---|---|---|---|
| `train_loss` | mean training loss of the SB | falls fast in the first SB, then slowly. In stage 2 it moves with the wdl ramp and the new data, so do not compare it across stages | rising for several SB in stage 1 while LR decays |
| `val_loss` | validation loss with a score-only target (comparable across SB) | decreasing in stage 1; may jump at the start of stage 2 (new data, new val set) | — |
| `val_loss_best_stage`, `val_loss_vs_best` | ratio to the best in this stage | ≤ ~1.02 | > 1.03 for 2 SB WARN; **> 1.10 for 2 SB STOP** (HL320: 0.0145 / 0.0121 = 1.20 at SB 6) |
| `val_loss_wdl` | val loss with the current wdl target | close to val_loss | — |
| `val_corr` | correlation of the prediction with the target | rising, ~0.7–0.9 | falling: learning broke |
| `eval_abs_median_cp` | median |eval| in cp | ~100–400 | ≫ 1000: eval scale broken |
| `export_gap_median_cp`, `export_gap_p95_cp` | integer engine vs float network | median < 50 | > 50 WARN, > 200 STOP. A slow rise over a healthy run is possible as evals grow (`--export-aware` trains through the roundings; it cut 40 → 3 cp in a unit test) |
| `val_loss_int` | val loss of the integer network | ≈ val_loss | much worse than val_loss: the engine is weaker than the trained net (HL320: 0.0212 vs 0.0175) |

### Size proxy
| field | meaning | healthy | bad sign |
|---|---|---|---|
| `lzma_bytes_layout0/2`, `best_layout` | LZMA size of the network file | — | — |
| `bits_per_weight` | LZMA bits per reachable weight | ~1.0–1.6 | far below 1.0 with high γ: collapse (HL320: 0.87) |
| `iid_bits_per_weight` | entropy with the real z and sign balance | 1.4–1.585 | — |
| `structure_ratio` | bits / iid | 0.75–1.05 | < 0.65 WARN (HL320: 0.62). Below ~0.75 together with any γ/step warning: treat as collapse |

### Optimization and speed
| field | meaning | healthy | bad sign |
|---|---|---|---|
| `grad_norm_ft_weight`, `grad_norm_ft_bias`, `grad_norm_out_weight`, `grad_norm_out_bias` | gradient norms of the SB's last batch | small, stable, slowly decreasing | → 0 for the FT (dead or saturated neurons pass no gradient); spikes of 10× (instability) |
| `nonfinite` | NaN/Inf anywhere | 0 | 1 STOP |
| `out_absmax`, `out_at_clip_frac`, `ft_bias_at_clip_frac` | output weights / FT biases at the ±1.98 clip | small | > 0.2 output at clip WARN; FT biases at clip (HL320: 0.64) mean thresholds for step neurons |
| `pos_per_s`, `speed_vs_median` | throughput | H100 at HL 320 ≈ 754 k/s (expect more at smaller HL) | < 0.5× median WARN: data stream (zstd) or GPU throttling |
| `health_seconds` | cost of the check | < 5 s | — |
| `status`, `fired` | OK / WARN / STOP and the rules that fired | OK | — |

`train_log.jsonl` (one line per SB) repeats a few of these: `loss`, `lr`, `wdl`, `pos_per_s`,
`zero_fraction`, `entropy_bits` (= H(z) with balanced signs), `gamma_min/mean/max`, and
`T_max = round(1/γ_min)`. A huge `T_max` only means one neuron has a tiny γ (it is clamped to 255);
it is not the HL320 signal. `gamma_mean` is.

## 6. The rules (defaults in `train/health.py`, `DEFAULT_RULES`)

| rule | level | metric | fires when | from SB |
|---|---|---|---|---|
| nonfinite | STOP | nonfinite | > 0 | 1 |
| gamma_mean_high | STOP | gamma_mean | > 0.5 | 1 |
| step_neurons | STOP | step_neuron_frac | > 0.10 | 1 |
| loss_rising | STOP | val_loss_vs_best | > 1.10, 2 SB in a row | 3 |
| export_gap | STOP | export_gap_median_cp | > 200 | 2 |
| dead_neurons | STOP | dead_neuron_frac | > 0.50 | 2 |
| collapsed_activations | STOP | linear_frac_mean | < 0.01 | 3 |
| data_check | STOP | validation records | broken pieces/kings/results/scores | start of a stage |
| gamma_max_high | WARN | gamma_max | > 0.9 | 1 |
| step_neurons_warn | WARN | step_neuron_frac | > 0.02 | 1 |
| latent_at_clip | WARN | latent_at_clip_frac | > 0.30 | 2 |
| dead_neurons_warn | WARN | dead_neuron_frac | > 0.20 | 2 |
| export_gap_warn | WARN | export_gap_median_cp | > 50 | 2 |
| loss_flat | WARN | val_loss_vs_best | > 1.03, 2 SB in a row | 3 |
| output_at_clip | WARN | out_at_clip_frac | > 0.20 | 2 |
| frozen | WARN | flip_frac | < 1e-6 | 3 |
| structure_low | WARN | structure_ratio | < 0.65 | 2 |
| gamma_trend | WARN | gamma_mean_projected | > 0.5 | 10 |
| slow | WARN | speed_vs_median | < 0.5 | 3 |

The SB numbers count within the stage. Thresholds can be overridden without a code change:
`--health-rules rules.json` (in `BOTA2_TRAIN_ARGS`) with entries like
`{"export_gap": ["stop", "export_gap_median_cp", ">", 400.0, 2, "explanation"]}`.

**WARN does not stop anything.** It is your job to read WARNs: several warnings at once (for example
`gamma_max_high` + `latent_at_clip` + `structure_low`) are the HL320 pattern forming slowly and
justify stopping by hand.

## 7. How the pipeline runs, and where every file is

### 7.1 Order of steps (`cloud/bota/droplet.sh`; each step's log is `logs/bota-logs/<step>.log`)
1. `system`, `code` (clone; refuses a clone without the clip fix and the monitor), then in parallel:
   `images`, `data-pilot` (S1 iter-1 + S2 iter-1) → `data-all` (the other 20 files), `claude`.
2. `gpu-check`.
3. `hl-search` (`wide_ternary/hl_search.py`), started as soon as images + pilot data are there:
   - engine cost E(h) = submission with an all-zero network, measured at 256 and 320 (least squares);
   - guess: largest multiple of 16 with E(h) + h·(704·1.35/8 + 4) ≤ 65,536 − 1,024 (≈ HL 224);
   - **pilot**: the first 8 SB of the real run at that HL, health-monitored (a STOP ends everything);
   - export both layouts, build the real submission with the smaller one: c = (S − E)/h bytes/neuron;
   - drift ρ: fit LZMA bits/weight vs ln(SB) over the pilot, project to SB 220, ρ = b_end/b_now in
     [1, 1.10]; a pilot with warnings in `gamma_max_high`, `step_neurons_warn`, `structure_low` or
     `latent_at_clip` gets ρ = 1.10 (its compression is not trusted);
   - regression: projected final size P(h) = E(h) + ρ·c(h)·h, c(h) a line through the pilots → next HL
     (≤ 64 neurons beyond the measured range);
   - second pilot, refit, final HL; if within 16 of a pilot, the full run **resumes from that pilot**.
4. `train-hl<HL>-seed1`: full training (stage 1: 100 SB, peak LR 0.0015·mult, weight decay 0.01;
   stage 2: 120 SB, peak 0.000125·mult, no weight decay, wdl 0 → 0.1; LR decays linearly to 0 within
   each stage; output layer and FT bias clipped to ±1.98, latent ternary weights to ±1.0).
5. `final-hl<HL>-seed1` (`wide_ternary/finalize.py`): remove zero-output neurons (lossless), export,
   real submission; if over 64 KiB, prune the least important neurons (up to 3 rounds); bit-exact
   test on 300 positions; full-UCI match engine.
6. Final upload; `STATUS.txt` ends with `ALL DONE, nothing failed` or `STOPPED by an alarm: ...`.

Timing: setup + pilots ≈ 1 h (pilots overlap the download), full run ≈ 8–10 h at 2–2.7 min per SB
(`HL_SEARCH.md` prints a projection), finalize ≈ 10 min.

### 7.2 Files on Hugging Face (`<HF_RESULTS_REPO>/<RUN_ID>/`, RUN_ID = `bota-YYYYMMDD-HHMM`)
```
STOP.md, STOP.json, STATUS.txt           <- only when an alarm fired (uploaded at once)
logs/bota-logs/
  STATUS.txt                             step timeline: started / OK / FAILED / HEALTH STOP / ALARM
  droplet.log                            everything the pipeline printed
  <step>.log                             system, code, images, data-pilot, data-all, gpu-check,
                                         hl-search, train-hl<HL>-seed1, final-hl<HL>-seed1
  hf_sync.log, STOP.md, STOP.json
minifish/wide_ternary/results/bota/
  HL_SEARCH.md, hl_search.json           every pilot's health and size, regression, decisions
  builds.log, exports.log, size/<...>/sizes.json
  hl<HL>-seed1/
    HEALTH.md                            current health summary (last 25 SB)
    health.jsonl                         every measurement, every SB  <- the main debugging file
    train_log.jsonl                      loss, lr, γ per SB
    args.json                            training arguments
    latest.pt                            last checkpoint (weights + Adam state), every SB
    stage1-sb10.pt, stage1-sb20.pt, ...  every 10 SB; stage1-final.pt, stage2-final.pt
    pilot.layout0.wtn/.json, pilot.layout2.wtn/.json   pilot exports (if it was a pilot)
    STOP.md, STOP.json                   if the monitor stopped this run
    final/  FINAL.md, final.json, finalize.log, submission.tar.gz, net.wtn, stockfish-bench,
            clean.prune.json, pruned<k>.prune.json, STOP.md (if the final check failed)
```
Uploads happen every 5 min, so the newest SB may be missing. Exit code 42 means a deliberate STOP: the health
monitor (training or pilot) or `finalize.py` (size or bit-exact failure); any other non-zero code is a crash.

## 8. Diagnosis playbook

Start with `STOP.md` if there is one, else `HEALTH.md`; then `health.jsonl` for trends.

| symptom (fields) | likely cause | what to do |
|---|---|---|
| `gamma_mean` > 0.5, `step_neuron_frac` high, `linear_frac_mean` → 0, `structure_ratio` < 0.65, `sign_skew` > 0.3, FT biases at clip | **the HL320 collapse**: latent weights grew too large | lower LR (`--lr-mult 0.5`), tighter clip (`--ft-clip 0.5`), check that `args.json` really has `ft_clip` 1.0 and `lr_mult` 1 |
| `latent_at_clip_frac` > 0.3, `gamma_max` ≈ 1.0, but loss fine | clip active, network wants larger weights | watch; if `val_loss` stalls, lower LR; a smaller clip makes it worse |
| `val_loss_vs_best` > 1.10 with γ normal | LR too high / instability, or bad data region | look at `grad_norm_*` spikes and `train_loss` per SB; lower LR; check `data-*.log` and the data check |
| `val_loss` flat from SB 1 and `flip_frac` ~0 | not learning (LR 0? frozen?) | check `lr` in `train_log.jsonl`, `args.json` |
| `dead_neuron_frac` high | neurons pushed permanently off (bias, or latent weights → 0) | check `tiny_gamma_frac`, `ft_bias_at_clip_frac`; lower LR; consider less weight decay |
| `nonfinite` = 1 | NaN/Inf | check `grad_norm_*` before it; lower LR |
| `export_gap_median_cp` high, γ normal | export rounding (T, β small), or an export bug | compare `val_loss_int` vs `val_loss`; if γ < 1/255 for many neurons, T is clamped; `--export-aware` in training |
| `data_check` STOP | corrupt or partly downloaded data, decoder bug | `data-pilot.log` / `data-all.log`, file sizes; redownload |
| `slow` WARN, `pos_per_s` dropping | zstd stream stalls, disk, GPU throttling | `nvidia-smi` lines in STOP.md; `droplet.log` |
| STALL alarm (no log for 30 min) | hang (data, GPU, deadlock) | the step log's last lines in STOP.md |
| `hl-search` picks a small HL / `rho` = 1.10 | warnings during the pilot, or compressibility rising | read `HL_SEARCH.md` "Decisions"; if the pilots were healthy and ρ comes from the drift fit, that is expected caution |
| `final` STOP: over 64 KiB after pruning | projection too optimistic (trained net compresses worse than the pilot) | `final.json` rounds; rerun finalize with more pruning, or retrain at a smaller HL (`BOTA2_HL`) |
| `final` STOP: bit-exact test failed | engine ≠ network: a real export/engine bug | `finalize.log` tail; reproduce locally (section 9) before any retraining |
| `FAILED (exit N)` without 42 | crash (Python traceback, docker, disk) | the step's log tail in STOP.md |

When a run is healthy but the final bot is weak, it is not a bug; it is the research answer, and the
user will measure it with local matches against linrock.

## 9. Reproducing and checking things locally (the user's laptop, no GPU)

From `minifish/wide_ternary` (containers via `./run.sh cpu` = CPU PyTorch image `minifish-train`,
`./run.sh build` = clang/7z/zopfli image; sample data in `minifish/training/data`, mounted as `/data`):

```bash
# tiny CPU training with the monitor (seconds per SB)
./run.sh cpu python3 train/train.py --out results/dbg --hidden 128 --device cpu \
  --s1-data /data/UHO.pdist.iter-1.sample.bullet.bin \
  --s2-data /data/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-1.sample.bullet.bin \
  --batch-size 4096 --batches-per-sb 100 --health-val 8192 --stop-after-sb 5 --lr-mult 1
# reproduce the collapse on purpose (stops at SB 2 with exit 42 and STOP.md)
#   same command with --ft-clip 0 --lr-mult 20
# export a downloaded checkpoint and check its integer network
./run.sh cpu python3 train/export.py <run>/latest.pt --layout 2 --out <run>/x.wtn
./run.sh build bash scripts/build_engine.sh engine <run>/trace trace <run>/x.wtn
./run.sh cpu python3 tests/test_bitexact.py --engine <run>/trace/stockfish-trace --net <run>/x.wtn \
  --checkpoint <run>/latest.pt --positions 300
# real Kaggle submission size of a network
./run.sh build bash scripts/build_engine.sh engine <run>/sub submission <run>/x.wtn   # -> sizes.json
# unit tests (quantizer, gradients, decoder)
./run.sh cpu python3 tests/test_train_parts.py
```
To measure any checkpoint with the monitor, use `health.HealthMonitor(...)` with `set_stage(1, [file])`
and `measure(...)` (that is how the collapsed reference row in section 3 was produced).

## 10. Relaunching after an alarm

1. Decide the fix (settings or code). Settings go in the user's `~/.config/minifish/droplet.env`:
   `BOTA2_TRAIN_ARGS` (e.g. `"--lr-mult 0.5 --ft-clip 0.5"`), `BOTA2_HL` (skip the search),
   `BOTA2_PILOT_SB`, `BOTA2_GUESS`, `BOTA2_MARGIN`, `BOTA2_SEEDS`, `STALL_MINUTES`,
   `AUTO_DESTROY_ON_STOP`. Code changes: the user commits and pushes.
2. Same droplet: on it, `rm /root/bota-state/STOPPED` and remove the broken run so nothing resumes from it:
   after a STOP in a **pilot**, remove the whole `/root/Chess/minifish/wide_ternary/results/bota`
   (the search would otherwise reuse the stopped pilot's `latest.pt` and `hl_search.json`); after a STOP
   in the **full run**, remove `results/bota/hl<HL>-seed1` and `/root/bota-state/hl-search.done` too if
   the width should be searched again. Then `launch.sh <ip>` (it pulls the new commit and skips finished
   steps). A new droplet starts clean: just `launch.sh <ip>`.
3. A resumed run continues from `latest.pt` **with the same weights**: never resume a run that a
   health STOP stopped, because its weights are the broken ones.

## 11. Known limitations and open questions

- No healthy full-length H100 run exists yet. All thresholds are calibrated on the collapsed HL320
  run, linrock's network and short CPU runs. The first healthy run's `health.jsonl` is the new
  reference; expect to adjust thresholds (especially `export_gap` and the `structure_ratio` warning).
- The LR finding (1× better than 2.5×) is from 3,300 CPU steps at batch 4,096, not a full run.
- The validation set's first 4 batches are also seen in training (the first 65,536 positions of the
  file). Negligible over 22 B positions, but val loss is not perfectly held out.
- The pilot measures compressibility after 8 of 220 SB; the drift factor (≤ 1.10) and the 1 KiB
  margin cover the change, and `finalize.py` prunes if the final net still overshoots.
- `gamma_trend` projects linearly; it may warn during normal early growth (it starts at SB 10 for
  that reason).

## 12. What to ask the user for

- Always: `STOP.md` (if any), `logs/bota-logs/STATUS.txt`, `HL_SEARCH.md`, and the run's `HEALTH.md`.
- For trends: `health.jsonl` and `train_log.jsonl` of the run (and of the pilots).
- For crashes: the failing step's `logs/bota-logs/<step>.log` (its tail is already in STOP.md).
- For size problems: `hl_search.json`, `final/final.json`, `final/finalize.log`.
- For code questions: the files named in section 4 (repo `minifish`, branch `main`).
