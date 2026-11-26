# Bot A on an H100 droplet: one command, with a bug alarm

Second cloud pipeline. It trains **only Bot A** (wide ternary NNUE), and it was built after the HL320 run
of November 2026 lost 10 H100 hours to a training bug that was visible after 2 superbatches.

```bash
~/Documentos/Chess/minifish/cloud/bota/launch.sh <droplet-ip>
```

Everything else is as in the first pipeline (`../README.md`): the same two computers, the same
settings file `~/.config/minifish/droplet.env` with the same GitHub and Hugging Face tokens, the same
SSH key, the same private results repo. Nothing new to create.

## What it does

| step | what | H100 time |
|---|---|---|
| `system`, `code` | packages, Docker + NVIDIA toolkit, scratch disk, clone `minifish` (only) | minutes |
| `images` ∥ `data-pilot` → `data-all` | 3 images; the pilot's data file (S1 iter-1, plus S2 iter-1) alone at full bandwidth, then the other 20 files in the background | the pilot starts after the first ~2 files |
| `hl-search` | `wide_ternary/hl_search.py` (below): guess → pilot → real submission size → regression → second pilot → HL | ~45–60 min, overlapping the download |
| `train-hl<HL>-seed1` | full training (100 + 120 superbatches), **resumed from its pilot** when the search chose a pilot's width | ~8–10 h |
| `final-hl<HL>-seed1` | `wide_ternary/finalize.py`: lossless cleanup, real submission ≤ 64 KiB (pruning only if needed), bit-exact test, match engine | ~10 min |

Results go to `https://huggingface.co/<HF_RESULTS_REPO>/tree/main/bota-<date>/` every 5 minutes:
`minifish/wide_ternary/results/bota/` (checkpoints, `health.jsonl`, `HEALTH.md`, `HL_SEARCH.md`,
`hl<HL>-seed1/final/submission.tar.gz` and `FINAL.md`) and `logs/bota-logs/` (every step's log, `STATUS.txt`).

## The alarm: `STOP.md`

If anything looks like a bug, the pipeline writes **`bota-<date>/STOP.md`** (and `STOP.json`) at the top
of the run folder on Hugging Face, uploaded immediately (not at the next 5-minute sync), and **starts no
further GPU work**. If you see it, destroy the droplet: nothing more will happen on it.

It fires on:
- **the training health monitor** (`wide_ternary/train/health.py`, after every superbatch, pilots included):
  - mean γ above 0.5;
  - more than 10% "step neurons" (γ ≥ 2/3, where the activation can only be 0 or 1);
  - validation loss 10% above the stage's best for 2 superbatches;
  - integer export more than 200 cp away from the trained network;
  - more than half the neurons dead, or under 1% of activations in the linear range;
  - NaN/Inf;
  - broken training data.
  The HL320 run would have been stopped after superbatch 1 or 2 (mean γ 0.63, step neurons).
- **a failed step**: setup, download, image build, pilot, training, export, build;
- **a stall**: a training step writes no log for `STALL_MINUTES` (30);
- **the final check**: a submission that cannot be made to fit 64 KiB, or a failed bit-exact test.

`STOP.md` has what fired and why, the recent superbatches (loss, γ, step neurons, activations, export
gap, compressibility, speed), every measurement of the last superbatch, the training settings and the
end of the failing step's log. `STOP.json` has every measurement of every superbatch. Those are the
files to give Claude.

Optional: `AUTO_DESTROY_ON_STOP=1` with `DO_TOKEN` (a DigitalOcean token with droplet read + delete)
destroys the droplet 10 minutes after the alarm is uploaded (cancel with `touch /root/KEEP` on it).
Without it, destroying is up to you, as before.

## How the width (HL) is chosen

`wide_ternary/hl_search.py`, all measurements real (`build_engine.sh submission`: stripped engine with
the network, 7z, zopfli `.tar.gz`, exactly the Kaggle file):

1. **Engine cost** E(h): the submission with an all-zero network, at 2+ widths (least squares; it falls
   from ~37.0 KB at HL 160 to ~36.4 KB at HL 320).
2. **Best guess**: largest multiple of 16 with E(h) + h × (704 × 1.35 / 8 + 4) ≤ 64 KiB − 1 KiB
   (1.35 bits per weight after 7z, between structured and i.i.d. ternary weights) → about HL 224.
3. **Pilot** at that width: the first 8 superbatches *of the real run* (same LR schedule, same run
   folder), watched by the health monitor. A STOP ends everything here (~20 min of H100, not 10 h).
4. **Measure**: export (smaller of layouts 0 / 2), real submission size S, network bytes per neuron
   c = (S − E) / h.
5. **Drift**: the monitor logs the network's LZMA bits/weight every superbatch; a fit
   b(sb) = a + k·ln(sb) projects it to superbatch 220, ρ = b_end / b_now in [1, 1.10]. **Health enters
   here**: a pilot that passes but is in the warning zone (γ max > 0.9, step neurons > 2%, weights
   compressing far below their i.i.d. entropy like the collapsed HL320 net, latent weights piling at the
   clip) gets ρ = 1.10. Collapsed networks compress artificially well, so their sizes are not trusted.
6. **Regression**: projected final size P(h) = E(h) + ρ·c(h)·h, c(h) a line through the measured
   pilots. Second width = largest multiple of 16 with P(h) ≤ 64 KiB − 1 KiB, at most 64 neurons beyond
   the measured range.
7. **Second pilot** there, refit with both points, final width. If it equals (or is within 16 of) a
   pilot, the full run resumes from that pilot's checkpoint.

`HL_SEARCH.md` shows every pilot (γ, step neurons, loss, sizes, ρ, projection), every decision and the
expected training time. After training, `finalize.py` measures again; if the trained network still
overshoots, it removes the least important neurons until it fits (lossy, reported in `FINAL.md`),
after first removing the neurons whose int8 output weights are zero (lossless: 15–45 per network so far).

## Settings (in `droplet.env`, all optional)

| variable | default | |
|---|---|---|
| `BOTA2_SEEDS` | `1` | `"1 2 3"` trains 3 seeds at the chosen HL (3× the time) |
| `BOTA2_HL` | empty | set it to skip the search (no pilot) |
| `BOTA2_TRAIN_ARGS` | `--lr-mult 1` | extra `train.py` arguments, for the pilots and the full run alike |
| `BOTA2_PILOT_SB` | `8` | pilot length in superbatches (~2 min each) |
| `BOTA2_GUESS` | `auto` | first pilot width |
| `BOTA2_MARGIN` | `1024` | bytes kept free below 64 KiB |
| `STALL_MINUTES` | `30` | |
| `AUTO_DESTROY` | `0` | destroy after a fully successful, uploaded run (needs `DO_TOKEN`) |
| `AUTO_DESTROY_ON_STOP` | `0` | destroy 10 min after an alarm (needs `DO_TOKEN`) |
| `UPLOAD_EVERY`, `DOWNLOAD_JOBS` | `300`, `8` | |

**Learning rate.** The first pipeline used 2.5× linrock's peak LR. On CPU, the same 3,300 steps at
2.5× gave γ mean 0.31 and rising (the H100 run reached 0.63 at 6,100 steps), and loss 0.0135. At 1×,
γ mean was 0.17 (linrock's float net: 0.18) and loss 0.0121. Hence `--lr-mult 1` by default.

## Before launching

1. Push `minifish` (the droplet clones GitHub). `launch.sh` warns if `wide_ternary/` or `cloud/` has
   changes that are not pushed. The droplet also refuses a clone without the clip fix and the monitor.
2. Create the GPU droplet as before (H100 × 1, AI/ML-ready image, the SSH computer's key).
3. `launch.sh <ip>`, then `launch.sh <ip> status`, which shows STATUS.txt, the latest `HEALTH.md` lines
   and any alarm.
4. On the web computer: the run folder on Hugging Face. `STOP.md` there means destroy.
   `logs/bota-logs/STATUS.txt` ending in `ALL DONE` and `final upload OK` means done: destroy.

After an alarm, to retry on the same droplet once the cause is fixed and pushed: delete
`/root/bota-state/STOPPED` (and the failed run folder if it should start over), then run
`launch.sh <ip>` again.
