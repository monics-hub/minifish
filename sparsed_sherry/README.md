# sparsed_sherry: Bot B (3:4 structured-sparse ternary NNUE)

Bot B is linrock's network with a **3:4 ternary** feature transformer ("Sherry"). In every block
of 4 consecutive inputs, the weight with the smallest |w| is zero and the other three are ±1,
times a per-neuron scale γ_i. That is exactly 5 bits per 4 weights (1.25 bits/weight). The
smaller code lets the hidden layer be wider than linrock's 64 inside the same 64 KiB.

Everything else is reused:
- From Bot A (`../wide_ternary`): the data loader, the integer folding (T_i, β_i, int8
  output), the C kernels with incremental update, the tests for size, RAM and speed, and the
  SPRT tooling.
- From linrock's pipeline, through Level 0: the engine, data, two-stage schedule and loss.

## What is here

| path | what |
|---|---|
| `train/sherry_model.py` | 736-input mapping, 3:4 and "at most 3 of 4" quantizers, dual STE, Arenas, weight-trapping statistics |
| `train/train_sherry.py` | two-stage trainer (linrock's schedule), λ_t per batch, resumable, latent histograms at the end of each stage |
| `train/sherry_export.py` | `.wts` writer/reader (5 bits per block), B' export to Bot A's `.wtn`, exact integer reference |
| `engine/` | only `nnue_init.c` (the `.wts` loader) and `BASE`, which points at `../../wide_ternary/engine`; the build copies Bot A's engine, then this folder over it |
| `tests/test_inputs.py` | spec item 1: every legal position maps only to valid inputs |
| `tests/test_quantizer.py` | quantizer, STE, Arenas, schedule, B', file format round trips |
| `tests/test_bitexact.py` | spec item 7: trainer vs C, bit-exact, plus the one-zero-per-block check |
| `eval/report.py` | spec items 8 and 9: per variant and seed, best seed, mean, sizes, trapping indicators |
| `pipeline.sh` | all steps; `run.sh` runs a step in Bot A's containers with this folder as the working directory |

## Run order (GPU machine)

Setup is Bot A's: the images, the data and `../wide_ternary/eval/get_tools.sh` (see
`../wide_ternary/README.md`). Level 0 must exist for the matches. Then, from
`minifish/sparsed_sherry`:

| step | command | spec |
|---|---|---|
| 0. unit tests (CPU, ~1 min) | `./pipeline.sh unit` | 1, 3, 4, 5 |
| 1. training-loop smoke test (CPU, ~30 s, sample data) | see below | — |
| 2. GPU speed | `DATA=$DATA ./pipeline.sh bench 240` | — |
| 3. pilots: the largest HL that fits | `DATA=$DATA ./pipeline.sh pilot` (and `pilot bprime`) | 2 |
| 4. full training, 3 seeds per variant | `DATA=$DATA ./pipeline.sh train <HL> B`, then `noarenas`, then `bprime` | 8 |
| 5. tests on each network | `./pipeline.sh test <HL> <seed> <variant>` | 7 |
| 6. SPRTs vs Level 0 and Bot A | `BOTA_ENGINE=../wide_ternary/results/runs/hl<H>-seed<s>/stockfish-bench ./pipeline.sh eval <HL> <variant>` | 9 |
| 7. report | `./pipeline.sh report` | 8, 9 |

The smoke test I could not run (it is training, which you start yourself):

```bash
./run.sh cpu python3 train/train_sherry.py --out results/smoke --device cpu --hidden 240 --s1-sb 2 --s2-sb 2 --batches-per-sb 20 --s1-data /data/UHO.pdist.iter-1.sample.bullet.bin --s2-data /data/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-1.sample.bullet.bin
```

Then export it and run test (i) on it:

```bash
./run.sh cpu python3 train/sherry_export.py results/smoke/stage2-final.pt
```

```bash
./run.sh build bash ../wide_ternary/scripts/build_engine.sh engine results/smoke trace results/smoke/stage2-final.wts
```

```bash
./run.sh cpu python3 tests/test_bitexact.py --engine results/smoke/stockfish-trace --net results/smoke/stage2-final.wts --checkpoint results/smoke/stage2-final.pt
```

Variants (`pipeline.sh ... <variant>`):
- `B`: Bot B, exact 3:4 with Arenas.
- `noarenas`: ablation (a), λ = 0 throughout.
- `bprime`: ablation (b), at most 3 of 4, stored in Bot A's 2-bit `.wtn` file and played by Bot A's engine.

Runs go to `results/runs/<variant>-hl<HL>-seed<s>/`.

## Verified on this machine (no GPU, no training)

| check | result |
|---|---|
| inputs (`test_inputs.py`) | 768 → 736 is a bijection. The 32 removed inputs are exactly the pawns on ranks 1/8; mirroring never maps a possible input onto a removed one. 20,027 positions from random legal games (promotions, en passant, castling) and 400,000 real training positions map only to 0..735. The 8 never-active blocks are exactly "our king on e–h". |
| quantizer and training pieces (`test_quantizer.py`, 20 checks) | Exactly one zero per block, at the smallest \|w\|, and γ is correct. The mask is recomputed from the latent weights. The dual STE gradient equals dL/dW_eff and reaches the masked weights. The Arenas formula and λ schedule are correct, ending at exactly 0. B' keeps at most 3 of 4. The `.wts` file round-trips, with exactly 1.25 bits/weight in the block section. |
| (i) bit-exact, random stress networks | 1,009 positions, C incremental = C refresh = Python reference = PyTorch integer forward. **PASS** at HL 240, 320 (Bot B) and B' HL 240 (via Bot A's engine). Every block has exactly one zero in both the file and the checkpoint. |
| (ii) submission size, random 3:4 networks | see the table below |

**What fits in 64 KiB.** These are real submission builds (minimal profile build, 7z, zopfli)
with random 3:4 codes, which LZMA cannot compress, so they are close to what trained networks
will need:

| HL | network in 7z | submission | margin |
|---|---|---|---|
| 320 | 37,006 B (1.31 bits/weight) | 73,515 B | **−7,979 FAIL** |
| 256 | 29,617 B | 66,440 B | **−904 FAIL** |
| 240 | 27,787 B | 64,633 B | +903 PASS |
| 224 | 25,920 B | 62,762 B | +2,774 PASS |

So **HL 320 cannot fit**, and the fallback 256 misses by about 0.9 KB. The engine plus the
tar/zopfli wrapping leaves B_net ≈ 28.7 KB for the network, and 1.25 bits × 704 weights × 320
neurons alone is 35.2 KB. HL 240 is the largest multiple of 16 that fits, so the pilot
defaults are 256 / 240 / 224. B' (at most 3 of 4) at HL 240 with random weights reached
z = 0.47 and 1.78 bits/weight, giving 74,268 B, so it does **not** fit at 240. Its pilot
defaults are 240 / 208 / 176, and "equal compressed size" means each variant at its own
largest HL that fits.

## Decisions and deviations

1. **HL.** The spec's 320 (and 256) cannot fit, as measured above. HL is a parameter
   everywhere; the pilot picks the largest that fits (expected 240).
2. **Trainer.** Like Bot A, Bot B is trained in PyTorch with linrock's schedule. bullet has
   no 3:4 quantizer, and adding one to bullet's CUDA/Rust would be a separate project. Bot A
   decision 9 is the control: `train_sherry.py --quant none --hidden 64` is linrock's float
   network in this trainer.
3. **Schedule.** "Same schedule as Level 0" is taken literally: LR multiplier 1 and weight
   decay 0.01 in both stages. That differs from Bot A, which used 2.5× and no decay in stage
   2. To use Bot A's settings: `TRAIN_ARGS="--lr-mult 2.5 --wd-s2 0"`.
4. **λ_t** is updated every batch (cosine): 1 → 0 over stage 1, then 0.3 → 0 over stage 2.
   It is exactly 0 on the last batch of each stage, so both stage checkpoints are pure 3:4
   networks.
5. **Dual STE** is the identity estimator: W_eff = W + (γ·Wq − W).detach(). Every latent
   weight, masked or not, receives dL/dW_eff unchanged, and γ gets no gradient (BitNet).
   `--ste scaled` switches to Bot A's estimator.
6. **Never-active inputs.** The spec's 736 inputs still include "our king on files e–h",
   which king mirroring never activates. Those are 8 whole blocks. They stay at zero during
   training, are excluded from γ, and are written as code 0 (zero bytes), so they cost
   almost nothing after 7z. The engine never reads them.
7. **Engine indexing.** In RAM the engine keeps Bot A's 768-slot column table. The loader
   decodes each 5-bit code through a 32-entry table into the +1/−1 nibbles of 4 columns, and
   the 32 removed pawn columns stay zero. Feature indexing, mirroring and the add/sub
   kernels are therefore Bot A's code, untouched.
8. **B' file.** B' uses Bot A's `.wtn` layout 0 (two bitmaps = 2 bits/weight), as the spec
   says. `LAYOUT=2` uses Bot A's smaller nonzero-bitmap + sign layout instead.
9. **Weight trapping.** After every superbatch the log records:
   - `bc_u`: the bimodality coefficient of u = W/γ_i (1/3 for a normal distribution, 5/9 for
     a uniform one, 1 for two values);
   - `bc_abs_u`: the same for |u|;
   - `near_gamma`: the share of weights within 5% of ±γ;
   - `mask_changed`: the share of mask entries that flipped since the previous superbatch.
   At the end of each stage the full histogram, plus the histogram of the zeroed entries'
   |u|, goes to `stage<N>-hist.json`, and an ASCII histogram is printed.
10. **10 s + 0.1 s** is played with a 0.1 s increment, as for Bot A (fastchess has no simple
    delay). SPRT logs go to `results/sprt/`.

## Changes made to Bot A's files (backward compatible)

- `scripts/build_engine.sh`:
  - accepts an overlay folder with a `BASE` file;
  - detects WTN1/WTS1 engines;
  - writes an all-zero `.wts` for `empty`.
- `tests/size_report.py` and `tests/check_ram_bench.py`: `--engine-src` and `--label`, and
  `size_report.py` reads `.wts` headers.
- `run.sh`: `RUN_DIR` (the working directory under `/work`).
- `eval/sprt.sh`: `SPRT_OUT_DIR`.
