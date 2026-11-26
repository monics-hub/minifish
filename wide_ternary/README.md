# wide_ternary: Bot A (wide ternary NNUE vs linrock)

Bot A replaces linrock's 8-bit HL64 feature transformer with a **ternary**
({-1, 0, +1} × per-neuron γ) feature transformer that is wider (HL 192–256) at
the same compressed size. Everything else is linrock's: Cfish search, data,
two-stage schedule, SCReLU, output layer, hash. Built for the RTX 4000 Ada GPU
Droplet; everything runs in containers, and every step can be resumed.

## After the HL320 run (Nov 2026): what changed

The first H100 run (HL 320, 2.5× LR) trained 10 h and lost 0–9–1 to linrock. Its latent ternary
weights were never clipped: γ grew 0.03 → 0.63 (superbatch 1) → 3.0 (end, max 26), 303 of 320
neurons became 0/1 steps, and the loss was best at superbatch 3 (0.0121) and ended at 0.0171. Its
export also folded γ > 1 wrongly (evals ~100,000 cp). Changes:

| file | change |
|---|---|
| `train/model.py` | latent ternary weights clipped to ±`ft_clip` (default 1.0) after every step; `accumulators()` for diagnostics |
| `train/train.py` | `--ft-clip`, `--stop-after-sb N` (a pilot = the first N superbatches of the real run, resumable), health monitor after every superbatch (`--health`, `--health-val`, `--health-rules`), exit 42 on a STOP |
| `train/health.py` | the health monitor: γ, step neurons, activations, loss trend, export gap, compressibility, gradients, speed, data sanity; `health.jsonl`, `HEALTH.md`, `STOP.md` / `STOP.json` |
| `train/export.py` | output fold uses min(γ, 1); `torch_int_forward(..., p=)`; LZMA size fallback |
| `train/prune.py` | remove zero-output neurons (lossless) or the least important ones (to fit 64 KiB) |
| `hl_search.py` | HL choice: guess → pilot → real submission size → health-gated regression → second pilot (`../cloud/bota/README.md`) |
| `finalize.py` | after training: submission ≤ 64 KiB, bit-exact test, match engine, `final/FINAL.md` |
| `level0/get_data.sh` | `ONLY=...` downloads a subset (the pilot's file first) |

CPU check (sample data, HL 256, batch 4096, 3,300 steps): 2.5× LR without clip γ mean 0.31 and rising,
loss 0.0135; 2.5× with clip 1.0 the same loss, γ max held lower; **1× with clip 1.0: γ mean 0.17,
loss 0.0121**. The cloud pipeline therefore defaults to `--lr-mult 1`.

## What is here

| path | what |
|---|---|
| `train/` | PyTorch trainer: `model.py` (ternary fake quantization, γ gradient), `data.py` (GPU decoder for linrock's `.bullet.bin`, reads `.zst` directly), `train.py` (two stages, resumable), `export.py` (`.wtn` file + bit-exact integer reference) |
| `engine/` | linrock's Cfish with only the network changed: `nnue.h`, `nnue_init.c`, `nnue_fast.c` (AVX2 bitmap accumulator, incremental update, per-neuron ceiling), plus a test-only `nnuetrace` UCI command in `uci.c` and `NETFLAGS` in the `Makefile` |
| `level0/` | Level 0: linrock's bullet config with configurable paths, requantisation, packing, `reproduce.sh` |
| `tests/` | (i) `test_bitexact.py`, (ii) `size_report.py`, (iii)+(iv) `check_ram_bench.py`, `test_train_parts.py` (quantizer, gradients, decoder) |
| `eval/` | fastchess setup, `sprt.sh`, `elo_refs.sh` (Level 0 vs fixed references), `report.py` (spec item 8) |
| `pipeline.sh` | all Bot A steps in order |
| `run.sh` | runs a step in the right container (`gpu`, `bullet`, `build`, `cpu`) |
| `docker/` | `Dockerfile.gpu` (PyTorch 2.5.1 + CUDA 12.4), `Dockerfile.bullet` (bullet at `77cb65e3`), `Dockerfile.build` (clang 19 / 7z / zopfli) |

Bot B (`../sparsed_sherry`, 3:4 ternary) reuses this folder's loader, export folding, engine,
tests and SPRT scripts; see its README for the small options added here for it (`BASE` engine
overlays, `--engine-src`, `RUN_DIR`, `SPRT_OUT_DIR`).

Training on a Mac (Apple silicon) instead of an NVIDIA machine: see `../MAC.md`.

## Run order on the droplet

From `minifish/wide_ternary`, with `DATA` pointing at a large disk:

```bash
../docker/build_images.sh
./run.sh --build
./run.sh --build-bullet
./run.sh --build-tools
level0/get_data.sh $DATA --decompress
eval/get_tools.sh
```

The first command builds minifish's own images (`minifish-dev`, `minifish-kaggle`,
`minifish-train`); the next three build this folder's images.

`get_data.sh` downloads about 350 GB as `.zst`. bullet needs the decompressed files
(about 700 GB), which is what `--decompress` gives. The Bot A trainer reads `.zst` directly,
so if you only run Bot A, leave out `--decompress`.

Then the steps, in order:

| step | command | spec |
|---|---|---|
| 1. Level 0: train with bullet, quantise, pack, sizes, B_net | `DATA=$DATA level0/reproduce.sh l0-run1` | Level 0 (b) |
| 2. Level 0 Elo vs fixed references (`eval/references.txt`) | `eval/elo_refs.sh l0 results/level0/l0-run1/stockfish-bench` | Level 0 (a) |
| 3. GPU speed, hours per run (saves nothing) | `DATA=$DATA ./pipeline.sh bench 256` | — |
| 4. pilot runs at HL 192 / 224 / 256 (10% length): the largest HL that fits | `DATA=$DATA ./pipeline.sh pilot` | item 1 |
| 5. full training, 3 seeds | `DATA=$DATA ./pipeline.sh train <HL>` | item 4 |
| 6. tests (i)–(iv) on each network | `./pipeline.sh test <HL> <seed>` | item 7 |
| 7. SPRTs vs Level 0 | `./pipeline.sh eval <HL>` | item 8 |
| 8. report | `./pipeline.sh report <HL>` | item 8 |

Training can be interrupted at any time: rerun the same command and it continues
from `results/runs/<run>/latest.pt` (weights, Adam state, stage, superbatch, data position).

Bot A's training settings (`train.py`, all overridable):
- linrock's 100 + 120 superbatches of 6,104 × 16,384 positions;
- peak learning rate 2.5× linrock's (0.00375, then 0.0003125), decaying linearly to zero in each stage;
- weight decay 0.01 in stage 1 only;
- the WDL weight ramps from 0 to 0.1 in stage 2;
- the optimizer state carries over into stage 2, as bullet's checkpoint resume does.

Pass extra options through `TRAIN_ARGS`, for example `"--lr-mult 3 --lr-schedule cosine"`.

## Already verified on this machine (no GPU, no training)

| check | result |
|---|---|
| GPU data decoder vs `training/pytorch/bulletdata.py` (verified against linrock's net) | identical on 8,192 real positions |
| quantizer: Wq ∈ {−1,0,1}, δ = 0.75·mean\|W\|, γ = mean surviving \|W\| | pass |
| gradient = straight-through (C·γ) + magnitude term through γ (not detached) | matches the analytic gradient |
| data loader: sequential order, resume offset, batches across file boundaries | pass |
| (i) bit-exact: C incremental = C refresh = Python reference (from `.wtn`) = PyTorch integer forward | **1,009 positions, all 3 file layouts: PASS** (random HL-256 network) |
| (ii) linrock's submission rebuilt | 65,494 B (session 1: 65,494 B) |
| B_net = 64 KiB − submission with an all-zero network | linrock's engine 29,137 B; Bot A engine 28,881 B (layout 0) / 28,807 B (layout 2) |
| linrock's network in the 7z payload | 29,095 B |
| (iii) RAM, random HL-256 net | Bot A VmHWM 5,512 kB vs linrock 5,316 kB; private 2,944 vs 2,868 kB; both play in a 6 MiB container |
| (iv) bench nodes/s | Bot A 2.64 M = **0.95×** linrock (2.79 M) |
| Level 0 packing on linrock's net | 8-bit file identical to his shipped file; 16-bit build plays identically (same bench node count) |
| smoke run on CPU (`results/smoke`, 2 + 2 superbatches of 20 batches, the two sample files in `training/data`) | both stages run, loss falls 0.039 → 0.031 in stage 1, resume works, export works; ~62,000 positions/s on 8 CPU cores |
| tests (i)–(iv) on that trained network | (i) PASS on 1,009 positions; (iii) RAM PASS; (iv) 0.98× linrock; (ii) 80,182 B, does not fit (z = 0.30 after 80 batches, 1.93 bits/weight: z must rise a lot in real training for HL 256 to fit) |

## Decisions and deviations

1. **Activation.** Spec item 3 says "CReLU to [0,127] (QA)", but linrock's network uses
   **SCReLU** (clamp to [0,1] squared, QA = 101). Default: SCReLU, "unchanged from linrock".
   `--activation crelu` switches it in training, export and the engine.
2. **Bit-exact test (i).** The float fake-quantized forward cannot equal the integer
   engine bit for bit, because the export rounds β_i, T_i and the int8 output layer
   (spec item 3). `export.torch_int_forward` is the PyTorch forward with exactly those
   roundings; test (i) checks it, the `.wtn` reference and both C paths are identical.
   It also prints the float-vs-integer gap. `--export-aware` trains through the β/T
   roundings (straight-through); on a stress network it cut the mean gap from 40 cp to
   3.3 cp. Off by default (the spec quantizes only W).
3. **Unreachable inputs.** Pawns on ranks 1/8 and our king on files E–H can never be
   active. They are excluded from δ_i and γ_i and kept at zero during training (linrock
   zeroes them at export).
4. **Output folding.** v_i = w_i·γ_i² (SCReLU) is stored as int8 with one network scale
   S = 127/max|v|; eval = ((Σ q_i c_i² + B) · M) >> SH with M = round(340·2^SH/S).
   T_i ≤ 255 keeps q·c inside int16 for the mullo/madd kernel (the export reports clamps).
   The final horizontal sum is 64-bit.
5. **File layout (size matters for HL).** Layout 0 is the spec's: two bitmaps per column,
   transposed, grouped by piece type. On i.i.d. ternary weights 7z needs 1.84–1.90
   bits/weight against an entropy of 1.58, because the +1 and −1 planes never overlap
   and LZMA cannot use that. **Layout 2** stores a nonzero bitmap plus one sign bit per
   nonzero weight. It is lossless and becomes the same ±1 bitmaps in RAM, and measured
   1.62–1.67 bits/weight (about 5 KB less at HL 256). `pipeline.sh pilot` reports both
   layouts; set `LAYOUT=2` to use it.
6. **What fits.** B_net ≈ 28.8 KB. At random-weight compression that is about HL 175
   (layout 0) or 196 (layout 2), so HL 224/256 fit only if trained networks compress
   noticeably better than i.i.d. ternary weights. The pilots decide (spec item 1).
7. **Seeds** change the initialisation. Data order is sequential and identical for all
   seeds, as with bullet's `DirectSequentialDataLoader`.
8. **10 s + 0.1 s.** fastchess has no Kaggle simple delay; `sprt.sh` uses a 0.1 s
   increment as the closest standard setting. Fixed-nodes matches use `nodes=50000`.
9. **Trainer gap.** Bot A is trained in PyTorch and Level 0 in bullet. To separate
   "ternary" from "trainer", `train.py --quant none --hidden 64 --lr-mult 1 --wd-s2 0.01`
   reproduces linrock's float recipe in PyTorch as a control.
10. **Linrock's 16-bit file.** `src/compress_nnue.py` also writes a
    `.rearranged.16-bit.nnue`, but it holds the remapped 8-bit *codes* of the extreme
    weights (e.g. −128 where the weight is −200), not the weights. `level0/pack.sh`
    writes the true 16-bit weights (`.nnue16`) for `-DEVAL_16BIT` match builds.

## Not run yet (needs the droplet)

- Training: bullet Level 0, the pilots, the 3 seeds.
- Downloading the full dataset.
- Building fastchess.
- Matches and SPRTs.

The training loop has run end to end on CPU (smoke run above), but never on a GPU.
Before paying for long runs, do a 1–2 minute check on the GPU machine:

```bash
DATA=$DATA ./pipeline.sh bench 256
DATA=$DATA ./run.sh gpu python3 train/train.py --out results/smoke --s1-sb 2 --s2-sb 2 --batches-per-sb 20 \
  --s1-data "/data/S1/*" --s2-data "/data/S2/*"
```
