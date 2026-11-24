# Binary/Ternary NNUE Experiment — File Map & Notes

Goal: replace linrock's 8-bit post-training-quantized (PTQ) NNUE with a
binary/ternary quantization-aware-trained (QAT) network, keeping the rest of
the engine (search, movegen, time management) identical, and compare strength
under the Kaggle constraints (5 MiB RAM, 1 core, 64 KiB compressed submission).

## How the current (linrock) quantization pipeline works, end to end

1. **Training (float, QAT-for-int16)** — [training/HL64-q96-q144-hm--S2-T77novT79-lr125--S1-pdist-no-wm-lr15.rs](training/HL64-q96-q144-hm--S2-T77novT79-lr125--S1-pdist-no-wm-lr15.rs)
   bullet trains a `(768 -> 64)x2 -> 1` dual-perspective net with horizontal
   king mirroring (`ChessBucketsMirrored`), SCReLU activation, AdamW,
   `SigmoidMPE(2.6)` loss, EVAL_SCALE=340. Weights are clipped to
   ±1.98 so they survive integer quantization. Two stages (S1 Stockfish-derived
   data, S2 lc0 T77/T79 data).
2. **Quantized export (int16)** — [training/requant-HL64.rs](training/requant-HL64.rs)
   loads the final checkpoint and calls `save_quantised` with **QA=101,
   QB=160**: feature-transformer weights/biases × QA, output layer × QB,
   stored as int16 → the 98,752-byte `.nnue` file
   ([src/HL64-qa101-qb160-S2-T77novT79maraprmay.nnue](src/HL64-qa101-qb160-S2-T77novT79maraprmay.nnue)).
3. **16→8-bit lossless repack** — [src/compress_nnue.py](src/compress_nnue.py) +
   [src/rearrange_nnue.py](src/rearrange_nnue.py)
   - Transposes FT weights to `[pov][piece][neuron][square]` order for better
     compressibility; zeroes unused weights (pawn ranks 1/8, mirrored king half).
   - Per (piece-type, perspective) group, 16-bit values outside int8 range are
     remapped onto *unused* 8-bit codes (lossless lookup-table trick) →
     the 49,474-byte `.rearranged.8-bit.nnue` file.
4. **Load & de-map at engine startup** — [src/nnue_init.c](src/nnue_init.c)
   The 8-bit file is embedded in the binary via `INCBIN` (see
   [src/incbin.h](src/incbin.h)); `map_unused_8bit_to_actual_16bit_weight()`
   contains the **hard-coded reverse lookup tables** (generated to match the
   compress script) and expands everything back to the int16 arrays in
   `struct NNUE`.
5. **Inference** — [src/nnue_fast.c](src/nnue_fast.c)
   int16 SIMD accumulator add/sub (`nnue_accumulator_refresh/update`), and
   `nnue_evaluate`: SCReLU via `clamp(acc,0,QA)` then `mullo`+`madd`
   (computes `w·a²`, i.e. squared-ReLU pairing), final descale
   `(sum/QA + b) * SCALE / (QA*QB)`.
6. **Blend into search eval** — [src/evaluate.c](src/evaluate.c)
   scales nnue output by material and optimism; search never sees raw nnue.

## Files to CHANGE for binary/ternary QAT

### PyTorch pipeline (built, fidelity-verified — start QAT work here)
- [training/pytorch/model.py](training/pytorch/model.py) — the float model;
  **this is where binary/ternary QAT goes** (STE-quantized parametrization of
  `self.ft.weight`).
- [training/pytorch/bulletdata.py](training/pytorch/bulletdata.py) — .bullet.bin
  reader with the exact ChessBucketsMirrored feature mapping.
- [training/pytorch/train.py](training/pytorch/train.py) — two-stage schedule
  replica (AdamW, SigmoidMPE 2.6, clip ±1.98, LR/WDL ramps).
- [training/pytorch/export.py](training/pytorch/export.py) — bullet
  save_quantised-layout export (feeds compress/rearrange path).
- [training/pytorch/export_engine16.py](training/pytorch/export_engine16.py) —
  direct engine-ready 16-bit export for dev builds (`-DEVAL_16BIT`,
  `-DEvalFile=\"...\"`); replace with a bit-packing exporter for ternary.
- [training/pytorch/verify_fidelity.py](training/pytorch/verify_fidelity.py) —
  proves pipeline ≡ engine integer inference on the shipped net. Re-run after
  any change to mapping/arch.
- bullet pin for GPU replication: `77cb65e3` (Dec 2024).

### Training side (replaces PTQ with QAT)
- `training/*.rs` — new bullet training config. Needs:
  - QAT with straight-through estimator (STE) for {-1,+1} or {-1,0,+1}
    weights. Stock bullet's `quantisations(&[QA, QB])` only does
    *scale-and-round at export*; true binary/ternary QAT requires a custom
    weight transform (bullet supports custom operations/optimisers on its
    graph backend in newer versions — likely need to fork bullet or write a
    custom trainer, or train in PyTorch and export to the same .nnue layout).
  - Decision: which layers to binarize. The FT (input) layer is 98k params
    (the size bottleneck) → binarize/ternarize it. The output layer is only
    129 params → can stay 8/16-bit at negligible size cost.
- Possibly a small PyTorch trainer as an alternative (easier QAT/STE
  experimentation than Rust; data loader for .bullet format needed).

### Export/packing side (replaces the 8-bit repack trick)
- [src/compress_nnue.py](src/compress_nnue.py), [src/rearrange_nnue.py](src/rearrange_nnue.py)
  — replace with a bit-packing exporter: binary = 8 weights/byte, ternary ≈
  1.6 bits/weight (e.g. 5 trits/byte base-3 packing, or 2-bit packing at
  4/byte). FT would shrink from ~48 KiB to ~6–12 KiB, freeing budget for a
  *wider* hidden layer (the real strength lever: e.g. HL256 ternary ≈ same
  size as HL64 8-bit).
- [src/print_nnue.py](src/print_nnue.py), [src/hist_ft_weights.py](src/hist_ft_weights.py),
  [src/bucket_hist_weights.py](src/bucket_hist_weights.py) — inspection
  helpers; update to new format (optional).

### Engine side (load + inference)
- [src/nnue.h](src/nnue.h) — `HIDDEN_WIDTH`, `NETWORK_QA/QB/SCALE`, the
  `struct NNUE` layout (int16 arrays stay fine at runtime — RAM struct is
  ~100 KiB of the 5 MiB; only the *embedded file* must be small), and
  `EvalFile` name.
- [src/nnue_init.c](src/nnue_init.c) — replace the unused-code lookup
  expansion with bit-unpacking of binary/ternary weights into the int16
  runtime arrays. (Keeping runtime arrays int16 means `nnue_fast.c` barely
  changes; alternatively exploit ternary structure for faster updates —
  add/sub of ±1 columns is just add/sub.)
- [src/nnue_fast.c](src/nnue_fast.c) — only if changing runtime data layout,
  activation, QA clamp value, or output descaling. With ternary FT weights in
  int16 arrays, accumulator math is unchanged; QA/scale constants must match
  the new training.
- [src/evaluate.c](src/evaluate.c) — only the blend constants if eval scale
  changes.
- [src/Makefile](src/Makefile) — nothing structural (incbin embeds whatever
  `EvalFile` names); `nnue_init.o` is compiled `-Oz`, `nnue_fast.o` `-O3`.

### Files that should NOT need changes
- Search/movegen/TT/time: `search.c`, `movepick.c`, `movegen.c`, `tt.c`,
  `timeman.c`, `position.c`, `uci.c`, etc.
- SIMD helpers [src/simd.h](src/simd.h) (unless adding new kernels).
- Kaggle wrapper [src/main.py](src/main.py) (7z-decompresses binary `e.7z`
  and speaks UCI over pipes).

## Key quantization facts (for designing the QAT)
- Current: QA=101 (FT scale), QB=160 (output scale), SCALE=340.
  Eval = `((Σ screlu(acc)·w_out)/QA + b_out) · 340 / (101·160)`.
- SCReLU clamp at inference is `clamp(acc, 0, QA)` — activation quantization
  is implicit: accumulator is a sum of ≤32 active int16 FT columns + bias.
- With ternary FT weights at scale s, accumulator values are small integers;
  QA becomes the activation clamp and must be retrained/retuned.
- Binary (no zero) likely hurts: FT weight histograms are strongly
  zero-peaked (see solution.md), which is exactly what ternary exploits.

## Constraint replication notes
- 5 MiB RAM is for the *agent process* (engine binary + hash + stacks);
  linrock used 896 KiB hash. C runtime counts inside it on Kaggle.
- CPU: Kaggle gave a dedicated 2.20 GHz core. This host boosts to ~4.4 GHz;
  we approximate with 1 pinned core + a CPU quota (and/or fixed-nodes
  testing, which is frequency-independent — preferred for A/B elo tests).
- 64 KiB limit applies to the compressed `submission.tar.gz`
  (zopfli-gzip of tar containing `main.py` + 7z-compressed engine binary —
  see [src/tar_gz_prep.sh](src/tar_gz_prep.sh)).
