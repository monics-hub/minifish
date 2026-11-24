# wide_binary: Bot D (binary NNUE by ternary weight splitting)

Bot D starts from a trained Bot A, the "mother", with a ternary feature transformer of width
HLm. It splits every ternary weight into two binary weights (BinaryBERT's ternary weight
splitting, TWS, row by row), giving a binary network with 2·HLm rows that evaluates **exactly**
like the mother. It then fine-tunes that binary network on linrock's stage-2 data.

What is reused:
- **Engine:** Bot A's search, hash, data, loss, output folding, tests and SPRT tools.
- **New in the engine:** the binary column kernel and the pair combination at evaluation.

## Structure (your choice: halves summed before the activation)

```
rows 2i, 2i+1 = the two binary halves of mother neuron i   (1 bit per weight)
acc_j  = sum of the half's signs (+1/-1) over the active inputs       (int16, incremental)
pre_i  = (acc_2i * m_2i + acc_2i+1 * m_2i+1 + B_i) >> F               (AVX2: one madd per 8 neurons)
c_i    = clamp(pre_i, 0, T_i);   eval = ((sum q_i c_i^2 + Bq) * M) >> SH   (linrock's SCReLU, int8 output)
```

**Width.** The default mother is **HL 144**, giving **288 binary rows**: the largest that fits
in 64 KiB (measured below). It must be a multiple of 16 for Bot A's engine, which plays the
mother in the matches. The protocol's 192 → 384 is `MOTHER_HL=192`, and it misses the limit by
about 4.6 KB.

## What is here

| path | what |
|---|---|
| `train/botd_model.py` | Bot D network, binary quantizer (sign(W − α), g = mean\|W − α\| with gradient, clipped STE, [−1, 1] clamp), `ternary_weight_split` (Eqs. 6–8, row by row) |
| `train/split.py` | spec 1: mother → `split.pt`, `split.wtb` (exact), `mother.wtn` |
| `train/train_botd.py` | spec 3: binary fine-tuning (and `--scratch` for the control), resumable |
| `train/botd_export.py` | `.wtb` writer/reader, integer folding, integer references |
| `engine/` | `nnue.h`, `nnue_init.c`, `nnue_fast.c` over Bot A's engine (`BASE`): one sign mask per column (acc += 2·bit − 1, incremental update), pair combination at evaluation |
| `diag/hessian.py` | spec 0: λ_max of the loss for linrock's float / ternary / binary network (power method, double backprop) |
| `diag/halves.py` | spec 6: halves still cancelling (weights and positions), latent histogram |
| `tests/test_botd.py` | unit tests |
| `tests/test_split.py` | spec 2: split == mother (Python float and integer, and both C engines) |
| `tests/test_bitexact.py` | spec 5: trainer vs C, bit-exact |
| `pipeline.sh`, `eval/report.py`, `run.sh` | all steps, summary, containers |

## Run order (GPU machine; Bot A's images, data and Level 0 as in `../wide_ternary/README.md`)

| step | command | spec |
|---|---|---|
| unit tests | `./pipeline.sh unit` | — |
| Hessian diagnostic (~20 min on CPU, faster on the GPU) | `DATA=$DATA ./pipeline.sh hessian` | 0 |
| mother: Bot A HL 144, 3 seeds; pick the best with Bot A's eval/report | `DATA=$DATA ./pipeline.sh mother` | — |
| split + mandatory equivalence test | `MOTHER=../wide_ternary/results/runs/hl144-seed<best>/stage2-final.pt ./pipeline.sh split` | 1, 2 |
| fine-tuning speed | `DATA=$DATA ./pipeline.sh bench` | — |
| fine-tuning | `DATA=$DATA ./pipeline.sh train` | 3 |
| control from scratch | `DATA=$DATA ./pipeline.sh control` | 7 |
| tests | `./pipeline.sh test botd-hl288-seed1` (and `scratch-hl288-seed1`) | 4, 5 |
| diagnostics | `./pipeline.sh diag botd-hl288-seed1` | 6 |
| SPRTs | `BOTA_ENGINE=... ./pipeline.sh eval botd-hl288-seed1`, then `./pipeline.sh eval-control` | 7 |
| report | `./pipeline.sh report` | — |

Smoke test of the training loop (CPU, sample data, the random test mother split already in
`results/test/split`). It is training, so start it yourself:

```bash
./run.sh cpu python3 train/train_botd.py --init results/test/split/split.pt --out results/smoke --device cpu --sb 2 --batches-per-sb 10 --data /data/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-1.sample.bullet.bin
```

## Verified on this machine (no GPU, no training; random mother HL 144)

| check | result |
|---|---|
| TWS | w1 + w2 = w; both halves have sign(w) on I and +1/−1 on J/K; mean\|w1\| = mean\|w2\| = γ/2 (error 3e-17); a ∈ [0.48, 0.52], b > 0 |
| **(2) split == mother** | integer: identical on 1,033 positions; float: max \|diff\| 3.3e-6 (output units); **C: the Bot D engine with `split.wtb` and Bot A's engine with `mother.wtn` print the same evaluation at every ply, incremental and refreshed** |
| quantizer | sign(W − α), g = mean\|W − α\|; weights with \|W\| > 1 get no STE gradient but do get the g (Bi-Real) gradient; α learns; clamp to [−1, 1] |
| (5) bit-exact, fine-tuned-like network (split with every latent moved by N(0, 0.02)) | 1,009 positions: C incremental = C refresh = Python reference = PyTorch integer forward, both file layouts |
| (5) size (real submission builds) | see the table below |
| (5) RAM | private memory 2,936 kB (linrock 2,864); plays in a 6 MiB container: PASS |
| (5) speed | bench 1.65 M nodes/s = **0.72× linrock** |
| Hessian method | power method on HVPs = exact top eigenvalue of a small model (to 1e-3) |
| Hessian on linrock's net | runs; a 50,000-position, 5-iteration smoke run gave float 0.89, ternary 0.65, binary 0.51, but the last iteration still moved them by 5–16 %. **These are not results**; run the full 1M / 20 iterations. |

| network | submission | margin to 64 KiB |
|---|---|---|
| mother HL 144 (Bot A engine) | 59,971 B | +5,565 |
| split 288, layout 0 | 61,094 B | +4,442 |
| fine-tuned-like 288, layout 0 | 61,985 B | +3,551 |
| random binary 288 (worst case, from scratch) | 63,500 B | +2,036 |
| split 384 (mother 192) | 70,121 B | **−4,585 FAIL** |

## Decisions and deviations

1. **Halves summed before SCReLU** (your choice). This is BinaryBERT's actual construction: it
   splits weights, not neurons. It makes step 2 exact. The output layer stays 2 × HLm, so no
   output weight is duplicated.
2. **Width 144 → 288** (your choice: the largest that fits). 160 → 320 would need about 66.5 KB.
3. **Centering α.** The default `learned` is a trainable per-row offset initialized at 0. That
   makes the first fine-tuning step start exactly at the split network. `--center mean` (the
   row mean each step, XNOR-Net style) is available, but then the first step is not the
   mother: a centered sign pattern with unbalanced ±1 counts cannot reproduce γ/2 with
   g = mean\|W − mean\|. `none` = BinaryBERT's BWN.
4. **Eq. 8.** The formulas for a and b are BinaryBERT's derivation applied to these sets: the
   unique a, b that give both halves mean\|·\| = γ/2 with the sign patterns of Eqs. 6–7. The
   tests check the result directly. Rows with a ∉ (0, 1) are reported; none occurred.
5. **Fine-tuning recipe.**
   - 24 superbatches of S2 (20% of 120).
   - wdl 0.1 (linrock's final stage-2 blend).
   - LR 0.000125 / 4, linear decay to 0.
   - AdamW with weight decay 0: latent weights are clamped instead. `--wd` changes it.
   - The control uses the same recipe from uniform random latents.
6. **Integer folding of fine-tuned networks.** Each half's scale is carried by m with 2^F
   precision, so the activation uses T = 255 for every neuron. That is a 10–25× finer grid
   than Bot A's T = 1/γ, and it cut a stress network's float-vs-integer gap from 207 cp to
   2.5 cp on average. The split itself is exported from the mother's own integers, which keeps
   it bit-exact.
7. **File layout.** Layout 0 is the spec's one bitmap per row, grouped by piece type. Layout 1
   stores partner rows as XOR, which I expected to compress better while the halves stay
   correlated; it measured slightly worse, so 0 is the default.
8. **Hessian.**
   - The network is linrock's shipped 16-bit file, dequantized (weight rounding ≤ 1/202).
   - The Hessian is taken w.r.t. all parameters at the quantized point (`--params ft` for the
     feature transformer only).
   - The default batch is the first 1M S2 positions with wdl 0.1.
   - The binary variant is g·sign(W − mean), Bot D's quantizer with mean centering.
9. **SPRT bounds** follow Bot A: 50k nodes [0, 5] and 10 + 0.1 [−5, 0]. The control match
   (Bot D vs scratch) uses [0, 5] at both.

## Changes made to Bot A's files

- `scripts/build_engine.sh`: WTB1 engines and the all-zero `.wtb` for `empty`.
- `tests/size_report.py`: reads `.wtb` headers.
- `tests/check_ram_bench.py`: the speed line prints `--label` (it said "Bot A" for every engine).
