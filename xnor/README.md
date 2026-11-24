# xnor: your xnor_1x24_fp_ends bot, trained like linrock's

**Question:** is linrock's bot the strongest because of its architecture (NNUE + alpha-beta)
or because of its training? His training uses about 22 billion Stockfish-scored positions,
a score/result blend target, a two-stage schedule, AdamW and weight clipping.

**Experiment:** keep your bot exactly as it is and give it linrock's training.
- **Network:** `xnorchess/configs/xnor_1x24_fp_ends.yml`, built by your own `alpha_net.py`:
  - 1 binary residual block of 24 filters;
  - int8 full-precision first convolution;
  - 1×1 full-precision policy convolution;
  - binary value head.
- **Search:** your C MCTS engine (`xnorchess/c`), unchanged.
- **Packaging:** `export_weights.py` and `c/package.sh`, unchanged.
- **Training:** linrock's. The value head is trained on his data with his loss and schedule.
  His data has no moves, so the policy head is still trained on your CCRL positions, with a
  CCRL batch next to every linrock batch. That was your choice.

The CCRL-trained `xnorchess/models/xnor_1x24_fp_ends/latest.pt` is the baseline. The
matches compare the same architecture under two trainings, and both against linrock.

## What is here

| path | what |
|---|---|
| `configs/xnor_linrock.yml` | `base:` your fp_ends profile; only the run name and checkpoint folder change |
| `train/planes.py` | linrock's 32-byte records → your 16 input planes on the GPU (same mirroring as `encodeTrainingPoint`) |
| `train/train_xnor.py` | the trainer (linrock's schedule, loss, AdamW, clipping, data loader from Bot A; your network, XNOR gradient rule and CCRL data); resumable |
| `tests/test_xnor.py` | unit tests (below) |
| `pipeline.sh` | unit / bench / train / package / baseline / eval / report |
| `eval/match.sh`, `eval/report.py` | fixed-length fastchess matches (Elo estimates) and the summary table |
| `run.sh` | runs a step in a container, with the folder above `xnorchess/` and `minifish/` mounted |

## How linrock's training is applied

| | your xnorchess training | here |
|---|---|---|
| value target | game result (±1/0), MSE on v = tanh z | linrock's: (v+1)/2 = sigmoid(2z) vs wdl·result + (1−wdl)·sigmoid(score/340), loss \|·\|^2.6 (bullet's SigmoidMPE(2.6) on output 2z) |
| value data | 20 M CCRL positions, 10 epochs | linrock's S1 (100 superbatches, wdl 0), then S2 (120 superbatches, wdl 0 → 0.1); 22 B positions |
| policy | CCRL played move, cross-entropy | the same, 256 CCRL positions per step (~344 M over the run ≈ 17 passes over train.bin) |
| batch | 256 | 16,384 linrock + 256 CCRL, one forward pass (the body's batch norms see both) |
| optimizer | Adam, LR 0.001 → 5e-5 cosine | AdamW (0.9, 0.999), weight decay 0.01, LR 0.0015 / 0.000125 decaying linearly to 0 in each stage, state carried into stage 2 |
| clipping | — | full-precision weights clipped to ±1.98 after each step (bullet); binary layers keep XNOR-Net's [−1, 1] |
| XNOR rule | `update_gradient()` | unchanged |

**Things you should know:**
1. **Castling.** linrock's records have no castling rights, so planes 12–15 are always 0
   there. The trainer keeps the first convolution's weights on those planes at zero, so the
   network ignores castling at play time too, and the C engine needs no change.
   `--keep-castling` turns this off.
2. **Body balance.** linrock's loss is tiny (about 0.0003 at the start) next to the policy
   cross-entropy (about 8), so in joint training the shared binary body is shaped mostly by
   the CCRL policy. The `detached` variant (`--detach-policy`) keeps the policy gradient out
   of the body: the body and value head then learn from linrock's data alone, and the policy
   conv learns on top. Running both variants tells you which part matters.
   `--policy-weight` gives a middle ground.
3. **Policy exposure.** 256 CCRL positions per step means about 17 passes over your 20 M
   prepared positions. Watch `val_policy_ce` in `train_log.jsonl`; it is computed on
   `test.bin` after every superbatch. If it starts rising, lower `--ccrl-batch`, or prepare
   more positions with `positions_per_game: 0` in xnorchess.
4. **Matches.** `nodes` = 800 MCTS rollouts per move compares the two xnor networks at equal
   search effort. Against linrock only `tc` (10 s + 0.1 s) makes sense, because MCTS rollouts
   and alpha-beta nodes are not comparable. The matches have a fixed length (`ROUNDS`, 400
   games by default) and give an Elo estimate, not SPRTs: the gaps to linrock are expected
   to be large.

## Run order (GPU machine)

Copy `xnorchess/` (with `data/ccrl/train.bin`, 640 MB, and `test.bin`) next to `minifish/`,
as on this laptop. Build the images with `wide_ternary/run.sh --build` (GPU) and
`xnorchess/xnor.sh --build` (CPU). Download linrock's data as for Bot A
(`DATA=$DATA wide_ternary/level0/get_data.sh $DATA`, the `.zst` files are enough).
Then, from `minifish/xnor`:

| step | command |
|---|---|
| 1. unit tests | `./pipeline.sh unit` |
| 2. CPU smoke test (~1 min, sample data; you start it) | see below |
| 3. GPU speed | `DATA=$DATA ./pipeline.sh bench` |
| 4. training | `DATA=$DATA ./pipeline.sh train joint`, then `DATA=$DATA ./pipeline.sh train detached` |
| 5. engines | `./pipeline.sh baseline` (already done on this laptop), `./pipeline.sh package joint`, `./pipeline.sh package detached` |
| 6. matches (CPU; laptop is fine) | `../wide_ternary/eval/get_tools.sh` once, then `./pipeline.sh eval joint`, `./pipeline.sh eval detached` |
| 7. report | `./pipeline.sh report` |

Training resumes: rerun the same command and it continues from `results/runs/<run>/latest.pt`.

The smoke test runs 2 + 2 superbatches of 10 batches on the sample files in
`minifish/training/data`:

```bash
./run.sh cpu python3 train/train_xnor.py --out results/smoke --device cpu --s1-sb 2 --s2-sb 2 --batches-per-sb 10 --val-positions 2000 --s1-data /data/UHO.pdist.iter-1.sample.bullet.bin --s2-data /data/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-1.sample.bullet.bin
```

To play a trained network yourself (GUI, terminal), use your usual xnorchess commands with
`--config ../minifish/xnor/configs/xnor_linrock.yml --model <run>/engine/weights.packed.bin`.

## Verified on this machine (no GPU, no training)

| check | result |
|---|---|
| planes | 5,000 positions from random legal games (2,516 with black to move): linrock record → planes is identical to your `encodePosition` (castling planes aside). 200,000 real training positions: identical to Bot A's decoder, which was verified against linrock's network. |
| network | Running the value head on the linrock part and the policy head on the CCRL part gives the same outputs as `forward_raw`. With the castling weights zeroed, castling rights no longer change either output. The value loss is bullet's SigmoidMPE(2.6) exactly. |
| training step | Finite losses. Every binary layer's `fp_weights` moves while the binary weights stay sign(W)·α, and the shadow weights are not optimised. Clipping and castling zeroing hold. `--detach-policy` gives no body gradient from the policy. |
| your tools | A trainer checkpoint loads with `model_io.load_model` (architecture check included) and packs with `export_weights.pack` (100% same moves after unpacking). |
| baseline packaging | your CCRL fp_ends network: submission 29,344 B (45% of 64 KiB); engine and linrock's full-UCI build answer `uci`/`isready`/`go nodes`/`go wtime…` inside the match container |

## Changes outside this folder

- `wide_ternary/docker/Dockerfile.gpu`: adds PyYAML, which xnorchess's config loader needs.
  This matters only when the GPU image is built.
