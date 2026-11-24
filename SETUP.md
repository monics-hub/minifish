# minifish experiment environment — setup & usage

Goal: test whether binary/ternary QAT networks can beat linrock's 8-bit PTQ
NNUE under the Kaggle FIDE-challenge constraints. See
[EXPERIMENT_NOTES.md](EXPERIMENT_NOTES.md) for the quantization file map.

## Status

| Piece | State |
|---|---|
| Engine build (gcc, host) | ✅ builds, bench OK (`src/stockfish`, 153 KB) |
| `go nodes` restored for testing builds | ✅ (`#ifndef MINIMAL` in uci.c / search.c) |
| Match runner, Kaggle time control | ✅ `harness/match.py` |
| Web GUI (human vs bot, bot vs bot) | ✅ `gui/server.py` |
| Container images | ✅ minifish-dev / -dev-trixie / -kaggle / -train |
| Engine under constraints (6 MiB, half-core) | ✅ verified; 1.17M nps (0.42× host, ≈2.2 GHz-equivalent) |
| 64 KiB submission | ✅ 65,494 bytes via `src/tar_gz_prep_v2.sh` (42-byte margin) |
| Kaggle agent protocol (main.py + ponder) | ✅ `harness/agent_driver.py` in minifish-kaggle |
| Training pipeline (PyTorch CPU, scaled-down) | ✅ `training/pytorch/`, fidelity-verified vs shipped net |
| 16-bit dev net path | ✅ `-DEVAL_16BIT` loader + `export_engine16.py` |

## One-time install (run this yourself — it needs sudo once)

```bash
sudo apt update && sudo apt install -y podman
```
Podman runs rootless: no daemon, no root-equivalent `docker` group, no
further sudo ever. All scripts auto-detect podman (set `CONTAINER_RT=docker`
to override). Verify with `podman run --rm hello-world` or
`podman info | head`.

Note on rootless resource limits: `--memory`/`--cpus` need cgroup-v2
controller delegation to your user slice. Modern Ubuntu delegates memory+pids
by default; if a limit flag is rejected, enable delegation with a small
systemd drop-in (we'll handle it if it comes up).

## Build the container images

```bash
./docker/build_images.sh
```
- `minifish-dev` — gcc/clang/make + 7z/zopfli/xz/zip (build + 64KiB packaging,
  also the runtime for constrained engine containers)
- `minifish-kaggle` — python3.11-slim + 7z, `/kaggle_simulations/agent` layout,
  agent protocol driver (`harness/agent_driver.py`)
- `minifish-train` — Rust + bullet + python (training)

## Everyday commands

Build the engine (testing build, has `go nodes`):
```bash
cd src && make clean && make -j build ARCH=x86-64-bmi2
```

Submission build + 64KiB packaging (inside container, uses clang/zopfli/7z):
```bash
podman run --rm -v "$PWD:/work" -w /work/src minifish-dev bash tar_gz_prep.sh
```

Engine under Kaggle constraints (UCI on stdio; MEM/CPUS/CPUSET env to tune):
```bash
harness/run_engine.sh
```

Bot vs bot, Kaggle rules (10s + 0.1s simple delay, color-swapped pairs):
```bash
.venv/bin/python harness/match.py --engine1 src/stockfish --engine2 src/stockfish --games 20
```
A/B strength test at fixed nodes (recommended for eval experiments;
CPU-frequency independent):
```bash
.venv/bin/python harness/match.py --engine1 src/stockfish --engine2 src/stockfish-variant --nodes 30000 --games 200 --pgn out.pgn
```
Constrained containers as players (after images are built):
```bash
.venv/bin/python harness/match.py \
  --engine1 "env CPUSET=0 harness/run_engine.sh" \
  --engine2 "env CPUSET=1 harness/run_engine.sh" --games 20
```

Web GUI (play the bot / watch bot matches):
```bash
.venv/bin/python gui/server.py --port 8000
```
then open http://localhost:8000.

## Constraint-replication notes

- **RAM**: Kaggle gave the bot 5 MiB ("not exact"). The practical minimum
  for `--memory` is 6 MiB, so `run_engine.sh` defaults to 6m with swap
  disabled.
  The engine's hash is hard-coded to 896 KiB ([src/tt.c:49](src/tt.c)) —
  linrock's final-submission setting.
- **CPU**: Kaggle = one dedicated 2.20 GHz core. This host boosts to
  ~4.4 GHz, so the wrapper defaults to `--cpus=0.5` pinned to one core
  (≈2.2 GHz-equivalent throughput). Frequency cannot be truly capped from
  inside a container; for strength comparisons prefer fixed-nodes matches,
  which are hardware-independent (linrock's own methodology).
- **64 KiB**: applies to `submission.tar.gz` (zopfli) containing `main.py` +
  7z-compressed engine; `src/tar_gz_prep.sh` reproduces it exactly.
- **Time control**: 10s/side/game, 0.1s simple delay, no banking; threefold
  and 50-move are auto-draws — implemented in `harness/match.py` and the GUI's
  "Kaggle clock" mode.

## Training pipeline (scaled down — this machine has no GPU)

**bullet has no CPU backend** (CUDA-only at linrock's config vintage;
cuda/rocm/metal today), so local training uses a PyTorch reimplementation in
`training/pytorch/` that was **fidelity-verified against linrock's shipped
network**: `verify_fidelity.py` loads the shipped quantised net and checks
that the PyTorch model (feature mapping + forward) matches a bit-faithful
integer reimplementation of `nnue_fast.c` on mirrored-king / black-to-move /
endgame positions — PASS.

For faithful full-scale GPU replication elsewhere, pin bullet at
`77cb65e3dd25f0c12e043e18929563119efb6fb2` (Dec 2024; matches the flat
`bullet_lib::{inputs, loader, ...}` API and every symbol in `training/*.rs`)
and drop the configs into bullet's `examples/`.

Scaled-down run (all inside `minifish-train`):
```bash
podman run --rm -v "$PWD:/work" -w /work/training/pytorch minifish-train bash get_data_sample.sh /work/training/data 150
```
```bash
podman run --rm -v "$PWD:/work" -w /work/training/pytorch minifish-train python3 train.py --data /work/training/data/UHO.pdist.iter-1.sample.bullet.bin --superbatches 2 --positions-per-sb 1000000 --lr 0.0015 --wdl-start 0 --wdl-end 0 --out /work/training/checkpoints/s1-smoke
```
(then stage 2 with `--resume .../s1-smoke/final.pt --lr 0.000125 --wdl-end 0.1`
on the S2 sample file; ~185k positions/s on this CPU.)

Export + build an engine with the new net (16-bit dev path, no 8-bit
packing tables needed):
```bash
podman run --rm -v "$PWD:/work" -w /work/training/pytorch minifish-train python3 export_engine16.py /work/training/checkpoints/s2-smoke/final.pt /work/src/mynet.nnue16 --qa 101 --qb 160
```
```bash
cd src && make clean && make -j build ARCH=x86-64-bmi2 EXTRACFLAGS='-DEVAL_16BIT -DEvalFile=\"mynet.nnue16\"' && mv stockfish stockfish-mynet
```
Then A/B it: `harness/match.py --engine1 src/stockfish-mynet --engine2 src/stockfish --nodes 30000 --games 200`.

For a final submission-sized build, the 8-bit packing trick applies
(`compress_nnue.py` / `rearrange_nnue.py` + regenerated lookup tables in
`nnue_init.c`) — or, for binary/ternary nets, the new bit-packing exporter
replaces it entirely (see EXPERIMENT_NOTES.md).

## Python env

Project-local venv at `.venv/` with `chess` (python-chess) installed:
`python3 -m venv .venv && .venv/bin/pip install chess`
