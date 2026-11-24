# Training on a Mac (Apple M2 Max, 64 GB, 1 TB)

The Mac **trains**; the x86-64 Linux laptop does **everything with engines**.

- **Training on the Mac.** Containers on macOS get no GPU, so the training steps run natively
  with PyTorch's Apple GPU backend (MPS).
- **Engines on the laptop.** Kaggle's engines are x86-64 AVX2 builds, so engine builds, sizes,
  RAM tests and matches run on the laptop. Checkpoints are small (a few MB), so moving
  `results/` between the machines is quick.

All four experiments' `pipeline.sh` know this. On the Mac, an engine step prints
`-> ... on the x86-64 Linux machine` and stops. Rerun the same command on Linux and it skips
the finished training and does the engine part.

| step | Mac (native, MPS) | Linux laptop (containers) |
|---|---|---|
| training, export, unit tests, Bot D split + Python equivalence, Hessian, halves diagnostic | yes | yes (CPU, slow) |
| engine builds, submission sizes, RAM/bench, bit-exact C tests, SPRTs/matches, xnor packaging | no | yes |
| Level 0 with bullet (CUDA only) | no: use `level0-torch` or linrock's shipped network (below) | needs an NVIDIA GPU |

## 1. Setup (once)

Copy the project to the Mac, keeping `minifish/` and `xnorchess/` side by side. Include
xnorchess's CCRL positions (`xnorchess/data/ccrl/train.bin`, `test.bin`, 0.65 GB), which the xnor
experiment needs:

```bash
mkdir -p ~/Chess && rsync -a --exclude '.venv*' --exclude 'results/' ubuntu@<laptop>:Documentos/Chess/minifish ubuntu@<laptop>:Documentos/Chess/xnorchess ~/Chess/
```

(A USB drive works as well.) Then install the Python environment. The script uses Homebrew for
Python 3.12, zstd and xz, creates `minifish/.venv-mac`, checks that the GPU is visible and runs the
device tests:

```bash
~/Chess/minifish/mac/setup.sh
```

You should see `Apple GPU (MPS) available: True`. The tests should end with `device checks
passed`, including one line per network: `Bot A/B/D: forward and backward on mps == CPU`.

## 2. Download the data (~350 GB, do not decompress)

linrock's data (Hugging Face `linrock/bullet-training-data`): 10 S1 files (Stockfish-scored)
and 12 S2 files (lc0). The `.zst` files total about 350 GB. All four trainers read `.zst`
**directly** (streamed through `zstd -dc`), so nothing needs to be extracted. Measured: the
loader delivers 0.82 M positions/s from `.zst` vs 0.85 M/s from plain files (within noise), and
zstd decompresses about 10× faster than training consumes data, in a separate process. Plain
files would only make a resume in the middle of a file about a minute faster. Decompressed, the
data is about 700 GB (`get_data.sh "$DATA" --decompress` deletes each `.zst` after extracting it).
That fits on a 2 TB disk but buys nothing here. Plain files are only needed by bullet (Level 0),
which needs CUDA and cannot run on a Mac.

```bash
export DATA=~/chessdata
```

```bash
caffeinate -i ~/Chess/minifish/wide_ternary/level0/get_data.sh "$DATA"
```

Downloads resume: rerun the same command after an interruption. Time is about 2 h at
50 MB/s or about 8 h at 100 Mbit/s. To check a file afterwards: `zstd -t "$DATA"/S1/UHO.pdist.iter-1.bullet.bin.zst`.
If you ever want one file uncompressed, `zstd -d <file>.zst` writes it next to the original,
at about 2× the size.

**Every terminal that runs a pipeline needs `export DATA=~/chessdata`.** Without it the
pipelines look in `minifish/training/data`, which holds only the small sample files.

## 3. Running long jobs

- Keep the Mac awake: prefix commands with `caffeinate -i`.
- Keep a log: append `2>&1 | tee -a train.log`.
- A run that stops for any reason (sleep, reboot, Ctrl+C) continues from `latest.pt` when you
  rerun the same command.
- Before each experiment, run its `bench` step. It times about 200 batches on the GPU and
  prints the real hours per run, which replaces the estimates below.

## 4. The experiments on the Mac

Run each block from its folder (`cd ~/Chess/minifish/<folder>`). Each line is one command.

**Bot A (`wide_ternary`)**, plus Level 0:

```bash
./pipeline.sh bench 256
```

```bash
caffeinate -i ./pipeline.sh pilot
```

```bash
caffeinate -i ./pipeline.sh train <HL>
```

```bash
caffeinate -i ./pipeline.sh level0-torch
```

- `pilot` trains HL 192/224/256 for 10% of the schedule. The size comparison that picks `<HL>`
  then runs on Linux.
- `train` trains 3 seeds.
- `level0-torch` is linrock's recipe in PyTorch (float HL 64). It writes a linrock-format
  `.nnue` file, and Linux turns that into a match engine. Note that it is not bullet itself.

**Bot B (`sparsed_sherry`)**:

```bash
./pipeline.sh unit
```

```bash
./pipeline.sh bench 240
```

```bash
caffeinate -i ./pipeline.sh pilot
```

```bash
caffeinate -i ./pipeline.sh pilot bprime
```

```bash
caffeinate -i ./pipeline.sh train 240 B
```

```bash
caffeinate -i ./pipeline.sh train 240 noarenas
```

```bash
caffeinate -i ./pipeline.sh train 240 bprime
```

Use the HL that the pilot sizes choose on Linux; 240 is expected.

**xnor (`xnor`)**:

```bash
./pipeline.sh unit
```

```bash
./pipeline.sh bench
```

```bash
caffeinate -i ./pipeline.sh train joint
```

```bash
caffeinate -i ./pipeline.sh train detached
```

**Bot D (`wide_binary`)**. It needs the HL 144 mother, chosen on Linux from Bot A's evaluation
of the 3 seeds:

```bash
./pipeline.sh unit
```

```bash
caffeinate -i ./pipeline.sh hessian
```

```bash
caffeinate -i ./pipeline.sh mother
```

```bash
MOTHER=../wide_ternary/results/runs/hl144-seed<best>/stage2-final.pt ./pipeline.sh split
```

```bash
./pipeline.sh bench
```

```bash
caffeinate -i ./pipeline.sh train
```

```bash
caffeinate -i ./pipeline.sh control
```

The split step runs the Python half of the equivalence test; the C half runs on Linux.

## 5. Back on the Linux laptop

Copy the results over:

```bash
rsync -a <mac>:Chess/minifish/wide_ternary/results/ ~/Documentos/Chess/minifish/wide_ternary/results/
```

Do the same for `sparsed_sherry`, `xnor` and `wide_binary`. Then rerun the same pipeline
commands there; training is skipped because the checkpoints exist:

- **Level 0 match engine:** `wide_ternary/pipeline.sh level0-engine shipped` builds linrock's
  shipped network, already done. Its bench node count is identical to linrock's engine. Or
  build the PyTorch reproduction with
  `level0-engine results/level0/torch-run1/HL64-qa101-qb160-L0torch.nnue`. Point the other
  pipelines at it with `L0_ENGINE=...`.
- **Bot A:** `pilot` (sizes → `<HL>`), `test <HL> <seed>`, `eval <HL>`, `report <HL>`.
- **Bot B:** `pilot`, `pilot bprime`, `test`, `eval`, `report`.
- **xnor:** `baseline`, `package joint|detached`, `eval joint|detached`, `report`.
- **Bot D:** `split` (C half), `test <run>`, `diag <run>`, `eval <run>`, `eval-control`, `report`.

## 6. Rough training time on the M2 Max

These are estimates, not measurements: I could not run anything on the Mac.
- **NNUE trainers (Bots A, B, D):** about **0.8–2 M positions/s**. The GPU work per position is
  small (dense one-hot × weights). The limit is more likely decoding the records on the CPU:
  about 0.94 M/s on this laptop's i5 after this change, probably 1.5–2.5 M/s on the M2 Max.
- **xnor CNN:** about **0.15–0.4 M positions/s**. Its 24-channel convolutions on 8×8 boards use
  the GPU poorly.
- **For scale, on this laptop's CPU:** Bot A 71 k/s, Bot B 75 k/s, Bot D 84 k/s, xnor 11 k/s.

A full linrock schedule is 220 superbatches = **22.0 billion positions**.

| experiment | what is trained | positions | estimate |
|---|---|---|---|
| **Bot A** (`wide_ternary`) | 3 pilots (10%) + 3 seeds | 73 B | **10–25 h** |
| Level 0 in PyTorch (optional) | 1 float HL64 run | 22 B | 3–8 h |
| **Bot B** (`sparsed_sherry`) | 6 pilots + 3 variants × 3 seeds | 211 B | **30–75 h** (1 seed per variant: 11–27 h) |
| **xnor** | joint + detached | 44 B | **30–80 h** (one variant: 15–40 h) |
| **Bot D** (`wide_binary`) | mother HL144 × 3 seeds + fine-tune (2.4 B) + control (2.4 B) + Hessian (minutes) | 71 B | **10–25 h** (fine-tune and control alone: under 2 h) |

Everything together is about 3.5–9 days of GPU time. Suggested order:
1. Bot A (its HL and engines feed Bots B and D);
2. Bot D's mother;
3. Bot B with 1 seed per variant;
4. xnor;
5. the remaining seeds.

Linux matches run in parallel with Mac training. SPRT time depends on the Elo gap and is not
included.

### For comparison: AWS g6.xlarge (1× L4) and DigitalOcean H100 droplet

On NVIDIA machines everything runs in the containers of the experiments' READMEs. That includes
bullet for Level 0 (which needs the ~700 GB of decompressed data) and the engine and match steps.
The batches are decoded on the GPU, so the CPU decoding limit of the Mac disappears.

Expected speeds (estimates, like the Mac's; `bench` gives the real figure in a minute):

| | AWS g6.xlarge | DO H100 | Mac M2 Max |
|---|---|---|---|
| NNUE trainers (Bots A, B, D) | 2–4 M positions/s | 5–10 M/s | 0.8–2 M/s |
| xnor CNN | 1–1.5 M/s | 3–6 M/s | 0.15–0.4 M/s |

- **g6.xlarge:** GPU compute is the limit.
- **H100:** the limit is more likely Python and kernel-launch overhead per batch than the GPU
  itself. Bot A/B's untested `--compile` option may help there.

| experiment | g6.xlarge (L4) | DO H100 | Mac M2 Max |
|---|---|---|---|
| Bot A (3 pilots + 3 seeds) | 5–10 h | 2–4 h | 10–25 h |
| Level 0 | bullet, ~1–3 h | bullet, ~0.5–2 h | PyTorch, 3–8 h |
| Bot B (6 pilots + 9 runs) | 15–29 h | 6–12 h | 30–75 h |
| xnor (2 runs) | 8–12 h | 2–4 h | 30–80 h |
| Bot D (mother × 3 + fine-tune + control) | 5–10 h | 2–4 h | 10–25 h |
| **total** | **34–65 h** | **12–26 h** | **83–213 h** |
| **GPU cost** | **about $27–52** | **about $42–114** | 0 |

- **Prices:**
  - g6.xlarge: $0.805/h on demand (us-east-1); spot is about $0.37/h if you accept interruptions,
    which the trainers survive thanks to resume.
  - DO H100: $3.39/h (third-party listings) to $4.41/h (DigitalOcean's docs).
- **Storage:**
  - g6.xlarge: add the EBS volume for the data (about 450 GB for the `.zst` files, about 800 GB
    if bullet's decompressed files are kept too).
  - DO H100: the 5 TB scratch disk is included.
- **Matches:** the g6.xlarge's 4 vCPUs (2 physical cores) are too few for fast matches, so keep
  those on the laptop. The H100 droplet's 20 vCPUs can run them.

## What changed for the Mac (also works on CUDA and CPU)

- **`wide_ternary/train/devices.py`:**
  - device choice is CUDA → MPS → CPU;
  - outside CUDA, batches are decoded on the CPU in the loader's prefetch thread;
  - on MPS the feature-transformer sum is a dense one-hot × weights product instead of
    `embedding_bag`, with the same results (tested).
- **Decoder:** rewritten with 8/32-bit integers, 1.9× faster, identical to the original on 1M
  records. The loader now stops its thread cleanly. Before, a thread still decoding at exit
  could crash Python and make a finished run exit with an error.
- **`run.sh`:** native mode, automatic on macOS (`NATIVE=1` forces it). No float64 on the
  GPU. Every export runs on the CPU.
- **New Level 0 tools:** `level0/torch_export.py` (re-exporting linrock's own network gives his
  file byte for byte, apart from his name in the padding) and `pipeline.sh level0-torch /
  level0-engine`.
- **New test:** `wide_ternary/tests/test_devices.py`. On the Mac it compares MPS with the CPU
  for Bots A, B and D.
