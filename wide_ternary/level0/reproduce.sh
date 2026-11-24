#!/bin/bash
# Level 0: reproduce linrock's network with his own trainer and measure it.
# Run from minifish/wide_ternary on the GPU droplet (DATA = folder with S1/ and S2/
# holding DECOMPRESSED .bullet.bin files, see level0/get_data.sh --decompress).
#
#   DATA=/mnt/data level0/reproduce.sh [run_name]        (default run_name: l0-run1)
#
# Steps (each is skipped when its output already exists, so rerunning resumes):
#   1. bullet training, stage 1 (100 SB) + stage 2 (120 SB)   -> results/level0/<run>/checkpoints/
#   2. requantise with QA=101, QB=160                         -> HL64-qa101-qb160-L0.nnue
#   3. pack like linrock (8-bit submission format + true 16-bit weights)
#   4. engines: submission build with the 8-bit net (size), bench/UCI build with the
#      16-bit net (identical play to the 8-bit build; used for matches)
#   5. size: B_net and the network's compressed size in the 7z payload
# Elo (a) is measured afterwards with eval/elo_refs.sh (see README).
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/.."
RUN="${1:-l0-run1}"
OUT="results/level0/$RUN"
mkdir -p "$OUT/checkpoints"
NET="$OUT/checkpoints/HL64-qa101-qb160-L0.nnue"

if [ ! -s "$NET" ]; then
  echo "== 1-2. bullet training + requantisation (GPU) =="
  ./run.sh bullet bash -c "
    set -e
    cp level0/linrock_l0.rs level0/requant_l0.rs /opt/bullet/examples/
    cd /opt/bullet
    export L0_DATA=/data L0_OUT=/work/wide_ternary/$OUT/checkpoints
    cargo r -r --example linrock_l0
    cargo r -r --example requant_l0"
fi

echo "== 3. pack =="
./run.sh build bash level0/pack.sh "$NET" "$OUT"
base="$(basename "${NET%.nnue}")"

echo "== 4-5. engines and size =="
python3 tests/size_report.py --out "$OUT/size" >/dev/null       # linrock shipped / engine-alone builds
./run.sh build bash scripts/build_engine.sh ../src "$OUT/submission" submission "$OUT/$base.rearranged.8-bit.nnue"
./run.sh build bash scripts/build_engine.sh ../src "$OUT" bench "$OUT/$base.nnue16"
python3 - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
rep = json.load(open(f"{out}/size/size_report.json"))
sub = json.load(open(f"{out}/submission/sizes.json"))["submission_bytes"]
res = {"level0_submission_bytes": sub,
       "level0_net_bytes_in_7z": sub - rep["linrock_engine_only"],
       "linrock_shipped_submission_bytes": rep["linrock_submission"],
       "linrock_shipped_net_bytes_in_7z": rep["linrock_net_bytes"],
       "engine_only_bytes": rep["linrock_engine_only"],
       "B_net_linrock_engine": rep["B_net_linrock_engine"]}
json.dump(res, open(f"{out}/level0.json", "w"), indent=2)
for k, v in res.items():
    print(f"{k:36s} {v:,}")
print(f"\nmatch engine (16-bit, plays like the 8-bit submission): {out}/stockfish-bench")
PY
