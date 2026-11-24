#!/bin/bash
# Bot A, end to end, on the GPU droplet. Run from minifish/wide_ternary. Each step resumes.
#
#   ./pipeline.sh bench  <HL>           GPU speed and projected hours per run (saves nothing)
#   ./pipeline.sh pilot                 short runs at HL 192 / 224 / 256 -> export -> submission sizes
#                                       -> the largest HL that fits (spec item 1)
#   ./pipeline.sh train  <HL>           full two-stage training for each seed in $SEEDS
#   ./pipeline.sh test   <HL> <seed>    tests (i) bit-exact, (ii) size, (iii) RAM, (iv) bench
#   ./pipeline.sh eval   <HL>           SPRT vs Level 0 for every seed: 50k nodes [0, 5], 10+0.1 [-5, 0]
#   ./pipeline.sh report <HL>           spec item 8 table (best seed, mean, z, bits/weight vs H(z))
#   ./pipeline.sh level0-torch          Level 0 without bullet (Mac): linrock's recipe in this trainer
#                                       (float, HL 64) -> results/level0/torch-run1/HL64-qa101-qb160-L0torch.nnue
#   ./pipeline.sh level0-engine <net>   (Linux) pack a bullet-layout .nnue and build its match engine
#                                       -> results/level0/<name>/stockfish-bench; <net> = shipped for
#                                       linrock's own network, or the file written by level0-torch
#
# Environment:
#   DATA         host folder with S1/ and S2/ (.bullet.bin or .bullet.bin.zst)   [required for training]
#   SEEDS        "1 2 3"
#   LAYOUT       export layout: 0 = spec (+1/-1 bitmaps), 2 = nonzero bitmap + signs (~12% smaller)
#   PILOT_S1_SB  10, PILOT_S2_SB 12   (pilot length: 10% of the full 100 + 120 superbatches)
#   TRAIN_ARGS   extra train.py arguments (e.g. "--lr-mult 3 --export-aware")
#   L0_ENGINE    Level 0 UCI engine (default results/level0/l0-run1/stockfish-bench, from level0/reproduce.sh)
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")"
SEEDS="${SEEDS:-1 2 3}"
LAYOUT="${LAYOUT:-0}"
DP="$(./run.sh --data-path)"         # /data in the containers, $DATA in native (Mac) mode
S1="$DP/S1/UHO.pdist.iter-*.bullet.bin*"
S2="$DP/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-*.bullet.bin*"
L0_ENGINE="${L0_ENGINE:-results/level0/l0-run1/stockfish-bench}"

engine_host() {   # engine builds / sizes / matches happen on the x86-64 Linux machine
  if [ "$(./run.sh --native)" = 1 ]; then
    echo "-> $1: on the x86-64 Linux machine (copy results/ there and rerun the same command; see ../MAC.md)" >&2
    return 1
  fi
}

train() {   # <out> <hidden> <seed> [extra args]
  local out="$1" hl="$2" seed="$3"; shift 3
  ./run.sh gpu python3 train/train.py --out "$out" --hidden "$hl" --seed "$seed" \
    --s1-data "$S1" --s2-data "$S2" ${TRAIN_ARGS:-} "$@"
  ./run.sh cpu python3 train/export.py "$out/stage2-final.pt" --layout "$LAYOUT"
}

case "${1:-}" in
  bench)
    ./run.sh gpu python3 train/train.py --out results/bench --hidden "${2:-256}" --s1-data "$S1" \
      --s2-data "$S2" --benchmark 200 ${TRAIN_ARGS:-} ;;
  pilot)
    nets=()
    for hl in 192 224 256; do
      out="results/pilot/hl$hl"
      [ -s "$out/stage2-final.pt" ] || train "$out" "$hl" 1 --s1-sb "${PILOT_S1_SB:-10}" --s2-sb "${PILOT_S2_SB:-12}"
      ./run.sh cpu python3 train/export.py "$out/stage2-final.pt" --layout 0 --out "$out/net_layout0.wtn"
      ./run.sh cpu python3 train/export.py "$out/stage2-final.pt" --layout 2 --out "$out/net_layout2.wtn"
      nets+=("$out/net_layout0.wtn" "$out/net_layout2.wtn")
    done
    engine_host "pilot submission sizes" || exit 0
    python3 tests/size_report.py "${nets[@]}" --out results/pilot/size ;;
  train)
    hl="${2:?HL}"
    for seed in $SEEDS; do train "results/runs/hl$hl-seed$seed" "$hl" "$seed"; done ;;
  test)
    engine_host "tests" || exit 0
    hl="${2:?HL}"; seed="${3:?seed}"; run="results/runs/hl$hl-seed$seed"
    net="$run/stage2-final.wtn"
    ./run.sh build bash scripts/build_engine.sh engine "$run" trace "$net"
    # CPU image (Debian bookworm): runs the engine binary; the GPU image's Ubuntu glibc may be too old
    ./run.sh cpu python3 tests/test_bitexact.py --engine "$run/stockfish-trace" --net "$net" \
      --checkpoint "$run/stage2-final.pt" --positions 1000
    python3 tests/size_report.py "$net" --out "$run/size"
    python3 tests/check_ram_bench.py --net "$net" --out "$run/ram_bench" ;;
  eval)
    engine_host "SPRTs" || exit 0
    hl="${2:?HL}"
    [ -x "$L0_ENGINE" ] || { echo "Level 0 engine $L0_ENGINE missing: run level0/reproduce.sh" >&2; exit 1; }
    for seed in $SEEDS; do
      run="results/runs/hl$hl-seed$seed"
      ./run.sh build bash scripts/build_engine.sh engine "$run" bench "$run/stage2-final.wtn"
      eval/sprt.sh "hl$hl-seed$seed" "$run/stockfish-bench" "$L0_ENGINE" nodes 0 5
      eval/sprt.sh "hl$hl-seed$seed" "$run/stockfish-bench" "$L0_ENGINE" tc -5 0
    done ;;
  report)
    python3 eval/report.py "${2:?HL}" --seeds $SEEDS ;;
  level0-torch)
    out=results/level0/torch-run1
    [ -s "$out/stage2-final.pt" ] || ./run.sh gpu python3 train/train.py --out "$out" --quant none --hidden 64 \
      --lr-mult 1 --wd-s2 0.01 --s1-data "$S1" --s2-data "$S2" ${TRAIN_ARGS:-}
    ./run.sh cpu python3 level0/torch_export.py "$out/stage2-final.pt" ;;
  level0-engine)
    engine_host "Level 0 engine" || exit 0
    net="${2:?net or shipped}"; name=$(basename "${net%.nnue}")
    [ "$net" = shipped ] && net=../src/HL64-qa101-qb160-S2-T77novT79maraprmay.nnue && name=shipped
    out="results/level0/$name"
    ./run.sh build bash level0/pack.sh "$net" "$out"
    base="$(basename "${net%.nnue}")"
    ./run.sh build bash scripts/build_engine.sh ../src "$out" bench "$out/$base.nnue16"
    echo "Level 0 match engine: $out/stockfish-bench (L0_ENGINE=$PWD/$out/stockfish-bench)" ;;
  *) sed -n '2,27p' "$0"; exit 2 ;;
esac
