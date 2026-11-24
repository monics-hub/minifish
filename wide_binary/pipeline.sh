#!/bin/bash
# Bot D (binary NNUE from ternary weight splitting of a Bot A "mother"), end to end.
# Run from minifish/wide_binary. Every step resumes or skips what exists.
#
#   ./pipeline.sh unit                  unit tests (TWS, split equivalence, quantizer, export, Hessian method)
#   ./pipeline.sh hessian               spec 0: lambda_max of linrock's net: float / TWN ternary / binary
#   ./pipeline.sh mother                train the mother: Bot A at HL $MOTHER_HL, 3 seeds (wide_ternary);
#                                       pick the best seed with Bot A's eval/report, then set MOTHER
#   ./pipeline.sh split                 spec 1-2: TWS of $MOTHER -> results/split/hl<W>/ and the mandatory
#                                       equivalence test (Python float + integer, and both C engines)
#   ./pipeline.sh bench                 GPU speed of the fine-tuning
#   ./pipeline.sh train [seed]          spec 3: binary fine-tuning from the split -> results/runs/botd-hl<W>-seed<s>
#   ./pipeline.sh control               spec 7: same recipe from random weights -> results/runs/scratch-hl<W>-seed1
#   ./pipeline.sh test <run>            spec 5: bit-exact trainer vs C, size < 64 KiB, RAM, bench nodes/s
#   ./pipeline.sh diag <run>            spec 6: halves still cancelling, latent histogram
#   ./pipeline.sh eval <run>            spec 7: SPRTs at 50k nodes [0, 5] and 10+0.1 [-5, 0] vs the mother,
#                                       Bot A ($BOTA_ENGINE) and Level 0 ($L0_ENGINE)
#   ./pipeline.sh eval-control          Bot D vs the from-scratch control, [0, 5] at both limits
#   ./pipeline.sh report
# <run> is a folder name in results/runs/ (e.g. botd-hl288-seed1, scratch-hl288-seed1).
# Environment:
#   DATA         host folder with S2/ (and S1/ for the mother)            [training]
#   MOTHER_HL    144 (largest mother whose binary split fits in 64 KiB: 288 rows; 192 -> 384 does not fit)
#   MOTHER       mother checkpoint (default ../wide_ternary/results/runs/hl$MOTHER_HL-seed1/stage2-final.pt)
#   SEEDS        mother seeds ("1 2 3");  TRAIN_ARGS extra train_botd.py arguments
#   LAYOUT       .wtb layout (0 = one sign bitmap per row, the spec's; 1 = partner rows as XOR)
#   BOTA_ENGINE  Bot A engine at its chosen HL (e.g. ../wide_ternary/results/runs/hl192-seed1/stockfish-bench)
#   L0_ENGINE    Level 0 engine (default ../wide_ternary/results/level0/l0-run1/stockfish-bench)
#   DIAG_DATA    .bullet.bin(.zst) used by diag (default: the first S2 file; its first positions)
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")"
MOTHER_HL="${MOTHER_HL:-144}"
W=$((2 * MOTHER_HL))
MOTHER="${MOTHER:-../wide_ternary/results/runs/hl$MOTHER_HL-seed1/stage2-final.pt}"
LAYOUT="${LAYOUT:-0}"
DP="$(./run.sh --data-path)"         # /data in the containers, $DATA in native (Mac) mode
S2="$DP/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-*.bullet.bin*"
L0_ENGINE="${L0_ENGINE:-../wide_ternary/results/level0/l0-run1/stockfish-bench}"
BOTA_ENGINE="${BOTA_ENGINE:-}"
DIAG_DATA="${DIAG_DATA:-$DP/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-1.bullet.bin.zst}"
BUILD=../wide_ternary/scripts/build_engine.sh
SPLIT="results/split/hl$W"

engine_host() {   # engine builds / sizes / matches happen on the x86-64 Linux machine
  if [ "$(./run.sh --native)" = 1 ]; then
    echo "-> $1: on the x86-64 Linux machine (copy results/ there and rerun the same command; see ../MAC.md)" >&2
    return 1
  fi
}

export_run() {   # <run dir>
  ./run.sh cpu python3 train/botd_export.py "$1/final.pt" --layout "$LAYOUT"
}

case "${1:-}" in
  unit)
    ./run.sh cpu python3 tests/test_botd.py ;;
  hessian)
    ./run.sh gpu python3 diag/hessian.py --data "$S2" --out results/hessian.json ;;
  mother)
    SEEDS="${SEEDS:-1 2 3}" ../wide_ternary/pipeline.sh train "$MOTHER_HL" ;;
  split)
    [ -s "$MOTHER" ] || { echo "mother $MOTHER missing (./pipeline.sh mother, then MOTHER=...)" >&2; exit 1; }
    [ -s "$SPLIT/split.pt" ] || ./run.sh cpu python3 train/split.py "$MOTHER" --out "$SPLIT" --layout "$LAYOUT"
    ./run.sh cpu python3 tests/test_split.py "$SPLIT"                       # Python: float + integer
    engine_host "the C part of the split test" || exit 0
    ./run.sh build bash "$BUILD" engine "$SPLIT/botd" trace "$SPLIT/split.wtb"
    ./run.sh build bash "$BUILD" ../wide_ternary/engine "$SPLIT/mother" trace "$SPLIT/mother.wtn"
    ./run.sh cpu python3 tests/test_split.py "$SPLIT" --engines "$SPLIT/botd/stockfish-trace" \
      "$SPLIT/mother/stockfish-trace" ;;
  bench)
    ./run.sh gpu python3 train/train_botd.py --init "$SPLIT/split.pt" --out results/bench --data "$S2" \
      --benchmark 200 ${TRAIN_ARGS:-} ;;
  train)
    seed="${2:-1}"; run="results/runs/botd-hl$W-seed$seed"
    [ -s "$SPLIT/split.pt" ] || { echo "run ./pipeline.sh split first" >&2; exit 1; }
    [ -s "$run/final.pt" ] || ./run.sh gpu python3 train/train_botd.py --init "$SPLIT/split.pt" --out "$run" \
      --data "$S2" --seed "$seed" ${TRAIN_ARGS:-}
    export_run "$run" ;;
  control)
    run="results/runs/scratch-hl$W-seed1"
    [ -s "$run/final.pt" ] || ./run.sh gpu python3 train/train_botd.py --scratch --mother-hidden "$MOTHER_HL" \
      --out "$run" --data "$S2" --seed 1 ${TRAIN_ARGS:-}
    export_run "$run" ;;
  test)
    engine_host "tests" || exit 0
    run="results/runs/${2:?run}"; net="$run/final.wtb"
    ./run.sh build bash "$BUILD" engine "$run" trace "$net"
    ./run.sh cpu python3 tests/test_bitexact.py --engine "$run/stockfish-trace" --net "$net" \
      --checkpoint "$run/final.pt" --positions 1000
    python3 ../wide_ternary/tests/size_report.py "$net" --engine-src engine --label "Bot D" --out "$run/size"
    python3 ../wide_ternary/tests/check_ram_bench.py --net "$net" --engine-src engine --label "Bot D" \
      --out "$run/ram_bench" ;;
  diag)
    run="results/runs/${2:?run}"
    ./run.sh cpu python3 diag/halves.py "$run/final.pt" --split "$SPLIT/split.pt" --data "$DIAG_DATA" ;;
  eval|eval-control)
    engine_host "SPRTs" || exit 0
    export SPRT_OUT_DIR="$PWD/results/sprt"
    bench_of() {   # <engine src> <out dir> <net> -> prints the bench engine path
      [ -x "$2/stockfish-bench" ] || ./run.sh build bash "$BUILD" "$1" "$2" bench "$3" >&2
      realpath "$2/stockfish-bench"
    }
    if [ "$1" = eval-control ]; then
      d=$(bench_of engine "results/runs/botd-hl$W-seed1" "results/runs/botd-hl$W-seed1/final.wtb")
      c=$(bench_of engine "results/runs/scratch-hl$W-seed1" "results/runs/scratch-hl$W-seed1/final.wtb")
      ../wide_ternary/eval/sprt.sh "botd-hl$W-vs-scratch" "$d" "$c" nodes 0 5
      ../wide_ternary/eval/sprt.sh "botd-hl$W-vs-scratch" "$d" "$c" tc 0 5
      exit 0
    fi
    name="${2:?run}"; run="results/runs/$name"
    new=$(bench_of engine "$run" "$run/final.wtb")
    mom=$(bench_of ../wide_ternary/engine "$SPLIT/mother" "$SPLIT/mother.wtn")
    for base in mother bota l0; do
      case $base in mother) eng="$mom" ;; bota) eng="$BOTA_ENGINE" ;; l0) eng="$L0_ENGINE" ;; esac
      if [ -z "$eng" ] || [ ! -x "$eng" ]; then echo "skipping $base: engine '$eng' not found" >&2; continue; fi
      ../wide_ternary/eval/sprt.sh "$name-vs-$base" "$new" "$(realpath "$eng")" nodes 0 5
      ../wide_ternary/eval/sprt.sh "$name-vs-$base" "$new" "$(realpath "$eng")" tc -5 0
    done ;;
  report)
    python3 eval/report.py ;;
  *) sed -n '2,33p' "$0"; exit 2 ;;
esac
