#!/bin/bash
# xnor_1x24_fp_ends trained with linrock's data and recipe, end to end. Run from minifish/xnor.
#
#   ./pipeline.sh unit                     unit tests (CPU, ~1 min)
#   ./pipeline.sh bench [variant]          GPU speed, projected hours per run (saves nothing)
#   ./pipeline.sh train [variant]          two-stage training, one run per seed in $SEEDS (resumes)
#   ./pipeline.sh package [variant]        export_weights.py -> .packed.bin -> Kaggle submission + engine `e`
#   ./pipeline.sh baseline                 the same for your CCRL-trained xnor_1x24_fp_ends (xnorchess/models)
#                                          and linrock's engine (full UCI build)
#   ./pipeline.sh eval [variant]           matches (fastchess, fixed number of games):
#                                            xnor-linrock vs xnor-CCRL   at $NODES MCTS rollouts and at 10+0.1
#                                            xnor-linrock vs linrock     at 10+0.1
#                                            xnor-CCRL    vs linrock     at 10+0.1
#   ./pipeline.sh report                   Elo table, sizes, CCRL validation of every network
#
# variant:  joint     value on linrock data + policy on CCRL, one shared body (default)
#           detached  same, but the policy gradient does not reach the body (--detach-policy):
#                     the body is trained by linrock's value loss alone
# Environment: DATA (host folder with S1/ and S2/), SEEDS ("1"), TRAIN_ARGS (extra train_xnor.py
#   arguments), NODES (800), ROUNDS (200 = 400 games per match), CONCURRENCY
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")"
SEEDS="${SEEDS:-1}"
CFG=configs/xnor_linrock.yml
DP="$(./run.sh --data-path)"         # /data in the containers, $DATA in native (Mac) mode
S1="$DP/S1/UHO.pdist.iter-*.bullet.bin*"
S2="$DP/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-*.bullet.bin*"
XNORCHESS=../../xnorchess
BASE_PT="$XNORCHESS/models/xnor_1x24_fp_ends/latest.pt"
BASE_CFG="$XNORCHESS/configs/xnor_1x24_fp_ends.yml"

engine_host() {   # engine builds / sizes / matches happen on the x86-64 Linux machine
  if [ "$(./run.sh --native)" = 1 ]; then
    echo "-> $1: on the x86-64 Linux machine (copy results/ there and rerun the same command; see ../MAC.md)" >&2
    return 1
  fi
}

variant() {
  case "${1:-joint}" in
    joint)    VARGS="" ;;
    detached) VARGS="--detach-policy" ;;
    *) echo "variant must be joint or detached" >&2; exit 2 ;;
  esac
  V="${1:-joint}"
}

package() {   # <config> <checkpoint .pt> <out dir>
  local cfg="$1" pt="$2" out="$3"
  mkdir -p "$out"
  ./run.sh cpu python3 "$XNORCHESS/export_weights.py" --config "$cfg" --model "$pt" --out "$out/weights.packed.bin" \
    | tail -4
  "$XNORCHESS/c/package.sh" --config "$cfg" --model "$out/weights.packed.bin" | tee "$out/package.txt"
  cp "$XNORCHESS/c/build/e" "$XNORCHESS/c/build/submission.tar.gz" "$out/"
}

case "${1:-}" in
  unit)
    ./run.sh cpu python3 tests/test_xnor.py --data "$DP" ;;
  bench)
    variant "${2:-joint}"
    ./run.sh gpu python3 train/train_xnor.py --out results/bench --s1-data "$S1" --s2-data "$S2" \
      --benchmark 200 $VARGS ${TRAIN_ARGS:-} ;;
  train)
    variant "${2:-joint}"
    for seed in $SEEDS; do
      ./run.sh gpu python3 train/train_xnor.py --out "results/runs/xnor_linrock-$V-seed$seed" --seed "$seed" \
        --s1-data "$S1" --s2-data "$S2" $VARGS ${TRAIN_ARGS:-}
    done ;;
  package)
    engine_host "packaging" || exit 0
    variant "${2:-joint}"
    for seed in $SEEDS; do
      run="results/runs/xnor_linrock-$V-seed$seed"
      package "$CFG" "$run/stage2-final.pt" "$run/engine"
    done ;;
  baseline)
    engine_host "baseline engines" || exit 0
    package "$BASE_CFG" "$BASE_PT" results/baseline_ccrl/engine
    ../wide_ternary/run.sh build bash scripts/build_engine.sh ../src ../xnor/results/linrock bench ;;
  eval)
    engine_host "matches" || exit 0
    variant "${2:-joint}"
    base=results/baseline_ccrl/engine/e
    lin=results/linrock/stockfish-bench
    [ -x "$base" ] && [ -x "$lin" ] || { echo "run ./pipeline.sh baseline first" >&2; exit 1; }
    for seed in $SEEDS; do
      new="results/runs/xnor_linrock-$V-seed$seed/engine/e"
      [ -x "$new" ] || { echo "$new missing: ./pipeline.sh package $V" >&2; exit 1; }
      eval/match.sh "$V-seed$seed-vs-ccrl" "$new" "$base" nodes
      eval/match.sh "$V-seed$seed-vs-ccrl" "$new" "$base" tc
      eval/match.sh "$V-seed$seed-vs-linrock" "$new" "$lin" tc
    done
    eval/match.sh "ccrl-vs-linrock" "$base" "$lin" tc ;;
  report)
    python3 eval/report.py ;;
  *) sed -n '2,23p' "$0"; exit 2 ;;
esac
