#!/bin/bash
# Bot B (3:4 "Sherry" ternary NNUE), end to end. Run from minifish/sparsed_sherry. Each step resumes.
#
#   ./pipeline.sh unit                          unit tests: 736 inputs, quantizers, STE, Arenas, file format (CPU)
#   ./pipeline.sh sizes [HL ...]                random 3:4 networks -> real submission sizes (CPU, no data needed)
#                                               default HL 320 256 240 224
#   ./pipeline.sh bench  <HL> [variant]         GPU speed and projected hours per run (saves nothing)
#   ./pipeline.sh pilot  [variant]              short runs at $PILOT_HLS -> export -> submission sizes -> largest HL that fits
#   ./pipeline.sh train  <HL> [variant]         full two-stage training, one run per seed in $SEEDS
#   ./pipeline.sh test   <HL> <seed> [variant]  bit-exact + one zero per block, size < 64 KiB, RAM, bench nodes/s
#   ./pipeline.sh eval   <HL> [variant]         SPRTs vs Level 0 and vs Bot A: 50k nodes [0, 5], 10+0.1 [-5, 0]
#   ./pipeline.sh report                        all variants: per seed, best seed, mean, sizes, weight trapping
#
# variant:  B         Bot B: exact 3:4 + Arenas (default)
#           noarenas  ablation (a): lambda = 0 throughout
#           bprime    ablation (b): at most 3 of 4 (top-3 AND TWN threshold), Bot A's 2-bit .wtn file,
#                     Bot A's engine
# Environment:
#   DATA        host folder with S1/ and S2/ (.bullet.bin or .bullet.bin.zst)     [training]
#   SEEDS       "1 2 3"
#   PILOT_HLS   "256 240 224"  (bprime: "240 208 176")
#   PILOT_S1_SB 10, PILOT_S2_SB 12  (10% of the full 100 + 120 superbatches)
#   TRAIN_ARGS  extra train_sherry.py arguments (e.g. "--lr-mult 2.5 --wd-s2 0")
#   LAYOUT      B' file layout (0 = two bitmaps, 2 bits/weight as the spec; 2 = Bot A's smaller layout)
#   L0_ENGINE   Level 0 engine   (default ../wide_ternary/results/level0/l0-run1/stockfish-bench)
#   BOTA_ENGINE Bot A engine at its chosen HL/seed, e.g. ../wide_ternary/results/runs/hl192-seed1/stockfish-bench
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")"
SEEDS="${SEEDS:-1 2 3}"
LAYOUT="${LAYOUT:-0}"
DP="$(./run.sh --data-path)"         # /data in the containers, $DATA in native (Mac) mode
S1="$DP/S1/UHO.pdist.iter-*.bullet.bin*"
S2="$DP/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-*.bullet.bin*"
L0_ENGINE="${L0_ENGINE:-../wide_ternary/results/level0/l0-run1/stockfish-bench}"
BOTA_ENGINE="${BOTA_ENGINE:-}"
BUILD="../wide_ternary/scripts/build_engine.sh"

engine_host() {   # engine builds / sizes / matches happen on the x86-64 Linux machine
  if [ "$(./run.sh --native)" = 1 ]; then
    echo "-> $1: on the x86-64 Linux machine (copy results/ there and rerun the same command; see ../MAC.md)" >&2
    return 1
  fi
}

variant() {   # sets VARGS, EXT, ESRC for variant $1
  case "${1:-B}" in
    B)        VARGS="";                            EXT=wts; ESRC=engine ;;
    noarenas) VARGS="--lambda-s1 0 --lambda-s2 0"; EXT=wts; ESRC=engine ;;
    bprime)   VARGS="--quant atmost3";             EXT=wtn; ESRC=../wide_ternary/engine ;;
    *) echo "variant must be B, noarenas or bprime" >&2; exit 2 ;;
  esac
}

train() {   # <out> <hidden> <seed> [extra args]
  local out="$1" hl="$2" seed="$3"; shift 3
  ./run.sh gpu python3 train/train_sherry.py --out "$out" --hidden "$hl" --seed "$seed" \
    --s1-data "$S1" --s2-data "$S2" $VARGS ${TRAIN_ARGS:-} "$@"
  ./run.sh cpu python3 train/sherry_export.py "$out/stage2-final.pt" --layout "$LAYOUT"
}

case "${1:-}" in
  unit)
    ./run.sh cpu python3 tests/test_inputs.py --data "$DP"
    ./run.sh cpu python3 tests/test_quantizer.py ;;
  sizes)
    engine_host "sizes" || exit 0
    shift; hls="${*:-320 256 240 224}"; nets=()
    for hl in $hls; do
      ./run.sh cpu python3 tests/test_bitexact.py --random-net "$hl" --net "results/random/hl$hl.wts"
      nets+=("results/random/hl$hl.wts")
    done
    python3 ../wide_ternary/tests/size_report.py "${nets[@]}" --engine-src engine --label "Bot B" \
      --out results/random/size ;;
  bench)
    variant "${3:-B}"
    ./run.sh gpu python3 train/train_sherry.py --out results/bench --hidden "${2:-240}" --s1-data "$S1" \
      --s2-data "$S2" --benchmark 200 $VARGS ${TRAIN_ARGS:-} ;;
  pilot)
    v="${2:-B}"; variant "$v"
    default_hls="256 240 224"; [ "$v" = bprime ] && default_hls="240 208 176"
    nets=()
    for hl in ${PILOT_HLS:-$default_hls}; do
      out="results/pilot/$v-hl$hl"
      [ -s "$out/stage2-final.pt" ] || train "$out" "$hl" 1 --s1-sb "${PILOT_S1_SB:-10}" --s2-sb "${PILOT_S2_SB:-12}"
      [ -s "$out/stage2-final.$EXT" ] || ./run.sh cpu python3 train/sherry_export.py "$out/stage2-final.pt" --layout "$LAYOUT"
      nets+=("$out/stage2-final.$EXT")
    done
    engine_host "pilot submission sizes" || exit 0
    python3 ../wide_ternary/tests/size_report.py "${nets[@]}" --engine-src "$ESRC" --label "$v" \
      --out "results/pilot/size-$v" ;;
  train)
    hl="${2:?HL}"; v="${3:-B}"; variant "$v"
    for seed in $SEEDS; do train "results/runs/$v-hl$hl-seed$seed" "$hl" "$seed"; done ;;
  test)
    engine_host "tests" || exit 0
    hl="${2:?HL}"; seed="${3:?seed}"; v="${4:-B}"; variant "$v"
    run="results/runs/$v-hl$hl-seed$seed"; net="$run/stage2-final.$EXT"
    ./run.sh build bash "$BUILD" "$ESRC" "$run" trace "$net"
    ./run.sh cpu python3 tests/test_bitexact.py --engine "$run/stockfish-trace" --net "$net" \
      --checkpoint "$run/stage2-final.pt" --positions 1000
    python3 ../wide_ternary/tests/size_report.py "$net" --engine-src "$ESRC" --label "$v" --out "$run/size"
    python3 ../wide_ternary/tests/check_ram_bench.py --net "$net" --engine-src "$ESRC" --label "$v" \
      --out "$run/ram_bench" ;;
  eval)
    engine_host "SPRTs" || exit 0
    hl="${2:?HL}"; v="${3:-B}"; variant "$v"
    [ -x "$L0_ENGINE" ] || { echo "Level 0 engine $L0_ENGINE missing: run ../wide_ternary/level0/reproduce.sh" >&2; exit 1; }
    [ -n "$BOTA_ENGINE" ] || echo "BOTA_ENGINE not set: skipping the matches against Bot A" >&2
    export SPRT_OUT_DIR="$PWD/results/sprt"
    for seed in $SEEDS; do
      run="results/runs/$v-hl$hl-seed$seed"
      ./run.sh build bash "$BUILD" "$ESRC" "$run" bench "$run/stage2-final.$EXT"
      for base in l0 bota; do
        eng="$L0_ENGINE"; [ "$base" = bota ] && eng="$BOTA_ENGINE"
        [ -n "$eng" ] || continue
        ../wide_ternary/eval/sprt.sh "$v-hl$hl-seed$seed-vs-$base" "$(realpath "$run/stockfish-bench")" \
          "$(realpath "$eng")" nodes 0 5
        ../wide_ternary/eval/sprt.sh "$v-hl$hl-seed$seed-vs-$base" "$(realpath "$run/stockfish-bench")" \
          "$(realpath "$eng")" tc -5 0
      done
    done ;;
  report)
    python3 eval/report.py --seeds $SEEDS ;;
  *) sed -n '2,29p' "$0"; exit 2 ;;
esac
