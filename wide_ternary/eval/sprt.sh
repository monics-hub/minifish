#!/bin/bash
# SPRT between two UCI engines with fastchess (single thread each; linrock's fixed 896 KiB hash).
#   eval/sprt.sh <name> <engine_new> <engine_base> nodes|tc <elo0> <elo1>
#     nodes : fixed 50,000 nodes per move (frequency independent)
#     tc    : 10 s + 0.1 s per game. fastchess has no Kaggle-style simple delay, so the
#             0.1 s is a Fischer increment (an approximation, as in linrock's own testing)
# Spec 8: Bot A vs Level 0: nodes with [0, 5], tc with [-5, 0]; alpha = beta = 0.05.
# Engines must be full UCI builds (scripts/build_engine.sh ... bench), not minimal ones.
# fastchess and the engines run inside the build container (they need its glibc).
# Environment: CONCURRENCY (default: CPUs - 1), NODES (50000), TC (10+0.1), ROUNDS (50000),
#              BOOK (eval/books/UHO_Lichess_4852_v1.epd), SPRT_MODEL (normalized),
#              SPRT_OUT_DIR (results/sprt; must be inside minifish/, e.g. ../sparsed_sherry/results/sprt)
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/.."
NAME="$1"; NEW="$(realpath --relative-to=. "$2")"; BASE="$(realpath --relative-to=. "$3")"
MODE="$4"; ELO0="$5"; ELO1="$6"
FC=eval/bin/fastchess
[ -x "$FC" ] || { echo "run eval/get_tools.sh first" >&2; exit 1; }
BOOK="${BOOK:-eval/books/UHO_Lichess_4852_v1.epd}"
CONC="${CONCURRENCY:-$(( $(nproc) > 1 ? $(nproc) - 1 : 1 ))}"
case "$MODE" in
  nodes) LIMIT="nodes=${NODES:-50000}" ;;
  tc)    LIMIT="tc=${TC:-10+0.1}" ;;
  *) echo "mode must be nodes or tc" >&2; exit 2 ;;
esac
OUT_DIR="$(realpath -m --relative-to=. "${SPRT_OUT_DIR:-results/sprt}")"
OUT="$OUT_DIR/$NAME-$MODE"
mkdir -p "$OUT_DIR"
echo "SPRT $NAME ($MODE, [$ELO0, $ELO1]) -> $OUT.txt"
./run.sh build "$FC" -engine cmd="$NEW" name=new -engine cmd="$BASE" name=base \
  -each $LIMIT option.Threads=1 \
  -openings file="$BOOK" format=epd order=random -repeat -games 2 -rounds "${ROUNDS:-50000}" \
  -sprt elo0="$ELO0" elo1="$ELO1" alpha=0.05 beta=0.05 model="${SPRT_MODEL:-normalized}" \
  -concurrency "$CONC" -recover -pgnout file="$OUT.pgn" 2>&1 | tee "$OUT.txt"
