#!/bin/bash
# A fixed-length match between two UCI engines with fastchess (Elo estimate, no SPRT stop):
#   eval/match.sh <name> <engine_1> <engine_2> nodes|tc
#     nodes : NODES (800) per move = MCTS rollouts for the xnor engines (`go nodes`);
#             only meaningful between two MCTS engines
#     tc    : 10 s + 0.1 s per game (Kaggle's 0.1 s simple delay played as an increment)
# Uses Bot A's fastchess and opening book (wide_ternary/eval/get_tools.sh) inside the
# minifish-dev-trixie container. Engine paths must be inside minifish/.
# Environment: ROUNDS (200 -> 400 games, colours reversed per opening), CONCURRENCY (CPUs - 1),
#              NODES (800), TC (10+0.1), BOOK
# Output: results/matches/<name>-<mode>.txt and .pgn
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/.."
NAME="$1"; MODE="$4"
WT=../wide_ternary
E1="$(realpath --relative-to="$WT" "$2")"; E2="$(realpath --relative-to="$WT" "$3")"
OUT_DIR="$(realpath -m --relative-to="$WT" results/matches)"
FC=eval/bin/fastchess
[ -x "$WT/$FC" ] || { echo "run ../wide_ternary/eval/get_tools.sh first" >&2; exit 1; }
BOOK="${BOOK:-eval/books/UHO_Lichess_4852_v1.epd}"
CONC="${CONCURRENCY:-$(( $(nproc) > 1 ? $(nproc) - 1 : 1 ))}"
case "$MODE" in
  nodes) LIMIT="nodes=${NODES:-800}" ;;
  tc)    LIMIT="tc=${TC:-10+0.1}" ;;
  *) echo "mode must be nodes or tc" >&2; exit 2 ;;
esac
label() { local d; d="$(basename "$(dirname "$1")")"; [ "$d" = engine ] && d="$(basename "$(dirname "$(dirname "$1")")")"; echo "$d"; }
N1="$(label "$2")"; N2="$(label "$3")"
mkdir -p results/matches
OUT="$OUT_DIR/$NAME-$MODE"
echo "match $NAME ($MODE): $2 vs $3 -> results/matches/$NAME-$MODE.txt"
cd "$WT"
./run.sh build "$FC" -engine cmd="$E1" name="$N1" -engine cmd="$E2" name="$N2" -each $LIMIT \
  -openings file="$BOOK" format=epd order=random -repeat -games 2 -rounds "${ROUNDS:-200}" \
  -concurrency "$CONC" -recover -pgnout file="$OUT.pgn" 2>&1 | tee "$OUT.txt"
