#!/bin/bash
# Spec (a): Elo of an engine against fixed references, at fixed nodes and at 10 s + 0.1 s.
#   eval/elo_refs.sh <name> <engine> [games]          (default 2000 games per reference and mode)
# References are listed in eval/references.txt, one per line: <name> <engine path>
# (paths relative to wide_ternary/). Results: results/elo/<name>-vs-<ref>-<mode>.txt
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/.."
NAME="$1"; ENGINE="$(realpath --relative-to=. "$2")"; GAMES="${3:-2000}"
FC=eval/bin/fastchess
[ -x "$FC" ] || { echo "run eval/get_tools.sh first" >&2; exit 1; }
BOOK="${BOOK:-eval/books/UHO_Lichess_4852_v1.epd}"
CONC="${CONCURRENCY:-$(( $(nproc) > 1 ? $(nproc) - 1 : 1 ))}"
mkdir -p results/elo
grep -v '^\s*#' eval/references.txt | while read -r REF REFCMD; do
  [ -z "$REF" ] && continue
  [ -x "$REFCMD" ] || { echo "reference $REF: $REFCMD not found (build it first)" >&2; continue; }
  REFCMD="$(realpath --relative-to=. "$REFCMD")"
  for MODE in nodes tc; do
    if [ "$MODE" = nodes ]; then LIMIT="nodes=${NODES:-50000}"; else LIMIT="tc=${TC:-10+0.1}"; fi
    OUT="results/elo/$NAME-vs-$REF-$MODE"
    echo "== $NAME vs $REF ($MODE, $GAMES games) -> $OUT.txt"
    ./run.sh build "$FC" -engine cmd="$ENGINE" name="$NAME" -engine cmd="$REFCMD" name="$REF" \
      -each $LIMIT option.Threads=1 \
      -openings file="$BOOK" format=epd order=random -repeat -games 2 -rounds $((GAMES / 2)) \
      -concurrency "$CONC" -recover -pgnout file="$OUT.pgn" < /dev/null 2>&1 | tee "$OUT.txt" | tail -4
  done
done
