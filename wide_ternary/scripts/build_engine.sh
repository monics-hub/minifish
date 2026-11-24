#!/bin/bash
# Build an engine in a temporary copy of its sources (the source folder is never
# modified). Runs INSIDE the minifish-dev-trixie container (clang 19, 7z, zopfli);
# use wide_ternary/run.sh build ... from the host.
#
#   build_engine.sh <src_dir> <out_dir> <mode> [net]
#     src_dir  wide_ternary/engine (Bot A), src (linrock's Cfish), or an overlay folder with a
#              BASE file (path of the base engine, relative to the overlay): the base sources
#              are copied first, then the overlay's files (sparsed_sherry/engine = Bot B)
#     mode     submission : minimal=yes profile-build, stripped, 7z (BCJ2, LZMA fb=273)
#                           inside, zopfli .tar.gz outside -- exactly src/tar_gz_prep_v2.sh
#              trace      : normal build with the `nnuetrace` test command (Bot A)
#              bench      : normal build with `bench` and full UCI (for fastchess matches)
#     net      Bot A: a .wtn file, Bot B: a .wts file, Bot D: a .wtb file, or "empty" (all-zero network file of
#              width EMPTY_HL, which compresses to almost nothing: measures the engine alone);
#              linrock: omit for his shipped net, "empty" (same-size file of zeros), a
#              16-bit network *.nnue16 / *16-bit.nnue (trace/bench builds, e.g. Level 0), or
#              an 8-bit packed network (replaces his file; submission SIZE measurements only)
# Environment: ZOPFLI_ITER (default 1000; linrock used 10000), ARCH (x86-64-bmi2)
set -eu -o pipefail
SRC="$(cd "$1" && pwd)"; OUT="$2"; MODE="$3"; NET="${4:-}"
ARCH="${ARCH:-x86-64-bmi2}"
if [ -n "$NET" ] && [ "$NET" != empty ]; then NET="$(cd "$(dirname "$NET")" && pwd)/$(basename "$NET")"; fi
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
B=$(mktemp -d)
if [ -f "$SRC/BASE" ]; then                              # overlay on a base engine
  BASE_DIR="$(cd "$SRC/$(head -1 "$SRC/BASE")" && pwd)"
  cp "$BASE_DIR"/*.c "$BASE_DIR"/*.h "$BASE_DIR"/Makefile "$BASE_DIR"/main.py "$B"/
  for f in "$SRC"/*.c "$SRC"/*.h "$SRC"/Makefile "$SRC"/main.py; do
    if [ -e "$f" ]; then cp "$f" "$B"/; fi
  done
else
  cp "$SRC"/*.c "$SRC"/*.h "$SRC"/Makefile "$SRC"/main.py "$B"/
fi
cd "$B"

NETFLAGS=""
LFLAGS=""
MAGIC=$(grep -o '"WT[NSB]1"' nnue_init.c | head -1 | tr -d '"' || true)
if [ -n "$MAGIC" ]; then                                 # Bot A (WTN1), Bot B (WTS1) or Bot D (WTB1) engine
  if [ "$NET" = empty ]; then                            # all-zero network: ~engine alone
    HL="${EMPTY_HL:-256}"
    # bytes after the 6*HL header arrays: WTN1 2 x 6 x 2 x HL u64 masks, WTS1 184 blocks x HL x 5 bits,
    # WTB1 (HL = binary width W) 6 x 2 x W u64 masks
    case "$MAGIC" in WTS1) PLANES="115*hl" ;; WTB1) PLANES="96*hl" ;; *) PLANES="192*hl" ;; esac
    python3 -c "import struct,sys; hl=$HL; sys.stdout.buffer.write(b'$MAGIC'+struct.pack('<HBBiiB3x',hl,1,0,0,1,0)+bytes(6*hl+$PLANES))" > net.wtn
  else
    cp "$NET" net.wtn
    HL=$(od -An -tu2 -j4 -N2 net.wtn | tr -d ' ')
  fi
  NETFLAGS="-DHIDDEN_WIDTH=$HL -DEvalFile=\\\"net.wtn\\\""
else                                                     # linrock's engine
  EVAL=$(sed -n 's/^#define EvalFile "\(.*\)"/\1/p' nnue.h | head -1)
  cp "$SRC/$EVAL" .
  case "$NET" in
    "") ;;                                               # his shipped network
    empty)                                               # same size, all zeros: ~engine alone
      head -c "$(stat -c%s "$EVAL")" /dev/zero > "$EVAL.zero" && mv "$EVAL.zero" "$EVAL" ;;
    *16-bit.nnue|*.nnue16)                               # 16-bit network (e.g. Level 0 reproduction):
      cp "$NET" net16.nnue                               # exact weights, dev builds only
      [ "$MODE" = submission ] && { echo "16-bit networks are for trace/bench builds" >&2; exit 2; }
      LFLAGS='-DEVAL_16BIT -DEvalFile=\"net16.nnue\"' ;;
    *)                                                   # an 8-bit packed network in his format. The
      cp "$NET" "$EVAL" ;;                               # lookup tables in nnue_init.c belong to his
  esac                                                   # shipped net: such a binary is for SIZE only.
fi

case "$MODE" in
  submission)
    make -j"$(nproc)" profile-build ARCH="$ARCH" COMP=clang CXX=clang bench=no minimal=yes \
         NETFLAGS="$NETFLAGS" > build.log 2>&1 || { tail -30 build.log; exit 1; }
    make strip > /dev/null
    strip --strip-all --remove-section=.comment --remove-section=.note.gnu.property \
          --remove-section=.note.gnu.build-id --remove-section=.note.ABI-tag stockfish 2>/dev/null || true
    mv stockfish e
    7z a -t7z -mf=bcj2 -m0=lzma:fb=273 e.7z ./e > /dev/null
    tar -cf submission.tar e.7z main.py
    zopfli --i"${ZOPFLI_ITER:-1000}" submission.tar
    cp e e.7z submission.tar.gz "$OUT"/
    printf '{"engine_bytes": %d, "e7z_bytes": %d, "submission_bytes": %d}\n' \
      "$(stat -c%s e)" "$(stat -c%s e.7z)" "$(stat -c%s submission.tar.gz)" > "$OUT/sizes.json"
    cat "$OUT/sizes.json"
    ;;
  trace|bench)
    make -j"$(nproc)" build ARCH="$ARCH" bench=$([ "$MODE" = bench ] && echo yes || echo no) \
         NETFLAGS="$NETFLAGS" EXTRACFLAGS="$LFLAGS" > build.log 2>&1 || { tail -30 build.log; exit 1; }
    cp stockfish "$OUT/stockfish-$MODE"
    echo "built $OUT/stockfish-$MODE"
    ;;
  *) echo "mode must be submission, trace or bench" >&2; exit 2 ;;
esac
rm -rf "$B"
