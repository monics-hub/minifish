#!/bin/bash
# Build fastchess (pinned release) and fetch an opening book, inside the build container.
# Everything goes to wide_ternary/eval/{bin,books}; nothing is installed on the host.
#   eval/get_tools.sh
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/.."
FASTCHESS_REF="${FASTCHESS_REF:-v1.4.0-alpha}"
BOOKS_COMMIT="${BOOKS_COMMIT:-37751b08db745aa02babfa74056dd1168b9da803}"   # official-stockfish/books
BOOK="${BOOK:-UHO_Lichess_4852_v1.epd}"
mkdir -p eval/bin eval/books
./run.sh build bash -c "
  set -e
  if [ ! -x eval/bin/fastchess ]; then
    B=\$(mktemp -d) && git clone -q --depth 1 --branch $FASTCHESS_REF https://github.com/Disservin/fastchess \$B/fc
    make -C \$B/fc -j\$(nproc) >/dev/null && cp \$B/fc/fastchess eval/bin/
  fi
  if [ ! -s eval/books/$BOOK ]; then
    python3 -c \"import io, urllib.request, zipfile; zipfile.ZipFile(io.BytesIO(urllib.request.urlopen('https://github.com/official-stockfish/books/raw/$BOOKS_COMMIT/$BOOK.zip').read())).extractall('eval/books')\"
  fi"
ls -l eval/bin/fastchess eval/books/
