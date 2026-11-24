#!/bin/bash
# Improved submission packaging (fits 64KiB with the containerized clang 19):
# - extra ELF section stripping (.comment / .note.*): ~-380 bytes raw
# - 7z BCJ2 filter + LZMA fb=273: ~-230 bytes vs -mx=9
# - zopfli --i10000: a few more bytes
# Produces submission.tar.gz (= e.7z + main.py), same layout linrock used.
# Run inside the minifish-dev-trixie (clang 19) or minifish-dev container:
#   podman run --rm -v "$PWD:/work" -w /work/src minifish-dev-trixie bash tar_gz_prep_v2.sh
set -eu -o pipefail

make clean
make -j profile-build ARCH=x86-64-bmi2 COMP=clang CXX=clang bench=no minimal=yes > /dev/null
make strip
strip --strip-all --remove-section=.comment --remove-section=.note.gnu.property \
      --remove-section=.note.gnu.build-id --remove-section=.note.ABI-tag stockfish 2>/dev/null || true
ls -l stockfish | awk '{print $5, $9}'

rm -f e e.7z submission.tar submission.tar.gz
mv stockfish e
7z a -t7z -mf=bcj2 -m0=lzma:fb=273 e.7z ./e > /dev/null
ls -l e.7z | awk '{print $5, $9}'

tar -cf submission.tar e.7z main.py
zopfli --i10000 submission.tar
ls -l submission.tar.gz | awk '{print $5, $9}'
size=$(stat -c%s submission.tar.gz)
if [ "$size" -le 65536 ]; then
  echo "OK: $size <= 65536 (64KiB limit), margin $((65536 - size)) bytes"
else
  echo "OVER LIMIT: $size > 65536 by $((size - 65536)) bytes"
fi
