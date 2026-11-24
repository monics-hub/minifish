#!/bin/bash
# Bot B steps in Bot A's containers (wide_ternary/run.sh), with /work/sparsed_sherry as the
# working directory. Same commands and environment (DATA, CONTAINER_RT):
#   ./run.sh gpu    <cmd ...>   PyTorch + CUDA (training, export)
#   ./run.sh cpu    <cmd ...>   CPU PyTorch (unit tests, bit-exact test)
#   ./run.sh build  <cmd ...>   clang 19, 7z, zopfli (engine builds)
# Images are built with wide_ternary/run.sh --build / --build-tools.
RUN_DIR=sparsed_sherry exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../wide_ternary/run.sh" "$@"
