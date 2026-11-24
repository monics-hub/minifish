#!/bin/bash
# Bot D steps in Bot A's containers (wide_ternary/run.sh) with /work/wide_binary as the
# working directory. Same commands and environment (DATA, CONTAINER_RT):
#   ./run.sh gpu    <cmd ...>   PyTorch + CUDA (fine-tuning, Hessian diagnostic)
#   ./run.sh cpu    <cmd ...>   CPU PyTorch (unit tests, split, export, bit-exact test)
#   ./run.sh build  <cmd ...>   clang 19, 7z, zopfli (engine builds)
RUN_DIR=wide_binary exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../wide_ternary/run.sh" "$@"
