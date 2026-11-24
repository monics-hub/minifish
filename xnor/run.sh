#!/bin/bash
# Run an xnor step in a container. The folder that contains both xnorchess/ and minifish/
# is mounted at /chess (the trainer imports xnorchess's network code and reads its CCRL
# data), the linrock training data at /data. Nothing is installed on the host.
#
#   xnor/run.sh gpu   <cmd ...>   wide-ternary-gpu: PyTorch + CUDA (training)
#                                 (build it with wide_ternary/run.sh --build)
#   xnor/run.sh cpu   <cmd ...>   the xnorchess image: CPU PyTorch (tests, export_weights.py)
#                                 (build it with xnorchess/xnor.sh --build)
#   xnor/run.sh build <cmd ...>   minifish-dev-trixie (engine builds, fastchess)
#
# Commands run in /chess/minifish/xnor. Environment:
#   DATA=/path/to/data     host folder with the .bullet.bin(.zst) files (default: minifish/training/data)
#   CONTAINER_RT=docker    use docker instead of podman
#
# NATIVE MODE (macOS / Apple silicon, or NATIVE=1): `gpu` and `cpu` run on the host with the
# Python of $VENV (default minifish/.venv-mac, minifish/mac/setup.sh) and PyTorch's MPS backend;
# `build` needs the x86-64 Linux machine. `xnor/run.sh --data-path` prints the data folder.
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MINIFISH="$(dirname "$HERE")"
CHESS="$(dirname "$MINIFISH")"
DATA="${DATA:-$MINIFISH/training/data}"
NATIVE="${NATIVE:-$([ "$(uname -s)" = Darwin ] && echo 1 || echo 0)}"
if [ "${1:-}" = --native ]; then echo "$NATIVE"; exit 0; fi
if [ "${1:-}" = --data-path ]; then
  if [ "$NATIVE" = 1 ]; then (cd "$DATA" 2>/dev/null && pwd) || echo "$DATA"; else echo /data; fi
  exit 0
fi
if [ "$NATIVE" = 1 ]; then
  case "${1:-}" in
    gpu|cpu)
      VENV="${VENV:-$MINIFISH/.venv-mac}"
      [ -x "$VENV/bin/python3" ] || { echo "no Python environment at $VENV: run minifish/mac/setup.sh" >&2; exit 1; }
      shift
      cd "$HERE"
      export PATH="$VENV/bin:$PATH" PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"
      exec "$@" ;;
    build)
      echo "'build' needs the x86-64 Linux machine (see minifish/MAC.md)." >&2
      exit 3 ;;
  esac
fi
RT="${CONTAINER_RT:-}"
if [ -z "$RT" ]; then
  if command -v podman >/dev/null; then RT=podman
  elif command -v docker >/dev/null; then RT=docker
  else echo "neither podman nor docker found" >&2; exit 1; fi
fi
if [ "$RT" = docker ]; then GPU=(--gpus all); else GPU=(--device nvidia.com/gpu=all); fi
case "${1:-}" in
  gpu)   IMAGE=wide-ternary-gpu;    EXTRA=("${GPU[@]}" --ipc=host) ;;
  cpu)   IMAGE="${XNOR_IMAGE:-xnorchess}"; EXTRA=() ;;
  build) IMAGE=minifish-dev-trixie; EXTRA=() ;;
  *) sed -n '2,16p' "$0"; exit 2 ;;
esac
shift
TTY=()
[ -t 0 ] && [ -t 1 ] && TTY=(-t)
mkdir -p "$DATA"
exec $RT run -i "${TTY[@]}" --rm "${EXTRA[@]}" -v "$CHESS:/chess" -v "$DATA:/data" -w /chess/minifish/xnor \
  "$IMAGE" "$@"
