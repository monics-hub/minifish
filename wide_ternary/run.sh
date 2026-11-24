#!/bin/bash
# Run a Bot A step in the right container, with minifish/ mounted at /work and the
# training data at /data. Nothing is installed on the host.
#
#   wide_ternary/run.sh --build            build the GPU training image (wide-ternary-gpu)
#   wide_ternary/run.sh --build-bullet     build the bullet image for Level 0 (wide-ternary-bullet)
#   wide_ternary/run.sh --build-tools      build the engine-build image (minifish-dev-trixie)
#   wide_ternary/run.sh gpu    <cmd ...>   PyTorch + CUDA, GPU attached (train, export, python tests)
#   wide_ternary/run.sh bullet <cmd ...>   bullet (Rust + CUDA), GPU attached (Level 0 training)
#   wide_ternary/run.sh build  <cmd ...>   minifish-dev-trixie: clang 19, 7z, zopfli (engine builds)
#   wide_ternary/run.sh cpu    <cmd ...>   minifish-train: CPU PyTorch (python tests without a GPU)
#
# Commands run in /work/wide_ternary (/work/$RUN_DIR if RUN_DIR is set). Environment:
#   DATA=/path/to/data     host folder with the .bullet.bin(.zst) files (default: minifish/training/data)
#   CONTAINER_RT=docker    use docker instead of podman
#
# NATIVE MODE (macOS / Apple silicon; or NATIVE=1 anywhere): containers on a Mac get no GPU, so the
# `gpu` and `cpu` steps run directly on the host with the Python of $VENV (default
# minifish/.venv-mac, made by minifish/mac/setup.sh) and PyTorch's MPS backend; `/data` becomes
# $DATA. The `build` and `bullet` steps (x86-64 AVX2 Kaggle engines, CUDA bullet) are not available
# natively: run them on the x86-64 Linux machine.
#   wide_ternary/run.sh --data-path       prints the data folder as the steps see it
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
DATA="${DATA:-$ROOT/training/data}"
NATIVE="${NATIVE:-$([ "$(uname -s)" = Darwin ] && echo 1 || echo 0)}"
if [ "${1:-}" = --native ]; then echo "$NATIVE"; exit 0; fi
if [ "${1:-}" = --data-path ]; then
  if [ "$NATIVE" = 1 ]; then (cd "$DATA" 2>/dev/null && pwd) || echo "$DATA"; else echo /data; fi
  exit 0
fi
if [ "$NATIVE" = 1 ]; then
  case "${1:-}" in
    gpu|cpu)
      VENV="${VENV:-$ROOT/.venv-mac}"
      [ -x "$VENV/bin/python3" ] || { echo "no Python environment at $VENV: run minifish/mac/setup.sh" >&2; exit 1; }
      shift
      cd "$ROOT/${RUN_DIR:-wide_ternary}"
      export PATH="$VENV/bin:$PATH" PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"
      exec "$@" ;;
    build|bullet|--build|--build-bullet|--build-tools)
      echo "'${1}' needs the x86-64 Linux machine (Kaggle engines are x86-64 AVX2 builds; bullet needs CUDA)." >&2
      echo "Copy the results/ folder there and run this step on it (see minifish/MAC.md)." >&2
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
  --build)        exec $RT build -t wide-ternary-gpu -f "$HERE/docker/Dockerfile.gpu" "$HERE/docker" ;;
  --build-bullet) exec $RT build -t wide-ternary-bullet -f "$HERE/docker/Dockerfile.bullet" "$HERE/docker" ;;
  --build-tools)  exec $RT build -t minifish-dev-trixie -f "$HERE/docker/Dockerfile.build" "$HERE/docker" ;;
  gpu)    IMAGE=wide-ternary-gpu;     EXTRA=("${GPU[@]}" --ipc=host) ;;
  bullet) IMAGE=wide-ternary-bullet;  EXTRA=("${GPU[@]}") ;;
  build)  IMAGE=minifish-dev-trixie;  EXTRA=() ;;
  cpu)    IMAGE=minifish-train;       EXTRA=() ;;
  *) sed -n '2,19p' "$0"; exit 2 ;;
esac
shift
TTY=()
[ -t 0 ] && [ -t 1 ] && TTY=(-t)
mkdir -p "$DATA"
exec $RT run -i "${TTY[@]}" --rm "${EXTRA[@]}" -v "$ROOT:/work" -v "$DATA:/data" -w "/work/${RUN_DIR:-wide_ternary}" \
  "$IMAGE" "$@"
