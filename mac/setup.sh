#!/bin/bash
# One-time setup of a Mac with Apple silicon (M1-M4) for the minifish training pipelines.
#   minifish/mac/setup.sh
# Installs with Homebrew: python@3.12, zstd (streams the .zst training data), xz (size statistics),
# creates minifish/.venv-mac with PyTorch (Metal/MPS backend), numpy, python-chess, PyYAML, checks
# that the GPU is visible and runs the device tests. Nothing else on the system is changed.
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MINIFISH="$(dirname "$HERE")"
if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
  echo "this script is for macOS on Apple silicon" >&2; exit 1
fi
command -v brew >/dev/null || { echo "Homebrew is needed first: see https://brew.sh, then rerun" >&2; exit 1; }
brew install python@3.12 zstd xz
PY="$(brew --prefix python@3.12)/bin/python3.12"
VENV="${VENV:-$MINIFISH/.venv-mac}"
[ -x "$VENV/bin/python3" ] || "$PY" -m venv "$VENV"
"$VENV/bin/python3" -m pip install --upgrade pip
"$VENV/bin/python3" -m pip install "torch>=2.5" numpy "chess==1.11.2" "pyyaml>=6"
"$VENV/bin/python3" - <<'PY'
import torch
ok = torch.backends.mps.is_available()
print(f"PyTorch {torch.__version__}; Apple GPU (MPS) available: {ok}")
if not ok:
    raise SystemExit("MPS is not available: check that this is an arm64 Python (not Rosetta) and macOS >= 12.3")
PY
cd "$MINIFISH/wide_ternary"
./run.sh cpu python3 tests/test_devices.py
echo "setup done: the pipelines' gpu/cpu steps now run natively with $VENV"
