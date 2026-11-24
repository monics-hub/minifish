#!/bin/bash
# Build all container images. Run from anywhere:  ./docker/build_images.sh
# Uses podman (rootless) by default, falls back to docker.
# Override with:  CONTAINER_RT=docker ./docker/build_images.sh
set -eu -o pipefail
cd "$(dirname "$0")/.."

RT="${CONTAINER_RT:-}"
if [ -z "$RT" ]; then
  if command -v podman >/dev/null; then RT=podman
  elif command -v docker >/dev/null; then RT=docker
  else echo "neither podman nor docker found" >&2; exit 1; fi
fi
echo "using container runtime: $RT"

$RT build -t minifish-dev    -f docker/Dockerfile.dev .
$RT build -t minifish-kaggle -f docker/Dockerfile.kaggle .

# Training image is big (Rust toolchain); comment out if not needed yet.
$RT build -t minifish-train  -f docker/Dockerfile.train .

echo
echo "Images built:"
$RT images | grep -E "minifish|REPOSITORY"
