#!/bin/bash
# Run the minifish engine inside a Kaggle-constrained container, speaking UCI
# on stdin/stdout. Usable as an "engine command" by match.py / the GUI.
# Uses rootless podman by default; falls back to docker.
#
# Kaggle constraints replicated:
#   RAM:  5 MiB for the bot. Docker/podman's practical minimum for --memory is
#         6 MiB, so the default is 6m (Kaggle itself said the 5 MiB limit
#         "is not exact").
#   CPU:  dedicated single 2.20 GHz core. This host boosts to ~4.4 GHz, so the
#         default quota is 0.5 CPU pinned to one core (~2.2 GHz-equivalent
#         throughput). Override with CPUS=1.0 for a full core.
#
# Env overrides: MEM=6m CPUS=0.5 CPUSET=0 ENGINE=/work/src/stockfish
set -eu
MEM="${MEM:-6m}"
CPUS="${CPUS:-0.5}"
CPUSET="${CPUSET:-0}"
ENGINE="${ENGINE:-/work/src/stockfish}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

RT="${CONTAINER_RT:-}"
if [ -z "$RT" ]; then
  if command -v podman >/dev/null; then RT=podman
  elif command -v docker >/dev/null; then RT=docker
  else echo "neither podman nor docker found" >&2; exit 1; fi
fi

# Rootless podman: cpu/memory/pids cgroup controllers are delegated to user
# slices on this host, so --memory/--cpus/--pids-limit work. The cpuset
# controller is NOT delegated rootless, so core pinning is done with taskset
# (sched_setaffinity) inside the container instead of --cpuset-cpus.
exec $RT run -i --rm \
  --network=none \
  --memory="$MEM" --memory-swap="$MEM" \
  --cpus="$CPUS" \
  --pids-limit=16 \
  -v "$REPO_ROOT:/work:ro" \
  minifish-dev taskset -c "$CPUSET" "$ENGINE"
