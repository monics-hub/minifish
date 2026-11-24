#!/bin/bash
# Everything the H100 droplet does, start to finish, with no questions asked. Runs ON the droplet as
# root. Normally started from a laptop by cloud/launch.sh, which copies this file and the secrets.
#
#   bash /root/droplet.sh          (reads the secrets and settings from /root/.minifish.env)
#
#  1. system packages, Docker + NVIDIA container toolkit (if the image lacks them), scratch disk
#  2. clone minifish + xnorchess from GitHub (token sent as a header, never stored)
#  3. in parallel: linrock's ~350 GB (6-8 files at a time) to /scratch/chessdata, the git-ignored
#     extras from the private Hugging Face dataset, the 3 container images, Claude Code
#  4. background upload of results/ and logs to the private Hugging Face model repo, every
#     UPLOAD_EVERY seconds
#  5. training, one step after another: xnor (joint, detached) -> Bot A (pilot, HL choice, seeds)
#     -> Bot D (Hessian, HL144 mother, split, fine-tune, control)
#  6. final upload; STATUS.txt; optional self-destroy (AUTO_DESTROY=1 + DO_TOKEN, only if
#     everything succeeded and was uploaded)
#
# Rerunning it is safe: finished steps are skipped (/root/minifish-state/<step>.done), downloads
# and training resume. A failed step is logged and the next experiment starts anyway.
# Logs: /root/minifish-logs/  (droplet.log = overview, current.log = the step running now)
set -uo pipefail

ENV_FILE="${ENV_FILE:-/root/.minifish.env}"
[ -r "$ENV_FILE" ] || { echo "missing $ENV_FILE (cloud/launch.sh copies it)" >&2; exit 1; }
set -a; . "$ENV_FILE"; set +a

: "${GH_TOKEN:?GH_TOKEN missing in $ENV_FILE}" "${HF_TOKEN:?HF_TOKEN missing in $ENV_FILE}"
: "${HF_RESULTS_REPO:?HF_RESULTS_REPO missing}" "${HF_EXTRAS_REPO:?HF_EXTRAS_REPO missing}"
GH_OWNER="${GH_OWNER:-monics-hub}"
GH_BRANCH="${GH_BRANCH:-main}"
XNOR_VARIANTS="${XNOR_VARIANTS:-joint detached}"
BOTA_SEEDS="${BOTA_SEEDS:-1 2 3}"
BOTA_HL="${BOTA_HL:-}"                      # empty: the pilot's size report chooses it
BOTA_HL_FALLBACK="${BOTA_HL_FALLBACK:-192}" # used only if the size report fails
BOTD_MOTHER_SEEDS="${BOTD_MOTHER_SEEDS:-1 2 3}"
UPLOAD_EVERY="${UPLOAD_EVERY:-300}"
DOWNLOAD_JOBS="${DOWNLOAD_JOBS:-8}"
INSTALL_CLAUDE="${INSTALL_CLAUDE:-1}"

CHESS=/root/Chess
MF="$CHESS/minifish"
LOGS=/root/minifish-logs
STATE=/root/minifish-state
VENV=/opt/minifish-venv
mkdir -p "$LOGS" "$STATE"
exec 9>/root/.minifish.lock
flock -n 9 || { echo "droplet.sh is already running (see $LOGS/droplet.log)" >&2; exit 1; }
exec > >(tee -a "$LOGS/droplet.log") 2>&1

RUN_ID="${RUN_ID:-$(cat "$STATE/run_id" 2>/dev/null || date -u +run-%Y%m%d-%H%M)}"
echo "$RUN_ID" > "$STATE/run_id"
export DATA="${DATA:-/scratch/chessdata}" CONTAINER_RT=docker HF_TOKEN DEBIAN_FRONTEND=noninteractive
FAILED=()

note() { echo "=== $(date '+%F %T') $*" | tee -a "$LOGS/STATUS.txt"; }

run_step() {   # <name> <dir> <command ...>: once; output to $LOGS/<name>.log
  local name="$1" dir="$2"; shift 2
  if [ -e "$STATE/$name.done" ]; then note "$name: done earlier, skipped"; return 0; fi
  note "$name: started"
  ln -sfn "$LOGS/$name.log" "$LOGS/current.log"
  ( cd "$dir" && "$@" ) >> "$LOGS/$name.log" 2>&1
  local rc=$?
  if [ "$rc" = 0 ]; then
    touch "$STATE/$name.done"; note "$name: OK"
  else
    FAILED+=("$name"); note "$name: FAILED (exit $rc), see $LOGS/$name.log"
  fi
  return "$rc"
}

apt_install() { apt-get -o DPkg::Lock::Timeout=900 install -y -q "$@"; }

# ---------------------------------------------------------------- 1. system
setup_system() {
  apt-get -o DPkg::Lock::Timeout=900 update -q
  apt_install git tmux zstd curl ca-certificates python3-venv python3-pip jq gnupg
  if ! command -v docker >/dev/null; then apt_install docker.io; systemctl enable --now docker; fi
  if ! command -v nvidia-ctk >/dev/null; then   # NVIDIA's documented apt install of the toolkit
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey |
      gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list |
      sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
      > /etc/apt/sources.list.d/nvidia-container-toolkit.list
    apt-get -o DPkg::Lock::Timeout=900 update -q
    apt_install nvidia-container-toolkit
    nvidia-ctk runtime configure --runtime=docker
    systemctl restart docker
  fi
  nvidia-smi
  # The 5 TB scratch disk comes formatted but unmounted (DigitalOcean docs: LABEL=DOSCRATCH).
  if ! mountpoint -q /scratch && [ -e /dev/disk/by-label/DOSCRATCH ]; then
    mkdir -p /scratch
    grep -q DOSCRATCH /etc/fstab ||
      printf 'LABEL=DOSCRATCH\t/scratch\text4\tdiscard,errors=remount-ro\t0 2\n' >> /etc/fstab
    mount /scratch
  fi
  mountpoint -q /scratch || echo "WARNING: no scratch disk; the data goes to the boot disk"
  df -h /
  [ -x "$VENV/bin/hf" ] || { python3 -m venv "$VENV" && "$VENV/bin/pip" install -q -U "huggingface_hub[hf_xet]"; }
  "$VENV/bin/hf" version 2>/dev/null || "$VENV/bin/python" -c "import huggingface_hub as h; print(h.__version__)"
}

# ---------------------------------------------------------------- 2. code
clone_repos() {
  local hdr repo
  hdr="Authorization: Basic $(printf 'x-access-token:%s' "$GH_TOKEN" | base64 -w0)"
  mkdir -p "$CHESS"
  for repo in minifish xnorchess; do
    if [ -d "$CHESS/$repo/.git" ]; then
      GIT_TERMINAL_PROMPT=0 git -C "$CHESS/$repo" -c http.https://github.com/.extraheader="$hdr" \
        pull --ff-only origin "$GH_BRANCH" || echo "WARNING: could not update $repo; using the local copy"
    else
      GIT_TERMINAL_PROMPT=0 git -c http.https://github.com/.extraheader="$hdr" \
        clone -b "$GH_BRANCH" "https://github.com/$GH_OWNER/$repo.git" "$CHESS/$repo" || return 1
    fi
    git -C "$CHESS/$repo" log --oneline -1
  done
}

# ---------------------------------------------------------------- 3. parallel preparation
get_extras() {   # the git-ignored files, uploaded once by cloud/upload_extras.sh, land at their paths
  "$VENV/bin/hf" download "$HF_EXTRAS_REPO" --repo-type dataset --local-dir "$CHESS" &&
    ls -la "$CHESS/xnorchess/data/ccrl" "$MF"/src/*.rearranged*
}
get_data() { JOBS="$DOWNLOAD_JOBS" "$MF/wide_ternary/level0/get_data.sh" "$DATA"; }
build_images() {
  "$MF/wide_ternary/run.sh" --build &&
    "$MF/wide_ternary/run.sh" --build-tools &&
    docker build -q -t minifish-train -f "$MF/docker/Dockerfile.train" "$MF"
}
install_claude() {
  command -v claude >/dev/null || [ -x /root/.local/bin/claude ] ||
    curl -fsSL https://claude.ai/install.sh | bash
  grep -q "minifish: claude" /root/.bashrc || cat >> /root/.bashrc <<'EOF'
# minifish: claude
export PATH="$HOME/.local/bin:$PATH"
[ -r "$HOME/.claude_token" ] && . "$HOME/.claude_token"
EOF
  if [ -n "${CLAUDE_CODE_OAUTH_TOKEN:-}" ]; then
    (umask 077; printf 'export CLAUDE_CODE_OAUTH_TOKEN=%q\n' "$CLAUDE_CODE_OAUTH_TOKEN" > /root/.claude_token)
  fi
  /root/.local/bin/claude --version
}
gpu_check() {
  docker run --rm --gpus all wide-ternary-gpu python3 -c \
    "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('GPU:', torch.cuda.get_device_name(0))"
}

# ---------------------------------------------------------------- uploads
start_sync() {
  "$VENV/bin/python" "$MF/cloud/hf_sync.py" --repo "$HF_RESULTS_REPO" --root "$CHESS" --prefix "$RUN_ID" \
    --watch minifish/xnor/results minifish/wide_ternary/results minifish/wide_binary/results \
    --watch-abs "$LOGS" --every "$UPLOAD_EVERY" >> "$LOGS/hf_sync.log" 2>&1 &
  SYNC_PID=$!
  note "uploading every ${UPLOAD_EVERY}s to https://huggingface.co/$HF_RESULTS_REPO/tree/main/$RUN_ID (pid $SYNC_PID)"
}
final_sync() {
  [ -n "${SYNC_PID:-}" ] && kill "$SYNC_PID" 2>/dev/null
  local i
  for i in 1 2 3 4 5; do
    "$VENV/bin/python" "$MF/cloud/hf_sync.py" --repo "$HF_RESULTS_REPO" --root "$CHESS" --prefix "$RUN_ID" \
      --watch minifish/xnor/results minifish/wide_ternary/results minifish/wide_binary/results \
      --watch-abs "$LOGS" --once >> "$LOGS/hf_sync.log" 2>&1 && return 0
    sleep 60
  done
  return 1
}

# ---------------------------------------------------------------- experiments
bota_hl() {
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("chosen_hidden", ""))' \
    "$MF/wide_ternary/results/pilot/size/size_report.json" 2>/dev/null
}

run_experiments() {
  local v hl
  # xnor
  for v in $XNOR_VARIANTS; do run_step "xnor-$v" "$MF/xnor" ./pipeline.sh train "$v"; done

  # Bot A: pilot -> largest HL that fits 64 KiB -> full training of each seed
  hl="$BOTA_HL"
  if [ -z "$hl" ]; then
    run_step bota-pilot "$MF/wide_ternary" ./pipeline.sh pilot
    hl="$(bota_hl)"
    if [ -z "$hl" ]; then
      hl="$BOTA_HL_FALLBACK"
      note "bota: WARNING the size report chose no HL; training HL $hl (BOTA_HL_FALLBACK)"
    else
      note "bota: the pilot chose HL $hl"
    fi
  fi
  run_step "bota-train-hl$hl" "$MF/wide_ternary" env SEEDS="$BOTA_SEEDS" ./pipeline.sh train "$hl"

  # Bot D: Hessian diagnostic (minutes), HL144 mother, split, binary fine-tune, from-scratch control
  run_step botd-hessian "$MF/wide_binary" ./pipeline.sh hessian
  if run_step botd-mother "$MF/wide_binary" env SEEDS="$BOTD_MOTHER_SEEDS" ./pipeline.sh mother &&
     run_step botd-split "$MF/wide_binary" ./pipeline.sh split; then
    run_step botd-train "$MF/wide_binary" ./pipeline.sh train 1
  else
    note "botd: no mother/split, fine-tune skipped"
  fi
  run_step botd-control "$MF/wide_binary" ./pipeline.sh control
}

# ================================================================ main
note "droplet.sh $RUN_ID on $(hostname): starting"
run_step system / setup_system || { note "system setup failed: stopping"; exit 1; }
mountpoint -q /scratch || { [ "$DATA" = /scratch/chessdata ] && DATA=/root/chessdata; }
export DATA
mkdir -p "$DATA" && df -h "$DATA"
rm -f "$STATE/code.done"                     # always pull the latest commits
run_step code / clone_repos || { note "cannot get the code: stopping"; exit 1; }

note "preparing in parallel: data, extras, images, Claude Code"
run_step data / get_data &         P_DATA=$!
run_step extras / get_extras &     P_EXTRAS=$!
run_step images / build_images &   P_IMAGES=$!
P_CLAUDE=
if [ "$INSTALL_CLAUDE" = 1 ]; then run_step claude / install_claude & P_CLAUDE=$!; fi
start_sync
ok=1
wait "$P_IMAGES" || ok=0
[ "$ok" = 1 ] && { run_step gpu-check / gpu_check || ok=0; }
wait "$P_EXTRAS" || ok=0
wait "$P_DATA" || ok=0
[ -n "$P_CLAUDE" ] && wait "$P_CLAUDE"       # optional: its failure does not stop training
for f in data extras images gpu-check; do [ -e "$STATE/$f.done" ] || ok=0; done

if [ "$ok" = 1 ]; then
  note "ready: training starts"
  run_experiments
else
  note "preparation failed (see the logs above): no training. Fix it and rerun cloud/launch.sh"
  FAILED+=(preparation)
fi

if final_sync; then uploaded=1; note "final upload OK"; else uploaded=0; note "final upload FAILED"; fi
if [ "${#FAILED[@]}" = 0 ]; then note "ALL DONE, nothing failed"; else note "DONE with failures: ${FAILED[*]}"; fi
final_sync >/dev/null 2>&1                   # STATUS.txt's last lines

if [ "${AUTO_DESTROY:-0}" = 1 ] && [ -n "${DO_TOKEN:-}" ] && [ "${#FAILED[@]}" = 0 ] && [ "$uploaded" = 1 ]; then
  id="$(curl -fsS http://169.254.169.254/metadata/v1/id)"
  note "AUTO_DESTROY: destroying droplet $id in 10 minutes. To cancel: touch /root/KEEP"
  sleep 600
  if [ -e /root/KEEP ]; then note "AUTO_DESTROY cancelled (/root/KEEP)"
  else curl -fsS -X DELETE -H "Authorization: Bearer $DO_TOKEN" "https://api.digitalocean.com/v2/droplets/$id"
  fi
fi
