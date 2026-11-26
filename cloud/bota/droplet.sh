#!/bin/bash
# Bot A (wide ternary) on the H100 droplet, start to finish, unattended. Runs ON the droplet as root;
# started from the SSH computer by cloud/bota/launch.sh, which copies this file and the settings.
#
#   bash /root/bota-droplet.sh        (settings and secrets: /root/.minifish.env, the same file as before)
#
#  1. system packages, Docker + NVIDIA toolkit if missing, the scratch disk, clone minifish (GitHub token
#     sent as a header, never stored)
#  2. in parallel: the 3 container images; the pilot's data file (S1 iter-1) alone, at full bandwidth,
#     then the rest of linrock's data; Claude Code
#  3. HL search (wide_ternary/hl_search.py) as soon as the images and S1 iter-1 are there, while the rest
#     downloads: guess -> pilot (first superbatches of the real run) -> real submission size ->
#     regression -> second pilot -> HL. Health monitor on every superbatch.
#  4. full training at that HL, resumed from its pilot when possible (the rest of the data must be there)
#  5. finalize.py: submission <= 64 KiB (lossless cleanup, pruning if needed), bit-exact test,
#     match engine
#  6. results and logs uploaded to Hugging Face every UPLOAD_EVERY s, and at the end
#
# ALARM: any training bug (health monitor), failed step, stalled training or final check writes
# STOP.md + STOP.json, uploads them at once to <HF_RESULTS_REPO>/<run id>/STOP.md, and stops all
# further GPU work (training does not continue). AUTO_DESTROY_ON_STOP=1 + DO_TOKEN also destroys the
# droplet 10 min later (cancel: touch /root/KEEP).
#
# Rerunning is safe: finished steps are skipped (/root/bota-state/<step>.done), downloads and training
# resume. After an alarm, delete /root/bota-state/STOPPED once the cause is fixed.
set -uo pipefail

ENV_FILE="${ENV_FILE:-/root/.minifish.env}"
[ -r "$ENV_FILE" ] || { echo "missing $ENV_FILE (cloud/bota/launch.sh copies it)" >&2; exit 1; }
set -a; . "$ENV_FILE"; set +a

: "${GH_TOKEN:?GH_TOKEN missing in $ENV_FILE}" "${HF_TOKEN:?HF_TOKEN missing in $ENV_FILE}"
: "${HF_RESULTS_REPO:?HF_RESULTS_REPO missing}"
GH_OWNER="${GH_OWNER:-monics-hub}"
GH_BRANCH="${GH_BRANCH:-main}"
BOTA2_SEEDS="${BOTA2_SEEDS:-1}"
BOTA2_HL="${BOTA2_HL:-}"                          # empty: the HL search chooses
BOTA2_TRAIN_ARGS="${BOTA2_TRAIN_ARGS:---lr-mult 1}"
BOTA2_PILOT_SB="${BOTA2_PILOT_SB:-8}"
BOTA2_GUESS="${BOTA2_GUESS:-auto}"
BOTA2_MARGIN="${BOTA2_MARGIN:-1024}"
STALL_MINUTES="${STALL_MINUTES:-30}"
UPLOAD_EVERY="${UPLOAD_EVERY:-300}"
DOWNLOAD_JOBS="${DOWNLOAD_JOBS:-8}"
INSTALL_CLAUDE="${INSTALL_CLAUDE:-1}"

CHESS=/root/Chess
MF="$CHESS/minifish"
WT="$MF/wide_ternary"
OUT=results/bota                               # relative to wide_ternary/
LOGS=/root/bota-logs
STATE=/root/bota-state
VENV=/opt/minifish-venv
mkdir -p "$LOGS" "$STATE"
exec 9>/root/.bota.lock
flock -n 9 || { echo "bota-droplet.sh is already running (see $LOGS/droplet.log)" >&2; exit 1; }
exec > >(tee -a "$LOGS/droplet.log") 2>&1

RUN_ID="${RUN_ID:-$(cat "$STATE/run_id" 2>/dev/null || date -u +bota-%Y%m%d-%H%M)}"
echo "$RUN_ID" > "$STATE/run_id"
export DATA="${DATA:-/scratch/chessdata}" CONTAINER_RT=docker HF_TOKEN DEBIAN_FRONTEND=noninteractive
S1F="S1/UHO.pdist.iter-1.bullet.bin.zst"
S2F="S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-1.bullet.bin.zst"
S1="/data/S1/UHO.pdist.iter-*.bullet.bin.zst"
S2="/data/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-*.bullet.bin.zst"

note() { echo "=== $(date -u '+%F %T') $*" | tee -a "$LOGS/STATUS.txt"; }

# ---------------------------------------------------------------- alarm
hf_put() {   # upload single files now: hf_put LOCAL=PATH_IN_REPO ...
  "$VENV/bin/python" "$MF/cloud/hf_sync.py" --repo "$HF_RESULTS_REPO" --root "$CHESS" --prefix "$RUN_ID" \
    --put "$@" --once >> "$LOGS/hf_sync.log" 2>&1
}

alarm() {    # alarm <reason> [folder with the trainer's STOP.md / STOP.json] [log of the failed step]
  local reason="$1" src="${2:-}" steplog="${3:-}"
  [ -e "$STATE/STOPPED" ] && return 0           # one alarm per run
  echo "$reason" > "$STATE/STOPPED"
  if [ -n "$src" ] && [ -e "$src/STOP.md" ]; then
    cp "$src/STOP.md" "$LOGS/STOP.md"; cp "$src/STOP.json" "$LOGS/STOP.json" 2>/dev/null
    { echo; echo "## Pipeline"; echo; echo "Raised by the pipeline after: $reason"; } >> "$LOGS/STOP.md"
  else
    {
      echo "# STOP: Bot A pipeline problem"; echo
      echo "**Do not continue this run.** $reason"; echo
      echo "Run \`$RUN_ID\` on $(hostname), $(date -u '+%F %T') UTC. No further GPU work is started."; echo
      echo "## STATUS.txt"; echo; echo '```'; cat "$LOGS/STATUS.txt" 2>/dev/null; echo '```'; echo
      if [ -n "$steplog" ] && [ -e "$steplog" ]; then
        echo "## Last 200 lines of $(basename "$steplog")"; echo; echo '```'; tail -n 200 "$steplog"; echo '```'; echo
      fi
      echo "## Machine"; echo; echo '```'
      nvidia-smi 2>&1 | head -20; df -h / "$DATA" 2>&1; free -g 2>&1; docker ps 2>&1
      echo '```'
    } > "$LOGS/STOP.md"
    printf '{"run": "%s", "reason": "%s", "time_utc": "%s", "step_log": "%s"}\n' "$RUN_ID" \
      "$(echo "$reason" | tr '"' "'")" "$(date -u '+%F %T')" "$(basename "${steplog:-none}")" > "$LOGS/STOP.json"
  fi
  note "ALARM: $reason -> uploading $RUN_ID/STOP.md"
  local i
  for i in 1 2 3 4 5; do
    hf_put "$LOGS/STOP.md=$RUN_ID/STOP.md" "$LOGS/STOP.json=$RUN_ID/STOP.json" "$LOGS/STATUS.txt=$RUN_ID/STATUS.txt" &&
      { note "ALARM uploaded: https://huggingface.co/$HF_RESULTS_REPO/blob/main/$RUN_ID/STOP.md"; return 0; }
    sleep 30
  done
  note "ALARM upload FAILED (the file is at $LOGS/STOP.md)"
}

stopped() { [ -e "$STATE/STOPPED" ]; }

run_step() {   # <name> <dir> <command ...>: once; output to $LOGS/<name>.log; 42 = health STOP
  local name="$1" dir="$2"; shift 2
  if [ -e "$STATE/$name.done" ]; then note "$name: done earlier, skipped"; return 0; fi
  if stopped; then note "$name: not started (alarm: $(cat "$STATE/STOPPED"))"; return 1; fi
  note "$name: started"
  ln -sfn "$LOGS/$name.log" "$LOGS/current.log"
  echo "$name" > "$STATE/current"
  ( cd "$dir" && "$@" ) >> "$LOGS/$name.log" 2>&1
  local rc=$?
  rm -f "$STATE/current"
  if [ "$rc" = 0 ]; then touch "$STATE/$name.done"; note "$name: OK"; return 0; fi
  if [ "$rc" = 42 ]; then note "$name: HEALTH STOP (training bug detected)"
  else note "$name: FAILED (exit $rc), see $LOGS/$name.log"; fi
  return "$rc"
}

apt_install() { apt-get -o DPkg::Lock::Timeout=900 install -y -q "$@"; }

# ---------------------------------------------------------------- 1. system + code
setup_system() {
  apt-get -o DPkg::Lock::Timeout=900 update -q
  apt_install git tmux zstd curl ca-certificates python3-venv python3-pip jq gnupg
  if ! command -v docker >/dev/null; then apt_install docker.io; systemctl enable --now docker; fi
  if ! command -v nvidia-ctk >/dev/null; then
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
  if ! mountpoint -q /scratch && [ -e /dev/disk/by-label/DOSCRATCH ]; then
    mkdir -p /scratch
    grep -q DOSCRATCH /etc/fstab ||
      printf 'LABEL=DOSCRATCH\t/scratch\text4\tdiscard,errors=remount-ro\t0 2\n' >> /etc/fstab
    mount /scratch
  fi
  mountpoint -q /scratch || echo "WARNING: no scratch disk; the data goes to the boot disk"
  [ -x "$VENV/bin/hf" ] || { python3 -m venv "$VENV" && "$VENV/bin/pip" install -q -U "huggingface_hub[hf_xet]"; }
}

clone_repo() {
  local hdr
  hdr="Authorization: Basic $(printf 'x-access-token:%s' "$GH_TOKEN" | base64 -w0)"
  mkdir -p "$CHESS"
  if [ -d "$MF/.git" ]; then
    GIT_TERMINAL_PROMPT=0 git -C "$MF" -c http.https://github.com/.extraheader="$hdr" \
      pull --ff-only origin "$GH_BRANCH" || echo "WARNING: could not update minifish; using the local copy"
  else
    GIT_TERMINAL_PROMPT=0 git -c http.https://github.com/.extraheader="$hdr" \
      clone -b "$GH_BRANCH" "https://github.com/$GH_OWNER/minifish.git" "$MF" || return 1
  fi
  git -C "$MF" log --oneline -1
  # the fixes this pipeline relies on must be in the clone (pushed)
  grep -q "ft_clip" "$WT/train/model.py" && [ -e "$WT/train/health.py" ] && [ -e "$WT/hl_search.py" ] ||
    { echo "the clone lacks the ft_clip fix / health monitor / hl_search.py: push them first"; return 1; }
}

# ---------------------------------------------------------------- 2. preparation
build_images() {
  "$WT/run.sh" --build && "$WT/run.sh" --build-tools &&
    docker build -q -t minifish-train -f "$MF/docker/Dockerfile.train" "$MF"
}
get_pilot_data() { ONLY="$S1F $S2F" JOBS=2 "$WT/level0/get_data.sh" "$DATA"; }
get_all_data() { JOBS="$DOWNLOAD_JOBS" "$WT/level0/get_data.sh" "$DATA"; }
install_claude() {
  command -v claude >/dev/null || [ -x /root/.local/bin/claude ] || curl -fsSL https://claude.ai/install.sh | bash
  grep -q "minifish: claude" /root/.bashrc || cat >> /root/.bashrc <<'EOF'
# minifish: claude
export PATH="$HOME/.local/bin:$PATH"
[ -r "$HOME/.claude_token" ] && . "$HOME/.claude_token"
EOF
  if [ -n "${CLAUDE_CODE_OAUTH_TOKEN:-}" ]; then
    (umask 077; printf 'export CLAUDE_CODE_OAUTH_TOKEN=%q\n' "$CLAUDE_CODE_OAUTH_TOKEN" > /root/.claude_token)
  fi
}
gpu_check() {
  docker run --rm --gpus all wide-ternary-gpu python3 -c \
    "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('GPU:', torch.cuda.get_device_name(0))"
}

# ---------------------------------------------------------------- uploads + watchdog
SYNC_ARGS=(--repo "$HF_RESULTS_REPO" --root "$CHESS" --prefix "$RUN_ID" --watch minifish/wide_ternary/$OUT
           --watch-abs "$LOGS")
start_sync() {
  "$VENV/bin/python" "$MF/cloud/hf_sync.py" "${SYNC_ARGS[@]}" --every "$UPLOAD_EVERY" >> "$LOGS/hf_sync.log" 2>&1 &
  SYNC_PID=$!
  note "uploading every ${UPLOAD_EVERY}s to https://huggingface.co/$HF_RESULTS_REPO/tree/main/$RUN_ID"
}
final_sync() {
  [ -n "${SYNC_PID:-}" ] && kill "$SYNC_PID" 2>/dev/null
  local i
  for i in 1 2 3 4 5; do
    "$VENV/bin/python" "$MF/cloud/hf_sync.py" "${SYNC_ARGS[@]}" --once >> "$LOGS/hf_sync.log" 2>&1 && return 0
    sleep 60
  done
  return 1
}
watchdog() {   # training that stops writing its logs for STALL_MINUTES: alarm (does not kill it)
  while sleep 60; do
    stopped && return 0
    local cur; cur="$(cat "$STATE/current" 2>/dev/null)"
    case "$cur" in hl-search|train-*) ;; *) continue ;; esac
    local newest
    newest="$(find "$WT/$OUT" -name 'train_log.jsonl' -o -name 'health.jsonl' 2>/dev/null | xargs -r stat -c %Y | sort -n | tail -1)"
    local since=$(( $(date +%s) - $(stat -c %Y "$STATE/current") ))
    local quiet=$(( $(date +%s) - ${newest:-0} ))
    if [ "$since" -gt $((STALL_MINUTES * 60)) ] && [ "$quiet" -gt $((STALL_MINUTES * 60)) ]; then
      alarm "STALL: step $cur has written no training log for $((quiet / 60)) min (STALL_MINUTES=$STALL_MINUTES)" \
        "" "$LOGS/$cur.log"
    fi
  done
}

# ---------------------------------------------------------------- Bot A
train_full() {   # <hl> <seed>
  ./run.sh gpu python3 train/train.py --out "$OUT/hl$1-seed$2" --hidden "$1" --seed "$2" \
    --s1-data "$S1" --s2-data "$S2" $BOTA2_TRAIN_ARGS
}
step_failed() {  # <step> <rc> [run dir]: alarm with the right files
  local step="$1" rc="$2" dir="${3:-}"
  if [ "$rc" = 42 ] && [ -n "$dir" ]; then alarm "health monitor STOP in $step" "$dir" "$LOGS/$step.log"
  else alarm "step $step failed (exit $rc)" "" "$LOGS/$step.log"; fi
}

run_bota() {
  local hl run seed rc
  hl="$BOTA2_HL"
  if [ -z "$hl" ]; then
    run_step hl-search "$WT" python3 hl_search.py --s1 "/data/$S1F" --s2 "/data/$S2F" --out "$OUT" \
      --pilot-sb "$BOTA2_PILOT_SB" --guess "$BOTA2_GUESS" --margin "$BOTA2_MARGIN" --train-args="$BOTA2_TRAIN_ARGS"
    rc=$?
    if [ "$rc" != 0 ]; then step_failed hl-search "$rc" "$WT/$OUT"; return 1; fi
    hl="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen_hidden"])' "$WT/$OUT/hl_search.json")"
    note "HL search chose HL $hl ($(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("resumes its pilot" if d.get("resume") else "fresh run")' "$WT/$OUT/hl_search.json"))"
  fi
  note "waiting for the rest of the data"
  wait "$P_DATA_ALL"
  [ -e "$STATE/data-all.done" ] || { alarm "data download failed" "" "$LOGS/data-all.log"; return 1; }
  for seed in $BOTA2_SEEDS; do
    run="$OUT/hl$hl-seed$seed"
    run_step "train-hl$hl-seed$seed" "$WT" train_full "$hl" "$seed"
    rc=$?
    if [ "$rc" != 0 ]; then step_failed "train-hl$hl-seed$seed" "$rc" "$WT/$run"; return 1; fi
    run_step "final-hl$hl-seed$seed" "$WT" python3 finalize.py --run "$run" --val-data "/data/$S2F"
    rc=$?
    if [ "$rc" != 0 ]; then step_failed "final-hl$hl-seed$seed" "$rc" "$WT/$run/final"; return 1; fi
    note "seed $seed: $(head -3 "$WT/$run/final/FINAL.md" | tail -1)"
  done
}

# ================================================================ main
export -f train_full
export OUT S1 S2 BOTA2_TRAIN_ARGS
if stopped; then
  note "an alarm stopped this run earlier: $(cat "$STATE/STOPPED"). Fix it, then rm $STATE/STOPPED and rerun."
  exit 1
fi
note "bota-droplet.sh $RUN_ID on $(hostname): starting"
run_step system / setup_system || { alarm "system setup failed" "" "$LOGS/system.log"; exit 1; }
mountpoint -q /scratch || { [ "$DATA" = /scratch/chessdata ] && DATA=/root/chessdata; }
export DATA
mkdir -p "$DATA"
rm -f "$STATE/code.done"                     # always pull the latest commits
run_step code / clone_repo || { alarm "cannot get the code" "" "$LOGS/code.log"; exit 1; }

note "preparing in parallel: images, pilot data first, then the rest, Claude Code"
run_step images / build_images &   P_IMAGES=$!
( run_step data-pilot / get_pilot_data && run_step data-all / get_all_data ) &   P_DATA_ALL=$!
if [ "$INSTALL_CLAUDE" = 1 ]; then run_step claude / install_claude & fi
start_sync
watchdog & WATCHDOG_PID=$!

ok=1
wait "$P_IMAGES" || ok=0
[ "$ok" = 1 ] && { run_step gpu-check / gpu_check || ok=0; }
while [ "$ok" = 1 ] && [ ! -e "$STATE/data-pilot.done" ] && kill -0 "$P_DATA_ALL" 2>/dev/null; do sleep 20; done
[ -e "$STATE/data-pilot.done" ] || ok=0

if [ "$ok" = 1 ]; then
  note "ready: Bot A starts (the rest of the data keeps downloading)"
  run_bota
else
  alarm "preparation failed (images, GPU or the pilot's data): no training" "" "$LOGS/$(ls -t "$LOGS" | grep -E '^(images|gpu-check|data-pilot)\.log$' | head -1)"
fi

kill "$WATCHDOG_PID" 2>/dev/null
stopped && pkill -f "get_data.sh" 2>/dev/null    # an alarm: no need for the rest of the data
if final_sync; then uploaded=1; note "final upload OK"; else uploaded=0; note "final upload FAILED"; fi
if stopped; then note "STOPPED by an alarm: $(cat "$STATE/STOPPED")"; else note "ALL DONE, nothing failed"; fi
final_sync >/dev/null 2>&1

destroy_after() {
  local id; id="$(curl -fsS http://169.254.169.254/metadata/v1/id)"
  note "AUTO_DESTROY: destroying droplet $id in 10 minutes. To cancel: touch /root/KEEP"
  sleep 600
  if [ -e /root/KEEP ]; then note "AUTO_DESTROY cancelled (/root/KEEP)"
  else curl -fsS -X DELETE -H "Authorization: Bearer $DO_TOKEN" "https://api.digitalocean.com/v2/droplets/$id"; fi
}
if [ -n "${DO_TOKEN:-}" ] && [ "$uploaded" = 1 ]; then
  if ! stopped && [ "${AUTO_DESTROY:-0}" = 1 ]; then destroy_after
  elif stopped && [ "${AUTO_DESTROY_ON_STOP:-0}" = 1 ]; then destroy_after; fi
fi
