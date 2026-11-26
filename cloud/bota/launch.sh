#!/bin/bash
# Bot A on an H100 droplet: run on the SSH computer as soon as the droplet exists. One line starts
# everything (setup, data, HL search with pilots, full training, final 64 KiB check):
#
#   minifish/cloud/bota/launch.sh <droplet-ip>            copy the settings + droplet script, start it in tmux
#   minifish/cloud/bota/launch.sh <droplet-ip> logs       follow the overview log (Ctrl+C stops watching only)
#   minifish/cloud/bota/launch.sh <droplet-ip> step       follow the log of the step running now
#   minifish/cloud/bota/launch.sh <droplet-ip> status     STATUS.txt, the training health, the GPU
#   minifish/cloud/bota/launch.sh <droplet-ip> attach     the tmux session (detach: Ctrl+B, then D)
#
# Settings and secrets: the same file as the first pipeline, $MINIFISH_ENV (default
# ~/.config/minifish/droplet.env): GH_TOKEN, HF_TOKEN, HF_RESULTS_REPO, ... plus the optional BOTA_*
# settings of cloud/bota/README.md. They travel over SSH only, into /root/.minifish.env (mode 600).
# Starting again while it runs does nothing; after a failure it resumes where it stopped.
set -eu
HOST="${1:?usage: launch.sh <droplet-ip> [logs|step|status|attach]}"
case "$HOST" in *@*) ;; *) HOST="root@$HOST" ;; esac
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MF="$(cd "$HERE/../.." && pwd)"
ENVF="${MINIFISH_ENV:-$HOME/.config/minifish/droplet.env}"
SSH=(ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30)

case "${2:-start}" in
  logs)   exec "${SSH[@]}" "$HOST" 'tail -n 50 -F /root/bota-logs/droplet.log' ;;
  step)   exec "${SSH[@]}" "$HOST" 'tail -n 50 -F /root/bota-logs/current.log' ;;
  status) exec "${SSH[@]}" "$HOST" 'cat /root/bota-logs/STATUS.txt; echo;
            for f in $(ls -t /root/Chess/minifish/wide_ternary/results/bota/*/HEALTH.md 2>/dev/null | head -1); do
              echo "--- $f"; sed -n "1,4p;/^| stage/,\$p" "$f" | tail -n 8; done
            [ -e /root/bota-logs/STOP.md ] && { echo; echo "!!! ALARM: /root/bota-logs/STOP.md"; head -12 /root/bota-logs/STOP.md; }
            echo; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv' ;;
  attach) exec "${SSH[@]}" -t "$HOST" 'tmux attach -t bota' ;;
  start)  ;;
  *) sed -n '2,15p' "$0"; exit 2 ;;
esac

[ -r "$ENVF" ] || { echo "no $ENVF: copy $MF/cloud/droplet.env.example there and fill it in" >&2; exit 1; }
[ "$(stat -c %a "$ENVF" 2>/dev/null || stat -f %Lp "$ENVF")" = 600 ] || chmod 600 "$ENVF"

# The droplet clones minifish from GitHub: warn if what it needs is not pushed.
if git -C "$MF" rev-parse --git-dir >/dev/null 2>&1; then
  git -C "$MF" fetch -q origin 2>/dev/null || true
  dirty="$(git -C "$MF" status --porcelain -- wide_ternary cloud | grep -v '^??.*results/' || true)"
  ahead="$(git -C "$MF" rev-list --count '@{u}..HEAD' 2>/dev/null || echo '?')"
  if [ -n "$dirty" ] || [ "$ahead" != 0 ]; then
    echo "WARNING: the droplet clones GitHub, but this checkout has changes that are not pushed:" >&2
    [ -n "$dirty" ] && echo "$dirty" | head -20 >&2
    [ "$ahead" != 0 ] && echo "  $ahead commit(s) not pushed" >&2
    read -r -p "Start anyway? [y/N] " ans
    case "$ans" in y|Y) ;; *) exit 1 ;; esac
  fi
fi

echo "copying settings and the droplet script to $HOST ..."
"${SSH[@]}" "$HOST" 'umask 077; cat > /root/.minifish.env' < "$ENVF"
"${SSH[@]}" "$HOST" 'cat > /root/bota-droplet.sh && chmod 700 /root/bota-droplet.sh' < "$HERE/droplet.sh"

"${SSH[@]}" "$HOST" '
  command -v tmux >/dev/null || { apt-get -o DPkg::Lock::Timeout=900 update -q >/dev/null &&
                                  DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=900 install -y -q tmux >/dev/null; }
  if tmux has-session -t bota 2>/dev/null; then
    echo "already running: nothing started"
  else
    tmux new-session -d -s bota "bash /root/bota-droplet.sh; echo; echo \"bota-droplet.sh finished. Shell kept open.\"; exec bash"
    echo "started in tmux session \"bota\""
  fi'

cat <<EOF

Follow it from this computer:
  $0 ${1} status    finished steps, training health, alarm
  $0 ${1} logs      overview
  $0 ${1} step      the step running now
Uploads and the alarm file (<run>/STOP.md):
  https://huggingface.co/$( (set -a; . "$ENVF"; echo "$HF_RESULTS_REPO") )
EOF
