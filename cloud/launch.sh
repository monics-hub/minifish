#!/bin/bash
# Run on the SSH computer as soon as the droplet exists. One line starts everything:
#
#   minifish/cloud/launch.sh <droplet-ip>            copy the secrets + droplet.sh, start it in tmux
#   minifish/cloud/launch.sh <droplet-ip> logs       follow the overview log (Ctrl+C stops watching only)
#   minifish/cloud/launch.sh <droplet-ip> step       follow the log of the step running now
#   minifish/cloud/launch.sh <droplet-ip> status     STATUS.txt (what finished, what failed)
#   minifish/cloud/launch.sh <droplet-ip> attach     the tmux session itself (detach: Ctrl+B, then D)
#
# Secrets and settings come from $MINIFISH_ENV (default ~/.config/minifish/droplet.env, made from
# cloud/droplet.env.example). They travel over SSH only, into /root/.minifish.env (mode 600).
# Starting again while it runs does nothing; starting after a failure resumes where it stopped.
set -eu
HOST="${1:?usage: launch.sh <droplet-ip> [logs|step|status|attach]}"
case "$HOST" in *@*) ;; *) HOST="root@$HOST" ;; esac
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENVF="${MINIFISH_ENV:-$HOME/.config/minifish/droplet.env}"
SSH=(ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30)

case "${2:-start}" in
  logs)   exec "${SSH[@]}" "$HOST" 'tail -n 50 -F /root/minifish-logs/droplet.log' ;;
  step)   exec "${SSH[@]}" "$HOST" 'tail -n 50 -F /root/minifish-logs/current.log' ;;
  status) exec "${SSH[@]}" "$HOST" 'cat /root/minifish-logs/STATUS.txt; echo; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv' ;;
  attach) exec "${SSH[@]}" -t "$HOST" 'tmux attach -t minifish' ;;
  start)  ;;
  *) sed -n '2,13p' "$0"; exit 2 ;;
esac

[ -r "$ENVF" ] || { echo "no $ENVF: copy $HERE/droplet.env.example there and fill it in" >&2; exit 1; }
[ "$(stat -c %a "$ENVF" 2>/dev/null || stat -f %Lp "$ENVF")" = 600 ] || chmod 600 "$ENVF"

echo "copying secrets and droplet.sh to $HOST ..."
"${SSH[@]}" "$HOST" 'umask 077; cat > /root/.minifish.env' < "$ENVF"
"${SSH[@]}" "$HOST" 'cat > /root/droplet.sh && chmod 700 /root/droplet.sh' < "$HERE/droplet.sh"

"${SSH[@]}" "$HOST" '
  command -v tmux >/dev/null || { apt-get -o DPkg::Lock::Timeout=900 update -q >/dev/null &&
                                  DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=900 install -y -q tmux >/dev/null; }
  if tmux has-session -t minifish 2>/dev/null; then
    echo "already running: nothing started"
  else
    tmux new-session -d -s minifish "bash /root/droplet.sh; echo; echo \"droplet.sh finished. Shell kept open.\"; exec bash"
    echo "started in tmux session \"minifish\""
  fi'

cat <<EOF

Follow it from this laptop:
  $0 ${1} logs      overview
  $0 ${1} step      the step running now
  $0 ${1} status    finished / failed steps
Uploads: https://huggingface.co/$( (set -a; . "$ENVF"; echo "$HF_RESULTS_REPO") )
EOF
