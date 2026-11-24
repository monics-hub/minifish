#!/bin/bash
# Run ONCE on the laptop that has them: uploads the git-ignored files the droplet needs to the
# private Hugging Face dataset $HF_EXTRAS_REPO, at the same paths they have under Chess/.
# droplet.sh downloads them straight into place.
#   xnorchess/data/ccrl/{train,test}.{bin,json}                            (617 MB, xnor's CCRL data)
#   minifish/src/HL64-qa101-qb160-S2-T77novT79maraprmay.rearranged.8-bit.nnue  (49 KB, linrock's
#                                                     engine net; Bot A's size report builds with it)
# Needs the `hf` command:  python3 -m venv ~/.hfvenv && ~/.hfvenv/bin/pip install -U "huggingface_hub[hf_xet]"
# (then HF=~/.hfvenv/bin/hf), and the settings file used by launch.sh.
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHESS="$(cd "$HERE/../.." && pwd)"
ENVF="${MINIFISH_ENV:-$HOME/.config/minifish/droplet.env}"
set -a; . "$ENVF"; set +a
: "${HF_TOKEN:?HF_TOKEN missing in $ENVF}" "${HF_EXTRAS_REPO:?HF_EXTRAS_REPO missing in $ENVF}"
HF="${HF:-$(command -v hf || echo "$HOME/.hfvenv/bin/hf")}"
[ -x "$HF" ] || { sed -n '9,10p' "$0"; exit 1; }
export HF_TOKEN

NET=minifish/src/HL64-qa101-qb160-S2-T77novT79maraprmay.rearranged.8-bit.nnue
for f in xnorchess/data/ccrl/train.bin xnorchess/data/ccrl/test.bin xnorchess/data/ccrl/train.json \
         xnorchess/data/ccrl/test.json "$NET"; do
  [ -s "$CHESS/$f" ] || { echo "missing $CHESS/$f" >&2; exit 1; }
done

"$HF" upload "$HF_EXTRAS_REPO" "$CHESS/xnorchess/data/ccrl" xnorchess/data/ccrl --repo-type dataset --private
"$HF" upload "$HF_EXTRAS_REPO" "$CHESS/$NET" "$NET" --repo-type dataset --private
echo "uploaded: https://huggingface.co/datasets/$HF_EXTRAS_REPO"
