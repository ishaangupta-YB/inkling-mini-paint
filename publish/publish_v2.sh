#!/usr/bin/env bash
# Puts version 2 on Hugging Face as a public repository: card, system prompt, pictures and weights in one commit. Run it on your own computer.
# Needs firectl (https://docs.fireworks.ai/tools-sdks/firectl/firectl) and `pip install -U huggingface_hub`. Starts no deployment: nothing is billed.
#   bash publish/publish_v2.sh [USER/REPO]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO=${1:-ig12/inkling2-small-watercolor-v2}
MODEL=inkling2-watercolor-v2-u050
FOLDER=model/adapter-v2  # in .gitignore
for tool in firectl hf; do command -v "$tool" >/dev/null || { echo "$tool is not installed"; exit 1; }; done
hf auth whoami >/dev/null || hf auth login
if [ -z "$(find "$FOLDER" -name adapter_config.json 2>/dev/null)" ]; then
  firectl whoami >/dev/null 2>&1 || firectl signin  # opens the browser
  firectl model download "$MODEL" "$FOLDER/"
fi
# Fireworks puts the files several folders deep, and the folder names hold private run names. So take them from the innermost folder.
CONFIG=$(find "$FOLDER" -name adapter_config.json)
[ "$(printf '%s\n' "$CONFIG" | grep -c .)" = 1 ] || { echo "expected one adapter_config.json in $FOLDER, found: ${CONFIG:-none}"; exit 1; }
INNER=$(dirname "$CONFIG")
[ "$(find "$INNER" -maxdepth 1 -name 'adapter_model-*.safetensors' -size +1k | grep -c .)" = 4 ] || { echo "expected four weight files in $INNER"; exit 1; }
# One folder laid out as the repository. The weights are hard links, so they take no more space.
STAGE=$(mktemp -d model/stage-v2.XXXXXX)
trap 'rm -rf "$STAGE"' EXIT
mkdir "$STAGE/pictures"
# Only the adapter: the other files are copies of the base model's, and would make this look like a full model.
ln "$INNER"/adapter_config.json "$INNER"/adapter_model* "$STAGE/"
cp publish/README_HF_V2.md "$STAGE/README.md"
cp v2/system_corner.txt "$STAGE/"
cp results_v2/pictures/final-vs-*.jpg "$STAGE/pictures/"
hf upload "$REPO" "$STAGE" . --commit-message "Version 2: adapter weights, model card, system prompt and pictures"
echo "done: https://huggingface.co/$REPO"
