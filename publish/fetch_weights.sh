#!/usr/bin/env bash
# The step that an API key may not do: download the adapter from Fireworks, then add it to the Hugging Face repository.
# Run it on your own computer. Needs firectl (https://docs.fireworks.ai/tools-sdks/firectl/firectl) and `pip install -U huggingface_hub`.
# Starts no deployment and samples nothing, so nothing here is billed by token or GPU time.
#   bash publish/fetch_weights.sh ig12/inkling2-small-watercolor                 version 1
#   MODEL=inkling2-watercolor-v2-u050 FOLDER=model/adapter-v2 bash publish/fetch_weights.sh ig12/inkling2-small-watercolor-v2     version 2
set -euo pipefail
MODEL=${MODEL:-inkling2-small-watercolor-u100}
REPO=${1:?usage: bash publish/fetch_weights.sh <hugging-face-user>/<repo>}
cd "$(dirname "${BASH_SOURCE[0]}")/.."
FOLDER=${FOLDER:-model/adapter}  # in .gitignore; one folder a model, or the old weights would be uploaded again
if [ -z "$(find "$FOLDER" -name adapter_config.json 2>/dev/null)" ]; then
  firectl whoami >/dev/null 2>&1 || firectl signin  # opens the browser
  firectl model download "$MODEL" "$FOLDER/"
fi
# Fireworks puts the files several folders deep, and the folder names hold private run names. So upload from the innermost folder.
CONFIG=$(find "$FOLDER" -name adapter_config.json)
[ "$(printf '%s\n' "$CONFIG" | grep -c .)" = 1 ] || { echo "expected one adapter_config.json in $FOLDER, found: ${CONFIG:-none}"; exit 1; }
INNER=$(dirname "$CONFIG")
[ -n "$(find "$INNER" -maxdepth 1 -name 'adapter_model*.safetensors' -size +1k)" ] || { echo "no weights arrived: Fireworks must allow the download first"; exit 1; }
hf auth whoami >/dev/null || hf auth login
# Only the adapter: the other files are copies of the base model's, and would make this look like a full model.
hf upload "$REPO" "$INNER" . --include "adapter_config.json" --include "adapter_model*" --commit-message "Adapter weights"
