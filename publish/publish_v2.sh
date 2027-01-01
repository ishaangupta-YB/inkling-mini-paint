#!/usr/bin/env bash
# Puts version 2 on Hugging Face as a new public repository: card, system prompt, pictures, then the weights. Run it on your own computer.
# Needs firectl (https://docs.fireworks.ai/tools-sdks/firectl/firectl) and `pip install -U huggingface_hub`. Starts no deployment: nothing is billed.
#   bash publish/publish_v2.sh [USER/REPO]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO=${1:-ig12/inkling2-small-watercolor-v2}
hf auth whoami >/dev/null || hf auth login
MODEL=inkling2-watercolor-v2-u050 FOLDER=model/adapter-v2 bash publish/fetch_weights.sh "$REPO"
hf upload "$REPO" v2/system_corner.txt system_corner.txt --commit-message "System prompt"
hf upload "$REPO" results_v2/pictures pictures --include "final-vs-*.jpg" --commit-message "Pictures of the final test"
hf upload "$REPO" publish/README_HF_V2.md README.md --commit-message "Model card"
echo "done: https://huggingface.co/$REPO"
