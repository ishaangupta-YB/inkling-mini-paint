#!/usr/bin/env bash
# The step that an API key may not do: download the adapter, then put it in the private Hugging Face repository.
# Run it on your own computer. Needs firectl (https://docs.fireworks.ai/tools-sdks/firectl/firectl) and `pip install -U huggingface_hub`.
# Starts no deployment and samples nothing, so nothing here is billed by token or GPU time.
set -euo pipefail
MODEL=${MODEL:-inkling2-small-watercolor-u100}
REPO=${1:?usage: bash fetch_weights.sh <hugging-face-user>/<repo>}
firectl whoami >/dev/null 2>&1 || firectl signin   # opens the browser
firectl model download "$MODEL" ./adapter/
test -n "$(find ./adapter -name '*.safetensors' -size +1k)" || { echo "no weights arrived: Fireworks must allow the download first (see the mail to support)"; exit 1; }
hf auth whoami >/dev/null || hf auth login
hf repos create "$REPO" --private --exist-ok
hf upload "$REPO" ./adapter adapter --commit-message "Adapter weights"
