#!/usr/bin/env bash
# Step 4: supervised fine-tuning on Fireworks Serverless Training (free tier for Inkling 2 Small, one run at a time).
#   bash replicate/s4_sft.sh runs/sft.jsonl [epochs=2]
# It prints the training session and saves "step-N" checkpoints. Note the line with the last checkpoint reference,
# <account>/<run-id>/step-N: step 5 starts from it. The rank and alpha must stay the same in step 5.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATA=$(realpath "${1:?usage: s4_sft.sh <sft.jsonl> [epochs]}"); EPOCHS=${2:-2}
cd "$ROOT/third_party/cookbook/training"
python -m examples.sft.train_sft_serverless \
  --base-model accounts/fireworks/models/inkling-2-small \
  --tokenizer-model thinkingmachines/Inkling-2-Small \
  --renderer-name inkling2_disable_thinking \
  --training-tier "${TIER:-free}" \
  --dataset "$DATA" --epochs "$EPOCHS" --batch-size 16 --learning-rate "${LR:-1e-4}" \
  --lora-rank 32 --max-seq-len 4096 --dcp-save-interval 20 \
  --log-path "$ROOT/runs/sft-log"
