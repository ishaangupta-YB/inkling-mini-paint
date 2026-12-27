#!/usr/bin/env bash
# Commits what a restart of a run needs. The live metrics.jsonl changes every few seconds, so git keeps a copy of it instead.
#   bash replicate/snapshot.sh rl "RL after update 4"
# On a new machine, before resuming:  cp runs/rl/metrics-saved.jsonl runs/rl/metrics.jsonl
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
cp "runs/$1/metrics.jsonl" "runs/$1/metrics-saved.jsonl"
git add "runs/$1" results
git diff --cached --quiet && { echo "nothing new"; exit 0; }
git commit -q -m "$2" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01UhBGGkJHwx2GugroGrAgrd"
git push -q 2>/dev/null
git log -1 --oneline
