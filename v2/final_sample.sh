#!/usr/bin/env bash
# The final test's paintings: ours, then the untrained model, each in its own free run; resumes. Kimi and MiniMax beside it, through Nexus.
#   setsid nohup bash v2/final_sample.sh accounts/ACCOUNT/models/inkling2-watercolor-v2-u050 > runs_v2/final/sample.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
D=runs_v2/final; P=.venv/bin/python; mkdir -p $D
full() { [ "$(wc -l < $D/$1.jsonl 2>/dev/null || echo 0)" -ge 400 ]; }
ours() { local name=$1; shift
  for try in 1 2 3 4; do
    full $name && return 0
    echo "$(date -u +%H:%M) $name, start $try"
    $P -u v2/sample.py $D/$name.jsonl --split test -k 4 "$@" >> $D/$name.log 2>&1
    grep -qE "STOP:|said no|STILL OPEN|open already" <(tail -n 12 $D/$name.log) && { echo "STOPPED: $(tail -n 2 $D/$name.log)"; exit 1; }
    sleep $((30 * try))
  done; full $name || { echo "GAVE UP: $name"; exit 1; }; }
$P - <<'PY'
import json, sys
sys.path.insert(0, "v2")
import asks
ids = [r["id"] for r in asks.load("test")]
json.dump({"kimi-k3p1-pro": ids[:60]}, open("runs_v2/final/ids-kimi.json", "w")); json.dump({"minimax-m4": ids[:40]}, open("runs_v2/final/ids-minimax.json", "w"))
PY
for w in kimi minimax; do $P v2/opponents.py $D/$w.jsonl $D/ids-$w.json --split test > $D/$w.log 2>&1; done &
ours ours --adapter "$1"
ours untrained
wait
echo "$(date -u +%H:%M) ALL DONE"
