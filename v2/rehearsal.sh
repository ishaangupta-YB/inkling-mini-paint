#!/usr/bin/env bash
# Both rehearsal runs, one after the other. A crash goes on from the last save (at most 4 starts a run); any STOP ends everything.
#   setsid bash v2/rehearsal.sh > runs_v2/rehearsal.log 2>&1 &
cd "$(dirname "$0")/.."
for lr in 5e-5 1e-4; do
  log=runs_v2/lr$lr.log
  for start in 1 2 3 4; do
    echo "$(date -u +%H:%M) learning rate $lr, start $start"
    HF_HUB_DISABLE_PROGRESS_BARS=1 .venv/bin/python -u v2/rl.py runs_v2/lr$lr --lr $lr --updates 20 --dev 4 >> "$log" 2>&1
    code=$?
    if grep -qE "^STOP|STOP:|said no|STILL OPEN|open already" <(tail -n 30 "$log"); then echo "STOPPED at $lr: see $log"; exit 1; fi
    if [ $code -eq 0 ]; then echo "$(date -u +%H:%M) learning rate $lr finished"; break; fi
    echo "exit $code"; [ $start -eq 4 ] && { echo "GAVE UP at $lr"; exit 1; }
    sleep 60
  done
done
echo "ALL DONE"
