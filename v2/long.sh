#!/usr/bin/env bash
# The long run. A crash goes on from the last save; four starts in a row without a new save, or any STOP, end it.
#   setsid bash v2/long.sh > runs_v2/long.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
D=runs_v2/long; log=$D/run.log; mkdir -p $D
bash v2/keep.sh > $D/keep.log 2>&1 &
keeper=$!
trap 'touch $D/ended; wait $keeper' EXIT
rm -f $D/ended
tries=0; before=$(cat $D/state.json)
while true; do
  echo "$(date -u '+%d %H:%M') start, last save: $(cat $D/state.json)"
  OMP_WAIT_POLICY=PASSIVE HF_HUB_DISABLE_PROGRESS_BARS=1 .venv/bin/python -u v2/rl.py $D --lr 5e-5 --prompts 16 --save-every 1 --updates 300 --dev 4 --dev-every 25 >> $log 2>&1
  code=$?
  if [ $code -eq 0 ]; then echo "$(date -u '+%d %H:%M') ALL DONE"; exit 0; fi
  if grep -qE "STOP:|is reached. Stopped|said no|STILL OPEN|open already|not on Nexus" <(tail -n 30 $log); then echo "$(date -u '+%d %H:%M') STOPPED: $(grep -E 'STOP|Stopped|said no|STILL OPEN|open already|not on Nexus' $log | tail -1)"; exit 1; fi
  now=$(cat $D/state.json); [ "$now" != "$before" ] && tries=0; before=$now
  tries=$((tries + 1)); echo "$(date -u '+%d %H:%M') exit $code"
  [ $tries -ge 4 ] && { echo "GAVE UP: four starts without a new save"; exit 1; }
  sleep $((60 * tries))
done
