#!/usr/bin/env bash
# Beside the long run: every few minutes the save, the numbers and finished tries go to GitHub, so a lost machine costs at most
# five updates; each milestone is scored; every 50 updates its weights become a lasting model. Started by long.sh.
cd "$(dirname "$0")/.."
D=runs_v2/long; R=results_v2/long; B=$(git rev-parse --abbrev-ref HEAD); mkdir -p $R
push() {
  [ -f runs_v2/nexus_ledger.json ] && cp runs_v2/nexus_ledger.json results_v2/nexus_ledger.json
  git add $R results_v2/nexus_ledger.json
  git diff --cached --quiet -- $R results_v2/nexus_ledger.json && return
  git commit -q -m "$1" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01UhBGGm5aVyWMnQXKc2RDf8" -- $R results_v2/nexus_ledger.json
  for w in 5 20 60; do git push -q origin "$B" && return; sleep $w; done; echo "push failed, next round again"
}
round() {
  cp $D/state.json $D/metrics.jsonl $R/; [ -f $D/snapshots.jsonl ] && cp $D/snapshots.jsonl $R/
  n=$(.venv/bin/python -c "import json;print(json.load(open('$D/state.json'))['done'])")
  for f in $D/dev-u*.done; do
    [ -e "$f" ] || continue
    u=${f##*dev-u}; u=${u%.done}
    [ -f $R/milestone-$u.jpg ] && continue
    cp $D/dev-u$u.jsonl $R/
    .venv/bin/python - "$D/tries.jsonl" "$R" "$u" <<'P'
import gzip, json, sys
src, out, u = sys.argv[1], sys.argv[2], int(sys.argv[3])
with gzip.open(f"{out}/tries-to-u{u}.jsonl.gz", "wt") as g:
    g.writelines(l for l in open(src) if u - 25 <= json.loads(l)["update"] < u)
P
    push "Long run: practice paintings of update $u"
    if [ $((u % 50)) -eq 0 ]; then nice .venv/bin/python v2/milestone.py $D $u --promote 2>&1 | tail -3; fi
    nice .venv/bin/python v2/milestone.py $D $u 2>&1 | grep -v Loading | tail -3
  done
  push "Long run: update $n"
}
while [ ! -f $D/ended ]; do round; for i in $(seq 30); do [ -f $D/ended ] && break; sleep 10; done; done
sleep 5; round
echo "keeper ended"
