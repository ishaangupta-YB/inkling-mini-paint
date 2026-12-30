"""Paintings by strong open models, same system prompt, through Nexus. For the votes, as opponents, and allowed as teachers (plan_v2/PLAN.md, "Data").

    python v2/opponents.py OUT.jsonl IDS.json [--system corner]     IDS.json: {model: [request id, ...]}
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import asks  # noqa: E402
import nexus  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("ids")
p.add_argument("--system", default="corner")
p.add_argument("--split", default="train")
a = p.parse_args()
rows, system = {r["id"]: r for r in asks.load(a.split)}, (HERE / f"system_{a.system}.txt").read_text()
have = {(r["model"], r["id"]) for r in map(json.loads, open(a.out))} if Path(a.out).exists() else set()
jobs = [(m, i) for m, ids in json.load(open(a.ids)).items() for i in ids if (m, i) not in have]


def one(job):
    m, i = job
    t = time.time()
    try:  # no second try after a time-out: the first may have been counted
        got = nexus.chat(m, [{"role": "system", "content": system}, {"role": "user", "content": rows[i]["ask"]}], timeout=600, waits=(), max_tokens=16000, temperature=1.0, reasoning_effort="low")
    except (RuntimeError, OSError) as error:
        return print(m, i, repr(error)[:160], flush=True)
    use = got["usage"]
    with open(a.out, "a") as f:
        f.write(json.dumps({**rows[i], "model": m, "system": a.system, "k": 0, "tokens": use["completion_tokens"], "stop": got["choices"][0]["finish_reason"], "cost": use.get("cost"), "secs": round(time.time() - t), "reply": nexus.text_of(got)}) + "\n")


with ThreadPoolExecutor(12) as pool:
    list(pool.map(one, jobs))
print(f"done; Nexus this month ${nexus.total():.2f}")
