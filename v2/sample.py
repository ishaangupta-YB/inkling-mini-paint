"""Samples the model on the free tier and writes every reply at once, so a stop loses nothing.

    python v2/sample.py OUT.jsonl --split dev -k 8 [--system corner] [--effort 0 0.2] [--adapter NAME | --state REF] [--only N]
"""
import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import asks  # noqa: E402
import free  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--split", default="dev")
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--system", nargs="+", default=["corner"])
    p.add_argument("--effort", nargs="+", type=float, default=[0.0])
    p.add_argument("--only", type=int, help="this many requests, drawn with a fixed seed")
    p.add_argument("--ids", help="a .json list of request ids")
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--state")
    p.add_argument("--adapter")
    p.add_argument("--calls", type=int, default=16, help="calls at once; the free tier refuses more than 16 to 32")
    p.add_argument("--each", type=int, default=2, help="tries a call")
    a = p.parse_args()
    rows = asks.load(a.split)
    if a.only:
        rows = random.Random(5).sample(rows, a.only)
    if a.ids:
        want = set(json.load(open(a.ids)))
        rows = [r for r in rows if r["id"] in want]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    have = {(r["id"], r["system"], r["effort"], r["k"]) for r in map(json.loads, open(out))} if out.exists() else set()
    jobs = [(r, s, e, k) for k in range(0, a.k, a.each) for r in rows for s in a.system for e in a.effort if (r["id"], s, e, k) not in have]
    if not jobs:
        return print("nothing left to do")
    system = {s: (HERE / f"system_{s}.txt").read_text() for s in a.system}
    with free.FreeRun(load_state=a.state, load_adapter=a.adapter) as run, open(out, "a", buffering=1) as f:
        begun, tokens = time.time(), 0

        def one(job):
            r, s, e, k = job
            t = time.time()
            got = run.ask(run.prompt([{"role": "system", "content": system[s]}, {"role": "user", "content": r["ask"]}], e), a.each, a.max_tokens)
            return job, got, time.time() - t

        pool = ThreadPoolExecutor(a.calls)
        try:
            for n, done in enumerate(as_completed([pool.submit(one, j) for j in jobs]), 1):
                (r, s, e, k), got, secs = done.result()
                for i, (tok, _, stop) in enumerate(got):
                    tokens += len(tok)
                    f.write(json.dumps({**r, "system": s, "effort": e, "k": k + i, "tokens": len(tok), "stop": stop, "secs": round(secs), "reply": run.text(tok)}) + "\n")
                if n % 10 == 0 or n == len(jobs):
                    print(f"{n} of {len(jobs)} calls, {time.time() - begun:.0f} s, {tokens / (time.time() - begun):.0f} tokens a second", flush=True)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
