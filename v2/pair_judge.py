"""Second round of judges: both paintings side by side, both orders; plain, or after eight of the owner's own choices as examples.

    python v2/pair_judge.py [--half choose]     writes results_v2/pair_judge.json, resumes, prints agreement with the owner
Examples come from the choosing half, never from the request being judged. Fixed before any result: two judges x two ways, and their blends.
"""
import argparse
import json
import math
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agree  # noqa: E402
import nexus  # noqa: E402

MODELS = {"glm": "glm-5p3-flash", "ds": "deepseek-v4p1-flash-1214"}
OUT, PNG = HERE.parent / "results_v2/pair_judge.json", HERE.parent / "runs_v2/png"
ASK = 'Request: "{}"\nWhich of these two watercolor paintings would the person who made this request rather have? First is A, second is B. Answer with the letter only.'
TASTE = "One person chose between pairs of watercolor paintings made for the same request. Learn that person's taste from these examples, then predict the next choice.\n\n"


def show(ask, a, b, answer=None):
    out = [{"type": "text", "text": ASK.format(ask) + "\nA:"}, nexus.picture(PNG / a), {"type": "text", "text": "B:"}, nexus.picture(PNG / b)]
    return out + ([{"type": "text", "text": f"The person chose: {answer}\n\n"}] if answer else [])


def prob_a(model, content):
    """Probability of A against B, or None if unread. Some models think aloud first, so only the final answer's letter counts."""
    try:
        choice = nexus.chat(model, [{"role": "user", "content": content}], timeout=120, max_tokens=600, temperature=0, logprobs=True, top_logprobs=5, reasoning_effort="none")["choices"][0]
    except (RuntimeError, OSError):
        return None
    letter = (choice["message"].get("content") or "").strip(" .*\n").upper()
    if letter not in ("A", "B"):
        return None
    for token in reversed((choice.get("logprobs") or {}).get("content") or []):
        if token["token"].strip().upper() == letter:
            p = {"A": 1e-6, "B": 1e-6}
            for x in token.get("top_logprobs") or [token]:
                if x["token"].strip().upper() in p:
                    p[x["token"].strip().upper()] += math.exp(x["logprob"])
            return p["A"] / (p["A"] + p["B"])
    return 1.0 if letter == "A" else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--half", default="choose")
    p.add_argument("--only", help="one judge and way, for instance ds/plain")
    a = p.parse_args()
    pairs, z = agree.load()
    ask = {k: v["ask"] for k, v in json.load(open(HERE.parent / "results_v2/votes_key.json")).items()}
    bank = [q for q in pairs if q["half"] == "choose"]
    done = json.loads(OUT.read_text()) if OUT.exists() else {}

    def examples(q):
        rng, seen, out = random.Random("ex" + q["p"]), {q["request"]}, []
        for e in rng.sample(bank, len(bank)):  # eight requests, the chosen one four times on each side
            if e["request"] not in seen and len(seen) < 9:
                left = len(seen) % 2 == 1
                seen.add(e["request"])
                out += show(ask[e["p"]], *((e["win"], e["lose"]) if left else (e["lose"], e["win"])), "A" if left else "B")
        return out

    jobs = [(q, m, way, turn) for q in pairs if q["half"] == a.half for m in MODELS for way in ("plain", "taste") for turn in (0, 1) if a.only in (None, f"{m}/{way}") and f"{q['p']}|{m}|{way}|{turn}" not in done]

    def one(job):
        q, m, way, turn = job
        x, y = sorted((q["win"], q["lose"]))  # the order never depends on the answer
        if turn:
            x, y = y, x
        head = [{"type": "text", "text": TASTE}] + examples(q) if way == "taste" else []
        got = prob_a(MODELS[m], head + show(ask[q["p"]], x, y))
        return None if got is None else got if x == q["win"] else 1 - got

    with ThreadPoolExecutor(20) as pool:
        for n, ((q, m, way, turn), got) in enumerate(zip(jobs, pool.map(one, jobs)), 1):
            if got is not None:
                done[f"{q['p']}|{m}|{way}|{turn}"] = round(got, 4)
            if n % 100 == 0 or n == len(jobs):
                OUT.write_text(json.dumps(done, indent=0))
                print(n, "of", len(jobs), flush=True)
    here = [q for q in pairs if q["half"] == a.half]
    for name, parts in {"glm plain": [("glm", "plain")], "ds plain": [("ds", "plain")], "both plain": [("glm", "plain"), ("ds", "plain")], "glm taste": [("glm", "taste")], "ds taste": [("ds", "taste")], "both taste": [("glm", "taste"), ("ds", "taste")]}.items():
        rows = []
        for q in here:
            x = [done.get(f"{q['p']}|{m}|{w}|{t}") for m, w in parts for t in (0, 1)]
            if None not in x:
                s = sum(x) / len(x)
                rows.append((q["request"], 1.0 if s > 0.5 else 0.5 if s == 0.5 else 0.0, q))
        if not rows:
            continue
        print(f"{name:12} {len(rows)} pairs", agree.interval([r[:2] for r in rows]))
        for kind in ("own", "open"):
            print(f"   {kind:5}", sum(r[2]["kind"] == kind for r in rows), agree.interval([r[:2] for r in rows if r[2]["kind"] == kind]))
        clip = agree.hits([r[2] for r in rows], z, {"clip": 1.0})
        print("   CLIP-L alone", agree.interval(clip), "gain", agree.interval([(r[0], r[1] - c[1]) for r, c in zip(rows, clip)]))
    print(f"Nexus this month ${nexus.total():.2f}")


if __name__ == "__main__":
    main()
