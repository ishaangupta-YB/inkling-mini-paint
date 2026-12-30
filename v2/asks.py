"""Writes the requests: four levels for each subject, by GLM 5.3 Flash (MIT licence) from hints drawn at random here.

    python v2/asks.py       writes v2/data/requests.json, resumes where it stopped
  level 1  the thing itself          2  the thing in a setting
        3  two things together       4  light, mood, counting or space
A second thing always comes from the same split, and a request that names a dev or test thing never enters training.
Dev, test and bridge things get one request each (levels in turn); training things get all four.
"""
import hashlib
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nexus  # noqa: E402

FILE = HERE / "data/requests.json"
VIEW = "seen from the side|seen from the front|seen from slightly above|seen close up|at a three-quarter angle|whole, with a lot of white paper around it|filling most of the sheet|off-centre".split("|")
PLACE = "on a wooden table|by a window|in tall grass|on a rocky shore|at the edge of a wood|on a snowy field|in a kitchen|in a quiet garden|under a tree|on a hill|beside a pond|on a cobbled street|in a workshop|on a beach|against a plain wall|in the rain|on a folded cloth|in a meadow|in a market|on a river bank|in a sunny courtyard|on a shelf|in the mist|in autumn leaves".split("|")
JOIN = "beside|in front of|behind|leaning on|on top of|under|facing|smaller than|next to, half hidden by|near".split("|")
LIGHT = "at dawn|at dusk|by moonlight|in low winter sun|backlit|in fog|by candlelight|under a stormy sky|in bright midday light|just after rain|with long shadows".split("|")
MOOD = "lonely|cheerful|sleepy|proud|mysterious|calm|playful|melancholy|cosy|windswept".split("|")
COUNT = "two|three|three|four|five|six".split("|")
SPACE = "one near and large, one far and small|on the left with empty space on the right|in the lower corner under a big sky|with a path leading to it|reflected in water|with a foreground, a middle and a distance".split("|")
WAY = "wet-on-wet washes|soft ink outlines|layered glazes|a limited palette of two colours|loose brushwork|dry-brush texture|pale, delicate washes|deep, saturated colour|visible white paper for the lights|crisp edges".split("|")
LONG = "4 to 9 words|10 to 18 words|10 to 18 words|20 to 35 words".split("|")
SYSTEM = "You write short requests that a person might give to a watercolor painter. Answer with the JSON asked for and nothing else."


def hint(thing, level, pool, rng):
    if level == 1:
        core = f"the subject alone: {thing}, {rng.choice(VIEW)}; name its colour and one telling part"
    elif level == 2:
        core = f"{thing} in a setting: {rng.choice(PLACE)} (change the setting if it makes no sense for this subject)"
    elif level == 3:
        some = rng.sample([x for x in pool if x != thing], min(8, len(pool) - 1))
        core = f"two things together: {thing} and ONE of [{', '.join(some)}], the one that makes the most natural or charming little scene; say how they are placed, for instance {rng.choice(JOIN)}"
    else:
        kind = rng.choice(("light", "mood", "count", "space"))
        core = {"light": f"{thing} {rng.choice(LIGHT)}", "mood": f"{thing}, in a {rng.choice(MOOD)} mood shown by colour and pose or weather", "count": f"exactly {rng.choice(COUNT)} of: {thing}", "space": f"{thing}, {rng.choice(SPACE)}"}[kind]
    way = f"; mention {rng.choice(WAY)}" if rng.random() < 0.35 else "; do not mention technique"
    return f"{core}{way}; {rng.choice(LONG)}"


def write(thing, levels, split, pool, banned, attempt=0):
    rng = random.Random(f"{thing}|{split}|{attempt}")
    hints = [hint(thing, level, pool, rng) for level in levels]
    ask = (
        f"Subject: {thing}\nWrite {len(hints)} requests, one for each line below, each starting with \"Paint\". Plain, concrete words. Use the subject's name. "
        "Only things that can be painted; no sounds, smells, brand names, words or letters in the picture, and no other animals or objects than the line asks for.\n"
        + "\n".join(f"{i + 1}. {h}" for i, h in enumerate(hints))
        + '\nAnswer as JSON: {"requests": ["...", ...]}'
    )  # fmt: skip
    got = nexus.chat("glm-5p3-flash", [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ask}], max_tokens=1500, temperature=0.8, reasoning_effort="none")
    hit = re.search(r"\{.*\}", nexus.text_of(got), re.S)
    try:
        out = [" ".join(str(x).split()) for x in json.loads(hit.group(0))["requests"]]
    except (AttributeError, ValueError, KeyError):
        out = []
    good = {}
    for level, text in zip(levels, out):
        clash = banned.search(re.sub(re.escape(thing), "", text, flags=re.I)) if banned else None
        if len(out) == len(levels) and text.startswith("Paint") and 4 <= len(text.split()) <= 60 and not clash:
            good[level] = text
    return good


def plural(x):
    return r"\b" + re.escape(x) + r"(?:e?s)?\b"


def main():
    s = json.load(open(HERE / "data/splits.json"))
    done = json.loads(FILE.read_text()) if FILE.exists() else {}
    held = re.compile("|".join(plural(t) for t in s["dev"] + s["test"] if t not in ("ring", "iron", "scales", "bat", "giant")), re.I)
    jobs = []
    for split in ("train", "dev", "test", "bridge"):
        for i, t in enumerate(s[split]):
            levels = (1, 2, 3, 4) if split == "train" else (1 + i % 4,)
            need = [n for n in levels if f"{split}|{t}|{n}" not in done]
            if need:
                jobs.append((t, need, split))

    def one(job):
        thing, need, split = job
        out = {}
        for attempt in range(6):
            left = [n for n in need if n not in out]
            if not left:
                break
            try:
                out.update(write(thing, left, split, s[split], held if split == "train" else None, attempt))
            except (RuntimeError, OSError) as error:
                print(thing, repr(error)[:120], flush=True)
        return split, thing, out

    with ThreadPoolExecutor(48) as pool:
        for n, (split, thing, out) in enumerate(pool.map(one, jobs), 1):
            for level, text in out.items():
                done[f"{split}|{thing}|{level}"] = text
            if n % 100 == 0 or n == len(jobs):
                FILE.write_text(json.dumps(done, indent=0, ensure_ascii=False))
                print(n, "of", len(jobs), "things,", len(done), "requests", flush=True)


def load(split):
    """[{id, thing, level, ask, split}] in a fixed order."""
    out, now = [], set(json.load(open(HERE / "data/splits.json"))[split])
    for key, ask in json.loads(FILE.read_text()).items():
        where, thing, level = key.split("|")
        if where == split and thing in now:
            out.append({"id": f"{split}-{hashlib.sha1(key.encode()).hexdigest()[:8]}", "thing": thing, "level": int(level), "ask": ask, "split": split})
    return sorted(out, key=lambda r: r["id"])


if __name__ == "__main__":
    main()
