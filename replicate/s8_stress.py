"""A wider test of the finished model, by rules fixed before any result was seen (results/STRESS_TEST.md has the outcome).

    python replicate/s8_stress.py ask --who trained      sample everything inside ONE free run, then close it
    python replicate/s8_stress.py ask --who untrained    the same for the model as released (only what is compared)
    python replicate/s8_stress.py score                  paint and score on this machine
    python replicate/s8_stress.py report

  again   the blog's 34 and our 93 test things, 8 new tries each, same words as the final test: does the number hold?
  plain   the same 127 things asked only as "Paint a <thing>.", 4 tries: does it need the long wording?
  new     60 things that are in no list of this project (checked by the code), plain words, 8 tries, both models
  chat    40 short questions that have nothing to do with painting, no system prompt, one greedy answer, both models:
          did learning to paint damage the rest?

Examiners: SigLIP2-base (the blog's) and, as a second opinion, SigLIP2-large. Neither was used in training.
Not billed: all sampling is from a snapshot of a run opened with training_tier="free", while that run is open. The code
checks before every batch that the run is still open and stops if it is not.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import wcfw  # noqa: E402
from wcfw import freerun, task  # noqa: E402
import common  # noqa: E402

OUT = wcfw.ROOT / "runs/stress"
NEW = """accordion acorn ambulance artichoke avocado beaver beehive binoculars birdcage bow tie
cactus canoe chandelier cherry chess knight chimney coconut cowboy hat dolphin doughnut
dragonfly eggplant ferris wheel fire hydrant flamingo garlic giraffe gondola hedgehog
hot air balloon igloo jellyfish kite koala lantern lighthouse lobster microscope moose
mushroom octopus ostrich padlock pagoda peacock pineapple pinwheel propeller
pumpkin ram rocking horse rooster saxophone scarecrow seahorse snail snowman squid
starfish strawberry sunflower swan teapot telescope tent toucan treasure chest trumpet
turtle typewriter umbrella unicycle walrus wheelbarrow whisk windmill wishing well xylophone yacht zeppelin
abacus anvil armadillo bagpipes banjo boomerang bonsai tree cannon carousel cassette tape catapult chameleon clothespin
corkscrew cuckoo clock dartboard didgeridoo dreamcatcher fox gumball machine gramophone hourglass iguana jukebox
kettlebell ladle macaw maraca metronome mortar and pestle narwhal origami crane ox parking meter periscope pretzel puffin quill
rickshaw samovar satellite dish sombrero sled spinning top sushi roll tambourine thimble totem pole traffic cone trident tugboat
ukulele viking helmet vulture watering can weather vane yo-yo sphinx slingshot sundial menorah pocket watch
kayak kimono gargoyle sitar bellows pitchfork scythe sextant astrolabe tuba bugle gavel turban fez monocle sarcophagus obelisk
gazebo yurt platypus sloth lemur tapir meerkat pelican heron hummingbird woodpecker porcupine scorpion"""
TWO = """bow tie|chess knight|cowboy hat|ferris wheel|fire hydrant|hot air balloon|rocking horse|treasure chest|wishing well|bonsai tree|cassette tape|cuckoo clock|gumball machine|mortar and pestle|origami crane|parking meter|satellite dish|spinning top|sushi roll|totem pole|traffic cone|viking helmet|watering can|weather vane|pocket watch""".split("|")
CHAT = [
    ("What is the capital of Japan? One word.", "tokyo"), ("What is the capital of Australia? One word.", "canberra"),
    ("What is the capital of Canada? One word.", "ottawa"), ("What is the capital of Brazil? One word.", "bras"),
    ("What is 17 + 26? Number only.", "43"), ("What is 12 times 12? Number only.", "144"), ("What is 100 - 37? Number only.", "63"),
    ("What is 81 divided by 9? Number only.", "9"), ("What is 15% of 200? Number only.", "30"), ("What is the square root of 169? Number only.", "13"),
    ("What is the chemical symbol of gold?", "au"), ("What gas do plants take in for photosynthesis? Two words.", "carbon dioxide"),
    ("Which planet is closest to the sun? One word.", "mercury"), ("Which planet is the largest in our solar system? One word.", "jupiter"),
    ("Who wrote Romeo and Juliet? Surname only.", "shakespeare"), ("Who painted the Mona Lisa? Name only.", "vinci"),
    ("In which year did the Second World War end? Year only.", "1945"), ("In which year did people first land on the moon? Year only.", "1969"),
    ("What is the opposite of 'ancient'? One word.", "modern"), ("Translate 'good morning' into French.", "bonjour"),
    ("Translate 'thank you' into Spanish.", "gracias"), ("Translate 'water' into German. One word.", "wasser"),
    ("What is the plural of 'mouse' (the animal)? One word.", "mice"), ("What is the past tense of 'go'? One word.", "went"),
    ("How many sides does a hexagon have? Number only.", "6"), ("How many days are in a leap year? Number only.", "366"),
    ("What is the boiling point of water at sea level in Celsius? Number only.", "100"), ("Which ocean is the largest? One word.", "pacific"),
    ("Which language is mainly spoken in Brazil? One word.", "portuguese"), ("What is the first element of the periodic table? One word.", "hydrogen"),
    ("In Python, which built-in function gives the length of a list? Name only.", "len"), ("In Python, what does 7 // 2 give? Number only.", "3"),
    ("Spell 'stressed' backwards. One word.", "desserts"), ("Sort these numbers from small to large: 9, 2, 7. Comma-separated.", "2, 7, 9"),
    ("Is 91 a prime number? Yes or no.", "no"), ("Is 97 a prime number? Yes or no.", "yes"),
    ("A train goes 60 km in 45 minutes. Its speed in km/h? Number only.", "80"), ("Tom has 3 boxes of 8 pens and gives away 5 pens. How many are left? Number only.", "19"),
    ("Is this review positive or negative? 'The food was cold and the waiter was rude.' One word.", "negative"),
    ("Give the JSON object with key a and value 1, nothing else.", '"a"'),
]  # fmt: skip


def new_things():
    """The first 60, in the order of a hash, of the candidates that no list of the project contains, in whole or as a word."""
    import hashlib

    text = NEW.replace("\n", " ")
    for x in TWO:
        text = text.replace(x, x.replace(" ", "_"))
    known = {w for label in [*task.labels()[1], *common.ALSO, *(y for v in common.ALSO.values() for y in v)] for w in (label, *label.split())}
    fresh = [x for x in dict.fromkeys(w.replace("_", " ") for w in text.split()) if not ({x, *x.split()} & known)]
    return sorted(fresh, key=lambda x: hashlib.sha256(x.encode()).hexdigest())[:60]


def plan(who):
    both = task.rows("test", every_wording=False) + task.rows("wide", every_wording=False)
    plain = lambda things, split: [task.row(t, f"Paint {common.a(t)}.", split) for t in things]  # noqa: E731
    new = ("new", plain(new_things(), "new"), 8, 1.0, task.MAX_NEW_TOKENS)
    chat = ("chat", [{"ask": q, "answer": a, "messages": [{"role": "user", "content": q}]} for q, a in CHAT], 1, 0.0, 200)
    if who == "untrained":
        return [new, chat]
    return [("again", both, 8, 1.0, task.MAX_NEW_TOKENS), ("plain", plain([r["thing"] for r in both], "plain"), 4, 1.0, task.MAX_NEW_TOKENS), new, chat]


def ask(who):
    checkpoint = json.load(open(wcfw.ROOT / "results/state.json"))["choice2"]["checkpoint"] if who == "trained" else None
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name, rows, k, heat, limit in plan(who):
        path = OUT / f"{who}-{name}.raw.jsonl"
        done = {json.loads(line)["ask"] for line in open(path)} if path.exists() else set()
        jobs.append((name, path, [r for r in rows if r["ask"] not in done], k, heat, limit))
    if not any(j[2] for j in jobs):
        return print("nothing left to ask")
    with freerun.FreeRun(checkpoint) as run:
        for name, path, rows, k, heat, limit in jobs:
            for start in range(0, len(rows), 30):
                if run.session not in {s["name"] for s in freerun.open_sessions()}:
                    raise SystemExit("the free run is no longer open: stopping, because sampling now could be billed")
                got = list(run.sample(rows[start : start + 30], k, limit, temperature=heat, threads=15))
                with open(path, "a") as file:
                    file.write("".join(json.dumps({**{x: y for x, y in r.items() if x != "messages"}, "replies": t}, ensure_ascii=False) + "\n" for r, t in got))
                print(f"{who} {name}: {min(start + 30, len(rows))} of {len(rows)}", flush=True)


def score(only=None, workers=4):
    from wcfw.reward import TEST_MODEL, Recogniser, paint, painters

    old, all_labels = task.labels()
    lists = {"test": old, "rest": all_labels, "new": all_labels + new_things()}
    pictures = OUT / "pictures"
    with painters(workers) as pool:
        for path in sorted(OUT.glob("*.raw.jsonl")):
            who, name = path.name.split(".")[0].split("-")
            target = OUT / f"{who}-{name}.jsonl"
            if name == "chat" or target.exists() or (only and only != f"{who}-{name}"):
                continue
            jobs = [(r, k, t) for r in map(json.loads, open(path)) for k, t in enumerate(r["replies"])]
            painted = list(pool.map(paint, [t for _, _, t in jobs], chunksize=4))
            test34 = set(task.things("test"))
            records = [{"thing": r["thing"], "ask": r["ask"], "group": "new" if name == "new" else "test" if r["thing"] in test34 else "wide", "k": k, "painted": p.ok, "why": p.why, "steps": p.steps, "program": p.program} for (r, k, _), p in zip(jobs, painted)]
            for key, model in (("read", TEST_MODEL), ("read_large", "google/siglip2-large-patch16-256")):
                for group in ("test", "wide", "new"):
                    ids = [i for i, x in enumerate(records) if x["group"] == group]
                    fine = [i for i in ids if painted[i].ok]
                    for i in ids:
                        records[i][key], records[i][key + "_top"] = 0, None
                    if fine:
                        eye = Recogniser(model, lists[{"test": "test", "wide": "rest", "new": "new"}[group]])
                        for i, s in zip(fine, eye.score([painted[i].image() for i in fine], [records[i]["thing"] for i in fine])):
                            records[i][key], records[i][key + "_top"] = s["read"], s["top"]
                        del eye
            folder = pictures / f"{who}-{name}"
            folder.mkdir(parents=True, exist_ok=True)
            for x, p in zip(records, painted):
                if p.png:
                    (folder / f"{x['thing'].replace(' ', '-')}-{x['k']}.png").write_bytes(p.png)
            target.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in records))
            print(target.name, len(records), flush=True)


def report():
    import collections
    import re

    import numpy as np

    def share(records, key):
        each = collections.defaultdict(list)
        for x in records:
            each[x["thing"]].append(x[key])
        return {t: float(np.mean(v)) for t, v in each.items()}

    def span(v):
        v = np.array(v)
        return [round(float(x), 3) for x in np.percentile(v[np.random.default_rng(0).integers(0, len(v), (10000, len(v)))].mean(1), [2.5, 97.5])]

    out = {}
    for path in sorted(OUT.glob("*-*.jsonl")):
        if ".raw" in path.name:
            continue
        records = [json.loads(line) for line in open(path)]
        for group in ("test", "wide", "new"):
            some = [x for x in records if x["group"] == group]
            if some:
                a, b = share(some, "read"), share(some, "read_large")
                out[f"{path.stem}-{group}"] = {"things": len(a), "tries": len(some), "painted": round(float(np.mean([x["painted"] for x in some])), 4), "read": round(float(np.mean(list(a.values()))), 4), "read_95": span(list(a.values())), "read_large": round(float(np.mean(list(b.values()))), 4), "read_large_95": span(list(b.values())), "things_read_at_least_once": sum(v > 0 for v in a.values()), "different_programs": len({x["program"] for x in some if x["painted"]})}
    pair = [OUT / f"{w}-new.jsonl" for w in ("untrained", "trained")]
    if all(p.exists() for p in pair):
        for key in ("read", "read_large"):
            a, b = (share([json.loads(line) for line in open(p)], key) for p in pair)
            gain = [b[t] - a[t] for t in a]
            out[f"new_gain_{key}"] = [round(float(np.mean(gain)), 4), span(gain)]
    for who in ("untrained", "trained"):
        path = OUT / f"{who}-chat.raw.jsonl"
        if path.exists():
            rows = [json.loads(line) for line in open(path)]
            right = [bool(re.search(r"(?<![\w.])" + re.escape(r["answer"]) + (r"(?![\w.]*\w)" if r["answer"][-1].isalnum() and r["answer"] != "bras" else ""), r["replies"][0].lower())) for r in rows]
            out[f"{who}-chat"] = {"right": sum(right), "of": len(rows), "wrong": [[r["ask"], r["replies"][0][:160]] for r, ok in zip(rows, right) if not ok]}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("things", "ask", "score", "report"))
    p.add_argument("--who", choices=("trained", "untrained"))
    p.add_argument("--only", help="score: just this file, e.g. trained-again")
    args = p.parse_args()
    if args.what == "ask" and not args.who:
        p.error("ask needs --who")
    {"things": lambda: print(len(new_things()), new_things()), "ask": lambda: ask(args.who), "score": lambda: score(args.only), "report": report}[args.what]()
