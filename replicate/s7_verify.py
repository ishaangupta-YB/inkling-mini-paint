"""The final test, computed again from the raw files, with the checks that make it a fair one.   python replicate/s7_verify.py"""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402

import wcfw  # noqa: E402
from s6_compare import by_thing, compare  # noqa: E402
from wcfw import task  # noqa: E402

BLOG, RUNS = 0.637, wcfw.ROOT / "runs"


def main():
    out = {}
    for split, count in (("test", 34), ("wide", 93)):
        tries = [json.loads(line) for line in open(RUNS / f"final-{split}.jsonl")]
        base = [json.loads(line) for line in open(RUNS / f"base-{split}.jsonl")]
        each = collections.Counter(r["thing"] for r in tries)
        assert set(each) == set(task.things(split)) and len(each) == count and set(each.values()) == {24}, "not every thing has its 24 tries"
        assert {r["ask"] for r in tries} == {r["ask"] for r in base}, "the untrained model was asked in other words"
        assert not set(each) & set(task.things("train") + task.things("dev")), "a test thing was used in training or choosing"
        done = [r for r in tries if r["painted"]]
        c = compare(by_thing(RUNS / f"base-{split}.jsonl"), by_thing(RUNS / f"final-{split}.jsonl"))
        share = {t: float(np.mean(v)) for t, v in by_thing(RUNS / f"final-{split}.jsonl").items()}
        v = np.array(list(share.values()))
        draws = v[np.random.default_rng(1).integers(0, len(v), (20000, len(v)))].mean(1)
        out[split] = c | {"tries": len(tries), "painted": len(done) / len(tries), "read_of_painted": float(np.mean([r["read"] for r in done])), "different_programs": len({r["program"] for r in done}), "paintings": len(done), "draws_above_blog": float((draws > BLOG).mean()), "share": dict(sorted(share.items(), key=lambda x: -x[1]))}
        if split == "test":
            k = collections.defaultdict(list)
            for r in tries:
                k[r["k"] // 8].append(r["read"])
            out[split]["three_sets_of_8"] = [round(float(np.mean(k[i])), 4) for i in range(3)]
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
