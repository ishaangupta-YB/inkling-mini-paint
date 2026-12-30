"""Paints every reply of the given .jsonl files into runs_v2/png and writes FILE.painted.json: {key: {ok, why, png, infra, secs}}."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paint  # noqa: E402


def key(r):
    return f"{r.get('model', 'inkling')}|{r['system']}|{r.get('effort', '')}|{r['id']}|{r['k']}"


def paint_file(file, painter):
    out = Path(str(file).replace(".jsonl", ".painted.json"))
    have = json.loads(out.read_text()) if out.exists() else {}
    rows = [r for r in map(json.loads, open(file)) if key(r) not in have]

    def one(r):
        p = painter.paint(r["reply"])
        why = "ran out of tokens" if p.why == "no program" and r["stop"] == "length" else p.why
        return key(r), {"ok": p.ok, "why": why, "png": p.png if p.ok else None, "infra": p.infra, "secs": p.secs}

    with ThreadPoolExecutor(painter.lanes) as pool:
        for n, (k, v) in enumerate(pool.map(one, rows), 1):
            if not v["infra"]:
                have[k] = v
            if n % 50 == 0:
                out.write_text(json.dumps(have))
    out.write_text(json.dumps(have))
    return have


if __name__ == "__main__":
    painter = paint.Painter(HERE.parent / "runs_v2/png", lanes=4)
    for f in sys.argv[1:]:
        got = paint_file(f, painter)
        import collections

        s = sorted(v["secs"] for v in got.values())
        print(f, sum(v["ok"] for v in got.values()), "of", len(got), "painted; seconds median", s[len(s) // 2], "max", s[-1], dict(collections.Counter(v["why"][:60] for v in got.values() if not v["ok"]).most_common(8)))
    painter.close()
