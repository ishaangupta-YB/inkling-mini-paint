"""The judges: two vision models by three questions each (Nexus, letter probabilities) and CLIP-L (local).

    python v2/judge.py FILE.painted.json [--split dev]     scores every painted try, writes FILE.judged.json, resumes
The questions are a first draft. They change only with the owner's votes, on the half of the requests kept for choosing.
"""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nexus  # noqa: E402

MODELS = {"glm": "glm-5p3-flash", "ds": "deepseek-v4p1-flash-1214"}
QUESTIONS = {
    "subject": "Does it show exactly what was asked: every thing named, recognisable at once, built right, its telling parts in place and in proportion, with the asked number, colours, setting and light?",
    "paint": "Is it convincing watercolor by a skilled hand: transparent washes, layered glazes, pigment that flows and settles, soft edges and crisp edges each where they belong? Flat, hard, even digital shapes are a fault; so are mud and scribble.",
    "appeal": "Would an art director hang it: composition, a clear focus, harmony of colour, light, atmosphere, feeling?",
}


def words(ask, question):
    return (f'You are a strict expert reviewer of watercolor paintings. Request: "{ask}"\nQuestion: {question}\nGrade the painting on this question only, with one letter from A (outstanding) '
            "to T (complete failure), letters in between evenly spaced; J is mediocre. Reply with the letter only.")  # fmt: skip


def one(png, ask, who, question):
    return nexus.grade(MODELS.get(who, who), [nexus.picture(png), {"type": "text", "text": words(ask, QUESTIONS.get(question, question))}])


class Clip:
    """How much better the request fits this picture than other requests do (logit against a fixed crowd of requests)."""

    def __init__(self, name="openai/clip-vit-large-patch14", crowd=None):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch, self.lock = torch, threading.Lock()
        self.model, self.proc = AutoModel.from_pretrained(name).eval(), AutoProcessor.from_pretrained(name)
        self.pad = dict(padding="max_length", max_length=64) if "siglip" in name else dict(padding=True)
        self.crowd = self.texts(crowd or [f"a watercolor painting of a {t}" for t in json.load(open(HERE / "data/splits.json"))["train"]])

    def _unit(self, x):
        return self.torch.nn.functional.normalize(getattr(x, "pooler_output", x), dim=-1)

    def texts(self, t):
        with self.torch.no_grad():
            return self.torch.cat([self._unit(self.model.get_text_features(**self.proc(text=t[i : i + 64], return_tensors="pt", truncation=True, **self.pad))) for i in range(0, len(t), 64)])

    def pictures(self, images):
        with self.torch.no_grad():
            return self._unit(self.model.get_image_features(**self.proc(images=images, return_tensors="pt")))

    def score(self, images, asks):
        with self.lock:
            sims, own = 100 * self.pictures(images), self.texts(asks)
        crowd = sims @ self.crowd.T
        return [float(s @ o - c.topk(20).values.mean()) for s, o, c in zip(sims, own, crowd)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("painted")
    p.add_argument("--asks", nargs="+", default=["train", "dev"])
    p.add_argument("--threads", type=int, default=14)
    a = p.parse_args()
    import asks

    ask = {r["id"]: r["ask"] for s in a.asks for r in asks.load(s)}
    painted = {k: v for k, v in json.load(open(a.painted)).items() if v["ok"]}
    out = Path(a.painted.replace(".painted.json", ".judged.json"))
    done = json.loads(out.read_text()) if out.exists() else {}
    jobs = [(k, w, q) for k in painted for w in MODELS for q in QUESTIONS if done.get(k, {}).get(f"{w}_{q}") is None]
    with ThreadPoolExecutor(a.threads) as pool:
        for n, ((k, w, q), x) in enumerate(zip(jobs, pool.map(lambda j: one(painted[j[0]]["png"], ask[j[0].split("|")[3]], j[1], j[2]), jobs)), 1):
            done.setdefault(k, {})[f"{w}_{q}"] = x
            if n % 300 == 0:
                out.write_text(json.dumps(done))
                print(n, "of", len(jobs), "calls", flush=True)
    out.write_text(json.dumps(done))
    from PIL import Image

    left = [k for k in painted if "clip" not in done.get(k, {})]
    if left:
        clip = Clip()
        for i in range(0, len(left), 16):
            b = left[i : i + 16]
            for k, s in zip(b, clip.score([Image.open(painted[k]["png"]).convert("RGB") for k in b], [ask[k.split("|")[3]] for k in b])):
                done.setdefault(k, {})["clip"] = s
        out.write_text(json.dumps(done))
    print(len(done), "paintings judged; unread", sum(v is None for d in done.values() for v in d.values()), f"; Nexus this month ${nexus.total():.2f}")


if __name__ == "__main__":
    main()
