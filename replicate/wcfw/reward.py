"""From a reply to a number in 0..1.

    reward = 0                                             nothing was painted, or it fills / barely marks the sheet
           = 0.05 + 0.95 * (w_rec * recognised + w_judge * rank) - slips      otherwise

  recognised  how clearly a frozen image-text model sees the thing: the gap between the thing's score and the best
              WRONG label, squashed to 0..1. Unlike a yes/no it still says something when the answer is no, so a group
              of eight failures is rarely all alike. The worse of the picture and its mirror image counts: a painted
              pig survives the mirror, the painted word "pig" does not.
  rank        a vision model orders all tries of a request from best to worst (GroupJudge). 1 = best, 0 = worst.
  slips       0.05 for a program the reader had to repair, 0.10 for one with an unreadable line.

The blog's test metric is SigLIP2-base. The reward here uses ANOTHER recogniser on purpose (REWARD_MODEL): a model
trained against its own exam learns the examiner's quirks, and the exam stops meaning anything.
"""

import asyncio
import base64
import hashlib
import io
import json
import math
import re
from dataclasses import dataclass, field

import numpy as np

import wcfw  # puts the blog's folder on the path
import common
import wcpaint
import wetpaper

TEST_MODEL = "google/siglip2-base-patch16-224"  # the blog's examiner: used by s2_sample.py --examiner test, never in a reward
REWARD_MODEL = "openai/clip-vit-base-patch16"  # light enough for a laptop; clip-vit-large-patch14 agrees with people about as often
BAND = (0.012, 0.75)  # the share of the sheet that may be painted (the blog's gate)
FLOOR = 0.05


@dataclass
class Painted:
    ok: bool
    why: str = ""
    program: str = ""  # the canonical writing, what an SFT row should teach
    coverage: float = 0.0
    slips: float = 0.0
    steps: int = 0
    png: bytes = b""

    def image(self):
        from PIL import Image

        return Image.open(io.BytesIO(self.png)).convert("RGB")


def paint(reply: str, ended: bool = True) -> Painted:
    """Reads and renders one reply. Pure CPU work, about half a second: run it in a process pool."""
    if not ended:
        return Painted(False, "ran out of tokens")
    try:
        ops, notes = wcpaint.read(reply)
        picture = common.paint(ops)
    except wetpaper.ProgramError as error:
        return Painted(False, str(error))
    out = io.BytesIO()
    from PIL import Image

    picture.image.resize((512, 512), Image.LANCZOS).save(out, format="PNG")
    slips = 0.10 if any(n.startswith("left out") for n in notes) else 0.05 if notes else 0.0
    inside = picture.paint_operations > 0 and BAND[0] <= picture.coverage <= BAND[1]
    return Painted(inside, "" if inside else f"paint covers {picture.coverage:.1%} of the sheet", wcpaint.write(ops), picture.coverage, slips, len(ops), out.getvalue())


def painters(workers):
    """A pool of processes for `paint`. Started fresh ("spawn"): a fork of a process that already runs torch can hang."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))


class Recogniser:
    """A frozen image-text model that picks among labels. `score` returns, per picture: margin, recognised, read, top."""

    def __init__(self, name=REWARD_MODEL, labels=None, softness=2.0):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch, self.name, self.softness = torch, name, softness
        self.labels = list(labels or common.all_labels())
        self.index = {label: i for i, label in enumerate(self.labels)}
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = AutoModel.from_pretrained(name, dtype=torch.float32).eval().to(self.device)
        self.proc = AutoProcessor.from_pretrained(name)
        self.text = self._label_features([f"a watercolor painting of {common.a(x)}" for x in self.labels])

    def _label_features(self, phrases):
        """The labels' encodings, kept on disk: they never change and take a minute on a laptop."""
        torch = self.torch
        kept = wcfw.ROOT / "runs/cache" / (hashlib.sha256(json.dumps([self.name, phrases]).encode()).hexdigest()[:20] + ".pt")
        if kept.exists():
            return torch.load(kept, weights_only=True).to(self.device)
        pad = dict(padding="max_length", max_length=64) if "siglip" in self.name else dict(padding=True)
        parts = []
        with torch.no_grad():
            for i in range(0, len(phrases), 64):
                inputs = self.proc(text=phrases[i : i + 64], return_tensors="pt", truncation=True, **pad).to(self.device)
                parts.append(self._unit(self.model.get_text_features(**inputs)))
        kept.parent.mkdir(parents=True, exist_ok=True)
        torch.save(torch.cat(parts).cpu(), kept)
        return torch.cat(parts)

    def _unit(self, features):
        return self.torch.nn.functional.normalize(getattr(features, "pooler_output", features), dim=-1).float()

    def names(self, thing):
        """The thing and the labels that count as the same thing (the blog's list: a tulip read as 'flower' counts)."""
        return [x for x in [thing, *common.ALSO.get(thing, [])] if x in self.index]

    def score(self, pictures, things):
        from PIL import ImageOps

        out = []
        for start in range(0, len(pictures), 16):
            batch, asked = pictures[start : start + 16], things[start : start + 16]
            with self.torch.no_grad():
                inputs = self.proc(images=batch + [ImageOps.mirror(p) for p in batch], return_tensors="pt").to(self.device)
                sims = (100 * self._unit(self.model.get_image_features(**inputs)) @ self.text.T).cpu().numpy()
            for j, thing in enumerate(asked):
                ids = [self.index[x] for x in self.names(thing)]
                if not ids:
                    raise KeyError(f"{thing!r} is not among the recogniser's labels")
                out.append(self._one(sims[j], sims[j + len(batch)], ids))
        return out

    def _one(self, straight, mirrored, ids):
        wrong = np.ones(len(self.labels), bool)
        wrong[ids] = False
        margin = min(float(s[ids].max() - s[wrong].max()) for s in (straight, mirrored))
        top = int(straight.argmax())
        return {"margin": round(margin, 3), "recognised": round(1 / (1 + math.exp(-margin / self.softness)), 4), "read": int(top in ids), "top": self.labels[top]}


LARGE_MODEL = "openai/clip-vit-large-patch14"
BEAUTY = ("shunk031/aesthetics-predictor-v2-sac-logos-ava1-l14-linearMSE", "684098de3856fa4678bf800efc05635de5b6cde5")


def beauty_head():
    """The LAION "improved aesthetic predictor": a small network on CLIP L/14's picture features. Weights only, no foreign code."""
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    kept = {k[7:]: v for k, v in load_file(hf_hub_download(BEAUTY[0], "model.safetensors", revision=BEAUTY[1])).items() if k.startswith("layers.")}
    skip = torch.nn.Identity
    net = torch.nn.Sequential(torch.nn.Linear(768, 1024), skip(), torch.nn.Linear(1024, 128), skip(), torch.nn.Linear(128, 64), skip(), torch.nn.Linear(64, 16), torch.nn.Linear(16, 1))
    net.load_state_dict(kept)
    return net.eval()


class Taste:
    """Two recognisers and a little beauty, with the interface of a Recogniser. A try that fools one recogniser rarely fools
    both, and beauty parts tries that are equally clear. On the blog's 640 votes this blend agreed with people on 64% of
    pairs, CLIP B/16 alone on 61% (results/TASTE_CHECK.md). SigLIP2, the examiner, takes no part. `read` stays B/16's, so
    that dev curves compare with earlier runs."""

    USUAL, WEIGHT = 4.62, 0.33  # the usual beauty of our paintings; half a spread of recognition for a spread of beauty

    def __init__(self, labels):
        self.small, self.large, self.head = Recogniser(REWARD_MODEL, labels), Recogniser(LARGE_MODEL, labels), beauty_head()

    def score(self, pictures, things):
        from PIL import ImageOps

        out, large, torch = self.small.score(pictures, things), self.large, self.large.torch
        for i, (picture, thing) in enumerate(zip(pictures, things)):
            with torch.no_grad():
                seen = large._unit(large.model.get_image_features(**large.proc(images=[picture, ImageOps.mirror(picture)], return_tensors="pt").to(large.device)))
                beauty = float(self.head(seen[:1].cpu())[0, 0])
            straight, mirrored = (100 * seen @ large.text.T).cpu().numpy()
            second = large._one(straight, mirrored, [large.index[n] for n in large.names(thing)])
            both = (out[i]["recognised"] + second["recognised"]) / 2
            out[i] |= {"small": out[i]["recognised"], "large": second["recognised"], "beauty": round(beauty, 3), "recognised": self.blend(both, beauty)}
        return out

    @classmethod
    def blend(cls, both, beauty):
        return round(min(1.0, max(0.0, both + cls.WEIGHT * (beauty - cls.USUAL))), 4)


JUDGE_SYSTEM = """You compare small watercolor paintings that a program made from one written request.
Judge like someone leafing through a picture book for small children: at first glance, which is a nice, clean little picture of the thing?
What decides, most important first: (1) it reads at once as the thing, in its classic outline; (2) it is built right and in one piece, main parts present, in place and joined; (3) the paint is clean, with clear colours and shapes, no mud, no blur, no scribble across the object; (4) it has the telling small details; (5) it has a comfortable size and sits inside the sheet; (6) the colour fits.
Simplification is fine. Ignore any writing in a picture: a painted word earns nothing.
Reply with JSON only: {"ranking": [painting numbers, best first, every number exactly once], "unrecognisable": [numbers a stranger could not name]}"""


def read_ranking(text, count):
    """The judge's reply -> a score 0..1 for each painting, or None when it cannot be trusted."""
    found = re.search(r"\{.*\}", text or "", re.S)
    try:
        data = json.loads(found.group(0))
        order = [int(x) for x in data["ranking"]]
        lost = {int(x) for x in data.get("unrecognisable", [])}
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    if sorted(order) != list(range(1, count + 1)):
        return None
    span = max(1, count - 1)
    return [0.0 if i in lost else 1 - order.index(i) / span for i in range(1, count + 1)]


@dataclass
class _Group:
    size: int
    pictures: dict = field(default_factory=dict)
    done: asyncio.Future = None
    call: asyncio.Task = None  # kept so that the running call is not garbage-collected


class GroupJudge:
    """Ranks all tries of one request in one call. Fireworks' recipe runs each try as its own coroutine, so the tries
    meet here: each hands in its picture (or None), the last to arrive makes the call, all of them get their rank."""

    def __init__(self, ask, size, wait=900):
        self.ask, self.size, self.wait, self.groups = ask, size, wait, {}

    def hand_in(self, key, k, request, picture):
        """Registers one try (None: it painted nothing or failed). The last of a group starts the judge's call."""
        group = self.groups.get(key)
        if group is None or k in group.pictures:  # a new group, or a retry of a row whose first group was given up
            group = self.groups[key] = _Group(self.size, done=asyncio.get_running_loop().create_future())
        group.pictures[k] = picture
        if len(group.pictures) == group.size:
            self.groups.pop(key, None)
            group.call = asyncio.create_task(self._decide(key, request, group))
        return group

    async def _decide(self, key, request, group):
        shown, scores = [i for i in sorted(group.pictures) if group.pictures[i] is not None], None
        if len(shown) > 1:
            shift = sum(map(ord, str(key))) % len(shown)  # another order for every group: a place in the list must not help
            shown = shown[shift:] + shown[:shift]
            try:
                scores = await self.ask(request, [group.pictures[i] for i in shown])
            except Exception as error:  # noqa: BLE001  a judge outage must not kill a training run
                print(f"judge failed for {request!r}: {error!r}"[:300], flush=True)
        if not group.done.done():
            group.done.set_result(dict(zip(shown, scores)) if scores else {})

    async def rank(self, key, k, request, picture):
        """-> 0..1, or None when there was nothing to compare or the judge failed (the caller falls back)."""
        group = self.hand_in(key, k, request, picture)
        try:
            return (await asyncio.wait_for(asyncio.shield(group.done), self.wait)).get(k)
        except asyncio.TimeoutError:
            return None


def openai_judge(model="accounts/fireworks/models/kimi-k3p1-pro", base_url="https://api.fireworks.ai/inference/v1", key_env="FIREWORKS_API_KEY", side=320, system=JUDGE_SYSTEM, **extra):
    """An `ask` for GroupJudge over any OpenAI-compatible vision endpoint (Fireworks' own by default)."""
    import os

    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=os.environ[key_env], base_url=base_url, max_retries=4, timeout=240)

    async def ask(request, pictures):
        content = [{"type": "text", "text": f'Request: "{request}"'}]
        for i, png in enumerate(pictures, 1):
            content += [{"type": "text", "text": f"Painting {i}:"}, {"type": "image_url", "image_url": {"url": _tile(png, side)}}]
        content.append({"type": "text", "text": f"Rank paintings 1 to {len(pictures)}. JSON only."})
        answer = await client.chat.completions.create(model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": content}], max_tokens=6000, **extra)
        return read_ranking(answer.choices[0].message.content, len(pictures))

    return ask


def _tile(png, side):
    from PIL import Image

    out = io.BytesIO()
    Image.open(io.BytesIO(png)).convert("RGB").resize((side, side), Image.LANCZOS).save(out, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


def combine(painted: Painted, recognised, rank, w_judge=0.4):
    """The reward. Without a rank (no judge, or it failed) the recogniser carries the whole weight."""
    if not painted.ok:
        return 0.0
    quality = recognised if rank is None else (1 - w_judge) * recognised + w_judge * rank
    return round(max(0.01, FLOOR + (1 - FLOOR) * quality - painted.slips), 4)
