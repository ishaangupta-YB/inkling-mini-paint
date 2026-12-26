"""What is asked for, in which words, and which things are never trained on.

Splits (nothing in one is in another):
  train   the blog's 225 training things + two thirds of data/extra_things.txt
  dev     40 things: look at it as often as you like, pick checkpoints with it
  test    the blog's own 34 held-out things. Comparable with its 0.234 -> 0.637. Open it once, at the end
  wide    the other third of extra_things.txt: a second, larger test, because 34 things are too few (guide 04)
"""

import hashlib
import json
import os

import wcfw

os.environ["WC_VIEWS"], os.environ["WC_LIGHT_FIRST"] = "1", "1"  # the blog's request words and system prompt for its test
import common  # noqa: E402

BASE_MODEL = "accounts/fireworks/models/inkling-2-small"
TOKENIZER = "thinkingmachines/Inkling-2-Small"
RENDERER = "inkling2_disable_thinking"  # effort 0, as the blog sampled; "inkling2" lets the model think (an experiment)
MAX_NEW_TOKENS = 640
VIEWS = wcfw.ROOT / "replicate/data/extra_views.json"  # written by s1_prompts.py --expand
CLOSE = {  # train things that are nearly a held-out thing under another name: left out of training
    "cup": ["mug", "coffee cup"], "pickup truck": ["truck"], "pants": ["shorts"], "jacket": ["sweater"],
    "violin": ["cello"], "stereo": ["radio"], "laptop": ["computer"], "purse": [], "soccer ball": [], "sock": [],
}  # fmt: skip


def extra():
    """(extra training things, wide-test things), minus anything the QuickDraw list already has."""
    known = set(common.all_labels())
    names = [x.strip() for x in open(wcfw.ROOT / "replicate/data/extra_things.txt") if x.strip()]
    names = [x for x in names if x not in known]
    wide = [x for x in names if int(hashlib.sha256(x.encode()).hexdigest(), 16) % 3 == 0]
    return [x for x in names if x not in wide], wide


def things(split, strict=False):
    """`strict` drops the training things listed in CLOSE. The blog trained on them, so the default keeps them."""
    train, held = common.things()
    if split == "train":
        drop = {x for near in CLOSE.values() for x in near} if strict else set()
        return [x for x in train if x not in drop] + extra()[0]
    if split == "dev":
        return held[: common.TEST_NEW] + list(common.TEST_MOTIFS)
    if split == "test":
        return held[common.TEST_NEW :]
    if split == "wide":
        return extra()[1]
    raise ValueError(split)


def labels():
    """The recogniser's choices. The blog's 359 for its own things; ours adds every extra thing as a distractor."""
    base = common.all_labels()
    return base, base + [x for pair in extra() for x in pair]


def asks(thing):
    """Every wording we have for a thing: the blog's fuller requests, our generated ones, else 'Paint a <thing>.'"""
    stored = json.load(open(wcfw.HALO / "things_views.json")).get(thing)
    if not stored and VIEWS.exists():
        stored = json.load(open(VIEWS)).get(thing)
    return [f"Paint {view}." for view in stored] if stored else [f"Paint {common.a(thing)}."]


def system():
    return common.conversation("paint", "Paint a pear.")[0]["content"]


def row(thing, ask, split):
    key = hashlib.sha1(ask.encode()).hexdigest()[:8]
    return {
        "id": f"{split}-{thing}-{key}", "thing": thing, "split": split, "ask": ask,
        "messages": [{"role": "system", "content": system()}, {"role": "user", "content": ask}],
    }  # fmt: skip


def rows(split, strict=False, every_wording=True):
    """One row a wording (training) or one row a thing (tests: the first wording, as the blog's test did)."""
    return [row(t, a, split) for t in things(split, strict) for a in (asks(t) if every_wording else asks(t)[:1])]
