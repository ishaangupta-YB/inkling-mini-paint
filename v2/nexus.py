"""The only door to Nexus. Keeps a running total and stops at $25 a calendar month (the plan includes $40, then pauses).

    python v2/nexus.py          prints the ledger

Some models report no cost; those calls are counted and priced at a cautious guess (GUESS), so the total errs high.
"""
import base64
import collections
import fcntl
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "runs_v2/nexus_ledger.json"  # the live book, written every few seconds
SAVED = ROOT / "results_v2/nexus_ledger.json"  # its copy in the repository (v2/keep.sh); a new machine goes on from it
LIMIT = 25.0
GUESS = (2e-6, 8e-6)  # dollars a token read / written, for models that report no cost
URL = "https://api.fireworks.ai/inference/v1/chat/completions"
_lock, _pending = threading.Lock(), collections.Counter()
_last = [0.0]


class Stop(SystemExit):
    pass


def _book():
    for file in (LEDGER, SAVED):
        if file.exists():
            return json.loads(file.read_text())
    return {}


def _flush(force=False):
    """Adds what this process has spent to the file; other processes do the same under a file lock."""
    with _lock:
        if not _pending or (not force and time.time() - _last[0] < 5):
            return
        _last[0] = time.time()
        LEDGER.parent.mkdir(exist_ok=True)
        with open(LEDGER.with_suffix(".lock"), "w") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            book = _book()
            month = book.setdefault(time.strftime("%Y-%m", time.gmtime()), {})
            for (model, what), n in _pending.items():
                row = month.setdefault(model, {"calls": 0, "dollars": 0.0, "guessed_dollars": 0.0})
                row[what] = round(row[what] + n, 8)
            fresh = LEDGER.with_suffix(".new")  # swapped in whole: total() reads without the lock and must never see half a file
            fresh.write_text(json.dumps(book, indent=1, sort_keys=True))
            os.replace(fresh, LEDGER)
        _pending.clear()


def total():
    book = _book()
    month = book.get(time.strftime("%Y-%m", time.gmtime()), {})
    with _lock:
        waiting = sum(n for (_, what), n in _pending.items() if what != "calls")
    return sum(r["dollars"] + r["guessed_dollars"] for r in month.values()) + waiting


def chat(model, messages, timeout=120, waits=(2, 6, 15, 40), **more):
    """One call. Returns the answer's JSON, or raises after the waits. 429 and 5xx are asked again; a refusal (4xx) is not."""
    if model not in LISTED:
        raise Stop(f"{model} is not on Nexus' list of included models. Not called.")
    if total() >= LIMIT:
        raise Stop(f"Nexus: ${total():.2f} this month, the limit of ${LIMIT} is reached. Stopped.")
    body = json.dumps({"model": "accounts/fireworks/models/" + model, "messages": messages, **more}).encode()
    for wait in (*waits, None):
        try:
            request = urllib.request.Request(URL, data=body, headers={"Authorization": "Bearer " + os.environ["NEXUS_API_KEY"], "Content-Type": "application/json", "User-Agent": "wcfw"})
            with urllib.request.urlopen(request, timeout=timeout) as answer:
                got = json.load(answer)
            use = got.get("usage") or {}
            with _lock:
                _pending[model, "calls"] += 1
                if use.get("cost") is not None:
                    _pending[model, "dollars"] += use["cost"]
                else:
                    _pending[model, "guessed_dollars"] += GUESS[0] * use.get("prompt_tokens", 0) + GUESS[1] * use.get("completion_tokens", 0)
            _flush()
            return got
        except urllib.error.HTTPError as error:
            text = error.read()[:300].decode(errors="replace")
            if wait is None or (error.code != 429 and error.code < 500):
                raise RuntimeError(f"Nexus {error.code}: {text}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, json.JSONDecodeError):
            if wait is None:
                raise
        time.sleep(wait)


def text_of(got):
    return got["choices"][0]["message"].get("content") or ""


def picture(path_or_bytes):
    data = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    return {"type": "image_url", "image_url": {"url": f"data:image/{'png' if data[:4] == b'\x89PNG' else 'jpeg'};base64," + base64.b64encode(data).decode()}}


# The open models Fireworks lists for Nexus (docs, 30 December 2026). Inkling 2 Small and Qwen4-Max answer to the key too, but
# are not on the list, so nothing says that the plan includes them: they are refused here.
LISTED = {"deepseek-v4p1-flash-1214", "deepseek-v4p1-flash-1017", "deepseek-v4p1-flash", "ember-1", "glm-5p3", "glm-5p3-flash", "kimi-k3p1-pro", "kimi-k3", "minimax-m4", "minimax-m3p1-flash", "minimax-m3", "muse-spark-open"}

LETTERS = {chr(65 + i): 1 - i / 19 for i in range(20)}


def grade(model, content, timeout=60):
    """A letter A..T as a number 1..0: the average over the letters the model weighed, by their probability. None if unread."""
    try:
        choice = chat(model, [{"role": "user", "content": content}], timeout=timeout, max_tokens=400, temperature=0, logprobs=True, top_logprobs=5, reasoning_effort="none")["choices"][0]
    except (RuntimeError, OSError):
        return None
    hit = re.match(r"\W*([A-Ta-t])\b", choice["message"].get("content") or "")
    if not hit:
        return None
    letter = hit.group(1).upper()
    for token in reversed((choice.get("logprobs") or {}).get("content") or []):
        if token["token"].strip().upper() == letter:
            weight = collections.Counter()
            for x in token.get("top_logprobs") or [token]:
                if x["token"].strip().upper() in LETTERS:
                    weight[x["token"].strip().upper()] += math.exp(x["logprob"])
            if weight:
                return sum(LETTERS[k] * v for k, v in weight.items()) / sum(weight.values())
    return LETTERS[letter]


import atexit  # noqa: E402

atexit.register(lambda: _flush(True))

if __name__ == "__main__":
    print(json.dumps(_book(), indent=1))
    print(f"this month: ${total():.3f} of the ${LIMIT:.0f} we allow ourselves")
