"""The only door to Fireworks in this kit, built so that it cannot cost money by accident.

What Fireworks does not bill (docs, free-training page, read 2026-12-26): training tokens of a run created with
training_tier="free", and sampling FROM THAT RUN'S OWN CHECKPOINTS while the run is open. What it does bill: sampling the
plain base model, sampling a checkpoint after its session is gone, chat completions, deployments. So:

  * a run is always created with training_tier="free". If the free tier refuses, the SDK raises FreeTierError and we
    stop; nothing here ever retries as paid;
  * the "untrained model" is sampled as a snapshot of a fresh run: a LoRA that has had no update adds exactly nothing;
  * an older checkpoint is first loaded into a fresh free run and sampled from there;
  * the session is deleted at the end, because an account has one free run per model at a time.
"""

import collections
import datetime as dt
import json
import os
import signal
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from wcfw import task

API = "https://api.fireworks.ai"
SERVERLESS = API + "/training/v1/serverless"


def key():
    value = os.environ.get("FIREWORKS_API_KEY", "").strip()
    if not value:
        raise SystemExit("FIREWORKS_API_KEY is not set in this shell")
    return value


def tidy_when_stopped():
    """A plain kill (a time limit, a closing machine) ends like Ctrl-C, so the clean-up below runs and frees the slot."""

    def stop(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)  # a second one must not cut the clean-up short
        raise KeyboardInterrupt("stopped from outside")

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, stop)


class FreeRun:
    """with FreeRun() as run: replies = run.sample(rows, k)      sampling and training on the free tier"""

    def __init__(self, checkpoint=None, rank=32, alpha=32, renderer_name=task.RENDERER):
        self.checkpoint, self.rank, self.alpha, self.renderer_name = checkpoint, rank, alpha, renderer_name

    def __enter__(self):
        from fireworks.training.sdk import FiretitanServiceClient, FreeTierError
        from training.utils import load_tokenizer

        from wcfw.opened import renderer_for

        tidy_when_stopped()
        self.tokenizer = load_tokenizer(task.TOKENIZER)
        self.renderer = renderer_for(self.tokenizer, task.TOKENIZER, self.renderer_name)
        self.service = FiretitanServiceClient(api_key=key(), base_url=SERVERLESS)
        try:
            self.client = self.service.create_lora_training_client(base_model=task.BASE_MODEL, rank=self.rank, alpha=self.alpha, training_tier="free")
            self.session = self.service.training_session_name
            print(f"free run open: {self.session}", flush=True)
            if self.checkpoint:
                self.client.load_state(self.checkpoint).result()
            self.sampler = self.snapshot("eval")
        except FreeTierError as error:
            self._leave()
            raise SystemExit(f"The free tier said no ({error.reason}): {error}\nNothing was billed and nothing was started as paid.")
        except BaseException:
            self._leave()
            raise
        return self

    def snapshot(self, name):
        path = self.client.save_weights_for_sampler(name).result().path
        return self.service.create_sampling_client(model_path=path, tokenizer=self.tokenizer)

    def sample(self, rows, k, max_tokens, temperature=1.0, threads=16, say=print):
        """Yields (row, [reply, ...]) in order. Replies come from this run's own snapshot: not billed."""
        from concurrent.futures import ThreadPoolExecutor

        from fireworks.training.sdk import types
        from training.renderer import get_text_content

        params = types.SamplingParams(max_tokens=max_tokens, temperature=temperature, top_p=1.0, stop=self.renderer.get_stop_sequences())

        def one(row):
            for wait in (30, 60, 120, 240, None):  # "busy" (429, 5xx) or a lost connection: later again. A sample changes nothing
                try:
                    result = self.sampler.sample(prompt=self.renderer.build_generation_prompt(row["messages"]), num_samples=k, sampling_params=params).result()
                    break
                except Exception as error:  # noqa: BLE001  anything that will not pass by itself is raised again
                    status = getattr(error, "final_status", None) or 0
                    if wait is None or not (status == 429 or status >= 500 or type(error).__name__ in ("ProxyError", "ConnectError", "ReadError", "ReadTimeout", "ConnectTimeout", "RemoteProtocolError")):
                        raise
                    say(f"  busy ({status or type(error).__name__}), asking again in {wait} s", flush=True)
                    time.sleep(wait)
            texts = [get_text_content(self.renderer.parse_response(list(s.tokens or []))[0]) for s in result.sequences]
            for s, text in zip(result.sequences, texts):  # kept to explain empty replies: a reply cut off by the limit reads as empty
                self.stops["read" if text else f"empty, stopped by {s.stop_reason}"] += 1
                if not text and len(self.unread) < 5:
                    self.unread.append(self.tokenizer.decode(list(s.tokens or []))[:240])
            return row, texts

        begun, self.stops, self.unread = time.time(), collections.Counter(), []
        with ThreadPoolExecutor(threads) as pool:
            for i, got in enumerate(pool.map(one, rows), 1):
                if i % 25 == 0 or i == len(rows):
                    say(f"  {i} of {len(rows)} requests, {i * k} tries, {time.time() - begun:.0f} s", flush=True)
                yield got
        say(f"  replies: {dict(self.stops)}" + (f"; an unread one began {self.unread[0]!r}" if self.unread else ""), flush=True)

    def _leave(self):
        for step in (lambda: getattr(self, "sampler", None) and self.sampler.close(), self.service.delete_training_session, self.service.close):
            try:
                step()
            except Exception as error:  # noqa: BLE001  cleaning up must not hide the real error
                print(f"clean-up: {error!r}"[:200], flush=True)

    def __exit__(self, *_):
        self._leave()
        print("free run closed, its slot is free again", flush=True)


def _get(path, **query):
    request = urllib.request.Request(f"{API}/v1/{path}" + ("?" + urllib.parse.urlencode(query) if query else ""), headers={"Authorization": f"Bearer {key()}", "User-Agent": "wcfw"})
    for wait in (2, 5, 15, 30, None):  # reading is safe to repeat; a refusal (4xx) is an answer and is not repeated
        try:
            with urllib.request.urlopen(request, timeout=30) as answer:
                return json.load(answer)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if wait is None or getattr(error, "code", 500) < 500:
                raise
            time.sleep(wait)


def account():
    return _get("accounts")["accounts"][0]["name"]


def open_sessions():
    """Sessions that may hold the one free slot."""
    return [s for s in _get(account() + "/trainingSessions").get("trainingSessions", []) if "DELET" not in str(s.get("state", "")).upper() and "EXPIR" not in str(s.get("state", "")).upper()]


def close_session(name):
    from fireworks.training.sdk import FireworksClient

    with FireworksClient(api_key=key(), base_url=API) as client:
        client.delete_training_session(name)


def bill(days=30):
    """What Fireworks says this account has cost: (line items, usage rows). Read only."""
    now = dt.datetime.now(dt.timezone.utc)
    span = dict(startTime=(now - dt.timedelta(days=days)).strftime("%Y-%m-%dT00:00:00Z"), endTime=(now + dt.timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z"))
    return _get(account() + "/billing/summary", **span), _get(account() + "/billingUsage", **span)


class slot:
    """with slot(): recipe.main(...)      the recipes leave their session open; this closes every one they opened."""

    def __enter__(self):
        tidy_when_stopped()
        self.before = {s["name"] for s in open_sessions()}
        mine = [s["name"] for s in open_sessions() if s.get("baseModel") == task.BASE_MODEL]
        if mine:
            raise SystemExit(f"A session on this model is open and holds the one free slot: {mine[0]}\nIf it is yours and finished:  python replicate/bill.py --close {mine[0]}")
        return self

    def __exit__(self, *_):
        for s in open_sessions():
            if s["name"] not in self.before and s.get("baseModel") == task.BASE_MODEL:
                close_session(s["name"])
                print(f"closed {s['name']} (its checkpoints stay loadable for about 30 days)", flush=True)


def latest(folder):
    """The newest resumable checkpoint a recipe committed in its log folder: (reference, step) or None."""
    from training.utils.checkpoint_manifest import DATALOADER_BASE_NAME, read_manifest

    path = os.path.join(str(folder), DATALOADER_BASE_NAME)
    if not os.path.exists(path):
        return None
    states, _ = read_manifest(path)
    return max(((ref, state.step) for ref, state in states.items()), key=lambda x: x[1], default=None)
