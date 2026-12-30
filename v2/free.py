"""The only door to Fireworks training in version 2. Free tier or nothing.

    python v2/free.py                 the books, and whether a session is open (read only)
    python v2/free.py --close NAME    close a session you opened

A run is always created with training_tier="free" and only sampled through its own snapshots while open: neither is billed.
A reply that outlives its session IS billed (measured, 30 December 2026: one reply, $0.0027). So a session is deleted only when
every open request has come back; if some never do, it is left to expire by itself.
If the free tier refuses, we stop. Nothing here retries as paid, deploys, or calls chat with this key.
"""
import argparse
import datetime as dt
import json
import os
import random
import signal
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.fireworks.ai"
SERVERLESS = API + "/training/v1/serverless"
MODEL = "accounts/fireworks/models/inkling-2-small"
TOKENIZER = "thinkingmachines/Inkling-2-Small"
HEAD = ("<|message_model|>", "<|content_text|>")  # opens the reply, so that the model cannot start with a long plan
KNOWN = 0.0028  # already in the books: two chat calls of an earlier session ($0.00008) and one reply that outlived its session ($0.0027)


def _get(path, **query):
    request = urllib.request.Request(f"{API}/v1/{path}" + ("?" + urllib.parse.urlencode(query) if query else ""), headers={"Authorization": "Bearer " + os.environ["FIREWORKS_API_KEY"], "User-Agent": "wcfw"})
    for wait in (2, 5, 15, None):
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
    return [s for s in _get(account() + "/trainingSessions").get("trainingSessions", []) if not any(x in str(s.get("state", "")).upper() for x in ("DELET", "EXPIR"))]


def _money(node):
    if isinstance(node, dict):
        if "nanos" in node and "units" in node:
            return int(node["units"] or 0) + int(node["nanos"] or 0) / 1e9
        return sum(_money(v) for k, v in node.items() if k != "unitAmount")
    return sum(map(_money, node)) if isinstance(node, list) else 0.0


def bill(days=30):
    """Dollars of the last days by Fireworks' own books, and the count of things that could bill."""
    now, a = dt.datetime.now(dt.timezone.utc), account()
    span = dict(startTime=(now - dt.timedelta(days=days)).strftime("%Y-%m-%dT00:00:00Z"), endTime=(now + dt.timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z"))
    return {"dollars": round(_money(_get(a + "/billing/summary", **span).get("lineItems", [])), 6), "deployments": len(_get(a + "/deployments").get("deployments", [])),
            "deployed_models": len(_get(a + "/deployedModels").get("deployedModels", [])), "open": [(s["name"].split("/")[-1], s.get("baseModel", "").split("/")[-1]) for s in open_sessions()]}  # fmt: skip


def check(when):
    b = bill()
    print(f"books {when}: {b}", flush=True)
    if b["dollars"] > KNOWN or b["deployments"] or b["deployed_models"]:
        raise SystemExit("STOP: the books show a cost or a deployment. Tell the owner before anything else runs.")
    return b


class FreeRun:
    """with FreeRun() as run: run.sample(...)   Closes its own session on any exit, also on SIGTERM."""

    def __init__(self, load_state=None, load_adapter=None, rank=32, alpha=32, effort=0.0):
        self.words = threading.Lock()  # the tokenizer is not thread-safe
        self.gate, self.flying, self.closing = threading.Condition(), 0, False
        self.start, self.rank, self.alpha, self.effort = (load_state, load_adapter), rank, alpha, effort

    def __enter__(self):
        from fireworks.training.sdk import FiretitanServiceClient, FreeTierError
        from training.renderer.inkling2 import Inkling2Renderer
        from training.utils import load_tokenizer

        def stop(*_):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            raise KeyboardInterrupt("stopped from outside")

        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, stop)
        busy = [n for n, m in check("before")["open"] if m == MODEL.split("/")[-1]]
        if busy:
            raise SystemExit(f"a session on this model is open already: {busy}. If it is yours: python v2/free.py --close {busy[0]}")
        self.tokenizer = load_tokenizer(TOKENIZER)
        self.make = lambda effort: Inkling2Renderer(self.tokenizer, None, reasoning_effort=effort)
        self.head = [self.tokenizer.convert_tokens_to_ids(x) for x in HEAD]
        self.stops = self.make(0.0).get_stop_sequences()
        self.service = FiretitanServiceClient(api_key=os.environ["FIREWORKS_API_KEY"], base_url=SERVERLESS)
        try:
            self.client = self.service.create_lora_training_client(base_model=MODEL, rank=self.rank, alpha=self.alpha, training_tier="free")
            print("free run open:", self.service.training_session_name, flush=True)
            state, adapter = self.start
            if state:
                self.client.load_state(state).result()
            elif adapter:
                self.client.load_adapter(adapter).result()
            self.snapshot("eval")
        except FreeTierError as error:
            self._leave()
            raise SystemExit(f"The free tier said no: {error}\nNothing was started as paid. Tell the owner.")
        except BaseException:
            self._leave()
            raise
        return self

    def snapshot(self, name):
        path = self.client.save_weights_for_sampler(name).result().path
        self.sampler = self.service.create_sampling_client(model_path=path, tokenizer=self.tokenizer)
        return path

    def prompt(self, messages, effort=0.0):
        """Token ids of the request; without thinking the reply is already opened."""
        with self.words:
            made = self.make(effort).build_generation_prompt(messages)
        return [t for c in made.chunks for t in c.tokens] + (list(self.head) if effort == 0 else [])

    def ask(self, ids, k, max_tokens, temperature=1.0, deadline=1800):
        """k replies: [(tokens, logprobs, stop reason)]. Busy answers are asked again; a sample changes nothing."""
        from fireworks.training.sdk import types

        params = types.SamplingParams(max_tokens=max_tokens, temperature=temperature, top_p=1.0, stop=self.stops)
        begun, wait = time.time(), 10.0
        while True:
            with self.gate:
                if self.closing:
                    raise RuntimeError("the run is closing: no new requests")
                self.flying += 1
            try:
                got = self.sampler.sample(prompt=types.ModelInput.from_ints(ids), num_samples=k, sampling_params=params).result()
                return [(list(s.tokens or []), list(s.logprobs or []), str(s.stop_reason)) for s in got.sequences]
            except Exception as error:  # noqa: BLE001
                status = getattr(error, "final_status", None) or 0
                passing = status == 429 or status >= 500 or type(error).__name__ in ("ProxyError", "ConnectError", "ReadError", "ReadTimeout", "ConnectTimeout", "RemoteProtocolError")
                if not passing or time.time() - begun > deadline:
                    raise
                print(f"  {status or type(error).__name__}: asking again in about {wait:.0f} s", flush=True)
            finally:
                with self.gate:
                    self.flying -= 1
                    self.gate.notify_all()
            with self.gate:  # a pause that ends at once when the run closes
                self.gate.wait_for(lambda: self.closing, wait * random.uniform(0.7, 1.3))
            wait = min(wait * 1.7, 120)

    def text(self, tokens):
        """The answer itself: thinking and the closing marks cut away."""
        with self.words:
            raw = self.tokenizer.decode(tokens)
        if HEAD[1] in raw:
            raw = raw.rsplit(HEAD[1], 1)[1]
        return raw.split("<|end_message|>")[0].split("<|content_model_end_sampling|>")[0]

    def drain(self, patience=1500):
        """Refuses new requests and waits for the open ones. True if none is left."""
        with self.gate:
            self.closing = True
            self.gate.notify_all()
            if self.flying:
                print(f"waiting for {self.flying} open requests before the session closes", flush=True)
            return self.gate.wait_for(lambda: not self.flying, patience)

    def _leave(self):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if not self.drain():
            print("STILL OPEN: some requests never came back. The session is left alone, because closing it could bill them:", self.service.training_session_name, flush=True)
            return
        for step in (self.service.delete_training_session, self.service.close):
            try:
                step()
            except Exception as error:  # noqa: BLE001
                print("clean-up:", repr(error)[:200], flush=True)

    def __exit__(self, *_):
        self._leave()
        print("free run closed", flush=True)
        check("after")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--close")
    a = p.parse_args()
    if a.close:
        from fireworks.training.sdk import FireworksClient

        with FireworksClient(api_key=os.environ["FIREWORKS_API_KEY"], base_url=API) as c:
            c.delete_training_session(a.close if "/" in a.close else f"{account()}/trainingSessions/{a.close}")
    check("now")
