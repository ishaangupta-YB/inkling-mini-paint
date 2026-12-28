"""python -m pytest replicate/tests -q      No API key, no network once the tokenizer and recogniser are cached."""
import asyncio
import collections
import hashlib
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import s3_sft_data  # noqa: E402
import s5_rl  # noqa: E402
import s6_compare  # noqa: E402
from wcfw import advantages, freerun, task  # noqa: E402
from wcfw.reward import GroupJudge, combine, paint, read_ranking  # noqa: E402

GOOD = "wash vermilion 70 15 351 190 323 271 256 305 189 271 161 190 189 109 256 75 323 109\nstroke umber 3 70 10 256 322 246 370 266 425 252 475"


# ---- does our understanding of the blog's method reproduce the blog's own numbers? ----


def test_signed_advantages_reproduce_the_published_round_5():
    groups = json.load(open(HERE / "round05_numbers.json"))["groups"]
    ours = [advantages.signed(g["rewards"]) for g in groups]
    ours = [[0.0 if v == "cut_off" else a for a, v in zip(row, g["verdict"])] for row, g in zip(ours, groups)]
    flat, tokens = [a for row in ours for a in row], [t for g in groups for t in g["tokens"]]
    theirs = [a for g in groups for a in g["advantages"]]
    assert len(flat) == 384
    assert max(abs(a - b) for a, b in zip(advantages.scale_pushes(flat, tokens), theirs)) < 2e-4


def test_z_norm_is_the_blogs_formula():
    a = advantages.z_norm([1, 0, 0, -1])
    assert a == pytest.approx([1.2246, 0, 0, -1.2246], abs=1e-3)
    assert advantages.z_norm([4, 0, 0, -4]) == pytest.approx(a, abs=1e-3)  # the size of the liking is lost
    assert advantages.centered([1, 0, 0, -1], scale=4) == [0.25, 0, 0, -0.25]  # and here it is kept
    assert advantages.z_norm([0.3] * 8) == [0.0] * 8  # all alike: nothing to learn


def test_our_test_requests_are_the_blogs_to_the_letter():
    want = json.load(open(HERE / "heldout_request_hashes.json"))
    rows = task.rows("test", every_wording=False)
    got = {r["thing"]: hashlib.sha256((r["messages"][0]["content"] + "\n@@\n" + r["ask"]).encode()).hexdigest() for r in rows}
    assert got == want and len(got) == 34


# ---- splits ----


def test_splits_do_not_overlap_and_have_the_expected_size():
    parts = {s: task.things(s) for s in ("train", "dev", "test", "wide")}
    everything = [x for part in parts.values() for x in part]
    assert len(everything) == len(set(everything))
    assert len(parts["test"]) == 34 and len(parts["dev"]) == 40
    assert len(parts["wide"]) >= 90 and len(parts["train"]) >= 400
    assert "mug" in parts["train"] and "mug" not in task.things("train", strict=True)
    base, full = task.labels()
    assert len(base) == 359 and set(everything) <= set(full)


# ---- reading, painting, reward ----


def test_paint_accepts_repairs_and_refuses():
    ok = paint(GOOD)
    assert ok.ok and ok.slips == 0 and ok.steps == 2 and ok.image().size == (512, 512)
    assert paint(GOOD.replace("umber 3 70 10", "umber 3 70 210")).slips == 0.05  # a number off its scale is repaired
    assert paint(GOOD + "\nsparkle everywhere").slips == 0.10  # one unreadable line is left out
    assert not paint("I would love to paint a pig!").ok
    assert not paint("").ok and not paint(GOOD, ended=False).ok
    assert not paint("ellipse sky 80 10 256 256 256 256").ok  # floods the sheet
    assert not paint("ellipse sky 80 10 256 256 5 5").ok  # hardly touches it


def test_reward_orders_things_sensibly():
    ok, slip = paint(GOOD), paint(GOOD + "\nsparkle everywhere")
    assert combine(paint("nonsense"), 0.0, None) == 0
    assert 0 < combine(slip, 0.0, 0.0) <= combine(ok, 0.0, 0.0) < combine(ok, 0.5, 0.5) < combine(ok, 1.0, 1.0) == 1
    assert combine(ok, 0.8, None) == combine(ok, 0.8, 0.8)  # no judge: the recogniser carries the weight


def test_ranking_replies():
    assert read_ranking('Sure! {"ranking": [2, 1, 3], "unrecognisable": [3]}', 3) == [0.5, 1.0, 0.0]
    for bad in ("", None, "no json", '{"ranking": [1, 1, 2]}', '{"ranking": [1, 2]}', '{"ranking": "1,2,3"}'):
        assert read_ranking(bad, 3) is None


def test_group_judge_calls_once_and_survives_missing_tries_and_outages():
    calls = []

    async def ask(request, pictures):
        calls.append(len(pictures))
        return [float(p) for p in pictures]  # the "picture" is its own score, so a shuffled order must be undone

    async def broken(request, pictures):
        raise RuntimeError("503")

    async def run():
        judge = GroupJudge(ask, 4)
        got = await asyncio.gather(*(judge.rank("a", k, "Paint a pig.", p) for k, p in enumerate([0.1, None, 0.3, 0.9])))
        assert got == [0.1, None, 0.3, 0.9] and calls == [3]
        judge.hand_in("a", 0, "x", None)  # the same row again, first try failed: a new group
        got = await asyncio.gather(*(judge.rank("a", k, "x", p) for k, p in [(1, 0.2), (2, 0.4), (3, 0.6)]))
        assert got == [0.2, 0.4, 0.6] and calls == [3, 3] and not judge.groups
        alone = await asyncio.gather(*(judge.rank("b", k, "x", p) for k, p in enumerate([None, None, 0.5, None])))
        assert alone == [None] * 4 and calls == [3, 3]  # one picture: nothing to rank, no call
        out = GroupJudge(broken, 2)
        assert await asyncio.gather(out.rank("c", 0, "x", 1), out.rank("c", 1, "x", 2)) == [None, None]

    asyncio.run(run())


# ---- SFT rows and the comparison ----


def test_sft_rows_keep_only_clean_recognised_training_tries():
    base = dict(split="train", thing="ant", ask=task.asks("ant")[0], painted=True, read=1, slips=0.0, recognised=0.9)
    tries = [dict(base, reward=0.9, program="A"), dict(base, reward=0.9, program="A"), dict(base, reward=0.7, program="B"), dict(base, reward=0.6, program="C"), dict(base, reward=0.99, program="D", slips=0.05), dict(base, reward=0.99, program="E", painted=False), dict(base, reward=0.99, program="F", recognised=0.1)]
    rows = list(s3_sft_data.choose(tries, keep=2, floor=0.2))
    assert [r["messages"][-1]["content"] for r in rows] == ["A", "B"]
    assert [m["role"] for m in rows[0]["messages"]] == ["system", "user", "assistant"]
    with pytest.raises(SystemExit):
        list(s3_sft_data.choose([dict(base, split="test")], 2, 0.5))


def test_compare_sees_a_big_gain_and_doubts_a_small_one():
    rng = random.Random(0)
    make = lambda p: {f"t{i}": [float(rng.random() < min(1, max(0, p + rng.gauss(0, 0.25)))) for _ in range(8)] for i in range(34)}  # noqa: E731
    a, big, small = make(0.25), make(0.65), make(0.27)
    assert s6_compare.compare(a, big)["gain_95"][0] > 0
    r = s6_compare.compare(a, small)
    assert r["gain_95"][0] < 0 < r["gain_95"][1]


# ---- the whole loop: Fireworks' real recipe, the real tokenizer and renderer, our rollout; only the server is fake ----


class Done:
    def __init__(self, value):
        self.value = value

    def result(self, timeout=None):
        return self.value

    async def result_async(self, timeout=None):
        return self.value


class FakeServer:
    """Answers with one of a few programs, and records what the trainer is sent."""

    training_session_name = "accounts/test/trainingSessions/ts-test"
    training_session_id = "ts-test"
    run_id = "run-test"

    def __init__(self, tokenizer):
        self.tokenizer, self.rng, self.trained, self.steps, self.prompts, self.loaded = tokenizer, random.Random(0), [], 0, [], []
        self.made = {}
        self.replies = [GOOD, GOOD + "\nsparkle everywhere", "ellipse ochre 80 15 256 256 120 120", "ellipse rose 60 20 200 300 90 60\nellipse ink 80 5 230 290 6 6", "no thanks"]

    def create_lora_training_client(self, **kwargs):
        self.made = kwargs
        return self

    def create_sampling_client(self, model_path=None, base_model=None, tokenizer=None):
        return SimpleNamespace(close=lambda: None, deployment_sampler=SimpleNamespace(model=model_path, base_url="https://x", tokenizer=tokenizer, r3_store_id=None, drain_metrics=lambda: [], sample_with_prompt_tokens=self.answer))

    async def answer(self, prompt, **kwargs):
        self.prompts.append((list(prompt), kwargs))
        ids = self.tokenizer.encode(f"{self.rng.choice(self.replies)}<|end_message|><|content_model_end_sampling|>", add_special_tokens=False)
        return [SimpleNamespace(text="", full_tokens=list(prompt) + ids, prompt_len=len(prompt), finish_reason="stop", completion_len=len(ids), inference_logprobs=[-0.5] * len(ids), sampling_logprobs=[-0.5] * len(ids), logprobs_echoed=False, routing_matrices=None, top_sampling_references=None, sampling_mask_references=None, sample_extra_references=None)]

    def save_weights_for_sampler(self, name):
        return Done(SimpleNamespace(path=name))

    def save_state(self, name):
        return Done(SimpleNamespace(path=name))

    def load_state_with_optimizer(self, path):
        self.loaded.append(path)
        return Done(SimpleNamespace())

    def forward_backward(self, data, loss_fn, loss_fn_config=None):
        from fireworks.training import sdk

        self.trained.append((data, loss_fn, loss_fn_config))
        out = [{"logprobs": sdk.TensorData(data=[-0.5] * len(d.loss_fn_inputs["target_tokens"].data), dtype="float32", shape=[len(d.loss_fn_inputs["target_tokens"].data)])} for d in data]
        return Done(SimpleNamespace(metrics={"loss:sum": 1.0}, loss_fn_outputs=out))

    def optim_step(self, params, **kwargs):
        self.steps += 1
        return Done(SimpleNamespace(metrics={}))

    def close(self):
        pass


class StandIn:
    """In place of the image-text model (step 0 runs the real one): the more dark paint, the better recognised."""

    def __init__(self, name, labels):
        self.labels = set(labels)

    def score(self, pictures, things):
        assert all(t in self.labels for t in things)
        dark = [1 - sum(p.convert("L").resize((8, 8)).tobytes()) / (64 * 255) for p in pictures]
        return [{"margin": d, "recognised": round(min(1.0, 3 * d), 4), "read": int(d > 0.1), "top": t} for d, t in zip(dark, things)]


@pytest.mark.parametrize("judged", [False, True])
def test_the_whole_loop_runs_against_a_fake_server(tmp_path, monkeypatch, judged):
    loop = pytest.importorskip("training.recipes.experiment.async_rl_loop_serverless")
    from training.utils import load_tokenizer

    import wcfw.reward as reward

    tokenizer = load_tokenizer(task.TOKENIZER)
    server, asked = FakeServer(tokenizer), collections.Counter()

    def fake_judge(model, **_):
        async def ask(request, pictures):
            asked[request] += 1
            return [1 - i / max(1, len(pictures) - 1) for i in range(len(pictures))]

        return ask

    monkeypatch.setenv("FIREWORKS_API_KEY", "test-key")
    monkeypatch.setattr(loop, "_make_service", lambda *_: server)
    monkeypatch.setattr(loop, "_router_replay_enabled", lambda *_, **__: False)
    monkeypatch.setattr(reward, "openai_judge", fake_judge)
    closed, sessions = [], iter([[], [], [{"name": "ts-new", "baseModel": task.BASE_MODEL}]])
    monkeypatch.setattr(freerun, "open_sessions", lambda: next(sessions))
    monkeypatch.setattr(freerun, "close_session", closed.append)
    monkeypatch.setattr(reward, "Recogniser", StandIn)
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "rl"
    result = s5_rl.main(["--run-dir", str(run), "--smoke", "--init", "me/run-1/step-5", "--workers", "2"] + (["--judge", "--pay"] if judged else []))

    assert closed == ["ts-new"] and freerun.latest(run) == ("wc-state-step-2", 2)
    assert result["steps"] == 2 and server.steps == 2 and server.loaded == ["me/run-1/step-5"]
    assert server.made["training_tier"] == "free" and server.made["rank"] == 32 and server.made["base_model"] == task.BASE_MODEL
    tries = [json.loads(line) for line in open(run / "tries.jsonl")]
    training = [t for t in tries if not t["evaluation"]]
    assert len(training) == 2 * 2 * 4
    assert sum(t["evaluation"] for t in tries) == 3 * 4 * 2  # at the start, after update 1 and at the end: 4 things x 2 tries
    assert {t["thing"] for t in training} <= set(task.things("train")) and {t["thing"] for t in tries if t["evaluation"]} <= set(task.things("dev"))
    assert all((t["reward"] == 0) == (not t["painted"]) for t in tries)
    assert sum(asked.values()) == (4 if judged else 0)
    # what reached the trainer: clipped GRPO on the reply's tokens alone, advantages that sum to zero in a group
    data = [d for batch, name, _ in server.trained for d in batch]
    assert {name for _, name, _ in server.trained} == {"ppo"} and data
    prompt = tokenizer.decode(server.prompts[0][0])
    assert prompt.count("Thinking effort level: 0<|end_message|>") == 1 and prompt.endswith("<|end_message|><|message_model|><|content_text|>")
    assert server.prompts[0][1]["max_tokens"] == 640 and server.prompts[0][1]["temperature"] == 1.0
    for d in data:
        adv, mask = list(d.loss_fn_inputs["advantages"].data), list(d.loss_fn_inputs.get("loss_mask", d.loss_fn_inputs.get("weights", d.loss_fn_inputs["advantages"])).data)
        assert len(adv) == len(mask) > 500 and not any(adv[:500])  # nothing acts on the request


def test_sampling_script_paints_scores_and_goes_on_where_it_stopped(tmp_path, monkeypatch):
    import contextlib

    import s2_sample

    asked = []

    class Run(contextlib.AbstractContextManager):
        def sample(self, rows, k, max_tokens, threads):
            for row in rows:
                asked.append(row["thing"])
                yield row, [GOOD, ""][:k]

        def __exit__(self, *_):
            return None

    monkeypatch.setattr(s2_sample, "Recogniser", StandIn)
    monkeypatch.setattr(s2_sample, "CHUNK", 2)
    out = str(tmp_path / "{split}.jsonl")
    s2_sample.main(["--split", "test", "--k", "2", "--limit", "2", "--workers", "1", "--out", out], run=Run())
    got = s2_sample.main(["--split", "test", "dev", "--k", "2", "--limit", "3", "--workers", "1", "--out", out], run=Run())
    assert asked[:3] == ["crocodile", "cup", "diamond"] and len(asked) == 6
    assert [(r["tries"], r["things"], r["painted"]) for r in got] == [(6, 3, 0.5), (6, 3, 0.5)]
    assert json.loads(open(tmp_path / "test.jsonl").readline())["program"] == GOOD


def test_the_reply_is_opened_for_the_model_and_read_back():
    from training.utils import load_tokenizer

    from wcfw.opened import renderer_for

    tokenizer = load_tokenizer(task.TOKENIZER)
    opened = renderer_for(tokenizer, task.TOKENIZER, task.RENDERER)
    from training.renderer import get_text_content
    from training.utils.rl.rollout.renderer import model_input_to_token_ids

    messages = task.rows("test", every_wording=False)[0]["messages"]
    prompt = model_input_to_token_ids(opened.build_generation_prompt(messages))
    ids = tokenizer.encode(GOOD + "<|end_message|><|content_model_end_sampling|>", add_special_tokens=False)
    read = lambda x: get_text_content(opened.parse_response(x)[0])  # noqa: E731
    assert read(ids) == GOOD and opened.parse_response(ids)[1].is_clean and read(ids[:-2]) == ""
    # what SFT trains on is, token for token, what sampling produces
    whole, weights = opened.build_supervised_example([*messages, {"role": "assistant", "content": GOOD}])
    assert [t for c in whole.chunks for t in c.tokens] == prompt + ids and int(weights.sum()) == len(ids) + 2


def test_nothing_can_be_paid_by_accident():
    import calibrate_judge

    with pytest.raises(SystemExit):
        s5_rl.parse(["--run-dir", "x", "--judge"])
    with pytest.raises(SystemExit):
        calibrate_judge.main(["--judge", "x"])
    code = "".join(p.read_text() for p in HERE.parent.rglob("*.py") if "tests" not in p.parts)
    assert '"paid"' not in code and "deployment" not in "".join(l for l in code.splitlines() if "create" in l)
    assert s5_rl.config_of(s5_rl.parse(["--run-dir", "x"]), [{}]).training_tier == "free"


def test_calibration_counts_pairs(monkeypatch, tmp_path):
    import calibrate_judge as c

    assert c.agreement([4, -1, -1, 0], [0.9, 0.1, 0.5, 0.3]) == (4.0, 5)  # five pairs differ for the human, one is swapped
    assert c.agreement([1, 0], [0.5, 0.5]) == (0.5, 1) and c.agreement([1, 0], [None, 1]) == (0, 0)
    groups = [{"thing": "pear", "prompt": [{}, {"content": "Paint a pear."}], "completions": [GOOD] * 7 + ["no"], "meta": {"given": [1, 0, 0, 0, 0, 0, 0, 0]}}]
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs/round01.jsonl").write_text(json.dumps(groups[0]) + "\n")

    def judge(model):
        async def ask(request, pictures):
            assert request == "Paint a pear." and len(pictures) == 7
            return [0.5] * 7

        return ask

    monkeypatch.setattr(c.wcfw, "ROOT", tmp_path)
    monkeypatch.setattr(c, "openai_judge", judge)
    assert c.main(["--judge", "x", "--pay", "--workers", "1"]) == (0.5, 6)


def test_a_resumed_run_keeps_its_settings_but_not_the_old_machines_folder(tmp_path):
    (tmp_path / "args.json").write_text(json.dumps(vars(s5_rl.parse(["--run-dir", "/another/machine/rl", "--lr", "1e-5", "--updates", "77"]))))
    args = s5_rl.parse(["--run-dir", str(tmp_path), "--resume"])
    assert (args.run_dir, args.lr, args.updates, args.resume) == (str(tmp_path), 1e-5, 77, True)


def test_a_plain_kill_runs_the_clean_up():
    import os
    import signal

    before, closed = signal.getsignal(signal.SIGTERM), []
    try:
        with pytest.raises(KeyboardInterrupt):
            freerun.tidy_when_stopped()
            try:
                os.kill(os.getpid(), signal.SIGTERM)
                signal.pause()
            finally:
                closed.append(True)
    finally:
        signal.signal(signal.SIGTERM, before)
    assert closed


def test_a_stopped_sft_goes_on_from_its_last_save(tmp_path):
    import types

    import s4_sft

    args = types.SimpleNamespace(data="x.jsonl", run_dir=str(tmp_path), epochs=2, batch=16, lr=1e-4, rank=32, alpha=32, init="me/run-0/step-9", save_every=10)
    assert s4_sft.config_of(args).init_from_checkpoint == "me/run-0/step-9"  # a new round
    saves = {f"me/run-1/step-{n}": {"step": n, "cursor_state": {"data_consumed": n * 16, "resolved_ranges": [], "source_signature": None}} for n in (20, 40)}
    (tmp_path / "dataloader.json").write_text(json.dumps({"schema_version": 3, "checkpoints": saves}))
    config = s4_sft.config_of(args)
    assert config.init_from_checkpoint == "me/run-1/step-40" and config.training_tier == "free"


def test_the_rl_plan_is_free_and_saves_what_it_measures():
    import pipeline
    import s5_rl

    args = s5_rl.parse(["--run-dir", "x", "--init", "me/run-1/step-80", *pipeline.RL_PLAN])
    config = s5_rl.config_of(args, s5_rl.training_rows(args.updates * args.prompts, 0, False))
    assert config.training_tier == "free" and not args.judge and not args.pay
    assert args.updates * args.prompts * args.group == 20480 and config.max_rows == 2560
    assert args.eval_every % args.save_every == 0  # every update measured on dev can be chosen


def test_a_lost_connection_is_asked_again_and_other_errors_are_not():
    import asyncio

    import httpx
    import pytest

    from wcfw.rollout import patient

    seen = []

    async def shaky(error):
        seen.append(error)
        if len(seen) < 3:
            raise error
        return "painted"

    assert asyncio.run(patient(shaky, waits=(0, 0, 0))(httpx.ProxyError("503"))) == "painted" and len(seen) == 3
    for status, tries in ((429, 3), (503, 3), (400, 1)):  # busy: again; a wrong request: not
        seen.clear()
        error = RuntimeError("refused")
        error.final_status = status
        try:
            asyncio.run(patient(shaky, waits=(0, 0, 0))(error))
        except RuntimeError:
            assert status == 400
        assert len(seen) == tries
    seen.clear()
    with pytest.raises(ValueError):
        asyncio.run(patient(shaky, waits=(0, 0, 0))(ValueError("a real mistake")))
    assert len(seen) == 1


def test_a_new_sft_round_takes_weights_only():
    import s4_sft
    from training.utils.checkpoints import TrainingCheckpoints

    seen = {}
    real, TrainingCheckpoints.resume = TrainingCheckpoints.resume, lambda self, **kw: seen.update(kw)
    try:
        with s4_sft.weights_only():
            TrainingCheckpoints.resume(None, init_from_checkpoint="a/b/c", strict_resume=False)
        assert seen == {"init_from_checkpoint": "a/b/c", "strict_resume": False, "restore_optimizer": False}
    finally:
        TrainingCheckpoints.resume = real


def test_picking_wants_both_recognisers_and_lets_beauty_break_ties():
    import s3b_pick

    row = lambda thing, k, **kw: {"thing": thing, "ask": f"Paint a {thing}.", "program": f"p{k}", **kw}  # noqa: E731
    found = [row("house", 1, seen=0.9, beauty=4.0), row("house", 2, seen=0.88, beauty=6.0), row("house", 3, seen=0.2, beauty=9.0), row("house", 4, seen=0.5, beauty=4.0), row("boat", 5, seen=0.1, beauty=9.0)]
    picked = list(s3b_pick.pick(found, keep=2, floor=0.3, weight=0.5))
    assert [r["program"] for r in picked] == ["p2", "p1"]  # beauty decides a near-tie, never rescues an unreadable picture
    held = [{"thing": "crocodile", "ask": "x", "painted": True, "recognised": 0.9, "reward": 0.9, "reply": "r"}]
    import pytest

    with pytest.raises(AssertionError):
        s3b_pick.propose(held, 4, 0.1)


def test_taste_wants_both_recognisers_and_only_nudges_with_beauty():
    from wcfw.reward import Taste

    usual = Taste.USUAL
    assert Taste.blend(0.6, usual) == 0.6 and Taste.blend(0.6, usual + 0.35) > 0.6 > Taste.blend(0.6, usual - 0.35)
    assert Taste.blend(0.9, usual - 0.35) > Taste.blend(0.6, usual + 0.35)  # a clear picture beats a merely pretty one
    assert Taste.blend(0.0, usual - 1) == 0.0 and Taste.blend(1.0, usual + 1) == 1.0


def test_the_second_rl_plan_is_free():
    import pipeline
    import s5_rl

    args = s5_rl.parse(["--run-dir", "x", "--init", "me/run-1/step-80", *pipeline.RL2_PLAN])
    config = s5_rl.config_of(args, s5_rl.training_rows(args.updates * args.prompts, args.seed, False))
    assert config.training_tier == "free" and args.taste and not args.judge and not args.pay and config.max_rows == 1920
