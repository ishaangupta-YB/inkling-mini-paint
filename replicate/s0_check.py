"""Step 0: does everything work on this machine? No API key, no cost, about a minute.

    python replicate/s0_check.py

Paints four programs, scores them with the reward's recogniser, prints one training request and its token count.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from wcfw import task  # noqa: E402
import wcfw  # noqa: E402
from wcfw.reward import REWARD_MODEL, Recogniser, combine, paint  # noqa: E402

SAMPLES = {  # three small programs that paint, and one reply that is no program
    "hot air balloon": "wash vermilion 70 15 351 190 323 271 256 305 189 271 161 190 189 109 256 75 323 109\nwash umber 80 12 236 345 276 345 270 380 242 380\nstroke umber 3 70 10 220 295 240 345\nstroke umber 3 70 10 292 295 272 345",
    "sun": "ellipse lemon 90 10 256 256 90 90\nstroke ochre 10 80 10 256 130 256 70\nstroke ochre 10 80 10 256 382 256 442\nstroke ochre 10 80 10 130 256 70 256\nstroke ochre 10 80 10 382 256 442 256\nstroke ochre 10 80 10 167 167 125 125\nstroke ochre 10 80 10 345 345 387 387\nstroke ochre 10 80 10 345 167 387 125\nstroke ochre 10 80 10 167 345 125 387",
    "snowman": "ellipse sky 25 10 256 350 100 90\nellipse sky 25 10 256 200 70 62\nellipse ink 90 5 232 185 7 7\nellipse ink 90 5 280 185 7 7\nstroke coral 8 90 5 256 205 300 215",
    "pig": "I would love to paint a pig!",
}

if __name__ == "__main__":
    out = wcfw.ROOT / "runs/check"
    out.mkdir(parents=True, exist_ok=True)
    recogniser = Recogniser(REWARD_MODEL)
    for thing, program in SAMPLES.items():
        p = paint(program)
        if p.ok:
            (out / f"{thing.replace(' ', '-')}.png").write_bytes(p.png)
            r = recogniser.score([p.image()], [thing])[0]
            print(f"{thing:16} painted {p.coverage:5.1%} of the sheet | first guess {r['top']!r:18} margin {r['margin']:+.2f} -> recognised {r['recognised']:.2f} -> reward {combine(p, r['recognised'], None):.3f}")
        else:
            print(f"{thing:16} not painted ({p.why}) -> reward {combine(p, 0, None)}")
    for split in ("train", "dev", "test", "wide"):
        print(f"{split:6} {len(task.things(split)):4} things, {len(task.rows(split)):4} wordings")
    try:
        from training.utils import build_renderer, load_tokenizer
        from training.utils.rl.rollout.renderer import model_input_to_token_ids

        tokenizer = load_tokenizer(task.TOKENIZER)
        renderer = build_renderer(tokenizer, task.TOKENIZER, task.RENDERER, load_image_processor=False)
        ids = model_input_to_token_ids(renderer.build_generation_prompt(task.rows("test")[0]["messages"]))
        print(f"\nOne request is {len(ids)} tokens. Its end, as the model sees it:\n...{tokenizer.decode(ids)[-260:]}")
    except ImportError:
        print("\n(Fireworks' cookbook is not installed in this environment: run bash replicate/setup.sh)")
    print(f"\nPictures are in {out}")
