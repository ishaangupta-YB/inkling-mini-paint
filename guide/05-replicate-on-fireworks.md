# 5. Replicate it on Fireworks AI, and try to beat it

The short version:

- **Fireworks can train this exact model, Inkling 2 Small, and does it [for free](https://docs.fireworks.ai/fine-tuning/training-api/free-training.md)**: training tokens and the sampling done during a run cost $0 on the free tier. One free run at a time, on spare capacity, so it may be slow.
- **You need no GPU.** Painting and scoring run on a laptop.
- **You need no image training.** The part that earned the result is text in, text out.
- The kit in [`replicate/`](../replicate) is ready: the blog's own renderer, prompts and test, plugged into Fireworks' own GRPO recipe. 14 tests pass here, including the whole loop against a fake server.

> **What I could not do:** run it for real. I have no Fireworks key, so nothing below has touched the live service. The smoke test in step 5 exists to find surprises in minutes instead of hours. And no result is promised: I explain why each change *should* help, and how you find out.

Facts about Fireworks were read from their docs and cookbook on 26 December 2026. Prices and free offers change; check before you spend.

---

## 5.1 Why this can be better than the original

| | The blog | This kit | Why |
|---|---|---|---|
| **What gets trained** | Attention only; experts frozen | Attention **and the experts** (Fireworks' [LoRA for Inkling 2](https://docs.fireworks.ai/models/serving-compatibility.md) covers both) | The model makers' own study found attention-only LoRA clearly weaker, also in RL |
| **Things to paint** | 225, each about 4 times by round 20 | **433**, in 470 wordings; about 890 wordings after `--expand` | Small prompt pools saturate early |
| **Reward** | A judge's score, on a curve, in 7 levels | A **graded recogniser score**, plus an optional **full ranking** by a judge | Finer differences, and "recognisable" is now asked for directly |
| **Freshness** | 6 updates per batch of samples | **1 update per batch** | Learn from current mistakes |
| **Test** | 34 things, looked at after nearly every round | A **dev** set to look at; the 34 opened **once**; plus **97** more things | Small gains become visible, and the test stays honest |
| **Examiner** | SigLIP2 (not in the main reward) | SigLIP2 **never** in the reward; the reward uses a different model (CLIP) | Never train against your own exam |

I ordered these by how much evidence there is. The evidence comes from *other* tasks ([notes with sources](../research_notes/Inkling%202%20watercolor%20RL%20explained/rl_methods_and_related_work.md)); none was measured on this one.

---

## 5.2 Set up (once)

You need Python 3.11+, git, about 5 GB of disk, and a Fireworks account. They ask for a payment method even for the free tier. Make an [API key](https://app.fireworks.ai/settings/users/api-keys).

```bash
bash replicate/setup.sh
```

```bash
source .venv/bin/activate
```

```bash
export FIREWORKS_API_KEY="fw_..."
```

Never put the key in a file you commit.

## Step 0. Does it work here? (free, no key)

```bash
python replicate/s0_check.py
```

It paints four programs, scores them, and prints the exact request the model will see (about 575 tokens). Open `runs/check/`. Then run the toy, and read its code beside [guide 1](01-rl-from-zero.md):

```bash
python learn/toy_grpo.py
```

## Step 1. The requests

```bash
python replicate/s1_prompts.py --expand
```

Asks Inkling to write three fuller wordings for each of the 305 extra things ("a red lighthouse seen from the side, with…"), then writes the request files. Costs a few cents. **Read twenty of them** in `replicate/data/extra_views.json` and delete bad ones: junk requests teach junk. Without `--expand` it also works, with bare names.

## Step 2. The baseline: reproduce 0.234

**Always measure the untrained model first**, with your own pipeline.

```bash
python replicate/s2_sample.py --split test --k 8 --examiner test --out runs/base-test.jsonl --pictures runs/base-test
```

```bash
python replicate/s2_sample.py --split wide --k 8 --examiner test --out runs/base-wide.jsonl
```

```bash
python replicate/s2_sample.py --split dev --k 8 --examiner test --out runs/base-dev.jsonl
```

**Gate.** The first number should land near **0.234** (the blog's three runs: 0.239, 0.232, 0.232). Between 0.18 and 0.30 is fine. Far outside means something differs, usually the prompt format. Stop and look at the replies before going on.

One known difference: the blog started the model's reply *for* it (two header tokens); on Fireworks the model writes them itself.

**Two free ideas to test now**, because they need no training:

- **Let it think.** The blog switched reasoning off. Try `--renderer inkling2 --max-tokens 8000 --k 4` on `dev`. If planning the geometry first helps a lot, you have learned something the blog did not know. It costs more tokens.
- **Best of 8.** What if a recogniser simply picks the best of 8 tries? That is the number training has to beat at equal cost.

## Step 3. Raw material: the model's own best tries

```bash
python replicate/s2_sample.py --split train --k 16 --out runs/base-train.jsonl
```

```bash
python replicate/s3_sft_data.py runs/base-train.jsonl --keep 2 --out runs/sft.jsonl
```

About 7,500 tries (about 14,000 after `--expand`), then keep at most two per request: recognised, no repair needed. This does what the blog's stage 1 did, *without* the example paintings. You give up their hand-drawn style and gain a clean, reproducible start.

**Look at 30 of the kept paintings.** You are about to teach these.

## Step 4. SFT

```bash
bash replicate/s4_sft.sh runs/sft.jsonl 2
```

Fireworks' own recipe: LoRA rank 32, learning rate 1e-4, two passes. Watch the loss: it should fall quickly, then flatten. When it ends, note two lines from the output:

- the last checkpoint, `<account>/<run-id>/step-N`: step 5 starts from it;
- the training session, `accounts/<account>/trainingSessions/<id>`: delete it, or it blocks your one free slot. Checkpoints survive for about 30 days.

```bash
cd third_party/cookbook/training && python -m examples.sft.train_sft_serverless --delete-session accounts/<account>/trainingSessions/<id>
```

## Step 5. RL

First two tiny updates, to see that everything connects:

```bash
python replicate/s5_rl.py --run-dir runs/smoke --smoke --init <account>/<run-id>/step-N
```

Delete that session as above. Then the real run: 120 updates, 16 requests × 8 tries each.

```bash
python replicate/s5_rl.py --run-dir runs/rl-a --init <account>/<run-id>/step-N
```

120 updates of 128 tries is about the blog's number of updates (121 up to round 20), but every one on fresh samples.

**What to watch.** `runs/rl-a/metrics.jsonl` holds every number, `tries.jsonl` every single attempt.

| Number | Healthy | Worrying → what to do |
|---|---|---|
| `eval/read` (dev, every 10 updates) | Rises over 20–40 updates | Flat after 60 → learning rate ×2 |
| `eval/painted` | Above 0.95 | Falls → learning rate ÷2; the language is breaking |
| Mean reward of tries | Rises faster than dev | Rises while dev is flat → it memorises or exploits; look at pictures |
| Share of groups that are all alike | Under a third | High → variety is dying; stop earlier |
| **Your own eyes**, 20 paintings every 20 updates | Better *and* varied | High scores, odd pictures → the reward is being gamed |

The step-0 evaluation measures the SFT model itself, so you see what SFT alone gave. The blog never measured that.

## Step 6. Add taste, if you want it

The recogniser asks "can you tell what it is?", not "is it nice?". For taste, add a judge that ranks the eight tries. First check that it agrees with people, on the blog team's 640 published votes:

```bash
python replicate/calibrate_judge.py --judge accounts/fireworks/models/kimi-k3p1-pro --groups 20
```

0.50 is a coin toss; the recognisers alone reach 0.61–0.65. Take a judge only if it is clearly above that. Try a cheaper one too (Fireworks also lists `deepseek-v4p1-flash-1017` for vision). Then:

```bash
python replicate/s5_rl.py --run-dir runs/rl-b --init <account>/<run-id>/step-N --judge
```

## Step 7. Open the test. Once.

Choose the update with the best **dev** result. Every update left a snapshot named `<account>/<run-id>/wc-step-K`; the last one is in `runs/rl-a/result.json`.

```bash
python replicate/s2_sample.py --split test --k 24 --examiner test --checkpoint <account>/<run-id>/wc-step-K --out runs/rl-test.jsonl --pictures runs/rl-test
```

```bash
python replicate/s6_compare.py runs/base-test.jsonl runs/rl-test.jsonl
```

Same for `wide`. `--k 24` equals the blog's three seeds of 8. **Success is not "my number is above 0.637".** With 34 things the uncertainty is several points. Success is: a gain over your own baseline whose interval excludes zero, on `test` *and* on `wide`.

---

## 5.3 What it costs

Measured: a request is about 575 tokens; a painting averages about 215. Prices for Inkling 2 Small per million tokens: $0.30 in ($0.03 cached), $1.00 out, $1.50 trained.

| Step | Tries | Free tier | Paid tier |
|---|---|---|---|
| Baselines (test, wide, dev) | 1,368 | not free: about $0.50 | $0.50 |
| Raw material for SFT | 7,520 to 14,300 | not free: $3 to $6 | $3 to $6 |
| SFT, 2 passes | — | **$0** | about $2 |
| RL, 120 updates + dev checks | 17,440 | **$0** | about $25 |
| Judge, 1,920 rankings | — | billed in any case | *rough guess* $10 to $60, depending on the model |
| Final tests, base and trained | about 6,300 | not free: about $2.50 | $2.50 |

**So a full run without a judge costs under $10 on the free tier and about $35 on the paid one.** The judge can become the largest item: the calibration run shows you its real price per call. I could not measure speed; free runs wait behind paid ones.

---

## 5.4 The order of experiments

Change **one thing at a time**, compare on `dev`, write it down. This order puts the best-supported ideas first.

| # | Run | Question |
|---|---|---|
| A | Steps 2–5 as above | Does the pipeline work and match the blog? |
| B | A with `--lr 1e-4`, then `1e-5` | Is the step size right? Fireworks trains more layers, so the blog's 2e-5 need not fit |
| C | A with `--advantage z_norm` | Textbook advantage or ours? |
| D | Best of A–C, with `--judge` | Does taste cost recognisability? |
| E | Best so far, `--group 16` | Do larger groups help *after* adding prompts? |
| F | Best so far, `--updates 400` | Where is the ceiling now? |

Then, with more work:

- **Look and repaint.** Show the model its painting and let it write a new program. Fireworks' renderer supports images for Inkling 2; `examples/rl/visual_toolbench` in their cookbook is a working multi-turn example. Begin with SFT on pairs (bad first try → good second try), as RefineSVG did; without that, RL on the second look gave little, there and in the blog.
- **Their style.** Fine-tune on the blog's best published paintings to get the hand-drawn look. Their dataset states no licence, so ask the author first if you plan to publish.

---

## 5.5 When something breaks

| Symptom | Likely cause |
|---|---|
| Everything paints nothing | Wrong renderer: it must be `inkling2_disable_thinking`. Look at `reply` in the output file |
| HTTP 429, "maximum concurrent … runs" | An old session holds your free slot: delete it |
| Creating the run waits or says "out of capacity" | The shared pool is full. Wait, or use `--tier paid` |
| `No committed cursor for …` | `--init` must be a *training* checkpoint (`step-N`), not a sampler snapshot |
| Rank mismatch on `--init` | SFT and RL must use the same `--rank` (32) |
| Very slow scoring | Another program is using your CPU, or `--recogniser` is a large model. The default takes about 0.1 s a picture |
| `eval/failed` is 1 | The evaluation crashed but training went on; the log has the reason |

More: [Fireworks' troubleshooting table](https://docs.fireworks.ai/fine-tuning/training-api/serverless.md#troubleshooting).

Next: [other uses and how to take it further](06-use-cases-and-ideas.md).
