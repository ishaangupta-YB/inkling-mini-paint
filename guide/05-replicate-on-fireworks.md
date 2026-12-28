# 5. Replicate it on Fireworks AI, and try to beat it

> **28 December: it has run.** The result is a tie with the blog, 63.5% against 63.7%: [report](../results/REPORT.md). The way there differed from the plan below: one round of learning from its own best tries became three, the RL run planned here (`pipeline.py rl`) did not learn, and a second one with many small updates and a better judge (`pipeline.rl2()`) did. `pipeline.py finish2` made the final test.

**Status, measured on the live service on 26 December 2026:**

- The untrained model scores **0.2353** on the blog's test. The blog reports 0.2341. The pipeline matches. On the 93 extra things it scores 0.1801.
- The training data is ready: 715 examples from 6,992 tries.
- Fireworks' own books show **$0** after 10 million tokens.
- The kit needs no GPU and no image training. Painting and scoring run on an ordinary CPU.

This guide was written before the training; section 5.6 keeps the guesses as they were.

---

## 5.1 Is it really free?

Yes, if you stay inside the line Fireworks draws ([their page](https://docs.fireworks.ai/fine-tuning/training-api/free-training)):

| Free | **Not** free |
|---|---|
| Training tokens of a run started with `training_tier="free"` | Any run started without it (the default is paid) |
| Sampling from **that run's own checkpoints while it is open** | Sampling the plain base model |
| Saving checkpoints | Sampling a checkpoint after its run has closed |
| | Chat with any model, including an AI judge |
| | Deployments: billed by the hour, used or not |

The trap is evaluation: the obvious way to test the base model, or your finished model, is billed. The kit avoids it. It opens a free run, takes a snapshot *of that run* (with zero training it is exactly the base model), samples it, and closes the run. All of this lives in one file, [`wcfw/freerun.py`](../replicate/wcfw/freerun.py).

**Safety catches in the kit:**

- Every run is created with the free tier written into the code. If Fireworks refuses, the kit stops; it never retries as paid. A test checks this.
- The optional AI judge is the only paid part. It does nothing unless you add `--pay`.
- `python replicate/bill.py` prints what Fireworks says you have spent, and anything left open.

**A second belt, worth two minutes:** set a low monthly spend limit in the [Fireworks console](https://app.fireworks.ai/settings/billing). The account's limit was practically infinite when I looked.

**The price of free** is patience: one run at a time, behind paying customers, with a lower rate limit. The offer can end; before a long run, check that the page still says so.

## 5.2 What can go better than in the blog

| | The blog | This kit | Why |
|---|---|---|---|
| **What gets trained** | Attention only | Attention **and the experts** ([Fireworks' LoRA for Inkling 2](https://docs.fireworks.ai/models/serving-compatibility.md)) | The model makers' own study found attention-only LoRA clearly weaker, also in RL |
| **Things to paint** | 225, each about 4 times by round 20 | **429**, in several wordings | Small prompt pools saturate early |
| **Reward** | A judge's score, on a curve, in 7 levels | A **graded recogniser score** | Finer, and it asks directly for what the test measures |
| **Freshness** | 6 updates per batch of samples | **1 update per batch** | Learn from current mistakes |
| **Test** | 34 things, looked at after nearly every round | **Dev** set to look at; the 34 opened **once**; **93** more things | Small gains become visible; the test stays honest |
| **Examiner** | SigLIP2 | The same, **never** in the reward, which uses another model (CLIP) | Never train against your own exam |

The evidence for each comes from *other* tasks ([notes with sources](../research_notes/Inkling%202%20watercolor%20RL%20explained/rl_methods_and_related_work.md)).

## 5.3 The run, in three commands

```bash
bash replicate/setup.sh && source .venv/bin/activate
```

```bash
export FIREWORKS_API_KEY="fw_..."
```

```bash
python replicate/pipeline.py prepare
```

```bash
python replicate/pipeline.py train
```

```bash
python replicate/pipeline.py finish
```

Each step is recorded in `results/state.json`. After a crash, a time limit or a stop, the same command goes on where it stopped: RL loses at most the last 10 updates. To go on from another machine, commit first; git keeps `results/` and the small files in `runs/` that a restart needs. Checkpoints stay on Fireworks for about 30 days.

| Phase | Step | What happens | Tries | Time |
|---|---|---|---|---|
| **prepare** | wordings | Inkling writes fuller requests for the 297 extra things | 610 short texts | ~10 min |
| | baseline | The untrained model on test, dev and wide | 1,368 | ~20 min |
| | raw | 8 tries at every training request | 6,992 | 1¾ h |
| | sft_data | Keeps the best two clean, recognisable tries of each: **715 examples** of 290 things → `replicate/data/sft.jsonl` | | seconds |
| **train** | sft | Teaches the model its own best tries; two passes | | ½ to 1 h |
| | smoke | Two tiny RL updates as a rehearsal | 40 | ~10 min |
| | rl | **120 updates**, 16 requests × 8 tries; dev check every 10 | 17,440 | 3 to 6 h |
| **finish** | choice | Measures the three best updates again on dev | 960 | ~20 min |
| | final | Opens the test, once, with 24 tries a thing. Also the SFT model, for comparison | 4,200 | ~45 min |
| | report | `results/REPORT.md` with error bars | | seconds |

`prepare` is **done**; its times are measured. The others come from a measured 1½ to 2 tries a second and about 3 minutes to open a free run; training speed is an estimate. At busy hours it can take much longer.

The steps also exist one by one (`s0_check.py` to `s6_compare.py`); each file begins with how to use it.

## 5.4 What the steps do, in plain words

1. **Wordings.** "Paint a lighthouse" becomes "Paint a white lighthouse with red stripes, seen from the side…". More and richer requests mean more to learn from.
2. **Baseline.** Without it no later number means anything.
3. **Best of 8 → SFT.** The model paints everything 8 times. Its lucky hits become its textbook. After this nearly every program should be valid. The blog did this by copying 111 example paintings; we skip those, so our model gets no hand-drawn style from them, but anyone can rerun every step.
4. **RL.** For each request: eight tries, a score for each, advantage = (score − group average) ÷ 0.25, nudge. The score: 0 if nothing was painted, otherwise how far the right name is ahead of the best wrong name, for the picture *and* its mirror image, minus a small fine for sloppy programs.
5. **Choice.** The best update is picked on dev things, never on the test.
6. **Final.** The test is opened once.

## 5.5 What the live service taught us

- **The reply must be opened for the model.** The blog's sampler wrote the first two header tokens of each reply. Without them Inkling starts to *think*, even at "effort 0", and runs out of tokens: 11 of 12 tries painted nothing. With them it paints. Fireworks' standard renderer does not do this; `wcfw/opened.py` does. Had we skipped the baseline, RL would have trained on empty replies for hours.
- **71% of the untrained tries paint** (the blog: 79%). The rest are mostly cut off at the token limit. This is the first thing SFT should repair.
- **Fuller requests are harder at first.** On the training requests, 61% of the tries painted and 9.5% were named correctly among more than 600 names. Many of the rest are close calls, such as a turnip read as a radish. So the examples for SFT are chosen by a graded score, not by right or wrong.
- **The free tier limits the request rate.** The SDK waits and retries; you only see it in the clock.

## 5.6 What to expect, honestly

| Point | Untrained | My guess | Reason |
|---|---|---|---|
| After SFT, blog's test | 0.24 | 0.30 to 0.45 | Valid programs alone give about 0.33; the examples are good, not great |
| After RL, blog's test | 0.24 | 0.55 to 0.75 | The blog reached 0.64; we train more layers on more things with a more direct reward |
| Painted | 0.71 | above 0.97 | The blog reached 0.99 |

These are guesses, not measurements. RL can also fail: the reward rises while the pictures get odd, or nothing moves because the learning rate is off. **Success is not "my number is above 0.637".** With 34 things the uncertainty is several points. Success is a gain over your own baseline whose interval excludes zero, on the 34 **and** on the 93.

**While RL runs, watch** (`runs/rl/metrics.jsonl`, `runs/rl/tries.jsonl`):

| Number | Healthy | Worrying → what to do |
|---|---|---|
| `eval/read` on dev | Rises over 20–40 updates | Flat after 60 → new run with `--lr 1e-4` |
| `eval/painted` | Above 0.95 | Falls → stop; new run with `--lr 1e-5` |
| Reward of the tries | Rises together with dev | Rises while dev is flat → it memorises or cheats: look at the pictures |
| **Your eyes**, 20 paintings now and then | Better *and* varied | High scores, odd pictures → the reward is being gamed |

`eval/read` uses the reward's recogniser, so it is not the same number as the final examiner's.

## 5.7 After the first run

Change **one thing at a time**, and compare on dev.

| # | Run | Question |
|---|---|---|
| A | the pipeline as it is | Does it match the blog? |
| B | `--lr 1e-4`, then `1e-5` | Is the step size right? |
| C | `--advantage z_norm` | Textbook advantage or ours? |
| D | `--group 16` | Do larger groups help? |
| E | `--updates 400` | Where is the ceiling now? |
| F | `--judge --pay` (**billed**) | Does taste cost recognisability? First test the judge: `calibrate_judge.py`. 0.50 is a coin; the recognisers reach 0.61–0.65 |

Then, with more work: **look and repaint** (show the model its painting; begin with SFT on pairs of bad first try → good second try), and **their style** (their published paintings as examples; the dataset states no licence, so ask first).

## 5.8 When something breaks

| Symptom | Likely cause |
|---|---|
| `The free tier said no (PAYMENT_METHOD_REQUIRED)` | Add a payment method in the console. The run stays free |
| `… (FREE_TIER_CONCURRENCY_LIMIT)`, or "holds the one free slot" | An old run is open: `python replicate/bill.py`, then `--close` it |
| Everything paints nothing | The reply is not being opened: see 5.5 |
| Opening a run takes minutes | Normal on the free tier; longer when the pool is full |
| `nothing to resume` | The run stopped before its first save (update 10): delete its folder and start again |
| `eval/failed` is 1 | The dev check crashed but training went on; the log has the reason |

More: [Fireworks' troubleshooting table](https://docs.fireworks.ai/fine-tuning/training-api/serverless.md#troubleshooting).

Next: [other uses and how to take it further](06-use-cases-and-ideas.md).
