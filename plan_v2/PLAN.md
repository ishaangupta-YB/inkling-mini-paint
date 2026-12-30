# Version 2: a model with real taste in watercolor

Written 30 December 2026, after version 1 ended (63.5% on the blog's 34 things, the blog 63.7%). Everything marked **measured** was run on that day; the scripts are in `probes/`, the numbers in `evidence/`.

## The decision

**Start a new training run from the untrained Inkling 2 Small, in a new paint language: JavaScript with p5.brush 1.1.4.** Keep the version 1 model; do not train it further for this goal.

| Why | Evidence |
|---|---|
| The old language is the ceiling: flat ovals and washes, 12 pigments | `evidence/old_trained_vs_new_engine_untrained.jpg` |
| The old adapter only knows the old language | It was trained on nothing else |
| The old reward was used up: from update 66 to 120 it rose while the outside examiner stood still | `results/REPORT.md` |
| The untrained model already writes the new language | **Measured:** 31 of 32 programs ran, thinking off, median 3,800 tokens. Version 1 needed SFT to get there |
| Studies advise a fresh start when reward and prompts change; no direct test exists | `evidence/rl_methods.md`, section 7 |

**What this does not show:** that the new engine already looks better. On the same 20 requests two AI judges prefer the *old trained* model by 0.10 (95% 0.04 to 0.16), on "convincing watercolor" too. They seem to like clean, graphic pictures. So phase 1 is people's votes, not training.

## What we learn from Paint-RL (OpenVerify, 23 December 2026)

What it does: Inkling writes p5.brush code, a browser paints it, and the same model judges it. 8 requests x 5 tries, 800 updates, LoRA rank 32, learning rate 4e-5, thinking effort 0.7. Every pair in a group is compared, on 3 criteria, 4 times with the order swapped: 120 judge calls a group. The grade is not the letter the judge says but the average over the probabilities of 20 letters.

| Take over | Avoid |
|---|---|
| Probability-weighted grades: no ties (their plain judge tied in 61% of groups late in training) | Judge = painter = one family: it can agree with its own habits |
| Three separate criteria: subject, paint, composition | No human ever checked the result; the outside score is another AI's |
| Compare within the group, both orders | Tested on new *wordings*, but every subject was in training |
| p5.brush with a short allowlist | 19 single subjects only: no scenes, no two things |
| Small gate for "runs" and for length | Trained model best of 10 beside Claude Opus 5.6 best of 1: not a fair match |
| Long training: their curve still rose after 600 updates | The gain over a plain judge mixes three changes (pairs, 20 levels, 8 times the calls) |

The repository has **no licence**: use the ideas, write our own code and our own system prompt. The `llm-verifier` package is MIT.

## Version 1's shortcomings and the fix

| Shortcoming | Fix |
|---|---|
| Crude paint language | p5.brush, frozen at 1.1.4 (3.3.2 was slower here and paints differently) |
| CLIP reward: agrees with people on 60 to 62% of pairs | **Measured:** GLM 5.3 Flash + DeepSeek V4.1 Flash + CLIP-L: 67.9%, +5.7 points on CLIP-L (95% +2.0 to +9.3). To be checked again on new-style paintings |
| Taste was a bolt-on (LAION score) | Your votes decide the judges, their questions and their weights |
| Nobody looked at the pictures systematically | Blind votes before, during and after |
| Only single objects | Four levels: thing; thing in a setting; two things; light, mood, counting, space |
| Weak at animals and detail | More animals and detailed things in training |
| 120 updates | 300, stopping earlier if the outside examiner stops rising |
| Checkpoints feared lost after 30 days | **Measured:** both the promoted model (`load_adapter`) and the training checkpoint (`load_state`) load back into a free run. Promote every milestone |

## What it costs

| Part | Where | Cost |
|---|---|---|
| Training and the tries | Fireworks free tier, own open run | $0. Books after all probes: $0 |
| Painting | This machine's CPU | $0. **Measured:** about 1 to 2 s a painting with 4 at a time |
| Judging during RL | Nexus Pro, included usage ($40 a month, then it pauses) | Nothing extra. **Measured:** about $0.00006 a call; the whole run about $7 of the $40 |
| Judging on the free tier instead | | Not possible: **measured** 0.1 to 0.2 image calls a second, against 9 on Nexus |

**Settled, 30 December 2026:** the project owner states that they have Fireworks' permission to use Nexus in any way for this project. That covers scoring images as the RL reward and making teacher examples. No email to Fireworks is needed. The spending limits stay: included usage only, stop at $25 a month, never switch to billed calls without asking.

## The phases

### 0. Build (about half a day, no training)
- Renderer: own harness around p5 1.11.3 + p5.brush 1.1.4, offline browser, 60 s limit, retry once. A crash of ours is *left out*, never scored 0.
- Own system prompt: strict allowlist, 512 x 512, no text functions.
- Subjects split **before** any prompt is written: about 600 train, 40 dev, 100 test, no near-twins. Sources: our 429 things, QuickDraw (CC BY 4.0), THINGS names. The National Gallery's 16,766 open watercolors have descriptions that can inspire scenes.
- Also keep the blog's 34 things as a bridge to version 1.
- Baseline: 40 dev prompts x 8, thinking off. Try thinking effort 0.2 as well: at 0.9 all 32 tries hit the 8,192-token limit.

### 1. Your taste (you: about 45 minutes)
- A private voting page: two paintings, same request, "which is better?". 300 pairs: new engine, old model, and the strong open models.
- Half the requests choose judges, questions and weights; the other half checks them.
- **Gate:** the judge team must agree with you on at least 65% of the checking half and beat CLIP-L with an interval above zero. Count how often it prefers flat and clean where you prefer painterly. If it fails, rewrite the questions or show the judge examples of what you like. Do not start RL.

### 2. Rehearsal (about half a day)
- 20 updates each at learning rate 5e-5 and 1e-4, same prompts. Look at 40 paintings from each. Keep the better one.

### 3. RL (about 1½ to 2 days of clock time, runs by itself)
- **8 requests x 8 tries, 300 updates = 19,200 tries.** LoRA rank 32, learning rate from phase 2, thinking off, clipping 0.20 down and 0.28 up (it stopped collapse in a drawing study).
- Reward = runs? x (subject 0.4 + paint 0.3 + appeal 0.3, weights from your votes) x a small bonus for being unlike its siblings. Advantage = reward - group mean, divided by a fixed number, never by the group's spread.
- Save every 5 updates, promote every 50. Every 20 updates: 40 dev prompts x 4, scored by an **outside examiner that is never in the reward** (Qwen4-Max or Kimi K3.1 Pro) and by SigLIP2, plus 20 paintings to look at.
- **Stop or change the judge** if the examiner is flat for 60 updates while the reward rises, if fewer than 90% run, or if siblings look alike.

### 4. The honest test (you: about 45 minutes, plus friends if possible)
- Choose the update on dev. Then open 100 unseen subjects once.
- Blind pairs against: the untrained model, version 1, MiniMax M4, Kimi K3.1 Pro, Qwen4-Max, and Claude Opus 5.6. Same system prompt, **same number of tries for everyone**: best of 1, and best of 8 picked by the same judge.
- About 200 votes per opponent show a 60:40 win; a 55:45 win needs about 780.
- **What we may say:** "preferred over X in Y% (interval) of blind pairs". Not "state of the art in art": no watercolor-by-code leaderboard exists. On a public SVG board the untrained model is number 28 (1117; the leader 1568).

### 5. After that, one at a time
1. **Look and repair:** show the model its painting, let it fix it. Studies find modest gains, most when the best draft is kept.
2. A small model that runs on a laptop, trained on this model's best paintings.
3. Poem cards, picture-book pages, animation of the painting process.

## Why 8 tries

- 8 is what the blog used, and the default of TRL and of Fireworks' own recipe. Nobody has shown it is best for painting.
- Each try is compared with its group's average. With G tries that average is itself noisy: 1/G of the signal is lost.

| Tries (128 an update) | Requests | Signal kept | Pairs to judge, all against all |
|---|---|---|---|
| 5 | 25 | 80% | 250 |
| **8** | **16** | **88%** | **448** |
| 10 | 12 | 90% | 540 |
| 16 | 8 | 94% | 960 |

- Past 8 the gain is small, while variety falls and pairwise judging doubles. Paint-RL took 5 because it compares every pair 12 times.
- The largest budget study found 8 best up to several hundred thousand tries; we plan 19,200. It did not test fewer than 8, so 5 against 8 is open.

## Data: what may be used

**Changed 30 December 2026:** the project owner states that they have permission to use all the models named below as teachers for this project. Teaching is allowed, not required.

| Source | Use |
|---|---|
| The model's own tries, picked by your judges | Anything |
| HF watercolour pool, 178 paintings with code, CC-BY-4.0 | With credit; hibiscus only, so sparingly. Leave out the 11 refined on CC-BY-SA photos |
| DeepSeek V4.1 Flash, GLM 5.3 Flash (both MIT) | Teachers, opponents and judges. Not stronger than our model |
| MiniMax M4, Kimi K3.1 Pro, Qwen4-Max | Teachers, opponents and examiners (owner's permission) |
| Claude, GPT, Gemini paintings | Teachers and opponents (owner's permission) |
| xikron dataset, Paint-RL code | No licence: do not copy into this project's training data or code. The permission above does not cover these |

If a teacher is used:
- Its examples are for **training subjects only**, never dev or test subjects.
- The outside examiner must be a model that did not teach.
- The report names every teacher, and says so where a teacher is also an opponent.

## Risks

- **It may not beat the best models.** One person's taste, a free queue and 19,200 tries against far larger models. Beating the untrained model and the open models is a fair goal; beating Claude Opus 5.6 at equal tries is a stretch.
- The free offer can end or slow down. Everything resumes from the last save.
- Judges can be fooled: saturation, clutter, sameness. That is what the outside examiner and your eyes are for.
