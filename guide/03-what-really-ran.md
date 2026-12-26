# 3. What really ran

The blog is a summary. This page is the recipe, reconstructed from the team's scripts and data. Where I give a number, it comes from a config file, a script or a count of the published dataset.

![The pipeline](../figures/pipeline.svg)

## The stages at a glance

| | Stage 1: copy | Stage 2: from words | Stage 3: taste |
|---|---|---|---|
| **The model sees** | An example painting + its description | The description only | A request such as "Paint a green crocodile seen from the side…" |
| **It learns from** | Its own best copy of each example | Its 3 tries, ranked by similarity to the example | Its 8 tries, ranked by a human (round 1) or an AI judge |
| **Method** | SFT | Offline GRPO | Offline GRPO with a home-made advantage |
| **Data per step** | 111 examples × 3 copies | 111 requests × 3 tries = 333 | 48 requests × 8 tries = 384 (round 1: 80 groups of voted tries) |
| **Steps** | Published steps 7–15 | 5 | 1 on votes, then 19 to round 20 (they went on to 31) |
| **Advantage** | none | z-score: (r − mean) ÷ std | (r − mean) ÷ 4, sign rule, balanced |
| **Loss per token** | cross-entropy | −(probability × advantage) | −(log-probability × advantage) |
| **Learning rate** | 1e-4 with cosine decay | 3e-5 constant | 2e-5 constant |
| **Updates per step** | up to 84 | 5 | 6 (64 tries each) |

Shared by all: LoRA rank 64, alpha 128, attention only; 117.2M trainable numbers; no KL penalty; gradient norm clipped at 1.0; reasoning switched off.

## Stage 1: learning the paint language

1. Show an example, get three copies.
2. For each, show the copy *beside* the original and let the model edit it (up to 6 edit lines).
3. Score every version: half pigment overlap, half visual similarity. From step 15 a judge's rating counts too.
4. Keep the best version ever seen of each example in an **archive**.
5. Train on the archive, plus examples of edits that helped and of saying `keep` when the copy was already good.

**What they learned the hard way**, from comments in the code:

- They first trained on programs traced by a conventional algorithm. The model copied their *form* and lost the *geometry*: average match fell from 0.60 to 0.44. The model's own best copies worked better, because they were already in its style.
- A round with too many `keep` examples taught it to answer `keep` to 272 of 320 copies, poor ones included. **Models overlearn the easy answer.** They capped those rows.
- Trained longer, the last adapters started to *recite* paintings from memory. Stage 2 could be started from a hand-picked earlier checkpoint for that reason.

## Stage 2: the same without the picture

The model gets only the description, for example "a bird's-eye view of a single blueberry, its dark crown in the middle and a dark rim around a pale ring", and three tries. Reward: how close is the painting to the example that nobody showed it? (The script can also mix in a judge's rating; the README describes similarity only.)

This is where the blog's formula applies. Two weaknesses:

- **Groups of three.** The mean of three numbers is a shaky baseline.
- **A narrow diet.** Of the 111 examples, 16 are single strawberries and 12 single blueberries.

The stage's own reward crept from 0.399 to 0.412.

## Stage 3: taste

### One round, step by step

1. Draw 48 things from the pool of 225. Paint each 8 times.
2. **Guard 1.** Stop if under 90% of the tries painted, if clean programs fell by 10 points, or if over a quarter of tries open with the same 8 words as a sibling (variety is dying).
3. Send all 8 paintings of a thing to the judge in *one* call, in shuffled order so that position cannot help. It must answer with one of seven scores: −4, −1, −0.5, 0, 0.5, 1, 4.
4. Subtract fines; −4 for nothing painted.
5. Turn rewards into advantages by the rule below.
6. One pass over the 384 tries, 64 at a time: **6 updates**.
7. **Guard 2.** Stop if the good tries became clearly less likely during training, or the gradient exploded.
8. Test on the 34 held-out things.

### The home-made advantage

```python
c = (reward - group_mean) / 4
if reward < 0:  advantage = min(c, 0)     # a disliked painting is never pulled up
if reward > 0:  advantage = max(c, 0)     # a liked painting is never pushed down
if reward == 0: advantage = 0
# then, over the whole round: shrink all pushes until pushes ≤ pulls (weighted by number of tokens)
```

For the backpacks of [guide 1](01-rl-from-zero.md#a-real-group-from-the-blogs-data):

| Reward | Textbook (blog's formula) | What was trained on |
|---|---|---|
| +1 | +1.14 | +0.234 |
| +0.5 | +0.53 | +0.109 |
| 0 | −0.08 | 0 |
| −0.5 | −0.69 | −0.121 |
| −1 | −1.29 | −0.229 |

**Why each part exists:**

- **÷ 4 instead of ÷ std.** Votes run to 4, and *size* should matter: a +4 painting should pull four times as hard as a +1.
- **The sign rule.** In a group containing a −4, the mean is so low that even a painting scored −0.5 is "above average". The textbook would teach the model to make more of something the person disliked. In the voted pages this hit 44 of 640 tries.
- **The balance.** People give −4 more often than +4. Unbalanced pushing had "broken the language" in an earlier run: every painting program starts with the same command words, and pushing down bad programs also pushes down those shared words, until the model forgets how to write any program.

**What it costs:** a try scored 0 teaches nothing, and so does a liked try that is only average in its group. In a typical round, about 75 of the 384 tries had exactly zero effect.

### Why the loss changed between stages

Stage 2 used "probability × advantage". Its flaw: a token the model finds *unlikely* gets almost no push, however good the painting was. So a brilliant but unusual painting could hardly be reinforced. Stage 3's "log-probability × advantage" lifts it with full weight.

## The number that surprised me

Rounds 2 to 20 are 19 × 6 = **114 updates**, and with round 1 (7 updates) 121, at a small learning rate. That is a *short* training run. When a curve goes flat after 80 updates, "the model has reached its limit" is only one explanation. Others: the same 225 requests over and over, a frozen 99.98% of the model, a judge that grades on a curve. [Guide 4](04-results-audit.md) weighs them.

## The tech stack

| Layer | They used | In our replication |
|---|---|---|
| **Model** | Inkling 2 Small, weights from Hugging Face | The same model, hosted by Fireworks |
| **Hardware** | 2 × B300 per job on an 8-GPU machine | None. A laptop for painting and scoring |
| **Training** | Halo (SFT and offline GRPO), PyTorch, PEFT, `torch.distributed` | Fireworks Serverless Training + their open "cookbook" recipes |
| **Sampling** | Halo, on the same GPUs | Fireworks' sampler, included in the training session |
| **Renderer** | `wetpaper.py`: NumPy, SciPy, Pillow. CPU only, about half a second a painting | The same file |
| **Reader / repairer** | `wcpaint.py`: plain Python | The same file |
| **Examiner** | SigLIP2-base through Transformers | The same, for the final test only |
| **Judge** | OpenAI gpt-6-sol, JSON-schema output | Any vision model on Fireworks, optional |
| **Votes** | A small self-written web page | Their 640 published votes, to check a judge |
| **Card layout** | `harness.py`, `verse.py`, `leaf/`: plain Python and Pillow | The same, if you want cards |

**Skills you need:** comfortable Python; reading JSON; running commands; the ideas in guide 1. You do *not* need CUDA, distributed training or the calculus behind gradients.

Next: [how solid are the results?](04-results-audit.md)
