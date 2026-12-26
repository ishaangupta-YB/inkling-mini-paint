# 2. The blog, line by line

Source: [Training Inkling 2 small to generate multimedia poem cards](https://huggingface.co/spaces/xikron/inkling-2-small-multimedia), by the team of @xikronz. I read it next to the team's [code](https://github.com/xikronz/halo/tree/ft-inkling-watercolor/competition/watercolor) (commit `e115972`) and [dataset](https://huggingface.co/datasets/xikron/inkling-2-small-multimedia-data).

Each part has the same shape: **what it says**, **what it means**, **why**, and where needed a **⚠ check** where the code or data says something different. Those checks matter: you want to replicate what they *did*.

The project in one paragraph: *a huge vision-language model learned to paint small watercolors by writing programs in a five-command paint language. First it copied example paintings. Then it painted from words and was rewarded for good results: at first by similarity to the examples, then by human votes, then by an AI judge imitating those votes. On 34 objects it had never been trained on, an independent recogniser named the painting correctly 23% of the time before and 64% after. Finally the painter was put into a page-layout program that makes poem cards.*

---

## Title and submission line

> Submission to white circle: ft-inkling

**Means.** White Circle is an AI-safety company that open-sourced a training framework called **Halo** and ran a contest on it, December 1–13, 2026. `ft-inkling` was the track "fine-tune an Inkling model at something useful". It drew 119 entries. This one is not among the listed winners; that says little about the ideas, but don't assume it was the best recipe on offer. ([Winners](https://whitecircle.com/halo/competition/submissions?winners=1))

**"Multimedia"** here means mixed media: watercolor, crayon lines and typed text on one card. It does not mean audio or video.

---

## Paragraph 1: why start from a vision-language model

> These priors make them a strong starting point for reinforcement learning: the model already gets some of its trajectories right […] and the gap between those and the rest gives a non-negligible training signal.

**Unpacked:**

- **Vision-language model (VLM):** reads images and text, writes text.
- **Priors:** what it already knows before you train. It knows a backpack has straps, and it has seen lots of drawing code.
- **Trajectory:** one full attempt.
- **"Spending test-time compute on more samples per prompt (a larger group)":** ask for 8 paintings instead of 1. Test-time compute is effort spent *generating*, not training.
- **Training signal:** information about which way to change. It comes from *differences* between attempts.

**Example.** Success rate 25%, groups of 8: the chance that a group contains at least one success and at least one failure is 1 − 0.75⁸ − 0.25⁸ ≈ **90%**. With a success rate of 1% it is about 8%. Same algorithm, more than ten times the usable groups. That is why the starting model matters so much.

---

## The formula box

$$\hat{A}_i = \frac{r_i - \text{mean}(r_1..r_G)}{\text{std}(r_1..r_G) + \epsilon} \qquad \nabla_\theta J(\theta) \approx \frac{1}{G}\sum_{i=1}^{G}\hat{A}_i\,\nabla_\theta\log\pi_\theta(o_i \mid q)$$

| Symbol | Say it | It is |
|---|---|---|
| $r_i$ | "r i" | the score of attempt number i |
| $G$ | "G" | group size, 8 in the main stage |
| $\hat{A}_i$ | "A hat" | the advantage: how much better than its siblings |
| $\epsilon$ | "epsilon" | a tiny number against dividing by zero |
| $J(\theta)$ | "J of theta" | the average reward of the model: the thing to raise |
| $\nabla_\theta J$ | "grad J" | which way to turn the knobs to raise it |
| $\pi_\theta(o_i \mid q)$ | "pi of o given q" | how likely the model is to write attempt i for prompt q |

**In words:** *score each attempt relative to its group; then make good ones likelier and bad ones less likely, in proportion.* The worked numbers are in [guide 1, section 1.4](01-rl-from-zero.md#14-why-you-compare-within-a-group-the-advantage).

**The second formula** (all rewards equal ⇒ all advantages 0 ⇒ gradient 0) says: a group with no differences teaches nothing.

> ⚠ **Check: this is not the formula their main stage used.** Stage 2 used it. Stage 3, which gave the published model, replaced it with the team's own rule: centre, divide by a fixed 4, and never pull up a disliked painting or push down a liked one. I re-implemented that rule, and it reproduces the 384 published advantages of round 5 to within 0.0002 (`replicate/tests/test_kit.py`). Details in [guide 3](03-what-really-ran.md#stage-3-taste).
>
> ⚠ **"If the base model is completely incapable of generating any good samples (advantage = 0)"** is slightly loose. The condition is that all rewards are *equal*, not that all are bad.

---

## Paragraph 2: existing work and their goal

> Existing visual RL environments, such as HuggingFace's watercolor, single-line tracing and anime-style pen drawing […] by scaling RL with verifiable rewards

- **RL environment:** a packaged task: prompts, a way to act, a way to score. Like a gym for models.
- **Verifiable reward:** a score computed by checking against something fixed, such as "is the maths answer 42?". No opinion involved.
- The watercolor one is [Train a model to paint with code](https://huggingface.co/blog/train-to-paint-with-code); worth reading, it is the closest relative of this project. The blog gives no links for the other two. A probable match for the tracing one is [continuous-line-art](https://github.com/Panchangam18/continuous-line-art); I found no match for the pen drawing.

> longer-horizon and more stochastic task

- **Longer-horizon:** many steps before you know if it worked: choose a layout, write a poem, paint several objects, assemble.
- **Stochastic:** involves chance. No two cards should look alike, so there is no single right answer to check against.

> the training data is very small (~100 hand-drawn samples with synthetic augmentation), we rely on self-iteration

- **Synthetic augmentation:** some example paintings were made by another AI (GPT-6.3-sol) in the same style. The dataset holds 113 reference pictures; training used 111.
- **Self-iteration:** the model learns from its own scored attempts, which it can make without limit, rather than from the 111 examples.

> modified White Circle's GRPO+DPO recipes to accept image modalities

- **DPO** learns from pairs ("A better than B"). **Modality** = type of input: text, image, audio.

> ⚠ **Check: no DPO in the published pipeline.** I found supervised fine-tuning and offline GRPO, and no combined "GRPO+DPO recipe" in Halo. The only pair-based code is a script for SMPO, a cousin of DPO, that one optional job could use in stage 1. Do not budget for a DPO stage.

---

## The task in four sentences

> Inkling-2-small writes a short program in a five-command painting language, and a renderer paints that program on simulated damp paper where pigment spreads through wet areas and can only darken the sheet.

**The five commands, painted by their renderer:**

![The five commands](../figures/paint_language.png)

- **"Can only darken"** is how real watercolor works: paint is see-through, white is bare paper. The model must therefore plan *light parts first*. You cannot put a yellow button on a black coat afterwards. Their system prompt says so explicitly.
- **Why invent a language?** It is short (about 200 tokens per painting), any output can be checked, and the model cannot have memorised it. It gives a human look for free, because the wobbly edges and pigment texture come from the renderer.

> The rendered image then goes back into the model's context, where it can fix any mistakes or keep what it has, before switching to crayon for the finishing touches.

**Context** is everything the model sees when it writes. Showing the model its own painting is the "second look".

> ⚠ **Check: that describes the card-making demo, not the measured result.** The 64% comes from *one* turn: request in, program out, nothing shown back.

> The test below measures the painting on everyday objects with no reference nor training data.

That is the held-out test: 34 things never painted in training, asked for in words only.

> the model uses a single epoch of SFT again to re-align itself with the tools

**Epoch:** one pass over the data.

> ⚠ **Check:** I found no such final SFT step in the code. There, the poem, the layout and the wording are written by the model **as released**, with the painting adapter switched off, because "the tuned adapters do not write prose" (`scripts/poem_sample.py`). The adapter is loaded only to paint. That is an honest and important side effect: training hard on one skill damaged another.

---

## Why Inkling 2 Small?

> **1.** It had the best zero-shot performance before any training.

**Zero-shot:** no examples, no training, just the instruction. A sensible first move: test every candidate on *your* task before choosing. No scores were published, so this cannot be checked.

> **2.** outperforms 13 of its peers on BrowseComp (90.2%) […] top score in the DesignArena Website, Web Apps, Game Dev and 3D Design rows, AA-3D and BVB

- **BrowseComp** tests finding hard-to-find facts on the web. Irrelevant to painting.
- **DesignArena**, **AA-3D**, **BVB:** models write *code that makes something visual* (websites, 3D scenes, animations), and people or metrics compare results. These are relevant: painting by program is the same kind of skill.

> ⚠ **Check:** the 90.2% and the top scores match the [model card](https://huggingface.co/thinkingmachines/Inkling-2-Small). "13 of its peers" does not: the table has 12 other models, 11 of them with a BrowseComp score.

> **3.** Its NVFP4 checkpoint is only 594B parameters, 17B active

594 billion is correct, and it is a count, not gigabytes. **17B active** means each token uses only that many (see mixture of experts in [guide 1](01-rl-from-zero.md#110-three-words-about-the-machinery)). On disk it is about 390 GB, because most weights use 4 bits.

> mixed precision training, frozen experts, LoRA on attention only and gradient checkpointing

Four ways to fit a giant into two GPUs:

| Trick | Plain words | Price |
|---|---|---|
| **Mixed precision** | Do most sums in 16-bit numbers instead of 32-bit | Slightly less exact |
| **Frozen experts** | Never change the 587 billion expert weights | They cannot learn your task |
| **LoRA on attention only** | Train small add-ons on the part of each layer that decides what to look at | Research from the model's own makers found this the *weakest* placement ([LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)) |
| **Gradient checkpointing** | Forget intermediate results and recompute them when needed | More time, less memory |

**B300:** an NVIDIA data-centre GPU with 288 GB of memory (267.7 GiB usable here). You need two just to *hold* the model.

> ⚠ The third row is my prime suspect for why their curve went flat, and something you can do differently: Fireworks trains LoRA on Inkling's expert layers too.

---

## How it was trained

### "familiarize/memorize how to use any static component"

> we use SFT to achieve this during stage 1, with 18 gradient steps over the entire dataset. The model tries its best to replicate each reference, and its best responses become SFT rows

**Means.** The model is shown an example painting and asked to copy it, three times. A formula measures which copy is closest. The best copy ever made of each example becomes a training row: "for this picture, write this program". Then repeat with the improved model.

**Why not have a human write the programs?** Nobody can write good ones by hand; the model's own best attempts are *in the model's own style*, which makes them easy to learn. This pattern is called **expert iteration**, or **best-of-N distillation**.

**Gradient step:** one nudge of the knobs, computed from a batch of examples.

> ⚠ **Check:** the "18 gradient steps" do not match the files. The published stage 1 has nine sample-then-train steps (numbered 7 to 15), and the last of them alone ended at `checkpoint-84`: 84 nudges.

### "2 rounds of GRPO"

> Then we use 2 rounds of GRPO on its own paintings […] Each round the latest adapter paints fresh things, every try is scored, and one pass of Halo's offline GRPO trains on the scores, so the loop is online round by round.

- **Adapter:** the small trained LoRA add-on.
- **Offline / online:** see [guide 1, section 1.7](01-rl-from-zero.md#17-online-offline-and-on-policy).

> ⚠ **Check:** read "2 rounds" as **2 stages**: five steps in stage 2, then more than twenty rounds in stage 3 (the charts run to round 31; the dataset to round 24).
>
> ⚠ **"Fresh things":** the pool has only 225 trainable things. From round 6 on, more than half of each round's 48 things had been painted in an earlier round, and from round 12 on at most 3 were new. New *paintings*, yes; new *things*, hardly.

![New things per round](../figures/new_things.png)

> Halo's GRPO trainer only accepted text inputs so we made a small patch on top of it

The patch (`scripts/grpo_picture.py`) does four things: renders the request the same way as when sampling; loads the model in its image-capable form; replaces the single "picture goes here" token by one token per 40×40-pixel tile (169 for their pictures); and hands the pixels to the model. The learning rule is untouched.

> ⚠ **Good news for you:** the requests in stages 2 and 3, and in the test, contain **no picture**. The whole RL part is text in, text out. You can replicate the headline result without any image training.

### The reward

> $r_\tau = w_{human}\,v_\tau + w_{judge}\,J_\tau - 0.25\,[\text{repaired}] - 0.5\,[\text{line left out}]$, and $r_\tau = -4$ if nothing was painted

- $\tau$ (tau) is one attempt. $v$ is the human vote, $J$ the AI judge's score, both from −4 to +4.
- 𝟙[…] is 1 if the thing in brackets happened, else 0.
- $w_{human}$ is 1 in round 1 and 0 afterwards; $w_{judge}$ is the opposite. So the "weighted sum" is really a **switch**: humans in round 1, the AI judge from round 2.
- **Repaired:** the program had a slip (a missing number) that the reader could fix. **Line left out:** a line was unreadable and got skipped. The small fines teach clean writing.

**Example.** The judge gives +1, and the program had one missing number: reward 0.75. The model writes "I'd love to paint!" and no program: −4.

> ⚠ **Check:** the blog places the votes in "stage 2". By the code and by the blog's own chart text it is **stage 3, round 1**. Stage 2's reward was similarity to the example paintings. In the code the two fines do not add up either: a left-out line costs 0.5 in total, not 0.75.

> Those votes were written into a rubric that the judge, OpenAI's gpt-6-sol, reads as its system prompt

**LLM judge:** another AI that looks and scores. **Rubric:** written marking instructions. This is a clever, cheap move: 640 votes are too few to train a judge but plenty to *describe* a taste. The rubric is published ([`stage3/judge-spec.json`](https://huggingface.co/datasets/xikron/inkling-2-small-multimedia-data/blob/main/stage3/judge-spec.json)) and beautifully written: *"They look as one looks at a picture in a book for small children […] The first glance decides."*

> ⚠ One line in it matters a lot: **"They grade on the curve of the group."** The judge is told to spread its scores over the eight tries whatever their quality. We come back to it under the charts.

> When we ran out of OpenAI Api credits, the same preferences were used to train inkling-2-mini as a custom reward model

**Reward model:** a model trained to predict human scores.

> ⚠ **Check:** I found no trace of it in the code or data. The team's README says the run waited until the OpenAI account worked again. Treat it as something they tried, not part of the published result.

---

## Result

> The test asks for 34 QuickDraw things that no training round ever painted, with pass@8, for 272 paintings. A frozen SigLIP2 recognizer then reads each painting

- **QuickDraw:** Google's drawing game; its 345 category names are used as a list of objects.
- **SigLIP2:** a model that measures how well a picture fits a phrase. It compares the painting with "a watercolor painting of a ___" for 359 names and picks the best. If the best is what was asked, the painting counts as **read**.
- **Frozen:** never trained in this project. Important: a neutral examiner.
- **34 × 8 = 272** paintings per run.
- **Seed:** the starting number of the dice. Three seeds = the test repeated three times.

> ⚠ **"pass@8" is the wrong name.** pass@8 normally means "at least one of 8 tries succeeds". What they report is the plain average over all tries, which is *stricter*. The number is fair; the label is not.

| | Released model | After round 20 |
|---|---|---|
| Mean of 3 seeds | 0.234 | 0.637 |
| Tries that painted anything | 644 of 816 (79%) | 807 of 816 (99%) |
| Read correctly, *among those that painted* | 30% | 64% |

The last two rows come from their README and split the gain into two skills: **writing a valid program at all**, and **painting well**. Fixing only the first would have taken 23% to about 29%. The rest is real painting.

> The published adapter comes from round 24, which was measured once

So if you download the weights you get round 24 (0.636, one seed), not the round 20 of the headline.

> Sampling uses one turn at temperature 1.0 and top_p 1.0, with at most 640 new tokens, on 2 B300 GPUs using EP 2

- **Temperature 1.0:** roll the dice with the model's true probabilities. Lower is more cautious. **top_p 1.0:** do not cut off unlikely tokens.
- **EP 2 (expert parallelism):** half of the experts on each GPU.

**The two sheets of paintings** show the *best* of the tries for each thing, before and after. Right for showing what the model can do; do not read them as typical.

---

## The reward through training: four charts

> Stage 1 scores a copy by how closely its pigment and its overall look match the reference

Two halves: **overlap** (same pigment in the same place) and **look** (SigLIP2 finds the two pictures similar). Overlap alone rated blobs in the right place as highly as recognisable copies.

> Stage 2 scores a painting made from words by its fit to the closest reference

> In stage 3 the reward is the judge's score on the participant's scale

**How to read the curves, honestly:**

![The curves](../figures/curves.png)

1. **Stage 1 rises clearly** (0.58 → 0.65).
2. **Stage 2's own reward barely moves** (0.399 → 0.412).
3. **Stage 3's judge mean rises** from about −0.1 to +0.2. But the judge grades on a curve, so its mean is a weak measure of progress. Looking inside the scores tells more: the share of disasters (−4) fell from about 8% to under 3%. **The training removed failures.** Whether the *best* paintings got better, this judge cannot tell you: its instructions say to give a +4 to "about one group in three", so the +4 share stays near 5% whatever happens.
4. **The held-out test jumps before stage 3**: 0.234 → 0.529, then creeps to about 0.6 by round 13 and stays there. No test was run between stages 1 and 2, so nobody can say which of the two earned the jump.

> ⚠ The judge chart skips rounds 3, 5 and 7 without saying so. From the dataset I get −0.25, −0.23 and −0.03 for them; the first two are the lowest of all. The trend still holds.

---

## The paint language and "Method"

> wash pigment load water x y x y …

**Load** = how much pigment, **water** = how wet, both in percent. Coordinates run 0–511 with y pointing *down*. 13 pigments, at most 48 steps.

> wcpaint.py reads the model's reply, repairs small slips […] and reports each repair

**Why repair rather than reject?** In round 2, 67 of 352 attempts (19%) had such a slip. Throwing them away would throw away their learning signal too. Repair, but fine it.

> The adapter is an attention LoRA (rank 64, alpha 128) on q, k, v, o and the relative position bias of all 48 language-model layers

**Attention** is the part of each layer that lets a token look at earlier tokens. **q, k, v, o** (query, key, value, output) are its four matrices. The **relative position bias** tells it how far apart tokens are. The **vision tower**, the part that turns images into tokens, was left alone.

> We also trained a second look for one round […] it did no better than the untrained second look

An honest negative result. But one round, without examples to start from, is a weak test. In another project, a drawing model gained from looking at its own work once it had been shown examples of good corrections first ([RefineSVG](https://arxiv.org/abs/2607.27699)). Worth retrying.

---

## Beyond the test: crayon lines and poem cards

- **Pen layer:** after painting, the model may add up to 6 thin crayon lines on top. Not trained.
- **Harness:** the program around the model. For "haiku about summer pears" the model picks one of six page types, names what to paint, writes the poem and paints each thing several times; the harness counts syllables, picks the best tries, and does the typesetting, paper texture and red seal.

A **harness** is easy to underestimate. Much of the charm of the final cards is careful ordinary programming, not machine learning.

> ⚠ The heading promises "temporally consistent stroke-animations"; neither the text nor the code has any.

---

## Reproduce, materials, limits

- **"In the Halo image, on 2 GPUs"**: their exact route needs two B300 cards. Ours needs none: [guide 5](05-replicate-on-fireworks.md).
- **"Because stage 3's rewards come from the OpenAI API, those rounds cannot be rerun without a key"**: true, and the general lesson is that a judge you rent can change or vanish. Log every score.
- **"Stage 3 levelled off: from round 14 to round 29 the held-out scores stay within the noise of a few seeds."** The most useful sentence in the blog. *Within the noise* means differences no bigger than chance produces. It tells you that **more of the same will not help**. [Guide 4](04-results-audit.md) is about why, and [guide 5](05-replicate-on-fireworks.md) about what to change.

Next: [what really ran](03-what-really-ran.md).
