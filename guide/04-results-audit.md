# 4. How solid are the results, and why did they stop improving?

Two questions decide your plan: *is the gain real?* and *what held it back?* I checked the published numbers against the dataset, painted 2,823 of the published programs again, and ran the blog's own recogniser on them.

## The verdict

- **The gain is real.** 23% → 64% on 34 unseen things, three seeds each, by a recogniser that had no part in the main reward. Chance cannot do that.
- **About 6 of the 40 points come from writing valid programs**, the rest from better painting.
- **The last part is shaky.** Round 9 → round 20 is +6.9 points, give or take 3.2. After round 13 nothing is distinguishable.
- **Nobody knows which stage earned the big jump.** The first test after the released model is at the end of stage 2.

## What the plateau looks like from inside

![The curves](../figures/curves.png)

## Five suspects

### 1. The reward and the exam ask different questions (measured)

The model was trained to please a *judge of taste*. It was tested on *recognisability*. How related are they?

![Examiner against scores](../figures/eye_and_examiner.png)

At the extremes they agree: a disaster is rarely recognised, a gem usually is. In between, not much. Taking pairs of tries at the same request:

| How often do they put the same one first? | Agreement | Pairs |
|---|---|---|
| Recogniser (SigLIP2) and a **human** | **63%** | 1,788 |
| Recogniser (SigLIP2) and the **AI judge** | **60%** | 6,930 |
| A coin | 50% | |

(The recogniser's order is by its margin: how far the right label is ahead of the best wrong one. The human pairs are round 1. The judge pairs are the first 12 things, alphabetically, of each of rounds 2 to 24.)

So the training signal carried only a weak hint of what the test measures. The team's own numbers fit: from round 9 to 20 the recogniser's score rose, while the held-out judge score stayed put (+0.009 ± 0.010).

**Lesson:** decide what you want. Recognisable? Beautiful? Both? Give each its own part of the reward, and its own test.

### 2. The judge grades on a curve (read in the rubric)

> "They grade on the curve of the group. In nine groups out of ten the best try gets +1 or +4 and the worst gets −1 or −4"

Good for ranking, and that is what GRPO needs. But once most paintings are decent, the judge still *must* find a "−1" among eight fine pigs. The model is then pushed away from good work, for tiny reasons. And you cannot see progress in the judge's average, since the curve moves along.

### 3. The same 225 requests, again and again (counted)

![New things per round](../figures/new_things.png)

With one wording for nearly every thing, the model met practically identical requests about four times by round 20. Studies of RL budgets find that small prompt pools saturate early ([IsoCompute](https://arxiv.org/abs/2603.12151)); a comparable drawing project used 95,000 prompts ([SGP-RL](https://arxiv.org/abs/2509.05208)).

### 4. Only the attention layers could learn (read in the config)

The makers of this very model report that "attention-only LoRA significantly underperforms", also on a mixture-of-experts model and in RL ([LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)). The team had little choice: their setup needed frozen experts to fit in two GPUs. You have a choice.

### 5. Few, small updates (counted)

121 updates up to round 20 at a learning rate of 2e-5, and about 75 of every 384 tries with zero effect by design.

**Which is guilty?** Nobody can say from the outside; no run changed one of them alone. I would bet on 4 and 3 first, then 1.

## Problems with the test itself

- **34 things are few.** Tries of the same thing are alike, so the *things* are the real sample size. Their own error bar for a difference is 3.2 points; only gains above roughly 6 points show reliably. More seeds barely help. More things do.
- **It was used for steering.** Nearly every adapter was tested on the same 34 things, and round 20 was picked partly for its score there. Picking the best of many noisy numbers flatters it. The effect is probably a point or two, not twenty.
- **Close relatives in training.** `mug` and `coffee cup` were trained while `cup` was tested; `truck` and `pickup truck`, `cello` and `violin`, `shorts` and `pants`, likewise. Not cheating, but "never seen" is generous. The kit can drop them (`--strict`).
- **A ceiling below 100%.** The recogniser must choose `cup` although `mug` and `coffee cup` are also on the list. Even a perfect cup may count as wrong.
- **The exam can be gamed in principle.** The mirror trick protects the team's *reward* formula, but the headline number looks only at the un-mirrored picture. I saw no sign that the model writes words.

## Small things to know before you quote numbers

| Item | Detail |
|---|---|
| Published weights | Round 24, one seed: 0.636. The headline is round 20 |
| `SUBMISSION` file | One line still calls round 20 the submitted adapter |
| Judge chart | Leaves out rounds 3, 5 and 7: −0.25, −0.23, −0.03 by the dataset |
| Dataset | Stops at round 24; the charts run to 31 |
| Licence | None stated on the dataset or the adapter page; the blog says the adapter follows the base model's (Apache 2.0) |

## What I verified, and what I could not

**Verified here:** their advantage rule reproduces all 384 published values of round 5. The judge averages computed from the dataset match every point of their chart from round 2 to 24. My kit's test requests equal their 34 published ones, character for character. Their renderer runs unchanged.

**Not verified:** I did not run the model. The 0.234 and 0.637 are theirs. Reproducing the first is step 2 of your plan.

Next: [replicate it on Fireworks](05-replicate-on-fireworks.md).
