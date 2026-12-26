# 1. Reinforcement learning from zero

Read this first. It builds every idea the blog uses, in the order you need them, with one running example: **a model that paints a backpack**. No prior RL needed. About 25 minutes.

Any word in **bold** is also in the [glossary](glossary.md).

---

## 1.1 What the model actually does when it "paints"

Inkling 2 Small cannot output an image. It outputs text. So the blog gives it a tiny painting *language*, and a separate program (the **renderer**) turns the text into a picture:

```
wash vermilion 70 15 351 190 323 271 256 305 189 271 161 190 189 109 256 75 323 109
stroke umber 3 70 10 256 322 246 370 266 425 252 475
```

Line 1: a filled red shape through eight corner points, 70% pigment, 15% water. Line 2: a thin brown string. Together: a red balloon.

The model writes this one **token** (word piece) at a time. At every step it has a probability for each possible next token. After `wash`, maybe `vermilion` 30%, `rose` 20%, `sky` 5%, and so on. It rolls the dice, writes the token, and repeats.

Two consequences carry the whole subject:

1. **Ask twice, get two different paintings.** The dice fall differently. That is not a bug; it is where learning comes from.
2. **"Getting better" means one thing only: shifting those probabilities**, so that token sequences that make good paintings come up more often.

## 1.2 The vocabulary of RL, on this example

| RL word | Here it is |
|---|---|
| **Policy**, written π_θ | The model. "θ" is all its adjustable numbers. The policy says how likely each next token is. |
| **Prompt / state** (q) | "Paint a red backpack seen from the front, with a front pocket and two straps." |
| **Action** | One token. |
| **Trajectory / rollout / completion** (o) | One complete attempt: the whole painting program. The blog also calls it a "try" or a "sample". |
| **Environment** | Everything that reacts to the model: here the renderer. |
| **Reward** (r) | One number saying how good the finished attempt was. |
| **Group** (G) | Several attempts at the *same* prompt. The blog's main stage uses 8. |

Compare with ordinary supervised learning. There you own the right answer and say "copy this". In RL you have no right answer, only a way to *score* attempts: "that one was better". That is what you want for painting, because there is no single correct backpack.

## 1.3 The core trick: turning a score into a change

You cannot take the derivative of "a person liked it". The trick (called **REINFORCE**, or the **policy gradient**) goes around that:

> For an attempt that scored well, make the tokens it used a little more likely.
> For one that scored badly, make them a little less likely.

In symbols, the update direction is

$$\text{score} \times \nabla_\theta \log \pi_\theta(o \mid q)$$

Read it from right to left:

- $\pi_\theta(o \mid q)$ is the probability that the model writes attempt *o* for prompt *q*.
- **log** of it: a painting is about 200 tokens, so its probability is 200 numbers multiplied together, a hopelessly tiny number. Logs turn the product into a sum. A token with probability 0.25 has log-probability −1.39; certain is 0; unlikely is very negative.
- $\nabla_\theta$ (the **gradient**) asks: "which way should I turn each of the model's knobs to make this attempt more likely?"
- **score ×** decides how hard to turn, and in which direction. Positive: more of this. Negative: less. Zero: do nothing.

**A worked example you can check by hand.** Say the model must pick one of three pigments and finds them equally likely: 1/3 each. It picks `ochre`, and the result earns a score of +1. With a step size of 1, the maths nudges ochre's internal number up by 1 − 1/3 = 0.67 and the others down by 0.33. New probabilities: **ochre 58%, the other two 21% each**. One good try, and ochre is favoured. A score of −1 would have moved it the other way.

## 1.4 Why you compare within a group: the advantage

Suppose every attempt gets a positive score between 5 and 9. By the rule above, *all* of them get pushed up, including the worst one. That is slow and noisy. The question should not be "was it good?" but "**was it better than usual?**"

That difference is the **advantage**:

> advantage = my reward − what is normal for this prompt

"What is normal" is called the **baseline**. Different algorithms differ mainly in how they get it:

- **PPO** trains a second neural network (a *critic*) to predict it. Expensive for a 594-billion-parameter model.
- **GRPO** has a simpler idea: sample a *group* of attempts at the same prompt and use **the group's own average**. No second network. That is the "G" in Group Relative Policy Optimization, from the [DeepSeekMath paper](https://arxiv.org/abs/2402.03300).

### A real group from the blog's data

These are eight real attempts at the backpack, from round 5 of the team's [published dataset](https://huggingface.co/datasets/xikron/inkling-2-small-multimedia-data), painted here with their renderer. The score under each is what their AI judge gave.

![Eight backpacks with their scores and advantages](../figures/one_group.png)

The rewards are 0, 1, 0.5, −1, 1, −0.5, −1, 0.5. Their mean is 0.0625 and their standard deviation (the typical distance from the mean) is 0.821. The textbook GRPO advantage, which is the formula in the blog, is

$$\hat A_i = \frac{r_i - \text{mean}}{\text{std} + \epsilon}$$

| Attempt | reward | minus mean | ÷ 0.821 = advantage | Effect |
|---|---|---|---|---|
| 2 and 5 | +1 | +0.94 | **+1.14** | pulled up hardest |
| 3 and 8 | +0.5 | +0.44 | +0.53 | pulled up |
| 1 | 0 | −0.06 | −0.08 | almost left alone |
| 6 | −0.5 | −0.56 | −0.69 | pushed down |
| 4 and 7 | −1 | −1.06 | **−1.29** | pushed down hardest |

(ε, epsilon, is a tiny number such as 0.0001 that prevents division by zero.)

**Why divide by the standard deviation?** It puts every prompt on the same scale. **What does it cost?** It erases how much the difference mattered. Rewards (4, 0, 0, −4) and (0.1, 0, 0, −0.1) give the *same* advantages. The team disliked that and changed the rule in their main stage. That is one of the most important things the blog does not tell you; see [guide 3](03-what-really-ran.md).

## 1.5 The blog's "all the same score" warning

If all eight attempts score the same, every advantage is 0, and 0 × anything = 0: **the model learns nothing from that prompt**. This happens when a task is far too hard (all fail) or far too easy (all succeed).

That is the blog's argument for picking a strong base model: a model that sometimes gets it right gives you *mixed* groups, and only mixed groups teach.

One precision: the condition is "all **equal**", not "all **bad**". Eight bad paintings with *different* scores still teach something. So a finely graded reward ("20% recognisable, 35% recognisable") rescues hard prompts where a yes/no reward would go silent. We use that in our own plan.

## 1.6 The full loop

![The RL loop](../figures/rl_loop.svg)

1. **Sample.** The current model paints each prompt 8 times.
2. **Score.** The renderer paints; a reward turns each painting into a number.
3. **Compare.** Numbers become advantages inside each group.
4. **Update.** One small step for the model's knobs. How small is the **learning rate**.
5. Repeat with the *new* model, because its mistakes are now different.

You can run this whole loop yourself in under a minute: [`learn/toy_grpo.py`](../learn/toy_grpo.py) replaces the giant model with 21 numbers, keeps the blog's real renderer and a real reward, and learns to paint an orange. It is about 60 lines of actual algorithm. Read it next to this page.

![Toy policy learning to paint an orange](../figures/toy_grpo.png)

Look at the pictures from left to right. The policy starts pink and too small, tries `ink`, then `vermilion`, and settles on `ochre`: nobody told it the colour; ochre just kept winning its groups. The leaf ends up in the *wrong place*, though. It is tiny, so moving it barely changes the reward. **A model learns what the reward can see, and nothing else.** Remember that when you design yours.

## 1.7 Online, offline, and "on-policy"

- **On-policy**: you learn from attempts made by the model *as it is now*.
- **Off-policy / offline**: you learn from stored attempts, made by an older version or by someone else.

Old attempts go stale. Advice about mistakes you no longer make is not useful, and pushing on it can harm. The blog's framework only had an *offline* trainer, so the team looped it: sample, save to disk, train, load the new model, sample again. Inside one round the attempts age by at most 6 small updates, so in practice it is close to online. Fireworks' recipe does it properly: fresh samples for every single update.

**Clipping** (from PPO, also in GRPO) is the safety belt for slightly stale data: if a token has already become 20% more or less likely than when it was sampled, stop pushing it.

## 1.8 SFT, DPO, GRPO: which tool when

| | **SFT** (supervised fine-tuning) | **DPO** (direct preference optimization) | **GRPO** |
|---|---|---|---|
| You need | Good examples | Pairs: "A is better than B" | A way to *score* any attempt |
| It says | "Write exactly this" | "More like A, less like B" | "More of what beat its siblings" |
| Best at | Teaching a format, a new language, the basics | Taste, when you have many comparisons and cannot score | Going beyond your examples |
| Weakness | Never better than its examples; can recite them | Learns from a fixed pile; goes stale | Needs lots of sampling; will exploit a sloppy reward |

The usual order is **SFT first, RL second**: SFT gets the model to the point where some attempts succeed, and RL takes it from there. In one study on drawing with code, RL alone reached an error of 14.2, SFT alone 8.6, and SFT then RL **4.4** ([RLRF](https://arxiv.org/abs/2505.20793), lower is better).

## 1.9 Three ways RL goes wrong

**Reward hacking.** The model finds a way to score without doing the job. A classic from drawing models: they learn to *write the word* "pig" on the canvas, because image recognisers read. The blog's countermeasure is neat. It also scores the mirror image: a painted pig survives a mirror, the word "pig" does not.

**Collapse.** The model finds one painting that scores well and repeats it. Variety dies, and with it the mixed groups that learning needs. The blog's scripts stop a run when too many attempts open with the same eight words.

**Judging yourself by your own exam.** If you train on a score, that score *will* go up; that proves little. You need a **held-out test**: things never trained on, and ideally an examiner never trained against. "Held-out" is the word to look for in any RL claim.

## 1.10 Three words about the machinery

**Mixture of experts (MoE).** Inkling 2 Small has 594 billion parameters, but each layer holds 384 "expert" blocks and each token visits only 8. So about 17 billion are active per token. You pay memory for all of them and compute for few.

**LoRA (low-rank adaptation).** Instead of changing billions of numbers, freeze the model and add small trainable side-matrices. The blog's adapter has 117 million numbers: 0.02% of the model, 234 MB on disk instead of 390 GB. **Rank** (64 here) is the width of the side-matrices; **alpha** (128) scales their effect.

**Quantization.** Storing numbers with fewer bits. NVFP4 uses about 4 bits per weight instead of 16, which is why 594 billion parameters fit in roughly 390 GB. You cannot easily train 4-bit numbers, which is one more reason to freeze them and train a LoRA on top.

---

**Check yourself.** If you can answer these, go on.

1. A group scores 2, 2, 2, 2. What is learned? *(Nothing: all advantages are 0.)*
2. A group scores −1, −1, −1, −0.5. Is anything pulled up? *(By the textbook rule yes: the −0.5 is above average. By the team's own rule no: they never pull up a disliked painting.)*
3. Why not simply train on the judge's favourite paintings with SFT? *(You can; it is called best-of-N and it is our step 3. But it only teaches "do this", never "stop doing that".)*

Next: [the blog, line by line](02-blog-line-by-line.md).
