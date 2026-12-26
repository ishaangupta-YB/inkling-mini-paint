# RL methods and related work for the Inkling-2-Small watercolor blog

> **Correction after this note was written:** the judge's rubric, the votes and the reference pictures *are* published in the dataset (`stage3/judge-spec.json`, `stage3/round01.jsonl`, `references/`). Fireworks supports this model and trains LoRA on its attention and expert layers (guide 05).

Date of research: 2026-12-26. "Opened" means the paper PDF, page or code file was downloaded and the quoted part read. Items known only from an abstract are marked **[abstract only]**. "The blog" is https://huggingface.co/spaces/xikron/inkling-2-small-multimedia (text source: [writeup.md](https://huggingface.co/spaces/xikron/inkling-2-small-multimedia/raw/main/writeup.md)). "The code README" is the team's [competition/watercolor/README.md](https://raw.githubusercontent.com/xikronz/halo/ft-inkling-watercolor/competition/watercolor/README.md).

## 0. What the blog's own code says (needed to choose the right fixes)

### Takeaway
The code is more specific than the blog, and in places disagrees with it. Stage 3 is not textbook GRPO: it uses a hand-made "signed" advantage with a plain REINFORCE loss, no std normalisation, no KL and no importance ratio. The judge's held-out score barely moved from round 9 to round 20 while the recogniser score rose about 7 points.

### Cited Findings
- **Advantage actually used in stage 3 rounds:** `c = (reward - group mean) / 4`, then "signed": a try with reward < 0 gets `min(c, 0)`, reward > 0 gets `max(c, 0)`, reward 0 gets nothing. Pushes are scaled down so their token-weighted sum never exceeds the pulls. An unpainted reply scores -4; a repaired program loses 0.25, one with a line left out loses 0.5. — [s3_groups.py](https://raw.githubusercontent.com/xikronz/halo/ft-inkling-watercolor/competition/watercolor/scripts/s3_groups.py)
- **Loss and hyperparameters:** `policy_gradient_formulation: reinforce` (loss = -advantage x log-prob), `kl_beta: 0.0`, `min_log_prob: -9.2`, one epoch, constant learning rate, LoRA r=64 alpha=128 on attention only. — [stage3b.yaml](https://raw.githubusercontent.com/xikronz/halo/ft-inkling-watercolor/competition/watercolor/recipes/stage3b.yaml). Learning rate 2e-5; 117.2M trainable parameters; 48 things x 8 tries per round. — [code README](https://raw.githubusercontent.com/xikronz/halo/ft-inkling-watercolor/competition/watercolor/README.md)
- **Stage 2 is different:** it *does* use group z-score (mean/std) advantages, on groups of only 3 tries, learning rate 3e-5, `kl_beta: 0.0`. — [stage2.yaml](https://raw.githubusercontent.com/xikronz/halo/ft-inkling-watercolor/competition/watercolor/recipes/stage2.yaml)
- **Judge scale is only 7 values:** -4, -1, -0.5, 0, 0.5, 1, 4; all tries of one request are scored in one call, in shuffled order. — [judge_pref.py](https://raw.githubusercontent.com/xikronz/halo/ft-inkling-watercolor/competition/watercolor/scripts/judge_pref.py)
- **Headline metric:** "read" = SigLIP2's top-1 label is the thing asked for (or a listed alias) among the QuickDraw labels plus the test motif things, with the text "a watercolor painting of a ...". The separate `reward = gate * seen * size` uses the geometric mean of the probability on the picture and its mirror image, because "a painted thing survives the mirror, painted letters do not, so writing the word does not pay". — [reward.py](https://raw.githubusercontent.com/xikronz/halo/ft-inkling-watercolor/competition/watercolor/reward.py)
- **In that code, `read` is the argmax on the un-mirrored picture only**, so the mirror defence protects `reward`, not the headline number. — [reward.py](https://raw.githubusercontent.com/xikronz/halo/ft-inkling-watercolor/competition/watercolor/reward.py)
- **Team's held-out table** — [code README](https://raw.githubusercontent.com/xikronz/halo/ft-inkling-watercolor/competition/watercolor/README.md):

| Adapter | Seeds | Painted | Read as the thing | Judge 0-1 (painted only) |
|---|---|---|---|---|
| released model | 3 | 644/816 | 191/816 (23.4%) | 0.490 |
| stage 2 step 5 | 1 | 267/272 | 144/272 (52.9%) | 0.563 |
| stage 3 round 9 | 3 | 810/816 | 464/816 (56.9%) | 0.625 |
| stage 3 round 20 | 3 | 807/816 | 520/816 (63.7%) | 0.636 |

- Paired by thing, round 20 vs round 9: read +6.9 +/- 3.2 points; judge +0.009 +/- 0.010, "inside the noise". No pair of rounds 14/16/20 differs by more than 1.2 standard errors. — [code README](https://raw.githubusercontent.com/xikronz/halo/ft-inkling-watercolor/competition/watercolor/README.md)
- **Second look as tried:** one round only, 64 first tries x 8 answers, reward = the judge's score of what is left on the paper (final quality, not improvement). It did not beat the untrained second look. — [code README](https://raw.githubusercontent.com/xikronz/halo/ft-inkling-watercolor/competition/watercolor/README.md)
- **Split:** training things are QuickDraw labels minus an excluded list and motif things, with one in six held out by a SHA-256 hash; each round draws a fresh random sample from the *same* training list. — [common.py](https://raw.githubusercontent.com/xikronz/halo/ft-inkling-watercolor/competition/watercolor/common.py)
- **The held-out test ran after every round from 10 on**, and the rounds were compared on it. — [code README](https://raw.githubusercontent.com/xikronz/halo/ft-inkling-watercolor/competition/watercolor/README.md)
- The chain also has guards: it stops if painted share falls under 90%, clean programs fall 10 points, or sibling programs open alike too often (a diversity alarm). — [job_s3b_chain.sh](https://raw.githubusercontent.com/xikronz/halo/ft-inkling-watercolor/competition/watercolor/as_run/job_s3b_chain.sh)

### Inferences
- **The prompt pool is small.** I ran the split logic on the published label file: 345 labels -> 275 askable -> **225 training things, 50 held out (16 spent earlier + the 34 test things)**. Replaying the per-round random draw, rounds 2-20 make 912 draws covering 222 of the 225 things, about 4 visits each. So the blog's "every round paints new things" means a new draw, not unseen things. (My computation, not a figure the team reports.)
- **Few optimiser steps.** 384 tries / (4 rows x 8 accumulation x 2 GPUs) = 6 steps a round, matching the `checkpoint-6` names; about 114 steps for rounds 2-20.
- **Part of the headline gain is "it paints at all".** Among tries that painted, the released model reads 191/644 = 29.7% and round 20 reads 520/807 = 64.4%. The rest of the 23.4 -> 63.7 gain comes from fixing the 21% of tries that failed to paint.
- **Most of the gain came before stage 3**: 23.4 -> 52.9 by the end of stage 2 (one seed), then +10.8 points over 20 stage 3 rounds.
- **The metric likely has a ceiling below 1.0.** Held-out names include `cup` and `pickup truck`, while `mug`, `coffee cup` and `truck` are competing labels and are not aliases for them in `common.ALSO`.
- The published adapter is described as round 24 in the blog but round 20 in the code README. Treat this as an unresolved discrepancy.

### Gaps
- Judge rubric (`judge-spec.json`), votes and reference pictures are not published.

## 1. Core definitions with primary sources

### Takeaway
All these methods share one idea: raise the log-probability of samples in proportion to how much better than a baseline they were. They differ in the baseline (critic vs group mean), in how far one update may move (clip, KL), and in the data (rewards vs preference pairs).

### Cited Findings
- **Policy gradient (REINFORCE family):** `g = E_t[ grad log pi(a_t|s_t) * A_t ]`, with A_t an estimate of the advantage. Repeating many updates on the same samples "often leads to destructively large policy updates". — [PPO, arXiv 1707.06347, eq. 1-2](https://arxiv.org/abs/1707.06347)
- **PPO clipping:** with ratio `r_t = pi_new/pi_old`, `L_CLIP = E_t[ min( r_t A_t, clip(r_t, 1-eps, 1+eps) A_t ) ]`, e.g. eps = 0.2; it removes the incentive to move the ratio outside the band. — [arXiv 1707.06347, eq. 7](https://arxiv.org/abs/1707.06347)
- **GRPO objective:** `J = E[ (1/G) sum_i (1/|o_i|) sum_t { min( r_it A_i, clip(r_it, 1-eps, 1+eps) A_i ) - beta * KL(pi_theta || pi_ref) } ]`. — [DeepSeekMath, arXiv 2402.03300, eq. 3](https://arxiv.org/abs/2402.03300)
- **GRPO advantage:** `A_i = (r_i - mean(r)) / std(r)`, the same for every token of sample i. It replaces PPO's critic. — [arXiv 2402.03300, sec. 4.1.2](https://arxiv.org/abs/2402.03300)
- **GRPO KL estimator (per token, always positive):** `pi_ref/pi_theta - log(pi_ref/pi_theta) - 1`. — [arXiv 2402.03300, eq. 4](https://arxiv.org/abs/2402.03300)
- **DeepSeekMath settings:** 64 outputs per question, learning rate 1e-6, KL coefficient 0.04, batch 1024, and "only a single update following each exploration stage". Compare: the blog uses 8 per prompt and 384 tries a round. — [arXiv 2402.03300, sec. 4.2](https://arxiv.org/abs/2402.03300)
- **DPO loss:** `L = -E[ log sigmoid( beta log(pi(y_w|x)/pi_ref(y_w|x)) - beta log(pi(y_l|x)/pi_ref(y_l|x)) ) ]`; it needs only (preferred, rejected) pairs, no reward model or sampling. — [arXiv 2305.18290, eq. 7](https://arxiv.org/abs/2305.18290)
- **RLHF reward model:** trained on human comparisons with `-log sigmoid( r(x,y_w) - r(x,y_l) )`, then optimised with PPO. A 1.3B InstructGPT was preferred to 175B GPT-3. — [InstructGPT, arXiv 2203.02155](https://arxiv.org/abs/2203.02155)
- **LoRA:** `h = W0 x + (alpha/r) B A x`; W0 frozen, B starts at zero so training starts from the unchanged model. — [arXiv 2106.09685, sec. 4.1](https://arxiv.org/abs/2106.09685)
- **SigLIP loss:** `-(1/|B|) sum_i sum_j log[ 1 / (1 + exp( z_ij(-t x_i . y_j + b) )) ]`, z = +1 for matching pairs and -1 otherwise; each image-text pair is an independent yes/no question. — [arXiv 2303.15343, sec. 3.2](https://arxiv.org/abs/2303.15343)
- **SigLIP 2 B/16 at 224 px (the blog's recogniser):** 78.2% ImageNet zero-shot vs 76.2% for SigLIP. At 512 px the same size reaches 81.2%. — [arXiv 2502.14786, Table 1](https://arxiv.org/abs/2502.14786)

### Inferences
- **Zero-shot scoring in plain words:** embed the painting, embed "a watercolor painting of a pig" for every label, and pick the closest. It asks "which of these labels fits best?", not "is this a good pig?".
- The blog's equation (std-normalised) describes standard GRPO and matches stage 2; its stage 3 code divides by a fixed 4, not by std. An explainer should say so.
- The blog's text calls the recipe SFT + GRPO + DPO, but its method section and code README describe only SFT and offline GRPO. I found no DPO stage in the files I read. The nearest thing is a script that builds chosen/rejected pairs from stage 1 votes for Halo's SMPO, a margin-based preference loss ([pref_pairs.py](https://raw.githubusercontent.com/xikronz/halo/ft-inkling-watercolor/competition/watercolor/scripts/pref_pairs.py)); I could not confirm it was used for the published adapter.

### Gaps
- Williams 1992 (original REINFORCE) is cited from memory; the PDF I fetched did not extract to readable text.

## 2. Known failure modes and fixes

### Takeaway
For this setup the most relevant problems are: a small prompt pool with 8-try groups, coarse 7-level rewards, and an attention-only LoRA. Std-normalisation bias matters for stage 2 (groups of 3) but not stage 3, which avoids std. Stale rollouts matter little because every round resamples.

### Cited Findings
**Zero-variance groups**
- If all rewards in a group are equal, the advantage and gradient are zero, which shrinks the effective batch. DAPO's Dynamic Sampling over-samples and keeps only mixed groups. — [DAPO, arXiv 2503.14476, sec. 3.2](https://arxiv.org/abs/2503.14476)
- DAPO's cumulative AIME24 results: naive GRPO 30 -> +overlong filtering 36 -> +Clip-Higher 38 -> +soft overlong punishment 41 -> +token-level loss 42 -> **+dynamic sampling 50**. — [arXiv 2503.14476, Table 1](https://arxiv.org/abs/2503.14476)
- With binary rewards, prompts whose success rate is under about ln2/G rarely give signal. The gain from a schedule that adapts G shrinks with longer training. — [The Capability Frontier of GRPO, NeurIPS 2026](https://neurips.cc/virtual/2026/poster/152642) **[abstract only]**

**Std normalisation**
- Dividing by group std over-weights prompts that are nearly all-right or nearly all-wrong ("difficulty bias"); dividing by length favours short good answers and long bad ones. Dr. GRPO removes both. — [arXiv 2503.20783, sec. 3.1-3.2](https://arxiv.org/abs/2503.20783)
- In the closest public painting run, one gate rejection shrank every other advantage in its group; switching `scale_rewards` from group to none was one of four changes that unlocked learning. — [HF watercolour blog](https://huggingface.co/blog/train-to-paint-with-code)
- Counter-evidence: with several summed rewards, GRPO without std scored 0% correct format vs 76.3% with std (1.5B tool calling). — [GDPO, arXiv 2601.05242, Table 2](https://arxiv.org/abs/2601.05242)

**Tiny score gaps blown up ("illusory advantage")**
- When a pointwise reward model gives nearly equal scores in a group, normalising turns noise into large advantages and drives reward hacking. — [Pref-GRPO, arXiv 2508.20751](https://arxiv.org/abs/2508.20751)

**Multi-reward normalisation**
- Summing rewards and then normalising can map different reward mixes to the same advantage. GDPO normalises each reward inside the group, sums, then normalises over the batch. Average accuracy: base 17.9, GRPO 30.2, GDPO 32.8 (1.5B); 39.2 -> 40.9 (3B). — [arXiv 2601.05242, Table 2](https://arxiv.org/abs/2601.05242)

**Small groups are noisy**
- With few samples the group mean is noisy and advantages flip sign. Qwen3-1.7B on GSM8K: 78.90% at G=2 vs 84.53% at G=8; a median baseline lifts G=2 to 83.54%. The benefit mostly vanishes by G=8. — [MC-GRPO, arXiv 2601.22582](https://arxiv.org/abs/2601.22582). (One GSM8K ablation table in the version I read still carries the caption "All numbers are placeholders", so treat the exact figures with care.)
- Contradicting view: 2-sample GRPO keeps 97.6% of 16-sample performance at 12.5% of the rollouts. — [arXiv 2510.00977](https://arxiv.org/abs/2510.00977) **[abstract only]**

**Token vs sequence ratio; MoE stability**
- GSPO clips one length-normalised ratio per response, `s_i = (pi_new(y)/pi_old(y))^(1/|y|)`, instead of one per token, and reports notably more stable RL for MoE models. — [arXiv 2507.18071, eq. 5-7](https://arxiv.org/abs/2507.18071)

**Offline / stale rollouts**
- Online sampling clearly beat offline sampling late in training in DeepSeekMath's comparison, while early on they were similar. — [arXiv 2402.03300, sec. 5.2.1](https://arxiv.org/abs/2402.03300)
- In asynchronous GRPO the largest stable learning rate falls as about 1/S (S = steps between syncs); the product S x lr sets the stability boundary. — [arXiv 2607.01083](https://arxiv.org/abs/2607.01083)
- CAD-code RL: see section 4 (online +5 to +9 IoU points vs offline DPO +/-1).

**Entropy and diversity collapse**
- Naive GRPO/PPO entropy falls fast; DAPO raises the upper clip (0.2 low / 0.28 high) to keep exploration. — [arXiv 2503.14476, sec. 3.1](https://arxiv.org/abs/2503.14476)
- In the HF watercolour runs, paintings within a run converged to look alike; the author blames a single-subject reference pool. — [HF watercolour blog](https://huggingface.co/blog/train-to-paint-with-code)
- A cluster-based "creativity bonus" gave 13-18% more semantic diversity at matched quality in image generation. — [DiverseGRPO, arXiv 2512.21514](https://arxiv.org/abs/2512.21514) **[abstract only; diffusion models]**

**LoRA for RL**
- "LoRA fully matches the learning performance of FullFT when running policy gradient algorithms ... even with ranks as low as 1." Learning rate should be about 10x the full fine-tuning one and is nearly independent of rank. — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
- **"Attention-only LoRA significantly underperforms MLP-only LoRA"**, including on a sparse MoE and in an RL test on MATH; higher rank does not fix it. — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
- HF watercolour: a hand-written target list reached only 10 of 40 layers of an MoE; switching to `all-linear` plus learning rate 2e-5 -> 5e-5, constant schedule and no reward scaling took flat curves to learning (four changes together, not separated). — [HF watercolour blog](https://huggingface.co/blog/train-to-paint-with-code)
- A sibling Inkling-2-Small drawing project trained rank-32 LoRA on **all linear layers including the MoE experts**, with GSPO. — [model card](https://huggingface.co/madpanch/inkling-2-small-continuous-line-art)

**Compute allocation and curriculum**
- With fixed compute, the best number of rollouts per prompt grows with budget then saturates; prompts per batch is mainly a stability knob but must stay above a minimum on hard sets. — [IsoCompute Playbook, arXiv 2603.12151, sec. 4](https://arxiv.org/abs/2603.12151)
- **Small training sets saturate early**: with 500 problems validation peaked at n=256 and degraded at 512; with 6k it still improved at 512. The advice for small sets is more prompts, fewer rollouts. — [arXiv 2603.12151, sec. 5.2](https://arxiv.org/abs/2603.12151)
- Easy tasks benefit from KL/entropy terms; hard ones do best without; scale learning rate with sqrt(batch). — [arXiv 2603.12151, sec. 3](https://arxiv.org/abs/2603.12151)

### Inferences
- **The blog trains attention-only LoRA with frozen experts** — exactly the configuration LoRA Without Regret found weakest. This is a strong, cheap-to-test suspect for the plateau, though no one has tested it on this task.
- Staleness is a weak suspect: each round samples from the current adapter and takes about 6 steps, so rollouts are at most 6 steps old.
- "Signed" advantages give zero gradient to any try scored 0, and to any positive try below its group mean. When a good policy puts most tries at 0.5-1, few tries carry signal. This may explain part of the levelling off.

### Gaps
- No paper found that isolates group size, prompt count and LoRA targets on a rendered-drawing task.
- HF's claim that LoRA Without Regret gives 5e-5 as a GRPO ceiling is HF's statement; I did not find that number in the article's text (its learning-rate results are plots).

## 3. Reward hacking with VLM judges and CLIP/SigLIP rewards

### Takeaway
Hacking is well documented for exactly this kind of reward. The best-supported defences are: ban or strip text, rank tries against each other instead of scoring alone, read token probabilities instead of a sampled score, combine conservative judges, and always evaluate with a judge that was never trained against.

### Cited Findings
**Typographic hacks**
- SVG RL models learned to render the prompt as `<text>` to inflate CLIP-type rewards; the fix was stripping text elements and adding a VLM evaluator to the reward. Other hacks: a 1x1 viewBox, and programs shrinking until collapse. — [RLRF, arXiv 2505.20793, app. A.5](https://arxiv.org/abs/2505.20793)
- SGP-RL also bans text elements and filters text-related prompts. — [arXiv 2509.05208, app. D.3](https://arxiv.org/abs/2509.05208)
- CLIP has specific attention heads that carry written-text information; removing them improves accuracy by up to 22% on a typographic ImageNet-100 with under 1% clean loss. — [Dyslexify, arXiv 2508.20570](https://arxiv.org/abs/2508.20570)
- The blog's own mirror trick is a cheap defence for `reward`, not for the headline `read` (section 0). — [reward.py](https://raw.githubusercontent.com/xikronz/halo/ft-inkling-watercolor/competition/watercolor/reward.py)

**Pairwise ranking**
- Pref-GRPO uses each image's win rate within the group. UniGenBench overall: base 61.30, score reward 63.62, *same scores turned into win rates* 64.32, native pairwise reward **69.46**. — [arXiv 2508.20751, Table VIII](https://arxiv.org/abs/2508.20751)
- Its cost grows: 8 per group = 7 s vs 3 s a step; 16 per group = 22 s vs 5 s. — [arXiv 2508.20751](https://arxiv.org/abs/2508.20751)
- The original watercolour project: 0-10 judge scores "came back compressed near zero"; five quality judges correlated at 0.85-0.95. Moving to pairwise wins against a hand-rated pool reached the old plateau three times faster and passed it. — [Narreddi & Franz](https://surya.website/rling-qwen-to-paint-with-code)

**Reading the judge's logits**
- PaperAvocado uses the judge's Yes-minus-No logit margin, minus the group's trimmed mean. Independent-judge score: geometry reward 26.8, uncentred Yes-probability 29.2, **centred margin 54.6**; a shuffled-reference placebo gives 27.1. The training judge never scores the tables. — [arXiv 2612.11037, Table 4](https://arxiv.org/abs/2612.11037)

**Rubrics**
- Rubric-based rewards beat direct Likert judge scores by up to 31% relative on HealthBench. — [Rubrics as Rewards, arXiv 2507.17746](https://arxiv.org/abs/2507.17746) **[abstract only; text tasks]**
- For figure-to-SVG, replacing a 4-axis rubric with one overall score cost 3.2 points (Gemini judge) and 2.4 (GPT judge); using DINO similarity instead cost 3.8 and 3.1. — [VFIG, arXiv 2603.24575, Table 4](https://arxiv.org/abs/2603.24575)
- Rubrics can still be hacked. A weak verifier (GPT-4o-mini) produced about 7x more false credit than a strong one, with false credit among newly credited items rising 39% -> 65%. Even with a strong verifier, rubric judges preferred the RL model on 85.8% of prompts while rubric-free judges preferred the *base* on 78.4%. — [arXiv 2605.12474](https://arxiv.org/abs/2605.12474)

**Over-optimisation and ensembles**
- True reward first rises then falls with distance from the start, `R_RL(d) = d(alpha - beta log d)`, d = sqrt(KL). — [Gao et al., arXiv 2210.10760](https://arxiv.org/abs/2210.10760)
- Taking the minimum, or mean minus variance, over an ensemble of reward models "practically eliminates" over-optimisation for best-of-n and always reduces it for PPO; a small KL penalty helps. — [Coste et al., arXiv 2310.02743](https://arxiv.org/abs/2310.02743) **[abstract and method section]**
- In robot RL, VLM judges work better giving scores than yes/no verdicts, and small distilled judges matched the strongest at over 100x lower cost. — [NeurIPS 2026 page](https://neurips.cc/virtual/2026/162911) **[abstract only]**

**Blind captioning**
- Ask a VLM "is this a pelican?" and it says yes; ask cold what it is and only 40% of 139 frontier-model drawings came back "pelican". — [HF pelican article](https://huggingface.co/blog/sergiopaniego/pelican-env-openenv)

### Inferences
- The blog's judge already scores all tries of a request in one call, which is a partial form of ranking, but then maps them to 7 coarse levels. Asking for a full ranking or pairwise wins is the smallest change with direct evidence.
- If SigLIP2-base becomes part of the training reward, it can no longer be the headline test. Keep a different recogniser (other family, larger size) plus a blind-caption VLM as the held-out test.

### Gaps
- No measurement found of SigLIP 2 specifically being fooled by painted words in stroke-based paintings.

## 4. Closest related work: RL for rendered visual programs

### Takeaway
Two public projects are near-twins: Hugging Face's watercolour environment, and a continuous-line project on the *same base model*. The academic SVG/CAD papers add the clean ablations: SFT first, online RL, visual feedback in the loop, and per-step rewards.

### Cited Findings
**The three environments the blog mentions (it gives no links)**
- **Watercolour — found.** [Blog, 3 Sep 2026](https://huggingface.co/blog/train-to-paint-with-code); [environment Space](https://huggingface.co/spaces/HuggingEnvs/watercolour-env). The organisation now appears as [FineEnvs](https://huggingface.co/FineEnvs). It reproduces [Narreddi & Franz, Mar 2026](https://surya.website/rling-qwen-to-paint-with-code).
  - Setup: Qwen3.5-35B-A3B writes p5.brush JavaScript; reward = 0.05 gate + 0.05 length + 0.60 pairwise judge + 0.30 HPSv3; pool of 178 hand-rated model paintings; 8 rollouts a step, one subject.
  - Mean reward, first vs last third: HPS-only 0.58 -> 0.71 (60 steps), judge-led 0.45 -> 0.72, HPS-led 0.57 -> 0.82 (110 steps). These are *training* rewards, not held-out.
  - Most early gain was bad paintings becoming rare: in HPS-only the best painting rose +0.034 while the median rose +0.155. Only the pairwise runs improved the top.
  - Infrastructure failures scored as 0.0 trained the model on noise (1.5% of rollouts, 5.2% at worst); returning `None` fixed it. — all [HF blog](https://huggingface.co/blog/train-to-paint-with-code)
- **Single-line tracing — probable match, not confirmed.** [Panchangam18/continuous-line-art](https://github.com/Panchangam18/continuous-line-art), [weights](https://huggingface.co/madpanch/inkling-2-small-continuous-line-art): **Inkling-2-Small**, GSPO, LoRA on all linear layers.
  - Three stages: 60 penguin prompts, 140 text prompts, 320 photos to trace. The model draws one stroke per turn for up to 20 turns, seeing the canvas each time.
  - Held-out reward, ours / Opus 5.5 / Gemini 3.1 Pro / GPT-6.1 Sol: penguins 0.70/0.67/0.50/0.77; prompts 0.58/0.66/0.63/0.75; photos 0.47/0.42/0.42/0.53. No untrained-Inkling baseline is given.
  - Reward ideas to copy: pairwise wins in both orders read from "A"/"B" logprobs, a blind subject guess, tangle/retrace penalties, any text scores 0, and sampling tasks whose rewards still vary within a group. — [README](https://raw.githubusercontent.com/Panchangam18/continuous-line-art/main/README.md), [recipes.py](https://raw.githubusercontent.com/Panchangam18/continuous-line-art/main/src/line_art/recipes.py)
  - Another small one-line project: [hkeshhk/continuous-line-rl-qwen3-vl-2b](https://huggingface.co/hkeshhk/continuous-line-rl-qwen3-vl-2b), 2-turn GRPO on an 8 GB GPU; self-reported SigLIP 0.449 -> 0.645 between two versions that also changed the token budget.
- **Anime-style pen drawing — not found.** See Gaps.
- **Pelican SVG environment (HF):** GRPO on Qwen3-1.7B raised training reward 0.190 -> 0.496 (judge off) and 0.074 -> 0.198 (judge on), but the held-out semantic score stayed near zero (0.0049 untrained; 0.0075 and 0.0023 trained). Advice: "check how often your judged term is non-zero on the base model". — [article](https://huggingface.co/blog/sergiopaniego/pelican-env-openenv)

**SVG, sketch and CAD papers**
- **RLRF** (image/text to SVG): SFT then RL. MSE: base 23.1, SFT 8.6, RL without SFT 14.2, **SFT + RL 4.4**. Going from 8 to 64 rollouts kept improving; removing KL helped; temperature about 1.0-1.2 was best. — [arXiv 2505.20793, Table 2, sec. 5.2](https://arxiv.org/abs/2505.20793)
- **SGP-RL (text to SVG with SigLIP Base reward):** Qwen-2.5-7B average VQA score **0.325 -> 0.596**, level with Claude 3.7 Thinking (0.584). SigLIP beat CLIP as the reward (0.596 vs 0.571). Trained on 95,026 prompts. — [arXiv 2509.05208, Tables 1 and 3](https://arxiv.org/abs/2509.05208)
- **Reason-SVG:** SFT + GRPO with a four-part reward. Removing the semantic term dropped CLIPScore 0.345 -> 0.289; removing the render check dropped valid SVGs 97.8% -> 82.5%. — [arXiv 2505.24499, Table 3](https://arxiv.org/abs/2505.24499)
- **RefineSVG (draw, look, correct once):** full system vs RL without the look step, DINO: 0.8872 vs 0.8720 (3B), **0.9207 vs 0.8798 (7B)**. Without cold-start correction examples: 0.7894 (3B), 0.8886 (7B). Showing a difference map instead of the plain render: +0.009 (3B), +0.019 (7B). It has a target image to compare to. — [arXiv 2607.27699, Table 2](https://arxiv.org/abs/2607.27699)
- **Sketching one part at a time (Qwen2.5-VL-3B):** Long-CLIP single-turn RL 0.281, multi-turn with only a final reward 0.286, **multi-turn with a reward each step 0.298**. — [arXiv 2603.19500, Table 1](https://arxiv.org/abs/2603.19500)
- **cadrille (CAD code), IoU from images:** SFT 86.1 / 77.6 / 56.1, offline DPO 86.9 / 78.5 / 56.0, **online RL 92.2 / 84.6 / 65.0** on DeepCAD / Fusion360 / CC3D. Invalid programs on CC3D fell 7.7% -> 0.1%. It also mines hard examples. — [arXiv 2505.22914, Table 2](https://arxiv.org/abs/2505.22914)
- **IntroSVG:** SFT + DPO with an inference-time draw-critique-revise loop; early failures are recycled as correction data. — [arXiv 2603.09312](https://arxiv.org/abs/2603.09312) **[abstract only]**
- **SketchAgent:** no training; an off-the-shelf multimodal LLM draws string-based strokes on a canvas. — [arXiv 2411.17673](https://arxiv.org/abs/2411.17673) **[abstract only]**
- **SVGenius:** 2,377-query benchmark, 22 models; all degrade as complexity rises. — [arXiv 2506.03139](https://arxiv.org/abs/2506.03139) **[abstract only]**

### Inferences
- The team's failed second look matches the RefineSVG finding: they trained it one round, with no cold-start examples, and rewarded final quality only. It is weak evidence against the idea itself.

### Gaps
- **No anime-style pen-drawing RL environment was found** after three web searches and Hugging Face Hub name searches (the last Hub searches may be incomplete, since the IP was rate-limited for a time). Do not present a link for it.
- The link between the blog's "single-line tracing" and the Panchangam project is my inference from topic, base model and date (weights uploaded 2026-12-07).

## 5. Which changes have the best evidence for beating 0.64

### Takeaway
First fix the measurement (34 things is too few), then train more of the network on more things, then sharpen the reward. Look-and-repaint is promising but needs a cold start. Bigger groups help mostly once the prompt pool is larger.

### Cited Findings
The table's effect sizes come from the sources cited in sections 2-4; none was measured on this task.

| Rank | Change | Best evidence (other tasks) | Fit to this setup |
|---|---|---|---|
| 1 | Bigger, cleaner held-out test; separate dev and test things | Team's own SE is 3.2 points even with 3 seeds | Essential; nothing else can be judged without it |
| 2 | LoRA on MLP/experts too, higher learning rate (sweep 2e-5 to 1e-4) | [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/): attention-only clearly worse; HF run went flat -> learning | High; blog uses attention-only at 2e-5 |
| 3 | Many more prompts than 225 things | [IsoCompute](https://arxiv.org/abs/2603.12151): small sets saturate early; [SGP-RL](https://arxiv.org/abs/2509.05208) used 95k prompts | High; each thing is revisited about 4 times by round 20 |
| 4 | Pairwise or logit-margin judge instead of 7-level scores | [Pref-GRPO](https://arxiv.org/abs/2508.20751) +5.8 points; [PaperAvocado](https://arxiv.org/abs/2612.11037) 29.2 -> 54.6 | High |
| 5 | Add a recognisability term (SigLIP-type margin or blind caption), normalised separately | [SGP-RL](https://arxiv.org/abs/2509.05208) VQA 0.325 -> 0.596; [GDPO](https://arxiv.org/abs/2601.05242) +1.7 to +2.6 | High for the headline, but the test must change recogniser |
| 6 | Look and repaint: cold-start SFT, reward each turn | [RefineSVG](https://arxiv.org/abs/2607.27699) +0.015 to +0.041 DINO; [sketch agent](https://arxiv.org/abs/2603.19500) 0.281 -> 0.298 | Medium; the team's one-round try gave nothing |
| 7 | Fully online RL, thousands of steps | [cadrille](https://arxiv.org/abs/2505.22914) +5 to +9 IoU over offline DPO | Medium; rounds are already near-online, so the gain is more steps |
| 8 | Groups of 16-32, keeping mixed groups | [RLRF](https://arxiv.org/abs/2505.20793) improves from 8 to 64; [DAPO](https://arxiv.org/abs/2503.14476) dynamic sampling 42 -> 50 | Medium; do after #3 |

### Inferences
- **Why 34 things is the bottleneck.** Tries of one thing are correlated, so adding seeds helps little. Seed-to-seed spread at round 20 is 0.607-0.665. With an SE of 3.2 points, only gains above roughly 6 points are reliably visible. Four times as many held-out things (about 136) would roughly halve it.
- **Hygiene rules.** Pick checkpoints on a dev set, open the test once. Remove near-duplicates between train and test (`truck` / `pickup truck`, `mug` / `cup`) or group them by family. Report the painted share, recogniser top-1, a second unseen recogniser, a blind-caption VLM, and a small human vote.
- **Best-of-n is a free baseline.** Before any RL, measure picking the best of 8 tries with the judge; RL has to beat that at equal cost.
- **The two goals can split.** Read rose while the judge stayed flat from round 9 to 20. Decide whether "better" means recognisable, tasteful, or both, and give each its own reward and its own test.
- **"Reward on improvement" is not directly proven.** I found evidence for per-turn rewards on canvas quality, not for `score(after) - score(before)`. A pure difference can also be gamed by painting a bad first draft, so pair it with a first-draft reward.

### Gaps
- No source ablates these changes jointly, so the ranking is my judgement and the gains should not be added up.
- Whether Fireworks AI can train this model, or MLP/expert LoRA on it, was outside this assignment and not checked.
