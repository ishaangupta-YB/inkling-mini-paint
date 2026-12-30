# RL design choices for "text prompt -> code -> render -> image judge" at 10k-40k rollouts

Written 30 Dec 2026. Reading key: **[P]** = I opened the primary source (paper PDF text, code or blog) and read the passages cited, not necessarily the whole document. **[A]** = abstract or a search/fetch summary only.
Setup is given in brackets after each claim. "Inference" sections are my reasoning, not measured results.

Closest prior work to our exact task and budget, referred to throughout:
- **Paint-RL** (Stanford with Thinking Machines, 23 Dec 2026): p5.brush watercolours, 8 prompts x 5 rollouts x 800 steps = **32,000 rollouts**. [Code/README](https://github.com/OpenVerify-AI/Paint-RL) [P], [blog](https://open-verify.com/open-ended-rl/) [P].
- **HF "train to paint with code"** (3 Sep 2026): 1 prompt x 8 rollouts x 60-110 steps = **480-880 rollouts**, single subject. [Blog](https://huggingface.co/blog/train-to-paint-with-code) [P].

## 1. Group size (samples per prompt) at a fixed rollout budget

### Takeaway
No study measures group size for a continuous visual/aesthetic reward at 10k-40k rollouts. The nearest evidence says small groups (about 4-8) are right at low budgets and larger ones (16+) pay off only with far more rollouts. 5 and 8 are both defensible; nothing found shows 8 beating 5 or 10 on this kind of task.

### Cited Findings
**Fixed-total-budget studies**
- IsoCompute defines budget C = prompts/batch x n x updates. The compute-optimal n rises with C, then saturates. Small n gains fast and plateaus early. [GRPO, binary maths reward, Qwen2.5-7B / Qwen3-4B / Llama-3.1-8B, ~120k H200-hours, n from 8 to 2,048] — [IsoCompute](https://arxiv.org/abs/2603.12151) [P]
- In its Figures 6-7 (32 prompts/batch), **n=8 is on the frontier from the lowest budgets shown (roughly 10^5 rollouts) up to several hundred thousand**; n=32 and above take over only later (read off the plots by eye). n=8 was the *smallest value tested*, so it says nothing on 4 or 5. — [IsoCompute Figs 6-7](https://arxiv.org/pdf/2603.12151) [P]
- With total batch fixed, it prefers more prompts and smaller n when the number of updates is small, and larger n when updates are many. Prompts/batch had a marginal effect on the Easy set (1.9% range, vs 9.2% for n); on the Hard set they were comparable (2.2% vs 3.1%). — [IsoCompute sec. 4.2](https://arxiv.org/pdf/2603.12151) [P]
- Smaller prompt sets cap the useful n at lower values, because of overfitting. — [IsoCompute sec. 5.2](https://arxiv.org/pdf/2603.12151) [P]
- Independent agreement: G in {4, 8, 16, 32}; "small G preferable at low budgets but large G superior when ample compute is available". Per unique prompt, G=32 was best. [7B, maths] — [Tan et al. 2509.25300, App. B.2](https://arxiv.org/pdf/2509.25300) [P]
- "Capability Frontier of GRPO" (NeurIPS 2026): group size matters because a *binary* group needs both a success and a failure; threshold about ln2/G. A group-size schedule beat the best fixed G at matched budget by 4.2-5.3 points on MATH-500, narrowing with longer training. Binary reward only. — [NeurIPS poster](https://neurips.cc/virtual/2026/poster/152642) [A]

**Fixed number of epochs (NOT fixed budget; small G used fewer rollouts)**
- G = 2, 4, 8, 16 differ little: Qwen-7B average Mean@32 on MATH training was 39.5 / 40.0 / 40.1 / 39.9. 2-GRPO reached 97.6% of 16-GRPO with 12.5% of the rollouts. The authors argue variance depends on total batch size, not group size. They leave continuous rewards to future work. — [It Takes Two, 2510.00977, Table 4 and App. C-E](https://arxiv.org/pdf/2510.00977) [P]
- Conflicting: Qwen3-1.7B on GSM8K scored 78.9% with G=2 vs 84.5% with G=8. Cause: a noisy group mean flips the sign of advantages; a median baseline helps. — [MC-GRPO 2601.22582](https://arxiv.org/pdf/2601.22582) [P]. **Do not cite its Table 3** (fine-grained rewards): the caption says "All numbers are placeholders and will be replaced with actual results".

**Closest visual-code evidence**
- RLRF: raising rollouts per image from 8 to 64 "consistently improves performance" with no saturation. This was at a fixed 150 steps, so 64 used 8x the rollouts; it is not a fixed-budget result. The main run used 32 x 64 x 500 = ~1M rollouts; its Text2SVG run used 16 rollouts x 32 prompts x 1,000 steps. — [RLRF 2505.20793](https://arxiv.org/pdf/2505.20793) [P]
- Used without a group-size ablation: G=5 ([Paint-RL](https://github.com/OpenVerify-AI/Paint-RL) [P]); G=8 ([Reason-SVG](https://arxiv.org/pdf/2505.24499), [RefineSVG](https://arxiv.org/pdf/2607.27699), [RRVF](https://arxiv.org/pdf/2507.20766), [HF blog](https://huggingface.co/blog/train-to-paint-with-code), all [P]).

**Published settings and library defaults**

| Source | Samples per prompt | Other |
|---|---|---|
| [DeepSeekMath](https://arxiv.org/pdf/2402.03300) [P] | 64 | batch 1,024, LR 1e-6, KL 0.04 |
| [DeepSeek-R1](https://arxiv.org/pdf/2501.12948) [P] | 16 | 32 prompts, LR 3e-6, KL 0.001 |
| [DAPO](https://arxiv.org/pdf/2503.14476) [P] | 16 | 512 prompts, LR 1e-6 |
| [TRL GRPOConfig](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_config.py) [P] | **8 (default)** | LR 1e-6 default |
| [Tinker cookbook math_rl](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/recipes/math_rl/train.py) [P] | 4 (default) | 100 groups, LR 1e-5, rank 32 |
| [verl](https://github.com/volcengine/verl/blob/main/verl/trainer/config/rollout/rollout.yaml), [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF/blob/main/openrlhf/cli/train_ppo_ray.py) [P] | 1 (default; users must set it) | |

**Pairwise-judging cost**
- Pref-GRPO measured reward time per step: G=8, 112 requests, 7 s; G=12, 264 requests, 14 s; G=16, 480 requests, 22 s. Pointwise at G=8: 32 requests, 3 s. [FLUX.1-dev, reward model on 4 H800s] — [Pref-GRPO Table IX](https://arxiv.org/pdf/2508.20751) [P]
- Paint-RL scores each group of 5 by full round-robin: 10 pairs x 3 criteria x 4 repeats = 120 calls per group, 960 per step. — [README](https://github.com/OpenVerify-AI/Paint-RL), [verifier.py](https://github.com/OpenVerify-AI/Paint-RL/blob/main/verifier.py) [P]

### Inferences
- Round-robin pairs = G(G-1)/2, so cost **per rollout** grows as (G-1)/2. At Paint-RL's 12 calls per pair and 32,000 rollouts (my arithmetic):

| G | Pairs/group | Calls per rollout | Total calls | Pivot-tournament comparisons (k=2) | Signal kept, 1-1/G |
|---|---|---|---|---|---|
| 4 | 6 | 18 | 0.58M | 9 (worse) | 75% |
| 5 | 10 | 24 | 0.77M | 12 (worse) | 80% |
| 8 | 28 | 42 | 1.34M | 21 (-25%) | 88% |
| 10 | 45 | 54 | 1.73M | 27 (-40%) | 90% |
| 16 | 120 | 90 | 2.88M | 45 (-63%) | 94% |

- "Signal kept" is the standard result that subtracting a mean that includes the sample itself shrinks the expected gradient by 1-1/G. Going from 5 to 8 gains ~10%, 8 to 16 only ~7%, while updates or prompt coverage fall in proportion.
- The main argument for large G in the literature (finding a rare success under a binary reward) mostly disappears with a continuous score, because nearly every group has spread. It still applies if most sketches fail to render.
- Suggested reading for 10k-40k rollouts: G = 5-8, 8 prompts per step, several hundred steps. G=8 rather than 5 is a judgement call paid for in judge calls (1.75x per rollout).

### Gaps
- No fixed-budget group-size sweep with a continuous or pairwise image reward. No fixed-budget result below n=8 in IsoCompute. A cheap A/B (G=5 x 8 prompts vs G=8 x 5 prompts) would be needed to settle it.

## 2. LLM-as-a-Verifier

### Takeaway
It replaces the judge's sampled integer with the expected value over the logprobs of 20 score tokens, averaged over criteria and repeats, on pairs. The only painting-RL evidence is one three-seed study where it beat a cheap absolute judge, but the comparison bundles three changes. For groups of 5 the pivot tournament saves nothing.

### Cited Findings
**Mechanism**
- Prompt shows two candidates and one criterion; the model writes scores in `<score_A>` / `<score_B>`. Reward = mean over C criteria and K repeats of sum p(token) x value(token), with G=20 levels. Letters A-T are used so each level is one token. — [Fine-grained reward docs](https://llm-as-a-verifier.com/docs/advanced_features/fine_grained_reward.html) [P]
- Criteria are scored one at a time and averaged; they can be a dict, list or Markdown file. — [Criteria docs](https://llm-as-a-verifier.com/docs/basic_usage/criteria.html) [P]
- Licence: **MIT** — [LICENSE](https://github.com/llm-as-a-verifier/llm-as-a-verifier/blob/main/LICENSE) [P]. The Paint-RL repo has **no LICENSE file** in the clone I took; the blog footer says OpenVerify is Apache 2.0. Clarify before copying code.

**Logprobs and swapping the model**
- The backend must expose token logprobs. Supported: Gemini through Vertex, any OpenAI-compatible server (vLLM/SGLang) via `OPENAI_BASE_URL`, or a client passed in. On vLLM/SGLang the score tag is prefilled and constrained to the 20 letters. — [FAQ](https://llm-as-a-verifier.com/docs/references/faq.html) [P]
- v0.4.0 (23 Dec 2026) added a Tinker backend and images as candidates. — [CHANGELOG](https://github.com/llm-as-a-verifier/llm-as-a-verifier/blob/main/CHANGELOG.md) [P]
- Images need a multimodal verifier, e.g. `vllm serve Qwen/Qwen3.5-9B`. — [Image docs](https://llm-as-a-verifier.com/docs/multimodal/image_inputs.html) [P]
- GPT/Claude hide logprobs. Workaround: closed model reasons, open model re-scores. On Terminal-Bench V2 at K=1: 80.1% vs 74.9%, ties 10.9% -> 0%. — [Logit-restricted docs](https://llm-as-a-verifier.com/docs/advanced_features/logit_restricted_models.html) [P]
- **Fireworks caveat:** `top_logprobs` must be between 0 and the deployment's `--max-logprobs` limit, **5 by default**. — [Fireworks API reference](https://docs.fireworks.ai/api-reference/post-chatcompletions) [P]. The library requests top 20 and renormalises over what is returned ([source](https://github.com/llm-as-a-verifier/llm-as-a-verifier/blob/main/llm_verifier/fine_grained_reward.py) [P]).

**Measured verification accuracy (coding agents, not images)** — all [paper 2607.05391](https://arxiv.org/pdf/2607.05391) [P], Terminal-Bench V2, Gemini 2.5 Flash
- Granularity 1 -> 20: 73.1% -> 77.5% (K=16). Signal-to-noise moves only 0.775 -> 0.799.
- Repeats 1 -> 16: 74.7% -> 77.5%, diminishing. A discrete judge ties 26.7% of the time at K=1, 5.5% at K=16. One verifier pass roughly equals a 16-repeat discrete judge.
- Single criterion 75.2-76.4%; three-criteria ensemble 78.3%.

**Pivot tournament**
- Ring pass (N pairs, each candidate once in each slot), pick top-k as pivots, compare the rest to pivots. Comparisons = N + k(N-k) + k(k-1)/2; k=2 default. — [Docs](https://llm-as-a-verifier.com/docs/advanced_features/pivot_tournament.html), [code](https://github.com/llm-as-a-verifier/llm-as-a-verifier/blob/main/llm_verifier/pivot_tournament.py) [P]
- N=20 candidates: k=3 uses 4,723 pairs for 66.17% selection accuracy; full round-robin uses 13,111 for 67.42%. — [paper Table 9](https://arxiv.org/pdf/2607.05391) [P]

**As an RL reward**
- MATH + GRPO: only **1.10-1.14x** fewer samples to a target. [Qwen3-8B on Tinker, G=16, 64 groups, LR 2e-5, weight 0.1, 3 seeds, Gemini 2.5 Flash] — [RL docs](https://llm-as-a-verifier.com/docs/advanced_features/reinforcement_learning.html), [App. B.7](https://arxiv.org/pdf/2607.05391) [P]
- Painting: held-out score at step 800 **0.765 vs 0.686** for the judge baseline; 1.23-1.69x fewer steps to a target score. [3 seeds, 250 paintings per evaluation, graded by DeepSeek-V4.1-Flash which never enters the reward] — [blog](https://open-verify.com/open-ended-rl/) [P]
- The absolute judge's top-of-group tie rate rose from 33% (first 50 steps) to ~61% by step 800; the verifier had none. — [blog](https://open-verify.com/open-ended-rl/) [P]
- Reward = 0.05 compiled + 0.05 length (300-8,000 chars) + 0.90 score. — [README](https://github.com/OpenVerify-AI/Paint-RL) [P]
- The curves are almost identical for the first ~200 steps (8,000 rollouts) and separate after that. Gains slow after about step 730. — [figure](https://github.com/OpenVerify-AI/Paint-RL/blob/main/figures/reward_vs_judge.png) [P, read by eye]

### Inferences
- The painting ablation is **confounded**: the verifier arm is pairwise, 20-level with logprobs and 120 calls/group; the judge arm is absolute, 10-level, 1 repeat and 15 calls/group. It shows "this package beats a cheap absolute judge", not that logprobs are the cause.
- No human study and no diversity metric is reported for painting. Quality is one VLM's opinion using the same three criteria as the reward.
- Source conflict: the README attributes the headline curve to Inkling-Small, the blog to Inkling 2 Mini.
- At G=5 use full round-robin. The pivot method is designed to pick a winner; non-pivots get few comparisons, mostly against strong opponents, so their relative ranks are weaker as GRPO rewards.
- On a 5-logprob endpoint either use a scale of 5 levels or fewer, or measure how much probability the top 5 letters cover. More repeats of a discrete pairwise judge is the fallback (ties 26.7% -> 5.5% at K=16 above).

### Gaps
- No ablation separating logprobs, pairwise context, and number of calls on images. The paper's own limitations: needs logits, hand-written criteria, single-turn RL only ([App. A](https://arxiv.org/pdf/2607.05391) [P]).

## 3. Taste rewards: what works, what is hacked, and diversity

### Takeaway
Every single learned aesthetic score studied gets hacked under RL, usually towards saturation and prompt-ignoring prettiness. Best-supported defences are pairwise comparison within the group, a separate prompt-fidelity term, code-level bans on known exploits, and a held-out judge for stopping. Diversity loss is well documented and must be measured and rewarded explicitly.

### Cited Findings
**Reward models**
- Preference accuracy on HPDv3: HPSv3 76.9%, PickScore 65.6, HPSv2 65.3, LAION-type aesthetic predictor 59.9, ImageReward 58.6. On ImageReward's own test set HPSv3 is 66.8 (MPS 67.5). — [HPSv3 Table 4](https://arxiv.org/pdf/2508.03789) [P; authors' own benchmark]
- HPSv3's authors report less hacking than HPSv2/ImageReward/PickScore. Evidence is qualitative images from SD1.4 after 300 iterations. — [HPSv3 appendix](https://arxiv.org/pdf/2508.03789) [P]
- **Conflicting:** another team training directly on HPSv3 saw "severe reward hacking": attractive images that ignore the prompt (colour image scored above the requested black-and-white one). They switched to a pairwise VLM judge asked in both orders, disagreement = tie. They suggest gating HPSv3 behind a VLM fidelity check (untested). [LLM policy choosing diffusion settings, GRPO] — [LeSAMP 2607.23488](https://arxiv.org/pdf/2607.23488) [P]
- Training on HPS raises HPS and aesthetic scores while compositional correctness falls; combining HPS with an object detector only partly helps. The common failure is structural artifacts. A small dedicated artifact penalty improved realism. [Janus-Pro-1B] — [UCLA 2601.03468](https://arxiv.org/pdf/2601.03468) [P]
- Rubric rewards beat a direct Likert judge by up to 31% relative on HealthBench, and helped smaller judges most. [text, medical/science] — [Rubrics as Rewards](https://arxiv.org/pdf/2507.17746) [P, abstract]. But in SFT-then-RL, rubric RL increasingly rewarded *claims* of compliance without the content. — [OPD before RL 2610.02781](https://arxiv.org/pdf/2610.02781) [P, abstract]

**Pairwise vs pointwise**
- "Illusory advantage": pointwise scores in a group are nearly equal, and dividing by the tiny standard deviation blows up noise. Under HPSv2 image quality collapsed at about step 160 while reward rose. — [Pref-GRPO](https://arxiv.org/pdf/2508.20751) [P]
- Isolating ablation with the same reward model: raw score 63.62, score converted to win rate 64.32, native pairwise judge 69.46 on UniGenBench (base 61.30). [FLUX.1-dev, G=8] — [Table VIII](https://arxiv.org/pdf/2508.20751) [P]
- Same failure in painting: HF set `scale_rewards=none` because "one gate rejection was shrinking every other advantage in the group". — [HF blog](https://huggingface.co/blog/train-to-paint-with-code) [P]. Tinker's cookbook only subtracts the mean. — [data_processing.py](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/rl/data_processing.py) [P]

**Painting-specific (HF blog, one subject, one seed per arm)** — [HF blog](https://huggingface.co/blog/train-to-paint-with-code) [P]
- HPSv3-only mostly made bad paintings rarer (median +0.155, best +0.034). Adding a pairwise judge against hand-rated references moved the top as well and roughly doubled paint coverage.
- HPSv3-only "converges the hardest" on the same colours. The judge-led mix ended most diverse, in the author's own viewing.
- Infrastructure failures scored as 0 were 1.5% of rollouts (5.2% in the worst run); they were changed to excluded samples.

**Known exploits in code-to-image RL**
- Writing the caption as text in the image: fixed by banning text elements and adding a VLM judge. Also tiny viewBox, and length collapse from a badly shaped length reward. — [RLRF App. A.5](https://arxiv.org/pdf/2505.20793) [P]
- Same text exploit, same ban. The policy also learned to push shapes off-canvas ("camera-like framing"). — [SGP-RL 2509.05208](https://arxiv.org/pdf/2509.05208) [P]

**Self-judging by the policy model**
- Can work: Paint-RL uses its own base model as verifier and an outside judge confirms improvement. — [blog](https://open-verify.com/open-ended-rl/) [P]. RLSR reports near-verifiable-reward performance on Countdown and integration. — [2505.08827](https://arxiv.org/pdf/2505.08827) [P, abstract]
- Can fail badly: self-play raised judge pass rate 0.72 -> 0.94 with true accuracy stuck at 0.20; a strict three-family ensemble still accepted 55% of the errors. [GSM8K, Qwen3, reasoning suppressed] — [2607.05904](https://arxiv.org/pdf/2607.05904) [P, abstract]
- In iterative refinement with one model as author and judge, judge scores rise while human scores stall or fall. [GPT-3.5/4 essays, no training] — [2407.04549](https://arxiv.org/pdf/2407.04549) [P, abstract]

**KL and early stopping**
- A KL penalty raised the proxy score at a given KL but did not improve the true-reward frontier; its effect is "akin to early stopping". Authors warn of hyperparameter sensitivity. [PPO, synthetic gold reward] — [Gao et al. 2210.10760](https://arxiv.org/pdf/2210.10760) [P]
- KL set to 0 in RLRF (removing it helped, Fig. 6), RRVF and Paint-RL. Reason-SVG used 0.01. — [RLRF](https://arxiv.org/pdf/2505.20793), [RRVF](https://arxiv.org/pdf/2507.20766), [Paint-RL train.py](https://github.com/OpenVerify-AI/Paint-RL/blob/main/train.py), [Reason-SVG](https://arxiv.org/pdf/2505.24499) [all P]

**Diversity loss and measured remedies**
- Plain GRPO on open-ended text cut distinct answers from **5.28 to 2.08** (8B). Multiplying quality by a diversity score (DARLING) gave **5.49 and higher quality** (AlpacaEval 55.2 vs 48.7). [Llama-3.1-8B, 10k prompts, 32 x 8 rollouts] — [DARLING Table 1](https://arxiv.org/pdf/2509.02534) [P]
- Images: a cluster-based creativity bonus gave 13-18% more semantic diversity at matched quality. [SD3.5/FLUX] — [DiverseGRPO](https://arxiv.org/pdf/2512.21514) [P]. GARDO amplifies reward only for samples that are both good and diverse, and penalises only uncertain samples. — [2512.24138](https://arxiv.org/pdf/2512.24138) [P, abstract]
- Entropy collapse gave "degenerate, highly repetitive SVGs"; asymmetric clipping (0.28 up / 0.20 down) fixed it without an entropy bonus. — [SGP-RL App. D.2](https://arxiv.org/pdf/2509.05208) [P]
- Temperature 1.0-1.2 kept rollouts diverse; above that training diverged. — [RLRF Fig. 4](https://arxiv.org/pdf/2505.20793) [P]
- A more varied prompt/reference pool matters: one-subject training produced "takes of the same flower". — [HF blog](https://huggingface.co/blog/train-to-paint-with-code) [P]

### Inferences
- Reasonable stack: pairwise judge with separate fidelity/technique/composition criteria, hard render gate, small multiplicative diversity bonus using image embeddings within the group, a different-family judge plus HPSv3 kept out of the reward as monitors.
- Mirror test: score each pair in both orders and score flipped or identical images; a judge that disagrees with itself sets the noise floor. This is standard position-bias logic; I found no paper measuring it as an RL defence.
- Stop when the held-out judge flattens while the training reward still rises.

### Gaps
- No measurement of diversity bonuses for code-to-image RL. No UnifiedReward-vs-HPSv3-vs-pairwise test on painterly images. HPSv3 was not trained on code-rendered watercolours as far as I found, so its accuracy there is unknown.

## 4. Thinking first, and looking at its own render

### Takeaway
Thinking first: conflicting evidence, with the cleanest RL ablation finding no benefit. Looking at the render: consistent but modest gains, clearest when the model is trained to do it and the best draft is kept; all strong evidence is image-to-code (a target exists), not open-ended painting.

### Cited Findings
**Thinking first**
- No real effect: CLIP 0.272 vs 0.271, VQA 0.596 vs 0.585, HPS 0.175 vs 0.179; diversity was *higher* without thinking (0.223 vs 0.189). [Qwen2.5-7B, 750 RL steps, same reward] — [SGP-RL Table 4](https://arxiv.org/pdf/2509.05208) [P]
- Large benefit: removing "Drawing-with-Thought" dropped CLIP 0.345 -> 0.304 and HPSv2 21.40 -> 18.42. Confounded: it also removes the thinking SFT data and thinking reward. — [Reason-SVG Table 3](https://arxiv.org/pdf/2505.24499) [P]
- Modest-to-large benefit in SVGen: without chain-of-thought FID worsens 30.52 -> 34.86 (StarCoder2-3B) and 30.67 -> 42.39 (Qwen2.5-3B), while HPS barely moves (0.194 vs 0.194; 0.191 vs 0.189). — [2508.09168 Table 3](https://arxiv.org/pdf/2508.09168) [P, ablation table only]
- Paint-RL runs the policy at thinking effort 0.7 with no ablation. — [README](https://github.com/OpenVerify-AI/Paint-RL) [P]

**Seeing the render**
- Text-to-SVG: three critique-refine rounds moved FID 29.76 -> 26.18, aesthetic 4.837 -> 4.889, HPS 0.192 -> 0.197. SFT did most of the work (FID 71.10 -> 30.15). Zero-shot, GPT-5 went 35.87 -> 32.68. Uses SFT + DPO, not online RL. — [IntroSVG Tables 3-5](https://arxiv.org/pdf/2603.09312) [P]
- Image-to-SVG: closed loop with a difference map vs direct RL: DINO 0.921 vs 0.880 at 7B, 0.887 vs 0.872 at 3B. A plain render instead of the map gave 0.902. — [RefineSVG Table 2](https://arxiv.org/pdf/2607.27699) [P]
- Screenshot-to-code: one trained refinement +0.5 to +0.7 points; extra rounds fluctuate (92.0, 92.5, 92.9, 92.6) but **keeping the best round reaches 94.2**. The untrained 7B model got slightly worse. — [VisRefiner Tables 2 and 4](https://arxiv.org/pdf/2602.05998) [P]
- RRVF trained multi-turn (max 4) with GRPO, but has no single-turn RL ablation in the main text I read. — [2507.20766](https://arxiv.org/pdf/2507.20766) [P]
- HF author's top untried idea is multi-step with vision; the reference pool was made with three critic rounds and later rounds looked better. — [HF blog](https://huggingface.co/blog/train-to-paint-with-code) [P, anecdotal]
- Risk: same-model refine loops are where in-context reward hacking appears. — [2407.04549](https://arxiv.org/pdf/2407.04549) [P, abstract]

### Inferences
- Get single-turn RL working first. Test draft -> look -> revise at inference with best-of selection, which costs no training. Two-turn RL roughly doubles render and token cost per rollout.

### Gaps
- No controlled single-turn vs multi-turn RL comparison for open-ended text-to-image code. No thinking-effort sweep for painting.

## 5. SFT on teacher examples vs self-generated best-of-N, before or instead of RL

### Takeaway
A short SFT stage helps most when the base model is weak at the drawing language; stop early. GRPO beats filtered self-training in the matched-budget test closest to our scale, though one other matched-budget study is a draw.

### Cited Findings
- Image-to-SVG, 7B, MSE (lower is better): base 23.10; RL only 14.23; SFT only 8.60; SFT then RL **4.42**. RL on the instruct model alone "fails". SFT used 1.7M pairs. — [RLRF Table 2](https://arxiv.org/pdf/2505.20793) [P]
- Screenshot-to-code: base 87.5, GRPO only 88.0, SFT only 90.8, SFT+GRPO 92.0, with GRPO on only 400 examples. — [VisRefiner Table 3](https://arxiv.org/pdf/2602.05998) [P]
- Removing cold-start SFT caused the largest drop. — [RefineSVG](https://arxiv.org/pdf/2607.27699) [P]
- Counter-example: text-to-SVG RL from the instruct model with no SVG SFT worked well. [Qwen2.5-7B, SigLIP reward] — [SGP-RL](https://arxiv.org/pdf/2509.05208) [P]. RLRF's own Text2SVG run on Qwen3-8B also used no SVG supervision. — [RLRF](https://arxiv.org/pdf/2505.20793) [P]
- Best matched-budget test at our scale: 8 prompts x 8 samples x 300 steps = **19,200 rollouts**, LoRA rank 64, LR 5e-5, 3 seeds. GRPO beat tuned rejection-sampling SFT by 8.4-10.9 points; iterating the SFT closed ~30% of the gap. [Qwen3-4B-Base, synthetic counting] — [2610.25812](https://arxiv.org/pdf/2610.25812) [P]
- Draw at full budget (GRPO +3.5 points at half budget); one run per arm. [4B Lean prover, LoRA] — [2612.08936](https://arxiv.org/pdf/2612.08936) [P, abstract and summary]
- RAFT is competitive with GRPO and faster at first, then falls behind as entropy drops. [Qwen2.5-Math-7B] — [2504.11343](https://arxiv.org/pdf/2504.11343) [P]
- RL moved the whole best-of-N curve up; ~10^6 base samples would be needed to match. — [SGP-RL sec. 6.1](https://arxiv.org/pdf/2509.05208) [P; an extrapolated linear fit]
- Too much SFT hurts later RL: over-trained checkpoints are over-confident and improve little. — [2606.09932](https://arxiv.org/pdf/2606.09932) [P, abstract]. In small-data VLM work, early-stopped SFT gained 2.1 points out of domain where over-trained SFT lost 9.5. — [2606.09059](https://arxiv.org/pdf/2606.09059) [P, abstract]
- For most lineages studied, diversity collapse depends on training data composition; one lineage lost most at SFT. [Olmo 3] — [2604.16027](https://arxiv.org/pdf/2604.16027) [P, abstract]

### Inferences
- First measure the base model's render-success rate and best-of-8 quality. If it already draws valid, varied sketches, SFT is optional. If used: a small, diverse set from several teachers, one or two epochs, checking within-prompt diversity before RL.
- Teacher SFT can lift the ceiling into styles the policy never samples; best-of-N self-training cannot.

### Gaps
- No teacher-SFT vs self-best-of-N comparison for painting code. Check the licence terms of any teacher model's outputs.

## 6. Learning rate, LoRA rank, number of updates

### Takeaway
Rank matters little for RL on a capable model; learning rate matters a lot. Runs close to ours used 4e-5 to 5e-5 with rank 32-64 for 300-800 steps.

### Cited Findings
- LoRA matched full fine-tuning in policy-gradient RL "even with ranks as low as 1", with a wider band of good LRs. Best LoRA LR is ~10x the full fine-tuning LR and nearly independent of rank. Apply LoRA to all layers, not attention only. [Llama/Qwen, GSM8K, MATH, DeepMath] — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) [P]
- Information argument: ~10,000 problems x 32 samples gives at most ~320,000 bits; rank-1 on an 8B model has ~3M parameters. — [same](https://thinkingmachines.ai/blog/lora/) [P]
- **Conflicting:** with models of 1.5B or less, <24 h on one GPU, rank 8 failed and rank 256 learned, while a maths-specialised model *collapsed* at rank 256. — [2601.06677](https://arxiv.org/pdf/2601.06677) [P, abstract and excerpts]
- Paint-RL: rank 32, LR 4e-5, 800 steps, importance-sampling loss, one update per batch. The code comment says Inkling has no calibrated LR and to "sweep around this". — [train.py](https://github.com/OpenVerify-AI/Paint-RL/blob/main/train.py) [P]
- HF: LR 2e-5 with linear decay stayed flat. The first run that learned changed four things together: LR 5e-5, constant after warm-up, no reward scaling, all linear layers. — [HF blog](https://huggingface.co/blog/train-to-paint-with-code) [P]
- Scaling LR with the square root of batch size beat linear and constant. [full fine-tuning, base 1e-6 at 1,024 rollouts] — [IsoCompute](https://arxiv.org/pdf/2603.12151) [P]

### Inferences
- Start at rank 32, 4e-5, constant after a short warm-up, 40-64 rollouts per update. Moving from 40 to 64 rollouts suggests ~1.26x LR by the square-root rule, within noise of keeping it fixed. Spend spare budget on a short LR check (e.g. 2e-5 / 4e-5 / 8e-5 for ~50 steps), not on rank.

### Gaps
- No LR sweep published for painting. LR units may not transfer across providers' LoRA scaling conventions.

## 7. Warm-starting a second RL run from an RL-trained adapter

### Takeaway
I found **no direct test** of "RL with new reward from an RL-trained adapter" vs "from base" for LLMs. Adjacent evidence points both ways. The practical risk is lower diversity inherited from the first run, which can be measured before deciding.

### Cited Findings
- Against: after RL, entropy is much lower, "approaching deterministic outputs", and the model showed limited capacity for further learning *through SFT*. Not a second RL stage. — [SRFT 2506.19767](https://arxiv.org/pdf/2506.19767) [P]
- Against: standard RL forgets earlier tasks, and the authors say GRPO's KL term "fails to mitigate forgetting and instead reduces plasticity on new tasks". [VLMs, task sequences] — [RL Forgets 2607.04364](https://arxiv.org/pdf/2607.04364) [P]
- For: sequential RL with a LoRA adapter kept high plasticity and little forgetting. [robotics VLA models] — [2603.11653](https://arxiv.org/pdf/2603.11653) [P]
- Related: low-budget RL on models already near a task optimum caused collapse. — [2601.06677](https://arxiv.org/pdf/2601.06677) [P, abstract]
- Plain GRPO cut distinct outputs by more than half (sec. 3), so a first-run adapter is likely to start narrower. — [DARLING](https://arxiv.org/pdf/2509.02534) [P]

### Inferences
- Default to the base model (or light SFT) when the reward, prompts or drawing language changes; reuse the old adapter as a baseline and as a source of filtered SFT examples.
- Cheap decision test: on ~50 held-out prompts x 8 samples, compare base and old adapter on render success, held-out judge score, and within-prompt image diversity. Warm-start only if the adapter wins on quality without a clear diversity loss, then compare ~50-step pilots.

### Gaps
- No RL-to-RL LLM study with a changed reward. No measurement of how much LoRA-RL diversity loss is recoverable.
