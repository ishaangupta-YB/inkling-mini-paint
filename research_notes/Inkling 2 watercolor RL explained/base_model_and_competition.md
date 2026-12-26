# Base model (Inkling-2-Small), the ft-inkling competition track, and the Halo framework

> **Correction after this note was written:** the judge's rubric *is* published, in the dataset as `stage3/judge-spec.json`, and so are the votes and reference pictures. Statements below that it is missing are outdated. Fireworks does support fine-tuning this model (guide 05).

Checked 2026-12-26. Local code references are to the team's fork at `/home/user/xikronz/halo`, HEAD `e115972` ([public copy](https://github.com/xikronz/halo/tree/ft-inkling-watercolor)). "BLOG" is [the write-up](https://huggingface.co/spaces/xikron/inkling-2-small-multimedia).

Short names used for sources:
- CARD = https://huggingface.co/thinkingmachines/Inkling-2-Small
- CONFIG = https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/main/config.json
- API = https://huggingface.co/api/models/thinkingmachines/Inkling-2-Small
- TML = https://thinkingmachines.ai/news/inkling-2-small/

## 1. What exactly is Inkling-2-Small, and is "594B parameters, 17B active" right?

### Takeaway
**Yes, 594B is a real parameter count, not gigabytes.** The model card, the vendor's announcement, the Hugging Face metadata and the raw file headers agree. The checkpoint is about **390 GB** on disk because most weights are stored in 4 bits. The blog's word "only" is odd: it is a huge model, but only about 17B weights are used per token.

### Cited Findings
**Size**
- Card: "594B total, 17B active" — [CARD](https://huggingface.co/thinkingmachines/Inkling-2-Small)
- Vendor: "a Mixture-of-Experts model with 594B total parameters, 17B active, and supports image inputs and variable effort" — [TML](https://thinkingmachines.ai/news/inkling-2-small/)
- HF metadata: total 594,050,672,720 parameters (U8 489,223,618,560; F8_E4M3 97,844,723,712; BF16 6,981,765,120; F32 565,328), `totalFileSize` 390,056,807,960 bytes — [API](https://huggingface.co/api/models/thinkingmachines/Inkling-2-Small)
- The MXFP8 sibling reports almost the same count (594,050,641,920) in 619 GB. Same parameters, more bytes: the count does not depend on the storage format — [API, MXFP8](https://huggingface.co/api/models/thinkingmachines/Inkling-2-Small-MXFP8)

**There is no separate "NVFP4 repo".** The main repo `thinkingmachines/Inkling-2-Small` *is* the NVFP4 checkpoint (`quant_algo: NVFP4`); the alternative is `Inkling-2-Small-MXFP8` — [CONFIG](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/main/config.json), [CARD](https://huggingface.co/thinkingmachines/Inkling-2-Small)

**Architecture** (from [CONFIG](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/main/config.json) unless noted)
- "A 48-layer decoder-only transformer with a sparse Mixture-of-Experts (MoE) feed-forward backbone: each token is routed to 8 of 384 experts. Attention is a hybrid of local and global layers." — [CARD](https://huggingface.co/thinkingmachines/Inkling-2-Small)
- `hidden_size` 4608; `num_hidden_layers` 48; `n_routed_experts` 384; `num_experts_per_tok` 8; `n_shared_experts` 0; expert `intermediate_size` 2304; vocabulary 201,024 (200,058 unpadded).
- Attention: 48 query heads, 8 key/value heads (grouped-query attention), head size 128. 40 of 48 layers are local with a 1,024-token sliding window; the 8 global layers are indices 5, 11, 17, 23, 29, 35, 41, 47 (every sixth).
- Position: `d_rel` 16, `rel_extent` 1024. Halo's docs: "Position enters as a learned relative-logits bias (no RoPE)" — [Halo inkling2.md](https://github.com/whitecircle/halo/blob/main/agent-docs/models/inkling2.md) (local `agent-docs/models/inkling2.md`). This is the `relative_position_bias` module the team put LoRA on.
- Also: short convolutions, attention residuals in blocks of 6 layers, softcapped SwiGLU — same Halo page.
- Vision: "a 292M-parameter vision encoder based on Perception Encoder ... 20×20-pixel patches with 2×2 spatial pooling" — [TML](https://thinkingmachines.ai/news/inkling-2-small/)
- **No audio.** The card lists text and image input; the chat template raises "Inkling 2 does not accept audio input" — [CARD](https://huggingface.co/thinkingmachines/Inkling-2-Small), [API (template)](https://huggingface.co/api/models/thinkingmachines/Inkling-2-Small)
- Output is text only. That is why "painting" here means writing a program that a renderer draws — [CARD](https://huggingface.co/thinkingmachines/Inkling-2-Small)
- Context: "up to 1M tokens" (`model_max_length` 1,048,576) — [CARD](https://huggingface.co/thinkingmachines/Inkling-2-Small), [CONFIG](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/main/config.json)
- License: Apache 2.0 — [CARD](https://huggingface.co/thinkingmachines/Inkling-2-Small)
- Announced Nov 5, 2026 (closed weights); weights on Hugging Face from Nov 12, 2026 — [TML](https://thinkingmachines.ai/news/inkling-2-small/). The repo revision the team used, `885d78bf…`, is the current one — [API](https://huggingface.co/api/models/thinkingmachines/Inkling-2-Small)

**Chat format and reasoning effort**
- Special-token format, e.g. `<|message_user|><|content_text|>…<|end_message|>`; model turns end with `<|content_model_end_sampling|>`. Images appear as `<|content_image|>` parts in user or tool messages only — [API (template)](https://huggingface.co/api/models/thinkingmachines/Inkling-2-Small)
- The template inserts a system message, "Thinking effort level: X". X is a number from 0.0 to 0.99. Named levels: none 0.0, minimal 0.1, low 0.2, medium 0.7, high 0.9, xhigh/max 0.99. Default 0.9 — same source.
- The renderer for Tinker is the `tml-renderers` package — [CARD](https://huggingface.co/thinkingmachines/Inkling-2-Small)
- The team paints with `reasoning_effort="none"` — fork `competition/watercolor/common.py:343,390,491`; `scripts/s3_groups.py` writes `"reasoning_effort": "none"`.

**Memory**
- NVFP4: "at least 500GB of aggregated VRAM", e.g. 2x B300 or 4x H200. MXFP8: at least 800GB, e.g. 4x B300 or 8x H200 — [CARD](https://huggingface.co/thinkingmachines/Inkling-2-Small)
- "The model was pretrained, midtrained and post-trained in NVFP4, so this is the native precision" — [CARD](https://huggingface.co/thinkingmachines/Inkling-2-Small)
- Training in Halo on 2 B300s: each GPU holds 192 of the 384 experts per layer, "181.8 GiB allocated before the first step, of the 267.7 a B300 offers" — [Halo inkling2.md](https://github.com/whitecircle/halo/blob/main/agent-docs/models/inkling2.md)
- The release can only be trained in Halo as LoRA over frozen quantized experts — same page. So "frozen experts" was partly a framework constraint, not purely a clever trick (expert LoRA over the frozen base was available).

### Inferences
Arithmetic I ran from the safetensors headers at the pinned revision ([files](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/main)):

| Piece | Calculation | Result |
|---|---|---|
| One expert | 3 × 4608 × 2304 | 31.85M weights |
| All experts | 31.85M × 384 × 48 layers | **587.07B** |
| Everything else (attention, embeddings, router, vision), BF16 | from headers | 6.98B |
| **Total** | 587.07 + 6.98 | **594.05B** |

- Layers 0–39 hold experts in NVFP4: 244.6B bytes, two 4-bit weights per byte = 489.2B weights. Layers 40–47 hold them in 8-bit: 97.8B weights.
- Bytes: 244.6 (4-bit) + 97.8 (8-bit) + 33.6 (scale factors) + 14.0 (BF16) ≈ **390 GB**. In plain BF16 the model would need about 1,188 GB.
- Active: 31.85M × 8 × 48 = 12.23B expert weights per token, + 6.98B other = 19.2B. Leaving out the vision tower (~0.33B) and the two vocabulary tables (0.93B each) gives about 17.0B, matching the card. The card does not say how it counts, so that exclusion is my reconstruction.
- LoRA size check: rank 64 on q/k/v/o/relative-position in 48 layers = 2,441,216 × 48 = **117.18M** trainable parameters, matching the team's "117.2M" and the 234 MB adapter at 2 bytes each. That is about 0.02% of the model.
- Beginner picture: a library with 384 specialists per floor and 48 floors; each word consults 8 per floor. You must house all of them (memory) but pay only 8 (speed).

### Gaps
- The published `config.json` describes a 5-layer draft head (`mtp_config`), and Halo's docs say the release ships it. I saw no such tensors in the main index and did not look further.
- I did not check whether Fireworks offers *fine-tuning* for this model. The card lists Fireworks only as an API provider.

## 2. Are the blog's benchmark claims right?

### Takeaway
All the "top score" claims match the card. **The "13 of its peers" claim is wrong**: the table has 13 models *including* Inkling, so 12 peers, and only 11 of them have a BrowseComp score. Correct wording: "best of the 12 reported scores, ahead of all 11 peers that report one."

### Cited Findings
All scores from [CARD](https://huggingface.co/thinkingmachines/Inkling-2-Small), section 5.

| Claim | Card | Verdict |
|---|---|---|
| BrowseComp 90.2% | 90.2%, marked best. Next: Gemini 3.8 Flash 89.4, Kimi K3 88.4, DeepSeek-V4.1-Flash 87.8. MiMo V2.6 Pro has no score | Score right |
| "outperforms 13 of its peers" | 12 peers listed, 11 with a score | **Wrong** |
| First benchmark in "Search and Tools" | Yes (then DeepSearchQA, MCP Atlas) | Right |
| Top in DesignArena Website | 1331 vs Kimi K3 1330 | Right, by 1 point |
| Top in DesignArena Web Apps | 1286 vs 1280; only 6 models scored | Right |
| Top in DesignArena Game Dev | 1424 vs 1351 | Right |
| Top in DesignArena 3D Design | 1457 vs 1367 | Right |
| Top in AA-3D | 1021 vs Claude Haiku 5.5 994; 7 models scored | Right |
| Top in BVB | 71.6% vs GPT-6 Luna 70.3; 6 models scored | Right |

- The BrowseComp row carries the note "Inkling 2 Small with compaction" — [CARD](https://huggingface.co/thinkingmachines/Inkling-2-Small)
- "Top" means top *within this table*, which leaves out larger closed models. The vendor's own Nov 5 snapshot of the DesignArena Website board puts Inkling (1,340) behind Muse Wonder (1,366) and Muse Spark 1.3 (1,351) — [TML](https://thinkingmachines.ai/news/inkling-2-small/)
- In the same card section it is *not* top on Code Arena (1653 vs 1665) or Code2Video-AA (1020 vs 1192) — [CARD](https://huggingface.co/thinkingmachines/Inkling-2-Small). The blog lists only the wins.

**What the benchmarks are**
- **DesignArena**: people see anonymous outputs from different models for the same prompt and vote for the better one. Four models play a small tournament; ratings come from a Bradley-Terry model (an Elo-like score from pairwise wins) — [DesignArena methodology](https://www.designarena.ai/about)
- **AA-3D** (Artificial Analysis): an AI builds an interactive three.js 3D scene from a written brief, and people compare two scenes blind; reported as Elo. Version 2 has replaced version 1, and "Elo values are not comparable between the two versions" — [AA-3D methodology](https://artificialanalysis.ai/methodology/aa-3d)
- **BVB** = Blender-VideoBench: the model watches a real video and rebuilds it as an animated Blender scene by writing code. Scored on facts preserved (Dual VQA) and visual closeness (Latent Similarity) — [arXiv 2609.15478](https://arxiv.org/abs/2609.15478)
- **BrowseComp** is a web-research benchmark; it says nothing directly about painting.

### Inferences
- DesignArena, AA-3D and BVB all test "write code that makes a good picture", which is close to this project's task, so they are the relevant part of the argument. BrowseComp is not.

### Gaps
- The card does not say which AA-3D version its scores use.
- The blog's first reason (all 7 families were tried and Inkling 2 Small painted best) has no published scores. I could not verify it.

## 3. Who is White Circle, and what was ft-inkling?

### Takeaway
White Circle is an AI-safety company that open-sourced Halo and ran a 13-day post-training contest on it. `ft-inkling` was the "post-train an Inkling model at something useful" track. Results are out: **this project is not among the listed winners.**

### Cited Findings
**White Circle**
- "a Public Benefit Corporation building infrastructure to control advanced AI"; sells guardrails, monitoring and red-teaming; "raised $70M" — [Company page](https://whitecircle.com/company.md)
- Legal organizer: White Circle, PBC, Delaware — [Terms](https://whitecircle.com/halo/competition/terms.md)

**The contest**
- Dec 1–13, 2026, online; 24 tracks; $250k cash; $7M compute and API credits; teams of 1–4; winners announced Dec 20 — [Competition page](https://whitecircle.com/halo/competition)
- Cash: top three overall $30k / $15k / $10k; every track $5k / $3k / $1k — [Competition page](https://whitecircle.com/halo/competition)
- Final cutoff: "Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC)" — [upstream README, competition branch](https://github.com/whitecircle/halo/tree/competition)
- **Stale numbers to avoid:** the fork's `README.md` still says Dec 1–10, "$400k in prizes ($250k in cash) · $5M in compute". The deadline and totals were updated later.
- Two kinds of track: `opt-*` (make Halo faster or leaner) and `ft-*` ("post-train a model with Halo so it gets measurably better at something useful"). Code, data and model must be public, and "Your training data must not overlap your eval" — fork `README.md`, "Tracks"
- Post-training tracks are judged by White Circle and the partner (here Thinking Machines), not by one shared metric — [Competition page](https://whitecircle.com/halo/competition), [Terms §7](https://whitecircle.com/halo/competition/terms.md)

**Results**
- The submissions page lists 1,540 entries, 119 in `ft-inkling` — [Submissions](https://whitecircle.com/halo/competition/submissions) (my count from the page data)
- Inkling post-training winners — [Winners](https://whitecircle.com/halo/competition/submissions?winners=1):
  1. TarunTomar122, self-speculative Inkling-2-Mini: seconds per answer 126 → 65.3
  2. Droptops, Inkling-2-Mini for agent action integrity: 86.7% → 93.3%
  3. Diogenesoftoronto, Inkling-2-Mini with variable loop depths: 50.5% → 67.8%
- The watercolor entry is listed as final, "Recognized painting share" 0.2341 → 0.6373, 113 dataset rows, 2 B300 GPUs. It appears in none of the 64 winner rows — [Submissions](https://whitecircle.com/halo/competition/submissions), [Winners](https://whitecircle.com/halo/competition/submissions?winners=1)

### Inferences
- Of the 119 `ft-inkling` entries, 112 name Inkling-2-**Mini** as the model and only 3 name **Small**. Using Small was unusual, probably because it needs B300-class hardware.

### Gaps
- Judges' scores or comments on this entry: none found.
- The official results post is on X, which I did not open; winners come from White Circle's own page.

## 4. What is Halo, and what loss does its offline GRPO compute?

### Takeaway
Halo is White Circle's open-source training framework. "Offline GRPO" means: answers and their scores are prepared beforehand, then the model is trained on that file. **The textbook formula in the blog is not what the main RL stage (stage 3) ran.** Stage 3 used the team's own advantages with no division by the standard deviation.

### Cited Findings
**Halo**
- "an open-source framework from White Circle for training large language and multimodal models. It covers pre-training, SFT, preference optimization, distillation, reward, classification and embedding models, and asynchronous multi-turn RL" — [README](https://github.com/whitecircle/halo)
- License: Apache 2.0 *plus supplemental terms* for companies earning over $20M a year from training-as-a-service — [LICENSE](https://github.com/whitecircle/halo/blob/main/LICENSE)
- Needs NVIDIA Hopper or Blackwell GPUs — fork `README.md`, "Run Halo"

**Offline GRPO** (fork `agent-docs/training-methods/grpo/offline.md`)
- "trains on pre-collected, off-policy data: several completions per prompt, each with a pre-computed reward"
- "decoder-only, text-only ... the script refuses an image column". The blog's statement that it took text only is **right**; the refusal is at `scripts/training/grpo/offline.py:42,44,105`.

**The loss, in code**

Per-token objective, `halo/trainers/grpo/objective/offline_loss.py:43-44`:
```python
weights = torch.exp(token_logps) if policy_gradient_formulation == "prob_weighted" else token_logps
per_token_loss = -(weights * advantages.unsqueeze(1))
```
- `prob_weighted` (default): L = −(π·A). `reinforce`: L = −(log π·A).
- Floor for bad answers only, same file line 27: `torch.where((advantages < 0).unsqueeze(1), token_logps.clamp(min=min_log_prob), token_logps)`. Below the floor a disliked token gets no more push.
- Optional KL term, lines 46–49. Both team recipes set `kl_beta: 0.0`, so it is off.
- Weighting, lines 82–83: each row counts `1/group_size`. Denominator for `dapo`, line 101: `(token_counts * group_weights).sum()`. In words: a weighted average over all answer tokens in the step.

Advantages, `halo/trainers/grpo/objective/advantages.py`:
- `z_norm`, lines 22–26: `(rewards - mean) / (std + 1e-4)`, with sample std (`ddof=1`). This is the blog's formula.
- Halo's default is `quantile_norm`, not `z_norm` (`halo/configs/grpo_offline.py:51-52`). Results are clipped to [−10, 10] (line 98).

**What the team ran**

| | Stage 2 (`recipes/stage2.yaml`) | Stage 3 (`recipes/stage3b.yaml`) |
|---|---|---|
| Advantage | `z_norm` = the blog's formula | own values; the file says `advantage_method` "is not used" |
| Per-token form | default `prob_weighted`, −π·A | `reinforce`, −log π·A |
| Floor on log-prob | −0.5 ramping to the default −3.0 | constant −9.2 |
| Loss type | `dapo` | `dapo` |
| Learning rate | 3e-5 | 2e-5 (passed by the job script) |

- Stage 3 advantage, `competition/watercolor/scripts/s3_groups.py`, `advantages()`: `c = (value - mean) / 4.0`; in the `signed` mode used, a negative-reward try can never be pushed *up* and a positive one never *down*. Pushes are then scaled down so their token-weighted total does not exceed the pulls.
- Halo is told to use these as they are by `WC_RAW_ADVANTAGE=1` (`scripts/grpo_picture.py:83-85,222-223`, set in `run/stage3_round.sh`).
- Why it changed, from the recipe comment: the probability-weighted form "could not lift a liked try", and the old ramp "pushed every likely token of a disliked try toward 5%".

**"White Circle's GRPO+DPO recipes"**
- I found no combined GRPO+DPO recipe in the fork. Halo has separate recipes: `examples/grpo/offline/…` and `examples/preference/…` (DPO, SMPO, KTO).
- The published pipeline is SFT + offline GRPO. The only preference-pair code is for **SMPO**, Halo's DPO-like method without a reference model: `scripts/pref_pairs.py`, called optionally from `as_run/job_stage1_part.sh:31-33`. The SMPO recipe it names is not in the folder.

### Inferences
- Worked example, one group of 4 tries with rewards 4, 0, 0, −4 (mean 0, sample std 3.27):
  - z-norm: +1.22, 0, 0, −1.22.
  - team's signed: +1, 0, 0, −1.
- Same shape with rewards 1, 0, 0, −1:
  - z-norm: again +1.22 … −1.22. The size of the liking is lost.
  - signed: +0.25 … −0.25. A mild preference gives a mild push. This is why they dropped the std.
- All tries equal → advantage 0 under either rule → no learning from that group. The blog's point holds, but the condition is "all rewards equal", not "all bad": all-bad tries with *different* scores still give a signal.
- "Offline" inside a loop (sample → score → train → repeat) acts like slow online RL. The blog says so itself: "the loop is online round by round".

### Gaps
- I read the code and recipes; I did not run them.

## 5. Where the blog disagrees with the team's own repository

### Takeaway
The headline result is consistent everywhere (0.2341 → 0.6373, three seeds). Several descriptions of *how* training went are not.

### Cited Findings
| BLOG says | Repository says |
|---|---|
| Human votes guided "stage 2" | Votes are stage 3, round 1. Stage 2's reward is fit to reference pictures (`competition/watercolor/README.md`, stage table). The blog's own reward-plot section also puts the votes in stage 3 |
| "2 rounds of GRPO" | Best read as two GRPO *stages*: 5 steps in stage 2, then 20+ rounds in stage 3 (same README) |
| inkling-2-mini was trained as a substitute judge when OpenAI credits ran out | The README says the job stopped and `judge_watch.sh` waited for the API to answer. I found no code for an Inkling-2-Mini reward model |
| The result table is "after round 20"; the published adapter is round 24 | `submission.yaml` agrees in `notes`, but its `description` says the submitted adapter is round 20's. **Downloading the published weights gives round 24, measured once (0.636)** |

- Reward penalties match: −0.25 repaired, −0.5 line left out, −4 painted nothing (`s3_groups.py`).
- `SUBMISSION.md` and the README say the reference pictures and votes are not published. The dataset, last changed Dec 15, does hold 113 reference images plus stage 1–3 files — [Dataset](https://huggingface.co/datasets/xikron/inkling-2-small-multimedia-data). The data-availability remark in the repo is therefore at least partly outdated.
- The judge's rubric file `judge-spec.json` "needs a home in this folder", i.e. it is not in the repo (README). This is the main obstacle to rerunning stage 3 as it was.

### Gaps
- I did not open the dataset's jsonl files to see which fields they carry.

## 6. Other public discussion and similar entries

### Takeaway
Two web searches found no independent discussion of this project. Two other `ft-inkling` entries tackled drawing, both with the smaller Mini model.

### Cited Findings
From [Submissions](https://whitecircle.com/halo/competition/submissions), self-reported scores:
- **handshek**, "Inkling-2-Mini that paints clearer watercolor SVGs": 16 attempts per prompt, a CLIP scorer picks the best 500, then SFT on those. SigLIP 2 paint score 12.8 → 13.23 — [write-up](https://huggingface.co/spaces/bunee/inkling-paints)
- **Panchangam18**, "draws photos in one continuous line": *online* RL, four fresh tries per photo, contour matching plus a vision judge. Contour score 0.372 → 0.424 — [write-up](https://huggingface.co/spaces/madpanch/reference-line-art)
- Other Inkling-2-**Small** entries: EternaPeptix (looping middle layers, MMLU-Pro CS 68% → 78%) and aritra741 (policy-safe SQL agent with environmental GRPO, 0.3785 → 0.4444)
- White Circle featured several Inkling-2-Mini projects as stories, e.g. rocket design (5 of 75 → 44 of 75 attempts pass) — [Built with Halo](https://whitecircle.com/halo/stories.md)
- The team's announcement post: https://x.com/x1kron/status/2132365380706267155 (link from `submission.yaml`; not opened)

### Inferences
- Metrics differ between entries, so these gains cannot be ranked against the watercolor project's 0.23 → 0.64.

### Gaps
- I did not read the other teams' write-ups in full.
