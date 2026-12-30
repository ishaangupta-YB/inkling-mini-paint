# SOTA, benchmarks and usable data for models that paint with code (as of 30 Dec 2026)

Reading key: **[P]** = I read the primary source (page, card, repo file, API response). **[S]** = search-result summary only, primary not opened or blocked. **[M]** = measured/computed by me in this session. Licence notes are what the source states, not legal advice.

## Benchmarks and leaderboards: who is best at drawing with code?

### Takeaway
Live human-vote boards exist for text-to-SVG. I found none for p5.js, p5.brush or watercolor. So "better than SOTA at watercolor-by-code" can only be claimed against named models, on a stated prompt set, in a blind human test you run yourself.

### Cited Findings
- **Rapidata / benchmark.ai SVG** [P]: 88 models, 500 fixed prompts, 4,372,534 responses over 1,032,068 matches, each match a majority of at least three responses. Top: gpt-6.3-astra 1568 ±40, claude-opus-5.6 1516 ±39, gpt-6.2-astra 1500 ±20, gemini-helium 1451 ±38, claude-fable-5.2 1436 ±18 — [benchmark.ai/svg](https://www.benchmark.ai/svg)
  - **Inkling 2 Small: rank 28, score 1117** (53,542 responses). **GLM-5.3-Flash: rank 34, score 1053** (126,007 responses). Scores read from the JSON embedded in the page — [benchmark.ai/svg](https://www.benchmark.ai/svg)
  - Scale is `R = 400*beta + 1000`, a natural-log Bradley-Terry scale, NOT standard Elo — [methodology](https://www.benchmark.ai/methodology) [P, excerpt]
- **DesignArena / Intelligence SVG** [P], updated 30 Dec 2026 00:10 UTC, Bradley-Terry, ± is a standard error: Arrow 2.5 Telos 1536, Arrow 2 Telos 1530 (QuiverAI), GPT-6.2 Astra 1485, GPT-6 Astra xhigh 1466, Gemini 4 Carbon 1449 — [intelligence.ai](https://intelligence.ai/leaderboard/code/svgs)
  - From the page's embedded JSON (156 rows): **GLM-5.3-Flash 1320 ±6.6, row 35**; Kimi K3.1 Pro 1368 is the highest row flagged open-source; **Inkling 2 Mini 1263, row 56**; original Inkling 1150, row 112. **Inkling 2 Small is not in this SVG list.**
  - The site lists a "Code Art" board as "coming soon", so no generative-art ranking exists there yet — same URL
- **Kaggle SVG Arena** [S]: Gemini 4 Carbon (High) 1708 ±97, Claude Opus 5.5 (Max) 1688; only 2,551 votes at 26 Dec 2026. The page needs JavaScript and I could not read it — [Kaggle](https://www.kaggle.com/benchmarks/kaggle/svg-arena)
- The boards disagree on the leader (OpenAI, QuiverAI, Google). They use different prompts, voters and scales.
- Automatic text-to-SVG metrics are weak. SVG-Score reports that CLIP-based scores "barely react" to wrong colors, counts and spatial relations, and that off-the-shelf VLM judges respond unevenly — [arXiv 2609.03806](https://arxiv.org/abs/2609.03806) [P, abstract]
- SVGFaith (1,842 controlled pairs, 1,327 human comparisons): CLIP-type metrics reach at most 0.672 on spatial relations and attribute binding, chance 0.5 — [arXiv 2611.06048](https://arxiv.org/abs/2611.06048) [P, abstract]
- Thinking Machines quotes DesignArena Website, Web Apps and Game Dev for Inkling 2 Small; I found no SVG figure in its post — [Inkling 2 Small](https://thinkingmachines.ai/news/inkling-2-small/) [P, text search]
- TinkerBench includes an agent task that trains a small model to redraw a picture as SVG. That is reconstruction, not text-to-art — [TinkerBench](https://thinkingmachines.ai/news/tinkerbench/) [P, excerpts]
- One informal p5.brush study (118 published "Sacred Blue" paintings, 9 models) says its ratings are subjective and "not a benchmark claim" — [Japheth](https://japheth.dev/articles/model-painting-progress) [P]
- **Model facts** [P]:
  - Inkling 2 Small: Apache-2.0, 594B total / 17B active, text and image input — [card](https://huggingface.co/thinkingmachines/Inkling-2-Small)
  - GLM-5.3-Flash: MIT, 320B total / 18B active. **It accepts image input**: the card calls it "the first natively multimodal model in the GLM-5 series" and tags it image-text-to-text — [card](https://huggingface.co/zai-org/GLM-5.3-Flash). DesignArena metadata also lists video input.

### Inferences
- On Rapidata's scale, a 451-point gap (Inkling 2 Small vs gpt-6.3-astra) means the leader wins about 76% of matches; GLM-5.3-Flash would lose about 78%. [M]
- Honest wording: "Preferred over <named models and settings> in X% (95% CI a to b) of blind comparisons on N held-out watercolor prompts, all writing p5.brush with the same system prompt and best-of-k." Do not write "SOTA in art".
- Fair test: give rivals the same brush allowlist and the same number of samples; also run each rival with its own best prompt. Include the untrained base model. Hold out whole subjects, not only prompts. Report failed renders as losses, and report diversity separately.
- A result on Rapidata/DesignArena SVG would be a transfer check, not evidence about watercolor.

### Gaps
- No p5.js/p5.brush/watercolor leaderboard found. This is absence in my searches, not proof.
- No Artificial Analysis or LMArena SVG board found by search; I did not check either site directly.
- SVGenius, SGP-GenBench and "pelican" tests: not opened, so no scores given.

## Similar projects and reusable artefacts

### Takeaway
The Hugging Face (FineEnvs) release is the only p5.brush set I found with code, images, scores and clear licences. Paint-RL and the xikron dataset state no licence, so treat both as read-only.

### Cited Findings
- **Narreddi and Franz, "Training AI to Paint with Code"** [P]: 1,664 generations hand-rated into a 581-image pool (117 love, 266 okay, 198 supplements). Nine reward signals plateaued near 0.65; the four quality judges plus prompt adherence correlated 0.85 to 0.95. The final reward was gate 0.05, length 0.05, HPSv3 0.30, pairwise judge 0.60. An eight-method allowlist beat a 400-line API reference — [surya.website](https://surya.website/rling-qwen-to-paint-with-code). I saw no data or code link in the page text; the HF blog says the implementation is not published.
- **HF "train-to-paint-with-code"** [P] — [blog](https://huggingface.co/blog/train-to-paint-with-code). `HuggingEnvs/*` now resolves to `FineEnvs/*`.
  - Reference pool: **178 paintings with source sketches** (82 love, 96 okay), 600x600 PNG, CC-BY-4.0, hibiscus only, all model-made. Generators: GLM-5.2 (64), Kimi-K3 (57), Qwen3-Coder-Next (35), Qwen3.5-122B (22). 11 items were refined against CC-BY-SA photos and can be filtered with one line — [dataset](https://huggingface.co/datasets/HuggingEnvs/watercolour-reference-pool)
  - Rollouts: judge-led has **861 paintings** with inline code and reward, CC-BY-4.0; sibling sets hps-led and hps-only are also CC-BY-4.0 — [judge-led](https://huggingface.co/datasets/HuggingEnvs/watercolour-rollouts-judge-led). A third-party write-up gives 470 for hps-only — [ISH](https://blog.ish.chat/r/watercolor-code-reward-convergence-style). I did not count hps-led.
  - The card warns that `reward` is comparable within a step, not across steps.
  - Repo: Apache-2.0 — [GitHub](https://github.com/adithya-s-k/HuggingEnvs). Adapters on the Hub: Apache-2.0.
  - Lessons: most gain came from bad paintings disappearing (under 0.3: 99 to 16), paintings within a run became alike, renders took 69 to 96 s and were 70 to 80% of step time, infrastructure failures scored as 0.0 poisoned training until excluded.
- **OpenVerify Paint-RL** [P, cloned]: **no licence file and no licence text in the repo**; a `LICENSE` on main returns 404 — [GitHub](https://github.com/OpenVerify-AI/Paint-RL)
  - Inkling-Small or Inkling-2-Mini, LoRA rank 32, lr 4e-5, 800 steps, 8 prompts x 5 rollouts, 256 train / 50 held-out prompts, 512 px. Reward 0.05 compile + 0.05 length + 0.90 self-verifier (20-level scale, 3 criteria, 4 repeats, swapped order; 120 verifier calls per group).
  - Self-reported: 0.765 vs 0.686 for a plain judge at step 800, graded by DeepSeek-V4.1-Flash over three seeds. No human test appears in the README.
  - `prompts.py` says held-out prompts share **every subject** with training, and the pool is limited to single-subject tier 1. So the result does not show generalisation to new subjects.
  - A public Inkling-2-Mini step-800 checkpoint path is in the README: a usable opponent for a blind test, subject to its terms.
- **xikron/inkling-2-small-multimedia-data** [P]: **no licence field or text**. The whole card reads "Synthetic (gpt-6.3-sol) + hand drawn data." — [dataset](https://huggingface.co/datasets/xikron/inkling-2-small-multimedia-data)
  - 113 reference PNGs, 34 held-out prompts, 9 stage-1 files (step07 has 192 chat examples), 5 stage-2 files (step01 has 111 prompts with completions and rewards), 24 stage-3 rounds (round01 has 80 groups; the row I read has 8 completions and `score_source: participant_vote`). I opened only the first file of each stage.
  - Format is a **custom line language** (`wash`, `ellipse`, `stroke`, `wet`, `dry` on 512x512), not p5.brush, so it would need a translator even with permission.
- **Alex Yango's animals**: the HF blog calls it the same mechanism with a different pool and links [an X post](https://x.com/alexyango/status/2091696296931574217) [S; post not opened]. No dataset, code or licence found.

### Inferences
- Reuse from FineEnvs: love-tier sketches as SFT examples; within-step reward gaps as weak preference pairs; low scorers as negatives. Everything is hibiscus and the score is one person's taste plus HPSv3, so heavy use would narrow style.
- Ideas from Paint-RL are free to reimplement; copying its code or prompt text without permission is the risk. Ask the authors for a licence.

### Gaps
- Whether Kimi K3's licence limits training on its outputs (57 pool items): not checked.

## Free subjects and reference images

### Takeaway
At least 24,000 public-domain or open-access watercolors with metadata are countable from two CSVs alone. The best single source is the National Gallery's Index of American Design: 15,040 watercolor renderings of single objects, nearly all with a text description.

### Cited Findings
| Source | Count | How | Terms |
|---|---|---|---|
| National Gallery of Art | **16,766** objects with "watercolor" in medium and an open-access primary image; 15,040 are Index of American Design; 16,758 have `assistivetext` [M] | [opendata CSVs](https://github.com/NationalGalleryOfArt/opendata) (`objects.csv`, `published_images.csv`), then the IIIF URL | Data CC0; open-access images free for any use under CC0 [S: [NGA policy](https://www.nga.gov/notices/open-access-policy.html), page blocked to me]. Image files are not in the repo [P] |
| The Met | **7,939** public-domain objects (of 13,166 with "watercolor" in medium) [M] | [MetObjects.csv](https://github.com/metmuseum/openaccess) (LFS) | Dataset CC0 [P]. Image policy page blocked to me. The v1 search API was retired 2026-10-01 in favour of v1.1 [P]; later calls hit a bot wall |
| Rijksmuseum | 13,402 records with material=watercolor and an image; 8,714 are drawings [M] | [search API](https://data.rijksmuseum.nl/search/collection?material=watercolor&imageAvailable=true) | Per item: public domain/CC0, or CC BY 4.0 with credit — [policy](https://data.rijksmuseum.nl/policy) [P] |
| Smithsonian | 5,582 CC0 records matching "watercolor" with images (text match) [M] | [Open Access API](https://api.si.edu/openaccess/api/v1.0/search), key needed | CC0, any purpose including commercial; third-party rights are your problem — [FAQ](https://www.si.edu/openaccess/faq) [S] |
| Art Institute of Chicago | 1,584 public-domain works mentioning watercolor; 587 classified "watercolor" [M] | [API](https://api.artic.edu/api/v1/artworks/search) | Images CC0 — [open access](https://www.artic.edu/open-access/open-access-images) [P]. API `description` text is CC BY 4.0 |
| Cleveland | 1,085 CC0 records matching "watercolor" (loose text search) [M] | [API](https://openaccess-api.clevelandart.org/api/artworks/) | CC0 — [open access](https://www.clevelandart.org/open-access) [P] |
| Biodiversity Heritage Library | Not established; sources give 150,000 to 300,000+ Flickr images | Per item | Mixed, check each item — [BHL](https://about.biodiversitylibrary.org/help/copyright-and-reuse/) [P, excerpt] |

Subject vocabularies:
- QuickDraw: 345 categories, 50M drawings, CC BY 4.0 — [README](https://github.com/googlecreativelab/quickdraw-dataset) [P]
- THINGS: 1,854 concepts. Original images are academic use only; a CC0 image subset exists — [things-initiative.org](https://things-initiative.org/) [P, excerpt]
- Open Images V7: annotations CC BY 4.0, images listed as CC BY 2.0 — [facts](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) [P]
- LVIS: 1,203 categories, CC BY 4.0 per third-party copies only; the official site did not load — [HF mirror](https://huggingface.co/datasets/finedet/lvis) [S]

### Inferences
- CC0 or public domain places no copyright condition on ML training. I saw no museum page that addresses ML training explicitly.
- Use QuickDraw plus THINGS names as the subject list, and split by subject before writing any prompt.
- Museum paintings are images, not code. They can serve as judge references or image-conditioned prompts, not as direct SFT targets.

### Gaps
- The origin of NGA `assistivetext` (human or machine) is not stated in what I read.

## Human preference data and small preference models

### Takeaway
Rapidata's SVG set is the strongest legal match: 4.26M human votes on code-drawn images, CC-BY-4.0. No open set I found covers watercolor-by-code. Generic aesthetic models are too weak and too biased to define success.

### Cited Findings
- **Rapidata text-to-SVG** [P]: 655,347 pairs, 4,264,127 votes, 85 models, 500 prompts, 20,051 unique images, **CC-BY-4.0**, about 98 GB with images. Gives PNGs and model names; the schema has **no SVG source**. Coherence votes go to the worse image, so flip them — [dataset](https://huggingface.co/datasets/Rapidata/text-to-svg-human-feedback-benchmark)
- Rapidata image style preferences: 1,122,191 votes on 63,752 pairs, CDLA-Permissive-2.0, diffusion-model images — [dataset](https://huggingface.co/datasets/Rapidata/human-style-preferences-images) [P]
- **HPDv3 / HPSv3 licence conflict** [P]: the Hub says MIT for the [dataset](https://huggingface.co/datasets/MizzenAI/HPDv3) and Apache-2.0 for the [model](https://huggingface.co/MizzenAI/HPSv3), GitHub code is MIT, but the paper says dataset **and models** are "strictly limited to noncommercial use" under CC BY-NC-SA — [paper](https://arxiv.org/html/2508.03789v1). Treat as non-commercial until the authors clarify.
- HPDv2 and ImageRewardDB: Apache-2.0 on their Hub cards — [HPDv2](https://huggingface.co/datasets/ymhao/HPDv2), [ImageRewardDB](https://huggingface.co/datasets/zai-org/ImageRewardDB) [P, metadata]
- Pick-a-Pic: the official v1 and v2 dataset names return "Repository not found"; copies exist, some tagged MIT. Do not rely on them [M]
- Artistic sets are mostly closed to commercial use: LAPIS is CC BY-NC — [repo](https://github.com/Anne-SofieMaerten/LAPIS) [P]. APDDv2 conflicts (paper CC BY 4.0, repo CC BY-NC-ND 4.0) — [repo](https://github.com/BestiVictory/APDDv2) [S]

Models:
| Model | Size | Licence | Pairwise accuracy on HPDv3 / PickScore / ImageReward tests |
|---|---|---|---|
| HPSv3 | 7B, 16.6 GB file; not a CPU option | conflicting, above | 76.9 / 72.8 / 66.8 |
| PickScore v1 | 986M | code MIT; no tag on weights | 65.6 / 70.5 / 61.6 |
| HPSv2 | not checked | Apache-2.0 | 65.3 / 63.8 / 65.7 |
| ImageReward | not checked | Apache-2.0 | 58.6 / 61.1 / 65.1 |
| LAION aesthetic predictor (small head on CLIP) | ~305M in one repackaging | Apache-2.0 repo | 59.9 / 56.8 / 57.4 |
| Aesthetic predictor v2.5 | not checked | **AGPL-3.0** | not found |
| SigLIP2 base (encoder only) | 375M | Apache-2.0 | not a preference model |

Accuracies: HPSv3 paper, Table 4 [P]. None were measured on code-drawn watercolors.
- Bias: the HPSv3 authors say an earlier community aesthetic model has "a strong preference for oil painting" — [paper](https://arxiv.org/html/2508.03789v1) [P]. A position paper finds reward models penalise unconventional images even when they match the prompt; Munch's *The Scream* scored 5.23 on HPSv3 against 10 to 15 for typical AI images — [arXiv 2512.11883](https://arxiv.org/html/2512.11883) [P]
- Optimising HPSv3 alone is reported to cause oversaturation and high-frequency artefacts — [arXiv 2602.12155](https://arxiv.org/pdf/2602.12155) [S]
- VLM judges are over-certain: on 325 image pairs, gemini-3.8-flash voted 30-0 on 216; people were never unanimous. On 23 of those 216 most people chose the other image — [vlm-vs-crowd](https://huggingface.co/datasets/Rapidata/vlm-vs-crowd) [P]

### Inferences
- CPU-friendly route: freeze SigLIP2 base, train a small pairwise head on Rapidata SVG preference votes, then on your own blind votes. Untested; accept it only if it beats chance clearly on held-out watercolor votes.

### Gaps
- No released SVG reward-model checkpoint confirmed. AVA and Simulacra licences not confirmed.

## p5.brush: version, licence, speed

### Takeaway
Latest is 3.3.2 (30 Nov 2026), MIT. A standalone build without p5.js exists, but it is not faster in software rendering, and in my test 3.3.2 was slower than 1.1.4.

### Cited Findings
- 3.3.2, MIT, two builds: p5 (needs p5 2.x and WEBGL) and standalone (`p5.brush/standalone`, WebGL2 only, needs `brush.render()`) — [repo](https://github.com/acamposuribe/p5.brush) [P]. npm peer dependency: 1.1.4 needs p5 ^1.11; 2.2.3 and 3.3.2 need p5 ^2.2 — [npm](https://registry.npmjs.org/p5.brush) [P]
- Paint-RL pins **p5 1.11.3 + p5.brush 1.1.4** — [assets.py](https://github.com/OpenVerify-AI/Paint-RL/blob/main/assets.py) [P]
- The project's audit of 2.2.4: three small watercolor rectangles took about 1.58 s in headless Chromium with SwiftShader, time dominated by WebGL state queries — [audit](https://github.com/acamposuribe/p5.brush/blob/main/workspace/performance-and-bug-audit.md) [P]
- The 3.x stroke path was moved to the GPU; a small fill costs about 1.25 ms on an Apple M4. The docs warn that SwiftShader timings do not resemble any GPU — [rendering.md](https://github.com/acamposuribe/p5.brush/blob/main/docs/rendering.md) [P]
- **My test** [M]: 12 overlapping polygon fills, 512x512, density 1, headless Chromium + SwiftShader, 4 cores, 3 runs each, library load excluded:

| Build | ms per run |
|---|---|
| 1.1.4 p5 | 903, 1019, 1006 |
| 2.2.3 p5 | 1120, 1152, 1411 |
| 3.3.2 p5 | 1858, 1734, 1563 |
| 2.2.3 standalone | 1219, 1177, 1165 |
| 3.3.2 standalone | 1798, 1904, 1772 |

- Same shapes look different: 1.1.4 gives blurrier, scalloped blobs; 3.3.2 keeps the drawn outline and shows paper grain and pigment pooling [M, by eye, one image each].
- API names changed: `brush.bleed` (1.x) became `brush.fillBleed` (2.x and later).

### Inferences
- Changing version changes both the look and the prompt API, so freeze one version before collecting SFT data, references or votes.
- A real GPU for rendering is the likely large speed-up. I did not test one.
- HF's 69 to 96 s per render is far above my result. Different workload and host; its author says the full cause is unknown.

### Gaps
- Stroke-heavy sketches and parallel throughput were not measured.

## Running a small blind human preference test

### Takeaway
To separate 60/40 from a coin flip, plan on about 200 independent votes; for 55/45, about 800. Spread votes over many prompts: 100 prompts x 3 voters detects 60/40, but not 55/45.

### Cited Findings
- Independent votes needed, two-sided 5% test against 50% [M, normal approximation]:

| True split | 80% power | 90% power | Standard Elo gap |
|---|---|---|---|
| 55/45 | 783 | 1,047 | 35 |
| 60/40 | 194 | 259 | 70 |
| 65/35 | 85 | 113 | 108 |
| 70/30 | 47 | 62 | 147 |

- Simulated power when win rate varies by prompt (assumed SD 0.20, test on prompt means, 2,000 repeats) [M]:

| Prompts x voters | 55/45 | 60/40 | 65/35 |
|---|---|---|---|
| 50 x 3 | 19% | 57% | 89% |
| 100 x 1 | 19% | 53% | 85% |
| 100 x 3 | 32% | 85% | 99% |
| 100 x 5 | 43% | 93% | ~100% |
| 200 x 5 | 68% | ~100% | ~100% |
| 400 x 3 | 86% | ~100% | ~100% |

- Practice elsewhere: WorldJen used 7 annotators, 2,696 pairwise votes, Bradley-Terry with 1,000-resample bootstrap intervals — [arXiv 2605.03475](https://arxiv.org/html/2605.03475v1) [S]. MOSS-Image randomised left/right per rater and pair and counted ties as split wins — [arXiv 2610.23374](https://arxiv.org/pdf/2610.23374) [S]
- Crowd cost and quality, on questions with a correct answer rather than taste: Prolific 98.0% per answer at $76 per 1,000; Rapidata 91.6% at $4 per 1,000. Rapidata built the comparison — [dataset](https://huggingface.co/datasets/Rapidata/rapidata-vs-prolific) [P]

### Inferences
- Suggested protocol: 100+ held-out subjects, one image per model per prompt chosen by a rule fixed in advance, random left/right, model names hidden, ties allowed and split, at least 5 voters outside the project, bootstrap over prompts and voters. Fix the pass line first, e.g. lower 95% bound above 50% against each named rival.
- With several rivals, fit Bradley-Terry but report each head-to-head too, and correct for multiple comparisons.

### Gaps
- No published source found that recommends a votes-per-pair number for code-drawn art. The SD of 0.20 is my assumption; re-estimate it from a pilot.
