---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Small
base_model_relation: adapter
pipeline_tag: text-generation
language:
- en
tags:
- lora
- reinforcement-learning
- grpo
- watercolor
- program-synthesis
---

# Inkling 2 Small, watercolor

A LoRA adapter (rank 32, alpha 32) that teaches Inkling 2 Small to paint. The model writes a short paint program, one brush step a line, and a renderer turns the program into a watercolor. It learned only from its own tries, never from an example painting.

![Sixty new things, first try](results/pictures/stress-new-things.jpg)

*Sixty things that appear in no list of this project, asked for as "Paint a …". The first of eight tries at each, not picked. Green: an image model that took no part in training named it. Red: it did not.*

> **This is version 1.** A version 2, trained afresh from the same base model to paint with JavaScript and p5.brush, has [its own page](https://huggingface.co/ig12/inkling2-small-watercolor-v2) and a [report](https://github.com/ishaangupta-YB/inkling-mini-paint/blob/main/results_v2/REPORT.md). In a blind vote by one person on 100 new subjects it was preferred over the untrained model in 80.6% of pairs (73.1 to 88.1). The two versions have not been compared with each other, and the files here are version 1 only.

## Results

"Recognised" means that SigLIP2-base, which was never used in training, picks the right name for the painting from a list of several hundred. Brackets are 95% intervals, drawn over things.

| Test | Untrained | This model |
|---|---|---|
| 34 held-out things, final test, 24 tries each (untrained: 8) | 23.5% | **63.5%** (52.7 to 73.5) |
| 93 more held-out things, final test, 24 tries each (untrained: 8) | 18.0% | **50.0%** (43.3 to 56.6) |
| 60 new things, short wording, 8 tries each | 3.8% (2.1 to 5.4) | **31.5%** (23.5 to 39.8) |
| 40 general questions, not about painting | 40 right | 40 right |

- **Gain on the final test:** +40.0 points (30.9 to 48.9) on the 34 things and +32.0 points (26.6 to 37.4) on the 93.
- **It repeats:** new tries at the same things gave 64.0% (52.6 to 74.6) and 51.1% (44.0 to 58.2).
- **A second examiner agrees:** SigLIP2-large gives 62.1% and 52.0% on those new tries, and 30.6% on the 60 new things.
- **Almost every reply paints:** 96.7% and 96.2% on the final test.

![Before and after](results/pictures/stress-before-after.jpg)

*Every fifth new thing, first try. Top: untrained. Bottom: this model.*

Full reports: [final test](results/REPORT.md), [wider test](results/STRESS_TEST.md), [training rounds](results/ROUNDS.md).

## How to prompt it

1. **Use the training system prompt.** It explains the paint language. It is the `system` message of every row in [`replicate/data/sft.jsonl`](replicate/data/sft.jsonl).
2. **Describe the picture:** colour, view and main parts. For example: *"Paint a green crocodile seen from the side, its whole body, its long snout to the left, on short legs."* A bare "Paint a …" costs 15.2 points (9.6 to 20.6).
3. **Turn thinking off and open the reply** with `<|message_model|><|content_text|>`. In our checks the untrained model otherwise began to plan and ran out of tokens. See [`replicate/wcfw/opened.py`](replicate/wcfw/opened.py).
4. **Sample several and pick.** All results here use temperature 1.0 and at most 640 new tokens.

The reply looks like this, and needs the renderer that [`replicate/setup.sh`](replicate/setup.sh) downloads:

```text
wash lemon 30 12 40 300 140 268 300 268 440 280 470 300 440 330 250 340 120 336 40 322
dry 3
wash olive 70 12 30 296 150 282 260 282 240 308 120 310 30 318
```

## Loading: needs converting first

The adapter was trained and tested only on Fireworks. Its attention modules (`wq_du`, `wk_dv`, `wv_dv`, `wo_ud`) have the same names as in the public base weights; its expert modules (`w1`, `w2`, `w3`) do not.

**The adapter does not load with standard PEFT as it is:** the expert layers are named differently from the public base weights, which also merge `w1` and `w3`, and the weights are split into four files. It would need converting first, and no converter has been written or tested.

## How it was trained

1. **Learn from its own best tries, three rounds.** The model paints each request several times; the best tries become the next training examples. On 40 development things this raised recognition from 35.6% to 53.9%. A fourth round did not help and was dropped.
2. **Reinforcement learning (GRPO), 100 updates,** 16 requests × 8 tries each, learning rate 5e-5. The reward combined two image recognisers and a small beauty score. Development score: 62.5%.
3. **One final test,** by rules written down before it was opened. The examiner took no part in training, picking or rewards.

## Limits

- **Weak at many animals and at things defined by detail.** Of the 60 new things, 21 were never recognised in 8 tries, among them microscope, telescope, pelican, toucan, iguana, kayak and doughnut. On the final test it was weak on dragon, sleeping bag, rhinoceros and violin.
- **"Recognised" is one image model's opinion.** It is strict: a pocket watch read as "clock" counts as wrong. Nobody has judged these paintings systematically by eye.
- **The untrained model often wrote no program** for short requests (278 of 480 replies), so part of that gap is format, not drawing.
- **The 40 general questions were easy.** They would only reveal large damage to other skills.
- **More reward was not always better.** From update 66 on, the reward kept rising while the examiner's score stayed at 61 to 62%.

## What is in this repository

| Path | Content |
|---|---|
| `adapter_model-0000*-of-00004.safetensors` | The adapter weights: 8.3 GB in four files, as the training service exported them |
| `adapter_model.safetensors.index.json` | Which tensor is in which file |
| `adapter_config.json` | The LoRA settings |
| `results/` | Reports, scores and pictures |
| `runs/` | Every test reply with its score, and the training logs |
| `replicate/` | The training and test code |
| `replicate/data/` | The training examples of each round and the request wordings |
| `third_party_licenses/` | Licences of material by others |

Account and run names in the logs are replaced by placeholders.

## Check it or repeat it

Python 3.11 or newer. The check does not need the weights, so this leaves them out (`hf` comes with `pip install -U huggingface_hub`):

```bash
hf download ig12/inkling2-small-watercolor --exclude "*.safetensors" --local-dir inkling2-small-watercolor
```

```bash
cd inkling2-small-watercolor
```

```bash
bash replicate/setup.sh && source .venv/bin/activate
```

Compute the published numbers again from the raw replies. No key and no GPU needed:

```bash
python replicate/s7_verify.py
```

```bash
python replicate/s8_stress.py report
```

Training again needs a Fireworks API key. Start with the notes at the top of [`replicate/pipeline.py`](replicate/pipeline.py). Finished steps are skipped, so move `results/state.json` and `runs/` away first. Check current prices before you start: the free training offer used here is limited in time.

## Licence

Apache 2.0, like the base model. Some material by others is included under its own licence: see the last section.

## Credits

The idea, the paint language, the renderer, the system prompt, many of the request wordings, the 34-thing test and its examiner come from **@xikronz and team**:

- Write-up: [Training Inkling 2 small to generate multimedia poem cards](https://huggingface.co/spaces/xikron/inkling-2-small-multimedia)
- Code: [xikronz/halo, watercolor](https://github.com/xikronz/halo/tree/ft-inkling-watercolor/competition/watercolor), under the [Halo License](third_party_licenses/HALO-LICENSE.md) (Apache 2.0 with supplemental terms). The system prompt and their request wordings, which appear in `replicate/data/` and `runs/`, are redistributed under it.
- Votes and dataset: [xikron/inkling-2-small-multimedia-data](https://huggingface.co/datasets/xikron/inkling-2-small-multimedia-data). Used only to check a beauty score against human votes; not included here.

Their write-up reports 63.7% on the same 34 things. This model's 63.5% is a tie, not a win: with 34 things the interval is about 10 points each way.
