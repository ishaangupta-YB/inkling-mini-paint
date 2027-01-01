# Inkling mini paint

How a language model learned to paint watercolors, explained from zero, and a tested kit to replicate it on Fireworks AI and try to beat it.

About the blog [Training Inkling 2 small to generate multimedia poem cards](https://huggingface.co/spaces/xikron/inkling-2-small-multimedia).

**The trained models are on Hugging Face: [version 2](https://huggingface.co/ig12/inkling2-small-watercolor-v2), the newest, and [version 1](https://huggingface.co/ig12/inkling2-small-watercolor).** Each has its LoRA weights (8.3 GB) and a model card. The weights are not kept in this git repository. Expect to convert them before standard PEFT can load them: version 1 does not load as it is, and version 2 is exported the same way.

![Eight tries at a backpack](figures/one_group.png)

**Result (28 December 2026): a tie with the blog, for $0.** Our model's paintings of the blog's 34 held-out things are recognised 63.5% of the time (95%: 52.7 to 73.5); the blog reports 63.7%, the untrained model reaches 23.5%. On 93 further things: 50.0%, from 18.0%. It was trained only on its own tries, never on example paintings, on Fireworks' free tier. [Read the report](results/REPORT.md).

![First try at each of the 34 test things](results/pictures/final-test-first-try.png)

**Version 2 (1 January 2027): preferred over the untrained model in 80.6% of blind pairs, and over Kimi K3.1 Pro in 63.2%.** It paints by writing JavaScript with [p5.brush](https://github.com/acamposuribe/p5.brush): objects, scenes and pairs of things. Tested on 100 subjects it had never seen; one voter, the project owner. Against MiniMax M4 the vote is not decided. [Read the report](results_v2/REPORT.md), [the log](results_v2/LOG.md), [the plan](plan_v2/PLAN.md). Its weights are on [Hugging Face](https://huggingface.co/ig12/inkling2-small-watercolor-v2).

![Untrained above, version 2 below](results_v2/pictures/final-vs-untrained.jpg)

## Read in this order

| | What | Time |
|---|---|---|
| **New** | [`explainer/v1-v2/index.html`](explainer/v1-v2/index.html): open in a browser. What RL and a reward function are, a reward to build with sliders, and the blog, version 1 and version 2 side by side. Then write your own in [`learn/my_reward.py`](learn/my_reward.py) | 20 min |
| 0 | [`explainer/index.html`](explainer/index.html): open in a browser. Score paintings, write paint programs, watch a policy learn | 15 min |
| 1 | [RL from zero](guide/01-rl-from-zero.md), beside [`learn/toy_grpo.py`](learn/toy_grpo.py) | 25 min |
| 2 | [The blog, line by line](guide/02-blog-line-by-line.md) | 35 min |
| 3 | [What really ran](guide/03-what-really-ran.md) | 15 min |
| 4 | [How solid are the results?](guide/04-results-audit.md) | 15 min |
| 5 | [Replicate it on Fireworks](guide/05-replicate-on-fireworks.md) | 20 min, then the work |
| 6 | [Other uses and ideas](guide/06-use-cases-and-ideas.md) | 10 min |
| | [Glossary](guide/glossary.md) | keep it open |

## The five things to remember

1. **RL is "more of what beat its siblings".** Eight tries, score each, compare with the group's average, nudge.
2. **The result is real, and it hit a wall**: 23% → 64% of unseen things recognised, flat from round 13 on.
3. **The blog's formula is not what the main stage used**, there is no DPO in the published pipeline, and the RL part needs no images.
4. **Fireworks trains this exact model for free**, if you sample only inside your own open run. The kit does that and cannot switch to paid by itself.
5. **Fix the test before you chase the score.** 34 things cannot show a gain under about 6 points.

## Run it

```bash
bash replicate/setup.sh && source .venv/bin/activate
```

```bash
python replicate/s0_check.py
```

```bash
python replicate/pipeline.py prepare
```

```bash
python replicate/pipeline.py train
```

```bash
python replicate/pipeline.py finish
```

`s0_check.py` needs no key. The rest needs `FIREWORKS_API_KEY`, runs on the free tier and can be stopped and restarted. What each part does, how long it takes and what to expect: [guide 5](guide/05-replicate-on-fireworks.md). What it has cost: `python replicate/bill.py`.

## What is where

| Folder | Content |
|---|---|
| `guide/` | The explanations |
| `explainer/` | The interactive page |
| `learn/` | A one-file GRPO you can read in one sitting |
| `replicate/` | The Fireworks kit, its data and its tests |
| `results/` | What has been run, and the numbers |
| `runs/` | The model's replies with their scores, and the training logs |
| `publish/` | The Hugging Face model card, and the scripts that build and upload that repository |
| `v2/` | Version 2: painter, prompts, training loop, judges, voting page |
| `results_v2/` | Version 2: the log, every vote, every score, paintings and replies |
| `plan_v2/` | Version 2: the plan and the evidence behind it |
| `figures/` | Charts, and the scripts and numbers behind them |
| `research_notes/` | Raw research with sources |

**Credits.** The method, renderer, prompts, votes and dataset are the work of @xikronz and team ([code](https://github.com/xikronz/halo/tree/ft-inkling-watercolor/competition/watercolor), [data](https://huggingface.co/datasets/xikron/inkling-2-small-multimedia-data)). This repository downloads their code instead of copying it. The before/after pictures in `explainer/img` are cut from their write-up.
