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
- p5js
- program-synthesis
---

# Inkling 2 Small, watercolor, version 2

A LoRA adapter (rank 32, alpha 32) that teaches Inkling 2 Small to paint watercolors by writing JavaScript with p5.brush. It learned only from its own tries, with another model as the judge, never from an example painting.

![Untrained above, this model below](pictures/final-vs-untrained.jpg)

*The first try on the first 20 test requests, nothing picked. Above: untrained. Below: this model. Grey: the program did not paint.*

## Results

A blind vote on 100 subjects that were opened once, at the end: same request and system prompt for everyone, first try against first try, names hidden, 160 votes by **one person, the project owner**. A tie counts half. Brackets: 95% intervals.

| This model against | Preferred, where both painted | Pairs | Result |
|---|---|---|---|
| Untrained model | **80.6%** (73.1 to 88.1) | 80 | preferred |
| Kimi K3.1 Pro | **63.2%** (51.8 to 75.4) | 57 | preferred, narrowly |
| MiniMax M4 | 60.9% (41.3 to 78.3) | 23 | not decided |

- **94.5% of its programs paint,** the same as the untrained model. Most failures ran out of tokens.
- Kimi and MiniMax painted one try each, at low reasoning effort, with a prompt written for this model.
- Version 1, Claude and Qwen were not tested against it.

The [full report](https://github.com/ishaangupta-YB/inkling-mini-paint/blob/main/results_v2/REPORT.md) has every number, and the repository has every vote and raw reply.

## How to prompt it

1. **Use the system prompt** in [`system_corner.txt`](system_corner.txt), word for word.
2. **Describe the picture** in a sentence: *"Paint a brown beaver, whole, alone with lots of white paper around it."*
3. **Turn thinking off** and open the reply with `<|message_model|><|content_text|>`.
4. **Temperature 1.0, up to 8,192 tokens.** A program takes about 5,300.

The reply is one JavaScript program for p5.js 1.11.3 with p5.brush 1.1.4. The renderer and its harness are in [`v2/`](https://github.com/ishaangupta-YB/inkling-mini-paint/tree/main/v2).

## Loading: expect to convert it first

The adapter was trained and tested only on Fireworks and is exported in their layout. Version 1, exported the same way, does not load with standard PEFT as it is: the expert layers are named differently from the public base weights. Version 2 has not been tried outside Fireworks.

## How it was trained

Reinforcement learning (GRPO) from the untrained model: 50 updates of 8 requests x 8 tries, learning rate 1e-4 for the first 15, then 5e-5. DeepSeek V4.1 Flash compared all tries of a request side by side. Training went on to update 150, but in a blind vote of 240 pairs the owner preferred update 50, so this is update 50.

## Limits

- **One person's taste** chose the version and decided the test.
- Subjects can come out small or dark; fine construction (a raven, a harmonica, a cutting board) often goes wrong.
- The judge that trained it agreed with the owner on about 67% of pairs.

## Licence and credits

Apache 2.0, like the base model. Painting library: [p5.brush](https://github.com/acamposuribe/p5.brush) by Alejandro Campos Uribe, used with [p5.js](https://p5js.org). The idea of teaching this model to paint by code comes from [@xikronz and team](https://huggingface.co/spaces/xikron/inkling-2-small-multimedia).
