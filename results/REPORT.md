# Report: a free replication that ties with the blog

**63.5% of the paintings of the blog's 34 held-out things are recognised. The blog reports 63.7%. That is a tie, not a win.** The untrained model reaches 23.5%. Everything ran on Fireworks' free tier; its books show $0.

![First try at each of the 34 test things](pictures/final-test-first-try.png)

*The first of 24 tries at each thing, not picked. Green: the examiner named it. Red: it did not. The dragon painted nothing.*

## The final test

Opened once, by rules written down before ([FINAL_TEST_PLAN.md](FINAL_TEST_PLAN.md)). Examiner: SigLIP2-base, the blog's, which took no part in training, picking or rewards. 24 tries a thing; 95% intervals drawn over things.

| | The blog's 34 things | 93 more things |
|---|---|---|
| Untrained | 23.5% | 18.0% |
| **Our model** | **63.5%** (52.7 to 73.5) | **50.0%** (43.3 to 56.6) |
| Gain | +40.0 points (30.9 to 48.9) | +32.0 points (26.6 to 37.4) |
| Painted | 96.7% | 96.2% |
| Recognised, of those painted | 65.7% | 52.0% |
| The blog | 63.7% | not measured |

- **Tie:** when the 34 things are drawn again and again, our share lands above 63.7% in 49 of 100 draws. The three sets of 8 tries gave 61.0%, 64.3%, 65.1%.
- **The 93 things are the better guide** to what the model can do with something new: half of the paintings are recognised, against 18% before.
- **Every painting is its own:** 789 different programs in 789 paintings, and 2148 in 2148.

## How it differs from the blog

- It was never trained on an example painting. The blog began by copying 111 of them; ours learned only from its own tries.
- The test was opened once. The blog looked at the same 34 things after nearly every round.
- Its reward includes a little beauty (a local LAION score), beside two recognisers.

## The way there

The 40 dev things, 8 tries each, scored by the blog's examiner. They are easier than the test.

| Step | Recognised | Painted |
|---|---|---|
| Untrained | 35.6% | 74.1% |
| Round 1: learn from its own best tries | 45.6% | 92.8% |
| Round 2 | 50.0% | 95.3% |
| Round 3 (measured twice) | 53.9% | 98.4% |
| Round 4: no gain, dropped | 51.9% | 95.3% |
| RL run 2, update 66 | 61.9% | 99.1% |
| **RL run 2, update 100: the model tested** | **62.5%** | 97.8% |
| RL run 2, update 120 | 60.9% | 98.4% |

RL run 1 did not work ([why](RL_RUN_1.md)). Details of the rounds: [ROUNDS.md](ROUNDS.md).

## What we learned

1. **Learning from your own best tries does much of the work** (+18 points in three rounds), then it levels off and begins to memorise.
2. **Many small RL updates worked, few large ones did not** (120 of 128 tries against 14 of 512). Start, judge and learning rate changed too, so this is not a clean comparison.
3. **From update 66 on, the reward went on rising (0.576 to 0.650) while the examiner stayed at 61 to 62%.** The second half mostly pleased its own judges. A next run should stop there or change the judge.
4. **Dev flattered us a little less than feared:** 62.5% on dev, 63.5% on the test.

## Limits

- 34 things give an interval of about 10 points each way. This cannot show who is better, us or the blog.
- "Recognised" is the opinion of one image model. Some good paintings are missed (the harp, the tiger).
- The beauty score agreed with people only slightly better than recognition alone ([TASTE_CHECK.md](TASTE_CHECK.md)). Nobody has judged these paintings by eye against the blog's.
- Weak spots: dragon, sleeping bag, rhinoceros, violin; among the 93, animals such as cheetah, deer and otter.

Check it yourself: `python replicate/s7_verify.py` computes everything again from `runs/final-*.jsonl`.

The model itself is a training checkpoint on Fireworks (`choice2` in [state.json](state.json)). Such checkpoints last about 30 days, so to about 27 January 2027. Loading it into a new free run is free; a deployment or serverless use is billed. The adapter weights are also on [Hugging Face](https://huggingface.co/ig12/inkling2-small-watercolor), where they do not expire.
