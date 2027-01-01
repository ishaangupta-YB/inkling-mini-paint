# Version 2: report

**On 100 subjects it had never seen, the trained model was preferred over the untrained one in 80.6% of blind pairs, and over Kimi K3.1 Pro in 63.2%.** Against MiniMax M4 the vote is not decided. One person voted: the project owner. Fireworks' books show $0.0028 in all.

![Untrained above, update 50 below](pictures/final-vs-untrained.jpg)

*The first try on the first 20 test requests, nothing picked. Above: untrained. Below: update 50. Grey: the program did not paint.*

## The final test

By rules written down before it was opened ([FINAL_TEST_PLAN.md](FINAL_TEST_PLAN.md)). Same request and same system prompt for everyone, first try against first try, sides and names hidden, 160 votes. A tie counts half. Brackets: 95% intervals, drawn over requests.

| Update 50 against | Preferred, where both painted | Pairs | Result | Failures counted as losses |
|---|---|---|---|---|
| Untrained model | **80.6%** (73.1 to 88.1) | 80 | preferred | 78.8% (71.2 to 85.9) |
| Kimi K3.1 Pro | **63.2%** (51.8 to 75.4) | 57 | preferred | 61.7% (50.0 to 73.3) |
| MiniMax M4 | 60.9% (41.3 to 78.3) | 23 | **not decided** | 75.0% (61.3 to 87.5) |

- **Kimi is a narrow win.** With failures counted, the interval touches 50%. In the first vote, on training subjects, the untrained model had won 23% of its pairs against Kimi.
- **MiniMax often failed to paint:** 24 of its 40 programs did (8 hit its 16,000-token limit, 8 had errors). That lifts the last column; on the pictures alone nothing is shown.
- **Painted:** update 50 378 of 400 (94.5%), untrained 378 of 400 (94.5%), Kimi 59 of 60. Training brought no gain here: 12 of our 22 failures ran out of tokens.

Model judges, who do not decide. Share of pairs won by update 50, failures counted as losses:

| Judge | against untrained (400) | against Kimi (60) | against MiniMax (40) |
|---|---|---|---|
| GLM 5.3 Flash, not in the reward | 79.6% | 68.6% | 62.5% |
| Kimi K3.1 Pro, not in the reward | 83.3% | | 62.5% |
| DeepSeek V4.1 Flash, trained the model | 76.0% | 65.0% | 68.8% |

SigLIP2-base names the painted subject among the 808 things of our lists in 61.5% (53.5 to 69.0) of tries, untrained 52.2% (45.0 to 59.5); gain +9.2 points (3.7 to 14.7). Not comparable with version 1's 63.5%: other labels, wording and things.

![Kimi above, update 50 below](pictures/final-vs-kimi.jpg)

## How it was trained

1. **A new paint language:** JavaScript with p5.brush 1.1.4, 512 x 512, instead of version 1's simple brush steps. Requests for single things, settings, pairs of things, light, mood and number.
2. **Reinforcement learning (GRPO) from the untrained model,** LoRA rank 32, 8 requests x 8 tries an update, no example paintings and no teacher. Updates 1 to 15 at learning rate 1e-4, then 5e-5. Reward: DeepSeek V4.1 Flash compares all tries of a request side by side; a small bonus for being unlike the siblings; from update 16 a small charge for very long programs.
3. **The run went to update 150** (planned: 300) and was stopped by its own rule.
4. **Update 50 was chosen by the owner's blind vote** on 40 dev requests, 240 pairs: update 50 won 62.5%, 100 47.9%, 150 47.1%, 75 42.5%.

## What we learned

1. **The gain came in the first 50 updates.** After that the training judge saw further gains (update 150 over 100 in 63% of pairs) and the owner did not (45%). The model went on learning the judge, not the owner's taste.
2. **The judge was never good enough, and we knew it.** It agreed with the owner on 67% of pairs and missed the gate set for it. It can tell clear differences (72% agreement in the final test) but not fine ones.
3. **One try says little.** Two tries of the same model differ almost as much as tries of two updates. Judge with many requests, not with one picture.
4. **A small taste model learned from 523 votes did not pass** its test: 56.7% agreement, 65% needed.
5. **Too high a learning rate made programs grow** until they were cut off: 89% painted after 20 updates at 1e-4, against 99% at 5e-5.

## Limits

- **One voter.** "Preferred" means by the project owner. Other people may see it differently.
- **Kimi and MiniMax** painted one try each, at low reasoning effort, with a prompt written for our model. More thinking or another prompt may help them.
- **Not tested:** version 1, Claude and Qwen4-Max. Nothing here says how the model compares with them.
- **Weak spots seen in the pictures:** sushi, harmonica, cutting board, raven; subjects can come out small or dark.
- Best of several tries was not tested, because no judge was good enough to pick.

## Cost

Fireworks training and sampling: free tier; the books show $0.0028 in all, from mistakes at the start. Nexus, by our own count: $17.60 in December and $11.89 in January, within the $25 a month we allow ourselves ($4.69 and $3.54 of it are cautious guesses for MiniMax, which reports no cost).

## Where things are

- Every vote, key, score and raw reply: this folder; [LOG.md](LOG.md) tells the story in order.
- The model: [ig12/inkling2-small-watercolor-v2](https://huggingface.co/ig12/inkling2-small-watercolor-v2) on Hugging Face, and `inkling2-watercolor-v2-u050` on the owner's Fireworks account.
- Work the final numbers out again: `python v2/final_test.py --read results_v2/final/votes.json`.
