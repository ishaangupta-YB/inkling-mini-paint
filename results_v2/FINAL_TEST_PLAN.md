# The final test of version 2: written before it is opened

Written on 1 January 2027. No model, trained or not, has painted the 100 test subjects, and nobody has read a result on them. The owner has ended training.

1. **Version.** Update 50 (`inkling2-watercolor-v2-u050`), chosen by the owner's blind vote on the dev requests. No other update is tried on the test.
2. **Requests.** The 100 test subjects, one request each, as written on 30 December. Same system prompt for everyone (`v2/system_corner.txt`).
3. **Who paints.** Update 50 and the untrained model: 4 tries each, temperature 1, at most 8,192 tokens, thinking off. Kimi K3.1 Pro: 1 try on the first 60 requests by id; MiniMax M4: 1 try on the first 40 (ids are hashes, so this is a random draw); at most 16,000 tokens and low reasoning, as in the first vote. Fewer requests for these two because they cost Nexus usage.
4. **The owner's eye decides.** A blind vote on first tries where both painted: update 50 against the untrained model on 80 requests, Kimi on up to 60, MiniMax on up to 40. Update 50 is "preferred" over an opponent only if its share of wins (tie = half) has a 95% interval, resampled over requests, wholly above 50%; "behind" if wholly below; otherwise it is not decided.
5. **Beside it, model judges,** try k against try k, both orders, a try that did not paint loses: GLM 5.3 Flash and Kimi K3.1 Pro (neither was in the reward; Kimi does not judge its own paintings), and DeepSeek V4.1 Flash, marked as the judge that trained the model. These judges matched the owner badly after update 50, so they do not decide.
6. **Also reported:** the share that painted, program length, and how often SigLIP2-base names the subject among the 808 things of our lists (a rough check; not comparable with version 1's 63.5%, which used other labels, wording and things).
7. **Not in the test, and why:** version 1 (its renderer may not be fetched here), Qwen4-Max (not among the models that Nexus includes), Claude (no included access). So nothing may be said about them.
8. **Everything is reported, whatever it is.** Money: free tier only for our model; Nexus stays under $25 a month.

**1 January 2027, 20:15 UTC: opened.** Checked first on 16 dev requests x 2 that the saved model is update 50: 31 of 32 painted, mean 5,585 tokens (5,384 in training, 3,542 untrained).
