# The final test: written before it is opened

Written on 28 December 2026 at 14:11 UTC, while RL run 2 was at update 105 of 120. No trained model has been shown the 34 or the 93 things yet; only the untrained one has (0.235 and 0.180).

1. **Choice.** The last save of RL run 2 and the two best others by the running dev check are measured on the 40 dev things by the examiner, 8 tries each. The highest share recognised wins; a tie goes to the later save.
2. **Test.** The winner alone paints the blog's 34 held-out things and the 93 wide ones, 24 tries each, in the blog's words, sizes and token limit. Examiner: SigLIP2-base, the blog's, which had no part in training, picking or choosing rewards. The 34 are judged among the blog's own 359 labels.
3. **What is reported.** The share recognised with a 95% interval drawn over things, and the paired gain over the untrained model. Whatever it is. No second model is tried on these things to get a better number.
4. **Against the blog.** Its headline is 0.637 on the same 34 things (round 20, chosen after looking at that test nearly every round; its published weights: 0.636). "Beats the blog" means a higher share; "clearly beats" means that our interval lies above 0.637. With 34 things the interval is wide, about 10 points each way, so a clear win is unlikely even for a better model.

**17:06 UTC, before any result.** The choice fell on update 100 (dev: 0.625; updates 110 and 120: 0.609 each). Three starts of the test were refused by the free tier's rate limit (384 tries asked for at once) before a painting was saved; no score was made or seen. It now asks for 120 at a time and waits when refused. Model, things, words, number of tries and examiner are unchanged.
