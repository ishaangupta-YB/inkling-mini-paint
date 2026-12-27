# RL run 1: stopped after 14 updates, it did not work

40 dev things, 4 tries each, scored by the reward's own recogniser (CLIP B/16). Start: the SFT model. An update is 64 requests x 8 tries.

| After update | Learning rate | Recognised | Painted | Reward |
|---|---|---|---|---|
| 0 | | 0.287 | 0.906 | 0.341 |
| 2 | 6e-5 | 0.306 | 0.931 | 0.340 |
| 4 | 6e-5 | 0.275 | 0.944 | 0.334 |
| 8 | 6e-5 | 0.312 | 0.931 | 0.340 |
| 10 | 6e-5 | 0.300 | 0.950 | 0.331 |
| 12 | 2e-4 | 0.256 | 0.906 | 0.308 |
| 14 | 2e-4 | 0.256 | 0.875 | 0.280 |

- At 6e-5 nothing moved: 122 things painted in updates 1-5 and again in 6-10 scored the same (reward -0.012, 95% -0.031 to +0.007).
- At 2e-4 it got worse.
- Updates 3-10 ran in a process where the sampling and the training model differed slightly (KL 0.007; 0 in the processes before and after). Cause unknown.
- No error was found in the learning signal; the loop's end-to-end test passes. The likely reason is too few updates: the free tier's queue costs minutes per call, so this run made one large update per batch. The blog made about six small ones, 121 in all.

**What follows.** The blog went from 23% to 53% before its main RL, whose 114 updates added about 11 points. The first of its earlier stages was repeated "paint many tries, learn from your own best". Our one such round is the only step that has helped so far (dev, by the examiner: 0.356 to 0.456). So the tries of this run become the material for a second round (`replicate/s3b_pick.py`), and RL can come back later on a better model.
