# Rounds of "paint many, learn from your own best"

40 dev things, 8 tries each, scored by the blog's examiner (SigLIP2, never used in training or picking). These things are easier than the blog's 34: the untrained model reaches 0.356 here and 0.235 there, so do not compare with the blog's 0.637.

| Model | Learned from | Painted | Recognised | Of the painted ones |
|---|---|---|---|---|
| Untrained | | 0.741 | 0.356 | 0.481 |
| Round 1 | 715 of its own best (step 80) | 0.928 | 0.456 | 0.492 |
| Round 2, step 50 | 817 picked by two recognisers and a little beauty | 0.963 | 0.478 | 0.497 |
| Round 2, step 75 | the same | 0.953 | 0.500 | 0.525 |
| **Round 3, step 80** | the best of 6,300 new tries (700) and 164 strong ones of round 2 | 0.984 | **0.539** (0.566, then 0.513 with fresh tries) | 0.548 |
| Round 4, step 30 | the best of 6,300 new tries (767) and 223 strong older ones | 0.963 | 0.516 | 0.536 |
| Round 4, step 60 | the best of 6,300 new tries (767) and 223 strong older ones | 0.953 | 0.519 | 0.544 |
| Round 4, step 93 | the same | 0.984 | 0.497 | 0.505 |
| **RL run 2, update 66** | 66 small updates, from round 3 | 0.991 | **0.619** | 0.625 |

Round 2 against round 1: recognised +0.044 (95% -0.013 to +0.103), graded recognition +0.034 (+0.007 to +0.062). Steps 50 and 75 do not differ measurably; 75 goes on.

Round 3 against round 2: recognised +0.066 (95% +0.006 to +0.125), graded recognition +0.050 (+0.017 to +0.086), painted +0.031 (+0.003 to +0.075). These 40 things have been used for decisions, so the numbers lean a little to the high side.

Round 4 did not help: against round 3, step 93 is at -0.069 (95% -0.122 to -0.022), step 60 at -0.047 (-0.103 to +0.013). It memorised: training loss 0.30, loss on held-back examples up from 0.54 to 0.73. Round 3 stays the best model.

Measured again with fresh tries, round 3 is at 0.539 over 16 tries a thing, +0.039 on round 2 (95% -0.014 to +0.094) and +0.083 on round 1 (+0.017 to +0.153). No save of round 4 beats it. The rounds have levelled off, about where the blog's early stages did; RL run 2 goes on from round 3 with many small updates and a better judge (two recognisers and a little beauty).

RL run 2, half-way (update 66 of 120): recognised +0.080 on round 3 (95% +0.034 to +0.127), graded recognition +0.054 (+0.025 to +0.083). The examiner had no part in its reward, so this gain is not a trick on the judges. 317 different programs in 317 paintings.
