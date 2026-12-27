# Rounds of "paint many, learn from your own best"

40 dev things, 8 tries each, scored by the blog's examiner (SigLIP2, never used in training or picking). These things are easier than the blog's 34: the untrained model reaches 0.356 here and 0.235 there, so do not compare with the blog's 0.637.

| Model | Learned from | Painted | Recognised | Of the painted ones |
|---|---|---|---|---|
| Untrained | | 0.741 | 0.356 | 0.481 |
| Round 1 | 715 of its own best (step 80) | 0.928 | 0.456 | 0.492 |
| Round 2, step 50 | 817 picked by two recognisers and a little beauty | 0.963 | 0.478 | 0.497 |
| **Round 2, step 75** | the same | 0.953 | **0.500** | 0.525 |

Round 2 against round 1: recognised +0.044 (95% -0.013 to +0.103), graded recognition +0.034 (+0.007 to +0.062). Steps 50 and 75 do not differ measurably; 75 goes on.
