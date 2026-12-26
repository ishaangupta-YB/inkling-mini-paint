# Does a free, local beauty score agree with people?

Share of vote pairs (blog's stage 3, round 1; same request, different votes) put in the human's order. 0.5 is a coin. 95% intervals drawn over the 40 things, split membership {'train': 0, 'dev': 40, 'test': 0, 'wide': 0}; used for calibration only.

- b16_rec: the current reward. laion: the LAION aesthetic head on CLIP L/14. contrast: beautiful-versus-ugly prompts.
- 'held-out blend': the blend is chosen on half of the things and measured on the other half, 200 splits.
- The named blends at the bottom are the best of 45 on the same votes, so their gains are flattering.
- Decision: promising, not clearly better. RL stage 1 uses recognition only; the blend is for a later taste run.

```
623 painted
1788 pairs 40 things
coverage       0.490 [0.442,0.538]  gain over b16 -0.118 [-0.188,-0.043]
steps          0.534 [0.491,0.575]  gain over b16 -0.074 [-0.134,-0.014]
b16_margin     0.608 [0.558,0.657]  gain over b16 0.000 [0.000,0.000]
b16_rec        0.608 [0.558,0.657]  gain over b16 0.000 [0.000,0.000]
b16_contrast   0.577 [0.533,0.619]  gain over b16 -0.031 [-0.088,0.029]
l14_margin     0.610 [0.564,0.655]  gain over b16 0.002 [-0.049,0.054]
l14_rec        0.610 [0.564,0.655]  gain over b16 0.002 [-0.049,0.054]
l14_contrast   0.568 [0.530,0.602]  gain over b16 -0.040 [-0.100,0.021]
laion          0.596 [0.548,0.643]  gain over b16 -0.012 [-0.075,0.054]
held-out blend 0.637 b16 0.608
[(('b16+l14', 'laion', 0.75), 108), (('b16+l14', 'laion', 0.25), 41), (('b16', 'laion', 0.25), 17), (('l14', 'laion', 1), 11), (('l14', 'b16_contrast', 0.75), 5), (('b16+l14', 'laion', 0.5), 3)]
b16 0.608 [0.558,0.657]  gain 0.000 [0.000,0.000]
l14 0.610 [0.564,0.655]  gain 0.002 [-0.049,0.054]
b16+l14 0.619 [0.574,0.662]  gain 0.011 [-0.022,0.044]
('b16+l14', 'laion', 0.75) 0.652 [0.605,0.696]  gain 0.044 [0.001,0.087]
('b16+l14', 'laion', 0.25) 0.645 [0.599,0.689]  gain 0.037 [0.001,0.072]
('b16+l14', 'laion', 1) 0.642 [0.591,0.690]  gain 0.034 [-0.014,0.084]
('b16+l14', 'laion', 0.5) 0.641 [0.595,0.683]  gain 0.033 [-0.004,0.070]
('l14', 'laion', 1) 0.634 [0.585,0.682]  gain 0.026 [-0.030,0.087]
```
