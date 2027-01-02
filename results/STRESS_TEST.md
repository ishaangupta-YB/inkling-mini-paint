# A wider test of the finished model

28 and 29 December 2026. Rules and word list were committed before sampling (`6705964`). Run: [`replicate/s8_stress.py`](../replicate/s8_stress.py). Raw tries: `runs/stress/`. Fireworks' books afterwards: **$0**.

Model: RL run 2, update 100. "Recognised" = SigLIP2-base (the blog's examiner) names the thing. The second opinion is SigLIP2-large. Neither was used in training. Brackets: 95% interval, drawn over things.

| Test | Things × tries | Painted | Recognised | Second opinion |
|---|---|---|---|---|
| Blog's things, asked again | 34 × 8 | 96.3% | **64.0%** (52.6 to 74.6) | 62.1% |
| 93 more things, asked again | 93 × 8 | 96.6% | **51.1%** (44.0 to 58.2) | 52.0% |
| Blog's things, short words | 34 × 4 | 100% | 41.2% (29.4 to 52.9) | 50.7% |
| 93 more things, short words | 93 × 4 | 98.1% | 38.7% (31.5 to 46.5) | 39.5% |
| **60 new things, short words** | 60 × 8 | 99.2% | **31.5%** (23.5 to 39.8) | 30.6% |
| The same 60, untrained model | 60 × 8 | 32.9% | 3.8% (2.1 to 5.4) | 3.1% |
| 40 general questions | 40 × 1 | | 40 right; untrained: 40 right | |

![60 new things, first try, not picked](pictures/stress-new-things.jpg)
![Before and after](pictures/stress-before-after.jpg)

## What it says

1. **The result repeats.** The final test gave 63.5% and 50.0%; new tries give 64.0% and 51.1%.
2. **Training carries over to things it never met:** +27.7 points (20.0 to 35.6) on 60 things that are in no list of this project.
3. **Wording matters.** Over the 127 test things, "Paint a tiger." instead of a full description costs 15.2 points (9.6 to 20.6). Describe colour, view and parts.
4. **No damage seen elsewhere,** but 40 easy questions would only show large damage.
5. **Good at** simple, typical outlines: pitchfork and abacus 8 of 8, kite, menorah, metronome, catapult 7 of 8.
6. **Bad at** animals and things defined by detail. Never recognised in 8 tries: 21 of the 60, among them microscope, telescope, pelican, toucan, iguana, kayak, doughnut.

## Limits

- The examiner is strict: a pocket watch read as "clock" counts as wrong (8 of 8 tries).
- The first two rows are the same things as the final test. They show that the number is stable, not that it is higher.
- The untrained model mostly wrote no program for short requests (278 of 480 replies), so part of its gap is format, not drawing.
