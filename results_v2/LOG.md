# Version 2: what was done, in order

**30 December 2026, phase 0**
- Subjects split before any request was written: 634 train, 40 dev, 100 test, and the blog's 34 as a bridge. 2,700 requests in four levels, by GLM 5.3 Flash.
- Prompt comparison on 16 training requests x 2 tries: origin in the corner or the centre, thinking off or 0.2. 117 of the first 122 painted. The judges see no clear difference (28 to 30 paintings a cell). By eye all four are pale and thin; a richer prompt (`v2/system_rich.txt`) is next.
- Speed of the free tier: about 700 tokens a second, 4,000 tokens a painting. An update of 64 tries: about 6 minutes.
- **A cost of $0.0027 on the Fireworks account.** The first free run crashed on a bug of ours and closed its session while a request was open; Fireworks billed that one reply (982 tokens read, 2,406 written). `v2/free.py` now waits for every open request before it closes a session; `v2/test_free.py` checks both ways a run can end.
- Nexus lists its included models. Inkling 2 Small and Qwen4-Max are not on the list, so `v2/nexus.py` refuses them. Five Inkling calls ($0.03 by the "cost" field) were made before that was known; they do not show in the Fireworks account's books, because Nexus is a separate account.

**30 December 2026, phase 0 and 1, continued in a second session**
- Free-tier runs went on after the owner said to continue. First live run with the closing fix: session closed cleanly, books unchanged at $0.002784.
- Richer prompt (`v2/system_rich.txt`), 16 requests x 4: 62 of 64 painted. By eye deeper and larger. **The judges see no gain**: every difference from the corner prompt has an interval that includes zero (GLM appeal -0.046, 95% -0.112 to +0.025). It writes longer programs: median 4,639 tokens against 3,652. So the owner's votes choose the prompt.
- Both prompts now write `brush.` before beginShape, vertex and endShape, and ask for exact brush names. Before, 4 of 192 programs drew bare p5 outlines and 6 misspelled a name.
- Vote paintings, untrained model: 100 training requests x 2 prompts x 2 tries, 367 of 400 painted, $0.
- Vote paintings, open models through Nexus: Kimi K3.1 Pro 45 replies ($2.48), MiniMax M4 45 replies ($4.69 by our own cautious guess, it reports no cost). 71 of 90 painted; 16 MiniMax replies hit the 16,000-token limit and were not repeated, so the vote says less about MiniMax, and only about its shorter programs.
- Voting page: 300 pairs: 107 same prompt, 103 prompt against prompt, 70 against an open model (44 Kimi, 26 MiniMax), 20 shown again swapped. The key is `results_v2/votes_key.json`.
- **Baseline of the untrained model** (40 dev requests x 8 tries, thinking off, both prompts; `results_v2/baseline_dev.json`): corner 301 of 320 painted (94%), rich 298 (93%). Most failures are invented calls: brush.ellipse, brush.translate.
- The rich prompt is **worse on the subject** by all three judges (intervals over the 40 requests): GLM -0.050 (95% -0.078 to -0.020), DeepSeek -0.016 (-0.026 to -0.008), CLIP -0.82 (-1.34 to -0.36). On paint and appeal no gain; DeepSeek's appeal is slightly lower (-0.009, -0.017 to -0.002). It also writes 29% more tokens. The owner's votes still decide, but without a clear preference for rich the corner prompt is the choice.

**30 December 2026, phase 1: the owner's votes**
- 300 votes, median 3.9 s each, 4 ties. Left was picked 170 times, right 126: a small habit, evened out because sides were drawn at random. Of 20 repeats, 15 the same, 3 opposite, 2 with one tie.
- Prompt: rich beat corner in 50.5% of 103 pairs (95% 41 to 60). No preference, so **the corner prompt is used**, as said beforehand.
- The untrained model won 23% of 44 pairs against Kimi K3.1 Pro (11 to 36) and 8% of 26 against MiniMax M4 (0 to 19; finished programs only).
- **The judge gate is NOT passed.** 37 judge teams were fixed before any result (`v2/agree.py`). The best on the choosing half (DeepSeek alone, subject 0.6, paint 0.2, appeal 0.2: 69.8% of 139) agrees on 63.3% (55 to 72) of the 139 checking pairs; CLIP-L alone 64.0%. Needed: 65% and better than CLIP-L. On pairs of our own model 59.4%, against open models 75.8%. The checking half is now spent. RL does not start.
- Second round of judges (`v2/pair_judge.py`): both paintings side by side, both orders. Choosing half, 139 pairs: DeepSeek 71.9%, with eight of the owner's choices as examples 72.3%; GLM 69.1% and 64.7%; both 69.1% and 73.4%. (A first pass read GLM's thinking as its answer; those numbers were thrown away and GLM was run again.)
- Cost of a full RL run (134,400 calls): DeepSeek plain $4, both with examples $167. **Chosen before looking at the checking half: DeepSeek, side by side, plain.** It is then tested once on the checking half, which the first round had already used once.
- **Check of that judge, 139 pairs: 69.1% (60.5 to 77.0). First condition (65%) met. Second (better than CLIP-L, interval above zero) not met: +5.0 points (-3.3 to +13.5).** Own pairs 65.1%, against open models 81.8%.
- Both halves together, 278 pairs: 70.5% (65.2 to 75.7), +9.7 points on CLIP-L (3.8 to 15.4). A little flattering, because one half helped to choose it. When it is very sure (181 pairs) it agrees 78.5% of the time, when unsure (51) 49%.
- The 20 surest misses: `pictures/judge-misses.jpg`. RL has not started; the owner decides.

**30 December 2026, a clean test for the judge (rule fixed before the paintings or votes exist)**
- 120 new pairs: the untrained model against itself, corner prompt, 120 requests and subjects that were not in the first vote, one pair each.
- Judge tested: DeepSeek side by side, both orders, plain, exactly as chosen before.
- **It passes if both hold:** (1) at least 65% agreement on the 120 new pairs; (2) better than CLIP-L with a 95% interval above zero on all pairs that did not help to choose it: the 139 of the checking half and the new 120 together. The new 120 alone are reported as well. If it passes, the rehearsal starts (free tier). If not, it does not, and the owner is told.
- **Result of the clean test: NOT PASSED.** 120 votes, 2 ties. New pairs: judge 65.3% (55.9 to 73.7), CLIP-L 61.0%. (1) at least 65%: met, barely. (2) checking half + new pairs, 257: judge 67.3%, CLIP-L 62.6%, gain +4.7 points (-2.1 to +11.4): not met. RL does not start.
- Exploratory, on all 396 votes already seen (`v2/explore.py`, proves nothing by itself): DeepSeek 68.9% (64.3 to 73.3), CLIP-L 60.9%, a blend with a learned weight 68.9%: adding CLIP-L does not help. On two tries of our own model DeepSeek agrees 66.0% (61.0 to 71.0).

**30 December 2026, phase 2: the rehearsal**
- The owner, told that the gate is not passed, decided to run the rehearsal anyway (20 updates at learning rate 5e-5 and 20 at 1e-4). The long run still waits for the owner's OK.
- `v2/rl.py` tested live, 2 tiny updates (2 requests x 4 tries), $0: training step, save, stop and going on from a save all work. Then 5 of 8 programs painted in the second one; ordinary invented calls, two of the three failures on one request. Rehearsal started 16:30 UTC.

## 30 December 2026: first rehearsal run (learning rate 5e-5, 20 updates) finished

- 16:28 to 19:34 UTC, one start, no crash, Fireworks books unchanged at $0.002784. Checkpoint after update 20 saved.
- Dev, 40 requests x 4 tries, against the untrained model (corner prompt; `v2/before_after.py`, output in `rehearsal/lr5e-5/versus.txt`):
  - painted 158 of 160 (99%), untrained 301 of 320 (94%).
  - Side by side, 148 pairs where both painted, trained preferred by: DeepSeek (the training judge) 71.3% (63.7 to 78.3), GLM 66.9% (60.4 to 72.8), Kimi K3.1 Pro (not in the reward, never a teacher) 68.2% (58.9 to 76.7).
  - Absolute grades: DeepSeek up on all three questions, GLM up by about 0.02 but every interval includes zero. CLIP-L +0.37 (-0.29 to +1.06), no clear change.
- Limits: models judged this, not the owner. The training judge agreed with the owner on only 67% of pairs and its gate was not passed, so the owner's own blind vote is still the real test. One run, one seed.
- Variety among the 8 tries of a request showed no steady fall: 0.135 on average in updates 1 to 3, 0.123 in updates 18 to 20, 0.147 at update 16.
- The scoring shared this machine with the start of the second run, whose first update took 20 minutes instead of about 8. No try was lost.
- Picture, try 0 of every dev request, nothing picked: `pictures/rehearsal-lr5e-5.jpg`.
- Rule for the owner's blind vote after both runs, fixed before any vote (`v2/build_votes3.py`): up to 2 pairs for each dev request and run, trained against untrained; a run counts as better only if the owner's interval lies wholly above 50%.

## 30 December 2026: second rehearsal run (learning rate 1e-4, 20 updates) finished

- 19:34 to 22:56 UTC, one start, no crash, Fireworks books unchanged at $0.002784. Nexus this month $11.79 after all scoring.
- **Miss: programs grew too long.** Mean tokens 3,342 at update 1, 5,353 at 14, 6,618 at 20. Programs cut off at the 8,192-token limit: 0 to 1 of 64 in the updates before 12, 12, 5, 6 and 10 in updates 17 to 20. Dev: 143 of 160 painted (89%) against 94% untrained and 99% in the first run; all 17 failures were cut off. The reward itself hardly pays for length: within a request, length and reward correlate 0.08 among tries that painted (0.09 in the first run, which did not grow).
- Dev against the untrained model (`rehearsal/lr1e-4/versus.txt`), 136 pairs where both painted, trained preferred by: DeepSeek 75.0% (67.7 to 82.3), GLM 73.5% (65.4 to 81.0), Kimi 82.0% (76.3 to 87.7). Counting failures as losses, 160 pairs: 69.1%, 67.8%, 75.0%.
- First run for comparison, failures counted: 72.2%, 68.1%, 69.4%. The two runs are close; no judge has compared them with each other directly.
- Owner's blind vote: 158 pairs (80 first run, 78 second), sides drawn at random, page made and tried end to end. Only paintings that painted are in it, so it says nothing about the failures.

## 1 January 2027: the owner's blind vote on the long run (round four)

- The long run was stopped at update 150 by its rule (its log is on `claude/intelligent-pascal-gwqi8t`).
- 240 pairs: updates 50, 75, 100 and 150, every pairing once for each of the 40 dev requests, 480 different paintings, nothing picked. Key: `votes4_key.json`.
- Rule, fixed before any vote: an update's score is its share of wins (tie = half) over its 120 pairs; one is better than another only if the interval of the difference of scores lies clear of zero, otherwise they count as tied.
- Test of the taste model (`v2/taste.py`, learned from the 523 decided votes of rounds 1 to 3): its guesses are sealed in `votes4_guess.json`. It passes at 65% or more of the decided pairs with a range clear of 50%.
- Page tried end to end, 240 of 240; the reader tried on made-up votes. No Fireworks run and no Nexus call.
- **Result: update 50 is the owner's best; 100 more updates brought no gain in the owner's eyes.** 240 votes, 53 ties, median 2.1 s. Share of wins over 120 pairs: 50: 62.5% (53.7 to 71.3), 100: 47.9% (39.6 to 56.2), 150: 47.1% (38.8 to 55.8), 75: 42.5% (35.0 to 50.0). By the rule 50 is better than 75 (+20.0 points, +5.0 to +34.2) and 150 (+15.4, +2.5 to +27.9), and counts as tied with 100 (+14.6, -0.8 to +28.8). 75, 100 and 150 cannot be told apart.
- The judges had put it the other way round: DeepSeek 100 over 50 in 58%, 150 over 100 in 63% of pairs; the owner 41% and 45%.
- **The taste model did NOT pass:** 56.7% (49.4 to 63.9) of 187 decided pairs, 65% was needed. It may not be a reward. Its 72% on round 3 came partly from telling trained from untrained, which is easier. Learned again with round 4 included it reaches 64.7% on unseen requests of round 4 (exploratory).
- What the chosen paintings have in common (`check_1jan/why4.py`, exploratory): a longer program in 61.5% (52.2 to 70.3) of decided pairs, but not once update 50 is left out (51.6%). Painted share, brightness, contrast, colour and fine detail: nothing clear. Update 50 writes the longest programs (5,382 tokens; 75: 3,766; 100: 4,002; 150: 4,914).
- So the shrinking subjects noted on 1 January are real but do not explain the votes by themselves.
