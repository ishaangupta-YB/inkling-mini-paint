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
- **The owner's blind vote, 158 votes, 31 ties, by the rule fixed beforehand: both runs count as better than the untrained model.** 5e-5: 63.7% (53.7 to 73.8, 80 pairs: 43 better, 16 the same, 21 worse). 1e-4: 66.0% (55.7 to 75.6, 78 pairs: 44, 15, 19). The two cannot be told apart, and failures were not in the vote (99% against 89% painted).

## 30 December 2026: the long run

- The owner asked for it, in the first session (`claude/intelligent-pascal-gwqi8t`). The second session has stopped.
- The two rehearsal runs compared with each other for the first time (`rehearsal/fast-vs-gentle.json`, `pictures/rehearsal-fast-vs-gentle.jpg`), failures counted as losses: the outside examiner Kimi prefers 1e-4 in 72.5% (63.7 to 81.2, 80 pairs), DeepSeek in 57.2% (48.1 to 66.6, 160 pairs). By eye 1e-4 is richer too. Its fault was length alone, and that got out of hand after update 16.
- **So the long run goes on from the 1e-4 rehearsal at update 15** (62 of 64 painted, none cut off, median 5,277 tokens), with its optimiser state, **at learning rate 5e-5**: the rate that stayed steady, and the one the studies of this size used. Same order of requests, 300 updates in all. Update 15 itself was never measured on the dev requests; the milestone at update 25 is the first check. If it does not at least equal the 5e-5 rehearsal there, go back to that run's save (`run-e4e16a00b0814feeb4a78e8f138d04c1/s20r58257`).
- "u20" in the milestone files is the 5e-5 rehearsal after 20 updates.
- Changes to `v2/rl.py`, all tested offline and with a stand-in for Fireworks (`v2/test_rl.py`):
  - A try that painted pays for length above 5,500 tokens, up to 0.25 of reward at the 8,192 limit. Reason: the 1e-4 rehearsal grew until 10 of 64 programs were cut off. At the start about four in ten tries are longer than that.
  - Every 25 updates: 40 dev requests x 4 tries. Scored by `v2/milestone.py` against the untrained model and the milestone 50 updates earlier, by DeepSeek (the training judge) and Kimi K3.1 Pro (outside examiner, never in the reward).
  - Stops by itself: over ten updates fewer than 90% painted, variety under 0.08 (0.13 now), more than 6 of 64 cut off, or more than 16 left out; also on any cost, a refusal of the free tier, or $25 on Nexus.
  - CLIP uses two processor cores: with four, it and the painting browsers slowed each other down badly.
- `v2/keep.sh` pushes the save and the numbers after each round, and makes every 50th update a lasting model `inkling2-watercolor-v2-uNNN`.
- **To go on after a lost machine:** set up as in `replicate/setup.sh` (cookbook only), copy `results_v2/long/{state.json,metrics.jsonl,snapshots.jsonl,dev-u*.jsonl}` to `runs_v2/long/`, `results_v2/rehearsal/lr5e-5/dev.jsonl` to `runs_v2/long/dev-u20.jsonl`, the corner rows of `results_v2/base-dev.jsonl` to `runs_v2/base-dev.jsonl`, touch `dev-uN.done` for the milestones already scored, then `setsid bash v2/long.sh`.

### Long run, milestone 25 (31 Dec 02:30 UTC): keep this start
154 of 160 dev tries painted. Share of pairs won (95% range), DeepSeek 160 pairs, Kimi 80 pairs:
- over untrained: DeepSeek 70.6% (62.2-78.7), Kimi 78.7% (68.8-87.5)
- over the gentle rehearsal at update 20: DeepSeek 51.2% (41.2-61.3), Kimi 66.9% (55.6-77.5)

The rule was "at least equal to the gentle save, else go back": DeepSeek calls it a tie, Kimi prefers this run, so it goes on.
By eye: deeper colour and fuller backgrounds; some subjects lose clarity (koala, fig, starfish small in the dark).

31 Dec 02:41 UTC: the trainer crashed in update 27. It read the Nexus ledger at the instant another process was rewriting it (nexus.py).
The ledger is now swapped in whole; v2/test_nexus.py fails on the old code and passes on the new. The runner went on from the save at
update 25, so update 26 is done again.

### Long run, milestone 50 (31 Dec 07:30 UTC): clearly better
159 of 160 dev tries painted, median 5,415 tokens. Share of pairs won (95% range), DeepSeek 160 pairs, Kimi 80 pairs:
- over untrained: DeepSeek 83.8% (77.2-89.4), Kimi 91.2% (85.0-96.3); at update 25 it was 70.6% and 78.7%
- over the gentle rehearsal at update 20: DeepSeek 65.6% (56.9-74.4), Kimi 83.8% (75.0-92.5)

First promotion worked at $0: inkling2-watercolor-v2-u050. Books unchanged at $0.002784.
By eye: koala, starfish and kingfisher are clear again; richer scenes. Weak: hot spring hard to read, tortoise and fig very dark.
Watch for a drift to dark scenes, and for length (5,100-5,400 again).

### Long run, milestone 75 (31 Dec 11:10 UTC): no better than update 50
158 of 160 painted, median 3,711 tokens (update 50: 5,360). Share of pairs won (95% range), DeepSeek 160 pairs, Kimi 80 pairs:
- over untrained: DeepSeek 86.3% (80.0-91.9), Kimi 88.7% (81.2-95.0)
- over the gentle rehearsal at update 20: DeepSeek 66.9% (59.4-74.4), Kimi 71.9% (61.3-81.9)
- straight against update 50 (v2/head_to_head.py, added because both win too often against the old models to be told apart):
  DeepSeek 42.2% (34.4-50.0), Kimi 38.8% (27.5-50.0). Update 50 is still the best; 75 is probably slightly worse.

By eye 75 looks tidier and more accurate (hot spring, starfish, koala), so the judges and my look disagree.
Length: within a request the judge alone does not favour short programs (correlation -0.10 to +0.22); only the cost above 5,500 pushes
down. Length dipped at updates 30-45 too and came back. Nothing changed in the run.
Decision at update 100, fixed now: if it does not beat update 50 in a direct match with both judges at 50% or more and at least one
range clear of 50%, stop there, keep update 50 as the best and work out what to change before spending more updates.

### Long run, milestone 100 (31 Dec 15:17 UTC): stopped by the rule
158 of 160 painted, mean 4,021 tokens. Share of pairs won (95% range), DeepSeek 160 pairs, Kimi 80 pairs:
- over untrained: DeepSeek 88.7% (83.1-93.8), Kimi 95.0% (90.0-98.8) - the highest of the four milestones
- over update 50: DeepSeek 58.1% (48.1-67.5), Kimi 55.0% (42.5-66.2): both above 50%, neither range clear of it, so the rule says stop

Stopped with SIGTERM during update 103; the session drained and closed, books unchanged at $0.002784. The last save is update 100
(state.json, with optimiser state); updates 101 and 102 are lost. inkling2-watercolor-v2-u050 and -u100 are lasting models.
What the numbers of the run show, updates 26-35 against 86-95: the judge's certainty within a request fell from 0.67 to 0.55, and the
tries of a request became more alike (0.128 to 0.110). So each update now learns from closer calls. Likely, not proven: 64 tries an
update is too few for that, and the steps wander (update 75 fell back, length swings between 3,400 and 5,400 tokens).
Proposed: go on from update 100 with 16 requests an update instead of 8, everything else the same. Waits for the owner.

### Long run, second half (31 Dec): 16 requests an update
The owner chose to go on from update 100 with twice as many paintings per update: 16 requests x 8 tries = 128. Same learning rate (5e-5),
judge, reward, prompt and end (update 300). Changed around it, tests extended:
- the stop limits for cut-off and left-out programs are shares now (they counted out of 64);
- milestones meet the best one so far (results_v2/long/best.json, now 100), and at 150, 200, 250, 300 Kimi sees all 160 pairs of that match;
- the live Nexus ledger is runs_v2/nexus_ledger.json; keep.sh copies it to results_v2/, and a new machine goes on from the copy. $25 stop unchanged.
The lost updates 101 and 102 are set aside in runs_v2/long/first-half/ and are done again.

Rule for updates 150, 200, 250, fixed now: go on only if the new milestone beats the best one so far with both judges at 50% or more and
at least one range clear of 50%; then it becomes the best. If not: stop. Updates 125, 175, 225, 275 are only looked at, unless both judges
put them clearly below the best (whole range under 50%): then stop too.

31 Dec 21:15-21:20 UTC: the container restarted during update 103; 101 and 102 were lost again (saves came every 5 updates). They took 32 and
28 minutes, of which 20-22 waiting for the 16 training calls. Prepared: a save after every update, and one training call with all tries, as in
Fireworks' recipe. The one call is used only if v2/test_batch.py shows the same gradient both ways.

One call or sixteen (free session, 64 tries from the save at update 100, learning rate 1e-12, results_v2/rehearsal/one-call-test.log):
the gradient's length before clipping was 4268.8 and 4256.3 apart, 4256.2 and 4254.4 together: the same within the noise of repeating
one way (0.3%). Time: 433 and 319 s apart, 233 and 309 s together, and the optimiser step waited 4-251 s by itself. So one call is right
and a little quicker at most; the slowness is mostly the free queue's load tonight. One call is used from here on.
Saves stay at every 5 updates: a save took 100 s (median, up to 151) in the calm part of the run, so saving every update would cost 6 hours or more
to protect against about one lost hour per restart.

### Long run, milestone 125 (1 Jan 09:50 UTC): a tie with update 100
159 of 160 painted, mean 3,725 tokens. Share of pairs won (95% range), DeepSeek 160 pairs, Kimi 80 pairs:
- over untrained: DeepSeek 89.7% (84.1-94.7), Kimi 89.4% (81.9-96.3)
- over update 100: DeepSeek 52.8% (44.7-61.3), Kimi 48.1% (36.2-60.0)

Neither better nor clearly worse, so by the rule the run goes on to update 150, which decides. 25 updates with double the paintings have not
shown a gain yet; painting rate and length are steadier (96-100%, 3,400-4,500 tokens).
By eye: avocado and hot spring better; spider nearly lost in red on purple, ballerina pale, subjects somewhat smaller.

### Long run, milestone 150 (1 Jan 15:22 UTC): stopped by the rule; update 100 stays the best
158 of 160 painted, mean 4,928 tokens. Share of pairs won (95% range), 160 pairs each against update 100:
- over untrained: DeepSeek 93.1% (88.1-97.5), Kimi 90.0% (83.8-96.3, 80 pairs; update 100 had 95.0%)
- over update 100: DeepSeek 62.8% (53.4-71.9), Kimi 49.4% (40.0-58.8)

The training judge sees a clear gain, the outside examiner none. Kimi has been flat since update 100, over 50 updates of 128 tries: the
likely reading is that the model now learns DeepSeek's taste and not better painting. The handoff's rule for a flat examiner (about 60
updates) points the same way: stop or change the judge.
By eye: darker and more purple (music box, spider, camera, starfish, turtle), ballerina pale; kingfisher, fig and sink about as good.
Stopped with SIGTERM during update 152, session closed, books unchanged at $0.002784. Last save: update 150. Lasting models at $0:
inkling2-watercolor-v2-u050, -u100, -u150.
Proposed: a blind vote by the owner, update 100 against 150, to pick the version and to see which judge shares the owner's eye.

Correction (1 Jan 17:40 UTC): "darker" above was my eye on 20 pictures and does not hold. Over all painted dev tries the mean brightness is
191, 198, 194, 195, 192 (updates 50, 75, 100, 125, 150); 150 against 100: -0.7 +- 3.3, darker in 20 of 40 requests.
The vote proposed above is not built here: the other session (branch claude/gracious-pasteur-ox6lzu) reports the owner agreed there to a
blind vote on updates 50, 75, 100 and 150, and is building it. Its notes of 1 January (results_v2/check_1jan on that branch) also say that
DeepSeek and Kimi agree with the owner's round-three votes only 59% and 55% of the time (56 pairs).

### This session's part ends (1 Jan 20:00 UTC)
The other session passes on the owner's word: no more training now, go on with what is left. It also reports the owner's blind vote, 240 votes,
share of wins: update 50 62.5%, 100 47.9%, 150 47.1%, 75 42.5%; update 50 is the version to use (its files are on its own branch).
So both judges led this run astray after update 50: they had 100 level or ahead and 150 ahead (DeepSeek), the owner's eye has 50 first.
It does the merge, main, Hugging Face, the final test and the report. Nothing runs here; the 4-hourly check is off; the test split was not
opened. results_v2/long/tries-not-counted.jsonl.gz holds the tries of updates that never counted (stopped run, restart, after 150).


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

## 1 January 2027: the final test

- The owner ended training. Plan written first ([FINAL_TEST_PLAN.md](FINAL_TEST_PLAN.md)), then the 100 test subjects were opened once. 900 replies, none missing. Fireworks books unchanged at $0.002784; Nexus January $11.89.
- The owner's blind vote, 160 pairs, 19 ties: update 50 against the untrained model 80.6% (73.1 to 88.1), against Kimi K3.1 Pro 63.2% (51.8 to 75.4), against MiniMax M4 60.9% (41.3 to 78.3, 23 pairs, not decided). [REPORT.md](REPORT.md) has the rest.
