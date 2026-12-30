You are taking over version 2 of my project: train Inkling 2 Small with RL to paint beautiful, accurate watercolors by writing code, and test honestly how it compares with the best models.

Repository: ishaangupta-YB/inkling-mini-paint. Everything below is on the branch claude/upbeat-cori-pv0nxe. If plan_v2/ is missing in your checkout, run: git fetch origin claude/upbeat-cori-pv0nxe && git merge --ff-only FETCH_HEAD

READ FIRST, completely, in this order
1. plan_v2/PLAN.md (the plan; follow it)
2. plan_v2/evidence/judge_agreement.txt and the three pictures in plan_v2/evidence/
3. results/REPORT.md, results/ROUNDS.md, results/RL_RUN_1.md, results/STRESS_TEST.md (what version 1 taught us)
4. plan_v2/evidence/rl_methods.md and sota_and_data.md
5. replicate/wcfw/freerun.py, rollout.py, reward.py, opened.py, advantages.py, and replicate/s5_rl.py (reuse these)
Then look at https://github.com/OpenVerify-AI/Paint-RL and https://open-verify.com/open-ended-rl/. That repository has no licence: use the ideas, write your own code and your own system prompt.

DECISIONS ALREADY MADE
- A fresh run from the untrained model, in JavaScript with p5.brush 1.1.4. Do not continue the version 1 adapter.
- Thinking off to start. Open the reply with <|message_model|><|content_text|> (replicate/wcfw/opened.py).
- 8 requests x 8 tries, about 300 updates, LoRA rank 32, alpha 32, learning rate 5e-5 unless the rehearsal says otherwise.
- Judges run on Nexus, not on the free training tier (measured: far too slow there).
- Subjects are split before prompts are written. The test set is opened once.

HARD RULES
1. No extra cost, ever. Fireworks training: training_tier="free" only, sampling only from our own open run. If the free tier refuses, stop and tell me; never retry as paid. No deployments, no SMI, no chat calls with FIREWORKS_API_KEY.
2. Nexus (NEXUS_API_KEY) only within my Pro plan's included usage. Keep a running total from the "cost" field, and count calls as well, because some models report no cost. Stop at $25 in a month and tell me.
3. I have Fireworks' permission to use Nexus in any way for this project, including as the RL reward and for teacher examples. No email is needed. Rule 2's limits still hold.
4. One free run per model at a time. Run python replicate/bill.py before and after each launch. Close only sessions you opened.
5. Never print, commit or write down a key. The repository is public.
6. I have permission to use DeepSeek V4.1 Flash, GLM 5.3 Flash, MiniMax M4, Kimi K3.1 Pro, Qwen4-Max, Claude, GPT and Gemini as teachers for this project, so their paintings may be training data (PLAN.md, "Data: what may be used"). They may still be opponents.
7. Do not touch version 1's files in results/, runs/ and replicate/data/. New work goes in v2/ and results_v2/. Commit and push at every milestone to your own branch.
8. Do not overwrite or delete the saved version 1 model: accounts/<my account>/models/inkling2-small-watercolor-u100.

START NOW, WITHOUT ASKING
- Phase 0 (build, baseline on the free tier) and the voting page of phase 1.

STOP AND ASK ME
- For my votes, when the page is ready (300 pairs, private to me).
- With the judge result, before the first RL update: show me agreement with my votes, where the judges disagree with me, and 20 pairs they got wrong.
- With paintings from the rehearsal, before the long run.
- At once on any cost, refusal or crash you cannot resume from.

PRACTICAL THINGS THAT COST US TIME
- A background command stops after 2 hours. Save every 5 updates and resume; replicate/wcfw/freerun.py closes its session on SIGTERM, so the slot is freed.
- The free tier answers 429 with more than about 16 to 32 calls at once; wait and retry.
- Opening a run takes 10 seconds to 5 minutes; loading a saved model took over 5 minutes.
- A failure of ours (renderer crash, judge timeout) must be left out of the group, not scored 0.
- Promote milestones: promoted models stay and can be loaded back with load_adapter. Checkpoint names: at most 17 characters. Raw training checkpoints last about 30 days.
- The two AI judges prefer clean, graphic pictures to painterly ones (evidence/old_trained_vs_new_engine_untrained.jpg). My votes come first for that reason.

Tell me in plain words what you did, with numbers and pictures, and report a miss as a miss.
