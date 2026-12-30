# Version 2: what was done, in order

**30 December 2026, phase 0**
- Subjects split before any request was written: 634 train, 40 dev, 100 test, and the blog's 34 as a bridge. 2,700 requests in four levels, by GLM 5.3 Flash.
- Prompt comparison on 16 training requests x 2 tries: origin in the corner or the centre, thinking off or 0.2. 117 of the first 122 painted. The judges see no clear difference (28 to 30 paintings a cell). By eye all four are pale and thin; a richer prompt (`v2/system_rich.txt`) is next.
- Speed of the free tier: about 700 tokens a second, 4,000 tokens a painting. An update of 64 tries: about 6 minutes.
- **A cost of $0.0027 on the Fireworks account.** The first free run crashed on a bug of ours and closed its session while a request was open; Fireworks billed that one reply (982 tokens read, 2,406 written). `v2/free.py` now waits for every open request before it closes a session; `v2/test_free.py` checks both ways a run can end.
- Nexus lists its included models. Inkling 2 Small and Qwen4-Max are not on the list, so `v2/nexus.py` refuses them. Five Inkling calls ($0.03 by the "cost" field) were made before that was known; they do not show in the Fireworks account's books, because Nexus is a separate account.
