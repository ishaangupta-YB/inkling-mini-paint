# 6. Where else this works, and how to take it further

## The pattern behind the paint

Take away the watercolor and this is what remains:

> **A language model writes a short program → ordinary software runs it → you look at the result and score it → RL makes good programs likelier.**

It fits any job where:

1. the output can be written as **text in a small language**;
2. a **cheap, reliable program** turns it into something you can look at;
3. *judging* the result is much easier than *making* it;
4. the starting model succeeds **sometimes** (5–80% of tries).

Before you start on any idea, test point 4 by hand: 50 prompts, 8 tries each, look at them. If all or none succeed, fix the task first.

## Use cases

Sorted by how directly this kit carries over.

| Use case | The "paint language" | A reward you can compute | Who would want it |
|---|---|---|---|
| **Icons, logos, stickers as SVG** | SVG, or a safe subset | Renders? Recognised? Few shapes? Matches the brand colours? | Designers, app builders |
| **Children's books and learning cards** | This one | Recognised, plus a taste judge | Teachers, publishers |
| **Greeting cards, menus, posters** | A layout language | No overlaps, readable, balanced; a taste judge | Small businesses |
| **Charts from data** | Vega-Lite or matplotlib code | Runs? Right numbers? Labels legible? | Analysts |
| **Web components from a sketch** | HTML and CSS | Similarity to the sketch, no overflow, contrast rules | Front-end teams |
| **Diagrams from text** | Mermaid, DOT, TikZ | Compiles? All boxes and arrows there? No crossings? | Anyone who documents |
| **CAD parts** | OpenSCAD, CadQuery | Valid solid? Right size and volume? Printable? | Makers, engineers |
| **Embroidery, plotter, laser** | Stitch or pen paths | Path length, colour changes, density limits | Craft businesses |
| **Music** | MIDI or ABC notation | In key, right length, playable; a listener's vote | Game and video makers |
| **Game levels** | A tile map | A bot can finish it; difficulty in range | Indie developers |
| **Scientific figures from photos** | SVG or TikZ | Similarity to the original | Researchers |

**The strongest are those with hard checks**: CAD, charts, diagrams, game levels. "Is it a closed solid?" has no opinion in it and is hard to cheat. Painting is among the *harder* cases, since beauty is a matter of taste.

There is a second product in here that has nothing to do with pictures: **640 votes turned into a written rubric, and the rubric into a tireless judge.** Any team with a sense of "this is our style" and a few hundred examples can do that for its texts, support replies or thumbnails.

## How to make this project better

### Ideas with evidence behind them

They are in the kit or planned in [guide 5](05-replicate-on-fireworks.md): train more of the network, more prompts, graded and ranked rewards, a bigger and cleaner test, looking and repainting *with* examples to start from.

### Ideas I would try next (not tested, by me or in the sources)

- **Reward the parts, not just the whole.** "Pig" is one vague target. The requests already list parts: "a curly tail, two ears". Ask a vision model for each: *is there a curly tail?* Six yes/no answers give a finer score than one overall impression, and they tell you *what* the model cannot draw.
- **Ask blind.** "Is this a pig?" invites a yes. "What is this?" does not. A judge that must name the object without being told is much harder to please. [Hugging Face saw this with pelicans](https://huggingface.co/blog/sergiopaniego/pelican-env-openenv): only 40% of drawings from top models were named "pelican" when asked cold.
- **Practise what is hard.** Track success per thing. Spend more tries on those at 20–70%, few on those at 95% or 0%. That raises the share of mixed groups, the only ones that teach.
- **Pay for variety.** In each group, give a small bonus to good paintings that look unlike their good siblings. Otherwise every pig will soon be the same pig.
- **Teach composition in steps.** One thing, then "two pears", then "a cup on a book", then a small scene. Cards need this; the current training never asks for it.
- **Do not lose the poet.** Their adapter paints and has forgotten prose, so the harness switches it off for the poems. Mixing 10–20% ordinary writing examples into SFT is the usual remedy; check the poems before and after.
- **Give it better brushes.** `mirror` (most objects are symmetric), `repeat` (seeds, spots, windows), `group and move`. Shorter programs mean fewer chances for error. It also makes the task a new one, so your numbers no longer compare with the blog's.
- **Distil.** Once the big model paints well, use its best paintings to teach Inkling 2 Mini. Cheaper to run, and a nicer demo.

### Ideas I would *not* start with

- **Larger LoRA rank.** The makers' study found where you train matters more than how wide.
- **Hundreds more rounds of the same recipe.** The blog did that experiment for you: flat from round 13 to 31.
- **A bigger judge.** Until you have measured agreement with people, you do not know whether the judge is the problem.

## If you publish

A replication is worth more when others can trust it. Include: your baseline next to the blog's; dev and test numbers kept apart; intervals, not just means; **random** samples next to the best ones; what failed; your reward code; and credit to @xikronz's team, whose public code and data made this possible.
