"""Contact sheets of the wider test: the FIRST try at each thing, never picked. Green: SigLIP2-base named it. Red: it did not."""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "runs/stress", ROOT / "results/pictures"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def sheet(names, title, out, things=None, cols=10, side=190):
    rows = [(n, {x["thing"]: x for x in map(json.loads, open(SRC / f"{n}.jsonl")) if x["k"] == 0}) for n in names]
    things = things or sorted(rows[0][1])
    font, big = (ImageFont.truetype(FONT, s) if Path(FONT).exists() else ImageFont.load_default() for s in (14, 22))
    lines = (len(things) + cols - 1) // cols
    cell = side + 26
    page = Image.new("RGB", (cols * (side + 10) + 10, 50 + lines * (cell * len(rows) + 12)), "white")
    d = ImageDraw.Draw(page)
    d.text((10, 12), title, "black", big)
    for i, thing in enumerate(things):
        for j, (name, found) in enumerate(rows):
            r, x, y = found[thing], 10 + (i % cols) * (side + 10), 50 + (i // cols) * (cell * len(rows) + 12) + j * cell
            file = SRC / "pictures" / name / f"{thing.replace(' ', '-')}-0.png"
            if file.exists():
                page.paste(Image.open(file).convert("RGB").resize((side, side), Image.LANCZOS), (x, y))
            d.rectangle([x, y, x + side, y + side], outline="#1a9850" if r["read"] else "#d73027", width=4)
            d.text((x + 2, y + side + 4), thing if file.exists() else thing + " (nothing)", "#1a9850" if r["read"] else "#d73027", font)
    page.save(out, quality=88)
    print(out, page.size)


if __name__ == "__main__":
    sheet(["trained-new"], "60 things in no list of this project, 'Paint a ...': the first try of 8, not picked", OUT / "stress-new-things.jpg")
    some = sorted({json.loads(line)["thing"] for line in open(SRC / "trained-new.jsonl")})[::5]
    sheet(["untrained-new", "trained-new"], "Every fifth new thing, first try. Top: untrained. Bottom: trained.", OUT / "stress-before-after.jpg", some, cols=6, side=240)
