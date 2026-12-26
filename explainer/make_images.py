"""Pictures for the interactive page: the eight real backpacks (painted here) and six before/after pairs from the blog's own sheets.
    python explainer/make_images.py <base-model.png> <round-25.png>"""
import json, sys
from pathlib import Path
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/halo/competition/watercolor"))
import common, wcpaint
out = ROOT / "explainer/img"
for i, p in enumerate(json.load(open(ROOT / "figures/data.json"))["group"]["programs"]):
    common.paint(wcpaint.read(p)[0]).image.resize((300, 300), Image.LANCZOS).save(out / f"bag{i}.jpg", quality=84)
names = "crocodile cup diamond dragon golf-club hamburger hand harp hat jacket laptop onion paintbrush pants penguin pickup-truck pig pillow pineapple pizza purse rhinoceros screwdriver sheep sleeping-bag soccer-ball sock squirrel stereo string-bean suitcase tiger train violin".split()
for sheet, tag in zip(sys.argv[1:3], ("before", "after")):
    im = Image.open(sheet).convert("RGB"); step_x, step_y = 188, 204
    for n in ("crocodile", "harp", "pig", "sock", "tiger", "violin"):
        k = names.index(n); x, y = 8 + (k % 7) * step_x, 8 + (k // 7) * step_y
        im.crop((x, y, x + 178, y + 178)).save(out / f"{n}-{tag}.jpg", quality=86)
