"""python v2/before_after_sheet.py OUT.jpg FIRST LAST FOLDER...   try 0 of each dev request (no picking): untrained, then each run."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import asks  # noqa: E402
import before_after  # noqa: E402
import sheet  # noqa: E402

out, first, last, *folders = sys.argv[1:]
runs = [("untrained", before_after.RUNS / "base-dev")] + [(Path(f).name, Path(f) / "dev") for f in folders]
cells = []
for r in asks.load("dev")[int(first) : int(last)]:
    for name, stem in runs:
        painted = json.load(open(f"{stem}.painted.json"))
        png = next((v["png"] for k, v in painted.items() if k.split("|")[1] == "corner" and k.split("|")[3] == r["id"] and k.split("|")[4] == "0"), None)
        cells.append((f"{name}: {r['ask']}", png))
sheet.grid(cells, 2 * len(runs), out, 230)
