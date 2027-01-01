"""python v2/final_sheet.py WHO OUT.jpg [N]     first tries on the test requests, in id order, nothing picked: WHO above, ours below."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_test as f  # noqa: E402
import sheet  # noqa: E402

who, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 20
a, b, cells = f.load(who), f.load("ours"), []
for s in range(0, n, 10):
    for name, x in ((who, a), ("update 50", b)):
        cells += [(f"{name}: {f.ask[i]['ask'][6:]}", x.get((i, 0))) for i in f.ids[s : s + 10]]
sheet.grid(cells, 10, out, 190)
