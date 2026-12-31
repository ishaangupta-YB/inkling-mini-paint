"""No network: several processes write a scratch ledger while others read it. Nothing may be lost or read half written.

    python v2/test_nexus.py
"""
import json
import multiprocessing
import tempfile
import time
from pathlib import Path

import nexus

N = 400


def write(path):
    nexus.LEDGER, nexus.SAVED = Path(path), Path(path).with_name("saved.json")
    nexus._pending.clear()
    for _ in range(N):
        nexus._pending["m", "dollars"] += 0.001
        nexus._flush(True)


def read(path):
    nexus.LEDGER, nexus.SAVED = Path(path), Path(path).with_name("saved.json")
    for _ in range(N * 10):
        nexus.total()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "ledger.json"
        path.with_name("saved.json").write_text(json.dumps({time.strftime("%Y-%m", time.gmtime()): {"m": {"calls": 0, "dollars": 5.0, "guessed_dollars": 0.0}}}))  # a new machine goes on from the copy
        jobs = [multiprocessing.Process(target=f, args=(str(path),)) for f in (write, write, read, read)]
        [j.start() for j in jobs]
        [j.join() for j in jobs]
        assert all(j.exitcode == 0 for j in jobs), [j.exitcode for j in jobs]
        nexus.LEDGER = path
        assert abs(nexus.total() - 5 - 2 * N * 0.001) < 1e-6, nexus.total()
    print("ledger: ok")
