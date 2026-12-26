"""What has this cost, and is anything still open?    python replicate/bill.py            read only
Close a forgotten training session:                   python replicate/bill.py --close accounts/.../trainingSessions/ts-..."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from wcfw import freerun  # noqa: E402


def dollars(node):
    """Every cost in a usage answer, whatever its nesting."""
    if isinstance(node, dict):
        return sum(int(v or 0) / 1e9 if k == "costNanoUsd" else dollars(v) for k, v in node.items())
    return sum(map(dollars, node)) if isinstance(node, list) else 0.0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--close")
    args = p.parse_args()
    if args.close:
        freerun.close_session(args.close)
    summary, usage = freerun.bill()
    rows = [r for kind in usage.values() if isinstance(kind, list) for r in kind]
    print(f"last 30 days, by Fireworks' own books: ${dollars(usage):.4f} in {len(rows)} usage rows, {len(summary.get('lineItems', []))} invoice line items")
    print(f"tokens: {sum(int(r.get('promptTokens') or 0) for r in rows):,} read, {sum(int(r.get('completionTokens') or 0) for r in rows):,} written")
    for r in rows:
        if dollars(r):
            print("  BILLED:", r.get("modelName") or r.get("group"), f"${dollars(r):.4f}")
    for kind in ("deployments", "deployedModels"):
        found = freerun._get(f"{freerun.account()}/{kind}").get(kind, [])
        print(f"{kind}: {len(found)}" + (" <- a deployment bills by the hour while it runs" if found and kind == "deployments" else ""))
    print("open training sessions:", [s["name"] for s in freerun.open_sessions()] or "none")


if __name__ == "__main__":
    main()
