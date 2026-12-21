#!/usr/bin/env python3
"""Print the score of every graded session under a folder (a Harbor job folder or traces/)."""
import json, pathlib, sys

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
rows = []
for p in sorted(root.rglob("verifier/reward.json")):
    try:
        v = json.loads(p.read_text())
    except (OSError, ValueError):
        continue
    score = v.get("reward") if isinstance(v, dict) else v
    rows.append((str(p.parent.parent.relative_to(root)) or ".", score))
if not rows:
    sys.exit(f"no verifier/reward.json under {root}")
w = max(len(r[0]) for r in rows)
for name, score in rows:
    print(f"{name:<{w}}  {score if score is None else format(float(score), '.4f')}")
