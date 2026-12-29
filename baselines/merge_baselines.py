#!/usr/bin/env python3
"""Merge stat_baselines.json and all results/tx_runs/*.json into results/baselines.json."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
merged = []

stat_path = ROOT / "results" / "stat_baselines.json"
if stat_path.exists():
    merged.extend(json.loads(stat_path.read_text()))

tx_dir = ROOT / "results" / "tx_runs"
if tx_dir.exists():
    for p in sorted(tx_dir.glob("*.json")):
        bench, _size = p.stem.split("__", 1)
        d = json.loads(p.read_text())
        d["bench"] = bench
        d["family"] = "transformer"
        merged.append(d)

out_path = ROOT / "results" / "baselines.json"
out_path.write_text(json.dumps(merged, indent=2))
print(f"Merged {len(merged)} baseline entries into {out_path}")
