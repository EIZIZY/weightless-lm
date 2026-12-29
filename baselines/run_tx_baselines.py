#!/usr/bin/env python3
"""
Run matched-budget Dense Transformer baselines (tx_tiny ~100K, tx_small ~500K, tx_med ~2M)
across the weightless_llm benchmark suite using optimal CPU thread count (threads=2).
Merges statistical + Transformer results into results/baselines.json.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / ".venv" / "bin" / "python")
TX_SCRIPT = str(ROOT / "baselines" / "transformer_lm.py")


def run_tx(bench: str, size: str, steps: int, ctx: int, bs: int, lr: float,
           dropout: float, splits: str, threads: int = 2, max_eval: int = 102400) -> Dict:
    out_file = ROOT / "results" / "tx_runs" / f"{bench}__{size}.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        PY, TX_SCRIPT,
        "--bench", bench,
        "--size", size,
        "--steps", str(steps),
        "--ctx-len", str(ctx),
        "--batch-size", str(bs),
        "--lr", str(lr),
        "--dropout", str(dropout),
        "--threads", str(threads),
        "--eval-splits", splits,
        "--max-eval-tokens", str(max_eval),
        "--log-every", str(max(1, steps // 4)),
        "--save-json", str(out_file),
    ]
    print(f"=== TX {bench} | {size} | steps={steps} ctx={ctx} bs={bs} lr={lr} ===", flush=True)
    subprocess.check_call(cmd)
    data = json.loads(out_file.read_text())
    data["bench"] = bench
    data["family"] = "transformer"
    return data


def main():
    jobs = [
        # Compositional & OOD suite (full convergence, fast!)
        ("svo_comp",      "tx_tiny",  1600, 16,  64, 3e-3, 0.05, "val,test_id,test_ood", 2, 0),
        ("svo_comp",      "tx_small", 1600, 16,  64, 2e-3, 0.05, "val,test_id,test_ood", 2, 0),
        ("induction_ood", "tx_tiny",   800, 128, 24, 3e-3, 0.05, "val,test_id,test_ood", 2, 0),
        ("induction_ood", "tx_small",  600, 128, 24, 2e-3, 0.05, "val,test_id,test_ood", 2, 0),
        ("syntax_ood",    "tx_tiny",   800, 96,  24, 3e-3, 0.05, "val,test_id,test_ood", 2, 0),
        ("syntax_ood",    "tx_small",  600, 96,  24, 2e-3, 0.05, "val,test_id,test_ood", 2, 0),
        ("morph_ood",     "tx_tiny",   800, 32,  64, 3e-3, 0.05, "val,test_id,test_ood", 2, 0),
        ("morph_ood",     "tx_small",  800, 32,  64, 2e-3, 0.05, "val,test_id,test_ood", 2, 0),
        # Real-text Byte-level
        ("wt2_mini_byte", "tx_tiny",   600, 128, 32, 3e-3, 0.1,  "val,test_id,test_ood,test_ood_shakespeare,test_ood_alice", 2, 102400),
        ("wt2_mini_byte", "tx_small",  500, 128, 32, 2e-3, 0.1,  "val,test_id,test_ood,test_ood_shakespeare,test_ood_alice", 2, 102400),
        ("ts_byte",       "tx_tiny",   600, 128, 32, 3e-3, 0.1,  "val,test_id,test_ood,test_ood_shakespeare,test_ood_alice", 2, 102400),
        ("ts_byte",       "tx_small",  500, 128, 32, 2e-3, 0.1,  "val,test_id,test_ood,test_ood_shakespeare,test_ood_alice", 2, 102400),
        # Real-text BPE-2048
        ("wt2_mini_bpe",  "tx_tiny",   500, 128, 32, 4e-3, 0.1,  "val,test_id,test_ood,test_ood_shakespeare", 2, 102400),
        ("wt2_mini_bpe",  "tx_small",  400, 128, 32, 2e-3, 0.1,  "val,test_id,test_ood,test_ood_shakespeare", 2, 102400),
        ("ts_bpe",        "tx_tiny",   500, 128, 32, 4e-3, 0.1,  "val,test_id,test_ood,test_ood_shakespeare", 2, 102400),
        ("ts_bpe",        "tx_small",  400, 128, 32, 2e-3, 0.1,  "val,test_id,test_ood,test_ood_shakespeare", 2, 102400),
    ]

    results = []
    for job in jobs:
        results.append(run_tx(*job))

    out_path = ROOT / "results" / "tx_baselines.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {len(results)} Transformer baseline entries to {out_path}")

    # Merge with stat_baselines.json if present
    merged = []
    stat_path = ROOT / "results" / "stat_baselines.json"
    if stat_path.exists():
        merged.extend(json.loads(stat_path.read_text()))
    merged.extend(results)
    merged_path = ROOT / "results" / "baselines.json"
    merged_path.write_text(json.dumps(merged, indent=2))
    print(f"Merged total {len(merged)} entries into {merged_path}")


if __name__ == "__main__":
    main()
