#!/usr/bin/env python3
"""
Run all statistical & exact-match/retrieval baselines (MKN, PPM-D, Infini-gram)
across the weightless_llm benchmark suite and save structured results.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from benchmarks.evaluate import load_benchmark

BIN = ROOT / "baselines" / "stat_baselines"


def run_one(model: str, bench_name: str, splits: List[str], order: int, max_eval: int = 0) -> Dict:
    tr = load_benchmark(bench_name, "train")
    V = tr["vocab_size"]
    reset_eos = 1 if tr["reset_on_eos"] else 0
    eos_id = int(tr["eos_id"]) if tr["eos_id"] is not None else -1

    res = {
        "model": f"{model}_o{order}",
        "family": "statistical",
        "bench": bench_name,
        "order": order,
        "splits": {},
    }

    with tempfile.TemporaryDirectory() as tmp:
        tr_bin = Path(tmp) / "train.bin"
        tr["tokens"].astype("<u2").tofile(tr_bin)

        for sp in splits:
            if sp not in tr["meta"]["splits"]:
                continue
            ev = load_benchmark(bench_name, sp)
            toks = ev["tokens"]
            if max_eval > 0 and ev["meta"]["family"] != "comp_ood" and len(toks) > max_eval:
                toks = toks[:max_eval]
            ev_bin = Path(tmp) / f"{sp}.bin"
            toks.astype("<u2").tofile(ev_bin)

            msk_arg = "-"
            if ev["mask"] is not None:
                m_bin = Path(tmp) / f"{sp}_m.bin"
                ev["mask"][: len(toks)].astype("u1").tofile(m_bin)
                msk_arg = str(m_bin)
            sub_arg = "-"
            if ev["subtask"] is not None:
                s_bin = Path(tmp) / f"{sp}_s.bin"
                ev["subtask"][: len(toks)].astype("u1").tofile(s_bin)
                sub_arg = str(s_bin)

            cmd = [str(BIN), model, str(tr_bin), str(ev_bin), msk_arg, sub_arg,
                   str(V), str(order), str(reset_eos), str(eos_id)]
            out = subprocess.check_output(cmd, text=True)
            data = json.loads(out)
            data["bpb"] = round(data["bpt"] / ev["bytes_per_token"], 6)
            # Rename subtask numeric IDs to labels
            sub_names = ev["meta"].get("subtasks", {})
            if "subtasks" in data and sub_names:
                data["subtasks"] = {sub_names.get(k, k): v for k, v in data["subtasks"].items()}
            res["splits"][sp] = data
            res["train_time_s"] = data["train_time_s"]
            res["state_bytes"] = data["state_bytes"]
            sc = f" scored_bpt={data['scored_bpt']:.4f} scored_top1={data['scored_top1']:.4f}" if "scored_bpt" in data else ""
            print(f"  [{bench_name:14s} | {model}_o{order:2d} | {sp:20s}] "
                  f"bpt={data['bpt']:.4f} bpb={data['bpb']:.4f} ppl={data['ppl']:7.2f} "
                  f"top1={data['top1']:.4f} ml={data['avg_match_len']:.2f}{sc} "
                  f"state={data['state_bytes']/1e6:.2f}MB tr={data['train_time_s']:.2f}s ev={data['eval_time_s']:.2f}s",
                  flush=True)
    return res


def main():
    configs = [
        # (bench, splits, [(model, order), ...], max_eval_tokens)
        ("wt2_mini_byte", ["val", "test_id", "test_ood", "test_ood_shakespeare", "test_ood_alice"],
         [("mkn", 6), ("ppmd", 6), ("ppmd", 8), ("infinigram", 64)], 102400),
        ("ts_byte", ["val", "test_id", "test_ood", "test_ood_shakespeare", "test_ood_alice"],
         [("mkn", 6), ("ppmd", 6), ("ppmd", 8), ("infinigram", 64)], 102400),
        ("wt2_mini_bpe", ["val", "test_id", "test_ood", "test_ood_shakespeare"],
         [("mkn", 4), ("ppmd", 4), ("infinigram", 32)], 102400),
        ("ts_bpe", ["val", "test_id", "test_ood", "test_ood_shakespeare"],
         [("mkn", 4), ("ppmd", 4), ("infinigram", 32)], 102400),
        ("svo_comp", ["val", "test_id", "test_ood"],
         [("mkn", 6), ("ppmd", 6), ("infinigram", 16)], 0),
        ("induction_ood", ["val", "test_id", "test_ood"],
         [("mkn", 6), ("ppmd", 6), ("infinigram", 64)], 0),
        ("syntax_ood", ["val", "test_id", "test_ood"],
         [("mkn", 6), ("ppmd", 6), ("infinigram", 32)], 0),
        ("morph_ood", ["val", "test_id", "test_ood"],
         [("mkn", 8), ("ppmd", 8), ("infinigram", 32)], 0),
        # Also run wt2_full_byte & wt2_full_bpe (eval capped at 100K for speed, full train!)
        ("wt2_full_byte", ["val", "test_id", "test_ood"],
         [("mkn", 6), ("ppmd", 6)], 102400),
        ("wt2_full_bpe", ["val", "test_id", "test_ood"],
         [("mkn", 4), ("ppmd", 4)], 102400),
    ]

    all_results = []
    for bench, splits, models, cap in configs:
        print(f"=== {bench} ===")
        for model, order in models:
            all_results.append(run_one(model, bench, splits, order, max_eval=cap))

    out_path = ROOT / "results" / "stat_baselines.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"Saved {len(all_results)} statistical baseline entries to {out_path}")


if __name__ == "__main__":
    main()
