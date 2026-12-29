#!/usr/bin/env python3
"""
Runner & evaluator wrapper for Track B: HDC-SDM-BLT (src/hdc_blt/hdc_blt).
Enforces SHA-256 benchmark integrity via benchmarks/evaluate.py, verifies actual
on-disk serialized state_bytes, causality canary, strict p > 0 & |sum-1| < 1e-5,
and logs peak RSS MB & wall-clock times.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from benchmarks.evaluate import load_benchmark

BIN = ROOT / "src" / "hdc_blt" / "hdc_blt"

DEFAULT_BENCH_SPECS = [
    # (bench_name, splits, max_eval_tokens)
    ("svo_comp",      ["val", "test_id", "test_ood"], 0),
    ("induction_ood", ["val", "test_id", "test_ood"], 0),
    ("syntax_ood",    ["val", "test_id", "test_ood"], 0),
    ("morph_ood",     ["val", "test_id", "test_ood"], 0),
    ("wt2_mini_byte", ["val", "test_id", "test_ood", "test_ood_shakespeare", "test_ood_alice"], 102400),
    ("ts_byte",       ["val", "test_id", "test_ood", "test_ood_shakespeare", "test_ood_alice"], 102400),
    ("wt2_mini_bpe",  ["val", "test_id", "test_ood", "test_ood_shakespeare"], 102400),
    ("ts_bpe",        ["val", "test_id", "test_ood", "test_ood_shakespeare"], 102400),
]


def run_one(mode: str, bench_name: str, splits: List[str], max_eval: int, extra_args: List[str]) -> Dict:
    tr = load_benchmark(bench_name, "train", verify_sha=True)
    V = tr["vocab_size"]
    reset_eos = 1 if tr["reset_on_eos"] else 0
    eos_id = int(tr["eos_id"]) if tr["eos_id"] is not None else -1

    with tempfile.TemporaryDirectory() as tmp:
        tr_bin = Path(tmp) / "train.bin"
        tr["tokens"].astype("<u2").tofile(tr_bin)
        state_path = Path(tmp) / "model.state"

        cmd = [str(BIN), mode, str(tr_bin), str(V), str(reset_eos), str(eos_id),
               "--save-state", str(state_path)]
        ev_meta = {}
        for sp in splits:
            if sp not in tr["meta"]["splits"]:
                continue
            ev = load_benchmark(bench_name, sp, verify_sha=True)
            toks = ev["tokens"]
            if max_eval > 0 and ev["meta"]["family"] != "comp_ood" and len(toks) > max_eval:
                toks = toks[:max_eval]
            ev_bin = Path(tmp) / f"{sp}.bin"
            toks.astype("<u2").tofile(ev_bin)
            msk_arg = "-"
            if ev["mask"] is not None:
                m_bin = Path(tmp) / f"{sp}_m.bin"
                ev["mask"][:len(toks)].astype("u1").tofile(m_bin)
                msk_arg = str(m_bin)
            sub_arg = "-"
            if ev["subtask"] is not None:
                s_bin = Path(tmp) / f"{sp}_s.bin"
                ev["subtask"][:len(toks)].astype("u1").tofile(s_bin)
                sub_arg = str(s_bin)
            cmd += ["--eval", f"{sp}:{ev_bin}:{msk_arg}:{sub_arg}"]
            ev_meta[sp] = ev

        cmd += extra_args
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        wall_s = time.perf_counter() - t0
        disk_bytes = os.path.getsize(state_path) if state_path.exists() else 0
        peak_rss_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0

    data = json.loads(proc.stdout)
    assert data.get("causality_ok") is True, f"CAUSALITY FAILED on {bench_name} ({mode})!"
    assert data.get("roundtrip_ok") is True, f"ROUND-TRIP RELOAD FAILED on {bench_name} ({mode})!"
    assert data["state_bytes"] == disk_bytes, f"state_bytes mismatch: reported={data['state_bytes']} disk={disk_bytes}"
    data["disk_state_bytes"] = disk_bytes
    data["wall_time_s"] = round(wall_s, 4)
    data["peak_rss_mb"] = round(peak_rss_mb, 2)
    data["bench"] = bench_name
    data["vocab_size"] = V
    data["extra_args"] = extra_args

    for sp, sd in data["splits"].items():
        assert sd["max_prob_sum_err"] <= 1e-5, f"Prob sum err too large on {bench_name}/{sp}"
        assert sd["min_prob"] > 0.0, f"Zero prob on {bench_name}/{sp}"
        ev = ev_meta[sp]
        sd["bpb"] = round(sd["bpt"] / ev["bytes_per_token"], 6)
        sub_names = ev["meta"].get("subtasks", {})
        if "subtasks" in sd and sub_names:
            sd["subtasks"] = {sub_names.get(k, k): v for k, v in sd["subtasks"].items()}

    # Compact status log
    val_sp = "test_id" if "test_id" in data["splits"] else list(data["splits"].keys())[0]
    sv = data["splits"][val_sp]
    ood_sp = "test_ood" if "test_ood" in data["splits"] else None
    so = data["splits"].get(ood_sp) if ood_sp else None
    msg = (f"[{mode:7s} | {bench_name:14s}] state={disk_bytes/1e6:5.2f}MB "
           f"tr={data['train_time_s']:5.2f}s wall={wall_s:5.2f}s "
           f"ID={sv['bpt']:.4f} ({sv['bpb']:.4f} bpb, t1={sv['top1']:.3f})")
    if "scored_bpt" in sv:
        msg += f" id_sc={sv['scored_bpt']:.4f}(t1={sv['scored_top1']:.3f})"
    if so is not None:
        msg += f" | OOD={so['bpt']:.4f} ({so['bpb']:.4f} bpb)"
        if "scored_bpt" in so:
            msg += f" ood_sc={so['scored_bpt']:.4f}(t1={so['scored_top1']:.3f})"
    msg += f" | diag={data.get('diag', {})}"
    print(msg, flush=True)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="hdc_sdm", choices=["hdc_sdm", "bpac_t1", "bpac_t2"])
    ap.add_argument("--benches", default="all", help="Comma-separated list or 'all' or 'comp' or 'real'")
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()

    extra = list(args.extra)
    if extra and extra[0] == "--":
        extra = extra[1:]

    if args.benches == "all":
        specs = DEFAULT_BENCH_SPECS
    elif args.benches == "comp":
        specs = [s for s in DEFAULT_BENCH_SPECS if s[0] in {"svo_comp", "induction_ood", "syntax_ood", "morph_ood"}]
    elif args.benches == "real":
        specs = [s for s in DEFAULT_BENCH_SPECS if s[0] in {"wt2_mini_byte", "ts_byte", "wt2_mini_bpe", "ts_bpe"}]
    else:
        wanted = set(args.benches.split(","))
        specs = [s for s in DEFAULT_BENCH_SPECS if s[0] in wanted]

    results = []
    for bench, splits, cap in specs:
        results.append(run_one(args.mode, bench, splits, cap, extra))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {len(results)} results to {out_path}")


if __name__ == "__main__":
    main()
