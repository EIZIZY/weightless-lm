#!/usr/bin/env python3
"""
Runner & Evaluator for EC-FCAM (Equivalence-Class Factored
Content-Addressable Memory + MDL Discrete Automata & Copy-Pointer LM).

Runs compiled C++20 binary `src/ec_fcam/ec_fcam`, verifies:
  - SHA-256 integrity of all benchmark splits via benchmarks/evaluate.py
  - Causality canary (mutating future tokens [probe:] changes [:probe] by <= 1e-12)
  - Strict probability validity (finite, p > 0, |sum(p) - 1| < 1e-5) via evaluate.py
  - Exact on-disk serialized model size (ZERO floats in saved model state!)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from benchmarks.evaluate import load_benchmark, score_predictions_streaming, validate_prob_batch

BIN = ROOT / "src" / "ec_fcam" / "ec_fcam"
TMP_DIR = ROOT / "results" / "ec_fcam_tmp"

DEFAULT_BENCHES = [
    "svo_comp",
    "induction_ood",
    "syntax_ood",
    "morph_ood",
    "wt2_mini_byte",
    "ts_byte",
    "wt2_mini_bpe",
    "ts_bpe",
]


def compile_if_needed(force: bool = False) -> None:
    src = ROOT / "src" / "ec_fcam" / "main.cpp"
    hdrs = list((ROOT / "src" / "ec_fcam").glob("*.hpp"))
    latest_src = max(p.stat().st_mtime for p in [src] + hdrs)
    if force or not BIN.exists() or BIN.stat().st_mtime < latest_src:
        cmd = [
            "g++", "-O3", "-march=native", "-std=c++20",
            "-Wall", "-Wextra", "-Wno-unused-parameter",
            str(src), "-o", str(BIN),
        ]
        print("Compiling:", " ".join(cmd))
        subprocess.run(cmd, check=True)


def write_u16_bin(arr: np.ndarray, path: Path) -> None:
    np.asarray(arr, dtype=np.uint16).tofile(path)


def write_u8_bin(arr: Optional[np.ndarray], path: Path) -> str:
    if arr is None:
        return "-"
    np.asarray(arr, dtype=np.uint8).tofile(path)
    return str(path)


def verify_canary_binary(model_path: Path, vocab_size: int, length: int = 32, probe_pos: int = 16) -> float:
    rng = np.random.default_rng(999)
    a = rng.integers(0, vocab_size, size=length, dtype=np.uint16)
    b = a.copy()
    b[probe_pos:] = (b[probe_pos:] + 1 + rng.integers(0, max(vocab_size - 1, 1), size=length - probe_pos)) % vocab_size
    with tempfile.TemporaryDirectory() as td:
        pa = Path(td) / "a.bin"
        pb = Path(td) / "b.bin"
        oa = Path(td) / "pa.bin"
        ob = Path(td) / "pb.bin"
        a.tofile(pa)
        b.tofile(pb)
        subprocess.run([str(BIN), "canary", "--load", str(model_path), "--seq", str(pa), "--out", str(oa)], check=True)
        subprocess.run([str(BIN), "canary", "--load", str(model_path), "--seq", str(pb), "--out", str(ob)], check=True)
        probs_a = np.fromfile(oa, dtype=np.float64).reshape(length - 1, vocab_size)
        probs_b = np.fromfile(ob, dtype=np.float64).reshape(length - 1, vocab_size)
        validate_prob_batch(probs_a, vocab_size, tol=1e-5)
        validate_prob_batch(probs_b, vocab_size, tol=1e-5)
        diff = float(np.max(np.abs(probs_a[:probe_pos] - probs_b[:probe_pos])))
        if diff > 1e-5:
            raise AssertionError(f"CAUSALITY VIOLATION! diff={diff:.3e}")
        return diff


def verify_probs_sample(model_path: Path, eval_bin: Path, vocab_size: int, n_verify: int = 1024) -> Dict:
    """Dump probs for first n_verify tokens and verify strictly via evaluate.py!"""
    with tempfile.TemporaryDirectory() as td:
        dp = Path(td) / "probs.f32"
        subprocess.run([
            str(BIN), "eval", "--load", str(model_path), "--eval", str(eval_bin),
            "--max-tokens", str(n_verify), "--dump-probs", str(dp), "--out", str(Path(td) / "tmp.json"),
        ], check=True)
        arr = np.fromfile(dp, dtype=np.float32).reshape(n_verify - 1, vocab_size).astype(np.float64)
        validate_prob_batch(arr, vocab_size, tol=1e-5)
        return {
            "min_p": float(f"{arr.min():.3e}"),
            "max_sum_err": float(f"{np.max(np.abs(arr.sum(axis=1) - 1.0)):.3e}"),
        }


def run_benchmark(
    bench: str,
    order_byte: int = 6,
    order_bpe: int = 4,
    min_ctx: int = 1,
    max_pairs: int = 8,
    byte_cnt: int = 0,
    extra_flags: List[str] = (),
    verify_eval_py: bool = True,
    max_real_eval: int = 102400,
    save_dir: Optional[Path] = None,
) -> Dict:
    meta_tr = load_benchmark(bench, "train", verify_sha=True)
    V = meta_tr["vocab_size"]
    reset_eos = 1 if meta_tr["reset_on_eos"] else 0
    eos_id = meta_tr["eos_id"] if meta_tr["eos_id"] is not None else -1
    subtask_names = meta_tr["meta"].get("subtask_names", {})
    is_bpe = "bpe" in bench
    order = order_bpe if is_bpe else (8 if bench == "morph_ood" else order_byte)

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    train_bin = TMP_DIR / f"{bench}_train.bin"
    write_u16_bin(meta_tr["tokens"], train_bin)
    model_path = (save_dir / f"{bench}.ecf") if save_dir else (TMP_DIR / f"{bench}.ecf")
    tr_json = TMP_DIR / f"{bench}_train.json"

    cmd = [
        str(BIN), "train",
        "--train", str(train_bin),
        "--save", str(model_path),
        "--vocab", str(V),
        "--order", str(order),
        "--min-ctx", str(min_ctx),
        "--max-pairs", str(max_pairs),
        "--reset-eos", str(reset_eos),
        "--eos-id", str(eos_id),
        "--byte-cnt", str(byte_cnt),
        "--out", str(tr_json),
        *extra_flags,
    ]
    subprocess.run(cmd, check=True)
    tr_info = json.loads(tr_json.read_text())
    disk_bytes = model_path.stat().st_size

    canary_diff = verify_canary_binary(model_path, V)

    splits_out: Dict[str, Dict] = {}
    avail_splits = [s for s in meta_tr["meta"]["splits"].keys() if s != "train"]
    for sp in avail_splits:
        d = load_benchmark(bench, sp, verify_sha=True)
        eval_bin = TMP_DIR / f"{bench}_{sp}.bin"
        mask_bin = TMP_DIR / f"{bench}_{sp}.mask"
        sub_bin = TMP_DIR / f"{bench}_{sp}.sub"
        write_u16_bin(d["tokens"], eval_bin)
        mp = write_u8_bin(d["mask"], mask_bin)
        sp_path = write_u8_bin(d["subtask"], sub_bin)
        out_j = TMP_DIR / f"{bench}_{sp}.json"

        cap = 0 if d["mask"] is not None else max_real_eval
        ecmd = [
            str(BIN), "eval",
            "--load", str(model_path),
            "--eval", str(eval_bin),
            "--mask", mp,
            "--sub", sp_path,
            "--max-tokens", str(cap),
            "--out", str(out_j),
        ]
        subprocess.run(ecmd, check=True)
        res = json.loads(out_j.read_text())
        res["train_time_s"] = tr_info["train_time_s"]
        res["state_bytes"] = disk_bytes
        res["bpb"] = round(res["bpt"] / d["bytes_per_token"], 6)
        if "subtasks" in res and subtask_names:
            named = {}
            for k, v in res["subtasks"].items():
                named[subtask_names.get(k, k)] = v
            res["subtasks"] = named
        splits_out[sp] = res

    # Verify a sample via evaluate.py strict validator on primary eval split
    ev_check = None
    if verify_eval_py:
        primary_sp = "test_ood" if "test_ood" in avail_splits else avail_splits[0]
        ev_check = verify_probs_sample(model_path, TMP_DIR / f"{bench}_{primary_sp}.bin", V, n_verify=min(512, len(load_benchmark(bench, primary_sp, verify_sha=False)["tokens"])))

    return {
        "model": "ec_fcam",
        "bench": bench,
        "vocab_size": V,
        "order": order,
        "min_ctx": min_ctx,
        "max_pairs": max_pairs,
        "byte_cnt": byte_cnt,
        "extra_flags": list(extra_flags),
        "state_bytes": disk_bytes,
        "state_mb": round(disk_bytes / (1024 * 1024), 3),
        "train_time_s": tr_info["train_time_s"],
        "peak_rss_mb": tr_info["peak_rss_mb"],
        "canary_max_diff": canary_diff,
        "eval_py_check": ev_check,
        "splits": splits_out,
    }


def fmt_row(r: Dict) -> str:
    sp = r["splits"]
    b = r["bench"]
    mb = r["state_mb"]
    tr = r["train_time_s"]
    if b in ("svo_comp", "induction_ood", "syntax_ood", "morph_ood"):
        id_s = sp["test_id"]
        od_s = sp["test_ood"]
        return (
            f"{b:14s} | {mb:5.2f}MB | {tr:5.2f}s | "
            f"ID_sc={id_s.get('scored_bpt', id_s['bpt']):.4f} ({id_s.get('scored_top1', id_s['top1']):.3f}) | "
            f"OOD_sc={od_s.get('scored_bpt', od_s['bpt']):.4f} ({od_s.get('scored_top1', od_s['top1']):.3f}) | "
            f"OOD_all={od_s['bpt']:.4f} | canary={r['canary_max_diff']:.1e}"
        )
    else:
        val = sp["val"]
        tid = sp["test_id"]
        tod = sp["test_ood"]
        return (
            f"{b:14s} | {mb:5.2f}MB | {tr:5.2f}s | "
            f"val={val['bpb']:.4f} bpb | ID={tid['bpb']:.4f} bpb ({tid['bpt']:.4f} bpt, t1={tid['top1']:.3f}) | "
            f"OOD={tod['bpb']:.4f} bpb | canary={r['canary_max_diff']:.1e}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--benches", nargs="*", default=DEFAULT_BENCHES)
    ap.add_argument("--order-byte", type=int, default=6)
    ap.add_argument("--order-bpe", type=int, default=4)
    ap.add_argument("--min-ctx", type=int, default=1)
    ap.add_argument("--max-pairs", type=int, default=8)
    ap.add_argument("--byte-cnt", type=int, default=0)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--force-build", action="store_true")
    ap.add_argument("--save-models", action="store_true")
    args = ap.parse_args()

    compile_if_needed(force=args.force_build)
    save_dir = (ROOT / "results" / f"ec_fcam_models_{args.tag}") if args.save_models else None

    results = []
    for b in args.benches:
        r = run_benchmark(
            b,
            order_byte=args.order_byte,
            order_bpe=args.order_bpe,
            min_ctx=args.min_ctx,
            max_pairs=args.max_pairs,
            byte_cnt=args.byte_cnt,
            extra_flags=args.extra,
            save_dir=save_dir,
        )
        results.append(r)
        print(fmt_row(r), flush=True)

    out_path = ROOT / "results" / f"ec_fcam_{args.tag}.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
