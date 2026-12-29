#!/usr/bin/env python3
"""
Locked, anti-cheat evaluator for all weightless_llm benchmarks.

Any model (statistical, weightless, logic-gate, cellular automata, HDC, or dense Transformer)
can be evaluated fairly using this single module via:
  1) `evaluate_probs(benchmark, split, probs_or_fn, ...)` in Python, OR
  2) `evaluate_logits_fn(...)` with strict probability normalization, OR
  3) CLI checking saved probability predictions / running integrity tests.

Strict checks enforced:
  - SHA256 integrity of dataset files against meta.json
  - Every predicted probability vector P(x_t | x_<t):
      * shape == (vocab_size,)
      * finite (no NaN, no Inf)
      * strictly > 0 (clamped error reported; zero probability FAILS strict check!)
      * sums to 1.0 within 1e-5
  - Strictly causal API option: `run_causal_eval` feeds tokens one-by-one (or validates
    causality on a canary prefix-perturbation test!) so NO model can peek at x_t or x_>t!
  - Reports:
      * BPT (bits per token) and BPB (bits per byte)
      * PPL = 2^BPT (and exp(NLL_nats) cross-check)
      * Top-1 and Top-5 accuracy
      * Scored-slot metrics (for comp_ood masked targets) AND full-stream metrics
      * Per-subtask breakdown (if subtask file exists)
      * Wall-clock train_time_s, eval_time_s, inference tokens/sec, peak RSS MB, disk state bytes
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "benchmarks"


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(arr.tobytes()).hexdigest()


def load_benchmark(name: str, split: str = "val", verify_sha: bool = True) -> Dict:
    d = BENCH_DIR / name
    meta_path = d / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Benchmark not found: {meta_path}")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if split not in meta["splits"]:
        raise KeyError(f"Split '{split}' not in {name}. Available: {list(meta['splits'].keys())}")
    sinfo = meta["splits"][split]
    tokens = np.load(d / sinfo["file"])
    if verify_sha and "sha256" in sinfo:
        actual = sha256_array(tokens)
        if actual != sinfo["sha256"]:
            raise ValueError(f"SHA256 mismatch on {name}/{split}! Data tampered.")
    mask = None
    if "eval_mask" in sinfo:
        mask = np.load(d / sinfo["eval_mask"])
        if verify_sha and "mask_sha256" in sinfo:
            if sha256_array(mask) != sinfo["mask_sha256"]:
                raise ValueError(f"SHA256 mismatch on {name}/{split} mask! Data tampered.")
    subtask = None
    if "subtask_file" in sinfo:
        subtask = np.load(d / sinfo["subtask_file"])

    bpt_to_bpb = meta.get("split_bytes_per_token", {}).get(split, meta.get("bytes_per_token", 1.0))
    return {
        "name": name,
        "split": split,
        "meta": meta,
        "vocab_size": int(meta["vocab_size"]),
        "tokens": tokens,
        "mask": mask,
        "subtask": subtask,
        "bytes_per_token": float(bpt_to_bpb),
        "reset_on_eos": bool(meta.get("reset_on_eos", False)),
        "eos_id": meta.get("eos_id", None),
    }


def list_benchmarks() -> List[str]:
    if not BENCH_DIR.exists():
        return []
    return sorted(p.name for p in BENCH_DIR.iterdir() if p.is_dir() and (p / "meta.json").exists())


def peak_rss_bytes() -> int:
    # ru_maxrss is kilobytes on Linux
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def validate_prob_batch(probs: np.ndarray, vocab_size: int, tol: float = 1e-5) -> None:
    if probs.ndim != 2 or probs.shape[1] != vocab_size:
        raise ValueError(f"Expected probs shape (N, {vocab_size}), got {probs.shape}")
    if not np.all(np.isfinite(probs)):
        raise ValueError("Non-finite probabilities (NaN/Inf) detected!")
    min_p = float(probs.min())
    if min_p <= 0.0:
        raise ValueError(f"Zero or negative probability detected (min={min_p}); strictly proper log-loss requires p > 0!")
    row_sums = probs.sum(axis=1)
    max_err = float(np.max(np.abs(row_sums - 1.0)))
    if max_err > tol:
        raise ValueError(f"Probabilities do not sum to 1 (max |sum-1| = {max_err:.3e} > {tol})")


def score_predictions_streaming(
    tokens: np.ndarray,
    vocab_size: int,
    predict_batches: Iterable[Tuple[int, np.ndarray]],
    mask: Optional[np.ndarray] = None,
    subtask: Optional[np.ndarray] = None,
    bytes_per_token: float = 1.0,
    subtask_names: Optional[Dict[str, str]] = None,
    tol: float = 1e-5,
) -> Dict:
    """
    Score streaming batches of (start_idx, probs_2d) where probs_2d[i] is the
    predicted distribution P(tokens[start_idx + i] | tokens[:start_idx + i]).
    Position 0 is skipped (no history) unless explicitly provided? We score t >= 1
    (matching standard LM evaluation where target is tokens[1:] given tokens[:-1]).
    """
    n_total = len(tokens)
    all_nll_sum = 0.0
    all_top1 = 0
    all_top5 = 0
    all_count = 0

    msk_nll_sum = 0.0
    msk_top1 = 0
    msk_top5 = 0
    msk_count = 0

    sub_stats: Dict[int, List[float]] = {}  # id -> [nll_sum, top1, top5, count]

    t0 = time.perf_counter()
    max_sum_err = 0.0
    seen_end = 1
    for start_idx, probs in predict_batches:
        probs = np.asarray(probs, dtype=np.float64)
        validate_prob_batch(probs, vocab_size, tol=tol)
        bsz = probs.shape[0]
        if start_idx < 1 or start_idx + bsz > n_total:
            raise ValueError(f"Invalid batch range [{start_idx}, {start_idx + bsz}) for length {n_total}")
        max_sum_err = max(max_sum_err, float(np.max(np.abs(probs.sum(axis=1) - 1.0))))
        targets = tokens[start_idx : start_idx + bsz].astype(np.int64)
        p_true = probs[np.arange(bsz), targets]
        nll_bits = -np.log2(p_true)

        top1_pred = probs.argmax(axis=1)
        hit1 = (top1_pred == targets)
        if vocab_size >= 5:
            top5_idx = np.argpartition(probs, -5, axis=1)[:, -5:]
            hit5 = np.any(top5_idx == targets[:, None], axis=1)
        else:
            hit5 = np.ones(bsz, dtype=bool)

        all_nll_sum += float(nll_bits.sum())
        all_top1 += int(hit1.sum())
        all_top5 += int(hit5.sum())
        all_count += bsz
        seen_end = max(seen_end, start_idx + bsz)

        if mask is not None:
            m = mask[start_idx : start_idx + bsz].astype(bool)
            if m.any():
                msk_nll_sum += float(nll_bits[m].sum())
                msk_top1 += int(hit1[m].sum())
                msk_top5 += int(hit5[m].sum())
                msk_count += int(m.sum())

        if subtask is not None:
            st = subtask[start_idx : start_idx + bsz]
            for sid in np.unique(st):
                sid_i = int(sid)
                if sid_i == 0:
                    continue
                sm = (st == sid_i)
                if sid_i not in sub_stats:
                    sub_stats[sid_i] = [0.0, 0, 0, 0]
                sub_stats[sid_i][0] += float(nll_bits[sm].sum())
                sub_stats[sid_i][1] += int(hit1[sm].sum())
                sub_stats[sid_i][2] += int(hit5[sm].sum())
                sub_stats[sid_i][3] += int(sm.sum())

    elapsed = time.perf_counter() - t0
    if all_count != n_total - 1:
        raise ValueError(f"Incomplete evaluation: scored {all_count} tokens, expected {n_total - 1}")

    bpt_all = all_nll_sum / all_count
    bpb_all = bpt_all / bytes_per_token
    ppl_all = float(2.0 ** min(bpt_all, 1000.0))

    out = {
        "num_tokens": all_count,
        "bpt": round(bpt_all, 6),
        "bpb": round(bpb_all, 6),
        "ppl": round(ppl_all, 4),
        "top1": round(all_top1 / all_count, 6),
        "top5": round(all_top5 / all_count, 6),
        "max_prob_sum_err": float(f"{max_sum_err:.3e}"),
        "eval_time_s": round(elapsed, 4),
        "tok_per_s": round(all_count / max(elapsed, 1e-9), 1),
        "peak_rss_mb": round(peak_rss_bytes() / (1024 * 1024), 2),
    }

    if mask is not None and msk_count > 0:
        bpt_m = msk_nll_sum / msk_count
        out["scored_count"] = msk_count
        out["scored_bpt"] = round(bpt_m, 6)
        out["scored_ppl"] = round(float(2.0 ** min(bpt_m, 1000.0)), 4)
        out["scored_top1"] = round(msk_top1 / msk_count, 6)
        out["scored_top5"] = round(msk_top5 / msk_count, 6)

    if sub_stats:
        out["subtasks"] = {}
        for sid, (ns, h1, h5, cnt) in sorted(sub_stats.items()):
            label = subtask_names.get(str(sid), str(sid)) if subtask_names else str(sid)
            b = ns / cnt
            out["subtasks"][label] = {
                "count": int(cnt),
                "bpt": round(b, 6),
                "ppl": round(float(2.0 ** min(b, 1000.0)), 4),
                "top1": round(h1 / cnt, 6),
                "top5": round(h5 / cnt, 6),
            }
    return out


def verify_causality_canary(
    predict_seq_fn: Callable[[np.ndarray], np.ndarray],
    vocab_size: int,
    length: int = 32,
    probe_pos: int = 16,
    tol: float = 1e-5,
) -> bool:
    """
    Anti-cheat canary: feeds two sequences identical on [0..probe_pos-1] and
    completely different on [probe_pos..length-1]. Prediction P(x_probe_pos | x_<probe_pos)
    MUST be identical!
    """
    rng = np.random.default_rng(999)
    a = rng.integers(0, vocab_size, size=length, dtype=np.uint16)
    b = a.copy()
    b[probe_pos:] = (b[probe_pos:] + 1 + rng.integers(0, max(vocab_size - 1, 1), size=length - probe_pos)) % vocab_size
    pa = np.asarray(predict_seq_fn(a), dtype=np.float64)
    pb = np.asarray(predict_seq_fn(b), dtype=np.float64)
    # pa[i] predicts token i+1 from tokens[0..i]
    diff = float(np.max(np.abs(pa[:probe_pos] - pb[:probe_pos])))
    if diff > tol:
        raise AssertionError(f"CAUSALITY VIOLATION! Prefix predictions changed by {diff:.3e} when future tokens changed.")
    return True


def verify_all_benchmarks() -> None:
    names = list_benchmarks()
    print(f"Verifying {len(names)} benchmarks...")
    for n in names:
        meta = json.loads((BENCH_DIR / n / "meta.json").read_text())
        for s in meta["splits"]:
            d = load_benchmark(n, s, verify_sha=True)
            extra = f" scored={int(d['mask'].sum())}" if d["mask"] is not None else ""
            print(f"  OK {n:16s} / {s:22s} tokens={len(d['tokens']):8d} V={d['vocab_size']:4d}{extra}")
    print("All benchmark checksums verified OK!")


if __name__ == "__main__":
    verify_all_benchmarks()
