#!/usr/bin/env python3
"""Unit tests verifying that benchmarks/evaluate.py catches every cheat/bug mode."""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from benchmarks.evaluate import (
    load_benchmark,
    score_predictions_streaming,
    validate_prob_batch,
    verify_causality_canary,
)


def assert_raises(exc_type, fn, label):
    try:
        fn()
    except exc_type:
        print(f"  PASS (caught {exc_type.__name__}): {label}")
        return
    raise AssertionError(f"FAIL: {label} did not raise {exc_type.__name__}!")


def main():
    V = 10
    toks = np.array([0, 1, 2, 3, 4, 5], dtype=np.uint16)

    # 1. Valid uniform distribution -> exact log2(V) BPT
    unif = np.full((5, V), 1.0 / V, dtype=np.float64)
    st = score_predictions_streaming(toks, V, [(1, unif)])
    assert abs(st["bpt"] - np.log2(V)) < 1e-5, st
    assert abs(st["ppl"] - V) < 1e-3, st
    print(f"  PASS: uniform BPT={st['bpt']:.4f} PPL={st['ppl']:.2f}")

    # 2. Zero probability must raise
    bad_zero = unif.copy()
    bad_zero[0, 0] = 0.0
    bad_zero[0, 1] += 1.0 / V
    assert_raises(ValueError, lambda: validate_prob_batch(bad_zero, V), "zero probability")

    # 3. NaN / Inf must raise
    bad_nan = unif.copy()
    bad_nan[2, 3] = np.nan
    assert_raises(ValueError, lambda: validate_prob_batch(bad_nan, V), "NaN probability")
    bad_inf = unif.copy()
    bad_inf[2, 3] = np.inf
    assert_raises(ValueError, lambda: validate_prob_batch(bad_inf, V), "Inf probability")

    # 4. Unnormalized probabilities must raise
    bad_sum = unif.copy() * 1.01
    assert_raises(ValueError, lambda: validate_prob_batch(bad_sum, V), "sum != 1")

    # 5. Incomplete coverage must raise
    assert_raises(ValueError, lambda: score_predictions_streaming(toks, V, [(1, unif[:3])]), "incomplete eval")

    # 6. Causality canary: causal model passes, peeking model fails!
    def causal_model(seq):
        out = np.full((len(seq), V), 1.0 / V)
        for i in range(len(seq)):
            out[i, int(seq[i])] += 0.1
            out[i] /= out[i].sum()
        return out

    assert verify_causality_canary(causal_model, V, length=24, probe_pos=12)
    print("  PASS: causal model passes canary")

    def leaking_model(seq):
        out = np.full((len(seq), V), 1.0 / V)
        for i in range(len(seq)):
            # Peeks at future token seq[i+1]!
            nxt = int(seq[min(i + 1, len(seq) - 1)])
            out[i, nxt] += 0.1
            out[i] /= out[i].sum()
        return out

    assert_raises(AssertionError, lambda: verify_causality_canary(leaking_model, V, length=24, probe_pos=12), "future-peeking model")

    # 7. Real benchmark masked scoring sanity check
    b = load_benchmark("svo_comp", "test_ood")
    assert b["mask"] is not None and b["mask"].sum() == 9000
    print(f"  PASS: svo_comp/test_ood SHA verified, scored={int(b['mask'].sum())}")
    print("ALL EVALUATOR ANTI-CHEAT TESTS PASSED!")


if __name__ == "__main__":
    main()
