#!/usr/bin/env python3
"""Print clean Markdown summary tables from results/baselines.json (or stat_baselines.json)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def fmt(v, nd=4):
    if v is None:
        return "-"
    return f"{v:.{nd}f}"


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / "results" / "baselines.json")
    if not path.exists():
        path = ROOT / "results" / "stat_baselines.json"
    data = json.loads(path.read_text())

    by_bench = {}
    for r in data:
        by_bench.setdefault(r["bench"], []).append(r)

    real_benches = ["wt2_mini_byte", "wt2_full_byte", "ts_byte", "wt2_mini_bpe", "wt2_full_bpe", "ts_bpe"]
    comp_benches = ["svo_comp", "induction_ood", "syntax_ood", "morph_ood"]

    print("### Real-Text Language Modeling (Byte & BPE-2048)")
    print("| Benchmark | Model | State (MB) | Train (s) | Val BPT | Val BPB | Val PPL | ID Test BPT | OOD Test BPT | OOD BPB | Top-1 (ID) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for b in real_benches:
        for r in by_bench.get(b, []):
            sp = r["splits"]
            va = sp.get("val", {})
            ti = sp.get("test_id", {})
            to = sp.get("test_ood", {})
            st_b = r.get("state_bytes", r.get("state_bytes_fp32", 0))
            st_str = f"{st_b/1e6:.2f}"
            if "state_bytes_bf16" in r:
                st_str += f" ({r['state_bytes_bf16']/1e6:.2f} bf16)"
            print(
                f"| `{b}` | `{r['model']}` | {st_str} | {fmt(r.get('train_time_s'), 2)} "
                f"| {fmt(va.get('bpt'))} | {fmt(va.get('bpb'))} | {fmt(va.get('ppl'), 2)} "
                f"| {fmt(ti.get('bpt'))} | {fmt(to.get('bpt'))} | {fmt(to.get('bpb'))} | {fmt(ti.get('top1'))} |"
            )

    print("\n### Compositional Generalization & OOD Suite (`comp_ood`)")
    print("| Benchmark | Model | State (MB) | Train (s) | ID BPT | OOD BPT | ID Scored BPT | OOD Scored BPT | ID Scored Top-1 | OOD Scored Top-1 | Gap (OOD-ID scBPT) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for b in comp_benches:
        for r in by_bench.get(b, []):
            sp = r["splits"]
            ti = sp.get("test_id", {})
            to = sp.get("test_ood", {})
            st_b = r.get("state_bytes", r.get("state_bytes_fp32", 0))
            st_str = f"{st_b/1e6:.2f}"
            gap = (to["scored_bpt"] - ti["scored_bpt"]) if ("scored_bpt" in ti and "scored_bpt" in to) else None
            print(
                f"| `{b}` | `{r['model']}` | {st_str} | {fmt(r.get('train_time_s'), 2)} "
                f"| {fmt(ti.get('bpt'))} | {fmt(to.get('bpt'))} "
                f"| {fmt(ti.get('scored_bpt'))} | {fmt(to.get('scored_bpt'))} "
                f"| {fmt(ti.get('scored_top1'))} | {fmt(to.get('scored_top1'))} | {fmt(gap)} |"
            )

    print("\n### Per-Subtask Breakdown on `syntax_ood` & `morph_ood` (test_ood)")
    print("| Benchmark | Model | Subtask | Count | BPT | PPL | Top-1 | Top-5 |")
    print("|---|---|---|---:|---:|---:|---:|---:|")
    for b in ["svo_comp", "syntax_ood", "morph_ood"]:
        for r in by_bench.get(b, []):
            to = r["splits"].get("test_ood", {})
            for sk, sv in sorted(to.get("subtasks", {}).items()):
                print(
                    f"| `{b}` | `{r['model']}` | `{sk}` | {sv['count']} "
                    f"| {fmt(sv['bpt'])} | {fmt(sv['ppl'], 2)} | {fmt(sv['top1'])} | {fmt(sv['top5'])} |"
                )


if __name__ == "__main__":
    main()
