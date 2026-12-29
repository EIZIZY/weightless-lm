#!/usr/bin/env python3
import subprocess, json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "colab_wt103"
BIN_BPAC = str(ROOT / "src" / "ec_bpac" / "ec_bpac")
BIN_FCAM = str(ROOT / "src" / "ec_fcam" / "ec_fcam")
BIN_STAT = str(ROOT / "baselines" / "stat_baselines")
TMP = Path("/tmp/wt103_eval"); TMP.mkdir(exist_ok=True)
META = json.loads((DATA / "meta.json").read_text())
BPE_V = META["bpe_vocab_size"]

ev_byte = [("val","byte_val",1.0),("test_id","byte_test_id",1.0),("ood_ts","byte_ood_ts",1.0),("ood_sh","byte_ood_sh",1.0),("ood_al","byte_ood_al",1.0)]
ev_bpe  = [("val","bpe_val",META["splits"]["bpe_val"]["bytes_per_token"]),
           ("test_id","bpe_test_id",META["splits"]["bpe_test_id"]["bytes_per_token"]),
           ("ood_ts","bpe_ood_ts",META["splits"]["bpe_ood_ts"]["bytes_per_token"]),
           ("ood_sh","bpe_ood_sh",META["splits"]["bpe_ood_sh"]["bytes_per_token"])]

def run_ecbp(tag, train_name, V, order, min_ctx, max_bytes, ind_w, eval_pairs, extra=()):
    print(f"START {tag} ({train_name}, max={max_bytes/1e6:.1f}MB)...", flush=True)
    mdl = TMP / f"{tag}.ecbp"
    tr_j = TMP / f"{tag}_tr.json"
    cmd = [BIN_BPAC, "train", "--train", str(DATA/f"{train_name}.bin"), "--save", str(mdl),
           "--vocab", str(V), "--order", str(order), "--min-ctx", str(min_ctx), "--byte-cnt", "1",
           "--max-state-bytes", str(max_bytes), "--ind-window", str(ind_w),
           "--reset-eos", "0", "--eos-id", "-1", "--out", str(tr_j), *extra]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    tr_info = json.loads(tr_j.read_text())
    disk_b = mdl.stat().st_size
    splits = {}
    for sp_name, bin_name, bpt_b in eval_pairs:
        oj = TMP / f"{tag}_{sp_name}.json"
        subprocess.run([BIN_BPAC, "eval", "--load", str(mdl), "--eval", str(DATA/f"{bin_name}.bin"),
                        "--max-tokens", "0", "--out", str(oj)], check=True)
        r = json.loads(oj.read_text())
        r["bpb"] = round(r["bpt"] / bpt_b, 6)
        r["nll_bits_total"] = round(r["bpt"] * r["num_tokens"], 2)
        splits[sp_name] = r
    tid = splits["test_id"]
    bpb_tid = eval_pairs[1][2]
    adj_bpb = (disk_b * 8 + tid["nll_bits_total"]) / (tid["num_tokens"] * bpb_tid)
    # Remove large checkpoint after measuring exact bytes to keep disk super clean
    mdl.unlink(missing_ok=True)
    res = {
        "tag": tag, "model": "ec_bpac_v4", "train": train_name, "V": V, "order": order,
        "min_ctx": min_ctx, "max_state_bytes": max_bytes, "ind_window": ind_w,
        "state_bytes": disk_b, "state_mb": round(disk_b/1048576, 3),
        "evicted_nodes": tr_info["evicted_nodes"], "train_time_s": tr_info["train_time_s"],
        "peak_rss_mb": tr_info["peak_rss_mb"], "adj_bpb_test_id": round(adj_bpb, 4),
        "train_log": p.stderr.strip(), "splits": splits,
    }
    print(f"DONE [{tag}] {res['state_mb']:.2f}MB (ev={res['evicted_nodes']}) tr={res['train_time_s']:.1f}s "
          f"val={splits['val']['bpb']:.4f} ID={splits['test_id']['bpb']:.4f} "
          f"OOD_ts={splits['ood_ts']['bpb']:.4f} OOD_sh={splits['ood_sh']['bpb']:.4f} "
          f"t/s={splits['test_id']['tok_per_s']:.0f} rss={res['peak_rss_mb']:.0f}MB", flush=True)
    return res

out_p = ROOT / "results" / "colab_wt103_scale_ec_bpac.json"
results = json.loads(out_p.read_text()) if out_p.exists() else []
done = {r["tag"] for r in results}

jobs = [
    ("wt103_10m_20mb_w4096",   "byte_train_10m", 256,   6, 1, 20_000_000, 4096, ev_byte, []),
    ("wt103_50m_20mb_w4096",   "byte_train_50m", 256,   6, 2, 20_000_000, 4096, ev_byte, []),
    ("wt103_50m_60mb_w4096",   "byte_train_50m", 256,   6, 2, 60_000_000, 4096, ev_byte, []),
    ("wt103_200m_50mb_w4096",  "byte_train_200m",256,   6, 2, 50_000_000, 4096, ev_byte, ["--no-pair-tok"]),
    ("wt103_50m_bpe_25mb_w4k", "bpe_train_50m",  BPE_V, 4, 2, 25_000_000, 4096, ev_bpe,  ["--no-pair-tok"]),
    ("wt103_50m_bpe_80mb_w4k", "bpe_train_50m",  BPE_V, 4, 2, 80_000_000, 4096, ev_bpe,  ["--no-pair-tok"]),
]
for j in jobs:
    if j[0] in done: continue
    results.append(run_ecbp(*j))
    out_p.write_text(json.dumps(results, indent=2))

# Also run EC-FCAM v7 on wt103_10m_byte & mkn_o4 on wt103_50m_bpe!
print("START stat mkn_o4 on wt103_50m_bpe...", flush=True)
ms = {"model": "mkn_o4", "train": "bpe_train_50m", "V": BPE_V, "order": 4, "splits": {}}
for sp_name, bin_name, bpt_b in ev_bpe:
    d = json.loads(subprocess.check_output([BIN_STAT, "mkn", str(DATA/"bpe_train_50m.bin"), str(DATA/f"{bin_name}.bin"),
                                            "-", "-", str(BPE_V), "4", "0", "-1"], text=True))
    d["bpb"] = round(d["bpt"] / bpt_b, 6)
    ms["splits"][sp_name] = d; ms["state_bytes"] = d["state_bytes"]; ms["train_time_s"] = d["train_time_s"]
(ROOT / "results" / "colab_wt103_50m_bpe_mkn_o4.json").write_text(json.dumps(ms, indent=2))
print(f"DONE mkn_o4 wt103_50m_bpe: est={ms['state_bytes']/1e6:.2f}MB val={ms['splits']['val']['bpb']:.4f} ID={ms['splits']['test_id']['bpb']:.4f} OOD_ts={ms['splits']['ood_ts']['bpb']:.4f}", flush=True)
print("ALL WEIGHTLESS SCALE JOBS COMPLETE!", flush=True)
