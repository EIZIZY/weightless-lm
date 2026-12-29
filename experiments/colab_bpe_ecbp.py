#!/usr/bin/env python3
import subprocess, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "colab_wt103"
BIN_BPAC = str(ROOT / "src" / "ec_bpac" / "ec_bpac")
TMP = Path("/tmp/wt103_bpe_eval"); TMP.mkdir(exist_ok=True)
META = json.loads((DATA / "meta.json").read_text())
BPE_V = META["bpe_vocab_size"]
ev_bpe = [("val","bpe_val",META["splits"]["bpe_val"]["bytes_per_token"]),
          ("test_id","bpe_test_id",META["splits"]["bpe_test_id"]["bytes_per_token"]),
          ("ood_ts","bpe_ood_ts",META["splits"]["bpe_ood_ts"]["bytes_per_token"]),
          ("ood_sh","bpe_ood_sh",META["splits"]["bpe_ood_sh"]["bytes_per_token"])]

out_p = ROOT / "results" / "colab_wt103_50m_bpe_ec_bpac.json"
res = []
for tag, mb in [("wt103_50m_bpe_25mb_w4k", 25_000_000), ("wt103_50m_bpe_80mb_w4k", 80_000_000)]:
    print(f"START {tag}...", flush=True)
    mdl = TMP / f"{tag}.ecbp"; tr_j = TMP / f"{tag}_tr.json"
    p = subprocess.run([BIN_BPAC, "train", "--train", str(DATA/"bpe_train_50m.bin"), "--save", str(mdl),
                        "--vocab", str(BPE_V), "--order", "4", "--min-ctx", "2", "--byte-cnt", "1",
                        "--max-state-bytes", str(mb), "--ind-window", "4096",
                        "--reset-eos", "0", "--eos-id", "-1", "--out", str(tr_j), "--no-pair-tok"],
                       capture_output=True, text=True, check=True)
    ti = json.loads(tr_j.read_text()); db = mdl.stat().st_size
    splits = {}
    for sp_name, bin_name, bpt_b in ev_bpe:
        oj = TMP / f"{tag}_{sp_name}.json"
        subprocess.run([BIN_BPAC, "eval", "--load", str(mdl), "--eval", str(DATA/f"{bin_name}.bin"), "--out", str(oj)], check=True)
        r = json.loads(oj.read_text()); r["bpb"] = round(r["bpt"] / bpt_b, 6); splits[sp_name] = r
    mdl.unlink(missing_ok=True)
    row = {"tag": tag, "model": "ec_bpac_v4", "train": "bpe_train_50m", "V": BPE_V, "order": 4,
           "max_state_bytes": mb, "state_bytes": db, "state_mb": round(db/1048576, 3),
           "evicted_nodes": ti["evicted_nodes"], "train_time_s": ti["train_time_s"],
           "peak_rss_mb": ti["peak_rss_mb"], "splits": splits}
    res.append(row); out_p.write_text(json.dumps(res, indent=2))
    print(f"DONE [{tag}] {row['state_mb']:.2f}MB (ev={row['evicted_nodes']}) tr={row['train_time_s']:.1f}s "
          f"val={splits['val']['bpb']:.4f} ID={splits['test_id']['bpb']:.4f} "
          f"OOD_ts={splits['ood_ts']['bpb']:.4f} OOD_sh={splits['ood_sh']['bpb']:.4f} "
          f"t/s={splits['test_id']['tok_per_s']:.0f} rss={row['peak_rss_mb']:.0f}MB", flush=True)
print("BPE DONE!", flush=True)
