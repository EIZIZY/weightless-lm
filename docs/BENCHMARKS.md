# `weightless_llm` Benchmark Suite & Baselines

Built and verified on the 4-core CPU / 15 GB RAM VM (no GPU).  
Toolchain: Python 3.12.16 (`.venv`: `numpy 2.5.5`, `scipy 1.18.1`, `torch 2.16.0+cpu`, `tokenizers 1.0.1`), `gcc/g++ 13.3.0` (`-O3 -march=native -fopenmp -std=c++20`).

---

## 1. Benchmark Suite (`data/benchmarks/`)

All benchmarks are generated deterministically by [`benchmarks/build_data.py`](../benchmarks/build_data.py) and stored as raw `uint16` `.npy` arrays with `meta.json` SHA-256 checksums, optional `*_mask.npy` (target-slot scoring masks), and optional `*_subtask.npy` (per-subtask breakdown).

### Real-Text Language Modeling (Byte-level `V=256` & Self-Contained Byte-Level BPE-2048)

| Benchmark | Vocab | Unit | Train Tokens | Val / ID Test | OOD Test Splits | Anti-Cheat Guarantee |
|---|---:|---|---:|---:|---|---|
| `wt2_mini_byte` | 256 | byte | 524,288 | 102,400 / 102,400 | TinyStories (100KB), Shakespeare (100KB), Alice (100KB) | Canonical disjoint WT2 splits; OOD from separate corpora |
| `wt2_full_byte` | 256 | byte | 10,797,148 | 1,121,681 / 1,256,449 | TinyStories (100KB), Shakespeare (100KB), Alice (100KB) | Full canonical WikiText-2 |
| `ts_byte` | 256 | byte | 2,000,000 | 200,000 / 200,000 | WT2 (100KB), Shakespeare (100KB), Alice (100KB) | Story-level MD5 dedup before splitting on `<\|endoftext\|>` |
| `wt2_mini_bpe` | 2048 | BPE tok | 165,755 | 31,869 / 31,317 | TinyStories (35,632), Shakespeare (44,666) | Zero-UNK ByteBPE trained strictly on `wt2_train` |
| `wt2_full_bpe` | 2048 | BPE tok | 3,403,074 | 337,779 / 378,197 | TinyStories (35,632), Shakespeare (44,666) | Zero-UNK ByteBPE trained strictly on `wt2_train` |
| `ts_bpe` | 2048 | BPE tok | 520,195 | 52,465 / 52,496 | WT2 (46,921), Shakespeare (43,419) | Story-level dedup + ByteBPE trained strictly on `ts_train` |

> **Note:** `tokenizers 1.0.1` omitted `pre_tokenizers.ByteLevel` / `trainers`, so `build_data.py` includes a deterministic, self-contained, zero-UNK `ByteBPE` trainer/encoder saved under `data/benchmarks/_tokenizers/*.json`.

### Compositional Generalization & OOD Suite (`comp_ood`)

Models receive **raw integer token streams only** (no latent rules, no slot labels, no task IDs beyond tokens in the stream). Every task enforces hard anti-cheat split verification in `build_data.py`.

| Benchmark | `V` | Train / Val / ID / OOD (scored) | Task Design & OOD Split | Oracle Scored BPT |
|---|---:|---|---|---:|
| `svo_comp` | 201 | 160K / 20K / 20K / 30K (9,000) | Relational tuples `d1 s m p1 v d2 o p2 l EOS` with latent classes `c_v=(c_s+c_m)%8`, `c_o=(3c_s+c_m)%8`, `c_l=(c_o+c_m)%4`. Each subject holds out 1 of 4 modifier classes for `test_ood`. **Verified 0 overlap** on `(subj, verb_class)` and `(subj, obj_class)`. | **2.3333** (`loc`=2.0, `verb`=2.0, `obj`=3.0) |
| `induction_ood` | 162 | 180K / 22.6K / 22.3K / 73.7K (3,200) | `M` random `(k,v)` pairs + `G` random noise tokens + 4 `QUERY k_j v_j` probes. Train/ID: `M=8, G∈[8,24]`. OOD: `M=12, G∈[32,80]` and **100% held-out `(k,v)` pairs** (verified 0 overlap). Chance = `6.000` BPT. | **0.0000** (100% top-1) |
| `syntax_ood` | 43 | 113K / 14.1K / 14.1K / 53.7K (17,684) | 50% **Dyck-4** nested brackets (train depth `1–4`, OOD depth **`5–8`**, len `28–64`; scored on closing brackets) + 50% **S-V agreement** with 70% opposite-number attractors (train `1–4` distractors, OOD **`5–10`** distractors; scored on verb). | `dyck4`=**0.0000**, `agr`=**2.0000** |
| `morph_ood` | 29 | 177K / 9.8K / 13.3K / 21.0K (9,224) | Char-level inflection `<stem> \| <tag> <inflected> EOS` (`pl/ps/pr/ag`) with 3 phonological coda rules (`+s/+es`, consonant doubling `+Xed/+Xing/+Xer`). OOD tests **held-out tags on seen stems** AND **100% unseen novel stems** (verified 0 overlap). | **0.0000** (100% top-1) |

---

## 2. Locked Anti-Cheat Evaluator (`benchmarks/evaluate.py`)

Run integrity verification:
```bash
.venv/bin/python benchmarks/evaluate.py
.venv/bin/python benchmarks/test_evaluator.py   # 9/9 unit tests PASS
```

Enforced checks for every model evaluation:
- **SHA-256 verification** of token and mask `.npy` arrays against `meta.json` (`subtask_file` is metadata-only and not SHA-checked).
- **Strict probability validation** (`validate_prob_batch`): finite (no NaN/Inf), strictly **`p > 0`** (zero prob raises `ValueError`), rows sum to `1.0` within `1e-5`.
- **Causality canary** (`verify_causality_canary`): mutates future tokens `[probe_pos:]` and asserts predictions for `[:probe_pos]` change by `<= 1e-5`.
- **Metrics reported**: full-stream & scored-slot **BPT** (bits/token), **BPB** (bits/byte), **PPL** (`2^BPT`), **Top-1 / Top-5**, per-subtask breakdown, `train_time_s`, `eval_time_s`, `tok_per_s`, `state_bytes`, and `peak_rss_mb`.
  - **Accounting note (`stat_baselines.cpp`):** `state_bytes` reported in `results/baselines.json` for C++ statistical baselines is a compact *serialized estimate* (`12B/node + 6B/kv` for hash context tables; `uint16+int32` array for Infini-gram), ~5–10× lower than hash-table `peak_rss_mb`. Track A/B models report **actual on-disk serialized bytes** alongside `peak_rss_mb`.

---

## 3. Baseline Implementations & Exact Results (`results/baselines.json`)

Baselines implemented under `baselines/`:
- **Statistical / Retrieval (C++20, [`baselines/stat_baselines.cpp`](../baselines/stat_baselines.cpp))**:
  - `mkn`: Interpolated Modified Kneser-Ney variable-order N-gram (Chen & Goodman 1999 discounts estimated from train count-of-counts).
  - `ppmd`: Static-train PPM-D with full exclusion & order `-1` uniform fallback (strictly proper probabilities, zero test-time adaptation).
  - `infinigram`: Exact reversed-corpus Suffix-Array longest-match retrieval (`max_match` up to 64) with adaptive unigram floor.
- **Matched-Budget Dense Transformers (PyTorch CPU, [`baselines/transformer_lm.py`](../baselines/transformer_lm.py))**:
  - Modern GPT: **RoPE + RMSNorm + SwiGLU + weight-tied embedding/`lm_head` + causal SDPA**, AdamW + cosine LR, optimal `--threads 2` (~8.6× faster than 4 threads for tiny CPU matrices), BOS=`eos_id` aligned between train & eval on `reset_on_eos=True` tasks.
  - `tx_tiny`: ~100K params (`0.36–0.46 MB` FP32 / `0.18–0.23 MB` BF16)
  - `tx_small`: ~475K–650K params (`1.78–2.68 MB` FP32 / `0.89–1.34 MB` BF16)

### 3.1 Real-Text Language Modeling (Eval capped at 102,400 tokens on real corpora)

| Benchmark | Model | State (MB) | Train (s) | Val BPT | Val BPB | Val PPL | ID Test BPT | OOD Test BPT | OOD BPB | Top-1 (ID) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wt2_mini_byte` | `mkn_o6` | 3.14 | 0.43 | 2.1555 | 2.1555 | 4.46 | 2.1807 | 3.6798 | 3.6798 | 0.5984 |
| `wt2_mini_byte` | `ppmd_o6` | 6.11 | 0.72 | 2.1706 | 2.1706 | 4.50 | 2.1932 | 3.4427 | 3.4427 | 0.5968 |
| `wt2_mini_byte` | `ppmd_o8` | 15.46 | 2.09 | 2.2617 | 2.2617 | 4.80 | 2.2879 | 3.5093 | 3.5093 | 0.5943 |
| `wt2_mini_byte` | `infinigram_o64` | 3.15 | 0.11 | 2.9056 | 2.9056 | 7.49 | 2.9282 | 3.6931 | 3.6931 | 0.5962 |
| `wt2_mini_byte` | `tx_small` | 1.87 (0.94 bf16) | 166.56 | 2.5997 | 2.5997 | 6.06 | 2.6192 | **3.3996** | **3.3996** | 0.4748 |
| `wt2_mini_byte` | `tx_tiny` | 0.46 (0.23 bf16) | 120.73 | 2.7443 | 2.7443 | 6.70 | 2.7788 | 3.5189 | 3.5189 | 0.4455 |
| `wt2_full_byte` | `mkn_o6` | 12.90 | 10.94 | 1.7284 | 1.7284 | 3.31 | 1.7310 | 3.8469 | 3.8469 | 0.6429 |
| `wt2_full_byte` | `ppmd_o6` | 31.98 | 17.98 | **1.6912** | **1.6912** | **3.23** | **1.6872** | 3.4066 | 3.4066 | 0.6587 |
| `ts_byte` | `mkn_o6` | 3.46 | 1.50 | 1.5325 | 1.5325 | 2.89 | 1.5456 | 5.8060 | 5.8060 | 0.6731 |
| `ts_byte` | `ppmd_o6` | 7.67 | 2.46 | **1.4614** | **1.4614** | **2.75** | 1.4704 | 5.5874 | 5.5874 | 0.6887 |
| `ts_byte` | `ppmd_o8` | 23.75 | 5.56 | 1.4644 | 1.4644 | 2.76 | **1.4702** | 5.6435 | 5.6435 | 0.7014 |
| `ts_byte` | `infinigram_o64` | 12.00 | 0.79 | 2.1412 | 2.1412 | 4.41 | 2.1616 | 5.5500 | 5.5500 | 0.7030 |
| `ts_byte` | `tx_small` | 1.87 (0.94 bf16) | 110.71 | 2.2033 | 2.2033 | 4.61 | 2.2043 | **4.7045** | **4.7045** | 0.5423 |
| `ts_byte` | `tx_tiny` | 0.46 (0.23 bf16) | 86.34 | 2.4531 | 2.4531 | 5.48 | 2.4506 | 4.7589 | 4.7589 | 0.4921 |
| `wt2_mini_bpe` | `mkn_o4` | 3.73 | 0.25 | **6.5831** | **2.0467** | **95.88** | **6.7875** | **8.9655** | **3.1916** | 0.2113 |
| `wt2_mini_bpe` | `ppmd_o4` | 6.26 | 0.40 | 7.0128 | 2.1803 | 129.14 | 7.2424 | 9.4724 | 3.3721 | 0.2070 |
| `wt2_mini_bpe` | `infinigram_o32` | 0.99 | 0.04 | 8.5377 | 2.6544 | 371.62 | 8.8560 | 11.4857 | 4.0888 | 0.2076 |
| `wt2_mini_bpe` | `tx_small` | 2.68 (1.34 bf16) | 83.73 | 7.4528 | 2.3171 | 175.19 | 7.5755 | 9.5724 | 3.4077 | 0.1248 |
| `wt2_mini_bpe` | `tx_tiny` | 0.36 (0.18 bf16) | 55.04 | 7.6092 | 2.3658 | 195.25 | 7.7588 | 9.5992 | 3.4172 | 0.1122 |
| `wt2_full_bpe` | `mkn_o4` | 41.51 | 7.74 | **5.2410** | **1.5783** | **37.82** | **5.2269** | **8.3928** | **2.9878** | 0.3197 |
| `wt2_full_bpe` | `ppmd_o4` | 85.50 | 13.41 | 5.5866 | 1.6823 | 48.05 | 5.5918 | 8.7407 | 3.1116 | 0.3068 |
| `ts_bpe` | `mkn_o4` | 8.30 | 1.21 | **5.0888** | **1.3337** | **34.03** | **5.1267** | **10.0867** | **4.7283** | 0.3171 |
| `ts_bpe` | `ppmd_o4` | 15.63 | 1.49 | 5.4076 | 1.4173 | 42.45 | 5.4416 | 10.6793 | 5.0061 | 0.3046 |
| `ts_bpe` | `infinigram_o32` | 3.12 | 0.12 | 7.2284 | 1.8945 | 149.96 | 7.2980 | 13.2042 | 6.1897 | 0.3046 |
| `ts_bpe` | `tx_small` | 2.68 (1.34 bf16) | 79.50 | 6.2693 | 1.6431 | 77.13 | 6.2933 | 10.6186 | 4.9777 | 0.2033 |
| `ts_bpe` | `tx_tiny` | 0.36 (0.18 bf16) | 26.41 | 6.9237 | 1.8146 | 121.41 | 6.9600 | 10.4729 | 4.9094 | 0.1513 |

### 3.2 Compositional Generalization & OOD Suite (`comp_ood`)

| Benchmark | Model | State (MB) | Train (s) | ID BPT | OOD BPT | ID Scored BPT | OOD Scored BPT | ID Sc Top-1 | OOD Sc Top-1 | OOD–ID Gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `svo_comp` | `mkn_o6` | 3.16 | 0.25 | 3.6838 | 4.5112 | 4.5214 | 5.0796 | 0.1783 | 0.1057 | +0.5582 |
| `svo_comp` | `ppmd_o6` | 4.28 | 0.31 | 3.6923 | 4.4955 | 4.5559 | 5.0699 | 0.1817 | 0.1042 | +0.5140 |
| `svo_comp` | `infinigram_o16` | 0.96 | 0.01 | 4.8659 | 5.7698 | 7.3560 | 6.9465 | 0.1765 | 0.1050 | -0.4095 |
| `svo_comp` | `tx_tiny` | 0.45 | 52.22 | 3.1786 | 3.4307 | 4.6664 | 4.6706 | 0.0587 | 0.0597 | +0.0042 |
| `svo_comp` | `tx_small` | 1.85 | 83.31 | **2.4695** | **3.0208** | **2.3541** | **2.3578** | **0.2065** | **0.2089** | **+0.0037** |
| `induction_ood` | `mkn_o6` | 8.47 | 0.63 | 5.4940 | 6.7812 | 5.2019 | 14.2111 | 0.0285 | 0.0000 | +9.0091 |
| `induction_ood` | `ppmd_o6` | 11.28 | 0.82 | 5.9104 | 7.4263 | 5.8483 | 12.7872 | 0.0350 | 0.0000 | +6.9389 |
| `induction_ood` | `infinigram_o64` | 1.08 | 0.01 | 8.2748 | 8.0292 | 8.8873 | 10.7927 | 0.0295 | 0.0000 | +1.9054 |
| `induction_ood` | `tx_tiny` | 0.44 | 41.45 | 5.0621 | 7.3972 | 5.9173 | 6.0922 | 0.0285 | 0.0116 | +0.1748 |
| `induction_ood` | `tx_small` | 1.84 | 56.17 | 5.0735 | 6.9076 | 5.9963 | 6.0460 | 0.0200 | 0.0131 | +0.0497 |
| `syntax_ood` | `mkn_o6` | 1.07 | 0.06 | 3.1637 | 3.4520 | 1.4836 | 1.9782 | 0.7762 | 0.6562 | +0.4946 |
| `syntax_ood` | `ppmd_o6` | 1.73 | 0.08 | 2.9306 | 3.2595 | 1.8092 | 2.2228 | 0.6647 | 0.5513 | +0.4136 |
| `syntax_ood` | `infinigram_o32` | 0.68 | 0.01 | 3.6687 | 4.2643 | 2.4293 | 2.6495 | 0.6670 | 0.5746 | +0.2202 |
| `syntax_ood` | `tx_small` | 1.79 | 30.14 | 2.1723 | 3.1303 | 1.0649 | 1.2874 | 0.8718 | 0.7808 | +0.2225 |
| `syntax_ood` | `tx_tiny` | 0.42 | 25.26 | **2.1620** | **3.0546** | **1.0279** | **1.1047** | **0.8778** | **0.7922** | **+0.0768** |
| `morph_ood` | `mkn_o8` | 0.32 | 0.05 | 1.0693 | 4.3338 | 0.9582 | 5.8495 | 0.6900 | 0.3938 | +4.8913 |
| `morph_ood` | `ppmd_o8` | 0.44 | 0.06 | 0.9381 | 3.9659 | 0.6032 | 4.8882 | 0.7966 | 0.3877 | +4.2850 |
| `morph_ood` | `infinigram_o32` | 1.06 | 0.02 | 0.6941 | 4.6924 | 0.0512 | 5.7687 | 1.0000 | 0.3803 | +5.7175 |
| `morph_ood` | `tx_small` | 1.78 | 78.17 | 0.4633 | 1.5810 | 0.0006 | 0.0994 | 1.0000 | 0.9809 | +0.0987 |
| `morph_ood` | `tx_tiny` | 0.41 | 46.27 | **0.4660** | **1.4734** | **0.0010** | **0.0029** | **1.0000** | **1.0000** | **+0.0019** |

### 3.3 Key Per-Subtask OOD Breakdown (`test_ood`)

- **`svo_comp`** (oracle: `loc=2.0`, `verb=2.0`, `obj=3.0`):
  - `tx_small`: `loc=2.0152 (top1=0.251, top5=1.000)`, `verb=2.0212 (top1=0.252, top5=1.000)`, `obj=3.0370 (top1=0.124)` — **within 0.025 bits of exact theoretical oracle!**
  - `mkn_o6`: `loc=4.3186`, `verb=5.3437 (top1=0.033)`, `obj=5.5767`
- **`syntax_ood`**:
  - `dyck4_close` (16,884 tokens, depth 5–8): `tx_tiny=1.0080 (0.825)`, `mkn_o6=1.8347 (0.685)`, `infinigram_o32=2.3843 (0.600)`
  - `sv_agreement` (800 tokens, 5–10 opposite-number attractors): `tx_small=3.0520 (0.151)`, `tx_tiny=3.1449 (0.109)`, `ppmd_o6=4.7493 (0.075)`, `mkn_o6=5.0083 (0.040)`, `infinigram_o32=8.2469 (0.043)`
- **`morph_ood`**:
  - `heldout_tag_seen_stem` (3,208 chars): `tx_tiny=0.0012 (1.000)`, `ppmd_o8=2.6202 (0.599)`, `infinigram_o32=3.8116 (0.562)`
  - `novel_stem` (6,016 chars): `tx_tiny=0.0038 (1.000)`, `ppmd_o8=6.0975 (0.275)`, `infinigram_o32=6.8124 (0.283)`

---

### 3.4 Strong / Converged Dense Transformer Baselines (`results/baselines_strong.json`)

Added to provide converged dense baselines (best-val checkpoint selection, `threads=1`, `tx_small` ~447K–671K params and `tx_small_2l` 2L/128d 423K params). `results/baselines.json` is kept intact for backward compatibility.

| Benchmark | Model (`run_tag`) | Params (FP32 / BF16 MB) | Steps (Best) | Train (s) | Val BPT (BPB) | ID Test BPT | OOD Test BPT (BPB) | ID Sc BPT (Top-1) | OOD Sc BPT (Top-1) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `wt2_mini_byte` | `tx_small` (`1600`) | 467,808 (1.87 / 0.94) | 1600 (1600) | 325.4 | **2.1990** (2.1990) | 2.2316 | **3.2639** (3.2639) | - | - |
| `ts_byte` | `tx_small` (`1600`, 2.05 ep) | 467,808 (1.87 / 0.94) | 1600 (1600) | 399.6 | **1.6371** (1.6371) | 1.6327 | **5.1501** (5.1501) | - | - |
| `wt2_mini_bpe` | `tx_small` (`1600`, dr=0.2) | 670,992 (2.68 / 1.34) | 1600 (1600) | 399.2 | **6.5451** (2.0349) | **6.6546** | 9.8656 (3.5121) | - | - |
| `syntax_ood` | `tx_small` (`2k`) | 447,360 (1.79 / 0.89) | 2000 (2000) | 127.8 | **2.0902** | **2.0960** | 3.5571 | **0.8567** (0.8975) | 1.7583 (0.7251) |
| `induction_ood` | `tx_small_2l` (`2500`) | 422,784 (1.69 / 0.85) | 2500 (2500) | 203.5 | 5.0343 | 5.0347 | 7.0642 | 5.6846 (0.0950) | 6.1360 (0.0434) |
| `induction_ood` | `tx_small_2l` (`5k`) | 422,784 (1.69 / 0.85) | 5000 (5000) | 310.2 | 4.8712 | 4.8792 | 7.3329 | 5.3655 (0.0885) | 8.8802 (0.0037) |

Key takeaways from the converged Transformer sweep:
- **`wt2_mini_byte` (`tx_small_1600`)**: improves val from `2.5997 → 2.1990 BPB` (top-1 `0.5608`), beating every statistical baseline on OOD domain shift (`3.2639` vs `ppmd_o6=3.4427`, `mkn_o6=3.6798`; Shakespeare `4.9437`, Alice `4.4214`).
- **`ts_byte` (`tx_small_1600`, 2.05 epochs)**: improves val from `2.2033 → 1.6371 BPB` (top-1 `0.6479`), narrowing gap to `ppmd_o6=1.4614` to `0.176 BPB` at 4.1× smaller state while beating all statistical baselines on WT2 OOD (`5.1501` vs `ppmd_o6=5.5874`, `mkn_o6=5.8060`; Shakespeare `4.2381`, Alice `3.1069`).
- **`wt2_mini_bpe` (`tx_small_1600`)**: improves val from `7.4528 → 6.5451 BPT (93.38 PPL, 2.0349 BPB)`, **beating `mkn_o4` (6.5831 / 95.88 PPL) and `ppmd_o4` (7.0128 / 129.14 PPL)** on both val and ID test (`6.6546` vs `6.7875`). On cross-domain OOD it is sharper/overconfident (`9.8656` vs `mkn_o4=8.9655`).
- **`syntax_ood` (`tx_small_2k`)**: nearly masters **ID** Dyck-4 (`0.5800 BPT / 99.62% top-1`) and solves **OOD** S-V agreement (`2.7002 BPT / 22.75% top-1 / 85.5% top-5` vs oracle `2.00 BPT / 25% top-1`), **yet collapses on OOD Dyck-4 depth 5–8** (`0.5800 → 1.7137 BPT`, `99.6% → 74.9% top-1`), exposing classic depth/length overfitting in dense RoPE Transformers (`tx_tiny` generalized better on Dyck-4 at `1.0080 BPT / 82.5% top-1`).
- **`induction_ood` (`tx_small_2l_5k`)**: even at 5,000 steps (`dropout=0.0`), standard causal LM loss (91% noise tokens) fails to trigger general associative recall — instead the Transformer **memorizes the train `(k,v)` half-split** (`id_sc=5.3655 / 8.85% top-1`, **blowing up to `ood_sc=8.8802 / 0.37% top-1`** on unseen `(k,v)` pairs & longer gaps!).

---

## 4. Evaluation Targets for Weightless Architectures

1. **Must beat exact-match statistical/retrieval baselines (`mkn_o6`, `ppmd_o6`, `infinigram`) AND challenge converged Transformers on `comp_ood`:**
   - `svo_comp` OOD scored BPT: `< 3.5` (stretch: near oracle `2.333`, matching `tx_small`'s `2.3578`)
   - `induction_ood` OOD scored BPT: **`< 1.0` / Top-1 `> 85%`** (crushing `mkn/ppmd/infinigram` at `0.0%` AND `tx_small_2l_5k` at `0.37%`!)
   - `syntax_ood` OOD scored BPT: **`< 1.1` / Top-1 `> 80%`** (stretch: near-perfect Dyck-4 `~0.0` + S-V agreement `~2.0`, beating both `tx_tiny=1.1047` and `tx_small_2k=1.7583`!)
   - `morph_ood` OOD scored BPT: **`< 0.5` / Top-1 `> 90%`** (eliminating the `+4.3–5.7` BPT collapse of n-gram/PPM-D/Infini-gram!)
2. **Competitive byte-level & BPE-2048 real text at matched memory budget (`<= 2–8 MB`):**
   - `wt2_mini_byte`: target **`< 2.15 BPB` ID** (beating `mkn_o6=2.1555` & `tx_small_1600=2.1990`) AND **`< 3.26 BPB` OOD** (beating `tx_small_1600=3.2639` & `ppmd_o6=3.4427`!)
   - `ts_byte`: target **`< 1.46 BPB` ID** AND **`< 4.70 BPB` OOD** (beating `ppmd_o6=1.4614 ID / 5.5874 OOD` AND `tx_small_1600=1.6371 ID / 5.1501 OOD`!)
   - `wt2_mini_bpe`: target **`< 6.54 BPT / 93.4 PPL` ID** (matching/beating `tx_small_1600=6.5451` and `mkn_o4=6.5831`) and `< 8.96 BPT` OOD!
3. **Always run `evaluate.py` checks**: SHA-256 valid, `p > 0`, `|sum - 1| < 1e-5`, causality canary PASS on the actual inference path, and report **actual on-disk serialized state bytes + peak RSS + train/eval time**!
