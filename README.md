# weightless-lm

C++20 implementations and benchmarks for autoregressive language models trained and evaluated without learned floating-point weights, matrix multiplications, embeddings, or backpropagation.

Models are tested under a causal next-token protocol (`p > 0`, `|sum(p) - 1| <= 1e-5`, SHA-256 dataset checksums, future-mutation canary checks, and on-disk state size accounting) against statistical/retrieval baselines (`MKN`, `PPM-D`, `Infini-gram`) and RoPE+RMSNorm+SwiGLU Transformers.

## Constraints

Every model in `src/` obeys the following rules:

- No learned weight matrices (float, int, binary, or ternary linear layers).
- No gradient-based optimization (SGD, Adam, backprop, or straight-through estimators).
- No floating-point embedding tables or output heads.
- No hardcoded task rules, bracket IDs, delimiters, suffix lists, or slot labels.
- Strictly causal predictions, verified by mutating future tokens and by `save -> load` round-trip serialization.

Two tiers are tracked separately (see [docs/AUDIT.md](docs/AUDIT.md) for source-level checks):

- **Tier 1 (pure Boolean):** no floats and no frequency counters at inference; state is lookup tables (`LUT-2`/`LUT-4`), packed bit vectors, shifts, and popcounts.
- **Tier 2 (discrete / count):** no learned weight matrices and no floats serialized on disk (`static_assert(std::is_integral_v<T>)`); uses discrete structures, integer counts, and fixed-point arithmetic or parameter-free ratios.

## Models

| Model | Path | Tier | Notes |
|---|---|---|---|
| `B-PAC-Dyn` v6 | `src/hdc_blt/` | Tier 1 | `LUT-4`/`LUT-2` Huffman-tree LM trained with bit-flip propagation and holdout consolidation, with binary dynamic register pins (stack top, latch, 1-gram cache wire). |
| `EC-FCAM` v7 | `src/ec_fcam/` | Tier 2 | Multi-view MDL equivalence classes, per-role factored pair tables, `O(1)` causal induction ring, edit-transducer copy cursor, discovered LIFO pair stacks and latches, and Q8/Q16 CTS fusion. Uses `double` scratch math at inference; zero floats on disk. |
| `EC-B-PAC` v4 | `src/ec_bpac/` | Tier 2 | Pure-integer Q20 successor to `EC-FCAM`. Replaces `double` smoothing, `std::log2` CTS updates, and fixed scalar boosts with a trained `B-PAC` `LUT-4` channel router, BIC-gated occurrence-hazard register, and online MDL eviction to cap RAM and disk state. |
| `HDC-SDM` v6 / v7 | `src/hdc_blt/`, `src/hdc_blt_v7/` | Tier 2 | 3-expert BMA over exact MKN, equivalence-class SDM, and SimHash SDM with a discovered stack automaton. v7 wires MDL-gated latches into `predict_bma()` and adds continuous-stream (`reset_on_eos=false`) latch clustering. |

## Results

All tables below come from the JSON logs in `results/`. Sizes are in MiB (`1024^2` bytes); `mkn`/`ppmd` sizes are compact serialized estimates, while `EC-FCAM`, `EC-B-PAC`, `HDC-SDM`, and `B-PAC-Dyn` report actual on-disk file sizes.

### Compositional & OOD suite (`comp_ood`)

Values are OOD scored bits-per-token (lower is better), with top-1 accuracy in parentheses.

| Model | Tier | `svo_comp` (oracle `2.333`) | `induction_ood` (oracle `0.000`) | `syntax_ood` (`dyck4` / `agr`) | `morph_ood` (oracle `0.000`) |
|---|---|---:|---:|---:|---:|
| `mkn_o6` / `mkn_o8` | Stat | 5.0796 (0.106) | 14.2111 (0.000) | 1.9782 (0.656) (`1.83 / 5.01`) | 5.8495 (0.394) |
| `ppmd_o6` / `ppmd_o8` | Stat | 5.0699 (0.104) | 12.7872 (0.000) | 2.2228 (0.551) (`2.10 / 4.75`) | 4.8882 (0.388) |
| `infinigram` (`o16`-`o64`) | Retr | 6.9465 (0.105) | 10.7927 (0.000) | 2.6495 (0.575) (`2.38 / 8.25`) | 5.7687 (0.380) |
| `tx_tiny` (~100K params) | Dense | 4.6706 (0.060) | 6.0922 (0.012) | 1.1047 (0.792) (`1.01 / 3.14`) | **0.0029 (1.000)** |
| `tx_small` / `tx_small_2l` / `tx_small_2k` | Dense | **2.3578 (0.209)** | 6.1360 (`2500s`) / 8.8802 (`5000s`) | 1.7583 (0.725) (`1.71 / 2.70`) | 0.0994 (0.981) |
| `EC-FCAM` v7 | Tier 2 | 2.3988 (0.205) (`1.74 MiB`) | **0.0001 (1.000)** (`4.37 MiB`) | 0.9425 (0.955) (`0.83 / 3.41`) | 0.1230 (0.988) (`0.87 MiB`) |
| `EC-B-PAC` v4 | Tier 2 | 2.5884 (0.209) (`1.74 MiB`) | 0.0002 (1.000) (`4.37 MiB`) | **0.8602 (0.950)** (`0.73 / 3.63`) | 0.1174 (0.988) (`0.88 MiB`) |
| `HDC-SDM` v7 (`mdl_latch`) | Tier 2 | 2.5448 (0.208) (`0.88 MiB`) | 0.0007 (1.000) (`3.60 MiB`) | 0.9174 (0.844) (`0.76 / 4.22`) | 0.3652 (0.850) (`0.50 MiB`) |
| `B-PAC-Dyn` v6 | Tier 1 | 4.2177 (0.143) (`0.25 MiB`) | 3.3372 (0.710) (`0.20 MiB`) | 0.8698 (0.956) (`0.74 / 3.52`) | 2.4600 (0.536) (`0.03 MiB`) |

On `syntax_ood`, `EC-B-PAC` v3 scored `0.6472` (`0.955` top-1; `results/colab_ec_bpac_v3.json`). With `reset_on_eos=false` (continuous stream), `HDC-SDM` v7 moves `sv_agreement` from `4.8344` (v6) to `4.2669` BPT (`results/colab_hdc_sdm_v7_continuous_syntax.json`). For the stopping-time analysis of `sv_agreement` in `EC-FCAM` and `EC-B-PAC`, see [docs/AUDIT.md](docs/AUDIT.md).

### WikiText-103 scaling vs. GPU Transformers

Dense baselines were trained on a Google Colab Tesla T4 (`14.56 GB` VRAM, FP16 AMP, AdamW, cosine LR, best-val checkpoint restore; environment details in `results/colab_env.json`). Corpora come from `Salesforce/wikitext` (`wikitext-103-raw-v1`, `10M` / `50M` / `200M` bytes), plus a `ByteBPE-4096` tokenizer trained on the first `10M` bytes. Evaluation splits are `102.4 KB` `valid` and `test_id`, plus cross-domain TinyStories (`OOD_ts`) and Shakespeare (`OOD_sh`).

| Split | Model | Size (MiB) | Train / Evicted | Val BPB | ID BPB | `OOD_ts` | `OOD_sh` | Eval tok/s | Peak RAM / VRAM |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `wt103_10m` byte | `tx_0.5m` (`24.6M` tok) | 0.89 FP16 | 47.2s | 2.0031 | 1.9867 | 3.2134 | 4.5348 | 810,524 | 521 MB VRAM |
| `wt103_10m` byte | `tx_2m` (`24.6M` tok) | 3.63 FP16 | 111.7s | **1.8482** | **1.8253** | 3.1199 | 4.5693 | 385,773 | 1,087 MB VRAM |
| `wt103_10m` byte | `tx_10m` (`14.7M` tok) | 19.54 FP16 | 200.7s | 1.8596 | 1.8445 | 3.1088 | 4.5661 | 132,944 | 1,507 MB VRAM |
| `wt103_10m` byte | `mkn_o6` / `ppmd_o6` | 15.81 / 36.86 est. | 12.9s / 20.7s | 2.0392 / 1.9937 | 1.9902 / 1.9304 | 4.1042 / 3.5480 | 6.4876 / 5.6206 | - | - |
| `wt103_10m` byte | `EC-FCAM` v7 (uncapped) | 25.73 disk | 168.8s | 1.8866 | 1.8737 | **2.6751** | **3.6711** | 49,319 | - |
| `wt103_10m` byte | `EC-B-PAC` v4 (`2MB` static) | 1.49 disk | 29.3s / 5.78M ev. | 2.2082 | 2.1703 | 3.1546 | 4.3254 | 16,873 | - |
| `wt103_10m` byte | `EC-B-PAC` v4 (`8MB` `W=4k`) | 6.18 disk | 147.5s / 3.38M ev. | 1.9259 | 1.9204 | 2.7267 | 3.7232 | 13,810 | - |
| `wt103_10m` byte | `EC-B-PAC` v4 (`20MB` `W=4k`) | 13.93 disk | 148.6s / 1.80M ev. | 1.8979 | 1.8864 | 2.7037 | 3.7043 | 13,122 | 193 MB RSS |
| `wt103_50m` byte | `tx_10m` (`32.8M` tok) | 19.54 FP16 | 438.7s | 1.6891 | 1.6657 | 3.0224 | 4.5657 | 139,694 | 1,824 MB VRAM |
| `wt103_50m` byte | `tx_10m` (`65.5M` tok) | 19.54 FP16 | 875.2s | **1.5857** | **1.5585** | 2.9649 | 4.6553 | 131,687 | 1,817 MB VRAM |
| `wt103_50m` byte | `EC-B-PAC` v4 (`20MB` `W=4k`) | 14.32 disk | 733.6s / 9.37M ev. | 1.8042 | 1.7941 | 2.6563 | 3.6843 | 13,080 | 284 MB RSS |
| `wt103_50m` byte | `EC-B-PAC` v4 (`60MB` `W=4k`) | 38.55 disk | 686.2s / 3.39M ev. | 1.7760 | 1.7609 | **2.6371** | **3.6701** | 14,538 | 480 MB RSS |
| `wt103_200m` byte | `EC-B-PAC` v4 (`50MB` `W=4k`) | 31.92 disk | 2,792s / 17.13M ev. | 1.7405 | 1.7260 | **2.6319** | **3.6652** | 11,812 | 757 MB RSS |
| `wt103_50m` BPE-4k | `tx_2m` (`29.5M` tok) | 4.88 FP16 | 128.4s | 1.5640 | 1.5178 | 3.2143 | 5.4146 | 359,384 | 1,666 MB VRAM |
| `wt103_50m` BPE-4k | `tx_12m` (`19.7M` tok) | 23.26 FP16 | 243.4s | 1.4882 | 1.4600 | 2.9928 | 5.1869 | 139,380 | 1,767 MB VRAM |
| `wt103_50m` BPE-4k | `tx_30m` (`19.7M` tok) | 53.02 FP16 | 448.9s | 1.4344 | 1.4165 | 2.9347 | 4.9974 | 74,935 | 2,825 MB VRAM |
| `wt103_50m` BPE-4k | `tx_65m` (`19.7M` tok) | 118.47 FP16 | 874.0s | **1.4092** | **1.3876** | 2.8363 | 4.7920 | 36,138 | 4,935 MB VRAM |
| `wt103_50m` BPE-4k | `mkn_o4` | 157.69 est. | 44.1s | 1.6512 | 1.5960 | 3.1711 | 4.8128 | - | - |
| `wt103_50m` BPE-4k | `EC-B-PAC` v4 (`25MB` `W=4k`) | 23.34 disk | 503.8s / 20.95M ev. | 1.6380 | 1.5990 | **2.4472** | **3.5878** | 876 | 446 MB RSS |
| `wt103_50m` BPE-4k | `EC-B-PAC` v4 (`80MB` `W=4k`) | 68.30 disk | 343.5s / 17.06M ev. | 1.5997 | 1.5518 | **2.4492** | **3.5979** | 1,148 | 615 MB RSS |

### Long-context associative recall

On held-out `(key, value)` pairs with distractor gaps of `128, 256, 512, 1024, 2048` (`results/colab_babilong_*.json`):

- `EC-B-PAC` v4 (`W=4096`, `3.25 MiB` disk): `0.00022` BPT and `1.000` top-1 at every gap (`16.2K-21.6K` tok/s on CPU).
- `tx_2m_long` (`1.89M` params, `ctx=256`, unmasked causal LM loss): overfit the training split (`val_id = 7.9814` BPT, `OOD = 10.2551-13.0870` BPT, top-1 `<= 0.0075`).

## Limitations & Negative Results

- **In-domain BPB trails dense Transformers.** On `wt103_50m` byte, `tx_10m` (`19.54 MiB` FP16) beats `EC-B-PAC` v4 (`38.55 MiB` disk) by `0.202` BPB ID (`1.5585` vs `1.7609`). On `wt103_50m` BPE-4k, `tx_65m` beats `EC-B-PAC` v4 (`68.30 MiB` disk) by `0.164` BPB ID (`1.3876` vs `1.5518`). Expanding `EC-B-PAC` from `23.34` to `68.30 MiB` on BPE-4k only improved ID by `0.047` BPB.
- **OOD comparison is not apples-to-apples.** The `W=4096` causal induction ring in `EC-B-PAC` updates online inside the evaluated OOD stream, while the Transformer baselines run with a fixed `ctx=256` window and no online updates. Without the induction ring or cursor (`wt103_10m`, `1.49 MiB`), `EC-B-PAC` v4 gets `3.1546` (`OOD_ts`) and `4.3254` (`OOD_sh`) vs `tx_10m`'s `3.1088` and `4.5661`.
- **Large-vocabulary CPU throughput.** Scalar C++ loops over `V=4096` run at `876-1,148` tok/s on CPU, compared to `36K-139K` tok/s for the Transformers on T4.
- **Compute ceiling.** All GPU baselines ran on a single free-tier T4 (`0.47M-62.1M` params); nothing here tests Chinchilla-optimal scaling past that.
- **Holographic superposed KV bundle failed.** Superposing `k ^ v` in a 256-bit binary vector hit crosstalk saturation (`15.7833` BPT, `0.0%` top-1 in `results/hdc_blt_v4_ablation_holo.json`) and was replaced by a sparse binary CAM ring.
- **Dataset formatting note.** Colab real-text runs used Hugging Face `Salesforce/wikitext` parquet splits, which differ slightly in newline formatting from local `wt2` files. Full `wt2`/`ts` JSON outputs are in `results/ec_fcam_v7_*.json`, `results/hdc_blt_v6_*.json`, and `results/baselines*.json`.

## Quickstart

Requires Linux or macOS, Python with `pip install -r requirements.txt`, and `g++` with C++20 support (plus OpenMP for `hdc_blt` and `hdc_blt_v7`).

```bash
# Build datasets and run evaluator checks
python benchmarks/build_data.py
python benchmarks/test_evaluator.py

# Compile models and statistical baselines
g++ -O3 -march=native -std=c++20 src/ec_bpac/main.cpp -o src/ec_bpac/ec_bpac
g++ -O3 -march=native -std=c++20 src/ec_fcam/main.cpp -o src/ec_fcam/ec_fcam
g++ -O3 -march=native -std=c++20 -fopenmp src/hdc_blt/main.cpp -o src/hdc_blt/hdc_blt
g++ -O3 -march=native -std=c++20 -fopenmp src/hdc_blt_v7/main.cpp -o src/hdc_blt_v7/hdc_blt_v7
g++ -O3 -march=native -std=c++20 baselines/stat_baselines.cpp -o baselines/stat_baselines

# Run EC-FCAM across the default benchmark suite
python experiments/run_ec_fcam.py --min-ctx 2 --byte-cnt 1

# Run Tier 1 B-PAC-Dyn on comp_ood
python experiments/run_hdc_blt.py --mode bpac_t1 --benches comp --out results/bpac_t1_comp.json \
  --extra -- --lut4 --bpac-dyn --n-l1 64 --n-l2 127 --bpac-passes 4 --trials 16 --max-samples 16000
```

## Layout

```text
src/
  ec_bpac/         EC-B-PAC v4 (Q20 integer inference, LUT-4 router, MDL eviction)
  ec_fcam/         EC-FCAM v7 (Tier 2 reference implementation)
  hdc_blt/         B-PAC-Dyn v6 (Tier 1) and HDC-SDM v6
  hdc_blt_v7/      HDC-SDM v7 (wired MDL latches, continuous-stream discovery)
baselines/         C++20 MKN, PPM-D, Infini-gram, and PyTorch RoPE+SwiGLU Transformers
benchmarks/        Dataset builder, causal evaluator, and unit tests
data/benchmarks/   Split metadata, SHA-256 checksums, and ByteBPE tokenizers
experiments/       CPU and Colab GPU evaluation scripts
docs/              PRIOR_ART.md, BENCHMARKS.md, and AUDIT.md
results/           JSON logs behind the tables above
```

## Docs

- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): benchmark definitions, baseline implementations, and full baseline tables.
- [docs/AUDIT.md](docs/AUDIT.md): source-level purity checks, serialization audit, and implementation caveats.
- [docs/PRIOR_ART.md](docs/PRIOR_ART.md): literature survey of weightless, LUT, HDC, Tsetlin, and compression LMs.

## License

[MIT](LICENSE)
