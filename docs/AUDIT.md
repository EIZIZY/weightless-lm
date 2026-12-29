# Purity, Integrity & Reproducibility Audit

This document records source-level compliance checks, serialization audits, causality verification, and known caveats for every model in the repository.

## Purity Tiers

- **Tier 1 (Pure Boolean):** Zero floating-point numbers and zero frequency counters at inference; state consists solely of Boolean lookup tables (`LUT-2`/`LUT-4`), packed bit vectors, shifts, and popcounts.
- **Tier 2 (Discrete / Count):** Zero learned weight matrices, zero matmuls, zero gradients/SGD/Adam/STE, zero hidden FP embeddings or `lm_head`. Uses discrete structures, integer occurrence counts, and parameter-free ratios / fixed-point integer arithmetic.
- **Tier 3 (Disqualified / Baseline Only):** Dense parametric models with learned floating-point weights (used strictly as baselines).

## Summary

| Model | Directory | Tier | Status | Key Verification |
|---|---|---|---|---|
| Baselines (`mkn`, `ppmd`, `infinigram`, `transformer_lm`) | `baselines/` | Reference | Pass w/ caveats | SHA-256 10/10, evaluator unit tests 9/9; strong converged checkpoints in `baselines_strong.json` |
| `B-PAC-Dyn` v6 (`LUT-4` + `G2=127` + `--bpac-dyn`) | `src/hdc_blt/` | Tier 1 | Pass | Exact 4-decimal repro (6/6), `roundtrip_ok=true`, `causality_ok=true`, stripped binary serialization |
| `HDC-SDM` v6 (`--bma-mix`) | `src/hdc_blt/` | Tier 2 | Pass w/ caveats | Exact 4-decimal repro (6/6), 64-bit keys serialized; `latches` unused inside `predict_bma()` |
| `HDC-SDM` v7 (latch fix + continuous-stream MDL) | `src/hdc_blt_v7/` | Tier 2 | Pass w/ caveats | `roundtrip_ok=true`, `causality_ok=true`; `sv_agreement` `4.8344 -> 4.2236` (seg) / `4.2669` (cont.) |
| `EC-FCAM` v7 | `src/ec_fcam/` | Tier 2 | Pass w/ caveats | Byte-for-byte & 4-decimal repro (6/6), `static_assert(std::is_integral_v<T>)`, `canary=0.0` |
| `EC-B-PAC` v4 (Q20 + `LUT-4` router + MDL cap) | `src/ec_bpac/` | Tier 2 | Pass w/ caveats | `0` `float` lines, `ROUNDTRIP_MAX_DIFF=0`, `canary=0.0`, WT103 10M/50M/200M verified |

## Detailed Caveats & Disclosed Limitations

### 1. `EC-B-PAC` v4 (`src/ec_bpac/`)
- **Source & serialization:** Static scan found `0` `float` keyword lines and zero forbidden operations (`adam`, `sgd`, `backprop`, `matmul`, `gemm`, `softmax`, `torch`, task/token IDs) in executable code. `BinWriter`/`BinReader` enforce `static_assert(std::is_integral_v<T>)` (zero floats on disk). Fresh-process `save -> load` round-trip verified at `ROUNDTRIP_MAX_DIFF=0`.
- **`CopyCursorModel` exception:** On all non-cursor tasks (including all real text, `svo_comp`, `induction_ood`, and `syntax_ood`), all 8 channels, the `B-PAC` `LUT-4` router, CTS Q8 updates, induction ring, and Q20 normalization execute in pure integer arithmetic (`uint32_t`/`int32_t`/`uint64_t`) with only the final `/ ONE_Q20` output conversion for evaluation. When `cursor.active == true` (`morph_ood` only), `CopyCursorModel` (reused from `src/ec_fcam/memory.hpp`) uses `double` scratch arrays before converting back to Q20.
- **`sv_agreement` stopping-time diagnosis:** Empirical count inspection showed `syntax_ood` train has `K in [1, 4]` attractors (`P(verb | nc=5) = 1.000`) while `test_ood` has `K in [5, 10]` (`nc=6..11`). `HazardOccModel` (`ch7`) uses a generic BIC-gated per-coarse-class occurrence counter (`occ_bin`, zero hardcoded IDs), achieving standalone `2.3249 BPT` vs `tx_small_2k = 2.700`.
- **Peak RSS accounting note:** In `results/colab_wt103_10m_ec_bpac.json`, the first two runs reported a shared parent `RUSAGE_SELF` high-water mark (`6295 MB`); isolated subprocess runs logged `193 MB` (`10m/20mb`), `284 MB` (`50m/20mb`), `480 MB` (`50m/60mb`), `757 MB` (`200m/50mb`), `446 MB` (`bpe/25mb`), and `615 MB` (`bpe/80mb`).
- **OOD test-time adaptation vs frozen Transformers:** On WT103 cross-domain OOD shifts, `EC-B-PAC` v4 used a `W=4096` causal induction ring adapting inside the evaluated stream, whereas the dense GPU Transformers used a fixed `ctx=256` window with no test-time updates.

### 2. `EC-FCAM` v7 (`src/ec_fcam/`)
- **Scratch `double` math & fixed global overrides:** Zero floats are serialized on disk (`static_assert(std::is_integral_v<T>)`), but `predict_and_step()` uses `double` scratch math for channel smoothing, CTS `std::log2(pm / p_ref)`, and fixed global boosts (`12x` MDL latch, `16x` sharp role pair).
- **`CopyCursor` inductive bias:** Contains no hardcoded delimiter IDs or suffix strings, but `enum CursorAction` includes `ACT_COPY_DBL` and anchors at `seg[0]` (`reset_on_eos=true`). Without the cursor (`--no-cursor`), `morph_ood` scores `1.5041 BPT` (`68.3%` top-1) vs `ppmd_o8 = 4.888`.
- **Task-independent gating:** `discover_syntactic_roles`, `learn_relational_classes` triple-MDL, per-role pair discovery, and `InductionModel` short-match guard gate on `V <= 300`; `discover_latches` and `CopyCursor` gate on `reset_on_eos=true`. `experiments/run_ec_fcam.py` uses `order=8` for `morph_ood` (matching `mkn_o8`/`ppmd_o8`).

### 3. `B-PAC-Dyn` v6 & `HDC-SDM` v6 / v7 (`src/hdc_blt/`, `src/hdc_blt_v7/`)
- **`B-PAC-Dyn` v6 (Tier 1):** Zero floats and zero frequency counters at inference; dynamic register pins (`out[13]` stack top, `out[14]` latch class code, `out[15]` `last_pos1` token-index register with `cam_window=256`) feed directly into learned `LUT-4`/`LUT-2` Huffman circuits with no copy-override shortcut. Real-text byte BPB (`2.96–3.26`) trails Tier 2 and dense models due to `log2(128) = 7` bits popcount resolution per split.
- **`HDC-SDM` v6:** `bma_w_q8 = {230, 20, 5}` is hand-set rather than holdout-tuned; `latches` were trained and serialized but omitted from `predict_bma()` (fixed in v7). `token_codes.hpp` uses 4 temporary `float` lines for training-only Jaccard clustering (0 floats serialized).
- **`HDC-SDM` v7:** Wires `latches` into `predict_bma()` gated by strict BIC/MDL `trig_pcs` (`> 100` bits and `> 0.05` BPT) and adds continuous-stream (`reset_on_eos=false`) G-test multi-bit latch clustering.

### 4. Baselines & Dataset Integrity (`baselines/`, `benchmarks/`)
- **`stat_baselines.cpp` accounting:** Reported `state_bytes` is a compact serialized estimate (`12B/node + 6B/kv` for context tables; `uint16+int32` array for Infini-gram), roughly `5–10x` smaller than in-memory `std::unordered_map` RSS.
- **Colab vs local real-text splits:** All 4 `comp_ood` benchmarks matched original `meta.json` SHA-256 bit-for-bit across both environments. Colab WT2/TS/WT103 splits were generated from Hugging Face `Salesforce/wikitext` and `TinyStoriesV2-GPT4-valid.txt` and differ slightly in newline/slice boundaries from original local `data/raw/`; all Colab comparisons (`results/colab_*.json`) were run strictly on the same splits.
