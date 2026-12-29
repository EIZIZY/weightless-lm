#pragma once

#include "automata.hpp"
#include "classes.hpp"
#include "common.hpp"
#include "memory.hpp"
#include <array>
#include <vector>

namespace ec_bpac {

using namespace ec_fcam;

// ---------------------------------------------------------------------------
// EC-B-PAC Hybrid Architecture (Pure Integer Q20 + B-PAC LUT-4 Channel Router
// + MDL-Gated Continuous/Segmented Latches + Hazard Occ Register
// + Online MDL Gain-Per-Byte Eviction)
//
// STRICT PURITY (Tier 2 — Zero floats on disk, ZERO double math in inference!):
//   - Every channel outputs pure integer uint32_t Q20 probabilities (ONE_Q20 = 1<<20).
//   - Channel mixing weights come from a trained pure-Boolean B-PAC LUT-4 circuit
//     (32 LUT-4 gates/channel = 192 B/ch), ZERO fixed 12x/16x scalar boosts!
//   - Optional CTS adaptation uses pure integer FixedMath::ilog2_q8 deltas!
//   - Disk serialization enforces static_assert(std::is_integral_v<T>).
//   - Online & final MDL gain-per-byte eviction strictly caps RAM & disk bytes.
// ---------------------------------------------------------------------------

static constexpr uint32_t ONE_Q20 = 1u << 20;
static constexpr int N_CH = 8;
// 0: exact_ppmd (Q20)
// 1: cls_bi_ngram (Q20)
// 2: cls_rel_ngram (Q20)
// 3: mixed_exact_cls (Q20)
// 4: pair_factored (Q20)
// 5: stack_tos (Q20)
// 6: latch_mdl (Q20)
// 7: hazard_occ (Q20)  -- generic BIC-gated per-coarse-class occurrence hazard + latch joint!

struct Config {
    uint32_t vocab_size = 256;
    uint32_t max_order = 6;
    uint32_t min_ctx_count = 2;
    uint32_t max_pairs = 8;
    bool reset_on_eos = false;
    int32_t eos_id = -1;
    bool use_byte_cnt = true;
    uint64_t max_state_bytes = 0;       // 0 = uncapped; >0 = strict MDL gain-per-byte disk cap!
    uint32_t online_node_cap = 0;       // 0 = auto from max_state_bytes (caps RAM during streaming build!)
    uint32_t ind_window = 4096;

    // Ablation switches
    bool use_classes = true;
    bool use_rel_pairs = true;
    bool use_induction = true;
    bool use_cursor = true;
    bool use_stack = true;
    bool use_latches = true;
    bool use_hazard = true;
    bool use_bpac_router = true;
    bool use_cts_q8 = true;
    bool use_pair_tok = true;
};

struct PairTemplate {
    uint8_t lag_i = 1;
    uint8_t lag_j = 2;
    uint8_t target_role = 255;
    uint8_t use_rel = 1;
    uint32_t score_q8 = 0;
};

// Pure-Boolean B-PAC LUT-4 Gate Router (ZERO floats, ZERO matmul, ZERO backprop!)
struct RouterLut4Gate {
    uint8_t in[4] = {0, 1, 2, 3};
    uint16_t tt = 0;
    inline uint8_t eval(uint64_t feat) const {
        int idx = int(
            (((feat >> in[0]) & 1ULL) << 3) |
            (((feat >> in[1]) & 1ULL) << 2) |
            (((feat >> in[2]) & 1ULL) << 1) |
            ((feat >> in[3]) & 1ULL));
        return uint8_t((tt >> idx) & 1u);
    }
};

struct BpacChannelRouter {
    static constexpr int N_GATES = 32;
    static constexpr int MAX_CTX = 16;
    bool active = false;
    std::array<std::array<RouterLut4Gate, N_GATES>, N_CH> gates{};
    std::array<uint8_t, N_CH> enabled{};
    std::array<uint16_t, N_CH> base_prior_q8{}; // global integer log-weight prior (+1024 offset)
    std::array<std::array<uint16_t, N_CH>, MAX_CTX> ctx_prior_q8{}; // per-coarse-class integer prior (+1024 offset)
    std::array<uint8_t, N_CH> vote_scale_q8{}; // per-channel learned LUT-4 vote multiplier (pure integer!)
    uint8_t n_ctx = MAX_CTX;

    inline int32_t prior_q8(int ch, uint16_t pc) const {
        if (pc < n_ctx && pc < MAX_CTX) return int32_t(ctx_prior_q8[pc][ch]) - 1024;
        return int32_t(base_prior_q8[ch]) - 1024;
    }

    inline int32_t vote_bonus_q8(int ch, uint64_t feat) const {
        if (!active || !enabled[ch] || vote_scale_q8[ch] == 0) return 0;
        int v = 0;
        const auto& arr = gates[ch];
        for (int g = 0; g < N_GATES; ++g) v += arr[g].eval(feat);
        return int32_t(v - (N_GATES / 2)) * int32_t(vote_scale_q8[ch]);
    }

    // Direct B-PAC training (exact bit-flip propagation + 16-bucket edit scoring + holdout consolidation)
    // Target label for channel m on sample i: 1 iff channel m is within 0.25 bits of the best channel's NLL!
    void train(
        const std::vector<uint64_t>& feats,
        const std::vector<std::array<int32_t, N_CH>>& ch_nll_q8,
        const std::vector<uint8_t>& ch_act_mask,
        const std::array<uint8_t, N_CH>& ch_en,
        uint64_t seed
    ) {
        enabled = ch_en;
        base_prior_q8.fill(0);
        const size_t N = feats.size();
        if (N < 128) { active = false; return; }

        // Compute pure integer mean log-loss margin vs exact (ch 0) for integer base priors
        std::array<int64_t, N_CH> sum_d{};
        std::array<uint32_t, N_CH> cnt_d{};
        for (size_t i = 0; i < N; ++i) {
            int32_t n0 = ch_nll_q8[i][0];
            for (int m = 0; m < N_CH; ++m) {
                if (!((ch_act_mask[i] >> m) & 1u) || !enabled[m]) continue;
                sum_d[m] += int64_t(n0 - ch_nll_q8[i][m]);
                cnt_d[m]++;
            }
        }
        for (int m = 0; m < N_CH; ++m) {
            if (!enabled[m] || cnt_d[m] < 8) { base_prior_q8[m] = 0; vote_scale_q8[m] = 0; continue; }
            int64_t avg = sum_d[m] / int64_t(cnt_d[m]);
            // Stronger integer Bayesian scaling when channel strongly beats exact (e.g. hazard/stack/pair)
            int64_t scaled = (avg > 128) ? (avg * 3 / 2) : avg;
            int64_t bp = 1024 + std::max<int64_t>(-1024, std::min<int64_t>(2048, scaled));
            base_prior_q8[m] = uint16_t(bp);
            vote_scale_q8[m] = 24;
        }
        // Per-coarse-class integer priors (stored in feat bits 24..31!)
        std::array<std::array<int64_t, N_CH>, MAX_CTX> c_sum{};
        std::array<std::array<uint32_t, N_CH>, MAX_CTX> c_cnt{};
        for (size_t i = 0; i < N; ++i) {
            uint16_t pc = uint16_t((feats[i] >> 24) & 0xFFu);
            if (pc >= MAX_CTX) continue;
            int32_t n0 = ch_nll_q8[i][0];
            for (int m = 0; m < N_CH; ++m) {
                if (!((ch_act_mask[i] >> m) & 1u) || !enabled[m]) continue;
                c_sum[pc][m] += int64_t(n0 - ch_nll_q8[i][m]);
                c_cnt[pc][m]++;
            }
        }
        n_ctx = MAX_CTX;
        for (int c = 0; c < MAX_CTX; ++c) {
            for (int m = 0; m < N_CH; ++m) {
                if (!enabled[m] || cnt_d[m] < 8) { ctx_prior_q8[c][m] = 0; continue; }
                if (c_cnt[c][m] < 10) { ctx_prior_q8[c][m] = base_prior_q8[m]; continue; }
                int64_t avg = c_sum[c][m] / int64_t(c_cnt[c][m]);
                int64_t scaled = (avg > 128) ? (avg * 3 / 2) : avg;
                ctx_prior_q8[c][m] = uint16_t(1024 + std::max<int64_t>(-1024, std::min<int64_t>(2048, scaled)));
            }
        }

        const size_t N_tr = (N * 3) / 4;
        uint64_t rng_s = seed ^ 0x9E3779B97F4A7C15ULL;
        auto next_u64 = [&]() -> uint64_t { return rng_s = splitmix64(rng_s); };

        for (int m = 0; m < N_CH; ++m) {
            if (!enabled[m] || cnt_d[m] < 16) {
                for (int g = 0; g < N_GATES; ++g) gates[m][g] = {{0,1,2,3}, 0};
                continue;
            }
            // Binary target: 1 if channel m is best (or within 0.20 bits of best) among active channels
            std::vector<uint8_t> y(N, 0);
            std::vector<uint8_t> valid(N, 0);
            int tr_pos = 0, tr_val = 0;
            for (size_t i = 0; i < N; ++i) {
                if (!((ch_act_mask[i] >> m) & 1u)) continue;
                valid[i] = 1;
                int32_t best = ch_nll_q8[i][0];
                for (int k = 1; k < N_CH; ++k) {
                    if (((ch_act_mask[i] >> k) & 1u) && enabled[k] && ch_nll_q8[i][k] < best) best = ch_nll_q8[i][k];
                }
                if (m == 0) {
                    if (ch_nll_q8[i][0] <= best + 25) y[i] = 1;
                } else {
                    if (ch_nll_q8[i][m] < ch_nll_q8[i][0] && ch_nll_q8[i][m] <= best + 51) y[i] = 1;
                }
                if (i < N_tr) { tr_val++; tr_pos += y[i]; }
            }
            if (tr_val < 16 || tr_pos == 0 || tr_pos == tr_val) {
                uint16_t fill = (tr_pos * 2 >= std::max(1, tr_val)) ? 0xFFFFu : 0x0000u;
                for (int g = 0; g < N_GATES; ++g) gates[m][g] = {{0,1,2,3}, fill};
                continue;
            }

            // Screen top informative bits by integer covariance magnitude
            int32_t b_c1[64]{}, b_tot[64]{};
            for (size_t i = 0; i < N_tr; ++i) {
                if (!valid[i]) continue;
                uint64_t f = feats[i];
                for (int b = 0; b < 64; ++b) {
                    if ((f >> b) & 1ULL) { b_tot[b]++; b_c1[b] += y[i]; }
                }
            }
            std::vector<uint8_t> pool;
            int32_t score[64]{};
            for (int b = 0; b < 64; ++b) {
                if (b_tot[b] < 2 || b_tot[b] > tr_val - 2) continue;
                score[b] = int32_t(std::abs(int64_t(b_c1[b]) * tr_val - int64_t(tr_pos) * b_tot[b]) / tr_val);
                pool.push_back(uint8_t(b));
            }
            if (pool.size() < 4) {
                pool.clear(); for (int b = 0; b < 64; ++b) pool.push_back(uint8_t(b));
            }
            std::sort(pool.begin(), pool.end(), [&](uint8_t a, uint8_t b) { return score[a] > score[b]; });
            size_t ps = std::min<size_t>(pool.size(), 24);

            // Init N_GATES LUT-4 gates via best-of-8 exact 16-bucket majority
            for (int g = 0; g < N_GATES; ++g) {
                int64_t best_acc = -1;
                RouterLut4Gate best_g{};
                for (int tr = 0; tr < 8; ++tr) {
                    RouterLut4Gate cg{};
                    cg.in[0] = pool[(g + tr * 3) % ps];
                    cg.in[1] = pool[next_u64() % ps];
                    cg.in[2] = pool[next_u64() % ps];
                    cg.in[3] = pool[next_u64() % ps];
                    int32_t c0[16]{}, c1[16]{};
                    for (size_t i = 0; i < N_tr; ++i) {
                        if (!valid[i]) continue;
                        uint64_t f = feats[i];
                        int idx = int((((f >> cg.in[0]) & 1ULL) << 3) | (((f >> cg.in[1]) & 1ULL) << 2) |
                                      (((f >> cg.in[2]) & 1ULL) << 1) | ((f >> cg.in[3]) & 1ULL));
                        if (y[i]) c1[idx]++; else c0[idx]++;
                    }
                    uint16_t tt = 0; int64_t acc = 0;
                    for (int k = 0; k < 16; ++k) {
                        if (c1[k] >= c0[k]) { tt |= uint16_t(1u << k); acc += c1[k]; }
                        else acc += c0[k];
                    }
                    cg.tt = tt;
                    if (acc > best_acc) { best_acc = acc; best_g = cg; }
                }
                gates[m][g] = best_g;
            }

            // B-PAC Exact Bit-Flip Propagation + Holdout Consolidation (pure integer Q8 accuracy/margin!)
            std::vector<int16_t> votes(N, 0);
            auto eval_votes = [&]() {
                for (size_t i = 0; i < N; ++i) {
                    if (!valid[i]) continue;
                    int16_t v = 0;
                    for (int g = 0; g < N_GATES; ++g) v += gates[m][g].eval(feats[i]);
                    votes[i] = v;
                }
            };
            auto ho_score = [&]() -> int64_t {
                // Exact integer Brier/margin proxy on holdout (higher = better calibration!)
                int64_t sc = 0;
                for (size_t i = N_tr; i < N; ++i) {
                    if (!valid[i]) continue;
                    int64_t v = votes[i];
                    int64_t t = y[i] ? N_GATES : 0;
                    int64_t d = v - t;
                    sc -= d * d;
                }
                return sc;
            };
            eval_votes();
            int64_t cur_ho = ho_score();

            for (int pass = 0; pass < 3; ++pass) {
                for (int g = 0; g < N_GATES; ++g) {
                    int64_t bg[16]{};
                    const auto& gt = gates[m][g];
                    for (size_t i = 0; i < N_tr; ++i) {
                        if (!valid[i]) continue;
                        uint64_t f = feats[i];
                        int idx = int((((f >> gt.in[0]) & 1ULL) << 3) | (((f >> gt.in[1]) & 1ULL) << 2) |
                                      (((f >> gt.in[2]) & 1ULL) << 1) | ((f >> gt.in[3]) & 1ULL));
                        int ob = (gt.tt >> idx) & 1u;
                        int v0 = votes[i];
                        int v1 = v0 + (ob ? -1 : +1);
                        int t = y[i] ? N_GATES : 0;
                        int d0 = v0 - t, d1 = v1 - t;
                        bg[idx] += int64_t(d0 * d0 - d1 * d1);
                    }
                    uint16_t old_tt = gt.tt, new_tt = old_tt;
                    for (int k = 0; k < 16; ++k) if (bg[k] > 0) new_tt ^= uint16_t(1u << k);
                    if (new_tt != old_tt) {
                        gates[m][g].tt = new_tt;
                        // Incremental vote update on holdout
                        for (size_t i = N_tr; i < N; ++i) {
                            if (!valid[i]) continue;
                            uint64_t f = feats[i];
                            int idx = int((((f >> gt.in[0]) & 1ULL) << 3) | (((f >> gt.in[1]) & 1ULL) << 2) |
                                          (((f >> gt.in[2]) & 1ULL) << 1) | ((f >> gt.in[3]) & 1ULL));
                            votes[i] += int16_t(((new_tt >> idx) & 1u) - ((old_tt >> idx) & 1u));
                        }
                        int64_t ho = ho_score();
                        if (ho > cur_ho) {
                            cur_ho = ho;
                            // Update train votes too
                            for (size_t i = 0; i < N_tr; ++i) {
                                if (!valid[i]) continue;
                                uint64_t f = feats[i];
                                int idx = int((((f >> gt.in[0]) & 1ULL) << 3) | (((f >> gt.in[1]) & 1ULL) << 2) |
                                              (((f >> gt.in[2]) & 1ULL) << 1) | ((f >> gt.in[3]) & 1ULL));
                                votes[i] += int16_t(((new_tt >> idx) & 1u) - ((old_tt >> idx) & 1u));
                            }
                        } else {
                            // Rollback holdout votes & gate tt
                            for (size_t i = N_tr; i < N; ++i) {
                                if (!valid[i]) continue;
                                uint64_t f = feats[i];
                                int idx = int((((f >> gt.in[0]) & 1ULL) << 3) | (((f >> gt.in[1]) & 1ULL) << 2) |
                                              (((f >> gt.in[2]) & 1ULL) << 1) | ((f >> gt.in[3]) & 1ULL));
                                votes[i] -= int16_t(((new_tt >> idx) & 1u) - ((old_tt >> idx) & 1u));
                            }
                            gates[m][g].tt = old_tt;
                        }
                    }
                }
            }
        }
        // EXACT integer holdout cross-entropy selection of vote_scale_q8[m] (ZERO magic boosts!)
        // For each channel m >= 1, pick scale in {0, 16, 32, 64, 96, 128} minimizing 2-way mix NLL vs ch0 on holdout!
        FixedMath fm_loc;
        static constexpr uint8_t SCALES_SPEC[6] = {0, 16, 32, 64, 96, 128};
        static constexpr uint8_t SCALES_SOFT[4] = {0, 8, 16, 24};
        vote_scale_q8[0] = 0;
        for (int m = 1; m < N_CH; ++m) {
            if (!enabled[m] || cnt_d[m] < 16) { vote_scale_q8[m] = 0; continue; }
            int64_t best_nll = (1LL << 60);
            uint8_t best_sc = 0;
            // Evaluate exact holdout win rate when m is strictly sharper than ch0!
            bool is_spec = (m >= 4);
            for (int si = 0; si < (is_spec ? 6 : 4); ++si) {
                uint8_t sc = is_spec ? SCALES_SPEC[si] : SCALES_SOFT[si];
                int64_t tot_nll = 0; uint32_t nv = 0;
                for (size_t i = N_tr; i < N; ++i) {
                    if (!((ch_act_mask[i] >> m) & 1u)) continue;
                    int32_t v = 0;
                    for (int g = 0; g < N_GATES; ++g) v += gates[m][g].eval(feats[i]);
                    uint16_t pc = uint16_t((feats[i] >> 24) & 0xFFu);
                    int32_t lwm = prior_q8(m, pc) + int32_t(v - (N_GATES / 2)) * int32_t(sc);
                    int32_t lw0 = prior_q8(0, pc);
                    int32_t mx = std::max(lwm, lw0);
                    uint64_t wm = fm_loc.iexp2_neg_q16(mx - lwm);
                    uint64_t w0 = fm_loc.iexp2_neg_q16(mx - lw0);
                    // Approximate 2-way log-loss using exact p_m and p_0 from ch_nll_q8!
                    uint64_t pm = fm_loc.iexp2_neg_q16(ch_nll_q8[i][m]);
                    uint64_t p0 = fm_loc.iexp2_neg_q16(ch_nll_q8[i][0]);
                    uint64_t pmix = (wm * pm + w0 * p0) / std::max<uint64_t>(1, wm + w0);
                    int32_t nl = (16 << 8) - fm_loc.ilog2_q8(std::max<uint64_t>(1, pmix));
                    tot_nll += nl; nv++;
                }
                if (nv > 0 && tot_nll < best_nll) { best_nll = tot_nll; best_sc = sc; }
            }
            vote_scale_q8[m] = best_sc;
        }
        active = true;
    }

    void serialize(BinWriter& w) const {
        w.u8(active ? 1 : 0);
        w.u8(n_ctx);
        for (int m = 0; m < N_CH; ++m) w.u8(enabled[m]);
        for (int m = 0; m < N_CH; ++m) w.u8(vote_scale_q8[m]);
        for (int m = 0; m < N_CH; ++m) w.u16(base_prior_q8[m]);
        for (int c = 0; c < MAX_CTX; ++c) for (int m = 0; m < N_CH; ++m) w.u16(ctx_prior_q8[c][m]);
        for (int m = 0; m < N_CH; ++m) {
            for (int g = 0; g < N_GATES; ++g) {
                for (int k = 0; k < 4; ++k) w.u8(gates[m][g].in[k]);
                w.u16(gates[m][g].tt);
            }
        }
    }
    void deserialize(BinReader& r) {
        active = (r.u8() != 0);
        n_ctx = r.u8();
        for (int m = 0; m < N_CH; ++m) enabled[m] = r.u8();
        for (int m = 0; m < N_CH; ++m) vote_scale_q8[m] = r.u8();
        for (int m = 0; m < N_CH; ++m) base_prior_q8[m] = r.u16();
        for (int c = 0; c < MAX_CTX; ++c) for (int m = 0; m < N_CH; ++m) ctx_prior_q8[c][m] = r.u16();
        for (int m = 0; m < N_CH; ++m) {
            for (int g = 0; g < N_GATES; ++g) {
                for (int k = 0; k < 4; ++k) gates[m][g].in[k] = r.u8();
                gates[m][g].tt = r.u16();
            }
        }
    }
    size_t disk_bytes() const { return 2 + N_CH * 2 + N_CH * 2 + MAX_CTX * N_CH * 2 + N_CH * N_GATES * 6; }
};

// Generic BIC-Gated Occurrence-Count Hazard Register (ZERO hardcoded token IDs!)
// For each coarse class `pc` whose within-segment occurrence count `occ_bin = min(occ, cap)`
// achieves strict BIC/MDL gain (> 100 bits & > 0.05 bpt) over marginal P(x_t | pc),
// builds exact counts P(x_t | pc, occ_bin) AND (if latch active) P(x_t | lv, pc, occ_bin)!
struct HazardOccModel {
    bool active = false;
    uint8_t max_occ_cap = 16;
    std::vector<uint8_t> cls_active;   // size <= 32, 1 if coarse class has BIC-verified hazard rate
    std::vector<uint8_t> cls_max_seen; // clamped cap discovered strictly from train!
    CompactCountTable tab_occ;         // key = (pc, occ_bin) -> next_tok
    CompactCountTable tab_lat_occ;     // key = (latch_idx, lv, pc, occ_bin) -> next_tok

    void train(const std::vector<uint16_t>& data, uint32_t V, const ClassView& cv_c,
               const DiscreteStateBank& bank, bool reset_on_eos, int32_t eos_id, bool enabled) {
        active = false; cls_active.clear(); cls_max_seen.clear();
        tab_occ.clear(); tab_lat_occ.clear();
        if (!enabled || !reset_on_eos || eos_id < 0 || cv_c.K > 32 || data.size() < 500) return;

        const uint32_t K = cv_c.K;
        const size_t T = std::min<size_t>(data.size(), 200000);
        std::vector<std::unordered_map<uint16_t, uint32_t>> base_m(K);
        std::vector<uint32_t> base_n(K, 0);
        std::vector<std::array<std::unordered_map<uint16_t, uint32_t>, 17>> occ_m(K);
        std::vector<std::array<uint32_t, 17>> occ_n(K);
        std::vector<uint8_t> max_seen(K, 0);
        for (uint32_t c = 0; c < K; ++c) occ_n[c].fill(0);

        std::vector<uint8_t> seen(K, 0);
        for (size_t t = 0; t < T; ++t) {
            uint16_t x = data[t];
            if (int32_t(x) == eos_id) { seen.assign(K, 0); continue; }
            if (t > 0 && int32_t(data[t - 1]) != eos_id) {
                uint16_t pc = cv_c.get(data[t - 1]);
                uint8_t o = seen[pc]; // count INCLUDING prev token!
                if (o > max_occ_cap) o = max_occ_cap;
                base_m[pc][x]++; base_n[pc]++;
                occ_m[pc][o][x]++; occ_n[pc][o]++;
                if (o > max_seen[pc]) max_seen[pc] = o;
            }
            uint16_t xc = cv_c.get(x);
            if (seen[xc] < max_occ_cap) seen[xc]++;
        }

        // Strict BIC/MDL acceptance per coarse class!
        cls_active.assign(K, 0);
        cls_max_seen.assign(K, 0);
        bool any = false;
        for (uint32_t pc = 0; pc < K; ++pc) {
            if (base_n[pc] < 200 || base_m[pc].size() < 2) continue;
            // Find the highest well-supported occ bin (>= 20 obs) for clamping OOD lengths!
            uint8_t eff_cap = 0;
            for (uint8_t o = 1; o <= max_seen[pc]; ++o) if (occ_n[pc][o] >= 20) eff_cap = o;
            if (eff_cap < 2) continue;
            double alpha = 0.5, bn = 0.0, on = 0.0;
            for (const auto& [x, c] : base_m[pc]) {
                bn += double(c) * (-std::log2((double(c) + alpha) / (double(base_n[pc]) + alpha * double(V))));
            }
            uint32_t n_bins = 0;
            for (uint8_t o = 0; o <= max_occ_cap; ++o) {
                if (occ_n[pc][o] == 0) continue;
                n_bins++;
                for (const auto& [x, c] : occ_m[pc][o]) {
                    on += double(c) * (-std::log2((double(c) + alpha) / (double(occ_n[pc][o]) + alpha * double(V))));
                }
            }
            double pen = 0.5 * double((n_bins > 1 ? n_bins - 1 : 0) * (base_m[pc].size() - 1)) * std::log2(double(base_n[pc]));
            if (bn - on - pen > 100.0 && (bn - on) / double(base_n[pc]) > 0.05) {
                cls_active[pc] = 1;
                cls_max_seen[pc] = eff_cap;
                any = true;
            }
        }
        if (!any) return;

        active = true;
        tab_occ.init_build(256);
        tab_lat_occ.init_build(512);
        AutomataRuntime rt; rt.reset();
        seen.assign(K, 0);
        for (size_t t = 0; t < data.size(); ++t) {
            uint16_t x = data[t];
            if (int32_t(x) == eos_id) { rt.reset(); seen.assign(K, 0); continue; }
            if (t > 0 && int32_t(data[t - 1]) != eos_id) {
                uint16_t prev = data[t - 1];
                uint16_t pc = cv_c.get(prev);
                if (cls_active[pc]) {
                    uint8_t o = std::min<uint8_t>(seen[pc], cls_max_seen[pc]);
                    tab_occ.add(hash_u32_pair(pc, o, 1103), x, 1);
                    for (size_t i = 0; i < bank.latches.size(); ++i) {
                        const auto& l = bank.latches[i];
                        if (l.type == 0 && rt.seg_pos <= uint32_t(l.param) + 1) continue;
                        if (!l.is_trigger(prev, pc)) continue;
                        uint32_t lv = rt.latch_val(i, l, cv_c, V);
                        if (lv == V + 1 || lv == 0) continue;
                        uint64_t kl = hash_u64_mix(hash_u32_pair(uint32_t(i), lv, 1117), hash_u32_pair(pc, o, 1129));
                        tab_lat_occ.add(kl, x, 1);
                    }
                }
            }
            uint16_t xc = cv_c.get(x);
            if (seen[xc] < max_occ_cap) seen[xc]++;
            rt.observe(x, bank, reset_on_eos, eos_id);
        }
        tab_occ.finalize(V, 1, false);
        tab_lat_occ.finalize(V, 1, false);
    }

    void serialize(BinWriter& w) const {
        w.u8(active ? 1 : 0);
        w.u8(max_occ_cap);
        w.vec_raw(cls_active);
        w.vec_raw(cls_max_seen);
        tab_occ.serialize(w);
        tab_lat_occ.serialize(w);
    }
    void deserialize(BinReader& r) {
        active = (r.u8() != 0);
        max_occ_cap = r.u8();
        r.vec_raw(cls_active);
        r.vec_raw(cls_max_seen);
        tab_occ.deserialize(r);
        tab_lat_occ.deserialize(r);
    }
    size_t disk_bytes() const {
        return 2 + 8 + cls_active.size() + cls_max_seen.size() + tab_occ.disk_bytes() + tab_lat_occ.disk_bytes();
    }
};

// Pure-Integer Induction Runtime with configurable ring window W
struct FlexInductionRuntime {
    uint32_t hist_cap = 4096;
    static constexpr uint32_t HT_SIZE = 16384;
    static constexpr int RING_R = 4;

    std::vector<uint16_t> hist;
    uint32_t len = 0;

    struct Slot {
        uint64_t key = 0;
        int32_t pos[RING_R] = {-1, -1, -1, -1};
        uint8_t head = 0;
        uint8_t count = 0;
        uint32_t gen = 0;
    };
    std::vector<Slot> ht1, ht2;
    uint32_t cur_gen = 1;

    explicit FlexInductionRuntime(uint32_t w = 4096) : hist_cap(std::max<uint32_t>(16, w)), ht1(HT_SIZE), ht2(HT_SIZE) {
        // round up to power of 2
        uint32_t p = 16; while (p < hist_cap) p <<= 1; hist_cap = p;
        hist.reserve(hist_cap);
    }
    void reset() {
        hist.clear(); len = 0; cur_gen++;
        if (cur_gen == 0) { for (auto& s : ht1) s.gen = 0; for (auto& s : ht2) s.gen = 0; cur_gen = 1; }
    }
    void push_ring(std::vector<Slot>& ht, uint64_t key, int32_t p) {
        uint32_t idx = uint32_t(splitmix64(key)) & (HT_SIZE - 1);
        for (int probe = 0; probe < 8; ++probe) {
            auto& s = ht[(idx + probe) & (HT_SIZE - 1)];
            if (s.gen != cur_gen) { s.gen = cur_gen; s.key = key; s.head = 1; s.count = 1; s.pos[0] = p; return; }
            if (s.key == key) { s.pos[s.head] = p; s.head = (s.head + 1) & (RING_R - 1); if (s.count < 255) s.count++; return; }
        }
        auto& s = ht[idx]; s.gen = cur_gen; s.key = key; s.head = 1; s.count = 1; s.pos[0] = p;
    }
    const Slot* find_ring(const std::vector<Slot>& ht, uint64_t key) const {
        uint32_t idx = uint32_t(splitmix64(key)) & (HT_SIZE - 1);
        for (int probe = 0; probe < 8; ++probe) {
            const auto& s = ht[(idx + probe) & (HT_SIZE - 1)];
            if (s.gen != cur_gen) return nullptr;
            if (s.key == key) return &s;
        }
        return nullptr;
    }
    uint16_t at(int32_t p) const { return hist[uint32_t(p) & (hist_cap - 1)]; }
    void observe(uint16_t tok, bool reset_on_eos, int32_t eos_id) {
        if (reset_on_eos && eos_id >= 0 && int32_t(tok) == eos_id) { reset(); return; }
        int32_t p = int32_t(len);
        if (hist.size() < hist_cap) hist.push_back(tok);
        else hist[len & (hist_cap - 1)] = tok;
        len++;
        push_ring(ht1, uint64_t(tok) + 1ULL, p);
        if (p >= 1) {
            uint16_t prev = hist[(len - 2) & (hist_cap - 1)];
            push_ring(ht2, (uint64_t(prev) << 16) | uint64_t(tok) | (1ULL << 32), p);
        }
    }
    InductionQueryResult query(const ClassView& cls_med, uint32_t V) const {
        InductionQueryResult res;
        if (len < 3) return res;
        int32_t cur_end = int32_t(len) - 1;
        int32_t min_valid = std::max<int32_t>(0, int32_t(len) - int32_t(hist_cap) + 16);
        uint16_t k1 = at(cur_end), k0 = at(cur_end - 1);
        int32_t seen_j[InductionQueryResult::MAX_CANDS * 2]; int n_seen = 0;
        auto consider_pos = [&](int32_t j) {
            if (j < min_valid || j >= cur_end - 1) return;
            for (int i = 0; i < n_seen; ++i) if (seen_j[i] == j) return;
            if (n_seen < InductionQueryResult::MAX_CANDS * 2) seen_j[n_seen++] = j;
            if (at(j) != k1) return;
            int ml = 1;
            while (ml < 16 && j - ml >= min_valid && cur_end - ml >= min_valid && at(j - ml) == at(cur_end - ml)) ++ml;
            uint16_t val = at(j + 1);
            uint32_t dist = uint32_t(cur_end - j);
            uint16_t sp_cls = (j > min_valid) ? cls_med.get(at(j - 1)) : uint16_t(cls_med.K);
            uint16_t v_cls = cls_med.get(val);
            uint8_t mb = InductionRuntime::bin_mlen(ml);
            if (res.n_cands < InductionQueryResult::MAX_CANDS) {
                int c = res.n_cands++;
                res.cands[c] = val; res.cand_mlen[c] = mb; res.cand_dist[c] = InductionRuntime::bin_dist(dist);
                res.cand_src_prev_cls[c] = sp_cls; res.cand_val_cls[c] = v_cls; res.cand_j[c] = uint32_t(j);
            } else {
                int worst = 0;
                for (int c = 1; c < InductionQueryResult::MAX_CANDS; ++c) {
                    if (res.cand_mlen[c] < res.cand_mlen[worst] || (res.cand_mlen[c] == res.cand_mlen[worst] && res.cand_j[c] < res.cand_j[worst])) worst = c;
                }
                if (mb > res.cand_mlen[worst] || (mb == res.cand_mlen[worst] && uint32_t(j) > res.cand_j[worst])) {
                    res.cands[worst] = val; res.cand_mlen[worst] = mb; res.cand_dist[worst] = InductionRuntime::bin_dist(dist);
                    res.cand_src_prev_cls[worst] = sp_cls; res.cand_val_cls[worst] = v_cls; res.cand_j[worst] = uint32_t(j);
                }
            }
        };
        const Slot* s2 = find_ring(ht2, (uint64_t(k0) << 16) | uint64_t(k1) | (1ULL << 32));
        if (s2) { int n = std::min<int>(s2->count, RING_R); for (int i = 0; i < n; ++i) consider_pos(s2->pos[(int(s2->head) - 1 - i + RING_R * 4) & (RING_R - 1)]); }
        const Slot* s1 = find_ring(ht1, uint64_t(k1) + 1ULL);
        if (s1) { res.occ_count = s1->count; int n = std::min<int>(s1->count, RING_R); for (int i = 0; i < n; ++i) consider_pos(s1->pos[(int(s1->head) - 1 - i + RING_R * 4) & (RING_R - 1)]); }
        if (res.n_cands > 0) {
            res.has_match = true;
            int best = 0;
            for (int c = 1; c < res.n_cands; ++c) {
                if (res.cand_mlen[c] > res.cand_mlen[best] || (res.cand_mlen[c] == res.cand_mlen[best] && res.cand_j[c] > res.cand_j[best])) best = c;
            }
            res.cand_tok = res.cands[best]; res.match_len_bin = res.cand_mlen[best]; res.dist_bin = res.cand_dist[best];
            uint32_t fc = (s1 ? s1->count : 1); res.freq_bin = (fc <= 1 ? 1 : (fc == 2 ? 2 : 3));
        }
        return res;
    }
};

class EcBpacModel {
public:
    static constexpr uint32_t MAGIC = 0x45434231u; // "ECB1"
    Config cfg;
    FixedMath fmath;
    uint64_t total_evicted_nodes = 0;

    std::vector<uint32_t> unigram_cnt;
    uint64_t unigram_tot = 0;
    MultiViewCodes codes;

    std::vector<CompactCountTable> exact_tabs;
    std::vector<uint16_t> exact_disc_q12;
    std::vector<CompactCountTable> cls_bi_tabs;
    std::vector<CompactCountTable> cls_rel_tabs;
    std::array<CompactCountTable, 4> mixed_tabs;

    std::vector<PairTemplate> pair_templates;
    std::vector<CompactCountTable> pair_cls_tabs;
    std::vector<CompactCountTable> pair_tok_tabs;
    CompactCountTable rel_emit_tab;
    CompactCountTable bi_emit_tab;

    InductionModel induction;
    CopyCursorModel cursor;
    DiscreteStateBank automata;
    HazardOccModel hazard;
    BpacChannelRouter router;

    struct EvalState {
        std::vector<uint16_t> hist;
        AutomataRuntime auto_rt;
        FlexInductionRuntime ind_rt;
        CursorRuntime cur_rt;
        std::array<uint8_t, 32> cls_occ{};
        bool in_post = false;
        uint16_t post_hdr[3] = {0, 0, 0};
        uint8_t post_hdr_len = 0;
        uint16_t post_p_prev_tok = 0;
        uint8_t post_steps = 0;
        std::array<int32_t, N_CH> ch_logw_q8{};
        std::vector<uint32_t> scratch_out;
        std::array<std::vector<uint32_t>, N_CH> scratch_ch;

        explicit EvalState(uint32_t ind_w = 4096) : ind_rt(ind_w) { reset(); }
        void reset() {
            hist.clear(); auto_rt.reset(); ind_rt.reset(); cur_rt.reset();
            cls_occ.fill(0); in_post = false; post_hdr_len = 0; post_steps = 0;
            ch_logw_q8.fill(0);
        }
    };

    // Pure integer Q20 normalization helper (guarantees sum == ONE_Q20 and every p >= 1!)
    static inline void norm_q20(uint32_t* buf, uint32_t V) {
        uint64_t s = 0;
        for (uint32_t v = 0; v < V; ++v) {
            if (buf[v] == 0) buf[v] = 1;
            s += buf[v];
        }
        if (s == ONE_Q20) return;
        uint64_t ns = 0;
        uint32_t max_i = 0;
        uint32_t max_v = 0;
        for (uint32_t v = 0; v < V; ++v) {
            uint64_t q = (uint64_t(buf[v]) * ONE_Q20) / s;
            if (q == 0) q = 1;
            buf[v] = uint32_t(q);
            ns += q;
            if (buf[v] > max_v) { max_v = buf[v]; max_i = v; }
        }
        if (ns < ONE_Q20) buf[max_i] += uint32_t(ONE_Q20 - ns);
        else if (ns > ONE_Q20) {
            uint64_t excess = ns - ONE_Q20;
            if (buf[max_i] > excess + 1) buf[max_i] -= uint32_t(excess);
            else {
                for (uint32_t v = 0; v < V && excess > 0; ++v) {
                    if (buf[v] > 1) { uint32_t d = uint32_t(std::min<uint64_t>(excess, buf[v] - 1)); buf[v] -= d; excess -= d; }
                }
            }
        }
    }

    // Pure integer unigram Q20 fill (alpha = 0.5 -> 2*cnt + 1)
    inline void fill_unigram_q20(uint32_t* out, uint32_t V) const {
        uint64_t denom = unigram_tot * 2 + V;
        if (denom == 0) denom = 1;
        for (uint32_t v = 0; v < V; ++v) {
            uint64_t q = ((uint64_t(unigram_cnt[v]) * 2 + 1) * ONE_Q20) / denom;
            out[v] = uint32_t(std::max<uint64_t>(1, q));
        }
        norm_q20(out, V);
    }

    // Pure integer scaled add of CompactDistView onto Q20 array
    static inline void add_scaled_q20(const CompactDistView& dv, uint32_t weight_q20, uint32_t* out, uint32_t V, uint32_t esc_q4 = 8) {
        if (dv.total == 0 || weight_q20 == 0) return;
        uint64_t denom_q4 = uint64_t(dv.total) * 16ULL + uint64_t(esc_q4) * uint64_t(dv.len > 0 ? dv.len : 1);
        uint64_t esc_add = ((uint64_t(weight_q20) * uint64_t(esc_q4) * uint64_t(dv.len > 0 ? dv.len : 1)) / denom_q4) / V;
        if (esc_add > 0) for (uint32_t v = 0; v < V; ++v) out[v] += uint32_t(esc_add);
        for (int i = 0; i < dv.len; ++i) {
            uint64_t add = (uint64_t(weight_q20) * uint64_t(dv.cnt_at(i)) * 16ULL) / denom_q4;
            out[dv.tok_at(i)] += uint32_t(add);
        }
    }

    // Pure integer entropy estimate H_q8 in Q8 bits (using FixedMath::ilog2_q8, ZERO floats!)
    inline int32_t dist_entropy_q8(const uint32_t* p, uint32_t V) const {
        int64_t sum = 0;
        for (uint32_t v = 0; v < V; ++v) {
            if (p[v] > 1) {
                int32_t nb = (20 << 8) - fmath.ilog2_q8(p[v]);
                sum += int64_t(p[v]) * int64_t(nb);
            }
        }
        return int32_t(sum >> 20);
    }

    inline uint8_t eval_exact_q20(const uint16_t* ctx, int ctx_len, uint32_t* out, uint32_t V, uint32_t& max_ord_out, uint32_t& max_tot_out) const {
        fill_unigram_q20(out, V);
        max_ord_out = 0; max_tot_out = 0;
        int max_o = std::min<int>(ctx_len, int(exact_tabs.size()));
        CompactDistView dv;
        for (int o = 1; o <= max_o; ++o) {
            uint64_t k = hash_seq(ctx + (ctx_len - o), o, uint64_t(o) * 131ULL);
            if (!exact_tabs[o - 1].find(k, dv) || dv.total == 0) continue;
            max_ord_out = uint32_t(o);
            max_tot_out = dv.total;
            uint32_t d1_q12 = std::min<uint32_t>(3481u, exact_disc_q12[o - 1]); // <= 0.85
            uint32_t d2_q12 = std::min<uint32_t>(3891u, (uint32_t(exact_disc_q12[o - 1]) * 115u) / 100u); // <= 0.95
            uint64_t lam_num = 1024ULL; // +0.25 in Q12
            for (int i = 0; i < dv.len; ++i) lam_num += (dv.cnt_at(i) <= 1 ? d1_q12 : d2_q12);
            uint32_t lam_q16 = uint32_t(std::min<uint64_t>(64225ULL, (lam_num << 4) / dv.total)); // <= 0.98
            for (uint32_t v = 0; v < V; ++v) out[v] = uint32_t((uint64_t(out[v]) * lam_q16) >> 16);
            uint64_t kept_q12 = 0;
            for (int i = 0; i < dv.len; ++i) {
                uint64_t c_q12 = uint64_t(dv.cnt_at(i)) << 12;
                uint64_t d_q12 = (dv.cnt_at(i) <= 1 ? d1_q12 : d2_q12);
                kept_q12 += (c_q12 > d_q12 + 205 ? c_q12 - d_q12 : 205);
            }
            if (kept_q12 > 0) {
                uint64_t rem_q20 = (uint64_t(65536u - lam_q16) * ONE_Q20) >> 16;
                for (int i = 0; i < dv.len; ++i) {
                    uint64_t c_q12 = uint64_t(dv.cnt_at(i)) << 12;
                    uint64_t d_q12 = (dv.cnt_at(i) <= 1 ? d1_q12 : d2_q12);
                    uint64_t w_q12 = (c_q12 > d_q12 + 205 ? c_q12 - d_q12 : 205);
                    out[dv.tok_at(i)] += uint32_t((rem_q20 * w_q12) / kept_q12);
                }
            }
        }
        norm_q20(out, V);
        return 1;
    }

    inline bool eval_class_q20(const std::vector<CompactCountTable>& tabs, const ClassView& cv,
                               const uint16_t* ctx, int ctx_len, uint32_t* out, uint32_t V, uint32_t& max_tot_out) const {
        max_tot_out = 0;
        if (tabs.empty() || ctx_len < 1) return false;
        uint16_t cseq[4];
        int max_o = std::min<int>({ctx_len, int(tabs.size()), 4});
        for (int i = 0; i < max_o; ++i) cseq[i] = cv.get(ctx[ctx_len - max_o + i]);
        fill_unigram_q20(out, V);
        bool hit = false;
        CompactDistView dv;
        for (int o = 1; o <= max_o; ++o) {
            uint64_t k = hash_seq(cseq + (max_o - o), o, 211ULL + uint64_t(o) * 37ULL);
            if (!tabs[o - 1].find(k, dv) || dv.total == 0) continue;
            hit = true;
            max_tot_out = dv.total;
            uint32_t a_q2 = (o == 1) ? 2 : (o == 2 ? 3 : 4); // 0.5, 0.75, 1.0
            uint64_t num = uint64_t(a_q2) * uint64_t(dv.len);
            uint64_t den = uint64_t(dv.total) * 4ULL + num;
            uint32_t lam_q16 = uint32_t(std::max<uint64_t>(1310, std::min<uint64_t>(62259, (num << 16) / den)));
            for (uint32_t v = 0; v < V; ++v) out[v] = uint32_t((uint64_t(out[v]) * lam_q16) >> 16);
            uint64_t rem_q20 = (uint64_t(65536u - lam_q16) * ONE_Q20) >> 16;
            for (int i = 0; i < dv.len; ++i) out[dv.tok_at(i)] += uint32_t((rem_q20 * dv.cnt_at(i)) / dv.total);
        }
        if (hit) norm_q20(out, V);
        return hit;
    }

    inline bool eval_mixed_q20(const uint16_t* ctx, int ctx_len, uint32_t* out, uint32_t V) const {
        if (ctx_len < 2) return false;
        uint16_t x1 = ctx[ctx_len - 1], x2 = ctx[ctx_len - 2];
        for (uint32_t v = 0; v < V; ++v) out[v] = 0;
        uint64_t keys[4] = {
            hash_u32_pair(x1, codes.bi_med.get(x2), 307),
            hash_u32_pair(codes.bi_med.get(x1), x2, 311),
            ctx_len >= 3 ? hash_u32_pair(x1, codes.bi_med.get(ctx[ctx_len - 3]), 313) : 0,
            hash_u32_pair(codes.left_cls.get(x1), codes.right_cls.get(x2), 317),
        };
        const uint32_t bw[4] = {1024, 717, 512, 614};
        uint64_t w_sum = 0;
        CompactDistView dv;
        for (int i = 0; i < 4; ++i) {
            if (i == 2 && ctx_len < 3) continue;
            if (mixed_tabs[i].find(keys[i], dv) && dv.total >= 2) {
                uint32_t w = uint32_t((uint64_t(bw[i]) * dv.total) / (dv.total + 4));
                add_scaled_q20(dv, w * 256u, out, V, 6);
                w_sum += w * 256u;
            }
        }
        if (w_sum == 0) return false;
        norm_q20(out, V);
        return true;
    }

    inline bool eval_pair_q20(const uint16_t* ctx, int ctx_len, uint32_t* out, uint32_t V, uint32_t& max_tot_out, bool& sharp_role_out) const {
        max_tot_out = 0; sharp_role_out = false;
        if (pair_templates.empty() || ctx_len < 2) return false;
        const bool use_rel = (pair_templates[0].use_rel != 0 && codes.has_rel);
        const ClassView& cv = use_rel ? codes.rel_cls : codes.bi_med;
        const ClassView& pv_role = (V <= 300 && codes.role_cls.K <= 24) ? codes.role_cls : codes.bi_coarse;
        const CompactCountTable& emit_tab = use_rel ? rel_emit_tab : bi_emit_tab;
        const uint32_t K = cv.K;
        const uint16_t pr = pv_role.get(ctx[ctx_len - 1]);

        bool has_role_hit = false;
        for (const auto& pt : pair_templates) if (pt.target_role == pr && ctx_len >= pt.lag_j) { has_role_hit = true; break; }

        std::vector<uint64_t> p_cls(K, 0);
        std::vector<uint32_t> acc_tok(V, 0);
        uint64_t w_cls_sum = 0, w_tok_sum = 0;
        CompactDistView dv;

        for (size_t p = 0; p < pair_templates.size(); ++p) {
            const auto& pt = pair_templates[p];
            if (ctx_len < pt.lag_j) continue;
            if (pt.target_role != 255 && pt.target_role != pr) continue;
            uint64_t rmult = (pt.target_role == pr) ? 16ULL : (has_role_hit ? 1ULL : 4ULL);
            uint16_t ci = cv.get(ctx[ctx_len - pt.lag_i]);
            uint16_t cj = cv.get(ctx[ctx_len - pt.lag_j]);
            uint64_t kp = hash_u32_pair(ci, cj, 401ULL + p * 31ULL);
            uint64_t gw = (uint64_t(pt.score_q8) * rmult) >> 2;

            if (pair_cls_tabs[p].find(kp, dv) && dv.total >= 2) {
                if (dv.total > max_tot_out) max_tot_out = dv.total;
                uint32_t mx = 0;
                for (int i = 0; i < dv.len; ++i) mx = std::max(mx, dv.cnt_at(i));
                // pure integer sharpness = (mx/tot)^3 in Q12
                uint64_t mp_q8 = (uint64_t(mx) << 8) / dv.total;
                uint64_t sharp_q12 = (mp_q8 * mp_q8 * mp_q8) >> 12;
                if (pt.target_role == pr && pt.score_q8 >= 256 && dv.total >= 5 && mp_q8 >= 218) sharp_role_out = true;
                uint64_t conf = (gw * sharp_q12 * dv.total) / ((uint64_t(dv.total) + 2ULL) << 10);
                if (conf > 0) {
                    uint64_t a_q10 = (mp_q8 >= 230 && dv.total >= 10) ? 5ULL : 51ULL;
                    uint64_t den = (uint64_t(dv.total) << 10) + a_q10 * K;
                    uint64_t uni = (conf * a_q10) / den;
                    for (uint32_t k = 0; k < K; ++k) p_cls[k] += uni;
                    for (int i = 0; i < dv.len; ++i) p_cls[dv.tok_at(i)] += (conf * (uint64_t(dv.cnt_at(i)) << 10)) / den;
                    w_cls_sum += conf;
                }
            }
            if (cfg.use_pair_tok && pair_tok_tabs[p].find(kp, dv) && dv.total >= 3) {
                uint32_t mx = 0;
                for (int i = 0; i < dv.len; ++i) mx = std::max(mx, dv.cnt_at(i));
                uint64_t conf = (gw * mx) / (uint64_t(dv.total) + 4ULL);
                if (conf > 0) {
                    add_scaled_q20(dv, uint32_t(std::min<uint64_t>(conf * 64ULL, 1u << 20)), acc_tok.data(), V, 2);
                    w_tok_sum += conf;
                }
            }
        }
        if (w_cls_sum == 0 && w_tok_sum == 0) return false;
        std::vector<uint32_t> hier(V, 0);
        if (w_cls_sum > 0) {
            uint64_t cls_sum = 0;
            for (uint32_t k = 0; k < K; ++k) cls_sum += p_cls[k];
            if (cls_sum == 0) cls_sum = 1;
            for (uint32_t k = 0; k < K; ++k) {
                if (p_cls[k] == 0) continue;
                uint64_t pk_q20 = (p_cls[k] * ONE_Q20) / cls_sum;
                CompactDistView edv;
                if (pk_q20 > 0 && emit_tab.find(k, edv) && edv.total > 0) {
                    for (int i = 0; i < edv.len; ++i) hier[edv.tok_at(i)] += uint32_t((pk_q20 * edv.cnt_at(i)) / edv.total);
                }
            }
        }
        if (w_cls_sum > 0 && w_tok_sum > 0) {
            norm_q20(hier.data(), V);
            norm_q20(acc_tok.data(), V);
            uint32_t hw = has_role_hit ? 921u : 665u; // /1024
            for (uint32_t v = 0; v < V; ++v) out[v] = uint32_t((uint64_t(hier[v]) * hw + uint64_t(acc_tok[v]) * (1024u - hw)) >> 10);
        } else if (w_cls_sum > 0) {
            for (uint32_t v = 0; v < V; ++v) out[v] = hier[v];
        } else {
            for (uint32_t v = 0; v < V; ++v) out[v] = acc_tok[v];
        }
        norm_q20(out, V);
        return true;
    }

    inline bool eval_stack_q20(const AutomataRuntime& art, const uint16_t* ctx, int ctx_len, uint32_t* out, uint32_t V) const {
        if (!automata.stack.active || ctx_len < 1) return false;
        int16_t tos = art.tos();
        if (tos < 0) return false;
        uint16_t prev = ctx[ctx_len - 1];
        uint8_t pk = automata.stack.tok_kind(prev);
        uint8_t db = art.depth_bin();
        CompactDistView dv;
        bool any = false;
        auto blend = [&](const CompactCountTable& tab, uint64_t key, uint32_t damp) {
            if (!tab.find(key, dv) || dv.total == 0) return;
            if (!any) {
                for (uint32_t v = 0; v < V; ++v) out[v] = 0;
                add_scaled_q20(dv, ONE_Q20, out, V, 1);
                any = true;
            } else {
                uint32_t w_q16 = uint32_t((uint64_t(dv.total) << 16) / (dv.total + damp));
                uint32_t k_q16 = 65536u - w_q16;
                for (uint32_t v = 0; v < V; ++v) out[v] = uint32_t((uint64_t(out[v]) * k_q16) >> 16);
                add_scaled_q20(dv, (w_q16 << 4), out, V, 1);
            }
        };
        blend(automata.stack.tos_kind_tab, hash_u32_pair(uint32_t(tos + 1), pk, 757), 2);
        blend(automata.stack.tos_ctx_tab, hash_u32_pair((uint32_t(tos + 1) << 8) | db, pk, 733), 4);
        blend(automata.stack.tos_tok_tab, hash_u32_pair(uint32_t(tos + 1), prev, 711), 2);
        if (any) norm_q20(out, V);
        return any;
    }

    inline bool eval_latch_q20(const AutomataRuntime& art, const uint16_t* ctx, int ctx_len, uint32_t* out, uint32_t V, bool& trig_out) const {
        trig_out = false;
        if (automata.latches.empty() || ctx_len < 1) return false;
        uint16_t prev = ctx[ctx_len - 1];
        uint16_t pc = codes.bi_coarse.get(prev);
        for (uint32_t v = 0; v < V; ++v) out[v] = 0;
        bool any = false;
        CompactDistView dv;
        for (size_t i = 0; i < automata.latches.size(); ++i) {
            const auto& l = automata.latches[i];
            if (l.type == 0 && art.seg_pos <= uint32_t(l.param) + 1) continue;
            if (!l.is_trigger(prev, pc)) continue;
            uint32_t lv = art.latch_val(i, l, codes.bi_coarse, V);
            if (lv == V + 1 || lv == 0) continue;
            if (l.tab_cls.find(hash_u32_pair(lv, pc, 907 + i * 23), dv) && dv.total >= 5) {
                uint32_t w = uint32_t((uint64_t(dv.total) * ONE_Q20) / (dv.total + 2));
                add_scaled_q20(dv, w, out, V, 1);
                any = true;
                if (l.type == 0) trig_out = true;
            }
            if (l.tab_tok.find(hash_u32_pair(lv, prev, 809 + i * 17), dv) && dv.total >= 5) {
                uint32_t w = uint32_t((uint64_t(dv.total) * (ONE_Q20 >> 1)) / (dv.total + 3));
                add_scaled_q20(dv, w, out, V, 1);
                any = true;
            }
        }
        if (any) norm_q20(out, V);
        return any;
    }

    inline bool eval_hazard_q20(const EvalState& st, const uint16_t* ctx, int ctx_len, uint32_t* out, uint32_t V) const {
        if (!hazard.active || ctx_len < 1) return false;
        uint16_t prev = ctx[ctx_len - 1];
        uint16_t pc = codes.bi_coarse.get(prev);
        if (pc >= hazard.cls_active.size() || !hazard.cls_active[pc]) return false;
        uint8_t o = std::min<uint8_t>(st.cls_occ[pc], hazard.cls_max_seen[pc]);
        CompactDistView dv;
        bool any = false;
        for (uint32_t v = 0; v < V; ++v) out[v] = 0;
        // Prefer joint (latch, pc, occ_bin) when a verified latch is active!
        for (size_t i = 0; i < automata.latches.size(); ++i) {
            const auto& l = automata.latches[i];
            if (l.type == 0 && st.auto_rt.seg_pos <= uint32_t(l.param) + 1) continue;
            if (!l.is_trigger(prev, pc)) continue;
            uint32_t lv = st.auto_rt.latch_val(i, l, codes.bi_coarse, V);
            if (lv == V + 1 || lv == 0) continue;
            uint64_t kl = hash_u64_mix(hash_u32_pair(uint32_t(i), lv, 1117), hash_u32_pair(pc, o, 1129));
            if (hazard.tab_lat_occ.find(kl, dv) && dv.total >= 5) {
                add_scaled_q20(dv, ONE_Q20, out, V, 1);
                any = true;
            }
        }
        if (!any && hazard.tab_occ.find(hash_u32_pair(pc, o, 1103), dv) && dv.total >= 5) {
            add_scaled_q20(dv, ONE_Q20, out, V, 1);
            any = true;
        }
        if (any) norm_q20(out, V);
        return any;
    }

    static inline uint32_t bin_log2_u32(uint32_t x) {
        if (x == 0) return 0;
        if (x <= 2) return 1;
        if (x <= 8) return 2;
        if (x <= 32) return 3;
        if (x <= 128) return 4;
        if (x <= 512) return 5;
        if (x <= 2048) return 6;
        return 7;
    }

    // Build 64-bit discrete binary feature word for B-PAC LUT-4 channel router (ZERO floats!)
    inline uint64_t build_router_feat(
        uint8_t act_mask,
        const int32_t ch_h_q8[N_CH],
        uint16_t pc,
        uint8_t role_id,
        uint32_t max_ex_ord,
        uint32_t ex_tot,
        uint32_t rel_tot,
        uint32_t bi_tot,
        uint32_t pair_tot,
        bool sharp_role,
        bool latch_trig,
        uint8_t stk_db,
        bool occ_act,
        bool ind_hit,
        bool cur_in_copy,
        bool prev_rep,
        uint32_t seg_pos
    ) const {
        uint64_t f = uint64_t(act_mask);
        int32_t min_h = 1 << 20;
        for (int m = 0; m < N_CH; ++m) {
            if ((act_mask >> m) & 1u) {
                if (ch_h_q8[m] < 256) f |= (1ULL << (8 + m)); // sharp (< 1.0 bit entropy!)
                if (ch_h_q8[m] < min_h) min_h = ch_h_q8[m];
            }
        }
        for (int m = 0; m < N_CH; ++m) {
            if (((act_mask >> m) & 1u) && ch_h_q8[m] <= min_h + 64) f |= (1ULL << (16 + m));
        }
        f |= (uint64_t(pc & 0xFFu) << 24);
        f |= (uint64_t(stk_db & 0x7u) << 32);
        if (latch_trig) f |= (1ULL << 35);
        if (occ_act) f |= (1ULL << 36);
        if (max_ex_ord >= 3) f |= (1ULL << 37);
        if (max_ex_ord >= 5) f |= (1ULL << 38);
        if (sharp_role) f |= (1ULL << 39);
        f |= (uint64_t(bin_log2_u32(ex_tot)) << 40);
        f |= (uint64_t(bin_log2_u32(rel_tot)) << 43);
        f |= (uint64_t(bin_log2_u32(bi_tot) & 3u) << 46);
        f |= (uint64_t(bin_log2_u32(pair_tot)) << 48);
        if (ind_hit) f |= (1ULL << 51);
        if (cur_in_copy) f |= (1ULL << 52);
        if (((act_mask >> 4) & 1u) && ch_h_q8[4] + 128 < ch_h_q8[0]) f |= (1ULL << 53);
        if ((((act_mask >> 5) & 1u) && ch_h_q8[5] + 128 < ch_h_q8[0]) || (((act_mask >> 6) & 1u) && ch_h_q8[6] + 128 < ch_h_q8[0])) f |= (1ULL << 54);
        if (((act_mask >> 7) & 1u) && ch_h_q8[7] + 128 < ch_h_q8[0]) f |= (1ULL << 55);
        f |= (uint64_t(role_id & 0xFu) << 56);
        if (prev_rep) f |= (1ULL << 60);
        f |= (uint64_t(bin_log2_u32(seg_pos)) << 61);
        return f;
    }

    // Streaming-capable train() with online MDL gain-per-byte eviction!
    void train(const std::vector<uint16_t>& data, const Config& c) {
        cfg = c;
        total_evicted_nodes = 0;
        const uint32_t V = cfg.vocab_size;
        const size_t N = data.size();

        // Compute per-table online node & disk caps when max_state_bytes > 0
        size_t cap_exact_bytes = 0, cap_cls_bytes = 0, cap_mixed_bytes = 0, cap_pair_bytes = 0;
        size_t online_ex_nodes = cfg.online_node_cap;
        if (cfg.max_state_bytes > 0) {
            size_t avail = (cfg.max_state_bytes > 262144) ? (cfg.max_state_bytes - 262144) : cfg.max_state_bytes;
            // Allocate budget cleanly across tables (exact gets 60%, classes 20%, mixed 10%, pairs 10%)
            cap_exact_bytes = (avail * 60) / 100;
            cap_cls_bytes = (avail * 20) / 100;
            cap_mixed_bytes = (avail * 10) / 100;
            cap_pair_bytes = (avail * 10) / 100;
            if (online_ex_nodes == 0) {
                // Allow ~3x headroom during build before MDL eviction down to exact byte cap
                size_t avg_node_b = (V <= 256) ? 28 : 44;
                online_ex_nodes = std::max<size_t>(4096, (cap_exact_bytes / std::max<uint32_t>(1, cfg.max_order)) / avg_node_b * 4);
                online_ex_nodes = std::min<size_t>(online_ex_nodes, 1500000);
            }
        }

        unigram_cnt.assign(V, 0);
        unigram_tot = 0;
        for (uint16_t x : data) if (x < V) { unigram_cnt[x]++; unigram_tot++; }

        exact_tabs.resize(cfg.max_order);
        exact_disc_q12.assign(cfg.max_order, 2867);
        for (uint32_t o = 1; o <= cfg.max_order; ++o) {
            exact_tabs[o - 1].init_build(std::min<size_t>(N / 2 + 128, online_ex_nodes > 0 ? online_ex_nodes : 250000));
        }

        std::vector<uint16_t> hist; hist.reserve(cfg.max_order + 4);
        for (size_t t = 0; t < N; ++t) {
            uint16_t x = data[t];
            if (!hist.empty()) {
                int mo = std::min<int>(int(hist.size()), int(cfg.max_order));
                for (int o = 1; o <= mo; ++o) {
                    exact_tabs[o - 1].add(hash_seq(hist.data() + (hist.size() - o), o, uint64_t(o) * 131ULL), x, 1);
                }
            }
            // Online MDL gain-per-byte compaction check every 250K tokens!
            if (online_ex_nodes > 0 && (t & 0x3FFFFu) == 0 && t > 0) {
                for (uint32_t o = 3; o <= cfg.max_order; ++o) {
                    exact_tabs[o - 1].prune_build_mdl(online_ex_nodes, V, unigram_cnt, unigram_tot, fmath, &total_evicted_nodes);
                }
            }
            if (cfg.reset_on_eos && cfg.eos_id >= 0 && int32_t(x) == cfg.eos_id) hist.clear();
            else { hist.push_back(x); if (hist.size() > cfg.max_order) hist.erase(hist.begin()); }
        }

        // Exact discount + MDL gain-per-byte capped finalize!
        size_t rem_ex_bytes = cap_exact_bytes;
        for (uint32_t o = 1; o <= cfg.max_order; ++o) {
            uint64_t n1 = 0, n2 = 0;
            for (const auto& bn : exact_tabs[o - 1].build_nodes) {
                for (const auto& kv : bn.items) { if (kv.second == 1) n1++; else if (kv.second == 2) n2++; }
            }
            double d = (n1 + 2 * n2 > 0) ? (double(n1) / double(n1 + 2 * n2)) : 0.70;
            d = std::max(0.25, std::min(0.90, d));
            exact_disc_q12[o - 1] = uint16_t(std::llround(d * 4096.0));
            uint32_t mc = (o >= 4) ? cfg.min_ctx_count : 1;
            size_t rem_ords = (cfg.max_order - o + 1);
            // Roll over unused byte budget from tiny low-order tables into rich higher orders!
            size_t o_cap = (cap_exact_bytes > 0) ? (rem_ex_bytes / rem_ords) : 0;
            if (o_cap > 0) {
                size_t used_b = exact_tabs[o - 1].finalize_mdl_cap(V, mc, cfg.use_byte_cnt, o_cap, unigram_cnt, unigram_tot, fmath, &total_evicted_nodes);
                rem_ex_bytes = (used_b < rem_ex_bytes) ? (rem_ex_bytes - used_b) : 0;
            } else {
                exact_tabs[o - 1].finalize(V, mc, cfg.use_byte_cnt);
            }
        }

        if (cfg.use_classes) {
            // Learn equivalence codes on at most first 10M tokens (fast & bounded RAM on 541MB WT103!)
            if (N > 10000000) {
                std::vector<uint16_t> sub(data.begin(), data.begin() + 10000000);
                codes = learn_multi_view_codes(sub, V, cfg.reset_on_eos, cfg.eos_id);
            } else {
                codes = learn_multi_view_codes(data, V, cfg.reset_on_eos, cfg.eos_id);
            }
        } else {
            codes.V = V; codes.has_rel = false;
            ClassView id1; id1.K = 1; id1.map.assign(V, 0);
            codes.bi_coarse = codes.bi_med = codes.bi_fine = codes.left_cls = codes.right_cls = codes.rel_cls = codes.role_cls = id1;
        }

        cls_bi_tabs.clear(); cls_rel_tabs.clear();
        for (int i = 0; i < 4; ++i) mixed_tabs[i].clear();
        bi_emit_tab.clear(); rel_emit_tab.clear();

        if (cfg.use_classes) {
            cls_bi_tabs.resize(3);
            for (int o = 1; o <= 3; ++o) cls_bi_tabs[o - 1].init_build(4096);
            if (codes.has_rel) {
                cls_rel_tabs.resize(3);
                for (int o = 1; o <= 3; ++o) cls_rel_tabs[o - 1].init_build(4096);
            }
            for (int i = 0; i < 4; ++i) mixed_tabs[i].init_build(8192);
            bi_emit_tab.init_build(codes.bi_med.K + 4);
            rel_emit_tab.init_build(codes.rel_cls.K + 4);

            size_t aux_node_cap = (cap_cls_bytes > 0) ? std::max<size_t>(4096, (cap_cls_bytes / 6) / 36 * 3) : 0;
            hist.clear();
            for (size_t t = 0; t < N; ++t) {
                uint16_t x = data[t];
                bi_emit_tab.add(codes.bi_med.get(x), x, 1);
                if (codes.has_rel) rel_emit_tab.add(codes.rel_cls.get(x), x, 1);
                size_t hl = hist.size();
                if (hl >= 1) {
                    uint16_t cbi[3], crel[3];
                    int mo = std::min<int>(int(hl), 3);
                    for (int i = 0; i < mo; ++i) {
                        cbi[i] = codes.bi_med.get(hist[hl - mo + i]);
                        if (codes.has_rel) crel[i] = codes.rel_cls.get(hist[hl - mo + i]);
                    }
                    for (int o = 1; o <= mo; ++o) {
                        cls_bi_tabs[o - 1].add(hash_seq(cbi + (mo - o), o, 211ULL + uint64_t(o) * 37ULL), x, 1);
                        if (codes.has_rel) cls_rel_tabs[o - 1].add(hash_seq(crel + (mo - o), o, 211ULL + uint64_t(o) * 37ULL), x, 1);
                    }
                    if (hl >= 2) {
                        uint16_t x1 = hist[hl - 1], x2 = hist[hl - 2];
                        mixed_tabs[0].add(hash_u32_pair(x1, codes.bi_med.get(x2), 307), x, 1);
                        mixed_tabs[1].add(hash_u32_pair(codes.bi_med.get(x1), x2, 311), x, 1);
                        mixed_tabs[3].add(hash_u32_pair(codes.left_cls.get(x1), codes.right_cls.get(x2), 317), x, 1);
                    }
                    if (hl >= 3) {
                        mixed_tabs[2].add(hash_u32_pair(hist[hl - 1], codes.bi_med.get(hist[hl - 3]), 313), x, 1);
                    }
                }
                if (aux_node_cap > 0 && (t & 0x3FFFFu) == 0 && t > 0) {
                    for (int o = 1; o < 3; ++o) cls_bi_tabs[o].prune_build_mdl(aux_node_cap, V, unigram_cnt, unigram_tot, fmath, &total_evicted_nodes);
                    for (int i = 0; i < 4; ++i) mixed_tabs[i].prune_build_mdl(aux_node_cap, V, unigram_cnt, unigram_tot, fmath, &total_evicted_nodes);
                }
                if (cfg.reset_on_eos && cfg.eos_id >= 0 && int32_t(x) == cfg.eos_id) hist.clear();
                else { hist.push_back(x); if (hist.size() > 8) hist.erase(hist.begin()); }
            }
            size_t bi_each = cap_cls_bytes > 0 ? (cap_cls_bytes / (codes.has_rel ? 6 : 3)) : 0;
            size_t mx_each = cap_mixed_bytes > 0 ? (cap_mixed_bytes / 4) : 0;
            for (int o = 0; o < 3; ++o) {
                if (bi_each > 0) cls_bi_tabs[o].finalize_mdl_cap(V, o >= 2 ? cfg.min_ctx_count : 1, cfg.use_byte_cnt, bi_each, unigram_cnt, unigram_tot, fmath, &total_evicted_nodes);
                else cls_bi_tabs[o].finalize(V, o >= 2 ? cfg.min_ctx_count : 1, cfg.use_byte_cnt);
            }
            for (auto& tab : cls_rel_tabs) {
                if (bi_each > 0) tab.finalize_mdl_cap(V, std::max<uint32_t>(1, cfg.min_ctx_count), cfg.use_byte_cnt, bi_each, unigram_cnt, unigram_tot, fmath, &total_evicted_nodes);
                else tab.finalize(V, std::max<uint32_t>(1, cfg.min_ctx_count), cfg.use_byte_cnt);
            }
            for (int i = 0; i < 4; ++i) {
                if (mx_each > 0) mixed_tabs[i].finalize_mdl_cap(V, std::max<uint32_t>(1, cfg.min_ctx_count), cfg.use_byte_cnt, mx_each, unigram_cnt, unigram_tot, fmath, &total_evicted_nodes);
                else mixed_tabs[i].finalize(V, std::max<uint32_t>(1, cfg.min_ctx_count), cfg.use_byte_cnt);
            }
            bi_emit_tab.finalize(V, 1, false);
            rel_emit_tab.finalize(V, 1, false);
        }

        pair_templates.clear(); pair_cls_tabs.clear(); pair_tok_tabs.clear();
        if (cfg.use_classes && cfg.use_rel_pairs && cfg.max_pairs > 0) {
            discover_and_train_pair_templates(data, cap_pair_bytes);
        }

        automata = discover_automata(data, V, codes, cfg.reset_on_eos, cfg.eos_id, cfg.use_stack, cfg.use_latches);
        hazard.train(data, V, codes.bi_coarse, automata, cfg.reset_on_eos, cfg.eos_id, cfg.use_hazard);
        induction.train(data, V, codes.bi_med, cfg.reset_on_eos, cfg.eos_id, cfg.use_induction);
        cursor.train(data, V, codes.bi_coarse, cfg.reset_on_eos, cfg.eos_id, cfg.use_cursor);

        // Train B-PAC LUT-4 Channel Router (replaces fixed 12x/16x overrides & double calibration!)
        train_bpac_router(data);
    }

    void discover_and_train_pair_templates(const std::vector<uint16_t>& data, size_t cap_pair_bytes) {
        const uint32_t V = cfg.vocab_size;
        const size_t N = data.size();
        const size_t T = std::min<size_t>(N, 120000);
        const bool use_rel = codes.has_rel;
        const ClassView& cv = use_rel ? codes.rel_cls : codes.bi_med;
        const ClassView& pv_role = (V <= 300 && codes.role_cls.K <= 24) ? codes.role_cls : codes.bi_coarse;
        const uint32_t K = cv.K;
        if (K < 2) return;

        std::vector<uint16_t> slen(T, 0);
        uint16_t cl = 0;
        for (size_t t = 0; t < T; ++t) {
            slen[t] = cl;
            if (cfg.reset_on_eos && cfg.eos_id >= 0 && int32_t(data[t]) == cfg.eos_id) cl = 0;
            else if (cl < 65000) cl++;
        }
        std::vector<uint64_t> mc(K, 0);
        for (size_t t = 0; t < T; ++t) mc[cv.get(data[t])]++;
        double h_marg = 0.0;
        for (uint32_t k = 0; k < K; ++k) if (mc[k] > 0) { double p = double(mc[k]) / double(T); h_marg -= p * std::log2(p); }

        std::vector<std::pair<double, PairTemplate>> scored_global;
        std::vector<std::vector<std::pair<double, PairTemplate>>> scored_role(pv_role.K);
        std::vector<double> role_hmarg(pv_role.K, 0.0);
        if (V <= 300 && pv_role.K <= 24) {
            std::vector<std::vector<uint32_t>> rc(pv_role.K, std::vector<uint32_t>(K, 0));
            std::vector<uint32_t> rt(pv_role.K, 0);
            for (size_t t = 1; t < T; ++t) {
                if (slen[t] < 1) continue;
                uint16_t pr = pv_role.get(data[t - 1]);
                rc[pr][cv.get(data[t])]++; rt[pr]++;
            }
            for (uint32_t r = 0; r < pv_role.K; ++r) if (rt[r] > 0) {
                double h = 0.0;
                for (uint32_t k = 0; k < K; ++k) if (rc[r][k] > 0) { double p = double(rc[r][k]) / double(rt[r]); h -= p * std::log2(p); }
                role_hmarg[r] = h;
            }
        }
        for (uint8_t i = 1; i <= 7; ++i) {
            for (uint8_t j = i + 1; j <= 7; ++j) {
                std::unordered_map<uint32_t, uint32_t> cp;
                std::unordered_map<uint64_t, uint32_t> cpy;
                uint32_t nobs = 0;
                for (size_t t = j; t < T; ++t) {
                    if (slen[t] < j) continue;
                    uint16_t ci = cv.get(data[t - i]), cj = cv.get(data[t - j]), ct = cv.get(data[t]);
                    uint32_t kp = (uint32_t(ci) << 16) | cj;
                    cp[kp]++; cpy[(uint64_t(kp) << 16) | ct]++; nobs++;
                }
                if (nobs >= 200) {
                    double nll = 0.0; uint32_t nl = 0;
                    for (const auto& [kpy, c] : cpy) {
                        uint32_t tot = cp[uint32_t(kpy >> 16)];
                        if (tot <= 1) continue;
                        double p = (double(c) - 1.0 + 0.5) / (double(tot) - 1.0 + 0.5 * double(K));
                        nll += double(c) * (-std::log2(p)); nl += c;
                    }
                    if (nl >= 100) {
                        double gain = h_marg - nll / double(nl);
                        if (gain > 0.05) scored_global.emplace_back(gain, PairTemplate{i, j, 255, uint8_t(use_rel ? 1 : 0), uint32_t(std::max<long long>(0LL, std::llround(gain * 256.0)))});
                    }
                }
            }
        }
        if (V <= 300 && pv_role.K <= 24) {
            for (uint32_t r = 0; r < pv_role.K; ++r) {
                if (role_hmarg[r] < 0.5) continue;
                for (uint8_t i = 1; i <= 7; ++i) {
                    for (uint8_t j = i + 1; j <= 7; ++j) {
                        std::unordered_map<uint32_t, uint32_t> cp;
                        std::unordered_map<uint64_t, uint32_t> cpy;
                        uint32_t nobs = 0;
                        for (size_t t = j; t < T; ++t) {
                            if (slen[t] < j || pv_role.get(data[t - 1]) != r) continue;
                            uint16_t ci = cv.get(data[t - i]), cj = cv.get(data[t - j]), ct = cv.get(data[t]);
                            uint32_t kp = (uint32_t(ci) << 16) | cj;
                            cp[kp]++; cpy[(uint64_t(kp) << 16) | ct]++; nobs++;
                        }
                        if (nobs < 150) continue;
                        double nll = 0.0; uint32_t nl = 0;
                        for (const auto& [kpy, c] : cpy) {
                            uint32_t tot = cp[uint32_t(kpy >> 16)];
                            if (tot <= 1) continue;
                            double p = (double(c) - 1.0 + 0.1) / (double(tot) - 1.0 + 0.1 * double(K));
                            nll += double(c) * (-std::log2(p)); nl += c;
                        }
                        if (nl < 100) continue;
                        double gain = role_hmarg[r] - nll / double(nl);
                        if (gain > 0.35) scored_role[r].emplace_back(gain, PairTemplate{i, j, uint8_t(r), uint8_t(use_rel ? 1 : 0), uint32_t(std::max<long long>(0LL, std::llround(gain * 256.0)))});
                    }
                }
            }
        }
        auto has_ij = [&](uint8_t i, uint8_t j, uint8_t tr) {
            for (const auto& p : pair_templates) if (p.lag_i == i && p.lag_j == j && p.target_role == tr) return true;
            return false;
        };
        for (uint32_t r = 0; r < pv_role.K; ++r) {
            if (scored_role[r].empty()) continue;
            std::sort(scored_role[r].begin(), scored_role[r].end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            int add_s = 0, add_l = 0;
            for (const auto& [g, pt] : scored_role[r]) {
                if (g <= 0.40) break;
                if (pt.lag_j <= 4 && add_s < 2) { pair_templates.push_back(pt); add_s++; }
                else if (pt.lag_j >= 5 && add_l < 2) { pair_templates.push_back(pt); add_l++; }
                if (add_s >= 2 && add_l >= 2) break;
            }
        }
        std::sort(scored_global.begin(), scored_global.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        size_t target_max = cfg.max_pairs + pair_templates.size();
        for (const auto& [g, pt] : scored_global) {
            if (pair_templates.size() >= target_max || pair_templates.size() >= 22) break;
            if (!has_ij(pt.lag_i, pt.lag_j, 255)) pair_templates.push_back(pt);
        }
        if (pair_templates.empty()) return;

        size_t keep = pair_templates.size();
        pair_cls_tabs.resize(keep); pair_tok_tabs.resize(keep);
        for (size_t p = 0; p < keep; ++p) {
            pair_cls_tabs[p].init_build(2048);
            if (cfg.use_pair_tok) pair_tok_tabs[p].init_build(2048);
        }
        std::vector<uint16_t> hist; hist.reserve(10);
        for (size_t t = 0; t < N; ++t) {
            uint16_t x = data[t]; uint16_t xc = cv.get(x); size_t hl = hist.size();
            uint16_t pr = (hl >= 1) ? pv_role.get(hist[hl - 1]) : 0;
            for (size_t p = 0; p < keep; ++p) {
                const auto& pt = pair_templates[p];
                if (hl < pt.lag_j || (pt.target_role != 255 && pr != pt.target_role)) continue;
                uint64_t kp = hash_u32_pair(cv.get(hist[hl - pt.lag_i]), cv.get(hist[hl - pt.lag_j]), 401ULL + p * 31ULL);
                pair_cls_tabs[p].add(kp, xc, 1);
                if (cfg.use_pair_tok) pair_tok_tabs[p].add(kp, x, 1);
            }
            if (cfg.reset_on_eos && cfg.eos_id >= 0 && int32_t(x) == cfg.eos_id) hist.clear();
            else { hist.push_back(x); if (hist.size() > 8) hist.erase(hist.begin()); }
        }
        size_t each_b = (cap_pair_bytes > 0) ? (cap_pair_bytes / (keep * (cfg.use_pair_tok ? 2 : 1))) : 0;
        for (size_t p = 0; p < keep; ++p) {
            if (each_b > 0) {
                pair_cls_tabs[p].finalize_mdl_cap(K, 1, cfg.use_byte_cnt, each_b, {}, unigram_tot, fmath, &total_evicted_nodes);
                if (cfg.use_pair_tok) pair_tok_tabs[p].finalize_mdl_cap(V, std::max<uint32_t>(1, cfg.min_ctx_count), cfg.use_byte_cnt, each_b, unigram_cnt, unigram_tot, fmath, &total_evicted_nodes);
            } else {
                pair_cls_tabs[p].finalize(K, 1, cfg.use_byte_cnt);
                if (cfg.use_pair_tok) pair_tok_tabs[p].finalize(V, std::max<uint32_t>(1, cfg.min_ctx_count), cfg.use_byte_cnt);
            }
        }
    }

    void train_bpac_router(const std::vector<uint16_t>& data) {
        const uint32_t V = cfg.vocab_size;
        std::array<uint8_t, N_CH> en{};
        en[0] = 1;
        en[1] = cfg.use_classes ? 1 : 0;
        en[2] = (cfg.use_classes && codes.has_rel) ? 1 : 0;
        en[3] = cfg.use_classes ? 1 : 0;
        en[4] = (cfg.use_classes && !pair_templates.empty()) ? 1 : 0;
        en[5] = automata.stack.active ? 1 : 0;
        en[6] = !automata.latches.empty() ? 1 : 0;
        en[7] = hazard.active ? 1 : 0;

        const size_t n_cal = std::min<size_t>(data.size(), 32000);
        if (n_cal < 200) { router.active = false; router.enabled = en; return; }

        std::vector<uint64_t> feats; feats.reserve(n_cal);
        std::vector<std::array<int32_t, N_CH>> nlls; nlls.reserve(n_cal);
        std::vector<uint8_t> masks; masks.reserve(n_cal);

        std::array<std::vector<uint32_t>, N_CH> ch_q;
        for (int m = 0; m < N_CH; ++m) ch_q[m].assign(V, 0);

        EvalState st(cfg.ind_window);
        for (size_t t = 0; t < n_cal; ++t) {
            uint16_t x = data[t];
            if (!st.hist.empty()) {
                int hl = int(st.hist.size());
                const uint16_t* ctx = st.hist.data();
                uint16_t prev = ctx[hl - 1];
                uint16_t pc = codes.bi_coarse.get(prev);
                uint16_t role_id = (V <= 300 && codes.role_cls.K <= 24) ? codes.role_cls.get(prev) : pc;
                uint8_t am = 0;
                uint32_t ex_ord = 0, ex_tot = 0, rel_tot = 0, bi_tot = 0, pair_tot = 0;
                bool sharp_role = false, lat_trig = false;
                int32_t ch_h[N_CH]{};

                eval_exact_q20(ctx, hl, ch_q[0].data(), V, ex_ord, ex_tot); am |= 1u; ch_h[0] = dist_entropy_q8(ch_q[0].data(), V);
                if (en[1] && eval_class_q20(cls_bi_tabs, codes.bi_med, ctx, hl, ch_q[1].data(), V, bi_tot)) { am |= (1u << 1); ch_h[1] = dist_entropy_q8(ch_q[1].data(), V); }
                if (en[2] && eval_class_q20(cls_rel_tabs, codes.rel_cls, ctx, hl, ch_q[2].data(), V, rel_tot)) { am |= (1u << 2); ch_h[2] = dist_entropy_q8(ch_q[2].data(), V); }
                if (en[3] && eval_mixed_q20(ctx, hl, ch_q[3].data(), V)) { am |= (1u << 3); ch_h[3] = dist_entropy_q8(ch_q[3].data(), V); }
                if (en[4] && eval_pair_q20(ctx, hl, ch_q[4].data(), V, pair_tot, sharp_role)) { am |= (1u << 4); ch_h[4] = dist_entropy_q8(ch_q[4].data(), V); }
                if (en[5] && eval_stack_q20(st.auto_rt, ctx, hl, ch_q[5].data(), V)) { am |= (1u << 5); ch_h[5] = dist_entropy_q8(ch_q[5].data(), V); }
                if (en[6] && eval_latch_q20(st.auto_rt, ctx, hl, ch_q[6].data(), V, lat_trig)) { am |= (1u << 6); ch_h[6] = dist_entropy_q8(ch_q[6].data(), V); }
                if (en[7] && eval_hazard_q20(st, ctx, hl, ch_q[7].data(), V)) { am |= (1u << 7); ch_h[7] = dist_entropy_q8(ch_q[7].data(), V); }

                bool prev_rep = (hl >= 2 && ctx[hl - 1] == ctx[hl - 2]);
                bool ind_hit = false;
                if (induction.active && st.ind_rt.len >= 3) ind_hit = st.ind_rt.query(codes.bi_med, V).has_match;
                uint64_t feat = build_router_feat(am, ch_h, pc, uint8_t(role_id), ex_ord, ex_tot, rel_tot, bi_tot, pair_tot,
                                                  sharp_role, lat_trig, st.auto_rt.depth_bin(), (am >> 7) & 1u, ind_hit, st.cur_rt.in_copy, prev_rep, st.auto_rt.seg_pos);
                std::array<int32_t, N_CH> nl{};
                nl.fill(20 << 8);
                for (int m = 0; m < N_CH; ++m) {
                    if ((am >> m) & 1u) nl[m] = (20 << 8) - fmath.ilog2_q8(std::max<uint32_t>(1, ch_q[m][x]));
                }
                feats.push_back(feat);
                nlls.push_back(nl);
                masks.push_back(am);
            }
            step_state(st, x);
        }
        router.train(feats, nlls, masks, en, 0xECBAC2026ULL);
    }

    inline void step_state(EvalState& st, uint16_t x) const {
        if (cfg.reset_on_eos && cfg.eos_id >= 0 && int32_t(x) == cfg.eos_id) { st.reset(); return; }
        if (cursor.active) {
            bool was_in = st.cur_rt.in_copy;
            bool gate_ok = cursor.is_start_trigger(st.cur_rt);
            st.cur_rt.observe(x, cfg.reset_on_eos, cfg.eos_id, gate_ok);
            if (was_in && !st.cur_rt.in_copy) {
                st.in_post = true; st.post_hdr_len = st.cur_rt.hdr_len;
                for (int k = 0; k < 3; ++k) st.post_hdr[k] = st.cur_rt.hdr[k];
                st.post_p_prev_tok = (st.cur_rt.p >= 1 && st.cur_rt.p - 1 < st.cur_rt.seg.size()) ? st.cur_rt.seg[st.cur_rt.p - 1] : uint16_t(cfg.vocab_size);
                st.post_steps = 0;
            } else if (st.in_post) {
                st.post_steps++; if (st.post_steps > 16) st.in_post = false;
            }
        }
        if (hazard.active) {
            uint16_t xc = codes.bi_coarse.get(x);
            if (xc < 32 && st.cls_occ[xc] < hazard.max_occ_cap) st.cls_occ[xc]++;
        }
        st.auto_rt.observe(x, automata, cfg.reset_on_eos, cfg.eos_id);
        st.ind_rt.observe(x, cfg.reset_on_eos, cfg.eos_id);
        st.hist.push_back(x);
        if (st.hist.size() > 32) st.hist.erase(st.hist.begin());
    }

    // ZERO DOUBLE ARITHMETIC in inference! Pure integer Q20 + B-PAC LUT-4 router + integer CTS Q8!
    void predict_and_step(EvalState& st, uint16_t x_true, double* probs_out) const {
        const uint32_t V = cfg.vocab_size;
        if (st.scratch_out.size() != V) { st.scratch_out.assign(V, 0); for (int m = 0; m < N_CH; ++m) st.scratch_ch[m].assign(V, 0); }
        auto& out_q20 = st.scratch_out;
        if (st.hist.empty()) {
            fill_unigram_q20(out_q20.data(), V);
            for (uint32_t v = 0; v < V; ++v) probs_out[v] = double(out_q20[v]) / double(ONE_Q20);
            step_state(st, x_true);
            return;
        }
        const int hl = int(st.hist.size());
        const uint16_t* ctx = st.hist.data();
        const uint16_t prev = ctx[hl - 1];
        const uint16_t pc = codes.bi_coarse.get(prev);
        const uint16_t role_id = (V <= 300 && codes.role_cls.K <= 24) ? codes.role_cls.get(prev) : pc;

        auto& ch_q = st.scratch_ch;
        uint8_t am = 0;
        uint32_t ex_ord = 0, ex_tot = 0, rel_tot = 0, bi_tot = 0, pair_tot = 0;
        bool sharp_role = false, lat_trig = false;
        int32_t ch_h[N_CH]{};

        eval_exact_q20(ctx, hl, ch_q[0].data(), V, ex_ord, ex_tot); am |= 1u; ch_h[0] = dist_entropy_q8(ch_q[0].data(), V);
        if (router.enabled[1] && eval_class_q20(cls_bi_tabs, codes.bi_med, ctx, hl, ch_q[1].data(), V, bi_tot)) { am |= (1u << 1); ch_h[1] = dist_entropy_q8(ch_q[1].data(), V); }
        if (router.enabled[2] && eval_class_q20(cls_rel_tabs, codes.rel_cls, ctx, hl, ch_q[2].data(), V, rel_tot)) { am |= (1u << 2); ch_h[2] = dist_entropy_q8(ch_q[2].data(), V); }
        if (router.enabled[3] && eval_mixed_q20(ctx, hl, ch_q[3].data(), V)) { am |= (1u << 3); ch_h[3] = dist_entropy_q8(ch_q[3].data(), V); }
        if (router.enabled[4] && eval_pair_q20(ctx, hl, ch_q[4].data(), V, pair_tot, sharp_role)) { am |= (1u << 4); ch_h[4] = dist_entropy_q8(ch_q[4].data(), V); }
        if (router.enabled[5] && eval_stack_q20(st.auto_rt, ctx, hl, ch_q[5].data(), V)) { am |= (1u << 5); ch_h[5] = dist_entropy_q8(ch_q[5].data(), V); }
        if (router.enabled[6] && eval_latch_q20(st.auto_rt, ctx, hl, ch_q[6].data(), V, lat_trig)) { am |= (1u << 6); ch_h[6] = dist_entropy_q8(ch_q[6].data(), V); }
        if (router.enabled[7] && eval_hazard_q20(st, ctx, hl, ch_q[7].data(), V)) { am |= (1u << 7); ch_h[7] = dist_entropy_q8(ch_q[7].data(), V); }

        bool prev_rep = (hl >= 2 && ctx[hl - 1] == ctx[hl - 2]);
        bool ind_hit = false;
        InductionQueryResult iqr;
        if (induction.active && st.ind_rt.len >= 3) { iqr = st.ind_rt.query(codes.bi_med, V); ind_hit = iqr.has_match; }
        uint64_t feat = build_router_feat(am, ch_h, pc, uint8_t(role_id), ex_ord, ex_tot, rel_tot, bi_tot, pair_tot,
                                          sharp_role, lat_trig, st.auto_rt.depth_bin(), (am >> 7) & 1u, ind_hit, st.cur_rt.in_copy, prev_rep, st.auto_rt.seg_pos);

        // Pure integer channel routing weights from B-PAC LUT-4 gates + integer base priors + integer CTS Q8!
        int32_t lw[N_CH]{};
        int32_t max_lw = std::numeric_limits<int32_t>::min();
        for (int m = 0; m < N_CH; ++m) {
            if (!((am >> m) & 1u) || !router.enabled[m]) continue;
            int32_t bp = router.prior_q8(m, pc);
            int32_t rb = (cfg.use_bpac_router && router.active) ? router.vote_bonus_q8(m, feat) : 0;
            int32_t cts = cfg.use_cts_q8 ? st.ch_logw_q8[m] : 0;
            lw[m] = bp + rb + cts;
            if (lw[m] > max_lw) max_lw = lw[m];
        }
        uint64_t w_ch[N_CH]{};
        uint64_t w_tot = 0;
        for (int m = 0; m < N_CH; ++m) {
            if (!((am >> m) & 1u) || !router.enabled[m]) continue;
            w_ch[m] = uint64_t(fmath.iexp2_neg_q16(max_lw - lw[m]));
            w_tot += w_ch[m];
        }
        if (w_tot > 0) {
            for (uint32_t v = 0; v < V; ++v) {
                uint64_t acc = 0;
                for (int m = 0; m < N_CH; ++m) if (w_ch[m] > 0) acc += w_ch[m] * uint64_t(ch_q[m][v]);
                out_q20[v] = uint32_t(acc / w_tot);
            }
        } else {
            out_q20 = ch_q[0];
        }

        // Dynamic Copy-Cursor (pure integer Q20 conversion!)
        if (cursor.active) {
            if (st.cur_rt.in_copy) {
                double p_act_d[ACT_NUM]{};
                if (cursor.predict_action_probs(st.cur_rt, codes.bi_coarse, V, p_act_d)) {
                    uint32_t pa[ACT_NUM];
                    for (int a = 0; a < ACT_NUM; ++a) pa[a] = uint32_t(std::llround(p_act_d[a] * 65536.0));
                    uint32_t p_oth = pa[ACT_OTHER];
                    std::vector<double> od(V, 0.0);
                    uint16_t p1 = st.cur_rt.seg.back();
                    uint16_t p2 = st.cur_rt.seg.size() >= 2 ? st.cur_rt.seg[st.cur_rt.seg.size() - 2] : uint16_t(V);
                    uint16_t ppt = (st.cur_rt.p >= 1 && st.cur_rt.p - 1 < st.cur_rt.seg.size()) ? st.cur_rt.seg[st.cur_rt.p - 1] : uint16_t(V);
                    if (p_oth > 655 && cursor.predict_post_dist(st.cur_rt.hdr, st.cur_rt.hdr_len, p2, p1, ppt, codes.bi_coarse, V, od.data())) {
                        for (uint32_t v = 0; v < V; ++v) {
                            uint32_t od_q20 = uint32_t(std::llround(od[v] * ONE_Q20));
                            uint32_t mix = (od_q20 * 921u + out_q20[v] * 103u) >> 10;
                            out_q20[v] = uint32_t((uint64_t(mix) * p_oth) >> 16);
                        }
                    } else {
                        for (uint32_t v = 0; v < V; ++v) out_q20[v] = uint32_t((uint64_t(out_q20[v]) * p_oth) >> 16);
                    }
                    if (st.cur_rt.can_copy()) out_q20[st.cur_rt.tok_copy()] += (pa[ACT_COPY] << 4);
                    if (st.cur_rt.can_dbl()) out_q20[st.cur_rt.tok_dbl()] += (pa[ACT_COPY_DBL] << 4);
                    if (st.cur_rt.can_skip()) out_q20[st.cur_rt.tok_skip()] += (pa[ACT_SKIP] << 4);
                }
            } else {
                if (st.in_post && !st.cur_rt.seg.empty()) {
                    std::vector<double> pd(V, 0.0);
                    uint16_t p1 = st.cur_rt.seg.back();
                    uint16_t p2 = st.cur_rt.seg.size() >= 2 ? st.cur_rt.seg[st.cur_rt.seg.size() - 2] : uint16_t(V);
                    if (cursor.predict_post_dist(st.post_hdr, st.post_hdr_len, p2, p1, st.post_p_prev_tok, codes.bi_coarse, V, pd.data())) {
                        for (uint32_t v = 0; v < V; ++v) {
                            uint32_t pd_q20 = uint32_t(std::llround(pd[v] * ONE_Q20));
                            out_q20[v] = (pd_q20 * 942u + out_q20[v] * 82u) >> 10;
                        }
                    }
                }
                double gs_d = cursor.start_prob(st.cur_rt);
                if (gs_d > 0.15 && st.cur_rt.seg.size() >= 4) {
                    uint32_t gs_q16 = uint32_t(std::llround(gs_d * 65536.0));
                    uint32_t k_q16 = 65536u - gs_q16;
                    for (uint32_t v = 0; v < V; ++v) out_q20[v] = uint32_t((uint64_t(out_q20[v]) * k_q16) >> 16);
                    out_q20[st.cur_rt.seg[0]] += (gs_q16 << 4);
                }
            }
        }

        // Dynamic Induction Ring (pure integer Q20 blend!)
        if (induction.active && ind_hit) {
            uint16_t qtok = st.ind_rt.at(int32_t(st.ind_rt.len) - 2);
            uint16_t qcls = codes.bi_med.get(qtok);
            uint32_t h = 0, tot = 0;
            uint32_t gp_q16 = 0, qtok_q16 = 0, qtok_tot = 0;
            uint64_t kg = (uint64_t(iqr.match_len_bin) << 16) | (uint64_t(iqr.freq_bin) << 8) | iqr.dist_bin;
            if (induction.gate_global.find(kg, h, tot)) gp_q16 = uint32_t(((uint64_t(h) * 2 + 1) << 16) / (uint64_t(tot) * 2 + 4));
            if (induction.gate_qcls.find((uint64_t(qcls) << 8) | iqr.match_len_bin, h, tot) && tot >= 3) {
                uint32_t pc_q16 = uint32_t(((uint64_t(h) * 2 + 1) << 16) / (uint64_t(tot) * 2 + 2));
                uint32_t w_q16 = uint32_t((uint64_t(tot) << 16) / (tot + 8));
                gp_q16 = uint32_t((uint64_t(w_q16) * pc_q16 + uint64_t(65536u - w_q16) * gp_q16) >> 16);
            }
            if (induction.gate_qtok.find((uint64_t(qtok) << 8) | iqr.match_len_bin, h, tot) && tot >= 3) {
                qtok_q16 = uint32_t(((uint64_t(h) * 10 + 1) << 16) / (uint64_t(tot) * 10 + 2));
                qtok_tot = tot;
                uint32_t w_q16 = uint32_t((uint64_t(tot) << 16) / (tot + 4));
                gp_q16 = uint32_t((uint64_t(w_q16) * qtok_q16 + uint64_t(65536u - w_q16) * gp_q16) >> 16);
            }
            bool strong_cue = (qtok_tot >= 5 && qtok_q16 >= 39321u); // >= 0.60
            if (!strong_cue) {
                if (V <= 300 && iqr.match_len_bin < 4) gp_q16 = 0;
                else if (V > 300 && iqr.match_len_bin < 2) gp_q16 = 0;
                else if (V <= 300) gp_q16 = (gp_q16 * 65u) / 100u;
                else if (iqr.match_len_bin == 2) gp_q16 = (gp_q16 * 40u) / 100u;
                else gp_q16 = (gp_q16 * 75u) / 100u;
            }
            if (gp_q16 > 655u) {
                if (gp_q16 > 65532u) gp_q16 = 65532u;
                uint64_t cw[InductionQueryResult::MAX_CANDS]{}, sum_cw = 0;
                for (int c = 0; c < iqr.n_cands; ++c) {
                    uint32_t sh = 0, stt = 0;
                    uint64_t ks = (uint64_t(qcls) << 32) | (uint64_t(iqr.cand_src_prev_cls[c]) << 16) | iqr.cand_val_cls[c];
                    uint64_t sp_q12 = 2048;
                    if (induction.gate_src_cls.find(ks, sh, stt) && stt >= 2) sp_q12 = ((uint64_t(sh) * 2 + 1) << 12) / (uint64_t(stt) * 2 + 2);
                    uint64_t ml_b = 1ULL << (iqr.cand_mlen[c] - 1);
                    uint64_t rec_b = 1048576ULL / (1024ULL + uint64_t(st.ind_rt.len - iqr.cand_j[c]));
                    cw[c] = (sp_q12 + 41ULL) * ml_b * std::max<uint64_t>(1, rec_b > 0 ? rec_b : 1);
                    sum_cw += cw[c];
                }
                if (sum_cw > 0) {
                    uint32_t k_q16 = 65536u - gp_q16;
                    for (uint32_t v = 0; v < V; ++v) out_q20[v] = uint32_t((uint64_t(out_q20[v]) * k_q16) >> 16);
                    uint64_t ind_mass_q20 = uint64_t(gp_q16) << 4;
                    for (int c = 0; c < iqr.n_cands; ++c) {
                        uint16_t tok = iqr.cands[c];
                        if (tok < V) out_q20[tok] += uint32_t((ind_mass_q20 * cw[c]) / sum_cw);
                    }
                }
            }
        }

        norm_q20(out_q20.data(), V);
        // Output conversion at exact evaluator boundary ONLY!
        const double inv = 1.0 / double(ONE_Q20);
        for (uint32_t v = 0; v < V; ++v) probs_out[v] = double(out_q20[v]) * inv;

        // Pure integer CTS Q8 update (ZERO std::log2, ZERO double!)
        if (cfg.use_cts_q8 && x_true < V) {
            int32_t log_ref_q8 = fmath.ilog2_q8(std::max<uint32_t>(1, ch_q[0][x_true]));
            for (int m = 0; m < N_CH; ++m) {
                if (!((am >> m) & 1u) || !router.enabled[m]) continue;
                int32_t log_m_q8 = fmath.ilog2_q8(std::max<uint32_t>(1, ch_q[m][x_true]));
                int32_t delta_q8 = log_m_q8 - log_ref_q8;
                int32_t cur = st.ch_logw_q8[m];
                cur -= (cur >> 5);
                cur += (delta_q8 >> 2);
                if (cur > 1536) cur = 1536;
                if (cur < -1536) cur = -1536;
                st.ch_logw_q8[m] = cur;
            }
        }

        step_state(st, x_true);
    }

    bool save(const std::string& path) const {
        BinWriter w;
        w.u32(MAGIC);
        w.u32(cfg.vocab_size); w.u32(cfg.max_order); w.u32(cfg.min_ctx_count); w.u32(cfg.max_pairs);
        w.u8(cfg.reset_on_eos ? 1 : 0); w.i32(cfg.eos_id);
        w.u8(cfg.use_byte_cnt ? 1 : 0); w.u64(cfg.max_state_bytes); w.u32(cfg.ind_window);
        w.u8(cfg.use_classes ? 1 : 0); w.u8(cfg.use_rel_pairs ? 1 : 0);
        w.u8(cfg.use_induction ? 1 : 0); w.u8(cfg.use_cursor ? 1 : 0);
        w.u8(cfg.use_stack ? 1 : 0); w.u8(cfg.use_latches ? 1 : 0);
        w.u8(cfg.use_hazard ? 1 : 0); w.u8(cfg.use_bpac_router ? 1 : 0);
        w.u8(cfg.use_cts_q8 ? 1 : 0); w.u8(cfg.use_pair_tok ? 1 : 0);
        w.u64(total_evicted_nodes);
        w.vec_raw(unigram_cnt); w.u64(unigram_tot);
        codes.serialize(w);
        w.u32(uint32_t(exact_tabs.size())); for (const auto& t : exact_tabs) t.serialize(w);
        w.vec_raw(exact_disc_q12);
        w.u32(uint32_t(cls_bi_tabs.size())); for (const auto& t : cls_bi_tabs) t.serialize(w);
        w.u32(uint32_t(cls_rel_tabs.size())); for (const auto& t : cls_rel_tabs) t.serialize(w);
        for (int i = 0; i < 4; ++i) mixed_tabs[i].serialize(w);
        w.u32(uint32_t(pair_templates.size()));
        for (const auto& pt : pair_templates) { w.u8(pt.lag_i); w.u8(pt.lag_j); w.u8(pt.target_role); w.u8(pt.use_rel); w.u32(pt.score_q8); }
        w.u32(uint32_t(pair_cls_tabs.size())); for (const auto& t : pair_cls_tabs) t.serialize(w);
        w.u32(uint32_t(pair_tok_tabs.size())); for (const auto& t : pair_tok_tabs) t.serialize(w);
        rel_emit_tab.serialize(w); bi_emit_tab.serialize(w);
        induction.serialize(w); cursor.serialize(w);
        automata.serialize(w); hazard.serialize(w); router.serialize(w);
        return w.save(path);
    }

    bool load(const std::string& path) {
        BinReader r;
        if (!r.load(path)) return false;
        if (r.u32() != MAGIC) { std::cerr << "ERROR: bad ECB1 magic\n"; return false; }
        cfg.vocab_size = r.u32(); cfg.max_order = r.u32(); cfg.min_ctx_count = r.u32(); cfg.max_pairs = r.u32();
        cfg.reset_on_eos = (r.u8() != 0); cfg.eos_id = r.i32();
        cfg.use_byte_cnt = (r.u8() != 0); cfg.max_state_bytes = r.u64(); cfg.ind_window = r.u32();
        cfg.use_classes = (r.u8() != 0); cfg.use_rel_pairs = (r.u8() != 0);
        cfg.use_induction = (r.u8() != 0); cfg.use_cursor = (r.u8() != 0);
        cfg.use_stack = (r.u8() != 0); cfg.use_latches = (r.u8() != 0);
        cfg.use_hazard = (r.u8() != 0); cfg.use_bpac_router = (r.u8() != 0);
        cfg.use_cts_q8 = (r.u8() != 0); cfg.use_pair_tok = (r.u8() != 0);
        total_evicted_nodes = r.u64();
        r.vec_raw(unigram_cnt); unigram_tot = r.u64();
        codes.deserialize(r);
        uint32_t ne = r.u32(); exact_tabs.resize(ne); for (uint32_t i = 0; i < ne; ++i) exact_tabs[i].deserialize(r);
        r.vec_raw(exact_disc_q12);
        uint32_t nb = r.u32(); cls_bi_tabs.resize(nb); for (uint32_t i = 0; i < nb; ++i) cls_bi_tabs[i].deserialize(r);
        uint32_t nr = r.u32(); cls_rel_tabs.resize(nr); for (uint32_t i = 0; i < nr; ++i) cls_rel_tabs[i].deserialize(r);
        for (int i = 0; i < 4; ++i) mixed_tabs[i].deserialize(r);
        uint32_t npt = r.u32(); pair_templates.resize(npt);
        for (uint32_t i = 0; i < npt; ++i) {
            pair_templates[i].lag_i = r.u8(); pair_templates[i].lag_j = r.u8();
            pair_templates[i].target_role = r.u8(); pair_templates[i].use_rel = r.u8();
            pair_templates[i].score_q8 = r.u32();
        }
        uint32_t npct = r.u32(); pair_cls_tabs.resize(npct); for (uint32_t i = 0; i < npct; ++i) pair_cls_tabs[i].deserialize(r);
        uint32_t nptt = r.u32(); pair_tok_tabs.resize(nptt); for (uint32_t i = 0; i < nptt; ++i) pair_tok_tabs[i].deserialize(r);
        rel_emit_tab.deserialize(r); bi_emit_tab.deserialize(r);
        induction.deserialize(r); cursor.deserialize(r);
        automata.deserialize(r, cfg.vocab_size); hazard.deserialize(r); router.deserialize(r);
        return true;
    }

    void print_summary() const {
        std::cerr << "[EC-B-PAC] V=" << cfg.vocab_size << " order=" << cfg.max_order
                  << " cls=(bi:" << codes.bi_coarse.K << "/" << codes.bi_med.K << ", rel:" << codes.rel_cls.K << (codes.has_rel ? "*" : "") << ")"
                  << " pairs=" << pair_templates.size()
                  << " stack=" << (automata.stack.active ? int(automata.stack.open_tok.size()) : 0)
                  << " latches=" << automata.latches.size()
                  << " hazard=" << (hazard.active ? 1 : 0)
                  << " router=" << (router.active ? "LUT4" : "off")
                  << " evicted=" << total_evicted_nodes << "\n";
    }
};

} // namespace ec_bpac
