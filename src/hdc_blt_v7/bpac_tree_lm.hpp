#pragma once

#include "common.hpp"
#include "token_codes.hpp"
#include "hdc_sdm_lm.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <queue>
#include <vector>

namespace hdc_blt {

// B-PAC v6 Direct Discrete LUT-2 / LUT-4 Circuit LM with Hierarchical Huffman Tree Readout (Regime B2).
// Inspired by B-PAC (Cheng et al., Dec 2026, arXiv:2612.23184) — FIRST application to autoregressive LM!
//
// ZERO floating-point weights, ZERO Adam/SGD/backprop, ZERO hidden FP embeddings or FP lm_head!
// v6 Upgrades:
//   - True 16-bit LUT-4 Layer-1 gates (uint16_t truth table, 4 inputs -> native conjunctions!)
//   - Expanded 1024-bit pure binary causal context (4-token + XOR role-bound interactions
//     + optional pure-binary dynamic state pins: stack_top, MUX latch, binary CAM match!)
//   - Wider output vote popcount dynamic range (up to G2=255 -> 8-bit resolution per node!)
//   - Stripped honest serialization (NO unused unigram/cls_*/Z.w[1] bloat!) + full round-trip deserialize()!
//   - OpenMP parallel training across CPU cores!
struct BpacConfig {
    int k_local = 24;
    int k_wide = 48;
    int k_pair = 48;
    int n_l1 = 64;               // Layer-1 gates per internal Huffman node (max 64 for uint64_t bit-pack)
    int n_l2 = 127;              // Layer-2 output LUT-2 vote gates (odd; up to 255 for 8-bit dynamic range!)
    int sig_bits = 8;            // Tier-2 mode only
    int bpac_passes = 4;         // Exact bit-flip propagation + holdout stripe consolidation passes
    int max_node_samples = 16000;// Subsample cap per node
    int cand_trials = 16;        // Wire selection trials per L1 gate
    bool use_lut4 = true;        // True 16-bit LUT-4 Layer-1 gates (vs LUT-2)
    bool use_dyn_pins = false;   // Optional pure-binary dynamic routing pins (stack, latch, binary CAM)
    bool tier1_pure_bool = true; // Tier 1: ZERO counters at inference!
    int cam_window = 256;
    uint64_t seed = 1337;
};

struct Lut2Gate {
    uint16_t in0 = 0;
    uint16_t in1 = 0;
    uint8_t tt = 0;
    inline uint8_t eval(uint8_t a, uint8_t b) const {
        return static_cast<uint8_t>((tt >> ((a << 1) | b)) & 1);
    }
    void serialize(BinWriter& bw) const { bw.write(in0); bw.write(in1); bw.write(tt); }
    void deserialize(BinReader& br) { in0 = br.read<uint16_t>(); in1 = br.read<uint16_t>(); tt = br.read<uint8_t>(); }
};

struct Lut4Gate {
    uint16_t in[4] = {0, 0, 0, 0};
    uint16_t tt = 0; // 16-bit Boolean truth table!
    inline uint8_t eval_ctx(const uint64_t* ctx_words) const {
        int idx = static_cast<int>(
            (((ctx_words[in[0] >> 6] >> (in[0] & 63)) & 1ULL) << 3) |
            (((ctx_words[in[1] >> 6] >> (in[1] & 63)) & 1ULL) << 2) |
            (((ctx_words[in[2] >> 6] >> (in[2] & 63)) & 1ULL) << 1) |
            (((ctx_words[in[3] >> 6] >> (in[3] & 63)) & 1ULL))
        );
        return static_cast<uint8_t>((tt >> idx) & 1);
    }
    void serialize(BinWriter& bw) const {
        for (int k = 0; k < 4; ++k) bw.write(in[k]);
        bw.write(tt);
    }
    void deserialize(BinReader& br) {
        for (int k = 0; k < 4; ++k) in[k] = br.read<uint16_t>();
        tt = br.read<uint16_t>();
    }
};

struct BpacNodeCircuit {
    std::vector<Lut2Gate> l1_2; // used when !use_lut4
    std::vector<Lut4Gate> l1_4; // used when use_lut4
    std::vector<Lut2Gate> l2;   // output vote LUT-2 gates
    std::vector<uint16_t> kt_c0;
    std::vector<uint16_t> kt_c1;
    uint8_t default_vote = 0;

    void serialize(BinWriter& bw, bool use_lut4, bool tier1_pure_bool) const {
        if (use_lut4) {
            write_varint_b(bw, l1_4.size());
            for (const auto& g : l1_4) g.serialize(bw);
        } else {
            write_varint_b(bw, l1_2.size());
            for (const auto& g : l1_2) g.serialize(bw);
        }
        write_varint_b(bw, l2.size());
        for (const auto& g : l2) g.serialize(bw);
        bw.write(default_vote);
        if (!tier1_pure_bool) {
            bw.write_vec(kt_c0);
            bw.write_vec(kt_c1);
        }
    }

    void deserialize(BinReader& br, bool use_lut4, bool tier1_pure_bool) {
        l1_2.clear(); l1_4.clear(); l2.clear();
        if (use_lut4) {
            size_t n = static_cast<size_t>(read_varint_b(br));
            l1_4.resize(n);
            for (size_t i = 0; i < n; ++i) l1_4[i].deserialize(br);
        } else {
            size_t n = static_cast<size_t>(read_varint_b(br));
            l1_2.resize(n);
            for (size_t i = 0; i < n; ++i) l1_2[i].deserialize(br);
        }
        size_t n2 = static_cast<size_t>(read_varint_b(br));
        l2.resize(n2);
        for (size_t i = 0; i < n2; ++i) l2[i].deserialize(br);
        default_vote = br.read<uint8_t>();
        if (!tier1_pure_bool) {
            br.read_vec(kt_c0);
            br.read_vec(kt_c1);
        }
    }

    inline int eval_votes(const uint64_t* ctx_words, bool use_lut4, uint64_t& l1_mask) const {
        l1_mask = 0;
        if (use_lut4) {
            const int g1 = static_cast<int>(l1_4.size());
            for (int i = 0; i < g1; ++i) {
                if (l1_4[i].eval_ctx(ctx_words)) l1_mask |= (1ULL << i);
            }
        } else {
            const int g1 = static_cast<int>(l1_2.size());
            for (int i = 0; i < g1; ++i) {
                uint16_t i0 = l1_2[i].in0, i1 = l1_2[i].in1;
                uint8_t a = static_cast<uint8_t>((ctx_words[i0 >> 6] >> (i0 & 63)) & 1ULL);
                uint8_t b = static_cast<uint8_t>((ctx_words[i1 >> 6] >> (i1 & 63)) & 1ULL);
                if (l1_2[i].eval(a, b)) l1_mask |= (1ULL << i);
            }
        }
        int votes = 0;
        const int g2 = static_cast<int>(l2.size());
        for (int i = 0; i < g2; ++i) {
            uint8_t a = static_cast<uint8_t>((l1_mask >> l2[i].in0) & 1ULL);
            uint8_t b = static_cast<uint8_t>((l1_mask >> l2[i].in1) & 1ULL);
            votes += l2[i].eval(a, b);
        }
        return votes;
    }

    inline double predict_prob1(const uint64_t* ctx_words, bool use_lut4, bool tier1_pure_bool, int sig_bits) const {
        bool empty = use_lut4 ? l1_4.empty() : l1_2.empty();
        if (empty || l2.empty()) {
            return default_vote ? 0.90 : 0.10;
        }
        uint64_t l1_mask = 0;
        int votes = eval_votes(ctx_words, use_lut4, l1_mask);
        if (tier1_pure_bool) {
            // Fixed parameter-free KT/Laplace rational formula (ZERO counters, ZERO learned weights!)
            return (double(votes) + 0.5) / (double(l2.size()) + 1.0);
        } else {
            uint32_t mask = (1u << sig_bits) - 1u;
            uint32_t sig = static_cast<uint32_t>(l1_mask) & mask;
            uint32_t c0 = kt_c0[sig];
            uint32_t c1 = kt_c1[sig];
            double p_bool = (double(votes) + 0.5) / (double(l2.size()) + 1.0);
            if (c0 + c1 == 0) return p_bool;
            return (double(c1) + 0.5 * p_bool) / (double(c0 + c1) + 0.5);
        }
    }
};

struct BpacTreeLM {
    BpacConfig cfg;
    int V = 0;
    // Stripped compact binary token codebook: ONLY the 3 uint64_t blocks actually read by encode_context!
    //   [0] = B0 (local SimHash), [1] = B2 (equivalence class code), [2] = B3 (orthogonal ID)
    // ZERO unused unigram, cls_*, or B1 bytes serialized on disk!
    std::vector<std::array<uint64_t, 3>> z_min;

    // Optional pure-binary dynamic routing components (0 floats, 0 counters at inference!)
    StackAutomaton stack_auto;
    MuxLatchCell dyn_latch;
    std::vector<uint8_t> cls_loc_min; // saved only when use_dyn_pins && dyn_latch.active

    struct HNode {
        int32_t left = -1;
        int32_t right = -1;
        int32_t parent = -1;
        uint8_t is_right = 0;
    };
    std::vector<HNode> tree;
    int32_t root = -1;
    std::vector<std::vector<int32_t>> path_nodes;
    std::vector<std::vector<uint8_t>> path_bits;
    std::vector<BpacNodeCircuit> circuits;

    // 1024-bit pure binary causal context vector (16 x uint64_t)
    static constexpr int CTX_BITS = 1024;
    static constexpr int CTX_WORDS = 16;

    struct DynState {
        std::vector<int> buf;
        std::vector<int> stk;
        std::vector<int> last_pos1;
        int latch_val = -1;
        void init(int V_) {
            buf.clear(); buf.reserve(4096);
            stk.clear();
            last_pos1.assign(V_, -1);
            latch_val = -1;
        }
        void reset_seg() {
            for (int t : buf) last_pos1[t] = -1;
            buf.clear();
            stk.clear();
            latch_val = -1;
        }
        void observe(int tok, const BpacTreeLM& m) {
            int pos = static_cast<int>(buf.size());
            int prev = (pos > 0) ? buf[pos - 1] : -1;
            buf.push_back(tok);
            if (prev >= 0) last_pos1[prev] = pos - 1;
            if (m.cfg.use_dyn_pins) {
                if (m.stack_auto.active) {
                    int r = m.stack_auto.role[tok];
                    if (r > 0) stk.push_back(tok);
                    else if (r < 0 && !stk.empty() && m.stack_auto.role[stk.back()] == -r) stk.pop_back();
                }
                if (m.dyn_latch.active && !m.cls_loc_min.empty()) {
                    int cp = (prev >= 0) ? m.cls_loc_min[prev] : -1;
                    int cc = m.cls_loc_min[tok];
                    if (m.dyn_latch.fires(pos, cp, cc)) latch_val = tok;
                }
            }
        }
    };

    inline void encode_context(const DynState& st, std::array<uint64_t, CTX_WORDS>& out) const {
        out.fill(0);
        int nb = static_cast<int>(st.buf.size());
        if (nb >= 1) {
            const auto& z1 = z_min[st.buf[nb - 1]];
            out[0] = z1[0]; out[1] = z1[1]; out[2] = z1[2];
        }
        if (nb >= 2) {
            const auto& z1 = z_min[st.buf[nb - 1]];
            const auto& z2 = z_min[st.buf[nb - 2]];
            out[3] = z2[0]; out[4] = z2[1]; out[5] = z2[2];
            out[10] = z1[1] ^ rotl64(z2[1], 17);
            out[11] = z1[2] ^ rotl64(z2[2], 13);
        }
        if (nb >= 3) {
            const auto& z1 = z_min[st.buf[nb - 1]];
            const auto& z2 = z_min[st.buf[nb - 2]];
            const auto& z3 = z_min[st.buf[nb - 3]];
            out[6] = z3[1]; out[7] = z3[2];
            out[12] = z1[1] ^ rotl64(z2[1], 17) ^ rotl64(z3[1], 31);
        }
        if (nb >= 4) {
            const auto& z4 = z_min[st.buf[nb - 4]];
            out[8] = z4[1]; out[9] = z4[2];
        }
        if (cfg.use_dyn_pins) {
            // Pure binary dynamic pins (0 floats, 0 counters at inference!)
            if (stack_auto.active && !st.stk.empty()) {
                out[13] = z_min[st.stk.back()][2];
            }
            if (dyn_latch.active && st.latch_val >= 0) {
                out[14] = z_min[st.latch_val][1];
            }
            if (nb >= 1) {
                int last = st.buf[nb - 1];
                int p1 = st.last_pos1[last];
                if (p1 >= 0 && p1 < nb - 1 && (nb - 1 - p1) <= cfg.cam_window) {
                    int cand = st.buf[p1 + 1];
                    out[15] = (z_min[cand][2] & ~1ULL) | 1ULL; // LSB = pure binary cache-hit flag
                }
            }
        }
    }

    void build_huffman_tree(const std::vector<uint64_t>& uni) {
        tree.assign(2 * V - 1, HNode{});
        using PQItem = std::pair<uint64_t, int32_t>;
        std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;
        for (int v = 0; v < V; ++v) pq.emplace(uni[v] + 1, v);
        int32_t next_id = V;
        while (pq.size() > 1) {
            auto [w0, n0] = pq.top(); pq.pop();
            auto [w1, n1] = pq.top(); pq.pop();
            int32_t p = next_id++;
            tree[p].left = n0; tree[p].right = n1;
            tree[n0].parent = p; tree[n0].is_right = 0;
            tree[n1].parent = p; tree[n1].is_right = 1;
            pq.emplace(w0 + w1, p);
        }
        root = pq.top().second;
        rebuild_paths();
    }

    void rebuild_paths() {
        path_nodes.assign(V, {});
        path_bits.assign(V, {});
        for (int v = 0; v < V; ++v) {
            std::vector<int32_t> ns;
            std::vector<uint8_t> bs;
            int32_t cur = v;
            while (tree[cur].parent >= 0) {
                ns.push_back(tree[cur].parent - V);
                bs.push_back(tree[cur].is_right);
                cur = tree[cur].parent;
            }
            std::reverse(ns.begin(), ns.end());
            std::reverse(bs.begin(), bs.end());
            path_nodes[v] = std::move(ns);
            path_bits[v] = std::move(bs);
        }
    }

    void train_node_bpac(
        BpacNodeCircuit& c,
        const std::vector<std::array<uint64_t, CTX_WORDS>>& ctxs,
        const std::vector<uint8_t>& labels,
        uint64_t seed
    ) const {
        const int N = static_cast<int>(ctxs.size());
        if (N == 0) return;
        int ones = 0;
        for (uint8_t y : labels) ones += y;
        c.default_vote = (ones * 2 >= N) ? 1 : 0;
        if (N < 6 || ones == 0 || ones == N) {
            if (cfg.use_lut4) c.l1_4.assign(2, {{0, 1, 2, 3}, static_cast<uint16_t>(c.default_vote ? 0xFFFF : 0)});
            else c.l1_2.assign(2, {0, 1, static_cast<uint8_t>(c.default_vote ? 0xF : 0)});
            c.l2.assign(cfg.n_l2, {0, 1, static_cast<uint8_t>(c.default_vote ? 0xF : 0)});
            if (!cfg.tier1_pure_bool) {
                uint32_t ssz = 1u << cfg.sig_bits;
                c.kt_c0.assign(ssz, 0); c.kt_c1.assign(ssz, 0);
                c.kt_c0[0] = static_cast<uint16_t>(std::min(N - ones, 65535));
                c.kt_c1[0] = static_cast<uint16_t>(std::min(ones, 65535));
            }
            return;
        }

        const int N_tr = std::max(4, (N * 3) / 4);
        const int G1 = std::min(cfg.n_l1, 64);
        const int G2 = std::min(cfg.n_l2, 255);
        SplitMix64 rng(seed);

        // Compute integer covariance magnitude per input bit to screen informative pins
        std::array<int32_t, CTX_BITS> bit_score{}, b_c1{}, b_tot{};
        int32_t tr_ones = 0;
        for (int i = 0; i < N_tr; ++i) {
            uint8_t y = labels[i];
            tr_ones += y;
            for (int w = 0; w < CTX_WORDS; ++w) {
                uint64_t x = ctxs[i][w];
                while (x) {
                    int b = std::countr_zero(x);
                    int idx = (w << 6) | b;
                    b_tot[idx]++; b_c1[idx] += y;
                    x &= (x - 1);
                }
            }
        }
        std::vector<int> top_bits;
        top_bits.reserve(CTX_BITS);
        for (int b = 0; b < CTX_BITS; ++b) {
            int64_t cov = std::abs(int64_t(b_c1[b]) * N_tr - int64_t(tr_ones) * b_tot[b]);
            bit_score[b] = static_cast<int32_t>(cov / std::max(1, N_tr));
            if (b_tot[b] >= 2 && b_tot[b] <= N_tr - 2) top_bits.push_back(b);
        }
        if (top_bits.size() < 8) {
            top_bits.clear();
            for (int b = 0; b < CTX_BITS; ++b) top_bits.push_back(b);
        }
        std::sort(top_bits.begin(), top_bits.end(), [&](int a, int b) { return bit_score[a] > bit_score[b]; });
        int pool_sz = std::min<int>(static_cast<int>(top_bits.size()), 96);

        // Initialize Layer-1 gates (true 16-bit LUT-4 OR 4-bit LUT-2!) via exact bucket majority
        std::vector<uint64_t> l1_act(N, 0);
        if (cfg.use_lut4) {
            c.l1_4.resize(G1);
            for (int g = 0; g < G1; ++g) {
                int64_t best_acc = -1;
                Lut4Gate best_g{};
                for (int t = 0; t < cfg.cand_trials; ++t) {
                    Lut4Gate cand{};
                    // Mix top-ranked pins with diverse random picks across pool_sz
                    cand.in[0] = static_cast<uint16_t>(top_bits[(g + t * 5) % pool_sz]);
                    cand.in[1] = static_cast<uint16_t>(top_bits[rng() % pool_sz]);
                    cand.in[2] = static_cast<uint16_t>(top_bits[rng() % pool_sz]);
                    cand.in[3] = static_cast<uint16_t>(top_bits[rng() % pool_sz]);
                    int32_t c0[16]{}, c1[16]{};
                    for (int i = 0; i < N_tr; ++i) {
                        const auto& cw = ctxs[i];
                        int idx = static_cast<int>(
                            (((cw[cand.in[0] >> 6] >> (cand.in[0] & 63)) & 1ULL) << 3) |
                            (((cw[cand.in[1] >> 6] >> (cand.in[1] & 63)) & 1ULL) << 2) |
                            (((cw[cand.in[2] >> 6] >> (cand.in[2] & 63)) & 1ULL) << 1) |
                            (((cw[cand.in[3] >> 6] >> (cand.in[3] & 63)) & 1ULL)));
                        if (labels[i]) c1[idx]++; else c0[idx]++;
                    }
                    uint16_t tt = 0;
                    int64_t acc = 0;
                    for (int k = 0; k < 16; ++k) {
                        if (c1[k] >= c0[k]) { tt |= (1u << k); acc += c1[k]; }
                        else acc += c0[k];
                    }
                    cand.tt = tt;
                    if (acc > best_acc) { best_acc = acc; best_g = cand; }
                }
                c.l1_4[g] = best_g;
            }
        } else {
            c.l1_2.resize(G1);
            for (int g = 0; g < G1; ++g) {
                int64_t best_acc = -1;
                Lut2Gate best_g{};
                for (int t = 0; t < cfg.cand_trials; ++t) {
                    uint16_t i0 = static_cast<uint16_t>(top_bits[(g + t * 3 + (rng() & 3)) % pool_sz]);
                    uint16_t i1 = static_cast<uint16_t>(top_bits[rng() % pool_sz]);
                    int32_t c0[4]{}, c1[4]{};
                    for (int i = 0; i < N_tr; ++i) {
                        int idx = static_cast<int>((((ctxs[i][i0 >> 6] >> (i0 & 63)) & 1ULL) << 1) |
                                                   ((ctxs[i][i1 >> 6] >> (i1 & 63)) & 1ULL));
                        if (labels[i]) c1[idx]++; else c0[idx]++;
                    }
                    uint8_t tt = 0; int64_t acc = 0;
                    for (int k = 0; k < 4; ++k) {
                        if (c1[k] >= c0[k]) { tt |= (1u << k); acc += c1[k]; }
                        else acc += c0[k];
                    }
                    if (acc > best_acc) { best_acc = acc; best_g = {i0, i1, tt}; }
                }
                c.l1_2[g] = best_g;
            }
        }

        auto recompute_l1 = [&](int g) {
            uint64_t bit = 1ULL << g;
            if (cfg.use_lut4) {
                const auto& gt = c.l1_4[g];
                for (int i = 0; i < N; ++i) {
                    if (gt.eval_ctx(ctxs[i].data())) l1_act[i] |= bit; else l1_act[i] &= ~bit;
                }
            } else {
                const auto& gt = c.l1_2[g];
                for (int i = 0; i < N; ++i) {
                    uint8_t a = static_cast<uint8_t>((ctxs[i][gt.in0 >> 6] >> (gt.in0 & 63)) & 1ULL);
                    uint8_t b = static_cast<uint8_t>((ctxs[i][gt.in1 >> 6] >> (gt.in1 & 63)) & 1ULL);
                    if (gt.eval(a, b)) l1_act[i] |= bit; else l1_act[i] &= ~bit;
                }
            }
        };
        for (int g = 0; g < G1; ++g) recompute_l1(g);

        // Initialize Layer-2 output LUT-2 vote gates (up to 255 -> 8-bit dynamic range!)
        c.l2.resize(G2);
        for (int g = 0; g < G2; ++g) {
            uint16_t j0 = static_cast<uint16_t>(g % G1);
            uint16_t j1 = static_cast<uint16_t>((g * 5 + 3 + (g / G1) * 7) % G1);
            if (j0 == j1) j1 = static_cast<uint16_t>((j0 + 1) % G1);
            int32_t c0[4]{}, c1[4]{};
            for (int i = 0; i < N_tr; ++i) {
                int idx = static_cast<int>((((l1_act[i] >> j0) & 1ULL) << 1) | ((l1_act[i] >> j1) & 1ULL));
                if (labels[i]) c1[idx]++; else c0[idx]++;
            }
            uint8_t tt = 0;
            for (int k = 0; k < 4; ++k) if (c1[k] >= c0[k]) tt |= (1u << k);
            c.l2[g] = {j0, j1, tt};
        }

        // Exact binary log-loss table for vote counts [0..G2]
        std::vector<double> lloss1(G2 + 1), lloss0(G2 + 1);
        for (int v = 0; v <= G2; ++v) {
            double p1 = (double(v) + 0.5) / (double(G2) + 1.0);
            lloss1[v] = -std::log2(p1);
            lloss0[v] = -std::log2(1.0 - p1);
        }

        std::vector<int16_t> cur_votes(N, 0);
        auto recompute_votes = [&]() {
            for (int i = 0; i < N; ++i) {
                uint64_t act = l1_act[i];
                int16_t v = 0;
                for (int g = 0; g < G2; ++g) {
                    int idx = static_cast<int>((((act >> c.l2[g].in0) & 1ULL) << 1) | ((act >> c.l2[g].in1) & 1ULL));
                    v += static_cast<int16_t>((c.l2[g].tt >> idx) & 1);
                }
                cur_votes[i] = v;
            }
        };
        auto eval_holdout_loss = [&]() -> double {
            double nll = 0.0;
            int cnt = 0;
            for (int i = N_tr; i < N; ++i) {
                uint64_t act = l1_act[i];
                int v = 0;
                for (int g = 0; g < G2; ++g) {
                    int idx = static_cast<int>((((act >> c.l2[g].in0) & 1ULL) << 1) | ((act >> c.l2[g].in1) & 1ULL));
                    v += (c.l2[g].tt >> idx) & 1;
                }
                nll += labels[i] ? lloss1[v] : lloss0[v];
                cnt++;
            }
            return cnt ? (nll / cnt) : 1.0;
        };
        recompute_votes();
        double cur_ho = eval_holdout_loss();

        std::vector<std::vector<int>> fanout(G1);
        for (int g2 = 0; g2 < G2; ++g2) {
            fanout[c.l2[g2].in0].push_back(g2);
            if (c.l2[g2].in1 != c.l2[g2].in0) fanout[c.l2[g2].in1].push_back(g2);
        }

        // B-PAC Exact Bit-Flip Propagation + 16-bucket (LUT-4) / 4-bucket (LUT-2) Edit Scoring + Holdout Consolidation!
        for (int pass = 0; pass < cfg.bpac_passes; ++pass) {
            for (int g = 0; g < G1; ++g) {
                if (fanout[g].empty()) continue;
                double gain16[16]{};
                for (int i = 0; i < N_tr; ++i) {
                    uint64_t act = l1_act[i];
                    uint64_t fact = act ^ (1ULL << g);
                    int dv = 0;
                    for (int g2 : fanout[g]) {
                        int idx0 = static_cast<int>((((act >> c.l2[g2].in0) & 1ULL) << 1) | ((act >> c.l2[g2].in1) & 1ULL));
                        int idx1 = static_cast<int>((((fact >> c.l2[g2].in0) & 1ULL) << 1) | ((fact >> c.l2[g2].in1) & 1ULL));
                        dv += ((c.l2[g2].tt >> idx1) & 1) - ((c.l2[g2].tt >> idx0) & 1);
                    }
                    if (dv == 0) continue;
                    int v0 = cur_votes[i];
                    int v1 = std::clamp(v0 + dv, 0, G2);
                    double delta = (labels[i] ? (lloss1[v0] - lloss1[v1]) : (lloss0[v0] - lloss0[v1]));
                    int ab = 0;
                    if (cfg.use_lut4) {
                        const auto& cw = ctxs[i];
                        const auto& gt = c.l1_4[g];
                        ab = static_cast<int>(
                            (((cw[gt.in[0] >> 6] >> (gt.in[0] & 63)) & 1ULL) << 3) |
                            (((cw[gt.in[1] >> 6] >> (gt.in[1] & 63)) & 1ULL) << 2) |
                            (((cw[gt.in[2] >> 6] >> (gt.in[2] & 63)) & 1ULL) << 1) |
                            (((cw[gt.in[3] >> 6] >> (gt.in[3] & 63)) & 1ULL)));
                    } else {
                        const auto& gt = c.l1_2[g];
                        ab = static_cast<int>((((ctxs[i][gt.in0 >> 6] >> (gt.in0 & 63)) & 1ULL) << 1) |
                                              ((ctxs[i][gt.in1 >> 6] >> (gt.in1 & 63)) & 1ULL));
                    }
                    gain16[ab] += delta;
                }
                int nbk = cfg.use_lut4 ? 16 : 4;
                if (cfg.use_lut4) {
                    uint16_t old_tt = c.l1_4[g].tt, new_tt = old_tt;
                    for (int k = 0; k < nbk; ++k) if (gain16[k] > 1e-6) new_tt ^= (1u << k);
                    if (new_tt != old_tt) {
                        c.l1_4[g].tt = new_tt;
                        recompute_l1(g);
                        double ho = eval_holdout_loss();
                        if (ho + 1e-6 < cur_ho) { cur_ho = ho; recompute_votes(); }
                        else { c.l1_4[g].tt = old_tt; recompute_l1(g); }
                    }
                } else {
                    uint8_t old_tt = c.l1_2[g].tt, new_tt = old_tt;
                    for (int k = 0; k < nbk; ++k) if (gain16[k] > 1e-6) new_tt ^= (1u << k);
                    if (new_tt != old_tt) {
                        c.l1_2[g].tt = new_tt;
                        recompute_l1(g);
                        double ho = eval_holdout_loss();
                        if (ho + 1e-6 < cur_ho) { cur_ho = ho; recompute_votes(); }
                        else { c.l1_2[g].tt = old_tt; recompute_l1(g); }
                    }
                }
            }
            for (int g2 = 0; g2 < G2; ++g2) {
                uint8_t old_tt = c.l2[g2].tt;
                double bg[4]{};
                for (int i = 0; i < N_tr; ++i) {
                    uint64_t act = l1_act[i];
                    int ab = static_cast<int>((((act >> c.l2[g2].in0) & 1ULL) << 1) | ((act >> c.l2[g2].in1) & 1ULL));
                    int out_b = (old_tt >> ab) & 1;
                    int v0 = cur_votes[i];
                    int v1 = std::clamp(v0 + (out_b ? -1 : +1), 0, G2);
                    bg[ab] += (labels[i] ? (lloss1[v0] - lloss1[v1]) : (lloss0[v0] - lloss0[v1]));
                }
                uint8_t new_tt = old_tt;
                for (int ab = 0; ab < 4; ++ab) if (bg[ab] > 1e-6) new_tt ^= (1u << ab);
                if (new_tt != old_tt) {
                    c.l2[g2].tt = new_tt;
                    double ho = eval_holdout_loss();
                    if (ho + 1e-6 < cur_ho) { cur_ho = ho; recompute_votes(); }
                    else c.l2[g2].tt = old_tt;
                }
            }
        }

        if (!cfg.tier1_pure_bool) {
            uint32_t ssz = 1u << cfg.sig_bits;
            c.kt_c0.assign(ssz, 0); c.kt_c1.assign(ssz, 0);
            uint32_t mask = ssz - 1u;
            for (int i = 0; i < N; ++i) {
                uint32_t sig = static_cast<uint32_t>(l1_act[i]) & mask;
                if (labels[i]) { if (c.kt_c1[sig] < 65535) c.kt_c1[sig]++; }
                else { if (c.kt_c0[sig] < 65535) c.kt_c0[sig]++; }
            }
        }
    }

    void fit(const DataSet& ds) {
        TokenCodebook cb;
        cb.fit(ds, cfg.k_local, cfg.k_wide, cfg.k_pair, cfg.seed);
        V = cb.V;
        z_min.resize(V);
        for (int v = 0; v < V; ++v) {
            z_min[v][0] = cb.Z[v].w[0];
            z_min[v][1] = cb.Z[v].w[2];
            z_min[v][2] = cb.Z[v].w[3];
        }
        if (cfg.use_dyn_pins) {
            stack_auto.discover(ds);
            MuxLatchBank lb;
            lb.discover(ds, cb, 1);
            if (!lb.cells.empty()) {
                dyn_latch = lb.cells[0];
                cls_loc_min.resize(V);
                for (int v = 0; v < V; ++v) cls_loc_min[v] = static_cast<uint8_t>(cb.cls_local[v]);
            }
        }

        build_huffman_tree(cb.unigram);
        const int n_int = V - 1;
        circuits.assign(n_int, BpacNodeCircuit{});

        std::vector<std::vector<std::array<uint64_t, CTX_WORDS>>> node_ctx(n_int);
        std::vector<std::vector<uint8_t>> node_lbl(n_int);
        std::vector<uint32_t> node_seen(n_int, 0);
        SplitMix64 rng(cfg.seed ^ 0xBEEF1234ULL);

        DynState st;
        st.init(V);
        std::array<uint64_t, CTX_WORDS> ctx{};
        const size_t N = ds.tokens.size();
        for (size_t i = 0; i < N; ++i) {
            int tok = ds.tokens[i];
            if (i > 0 && ds.reset_on_eos && ds.tokens[i - 1] == ds.eos_id) st.reset_seg();
            if (!st.buf.empty()) {
                encode_context(st, ctx);
                const auto& pnodes = path_nodes[tok];
                const auto& pbits = path_bits[tok];
                for (size_t d = 0; d < pnodes.size(); ++d) {
                    int ni = pnodes[d];
                    uint32_t s = ++node_seen[ni];
                    if (static_cast<int>(node_ctx[ni].size()) < cfg.max_node_samples) {
                        node_ctx[ni].push_back(ctx);
                        node_lbl[ni].push_back(pbits[d]);
                    } else {
                        uint32_t r = static_cast<uint32_t>(rng() % s);
                        if (r < static_cast<uint32_t>(cfg.max_node_samples)) {
                            node_ctx[ni][r] = ctx;
                            node_lbl[ni][r] = pbits[d];
                        }
                    }
                }
            }
            st.observe(tok, *this);
        }

        // Parallel B-PAC training across CPU cores!
        #pragma omp parallel for schedule(dynamic)
        for (int ni = 0; ni < n_int; ++ni) {
            train_node_bpac(circuits[ni], node_ctx[ni], node_lbl[ni], cfg.seed ^ mix64(ni + 1));
            std::vector<std::array<uint64_t, CTX_WORDS>>().swap(node_ctx[ni]);
            std::vector<uint8_t>().swap(node_lbl[ni]);
        }
    }

    void predict_from_state(const DynState& st, std::vector<double>& out_p) const {
        out_p.assign(V, 0.0);
        std::array<uint64_t, CTX_WORDS> ctx{};
        encode_context(st, ctx);
        std::vector<double> node_mass(tree.size(), 0.0);
        node_mass[root] = 1.0;
        for (int32_t u = static_cast<int32_t>(tree.size()) - 1; u >= V; --u) {
            double m = node_mass[u];
            if (m <= 0.0) continue;
            double p1 = circuits[u - V].predict_prob1(ctx.data(), cfg.use_lut4, cfg.tier1_pure_bool, cfg.sig_bits);
            node_mass[tree[u].right] = m * p1;
            node_mass[tree[u].left]  = m * (1.0 - p1);
        }
        for (int v = 0; v < V; ++v) out_p[v] = node_mass[v];
        ensure_strict_probs(out_p);
    }

    EvalStats evaluate(const DataSet& ds) const {
        EvalStats est;
        DynState st;
        st.init(V);
        std::vector<double> probs(V);
        const size_t N = ds.tokens.size();
        for (size_t i = 0; i < N; ++i) {
            if (i > 0) {
                if (ds.reset_on_eos && ds.tokens[i - 1] == ds.eos_id) st.reset_seg();
                predict_from_state(st, probs);
                uint8_t m = ds.mask.empty() ? 0 : ds.mask[i];
                uint8_t s = ds.subtask.empty() ? 0 : ds.subtask[i];
                est.update(probs, ds.tokens[i], m, s);
            }
            st.observe(ds.tokens[i], *this);
        }
        return est;
    }

    bool verify_causality(int V_, int length = 32, int probe_pos = 16) const {
        SplitMix64 rng(77777);
        std::vector<int> a(length), b(length);
        for (int i = 0; i < length; ++i) a[i] = static_cast<int>(rng() % V_);
        b = a;
        for (int i = probe_pos; i < length; ++i) b[i] = (b[i] + 1 + static_cast<int>(rng() % std::max(V_ - 1, 1))) % V_;
        DynState sa, sb;
        sa.init(V); sb.init(V);
        std::vector<double> pa(V), pb(V);
        double max_diff = 0.0;
        for (int i = 0; i < length; ++i) {
            if (i > 0 && i <= probe_pos) {
                predict_from_state(sa, pa);
                predict_from_state(sb, pb);
                for (int v = 0; v < V; ++v) max_diff = std::max(max_diff, std::abs(pa[v] - pb[v]));
            }
            sa.observe(a[i], *this);
            sb.observe(b[i], *this);
        }
        return max_diff <= 1e-12;
    }

    // Stripped, honest disk serialization (NO unused unigram, cls_*, or B1!)
    void serialize(BinWriter& bw) const {
        bw.write(V);
        bw.write(cfg.use_lut4);
        bw.write(cfg.use_dyn_pins);
        bw.write(cfg.tier1_pure_bool);
        bw.write(cfg.sig_bits);
        bw.write(cfg.cam_window);
        bw.write_vec(z_min);
        if (cfg.use_dyn_pins) {
            stack_auto.serialize(bw);
            dyn_latch.serialize(bw);
            if (dyn_latch.active) bw.write_vec(cls_loc_min);
        }
        bw.write(root);
        write_varint_b(bw, tree.size());
        for (const auto& nd : tree) {
            bw.write(nd.left);
            bw.write(nd.right);
        }
        for (const auto& c : circuits) c.serialize(bw, cfg.use_lut4, cfg.tier1_pure_bool);
    }

    // True round-trip deserialize (guarantees reloaded-from-disk predictions match bit-for-bit!)
    void deserialize(BinReader& br) {
        V = br.read<int>();
        cfg.use_lut4 = br.read<bool>();
        cfg.use_dyn_pins = br.read<bool>();
        cfg.tier1_pure_bool = br.read<bool>();
        cfg.sig_bits = br.read<int>();
        cfg.cam_window = br.read<int>();
        br.read_vec(z_min);
        if (cfg.use_dyn_pins) {
            stack_auto.active = br.read<bool>();
            if (stack_auto.active) {
                br.read_vec(stack_auto.open_of);
                br.read_vec(stack_auto.close_of);
                stack_auto.role.assign(V, 0);
                for (size_t i = 0; i < stack_auto.open_of.size(); ++i) {
                    stack_auto.role[stack_auto.open_of[i]] = static_cast<int16_t>(i + 1);
                    stack_auto.role[stack_auto.close_of[i]] = -static_cast<int16_t>(i + 1);
                }
            }
            dyn_latch.active = br.read<bool>();
            dyn_latch.prev_cls = br.read<uint16_t>();
            dyn_latch.cur_cls = br.read<uint16_t>();
            if (dyn_latch.active) br.read_vec(cls_loc_min);
        }
        root = br.read<int32_t>();
        size_t nt = static_cast<size_t>(read_varint_b(br));
        tree.assign(nt, HNode{});
        for (size_t i = 0; i < nt; ++i) {
            tree[i].left = br.read<int32_t>();
            tree[i].right = br.read<int32_t>();
            if (tree[i].left >= 0) { tree[tree[i].left].parent = static_cast<int32_t>(i); tree[tree[i].left].is_right = 0; }
            if (tree[i].right >= 0) { tree[tree[i].right].parent = static_cast<int32_t>(i); tree[tree[i].right].is_right = 1; }
        }
        rebuild_paths();
        circuits.resize(V - 1);
        for (int i = 0; i < V - 1; ++i) circuits[i].deserialize(br, cfg.use_lut4, cfg.tier1_pure_bool);
    }
};

} // namespace hdc_blt
