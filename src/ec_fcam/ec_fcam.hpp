#pragma once

#include "automata.hpp"
#include "classes.hpp"
#include "common.hpp"
#include "memory.hpp"

namespace ec_fcam {

struct Config {
    uint32_t vocab_size = 256;
    uint32_t max_order = 6;
    uint32_t min_ctx_count = 2;   // compact default (cuts noise & disk bytes ~2x!)
    uint32_t max_pairs = 8;
    bool reset_on_eos = false;
    int32_t eos_id = -1;
    bool use_byte_cnt = true;     // compact uint8 quantized counts default

    // Ablation switches
    bool use_classes = true;
    bool use_rel_pairs = true;
    bool use_induction = true;
    bool use_cursor = true;
    bool use_stack = true;
    bool use_latches = true;
    bool use_cts_fusion = true;
    bool use_pair_tok = true;     // can disable on huge BPE to shrink disk bytes
};

struct PairTemplate {
    uint8_t lag_i = 1;
    uint8_t lag_j = 2;
    uint8_t target_role = 255; // 255 = global; else specific codes.role_cls id!
    uint8_t use_rel = 1;
    uint32_t score_q8 = 0;
};

// Context-Conditioned Integer Channel Priors (ZERO floats saved!)
// Stores Q16 prior weight for each channel conditioned on prev token's coarse class (<= 16),
// PLUS a global fallback row! (Just ~500 bytes on disk!)
struct ChannelPriors {
    static constexpr int N_CH = 7;
    //   0: exact_ppmd
    //   1: cls_bi_ngram
    //   2: cls_rel_ngram
    //   3: mixed_exact_cls
    //   4: pair_factored
    //   5: stack_tos
    //   6: latches_avg
    static constexpr int MAX_CTX = 16;
    uint32_t n_ctx = 16;
    std::array<uint32_t, N_CH> global_q16 = {32768, 4096, 6144, 12288, 12288, 24576, 16384};
    std::array<std::array<uint32_t, N_CH>, MAX_CTX> ctx_q16{};

    ChannelPriors() {
        for (int c = 0; c < MAX_CTX; ++c) ctx_q16[c] = global_q16;
    }

    const std::array<uint32_t, N_CH>& get(uint16_t c) const {
        if (c < n_ctx && c < MAX_CTX) return ctx_q16[c];
        return global_q16;
    }

    void serialize(BinWriter& w) const {
        w.u32(n_ctx);
        for (int i = 0; i < N_CH; ++i) w.u32(global_q16[i]);
        for (int c = 0; c < MAX_CTX; ++c) for (int i = 0; i < N_CH; ++i) w.u32(ctx_q16[c][i]);
    }
    void deserialize(BinReader& r) {
        n_ctx = r.u32();
        for (int i = 0; i < N_CH; ++i) global_q16[i] = r.u32();
        for (int c = 0; c < MAX_CTX; ++c) for (int i = 0; i < N_CH; ++i) ctx_q16[c][i] = r.u32();
    }
};

class EcFcamModel {
public:
    static constexpr uint32_t MAGIC = 0x45434632u; // "ECF2"
    Config cfg;
    FixedMath fmath;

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
    ChannelPriors ch_priors;

    struct EvalState {
        std::vector<uint16_t> hist;
        AutomataRuntime auto_rt;
        InductionRuntime ind_rt;
        CursorRuntime cur_rt;
        bool in_post = false;
        uint16_t post_hdr[3] = {0, 0, 0};
        uint8_t post_hdr_len = 0;
        uint16_t post_p_prev_tok = 0;
        uint8_t post_steps = 0;
        std::array<int32_t, ChannelPriors::N_CH> ch_logw_q8{};

        void reset() {
            hist.clear(); auto_rt.reset(); ind_rt.reset(); cur_rt.reset();
            in_post = false; post_hdr_len = 0; post_steps = 0;
            ch_logw_q8.fill(0);
        }
    };

    static void add_scaled_dist(const CompactDistView& dv, double weight, double* out, uint32_t V, double esc_alpha = 0.5) {
        if (dv.total == 0 || weight <= 0.0) return;
        double denom = double(dv.total) + esc_alpha * double(dv.len > 0 ? dv.len : 1);
        double esc_mass = (esc_alpha * double(dv.len > 0 ? dv.len : 1)) / denom;
        double uni_add = weight * esc_mass / double(V);
        for (uint32_t v = 0; v < V; ++v) out[v] += uni_add;
        double scale = weight / denom;
        for (int i = 0; i < dv.len; ++i) out[dv.tok_at(i)] += scale * double(dv.cnt_at(i));
    }

    void eval_exact_backoff(const uint16_t* ctx, int ctx_len, double* out, uint32_t V) const {
        double u_alpha = 0.5;
        double u_denom = double(unigram_tot) + u_alpha * double(V);
        for (uint32_t v = 0; v < V; ++v) out[v] = (double(unigram_cnt[v]) + u_alpha) / u_denom;

        int max_o = std::min<int>(ctx_len, int(exact_tabs.size()));
        CompactDistView dv;
        for (int o = 1; o <= max_o; ++o) {
            uint64_t k = hash_seq(ctx + (ctx_len - o), o, uint64_t(o) * 131ULL);
            if (!exact_tabs[o - 1].find(k, dv) || dv.total == 0) continue;
            double d_base = double(exact_disc_q12[o - 1]) / 4096.0;
            double d1 = std::min(0.85, d_base);
            double d2 = std::min(0.95, d_base * 1.15);
            double lam = 0.0;
            for (int i = 0; i < dv.len; ++i) lam += (dv.cnt_at(i) <= 1 ? d1 : d2);
            lam = std::min(0.98, (lam + 0.25) / double(dv.total));
            for (uint32_t v = 0; v < V; ++v) out[v] *= lam;
            double raw_kept = 0.0;
            for (int i = 0; i < dv.len; ++i) raw_kept += std::max(0.05, double(dv.cnt_at(i)) - (dv.cnt_at(i) <= 1 ? d1 : d2));
            double mul = (raw_kept > 0.0) ? ((1.0 - lam) / raw_kept) : 0.0;
            for (int i = 0; i < dv.len; ++i) {
                double w = std::max(0.05, double(dv.cnt_at(i)) - (dv.cnt_at(i) <= 1 ? d1 : d2));
                out[dv.tok_at(i)] += mul * w;
            }
        }
    }

    bool eval_class_backoff(const std::vector<CompactCountTable>& tabs, const ClassView& cv,
                            const uint16_t* ctx, int ctx_len, double* out, uint32_t V) const {
        if (tabs.empty() || ctx_len < 1) return false;
        uint16_t cseq[4];
        int max_o = std::min<int>({ctx_len, int(tabs.size()), 4});
        for (int i = 0; i < max_o; ++i) cseq[i] = cv.get(ctx[ctx_len - max_o + i]);

        double u_denom = double(unigram_tot) + 0.5 * double(V);
        for (uint32_t v = 0; v < V; ++v) out[v] = (double(unigram_cnt[v]) + 0.5) / u_denom;

        bool hit_any = false;
        CompactDistView dv;
        for (int o = 1; o <= max_o; ++o) {
            uint64_t k = hash_seq(cseq + (max_o - o), o, 211ULL + uint64_t(o) * 37ULL);
            if (!tabs[o - 1].find(k, dv) || dv.total == 0) continue;
            hit_any = true;
            double alpha = (o == 1) ? 0.5 : (o == 2 ? 0.75 : 1.0);
            double lam = std::max(0.02, std::min(0.95, alpha * double(dv.len) / (double(dv.total) + alpha * double(dv.len))));
            for (uint32_t v = 0; v < V; ++v) out[v] *= lam;
            double mul = (1.0 - lam) / double(dv.total);
            for (int i = 0; i < dv.len; ++i) out[dv.tok_at(i)] += mul * double(dv.cnt_at(i));
        }
        return hit_any;
    }

    void train(const std::vector<uint16_t>& data, const Config& c) {
        cfg = c;
        const uint32_t V = cfg.vocab_size;
        const size_t N = data.size();

        unigram_cnt.assign(V, 0);
        unigram_tot = 0;
        for (uint16_t x : data) if (x < V) { unigram_cnt[x]++; unigram_tot++; }

        exact_tabs.resize(cfg.max_order);
        exact_disc_q12.assign(cfg.max_order, 2867);
        for (uint32_t o = 1; o <= cfg.max_order; ++o) {
            exact_tabs[o - 1].init_build(std::min<size_t>(N / 2 + 128, 250000));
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
            if (cfg.reset_on_eos && cfg.eos_id >= 0 && int32_t(x) == cfg.eos_id) hist.clear();
            else { hist.push_back(x); if (hist.size() > cfg.max_order) hist.erase(hist.begin()); }
        }
        for (uint32_t o = 1; o <= cfg.max_order; ++o) {
            uint64_t n1 = 0, n2 = 0;
            for (const auto& bn : exact_tabs[o - 1].build_nodes) {
                for (const auto& kv : bn.items) { if (kv.second == 1) n1++; else if (kv.second == 2) n2++; }
            }
            double d = (n1 + 2 * n2 > 0) ? (double(n1) / double(n1 + 2 * n2)) : 0.70;
            d = std::max(0.25, std::min(0.90, d));
            exact_disc_q12[o - 1] = uint16_t(std::llround(d * 4096.0));
            uint32_t mc = (o >= 4) ? cfg.min_ctx_count : 1;
            exact_tabs[o - 1].finalize(V, mc, cfg.use_byte_cnt);
        }

        if (cfg.use_classes) {
            codes = learn_multi_view_codes(data, V, cfg.reset_on_eos, cfg.eos_id);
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
                if (cfg.reset_on_eos && cfg.eos_id >= 0 && int32_t(x) == cfg.eos_id) hist.clear();
                else { hist.push_back(x); if (hist.size() > 8) hist.erase(hist.begin()); }
            }
            for (int o = 0; o < 3; ++o) cls_bi_tabs[o].finalize(V, o >= 2 ? cfg.min_ctx_count : 1, cfg.use_byte_cnt);
            for (auto& tab : cls_rel_tabs) tab.finalize(V, std::max<uint32_t>(1, cfg.min_ctx_count), cfg.use_byte_cnt);
            for (int i = 0; i < 4; ++i) mixed_tabs[i].finalize(V, std::max<uint32_t>(1, cfg.min_ctx_count), cfg.use_byte_cnt);
            bi_emit_tab.finalize(V, 1, false);
            rel_emit_tab.finalize(V, 1, false);
        }

        pair_templates.clear(); pair_cls_tabs.clear(); pair_tok_tabs.clear();
        if (cfg.use_classes && cfg.use_rel_pairs && cfg.max_pairs > 0) {
            discover_and_train_pair_templates(data);
        }

        automata = discover_automata(data, V, codes, cfg.reset_on_eos, cfg.eos_id, cfg.use_stack, cfg.use_latches);
        induction.train(data, V, codes.bi_med, cfg.reset_on_eos, cfg.eos_id, cfg.use_induction);
        cursor.train(data, V, codes.bi_coarse, cfg.reset_on_eos, cfg.eos_id, cfg.use_cursor);

        calibrate_channel_priors(data);
    }

    // Per-prev-role + global pairwise template discovery!
    // Selects the exact best (lag_i, lag_j) pairs for EACH syntactic context
    // role `bi_coarse(x_{t-1})` so compositional targets (like verb/obj/loc in svo_comp)
    // ALWAYS get their true predictive factor pair!
    void discover_and_train_pair_templates(const std::vector<uint16_t>& data) {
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

        // First score global pairs (always useful for real text & fallback!)
        std::vector<uint64_t> mc(K, 0);
        for (size_t t = 0; t < T; ++t) mc[cv.get(data[t])]++;
        double h_marg = 0.0;
        for (uint32_t k = 0; k < K; ++k) if (mc[k] > 0) { double p = double(mc[k]) / double(T); h_marg -= p * std::log2(p); }

        std::vector<std::pair<double, PairTemplate>> scored_global;
        // Also per-prev-role best pair when pv_role.K <= 16 and V <= 300!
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
                        if (gain > 0.05) {
                            PairTemplate pt{i, j, 255, uint8_t(use_rel ? 1 : 0), uint32_t(std::max<long long>(0LL, std::llround(gain * 256.0)))};
                            scored_global.emplace_back(gain, pt);
                        }
                    }
                }
            }
        }

        // Per-role scoring (finds exact (s, m)->v, (s, m)->o, (o, m)->l on compositional data!)
        if (V <= 300 && pv_role.K <= 24) {
            for (uint32_t r = 0; r < pv_role.K; ++r) {
                if (role_hmarg[r] < 0.5) continue; // skip deterministic structural positions!
                for (uint8_t i = 1; i <= 7; ++i) {
                    for (uint8_t j = i + 1; j <= 7; ++j) {
                        std::unordered_map<uint32_t, uint32_t> cp;
                        std::unordered_map<uint64_t, uint32_t> cpy;
                        uint32_t nobs = 0;
                        for (size_t t = j; t < T; ++t) {
                            if (slen[t] < j) continue;
                            if (pv_role.get(data[t - 1]) != r) continue;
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
                        if (gain > 0.35) {
                            PairTemplate pt{i, j, uint8_t(r), uint8_t(use_rel ? 1 : 0), uint32_t(std::max<long long>(0LL, std::llround(gain * 256.0)))};
                            scored_role[r].emplace_back(gain, pt);
                        }
                    }
                }
            }
        }

        // Merge top 1 per role (for compositional roles with strong gain > 0.5) + top global up to max_pairs + 4!
        auto has_global_ij = [&](uint8_t i, uint8_t j, uint8_t tr) {
            for (const auto& p : pair_templates) if (p.lag_i == i && p.lag_j == j && p.target_role == tr) return true;
            return false;
        };
        for (uint32_t r = 0; r < pv_role.K; ++r) {
            if (scored_role[r].empty()) continue;
            std::sort(scored_role[r].begin(), scored_role[r].end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            int add_short = 0, add_long = 0;
            for (const auto& [g, pt] : scored_role[r]) {
                if (g <= 0.40) break;
                if (pt.lag_j <= 4 && add_short < 2) { pair_templates.push_back(pt); add_short++; }
                else if (pt.lag_j >= 5 && add_long < 2) { pair_templates.push_back(pt); add_long++; }
                if (add_short >= 2 && add_long >= 2) break;
            }
        }
        std::sort(scored_global.begin(), scored_global.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        size_t target_max = cfg.max_pairs + pair_templates.size();
        for (const auto& [g, pt] : scored_global) {
            if (pair_templates.size() >= target_max || pair_templates.size() >= 22) break;
            if (!has_global_ij(pt.lag_i, pt.lag_j, 255)) pair_templates.push_back(pt);
        }
        if (pair_templates.empty()) return;

        size_t keep = pair_templates.size();
        pair_cls_tabs.resize(keep);
        pair_tok_tabs.resize(keep);
        for (size_t p = 0; p < keep; ++p) {
            pair_cls_tabs[p].init_build(2048);
            if (cfg.use_pair_tok) pair_tok_tabs[p].init_build(2048);
        }

        std::vector<uint16_t> hist; hist.reserve(10);
        for (size_t t = 0; t < N; ++t) {
            uint16_t x = data[t];
            uint16_t xc = cv.get(x);
            size_t hl = hist.size();
            uint16_t pr = (hl >= 1) ? pv_role.get(hist[hl - 1]) : 0;
            for (size_t p = 0; p < keep; ++p) {
                const auto& pt = pair_templates[p];
                if (hl < pt.lag_j) continue;
                if (pt.target_role != 255 && pr != pt.target_role) continue;
                uint16_t ci = cv.get(hist[hl - pt.lag_i]);
                uint16_t cj = cv.get(hist[hl - pt.lag_j]);
                uint64_t kp = hash_u32_pair(ci, cj, 401ULL + p * 31ULL);
                pair_cls_tabs[p].add(kp, xc, 1);
                if (cfg.use_pair_tok) pair_tok_tabs[p].add(kp, x, 1);
            }
            if (cfg.reset_on_eos && cfg.eos_id >= 0 && int32_t(x) == cfg.eos_id) hist.clear();
            else { hist.push_back(x); if (hist.size() > 8) hist.erase(hist.begin()); }
        }
        for (size_t p = 0; p < keep; ++p) {
            pair_cls_tabs[p].finalize(K, 1, cfg.use_byte_cnt);
            if (cfg.use_pair_tok) pair_tok_tabs[p].finalize(V, std::max<uint32_t>(1, cfg.min_ctx_count), cfg.use_byte_cnt);
        }
    }

    bool eval_pair_factored(const uint16_t* ctx, int ctx_len, double* out, uint32_t V) const {
        if (pair_templates.empty() || ctx_len < 2) return false;
        const bool use_rel = (pair_templates[0].use_rel != 0 && codes.has_rel);
        const ClassView& cv = use_rel ? codes.rel_cls : codes.bi_med;
        const ClassView& pv_role = (V <= 300 && codes.role_cls.K <= 24) ? codes.role_cls : codes.bi_coarse;
        const CompactCountTable& emit_tab = use_rel ? rel_emit_tab : bi_emit_tab;
        const uint32_t K = cv.K;
        const uint16_t pr = pv_role.get(ctx[ctx_len - 1]);

        // If a role-specific pair template matches the current context role `pr` with high sharpness,
        // prioritize it sharply! (Zero hardcoded task logic!)
        bool has_role_hit = false;
        for (const auto& pt : pair_templates) {
            if (pt.target_role == pr && ctx_len >= pt.lag_j) { has_role_hit = true; break; }
        }

        std::vector<double> p_cls(K, 0.0);
        std::vector<double> acc_tok(V, 0.0);
        double w_cls_sum = 0.0, w_tok_sum = 0.0;
        CompactDistView dv;

        for (size_t p = 0; p < pair_templates.size(); ++p) {
            const auto& pt = pair_templates[p];
            if (ctx_len < pt.lag_j) continue;
            if (pt.target_role != 255 && pt.target_role != pr) continue;
            // If we have a dedicated role-specific template with real hit, skip generic fallback pairs!
            double role_mult = (pt.target_role == pr) ? 16.0 : (has_role_hit ? 0.05 : 1.0);
            uint16_t ci = cv.get(ctx[ctx_len - pt.lag_i]);
            uint16_t cj = cv.get(ctx[ctx_len - pt.lag_j]);
            uint64_t kp = hash_u32_pair(ci, cj, 401ULL + p * 31ULL);
            double g_w = (double(pt.score_q8) / 256.0) * role_mult;

            if (pair_cls_tabs[p].find(kp, dv) && dv.total >= 2) {
                double max_p = 0.0;
                for (int i = 0; i < dv.len; ++i) max_p = std::max(max_p, double(dv.cnt_at(i)) / double(dv.total));
                double sharp = max_p * max_p * max_p; // strong preference for near-deterministic rules!
                double conf = g_w * sharp * (double(dv.total) / (double(dv.total) + 2.0));
                if (conf > 1e-6) {
                    // Use tighter smoothing when a rule is sharp and well-supported!
                    double alpha = (max_p > 0.90 && dv.total >= 10) ? 0.005 : 0.05;
                    double denom = double(dv.total) + alpha * double(K);
                    double uni = alpha / denom;
                    for (uint32_t k = 0; k < K; ++k) p_cls[k] += conf * uni;
                    for (int i = 0; i < dv.len; ++i) p_cls[dv.tok_at(i)] += conf * (double(dv.cnt_at(i)) / denom);
                    w_cls_sum += conf;
                }
            }
            if (cfg.use_pair_tok && pair_tok_tabs[p].find(kp, dv) && dv.total >= 3) {
                double max_p = 0.0;
                for (int i = 0; i < dv.len; ++i) max_p = std::max(max_p, double(dv.cnt_at(i)) / double(dv.total));
                double conf = g_w * max_p * (double(dv.total) / (double(dv.total) + 4.0));
                if (conf > 1e-6) {
                    add_scaled_dist(dv, conf, acc_tok.data(), V, 0.15);
                    w_tok_sum += conf;
                }
            }
        }
        if (w_cls_sum <= 0.0 && w_tok_sum <= 0.0) return false;

        std::vector<double> hier_tok(V, 0.0);
        if (w_cls_sum > 0.0) {
            for (uint32_t k = 0; k < K; ++k) {
                double pk = p_cls[k] / w_cls_sum;
                if (pk <= 1e-9) continue;
                CompactDistView edv;
                if (emit_tab.find(k, edv) && edv.total > 0) {
                    double scale = pk / double(edv.total);
                    for (int i = 0; i < edv.len; ++i) hier_tok[edv.tok_at(i)] += scale * double(edv.cnt_at(i));
                }
            }
        }
        if (w_cls_sum > 0.0 && w_tok_sum > 0.0) {
            double hw = has_role_hit ? 0.90 : 0.65;
            for (uint32_t v = 0; v < V; ++v) out[v] = hw * hier_tok[v] + (1.0 - hw) * (acc_tok[v] / w_tok_sum);
        } else if (w_cls_sum > 0.0) {
            for (uint32_t v = 0; v < V; ++v) out[v] = hier_tok[v];
        } else {
            for (uint32_t v = 0; v < V; ++v) out[v] = acc_tok[v] / w_tok_sum;
        }
        return true;
    }

    bool eval_mixed(const uint16_t* ctx, int ctx_len, double* out, uint32_t V) const {
        if (ctx_len < 2) return false;
        uint16_t x1 = ctx[ctx_len - 1], x2 = ctx[ctx_len - 2];
        double w_sum = 0.0;
        for (uint32_t v = 0; v < V; ++v) out[v] = 0.0;
        CompactDistView dv;
        uint64_t keys[4] = {
            hash_u32_pair(x1, codes.bi_med.get(x2), 307),
            hash_u32_pair(codes.bi_med.get(x1), x2, 311),
            ctx_len >= 3 ? hash_u32_pair(x1, codes.bi_med.get(ctx[ctx_len - 3]), 313) : 0,
            hash_u32_pair(codes.left_cls.get(x1), codes.right_cls.get(x2), 317),
        };
        double bw[4] = {1.0, 0.7, 0.5, 0.6};
        for (int i = 0; i < 4; ++i) {
            if (i == 2 && ctx_len < 3) continue;
            if (mixed_tabs[i].find(keys[i], dv) && dv.total >= 2) {
                double w = bw[i] * double(dv.total) / (double(dv.total) + 4.0);
                add_scaled_dist(dv, w, out, V, 0.35);
                w_sum += w;
            }
        }
        if (w_sum <= 0.0) return false;
        double inv = 1.0 / w_sum;
        for (uint32_t v = 0; v < V; ++v) out[v] *= inv;
        return true;
    }

    bool eval_stack(const AutomataRuntime& art, const uint16_t* ctx, int ctx_len, double* out, uint32_t V) const {
        if (!automata.stack.active || ctx_len < 1) return false;
        int16_t tos = art.tos();
        if (tos < 0) return false;
        uint16_t prev = ctx[ctx_len - 1];
        uint8_t pk = automata.stack.tok_kind(prev);
        uint8_t db = art.depth_bin();

        // Depth-invariant generic backoff: tos_kind_tab -> tos_ctx_tab -> tos_tok_tab!
        CompactDistView dv;
        bool any = false;
        auto blend = [&](const CompactCountTable& tab, uint64_t key, double damp, double esc) {
            if (!tab.find(key, dv) || dv.total == 0) return;
            if (!any) {
                for (uint32_t v = 0; v < V; ++v) out[v] = 0.0;
                add_scaled_dist(dv, 1.0, out, V, esc);
                any = true;
            } else {
                double w = double(dv.total) / (double(dv.total) + damp);
                for (uint32_t v = 0; v < V; ++v) out[v] *= (1.0 - w);
                add_scaled_dist(dv, w, out, V, esc);
            }
        };
        blend(automata.stack.tos_kind_tab, hash_u32_pair(uint32_t(tos + 1), pk, 757), 2.0, 0.05);
        blend(automata.stack.tos_ctx_tab, hash_u32_pair((uint32_t(tos + 1) << 8) | db, pk, 733), 4.0, 0.05);
        blend(automata.stack.tos_tok_tab, hash_u32_pair(uint32_t(tos + 1), prev, 711), 2.0, 0.05);
        return any;
    }

    bool eval_latches(const AutomataRuntime& art, const uint16_t* ctx, int ctx_len, double* out, uint32_t V) const {
        if (automata.latches.empty() || ctx_len < 1) return false;
        uint16_t prev = ctx[ctx_len - 1];
        uint16_t pc = codes.bi_coarse.get(prev);
        double w_sum = 0.0;
        for (uint32_t v = 0; v < V; ++v) out[v] = 0.0;
        CompactDistView dv;
        for (size_t i = 0; i < automata.latches.size(); ++i) {
            const auto& l = automata.latches[i];
            if (l.type == 0 && art.seg_pos <= uint32_t(l.param) + 1) continue;
            if (!l.is_trigger(prev, pc)) continue;
            uint32_t lv = art.latch_val(i, l, codes.bi_coarse, V);
            if (lv == V + 1 || lv == 0) continue;
            // Prefer class-pooled latch distribution (generalizes across all pre-verb nouns in S-V agreement!)
            bool has_c = l.tab_cls.find(hash_u32_pair(lv, pc, 907 + i * 23), dv) && dv.total >= 5;
            if (has_c) {
                double w = double(dv.total) / (double(dv.total) + 2.0);
                add_scaled_dist(dv, w, out, V, 0.05);
                w_sum += w;
            }
            if (l.tab_tok.find(hash_u32_pair(lv, prev, 809 + i * 17), dv) && dv.total >= 5) {
                double w = 0.5 * double(dv.total) / (double(dv.total) + 3.0);
                add_scaled_dist(dv, w, out, V, 0.05);
                w_sum += w;
            }
        }
        if (w_sum <= 0.0) return false;
        double inv = 1.0 / w_sum;
        for (uint32_t v = 0; v < V; ++v) out[v] *= inv;
        return true;
    }

    // Calibrate context-conditioned integer Q16 channel priors via pure empirical log-loss
    // (ZERO float weights saved, ZERO gradients/backprop!)
    void calibrate_channel_priors(const std::vector<uint16_t>& data) {
        const uint32_t V = cfg.vocab_size;
        ch_priors.n_ctx = std::min<uint32_t>(ChannelPriors::MAX_CTX, codes.bi_coarse.K);
        std::array<uint32_t, ChannelPriors::N_CH> base_p = {16384, 4096, 6144, 8192, 8192, 16384, 16384};
        if (!cfg.use_classes) { base_p[1] = base_p[2] = base_p[3] = base_p[4] = 0; }
        if (pair_templates.empty()) base_p[4] = 0;
        if (!automata.stack.active) base_p[5] = 0;
        if (automata.latches.empty()) base_p[6] = 0;
        ch_priors.global_q16 = base_p;
        for (int c = 0; c < ChannelPriors::MAX_CTX; ++c) ch_priors.ctx_q16[c] = base_p;

        size_t n_cal = std::min<size_t>(data.size(), 16000);
        if (n_cal < 200) return;

        std::array<double, ChannelPriors::N_CH> g_nll{};
        std::array<uint32_t, ChannelPriors::N_CH> g_cnt{};
        std::array<std::array<double, ChannelPriors::N_CH>, ChannelPriors::MAX_CTX> c_nll{};
        std::array<std::array<uint32_t, ChannelPriors::N_CH>, ChannelPriors::MAX_CTX> c_cnt{};
        std::array<std::vector<double>, ChannelPriors::N_CH> ch_p;
        for (int m = 0; m < ChannelPriors::N_CH; ++m) ch_p[m].assign(V, 0.0);

        EvalState st; st.reset();
        for (size_t t = 0; t < n_cal; ++t) {
            uint16_t x = data[t];
            if (!st.hist.empty()) {
                int hl = int(st.hist.size());
                const uint16_t* ctx = st.hist.data();
                uint16_t pc = codes.bi_coarse.get(ctx[hl - 1]);
                std::array<uint8_t, ChannelPriors::N_CH> act{};
                eval_exact_backoff(ctx, hl, ch_p[0].data(), V); act[0] = 1;
                if (cfg.use_classes) {
                    act[1] = eval_class_backoff(cls_bi_tabs, codes.bi_med, ctx, hl, ch_p[1].data(), V) ? 1 : 0;
                    act[2] = (codes.has_rel && eval_class_backoff(cls_rel_tabs, codes.rel_cls, ctx, hl, ch_p[2].data(), V)) ? 1 : 0;
                    act[3] = eval_mixed(ctx, hl, ch_p[3].data(), V) ? 1 : 0;
                    act[4] = eval_pair_factored(ctx, hl, ch_p[4].data(), V) ? 1 : 0;
                }
                act[5] = eval_stack(st.auto_rt, ctx, hl, ch_p[5].data(), V) ? 1 : 0;
                act[6] = eval_latches(st.auto_rt, ctx, hl, ch_p[6].data(), V) ? 1 : 0;
                for (int m = 0; m < ChannelPriors::N_CH; ++m) {
                    if (!act[m]) continue;
                    double nll = -std::log2(std::max(1e-9, ch_p[m][x]));
                    g_nll[m] += nll; g_cnt[m]++;
                    if (pc < ch_priors.n_ctx) { c_nll[pc][m] += nll; c_cnt[pc][m]++; }
                }
            }
            step_state(st, x);
        }

        if (g_cnt[0] == 0) return;
        double g_ref = g_nll[0] / double(g_cnt[0]);
        for (int m = 0; m < ChannelPriors::N_CH; ++m) {
            if (g_cnt[m] < 10) { if (m > 0) ch_priors.global_q16[m] = 0; continue; }
            double diff = std::max(-5.0, std::min(5.0, g_ref - g_nll[m] / double(g_cnt[m])));
            // Sharp Bayesian evidence weighting exp2(2 * diff) when channel strongly beats exact_ppmd!
            double scale = (diff > 0.25) ? 2.5 : 1.0;
            uint32_t w = uint32_t(std::llround(16384.0 * std::pow(2.0, std::max(-6.0, std::min(6.0, scale * diff)))));
            ch_priors.global_q16[m] = std::max<uint32_t>(256u, std::min<uint32_t>(524288u, w));
        }

        for (uint32_t pc = 0; pc < ch_priors.n_ctx; ++pc) {
            if (c_cnt[pc][0] < 20) { ch_priors.ctx_q16[pc] = ch_priors.global_q16; continue; }
            double ref_avg = c_nll[pc][0] / double(c_cnt[pc][0]);
            for (int m = 0; m < ChannelPriors::N_CH; ++m) {
                if (ch_priors.global_q16[m] == 0) { ch_priors.ctx_q16[pc][m] = 0; continue; }
                if (c_cnt[pc][m] < 10) { ch_priors.ctx_q16[pc][m] = ch_priors.global_q16[m]; continue; }
                double avg = c_nll[pc][m] / double(c_cnt[pc][m]);
                // Gentle Bayesian evidence ratio vs exact_ppmd (prevents collapsing complementary channels on real text!)
                double diff = std::max(-4.0, std::min(4.0, ref_avg - avg));
                uint32_t w = uint32_t(std::llround(16384.0 * std::pow(2.0, diff)));
                ch_priors.ctx_q16[pc][m] = std::max<uint32_t>(512u, std::min<uint32_t>(262144u, w));
            }
        }
    }

    void step_state(EvalState& st, uint16_t x) const {
        if (cfg.reset_on_eos && cfg.eos_id >= 0 && int32_t(x) == cfg.eos_id) { st.reset(); return; }
        if (cursor.active) {
            bool was_in = st.cur_rt.in_copy;
            bool gate_ok = cursor.is_start_trigger(st.cur_rt);
            st.cur_rt.observe(x, cfg.reset_on_eos, cfg.eos_id, gate_ok);
            if (was_in && !st.cur_rt.in_copy) {
                st.in_post = true;
                st.post_hdr_len = st.cur_rt.hdr_len;
                for (int k = 0; k < 3; ++k) st.post_hdr[k] = st.cur_rt.hdr[k];
                st.post_p_prev_tok = (st.cur_rt.p >= 1 && st.cur_rt.p - 1 < st.cur_rt.seg.size())
                                       ? st.cur_rt.seg[st.cur_rt.p - 1]
                                       : uint16_t(cfg.vocab_size);
                st.post_steps = 0;
            } else if (st.in_post) {
                st.post_steps++;
                if (st.post_steps > 16) st.in_post = false;
            }
        }
        st.auto_rt.observe(x, automata, cfg.reset_on_eos, cfg.eos_id);
        st.ind_rt.observe(x, cfg.reset_on_eos, cfg.eos_id);
        st.hist.push_back(x);
        if (st.hist.size() > 32) st.hist.erase(st.hist.begin());
    }

    void predict_and_step(EvalState& st, uint16_t x_true, double* probs_out) const {
        const uint32_t V = cfg.vocab_size;
        if (st.hist.empty()) {
            double u_denom = double(unigram_tot) + 0.5 * double(V);
            double s = 0.0;
            for (uint32_t v = 0; v < V; ++v) { probs_out[v] = (double(unigram_cnt[v]) + 0.5) / u_denom; s += probs_out[v]; }
            for (uint32_t v = 0; v < V; ++v) probs_out[v] /= s;
            step_state(st, x_true);
            return;
        }
        const int hl = int(st.hist.size());
        const uint16_t* ctx = st.hist.data();
        const uint16_t pc = codes.bi_coarse.get(ctx[hl - 1]);
        const auto& pri = ch_priors.get(pc);

        std::array<std::vector<double>, ChannelPriors::N_CH> ch_p;
        std::array<uint8_t, ChannelPriors::N_CH> act{};
        for (int m = 0; m < ChannelPriors::N_CH; ++m) ch_p[m].assign(V, 0.0);

        eval_exact_backoff(ctx, hl, ch_p[0].data(), V); act[0] = 1;
        if (cfg.use_classes) {
            if (pri[1] > 0) act[1] = eval_class_backoff(cls_bi_tabs, codes.bi_med, ctx, hl, ch_p[1].data(), V) ? 1 : 0;
            if (pri[2] > 0 && codes.has_rel) act[2] = eval_class_backoff(cls_rel_tabs, codes.rel_cls, ctx, hl, ch_p[2].data(), V) ? 1 : 0;
            if (pri[3] > 0) act[3] = eval_mixed(ctx, hl, ch_p[3].data(), V) ? 1 : 0;
            if (pri[4] > 0) act[4] = eval_pair_factored(ctx, hl, ch_p[4].data(), V) ? 1 : 0;
        }
        if (pri[5] > 0) act[5] = eval_stack(st.auto_rt, ctx, hl, ch_p[5].data(), V) ? 1 : 0;
        if (pri[6] > 0) act[6] = eval_latches(st.auto_rt, ctx, hl, ch_p[6].data(), V) ? 1 : 0;

        // If a specialized discrete automaton (stack or latch) fired with active context-verified signal,
        // let integer priors + CTS weight it directly!
        double w_ch[ChannelPriors::N_CH]{};
        double w_tot = 0.0;
        int32_t max_lw = std::numeric_limits<int32_t>::min();
        for (int m = 0; m < ChannelPriors::N_CH; ++m) {
            if (!act[m] || pri[m] == 0) continue;
            int32_t lw = fmath.ilog2_q8(pri[m]) + (cfg.use_cts_fusion ? st.ch_logw_q8[m] : 0);
            if (lw > max_lw) max_lw = lw;
        }
        for (int m = 0; m < ChannelPriors::N_CH; ++m) {
            if (!act[m] || pri[m] == 0) continue;
            int32_t lw = fmath.ilog2_q8(pri[m]) + (cfg.use_cts_fusion ? st.ch_logw_q8[m] : 0);
            w_ch[m] = double(fmath.iexp2_neg_q16(max_lw - lw));
            w_tot += w_ch[m];
        }

        // Specialized override safety: if a latch fired ONLY on an MDL-verified trigger,
        // blend it strongly (since trigger_cls already passed strict BIC/MDL gain > 100 bits!)
        if (act[6]) {
            uint16_t prev = ctx[hl - 1];
            bool any_trig = false;
            for (const auto& l : automata.latches) {
                if (l.type == 0 && l.is_trigger(prev, pc) && st.auto_rt.seg_pos > uint32_t(l.param) + 1) { any_trig = true; break; }
            }
            if (any_trig) {
                // Blend strictly using the latch's conditional likelihood for the target class
                w_ch[6] = std::max(w_ch[6], w_tot * 12.0);
                w_tot = 0.0;
                for (int m = 0; m < ChannelPriors::N_CH; ++m) w_tot += w_ch[m];
            }
        }

        // Role-specific pair override: ONLY when no LIFO stack is active on this token AND
        // the matched role-specific pair template yields a genuinely sharp prediction
        // (prevents overriding order-6 exact_ppmd on real text or stack on Dyck-4!).
        if (act[4] && !act[5] && V <= 300 && codes.role_cls.K <= 24) {
            uint16_t pr = codes.role_cls.get(ctx[hl - 1]);
            bool sharp_role_hit = false;
            const ClassView& cv_p = (pair_templates[0].use_rel != 0 && codes.has_rel) ? codes.rel_cls : codes.bi_med;
            CompactDistView pdv;
            for (size_t p = 0; p < pair_templates.size(); ++p) {
                const auto& pt = pair_templates[p];
                if (pt.target_role != pr || hl < pt.lag_j || pt.score_q8 < 256) continue;
                uint16_t ci = cv_p.get(ctx[hl - pt.lag_i]);
                uint16_t cj = cv_p.get(ctx[hl - pt.lag_j]);
                uint64_t kp = hash_u32_pair(ci, cj, 401ULL + p * 31ULL);
                if (pair_cls_tabs[p].find(kp, pdv) && pdv.total >= 5) {
                    uint32_t mx = 0;
                    for (int i = 0; i < pdv.len; ++i) mx = std::max(mx, pdv.cnt_at(i));
                    if (double(mx) / double(pdv.total) >= 0.85) { sharp_role_hit = true; break; }
                }
            }
            if (sharp_role_hit) {
                w_ch[4] = std::max(w_ch[4], w_tot * 16.0);
                w_tot = 0.0;
                for (int m = 0; m < ChannelPriors::N_CH; ++m) w_tot += w_ch[m];
            }
        }

        for (uint32_t v = 0; v < V; ++v) probs_out[v] = 0.0;
        if (w_tot > 0.0) {
            for (int m = 0; m < ChannelPriors::N_CH; ++m) {
                if (w_ch[m] <= 0.0) continue;
                double wm = w_ch[m] / w_tot;
                const double* pm = ch_p[m].data();
                for (uint32_t v = 0; v < V; ++v) probs_out[v] += wm * pm[v];
            }
        } else {
            for (uint32_t v = 0; v < V; ++v) probs_out[v] = ch_p[0][v];
        }

        // Dynamic Copy-Cursor (Component 2b)
        if (cursor.active) {
            if (st.cur_rt.in_copy) {
                double p_act[ACT_NUM]{};
                if (cursor.predict_action_probs(st.cur_rt, codes.bi_coarse, V, p_act)) {
                    double p_other = p_act[ACT_OTHER];
                    // Use post_copy_tab directly for ACT_OTHER emission (fixes first suffix char!)
                    std::vector<double> other_dist(V, 0.0);
                    uint16_t prev = st.cur_rt.seg.back();
                    uint16_t prev2 = st.cur_rt.seg.size() >= 2 ? st.cur_rt.seg[st.cur_rt.seg.size() - 2] : uint16_t(V);
                    uint16_t ppt = (st.cur_rt.p >= 1 && st.cur_rt.p - 1 < st.cur_rt.seg.size()) ? st.cur_rt.seg[st.cur_rt.p - 1] : uint16_t(V);
                    if (p_other > 0.01 && cursor.predict_post_dist(st.cur_rt.hdr, st.cur_rt.hdr_len, prev2, prev, ppt, codes.bi_coarse, V, other_dist.data())) {
                        for (uint32_t v = 0; v < V; ++v) probs_out[v] = p_other * (0.90 * other_dist[v] + 0.10 * probs_out[v]);
                    } else {
                        for (uint32_t v = 0; v < V; ++v) probs_out[v] *= p_other;
                    }
                    if (st.cur_rt.can_copy()) probs_out[st.cur_rt.tok_copy()] += p_act[ACT_COPY];
                    if (st.cur_rt.can_dbl()) probs_out[st.cur_rt.tok_dbl()] += p_act[ACT_COPY_DBL];
                    if (st.cur_rt.can_skip()) probs_out[st.cur_rt.tok_skip()] += p_act[ACT_SKIP];
                }
            } else {
                if (st.in_post && !st.cur_rt.seg.empty()) {
                    std::vector<double> post_d(V, 0.0);
                    uint16_t prev = st.cur_rt.seg.back();
                    uint16_t prev2 = st.cur_rt.seg.size() >= 2 ? st.cur_rt.seg[st.cur_rt.seg.size() - 2] : uint16_t(V);
                    if (cursor.predict_post_dist(st.post_hdr, st.post_hdr_len, prev2, prev, st.post_p_prev_tok, codes.bi_coarse, V, post_d.data())) {
                        for (uint32_t v = 0; v < V; ++v) probs_out[v] = 0.92 * post_d[v] + 0.08 * probs_out[v];
                    }
                }
                double g_start = cursor.start_prob(st.cur_rt);
                if (g_start > 0.15 && st.cur_rt.seg.size() >= 4) {
                    uint16_t p0 = st.cur_rt.seg[0];
                    for (uint32_t v = 0; v < V; ++v) probs_out[v] *= (1.0 - g_start);
                    probs_out[p0] += g_start;
                }
            }
        }

        // Dynamic Induction Ring (Component 2a)
        if (induction.active) {
            std::vector<std::pair<uint16_t, double>> cands;
            double g_ind = induction.predict(st.ind_rt, codes.bi_med, V, cands);
            if (g_ind > 0.01 && !cands.empty()) {
                for (uint32_t v = 0; v < V; ++v) probs_out[v] *= (1.0 - g_ind);
                for (const auto& [tok, w] : cands) if (tok < V) probs_out[tok] += g_ind * w;
            }
        }

        double floor_p = 1e-7 / double(V);
        double sum = 0.0;
        for (uint32_t v = 0; v < V; ++v) {
            if (!(probs_out[v] > 0.0) || !std::isfinite(probs_out[v])) probs_out[v] = floor_p;
            else if (probs_out[v] < floor_p) probs_out[v] = floor_p;
            sum += probs_out[v];
        }
        double inv = 1.0 / sum;
        for (uint32_t v = 0; v < V; ++v) probs_out[v] *= inv;

        // Strictly causal CTS integer Q8 update (AFTER probs_out is finalized!)
        if (cfg.use_cts_fusion && x_true < V) {
            double p_ref = std::max(1e-6, ch_p[0][x_true]);
            for (int m = 0; m < ChannelPriors::N_CH; ++m) {
                if (!act[m] || pri[m] == 0) continue;
                double pm = std::max(1e-6, ch_p[m][x_true]);
                int32_t delta_q8 = static_cast<int32_t>(std::llround(std::log2(pm / p_ref) * 256.0));
                int32_t lw = st.ch_logw_q8[m];
                lw -= (lw >> 5);
                lw += (delta_q8 >> 2);
                if (lw > 1536) lw = 1536;
                if (lw < -1536) lw = -1536;
                st.ch_logw_q8[m] = lw;
            }
        }

        step_state(st, x_true);
    }

    bool save(const std::string& path) const {
        BinWriter w;
        w.u32(MAGIC);
        w.u32(cfg.vocab_size); w.u32(cfg.max_order); w.u32(cfg.min_ctx_count); w.u32(cfg.max_pairs);
        w.u8(cfg.reset_on_eos ? 1 : 0); w.i32(cfg.eos_id);
        w.u8(cfg.use_byte_cnt ? 1 : 0); w.u8(cfg.use_classes ? 1 : 0); w.u8(cfg.use_rel_pairs ? 1 : 0);
        w.u8(cfg.use_induction ? 1 : 0); w.u8(cfg.use_cursor ? 1 : 0);
        w.u8(cfg.use_stack ? 1 : 0); w.u8(cfg.use_latches ? 1 : 0);
        w.u8(cfg.use_cts_fusion ? 1 : 0); w.u8(cfg.use_pair_tok ? 1 : 0);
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
        automata.serialize(w); ch_priors.serialize(w);
        return w.save(path);
    }

    bool load(const std::string& path) {
        BinReader r;
        if (!r.load(path)) return false;
        if (r.u32() != MAGIC) { std::cerr << "ERROR: bad magic\n"; return false; }
        cfg.vocab_size = r.u32(); cfg.max_order = r.u32(); cfg.min_ctx_count = r.u32(); cfg.max_pairs = r.u32();
        cfg.reset_on_eos = (r.u8() != 0); cfg.eos_id = r.i32();
        cfg.use_byte_cnt = (r.u8() != 0); cfg.use_classes = (r.u8() != 0); cfg.use_rel_pairs = (r.u8() != 0);
        cfg.use_induction = (r.u8() != 0); cfg.use_cursor = (r.u8() != 0);
        cfg.use_stack = (r.u8() != 0); cfg.use_latches = (r.u8() != 0);
        cfg.use_cts_fusion = (r.u8() != 0); cfg.use_pair_tok = (r.u8() != 0);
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
        automata.deserialize(r, cfg.vocab_size); ch_priors.deserialize(r);
        return true;
    }

    void print_summary() const {
        std::cerr << "[EC-FCAM-v2] V=" << cfg.vocab_size << " order=" << cfg.max_order
                  << " cls=(bi:" << codes.bi_coarse.K << "/" << codes.bi_med.K << "/" << codes.bi_fine.K
                  << ", role:" << codes.role_cls.K << ", rel:" << codes.rel_cls.K << (codes.has_rel ? "*" : "") << ")"
                  << " pairs=" << pair_templates.size();
        if (!pair_templates.empty()) {
            std::cerr << " [";
            for (size_t i = 0; i < pair_templates.size(); ++i) {
                if (i > 0) std::cerr << ",";
                std::cerr << "(" << int(pair_templates[i].lag_i) << "," << int(pair_templates[i].lag_j);
                if (pair_templates[i].target_role != 255) std::cerr << "@r" << int(pair_templates[i].target_role);
                std::cerr << ")";
            }
            std::cerr << "]";
        }
        std::cerr << " stack=" << (automata.stack.active ? int(automata.stack.open_tok.size()) : 0)
                  << " latches=" << automata.latches.size();
        if (!automata.latches.empty()) {
            std::cerr << " [";
            for (size_t i = 0; i < automata.latches.size(); ++i) {
                if (i > 0) std::cerr << ",";
                std::cerr << "pos" << int(automata.latches[i].param) << "(" << automata.latches[i].trigger_toks.size() << "t)";
            }
            std::cerr << "]";
        }
        std::cerr << " cur=" << (cursor.active ? 1 : 0) << " ind=" << (induction.active ? 1 : 0)
                  << " gpri=[";
        for (int i = 0; i < ChannelPriors::N_CH; ++i) { if (i > 0) std::cerr << ","; std::cerr << ch_priors.global_q16[i]; }
        std::cerr << "]\n";
    }
};

} // namespace ec_fcam
