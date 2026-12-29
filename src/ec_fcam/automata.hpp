#pragma once

#include "classes.hpp"
#include "common.hpp"
#include <unordered_map>

namespace ec_fcam {

// ---------------------------------------------------------------------------
// Component 3: MDL-Discovered Discrete State Bank (v2)
//   (a) Generic LIFO Pair-Stacks (auto-discovered balanced delimiters)
//       + learned generic (tos_id, depth_bin, prev_kind) distributions!
//   (b) Per-Context MDL-Discovered Latch Registers:
//         - L1: Segment-positional write-once latches with MDL-verified
//               trigger contexts (prev_tok where latch strictly beats local!)
//         - L2: Toggle latches across continuous/mixed streams
//
// ZERO hardcoded token IDs, bracket IDs, or task rules!
// ZERO floats serialized in model state!
// ---------------------------------------------------------------------------

struct PairStackSpec {
    bool active = false;
    std::vector<uint16_t> open_tok;
    std::vector<uint16_t> close_tok;
    std::vector<int16_t> open_id;
    std::vector<int16_t> close_id;

    // Learned count tables (ZERO floats!)
    //   tos_tok_tab: (tos+1, prev_tok) -> next_tok
    //   tos_ctx_tab: (tos+1, depth_bin, prev_kind) -> next_tok
    //     where prev_kind in {0=other, 1=open, 2=close} — generalizes to UNSEEN DEPTHS!
    //   tos_kind_tab: (tos+1, prev_kind) -> next_tok (strong backoff across any depth!)
    CompactCountTable tos_tok_tab;
    CompactCountTable tos_ctx_tab;
    CompactCountTable tos_kind_tab;

    void rebuild_maps(uint32_t V) {
        open_id.assign(V, -1);
        close_id.assign(V, -1);
        for (size_t i = 0; i < open_tok.size(); ++i) {
            if (open_tok[i] < V) open_id[open_tok[i]] = static_cast<int16_t>(i);
            if (close_tok[i] < V) close_id[close_tok[i]] = static_cast<int16_t>(i);
        }
    }

    uint8_t tok_kind(uint16_t tok) const {
        if (tok < open_id.size() && open_id[tok] >= 0) return 1;
        if (tok < close_id.size() && close_id[tok] >= 0) return 2;
        return 0;
    }

    void serialize(BinWriter& w) const {
        w.u8(active ? 1 : 0);
        w.vec_raw(open_tok);
        w.vec_raw(close_tok);
        tos_tok_tab.serialize(w);
        tos_ctx_tab.serialize(w);
        tos_kind_tab.serialize(w);
    }
    void deserialize(BinReader& r, uint32_t V) {
        active = (r.u8() != 0);
        r.vec_raw(open_tok);
        r.vec_raw(close_tok);
        tos_tok_tab.deserialize(r);
        tos_ctx_tab.deserialize(r);
        tos_kind_tab.deserialize(r);
        rebuild_maps(V);
    }
    size_t disk_bytes() const {
        return 1 + 4 + open_tok.size() * 2 + 4 + close_tok.size() * 2
             + tos_tok_tab.disk_bytes() + tos_ctx_tab.disk_bytes() + tos_kind_tab.disk_bytes();
    }
};

struct LatchSpec {
    // Type 0 = Segment-positional write-once latch (stores token at offset `param` from segment start)
    // Type 1 = Symmetric toggle latch
    uint8_t type = 0;
    uint16_t param = 0;
    uint8_t use_class = 1; // 1 = store bi_med class, 2 = store custom learned latch_map[tok]!
    std::vector<uint16_t> latch_map;    // size V (used when use_class == 2, pure integer!)
    std::vector<uint16_t> trigger_toks; // optional exact prev_tok triggers (empty = use trigger_cls!)
    std::vector<uint16_t> trigger_cls;  // MDL-verified bi_coarse prev_cls triggers
    CompactCountTable tab_tok;          // key = (latch_val, prev_tok) -> next_tok
    CompactCountTable tab_cls;          // key = (latch_val, prev_cls) -> next_tok

    bool is_trigger(uint16_t prev, uint16_t prev_coarse) const {
        if (!trigger_cls.empty() && std::binary_search(trigger_cls.begin(), trigger_cls.end(), prev_coarse)) return true;
        if (!trigger_toks.empty() && std::binary_search(trigger_toks.begin(), trigger_toks.end(), prev)) return true;
        return trigger_cls.empty() && trigger_toks.empty();
    }

    void serialize(BinWriter& w) const {
        w.u8(type);
        w.u16(param);
        w.u8(use_class);
        w.vec_raw(latch_map);
        w.vec_raw(trigger_toks);
        w.vec_raw(trigger_cls);
        tab_tok.serialize(w);
        tab_cls.serialize(w);
    }
    void deserialize(BinReader& r) {
        type = r.u8();
        param = r.u16();
        use_class = r.u8();
        r.vec_raw(latch_map);
        r.vec_raw(trigger_toks);
        r.vec_raw(trigger_cls);
        tab_tok.deserialize(r);
        tab_cls.deserialize(r);
    }
    size_t disk_bytes() const {
        return 4 + 4 + latch_map.size() * 2 + 4 + trigger_toks.size() * 2 + 4 + trigger_cls.size() * 2
             + tab_tok.disk_bytes() + tab_cls.disk_bytes();
    }
};

struct DiscreteStateBank {
    PairStackSpec stack;
    std::vector<LatchSpec> latches;

    void serialize(BinWriter& w) const {
        stack.serialize(w);
        w.u32(static_cast<uint32_t>(latches.size()));
        for (const auto& l : latches) l.serialize(w);
    }
    void deserialize(BinReader& r, uint32_t V) {
        stack.deserialize(r, V);
        uint32_t nl = r.u32();
        latches.resize(nl);
        for (uint32_t i = 0; i < nl; ++i) latches[i].deserialize(r);
    }
    size_t disk_bytes() const {
        size_t s = stack.disk_bytes() + 4;
        for (const auto& l : latches) s += l.disk_bytes();
        return s;
    }
};

struct AutomataRuntime {
    static constexpr int MAX_STACK = 256;
    std::array<int16_t, MAX_STACK> stk{};
    int stk_len = 0;
    uint32_t seg_pos = 0;
    std::array<uint16_t, 8> pos_tok{};
    std::array<uint8_t, 8> pos_valid{};
    uint8_t toggle_bits[8]{};

    void reset() {
        stk_len = 0;
        seg_pos = 0;
        pos_valid.fill(0);
        std::memset(toggle_bits, 0, sizeof(toggle_bits));
    }

    int16_t tos() const { return stk_len > 0 ? stk[stk_len - 1] : -1; }
    uint8_t depth_bin() const {
        if (stk_len == 0) return 0;
        if (stk_len == 1) return 1;
        if (stk_len == 2) return 2;
        if (stk_len <= 4) return 3;
        return 4;
    }

    void observe(uint16_t tok, const DiscreteStateBank& bank, bool reset_on_eos, int32_t eos_id) {
        if (reset_on_eos && eos_id >= 0 && int32_t(tok) == eos_id) {
            reset();
            return;
        }
        if (seg_pos < 8) { pos_tok[seg_pos] = tok; pos_valid[seg_pos] = 1; }
        seg_pos++;

        if (bank.stack.active && tok < bank.stack.open_id.size()) {
            int16_t oid = bank.stack.open_id[tok];
            int16_t cid = bank.stack.close_id[tok];
            if (oid >= 0) {
                if (stk_len < MAX_STACK) stk[stk_len++] = oid;
            } else if (cid >= 0) {
                if (stk_len > 0 && stk[stk_len - 1] == cid) {
                    --stk_len;
                } else {
                    int found = -1;
                    for (int k = stk_len - 1; k >= 0 && k >= stk_len - 8; --k) {
                        if (stk[k] == cid) { found = k; break; }
                    }
                    if (found >= 0) stk_len = found;
                }
            }
        }
        for (size_t i = 0; i < bank.latches.size() && i < 8; ++i) {
            if (bank.latches[i].type == 1 && tok == bank.latches[i].param) toggle_bits[i] ^= 1;
        }
    }

    uint32_t latch_val(size_t i, const LatchSpec& l, const ClassView& cls_view, uint32_t V) const {
        if (l.type == 0) {
            if (l.param >= 8 || !pos_valid[l.param]) return V + 1;
            uint16_t tok = pos_tok[l.param];
            if (l.use_class == 2 && tok < l.latch_map.size()) return uint32_t(l.latch_map[tok]);
            return l.use_class == 1 ? uint32_t(cls_view.get(tok)) : uint32_t(tok);
        }
        return uint32_t(toggle_bits[i]);
    }
};

inline PairStackSpec discover_pair_stack(
    const std::vector<uint16_t>& train,
    uint32_t V,
    const MultiViewCodes& codes,
    bool reset_on_eos,
    int32_t eos_id,
    bool enable_stack = true
) {
    PairStackSpec spec;
    if (!enable_stack || train.size() < 200) return spec;

    const size_t T = std::min<size_t>(train.size(), 200000);
    std::vector<std::pair<size_t, size_t>> segs;
    if (reset_on_eos && eos_id >= 0) {
        size_t s = 0;
        for (size_t i = 0; i < T; ++i) {
            if (int32_t(train[i]) == eos_id) {
                if (i > s) segs.emplace_back(s, i);
                s = i + 1;
            }
        }
        if (s < T) segs.emplace_back(s, T);
    } else {
        segs.emplace_back(0, T);
    }

    std::vector<uint32_t> freq(V, 0);
    for (const auto& [s, e] : segs) for (size_t i = s; i < e; ++i) freq[train[i]]++;

    std::vector<uint16_t> cands;
    for (uint32_t u = 0; u < V; ++u) if (freq[u] >= 20 && freq[u] < T / 3) cands.push_back(uint16_t(u));
    if (cands.size() > 128) {
        std::sort(cands.begin(), cands.end(), [&](uint16_t a, uint16_t b) { return freq[a] > freq[b]; });
        cands.resize(128);
    }

    std::vector<std::vector<uint32_t>> tok_segs(V);
    for (uint32_t si = 0; si < segs.size(); ++si) {
        auto [s, e] = segs[si];
        for (size_t i = s; i < e; ++i) {
            uint16_t u = train[i];
            if (tok_segs[u].empty() || tok_segs[u].back() != si) tok_segs[u].push_back(si);
        }
    }

    std::unordered_map<uint32_t, uint32_t> adj_cnt;
    for (const auto& [s, e] : segs) {
        for (size_t i = s; i + 1 < e; ++i) adj_cnt[(uint32_t(train[i]) << 16) | train[i + 1]]++;
    }

    struct CandPair { uint16_t a, b; uint32_t cnt; double score; };
    std::vector<CandPair> good_pairs;
    for (uint16_t a : cands) {
        for (uint16_t b : cands) {
            if (a == b) continue;
            uint32_t fa = freq[a], fb = freq[b];
            if (double(std::min(fa, fb)) / double(std::max(fa, fb)) < 0.85) continue;
            uint32_t viol = 0, end_def = 0, total_b = 0;
            size_t ia = 0, ib = 0;
            const auto& sa = tok_segs[a]; const auto& sb = tok_segs[b];
            while (ia < sa.size() || ib < sb.size()) {
                uint32_t si;
                if (ib >= sb.size() || (ia < sa.size() && sa[ia] < sb[ib])) si = sa[ia++];
                else if (ia >= sa.size() || sb[ib] < sa[ia]) si = sb[ib++];
                else { si = sa[ia]; ++ia; ++ib; }
                auto [s, e] = segs[si];
                int32_t bal = 0;
                for (size_t i = s; i < e; ++i) {
                    if (train[i] == a) bal++;
                    else if (train[i] == b) { total_b++; if (bal > 0) bal--; else viol++; }
                }
                if (bal > 0) end_def += uint32_t(bal);
            }
            if (total_b < 20) continue;
            double vr = double(viol) / double(total_b);
            double ee = double(end_def) / double(std::max<uint32_t>(1, fa));
            if (vr <= 0.03 && ee <= 0.05) {
                uint32_t ab = adj_cnt[(uint32_t(a) << 16) | b];
                uint32_t ba = adj_cnt[(uint32_t(b) << 16) | a];
                good_pairs.push_back(CandPair{a, b, fa, (1.0 - vr - ee) * double(fa) * (1.0 + (ab > ba ? 0.5 : 0.0))});
            }
        }
    }
    if (good_pairs.empty()) return spec;
    std::sort(good_pairs.begin(), good_pairs.end(), [](const CandPair& x, const CandPair& y) { return x.score > y.score; });

    std::vector<uint8_t> used(V, 0);
    std::vector<std::pair<uint16_t, uint16_t>> chosen;
    for (const auto& cp : good_pairs) {
        if (used[cp.a] || used[cp.b]) continue;
        auto cand_set = chosen;
        cand_set.emplace_back(cp.a, cp.b);
        std::vector<int16_t> om(V, -1), cm(V, -1);
        for (size_t i = 0; i < cand_set.size(); ++i) {
            om[cand_set[i].first] = int16_t(i);
            cm[cand_set[i].second] = int16_t(i);
        }
        uint32_t hits = 0, tot = 0, ph = 0, pt = 0;
        int16_t target_id = int16_t(cand_set.size() - 1);
        std::vector<int16_t> st;
        for (const auto& [s, e] : segs) {
            st.clear();
            for (size_t i = s; i < e; ++i) {
                uint16_t u = train[i];
                if (om[u] >= 0) st.push_back(om[u]);
                else if (cm[u] >= 0) {
                    tot++;
                    if (cm[u] == target_id) { pt++; if (!st.empty() && st.back() == target_id) ph++; }
                    if (!st.empty() && st.back() == cm[u]) { hits++; st.pop_back(); }
                }
            }
        }
        if (tot >= 20 && pt >= 20 && double(hits) / double(tot) >= 0.90 && double(ph) / double(pt) >= 0.90) {
            chosen.emplace_back(cp.a, cp.b);
            used[cp.a] = 1; used[cp.b] = 1;
        }
    }
    if (chosen.empty()) return spec;

    // MDL verification
    std::vector<int16_t> om(V, -1), cm(V, -1);
    for (size_t i = 0; i < chosen.size(); ++i) { om[chosen[i].first] = int16_t(i); cm[chosen[i].second] = int16_t(i); }
    std::vector<int16_t> st;
    if (chosen.size() >= 2) {
        double bits_no = 0.0, bits_yes = 0.0;
        std::vector<std::vector<uint32_t>> cnt_prev(V, std::vector<uint32_t>(chosen.size(), 0));
        std::vector<uint32_t> tot_prev(V, 0), cnt_hit(chosen.size(), 0), tot_tos(chosen.size(), 0);
        for (const auto& [s, e] : segs) {
            st.clear();
            for (size_t i = s; i < e; ++i) {
                uint16_t u = train[i];
                if (cm[u] >= 0 && !st.empty()) {
                    uint16_t prev = (i > s) ? train[i - 1] : 0;
                    cnt_prev[prev][cm[u]]++; tot_prev[prev]++;
                    tot_tos[st.back()]++;
                    if (st.back() == cm[u]) cnt_hit[st.back()]++;
                }
                if (om[u] >= 0) st.push_back(om[u]);
                else if (cm[u] >= 0 && !st.empty() && st.back() == cm[u]) st.pop_back();
            }
        }
        double m = double(chosen.size());
        for (uint32_t p = 0; p < V; ++p) if (tot_prev[p] > 0)
            for (size_t k = 0; k < chosen.size(); ++k) if (cnt_prev[p][k] > 0)
                bits_no += double(cnt_prev[p][k]) * (-std::log2((double(cnt_prev[p][k]) + 0.5) / (double(tot_prev[p]) + 0.5 * m)));
        for (size_t k = 0; k < chosen.size(); ++k) if (tot_tos[k] > 0) {
            double pr_h = (double(cnt_hit[k]) + 0.5) / (double(tot_tos[k]) + 0.5 * m);
            double miss = double(tot_tos[k] - cnt_hit[k]);
            double pr_m = (miss / std::max(1.0, m - 1.0) + 0.5) / (double(tot_tos[k]) + 0.5 * m);
            bits_yes += double(cnt_hit[k]) * (-std::log2(pr_h)) + miss * (-std::log2(pr_m));
        }
        if (bits_no - bits_yes < 32.0) return spec;
    } else {
        uint32_t hn = 0, tn = 0, he = 0, te = 0;
        uint16_t b0 = chosen[0].second;
        for (const auto& [s, e] : segs) {
            st.clear();
            for (size_t i = s; i < e; ++i) {
                uint16_t u = train[i];
                if (!st.empty()) { tn++; if (u == b0) hn++; } else { te++; if (u == b0) he++; }
                if (om[u] >= 0) st.push_back(om[u]);
                else if (cm[u] >= 0 && !st.empty() && st.back() == cm[u]) st.pop_back();
            }
        }
        if (tn == 0 || te == 0) return spec;
        auto bn = [](double h, double tot, double p) { return -h * std::log2(p) - (tot - h) * std::log2(1.0 - p); };
        double gain = bn(hn + he, tn + te, double(hn + he + 0.5) / double(tn + te + 1.0))
                    - bn(hn, tn, double(hn + 0.5) / double(tn + 1.0))
                    - bn(he, te, double(he + 0.5) / double(te + 1.0));
        if (gain < 32.0) return spec;
    }

    spec.active = true;
    for (const auto& [a, b] : chosen) { spec.open_tok.push_back(a); spec.close_tok.push_back(b); }
    spec.rebuild_maps(V);

    spec.tos_tok_tab.init_build(1024);
    spec.tos_ctx_tab.init_build(512);
    spec.tos_kind_tab.init_build(128);
    AutomataRuntime rt;
    DiscreteStateBank tmp;
    tmp.stack.active = true;
    tmp.stack.open_id = spec.open_id;
    tmp.stack.close_id = spec.close_id;
    rt.reset();
    for (size_t t = 0; t < train.size(); ++t) {
        uint16_t x = train[t];
        if (t > 0 && !(reset_on_eos && eos_id >= 0 && int32_t(train[t - 1]) == eos_id)) {
            int16_t tos = rt.tos();
            if (tos >= 0) {
                uint16_t prev = train[t - 1];
                uint8_t pk = spec.tok_kind(prev);
                uint8_t db = rt.depth_bin();
                spec.tos_tok_tab.add(hash_u32_pair(uint32_t(tos + 1), prev, 711), x, 1);
                spec.tos_ctx_tab.add(hash_u32_pair((uint32_t(tos + 1) << 8) | db, pk, 733), x, 1);
                spec.tos_kind_tab.add(hash_u32_pair(uint32_t(tos + 1), pk, 757), x, 1);
            }
        }
        rt.observe(x, tmp, reset_on_eos, eos_id);
    }
    spec.tos_tok_tab.finalize(V, 1, false);
    spec.tos_ctx_tab.finalize(V, 1, false);
    spec.tos_kind_tab.finalize(V, 1, false);
    return spec;
}

// Per-Context MDL-Discovered Latch Registers (v2)
// Accepts a latch iff one or more specific trigger contexts `prev_tok` achieve
// strong positive BIC/MDL gain (fixes dilution across mixed-task streams like syntax_ood!).
inline std::vector<LatchSpec> discover_latches(
    const std::vector<uint16_t>& train,
    uint32_t V,
    const MultiViewCodes& codes,
    bool reset_on_eos,
    int32_t eos_id,
    bool enable_latches = true
) {
    std::vector<LatchSpec> out;
    if (!enable_latches || train.size() < 500) return out;

    const size_t T = std::min<size_t>(train.size(), 160000);
    const ClassView& cv_c = codes.bi_coarse;

    if (reset_on_eos && eos_id >= 0) {
        size_t n_seg = 0, tot_len = 0, cur = 0;
        for (size_t i = 0; i < T; ++i) {
            if (int32_t(train[i]) == eos_id) { if (cur > 0) { n_seg++; tot_len += cur; } cur = 0; }
            else cur++;
        }
        double avg_len = n_seg > 0 ? double(tot_len) / double(n_seg) : 0.0;
        if (n_seg >= 20 && avg_len >= 5.0) {
            for (uint16_t pos = 0; pos <= 2; ++pos) {
                // Collect exact P(x_t | seg[pos], prev_coarse) for long-range positions (sp > pos + 2)!
                std::unordered_map<uint16_t, std::unordered_map<uint16_t, uint32_t>> base_cnt;
                std::unordered_map<uint16_t, uint32_t> base_tot;
                std::unordered_map<uint16_t, std::unordered_map<uint16_t, std::unordered_map<uint16_t, uint32_t>>> tok_cnt;
                std::unordered_map<uint16_t, std::unordered_map<uint16_t, uint32_t>> tok_tot;

                uint32_t sp = 0;
                uint16_t latched = 0;
                bool valid = false;
                for (size_t t = 0; t < T; ++t) {
                    uint16_t x = train[t];
                    if (int32_t(x) == eos_id) { sp = 0; valid = false; continue; }
                    if (valid && sp > uint32_t(pos + 2) && t > 0) {
                        uint16_t pc = cv_c.get(train[t - 1]);
                        base_cnt[pc][x]++; base_tot[pc]++;
                        tok_cnt[pc][latched][x]++; tok_tot[pc][latched]++;
                    }
                    if (sp == pos) { latched = x; valid = true; }
                    sp++;
                }

                // For each prev_coarse `pc`, test if clustering the latched tokens into a compact
                // equivalence map achieves HUGE exact BIC/MDL gain over `base_cnt[pc]`!
                auto g_bits = [](const std::unordered_map<uint16_t, uint32_t>& A, uint32_t Na,
                                 const std::unordered_map<uint16_t, uint32_t>& B, uint32_t Nb,
                                 uint32_t& df_out) -> double {
                    if (Na == 0 || Nb == 0) { df_out = 0; return 0.0; }
                    double Nab = double(Na + Nb), d_nat = 0.0; uint32_t df = 0;
                    for (const auto& [k, ca] : A) {
                        auto it = B.find(k); uint32_t cb = (it != B.end()) ? it->second : 0;
                        double s = double(ca + cb);
                        d_nat += double(ca) * std::log(double(ca) / (double(Na) * s / Nab));
                        if (cb > 0) d_nat += double(cb) * std::log(double(cb) / (double(Nb) * s / Nab));
                        ++df;
                    }
                    for (const auto& [k, cb] : B) if (A.find(k) == A.end()) {
                        d_nat += double(cb) * std::log(double(cb) / (double(Nb) * double(cb) / Nab)); ++df;
                    }
                    df_out = (df > 0) ? (df - 1) : 0;
                    return d_nat / std::log(2.0);
                };

                // Pick the single strongest trigger prev_coarse class (if any) to learn the latch_map!
                std::vector<uint16_t> triggers_c;
                double best_net = 0.0;
                std::vector<uint16_t> best_lmap;
                for (const auto& [pc, bm] : base_cnt) {
                    uint32_t np = base_tot[pc];
                    if (np < 100 || bm.size() < 2) continue;
                    const auto& tm = tok_cnt[pc];
                    const auto& tt = tok_tot[pc];
                    std::vector<uint16_t> ltoks;
                    for (const auto& [lt, cnt] : tt) if (cnt >= 15) ltoks.push_back(lt);
                    if (ltoks.size() < 2 || ltoks.size() > 64) continue;

                    // Bottom-up merge equivalent latched tokens via G-test!
                    size_t nl = ltoks.size();
                    std::vector<std::unordered_map<uint16_t, uint32_t>> prof(nl);
                    std::vector<uint32_t> pn(nl, 0);
                    for (size_t a = 0; a < nl; ++a) { prof[a] = tm.at(ltoks[a]); pn[a] = tt.at(ltoks[a]); }
                    std::vector<uint8_t> alive(nl, 1);
                    std::vector<uint16_t> parent(nl); std::iota(parent.begin(), parent.end(), 0);
                    uint32_t curK = uint32_t(nl);
                    while (curK > 2) {
                        int ba = -1, bb = -1; double bscore = 1e9;
                        for (size_t a = 0; a < nl; ++a) if (alive[a]) {
                            for (size_t b = a + 1; b < nl; ++b) if (alive[b]) {
                                uint32_t df = 0;
                                double ex = g_bits(prof[a], pn[a], prof[b], pn[b], df);
                                double allow = (df > 0 ? 1.5 * double(df) : 6.0) + 0.02 * double(pn[a] + pn[b]);
                                if (ex <= allow && ex < bscore) { bscore = ex; ba = int(a); bb = int(b); }
                            }
                        }
                        if (ba < 0) break;
                        for (const auto& [x, c] : prof[bb]) prof[ba][x] += c;
                        pn[ba] += pn[bb]; prof[bb].clear(); pn[bb] = 0;
                        alive[bb] = 0;
                        for (size_t i = 0; i < nl; ++i) if (parent[i] == bb) parent[i] = uint16_t(ba);
                        curK--;
                    }
                    if (curK < 2 || curK > 8) continue;

                    // Remap to compact 1..curK (0 = unseen/other latched token)
                    std::vector<uint16_t> remap(nl, 0); uint16_t cid = 1;
                    for (size_t a = 0; a < nl; ++a) if (alive[a]) remap[a] = cid++;
                    std::vector<uint16_t> lmap(V, 0);
                    for (size_t a = 0; a < nl; ++a) lmap[ltoks[a]] = remap[parent[a]];

                    // Compute exact BIC/MDL gain of lmap on predicting `x_t` inside `pc`!
                    double b_nll = 0.0, l_nll = 0.0;
                    double alpha = 0.5;
                    for (const auto& [x, c] : bm) {
                        b_nll += double(c) * (-std::log2((double(c) + alpha) / (double(np) + alpha * double(V))));
                    }
                    uint32_t extra_df = 0;
                    for (size_t a = 0; a < nl; ++a) if (alive[a]) {
                        uint32_t n_c = pn[a];
                        if (prof[a].size() > 1) extra_df += uint32_t(prof[a].size() - 1);
                        for (const auto& [x, c] : prof[a]) {
                            l_nll += double(c) * (-std::log2((double(c) + alpha) / (double(n_c) + alpha * double(V))));
                        }
                    }
                    // Include tokens mapped to 0
                    std::unordered_map<uint16_t, uint32_t> rem_m; uint32_t rem_n = 0;
                    for (const auto& [lt, cnt] : tt) if (lmap[lt] == 0) {
                        rem_n += cnt;
                        for (const auto& [x, c] : tm.at(lt)) rem_m[x] += c;
                    }
                    if (rem_n > 0) {
                        if (rem_m.size() > 1) extra_df += uint32_t(rem_m.size() - 1);
                        for (const auto& [x, c] : rem_m) {
                            l_nll += double(c) * (-std::log2((double(c) + alpha) / (double(rem_n) + alpha * double(V))));
                        }
                    }
                    uint32_t b_df = uint32_t(bm.size() - 1);
                    double penalty = 0.5 * double(extra_df > b_df ? extra_df - b_df : 0) * std::log2(double(np));
                    double net = (b_nll - l_nll) - penalty;
                    // Also verify real conditional mutual information across the active clusters (>= 0.05 bits/tok overall)
                    if (net > 100.0 && (b_nll - l_nll) / double(np) > 0.05) {
                        triggers_c.push_back(pc);
                        if (net > best_net) { best_net = net; best_lmap = std::move(lmap); }
                    }
                }
                if (!triggers_c.empty() && best_net > 100.0) {
                    std::sort(triggers_c.begin(), triggers_c.end());
                    LatchSpec ls;
                    ls.type = 0;
                    ls.param = pos;
                    ls.use_class = 2;
                    ls.latch_map = std::move(best_lmap);
                    ls.trigger_cls = std::move(triggers_c);
                    out.push_back(std::move(ls));
                }
            }
            if (out.size() > 2) out.resize(2);
        }
    }

    if (!out.empty()) {
        for (auto& l : out) { l.tab_tok.init_build(512); l.tab_cls.init_build(256); }
        DiscreteStateBank tmp; tmp.latches = out;
        for (auto& l : tmp.latches) { l.tab_tok.clear(); l.tab_cls.clear(); }
        AutomataRuntime rt; rt.reset();
        for (size_t t = 0; t < train.size(); ++t) {
            uint16_t x = train[t];
            if (t > 0 && !(reset_on_eos && eos_id >= 0 && int32_t(train[t - 1]) == eos_id)) {
                uint16_t prev = train[t - 1];
                uint16_t pc = cv_c.get(prev);
                for (size_t i = 0; i < out.size(); ++i) {
                    if (out[i].type == 0 && rt.seg_pos <= uint32_t(out[i].param) + 1) continue;
                    if (!out[i].is_trigger(prev, pc)) continue;
                    uint32_t lv = rt.latch_val(i, out[i], cv_c, V);
                    if (lv == V + 1 || lv == 0) continue;
                    out[i].tab_tok.add(hash_u32_pair(lv, prev, 809 + i * 17), x, 1);
                    out[i].tab_cls.add(hash_u32_pair(lv, pc, 907 + i * 23), x, 1);
                }
            }
            rt.observe(x, tmp, reset_on_eos, eos_id);
        }
        for (auto& l : out) { l.tab_tok.finalize(V, 1, false); l.tab_cls.finalize(V, 1, false); }
    }
    return out;
}

inline DiscreteStateBank discover_automata(
    const std::vector<uint16_t>& train,
    uint32_t V,
    const MultiViewCodes& codes,
    bool reset_on_eos,
    int32_t eos_id,
    bool enable_stack = true,
    bool enable_latches = true
) {
    DiscreteStateBank bank;
    bank.stack = discover_pair_stack(train, V, codes, reset_on_eos, eos_id, enable_stack);
    bank.latches = discover_latches(train, V, codes, reset_on_eos, eos_id, enable_latches);
    return bank;
}

} // namespace ec_fcam
