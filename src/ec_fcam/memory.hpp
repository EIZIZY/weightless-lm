#pragma once

#include "classes.hpp"
#include "common.hpp"
#include <unordered_map>

namespace ec_fcam {

// ---------------------------------------------------------------------------
// Component 2: O(1) Dynamic Content-Addressable Induction Ring &
//              Generic Relative Copy-Cursor / Edit-Pointer (v2)
//
// ZERO hardcoded trigger tokens, delimiter IDs, morph rules, or slot offsets!
// Everything is learned purely from raw training counts + unsupervised
// classes (bi_coarse / bi_med).
// Strictly causal: only positions j < t - 1 are ever consulted!
// ---------------------------------------------------------------------------

struct GateTable {
    struct Entry {
        uint64_t key = 0;
        uint32_t hits = 0;
        uint32_t total = 0;
        uint8_t used = 0;
    };
    std::vector<Entry> tab;
    uint32_t mask = 0;
    uint32_t size = 0;

    void init(size_t reserve = 256) {
        size_t cap = 16;
        while (cap < reserve * 2) cap <<= 1;
        tab.assign(cap, Entry{});
        mask = uint32_t(cap - 1);
        size = 0;
    }
    void rehash() {
        auto old = std::move(tab);
        tab.assign(old.size() * 2, Entry{});
        mask = uint32_t(tab.size() - 1);
        size = 0;
        for (const auto& e : old) {
            if (!e.used) continue;
            uint32_t idx = uint32_t(e.key) & mask;
            while (tab[idx].used) idx = (idx + 1) & mask;
            tab[idx] = e;
            size++;
        }
    }
    void add(uint64_t key, bool hit, uint32_t amt = 1) {
        if (tab.empty()) init(64);
        if ((size + 1) * 10 >= tab.size() * 7) rehash();
        uint32_t idx = uint32_t(key) & mask;
        while (true) {
            auto& e = tab[idx];
            if (!e.used) {
                e.key = key; e.hits = hit ? amt : 0; e.total = amt; e.used = 1; size++; return;
            }
            if (e.key == key) {
                if (hit) e.hits += amt;
                e.total += amt; return;
            }
            idx = (idx + 1) & mask;
        }
    }
    bool find(uint64_t key, uint32_t& hits, uint32_t& total) const {
        if (tab.empty() || size == 0) return false;
        uint32_t idx = uint32_t(key) & mask;
        while (true) {
            const auto& e = tab[idx];
            if (!e.used) return false;
            if (e.key == key) { hits = e.hits; total = e.total; return true; }
            idx = (idx + 1) & mask;
        }
    }
    void finalize(uint32_t min_total = 1) {
        std::vector<Entry> kept;
        kept.reserve(size);
        for (const auto& e : tab) if (e.used && e.total >= min_total) kept.push_back(e);
        size = uint32_t(kept.size());
        size_t cap = 16;
        while (cap * 7 < size_t(size) * 10 + 16) cap <<= 1;
        tab.assign(cap, Entry{});
        mask = uint32_t(cap - 1);
        for (auto e : kept) {
            while (e.total > 65535u) { e.hits >>= 1; e.total >>= 1; }
            if (e.total == 0) e.total = 1;
            uint32_t idx = uint32_t(e.key) & mask;
            while (tab[idx].used) idx = (idx + 1) & mask;
            tab[idx] = e;
        }
    }
    void serialize(BinWriter& w) const {
        std::vector<uint64_t> ks;
        std::vector<uint16_t> hs, ts;
        ks.reserve(size); hs.reserve(size); ts.reserve(size);
        for (const auto& e : tab) if (e.used) {
            ks.push_back(e.key);
            hs.push_back(uint16_t(std::min<uint32_t>(e.hits, 65535u)));
            ts.push_back(uint16_t(std::min<uint32_t>(e.total, 65535u)));
        }
        w.vec_raw(ks); w.vec_raw(hs); w.vec_raw(ts);
    }
    void deserialize(BinReader& r) {
        std::vector<uint64_t> ks; std::vector<uint16_t> hs, ts;
        r.vec_raw(ks); r.vec_raw(hs); r.vec_raw(ts);
        size = uint32_t(ks.size());
        size_t cap = 16;
        while (cap * 7 < size_t(size) * 10 + 16) cap <<= 1;
        tab.assign(cap, Entry{});
        mask = uint32_t(cap - 1);
        for (size_t i = 0; i < ks.size(); ++i) {
            uint32_t idx = uint32_t(ks[i]) & mask;
            while (tab[idx].used) idx = (idx + 1) & mask;
            tab[idx] = Entry{ks[i], hs[i], ts[i], 1};
        }
    }
    size_t disk_bytes() const { return 12 + size_t(size) * 12; }
};

// ---------------------------------------------------------------------------
// 2A. O(1) Causal Associative Induction Ring
// ---------------------------------------------------------------------------

struct InductionQueryResult {
    bool has_match = false;
    uint16_t cand_tok = 0;
    uint8_t match_len_bin = 0;
    uint8_t dist_bin = 0;
    uint8_t freq_bin = 0;
    uint8_t occ_count = 0;
    static constexpr int MAX_CANDS = 4;
    uint16_t cands[MAX_CANDS]{};
    uint8_t cand_mlen[MAX_CANDS]{};
    uint8_t cand_dist[MAX_CANDS]{};
    uint16_t cand_src_prev_cls[MAX_CANDS]{};
    uint16_t cand_val_cls[MAX_CANDS]{};
    uint32_t cand_j[MAX_CANDS]{};
    int n_cands = 0;
};

struct InductionRuntime {
    static constexpr uint32_t HIST_CAP = 4096;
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

    InductionRuntime() : ht1(HT_SIZE), ht2(HT_SIZE) { hist.reserve(HIST_CAP); }

    void reset() {
        hist.clear(); len = 0; cur_gen++;
        if (cur_gen == 0) {
            for (auto& s : ht1) s.gen = 0;
            for (auto& s : ht2) s.gen = 0;
            cur_gen = 1;
        }
    }

    static inline uint8_t bin_mlen(int ml) { return ml <= 1 ? 1 : (ml == 2 ? 2 : (ml == 3 ? 3 : 4)); }
    static inline uint8_t bin_dist(uint32_t d) { return d <= 8 ? 0 : (d <= 32 ? 1 : (d <= 128 ? 2 : 3)); }

    void push_ring(std::vector<Slot>& ht, uint64_t key, int32_t p) {
        uint32_t idx = uint32_t(splitmix64(key)) & (HT_SIZE - 1);
        for (int probe = 0; probe < 8; ++probe) {
            auto& s = ht[(idx + probe) & (HT_SIZE - 1)];
            if (s.gen != cur_gen) {
                s.gen = cur_gen; s.key = key; s.head = 1; s.count = 1; s.pos[0] = p; return;
            }
            if (s.key == key) {
                s.pos[s.head] = p; s.head = (s.head + 1) & (RING_R - 1);
                if (s.count < 255) s.count++;
                return;
            }
        }
        auto& s = ht[idx];
        s.gen = cur_gen; s.key = key; s.head = 1; s.count = 1; s.pos[0] = p;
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

    void observe(uint16_t tok, bool reset_on_eos, int32_t eos_id) {
        if (reset_on_eos && eos_id >= 0 && int32_t(tok) == eos_id) { reset(); return; }
        int32_t p = int32_t(len);
        if (hist.size() < HIST_CAP) hist.push_back(tok);
        else hist[len & (HIST_CAP - 1)] = tok;
        len++;
        push_ring(ht1, uint64_t(tok) + 1ULL, p);
        if (p >= 1) {
            uint16_t prev = hist[(len - 2) & (HIST_CAP - 1)];
            push_ring(ht2, (uint64_t(prev) << 16) | uint64_t(tok) | (1ULL << 32), p);
        }
    }

    uint16_t at(int32_t p) const { return hist[uint32_t(p) & (HIST_CAP - 1)]; }

    InductionQueryResult query(const ClassView& cls_med, uint32_t V) const {
        InductionQueryResult res;
        if (len < 3) return res;
        int32_t cur_end = int32_t(len) - 1;
        int32_t min_valid = std::max<int32_t>(0, int32_t(len) - int32_t(HIST_CAP) + 16);
        uint16_t k1 = at(cur_end), k0 = at(cur_end - 1);

        int32_t seen_j[InductionQueryResult::MAX_CANDS * 2];
        int n_seen = 0;

        auto consider_pos = [&](int32_t j) {
            if (j < min_valid || j >= cur_end - 1) return;
            for (int i = 0; i < n_seen; ++i) if (seen_j[i] == j) return;
            if (n_seen < InductionQueryResult::MAX_CANDS * 2) seen_j[n_seen++] = j;
            if (at(j) != k1) return;
            int ml = 1;
            while (ml < 16 && j - ml >= min_valid && cur_end - ml >= min_valid && at(j - ml) == at(cur_end - ml)) ++ml;
            uint16_t val = at(j + 1);
            uint32_t dist = uint32_t(cur_end - j);
            uint16_t sp_cls = (j > min_valid) ? cls_med.get(at(j - 1)) : uint16_t(V == 0 ? 0 : cls_med.K);
            uint16_t v_cls = cls_med.get(val);
            if (res.n_cands < InductionQueryResult::MAX_CANDS) {
                int c = res.n_cands++;
                res.cands[c] = val; res.cand_mlen[c] = bin_mlen(ml); res.cand_dist[c] = bin_dist(dist);
                res.cand_src_prev_cls[c] = sp_cls; res.cand_val_cls[c] = v_cls; res.cand_j[c] = uint32_t(j);
            } else {
                int worst = 0;
                for (int c = 1; c < InductionQueryResult::MAX_CANDS; ++c) {
                    if (res.cand_mlen[c] < res.cand_mlen[worst] ||
                        (res.cand_mlen[c] == res.cand_mlen[worst] && res.cand_j[c] < res.cand_j[worst])) worst = c;
                }
                uint8_t mb = bin_mlen(ml);
                if (mb > res.cand_mlen[worst] || (mb == res.cand_mlen[worst] && uint32_t(j) > res.cand_j[worst])) {
                    res.cands[worst] = val; res.cand_mlen[worst] = mb; res.cand_dist[worst] = bin_dist(dist);
                    res.cand_src_prev_cls[worst] = sp_cls; res.cand_val_cls[worst] = v_cls; res.cand_j[worst] = uint32_t(j);
                }
            }
        };

        const Slot* s2 = find_ring(ht2, (uint64_t(k0) << 16) | uint64_t(k1) | (1ULL << 32));
        if (s2) {
            int n = std::min<int>(s2->count, RING_R);
            for (int i = 0; i < n; ++i) consider_pos(s2->pos[(int(s2->head) - 1 - i + RING_R * 4) & (RING_R - 1)]);
        }
        const Slot* s1 = find_ring(ht1, uint64_t(k1) + 1ULL);
        if (s1) {
            res.occ_count = s1->count;
            int n = std::min<int>(s1->count, RING_R);
            for (int i = 0; i < n; ++i) consider_pos(s1->pos[(int(s1->head) - 1 - i + RING_R * 4) & (RING_R - 1)]);
        }
        if (res.n_cands > 0) {
            res.has_match = true;
            int best = 0;
            for (int c = 1; c < res.n_cands; ++c) {
                if (res.cand_mlen[c] > res.cand_mlen[best] ||
                    (res.cand_mlen[c] == res.cand_mlen[best] && res.cand_j[c] > res.cand_j[best])) best = c;
            }
            res.cand_tok = res.cands[best];
            res.match_len_bin = res.cand_mlen[best];
            res.dist_bin = res.cand_dist[best];
            uint32_t fc = (s1 ? s1->count : 1);
            res.freq_bin = (fc <= 1 ? 1 : (fc == 2 ? 2 : 3));
        }
        return res;
    }
};

struct InductionModel {
    bool active = false;
    GateTable gate_qtok;
    GateTable gate_qcls;
    GateTable gate_src_cls;
    GateTable gate_global;

    void train(const std::vector<uint16_t>& data, uint32_t V, const ClassView& cls_med,
               bool reset_on_eos, int32_t eos_id, bool enabled = true) {
        active = enabled;
        gate_qtok.init(256); gate_qcls.init(128); gate_src_cls.init(256); gate_global.init(64);
        if (!enabled || data.size() < 20) return;

        InductionRuntime rt;
        rt.reset();
        for (size_t t = 0; t < data.size(); ++t) {
            uint16_t x = data[t];
            if (rt.len >= 3 && !(reset_on_eos && eos_id >= 0 && int32_t(rt.at(int32_t(rt.len) - 1)) == eos_id)) {
                auto qr = rt.query(cls_med, V);
                if (qr.has_match) {
                    uint16_t qtok = rt.at(int32_t(rt.len) - 2);
                    uint16_t qcls = cls_med.get(qtok);
                    bool hit_best = (qr.cand_tok == x);
                    gate_qtok.add((uint64_t(qtok) << 8) | qr.match_len_bin, hit_best);
                    gate_qcls.add((uint64_t(qcls) << 8) | qr.match_len_bin, hit_best);
                    gate_global.add((uint64_t(qr.match_len_bin) << 16) | (uint64_t(qr.freq_bin) << 8) | qr.dist_bin, hit_best);
                    for (int c = 0; c < qr.n_cands; ++c) {
                        uint64_t ks = (uint64_t(qcls) << 32) | (uint64_t(qr.cand_src_prev_cls[c]) << 16) | qr.cand_val_cls[c];
                        gate_src_cls.add(ks, qr.cands[c] == x);
                    }
                }
            }
            rt.observe(x, reset_on_eos, eos_id);
        }
        gate_qtok.finalize(2); gate_qcls.finalize(2); gate_src_cls.finalize(2); gate_global.finalize(2);
    }

    double predict(const InductionRuntime& rt, const ClassView& cls_med, uint32_t V,
                   std::vector<std::pair<uint16_t, double>>& out_cands) const {
        out_cands.clear();
        if (!active || rt.len < 3) return 0.0;
        auto qr = rt.query(cls_med, V);
        if (!qr.has_match) return 0.0;

        uint16_t qtok = rt.at(int32_t(rt.len) - 2);
        uint16_t qcls = cls_med.get(qtok);
        uint32_t h = 0, tot = 0;

        double gate_p = 0.0;
        double qtok_p = 0.0;
        uint32_t qtok_tot = 0;
        uint64_t kg = (uint64_t(qr.match_len_bin) << 16) | (uint64_t(qr.freq_bin) << 8) | qr.dist_bin;
        if (gate_global.find(kg, h, tot)) gate_p = (double(h) + 0.5) / (double(tot) + 2.0);
        if (gate_qcls.find((uint64_t(qcls) << 8) | qr.match_len_bin, h, tot) && tot >= 3) {
            double pc = (double(h) + 0.5) / (double(tot) + 1.0);
            double w = double(tot) / (double(tot) + 8.0);
            gate_p = w * pc + (1.0 - w) * gate_p;
        }
        if (gate_qtok.find((uint64_t(qtok) << 8) | qr.match_len_bin, h, tot) && tot >= 3) {
            qtok_p = (double(h) + 0.1) / (double(tot) + 0.2);
            qtok_tot = tot;
            double w = double(tot) / (double(tot) + 4.0);
            gate_p = w * qtok_p + (1.0 - w) * gate_p;
        }

        // Domain-agnostic precision guard: short 1-2 token coincidental matches on
        // frequent symbols dilute sharp exact suffix models unless triggered by a
        // high-reliability cue token (qtok_p >= 0.60) or a genuine >=3-token match!
        bool strong_cue = (qtok_tot >= 5 && qtok_p >= 0.60);
        if (!strong_cue) {
            if (V <= 300 && qr.match_len_bin < 4) return 0.0;
            if (V > 300 && qr.match_len_bin < 2) return 0.0;
            // Dampen non-cue matches gently (prevents overconfident copying of common phrases)
            if (V <= 300) gate_p *= 0.65;
            else if (qr.match_len_bin == 2) gate_p *= 0.40;
            else gate_p *= 0.75;
        }

        double sum_w = 0.0;
        double cw[InductionQueryResult::MAX_CANDS]{};
        for (int c = 0; c < qr.n_cands; ++c) {
            uint32_t sh = 0, st = 0;
            uint64_t ks = (uint64_t(qcls) << 32) | (uint64_t(qr.cand_src_prev_cls[c]) << 16) | qr.cand_val_cls[c];
            double sp = 0.5;
            if (gate_src_cls.find(ks, sh, st) && st >= 2) sp = (double(sh) + 0.5) / (double(st) + 1.0);
            double ml_boost = std::pow(2.0, double(qr.cand_mlen[c] - 1));
            double rec_boost = 1.0 / (1.0 + 0.001 * double(rt.len - qr.cand_j[c]));
            cw[c] = (sp + 0.01) * ml_boost * rec_boost;
            sum_w += cw[c];
        }
        if (sum_w <= 0.0 || gate_p <= 0.01) return 0.0;
        for (int c = 0; c < qr.n_cands; ++c) {
            double w = cw[c] / sum_w;
            bool merged = false;
            for (auto& kv : out_cands) if (kv.first == qr.cands[c]) { kv.second += w; merged = true; break; }
            if (!merged) out_cands.emplace_back(qr.cands[c], w);
        }
        return std::min(0.99995, gate_p);
    }

    void serialize(BinWriter& w) const {
        w.u8(active ? 1 : 0);
        gate_qtok.serialize(w); gate_qcls.serialize(w); gate_src_cls.serialize(w); gate_global.serialize(w);
    }
    void deserialize(BinReader& r) {
        active = (r.u8() != 0);
        gate_qtok.deserialize(r); gate_qcls.deserialize(r); gate_src_cls.deserialize(r); gate_global.deserialize(r);
    }
    size_t disk_bytes() const {
        return 1 + gate_qtok.disk_bytes() + gate_qcls.disk_bytes() + gate_src_cls.disk_bytes() + gate_global.disk_bytes();
    }
};

// ---------------------------------------------------------------------------
// 2B. Generic Relative Copy-Cursor / Edit-Pointer Automaton (v2)
//
// Upgrades in v2 (100% domain-agnostic, zero hardcoded rules!):
//   - Uses BOTH exact characters (p-1, p, p+1) AND coarse unsupervised classes
//     (bi_coarse for p-3, p-2, p-1, p, p+1) so phonological/structural patterns
//     like CVC or sibilant endings generalize to 100% unseen novel stems!
//   - Predicts ACT_OTHER emission directly from `post_copy_tab` (with exact +
//     coarse-class backoff!) instead of letting global exact_ppmd pollute
//     the first suffix character!
//   - Tighter smoothing on high-confidence deterministic start gates!
// ---------------------------------------------------------------------------

enum CursorAction : uint8_t {
    ACT_COPY = 0,
    ACT_COPY_DBL = 1,
    ACT_SKIP = 2,
    ACT_OTHER = 3,
    ACT_NUM = 4
};

struct CursorRuntime {
    static constexpr uint32_t MAX_LEN = 512;
    std::vector<uint16_t> seg;
    bool in_copy = false;
    uint32_t p = 0;
    uint32_t copy_len = 0;
    uint16_t hdr[3] = {0, 0, 0};
    uint8_t hdr_len = 0;
    uint32_t copy_start_t = 0;

    void reset() {
        seg.clear(); in_copy = false; p = 0; copy_len = 0; hdr_len = 0; copy_start_t = 0;
    }

    bool can_copy() const { return p < seg.size() && !seg.empty() && p < copy_start_t; }
    uint16_t tok_copy() const { return seg[p]; }
    bool can_dbl() const { return p > 0 && p <= seg.size() && p <= copy_start_t; }
    uint16_t tok_dbl() const { return seg[p - 1]; }
    bool can_skip() const { return p + 1 < seg.size() && p + 1 < copy_start_t; }
    uint16_t tok_skip() const { return seg[p + 1]; }

    void observe(uint16_t x, bool reset_on_eos, int32_t eos_id, bool start_allowed_by_gate) {
        if (reset_on_eos && eos_id >= 0 && int32_t(x) == eos_id) { reset(); return; }
        uint32_t t = uint32_t(seg.size());

        if (in_copy) {
            if (p < copy_start_t && p < seg.size() && x == seg[p]) {
                p++; copy_len++;
            } else if (p > 0 && p <= copy_start_t && x == seg[p - 1]) {
                copy_len++; // doubled char: stay at p!
            } else if (p + 1 < copy_start_t && p + 1 < seg.size() && x == seg[p + 1]) {
                p += 2; copy_len++;
            } else {
                in_copy = false;
            }
        } else if (reset_on_eos && t >= 4 && start_allowed_by_gate && x == seg[0]) {
            in_copy = true; p = 1; copy_len = 1; copy_start_t = t;
            hdr_len = uint8_t(std::min<uint32_t>(3, t));
            for (uint8_t k = 0; k < hdr_len; ++k) hdr[k] = seg[t - hdr_len + k];
        }
        if (seg.size() < MAX_LEN) seg.push_back(x);
    }

    // Multi-resolution keys combining exact tokens, bi_med, and bi_coarse (with p-3..p+1!)
    void action_keys(const ClassView& cv_coarse, uint32_t V,
                     uint64_t& k_exact, uint64_t& k_cls3, uint64_t& k_cls2, uint64_t& k_cls1) const {
        uint16_t tp  = (p < seg.size()) ? seg[p] : V;
        uint16_t tm1 = (p >= 1 && p - 1 < seg.size()) ? seg[p - 1] : V;
        uint16_t cp   = (p < seg.size()) ? cv_coarse.get(seg[p]) : cv_coarse.K;
        uint16_t cpm1 = (p >= 1 && p - 1 < seg.size()) ? cv_coarse.get(seg[p - 1]) : cv_coarse.K;
        uint16_t cpm2 = (p >= 2 && p - 2 < seg.size()) ? cv_coarse.get(seg[p - 2]) : cv_coarse.K;
        uint16_t cpm3 = (p >= 3 && p - 3 < seg.size()) ? cv_coarse.get(seg[p - 3]) : cv_coarse.K;
        uint8_t at_hdr_end = (p == copy_start_t || (p < seg.size() && p > 0 && seg[p] != seg[0] && p + 2 >= copy_start_t)) ? 1 : 0;
        uint8_t dbl = (seg.size() >= 2 && seg.back() == seg[seg.size() - 2]) ? 1 : 0;
        uint8_t p_eq_prev = (p >= 2 && seg[p - 1] == seg[p - 2]) ? 1 : 0;

        uint16_t h1 = hdr_len >= 1 ? hdr[hdr_len - 1] : V;
        uint16_t h2 = hdr_len >= 2 ? hdr[hdr_len - 2] : V;
        uint16_t h3 = hdr_len >= 3 ? hdr[hdr_len - 3] : V;
        uint64_t h_sig = hash_u32_pair((uint32_t(h3) << 16) | h2, uint32_t(h1), 503);
        uint64_t flags = uint64_t(dbl | (p_eq_prev << 1) | (at_hdr_end << 2));

        // Exact token suffix key (handles specific sibilant/edge letters like s/x/z!)
        k_exact = hash_u64_mix(h_sig, hash_u32_pair((uint32_t(tm1) << 16) | tp, uint32_t(cpm2), 511) ^ (flags << 60));
        // Coarse 3-char context (p-3, p-2, p-1, p) — generalizes CVC doubling & phonological rules!
        k_cls3  = hash_u64_mix(h_sig, hash_u32_pair((uint32_t(cpm3) << 16) | cpm2, (uint32_t(cpm1) << 16) | cp, 521) ^ (flags << 60));
        // Coarse 2-char context (p-2, p-1, p)
        k_cls2  = hash_u64_mix(h_sig, hash_u32_pair((uint32_t(cpm2) << 16) | cpm1, uint32_t(cp), 541) ^ (flags << 60));
        // Coarse 1-char context (p-1, p)
        k_cls1  = hash_u64_mix(h_sig, hash_u32_pair(uint32_t(cpm1), uint32_t(cp), 557) ^ (flags << 60));
    }
};

struct CopyCursorModel {
    bool active = false;
    bool reset_on_eos_mode = false;

    GateTable start_gate3, start_gate2;
    CompactCountTable act_exact, act_cls3, act_cls2, act_cls1;
    // Post-copy emission tables (exact + coarse-class backoff!)
    CompactCountTable post_exact;   // (hdr, prev2, prev, p_prev_tok) -> next_tok
    CompactCountTable post_cls;     // (hdr, prev2_cls, prev_cls, p_prev_cls) -> next_tok
    CompactCountTable post_hdr_tok; // (hdr, prev_tok) -> next_tok

    static uint64_t hdr_sig(const uint16_t hdr[3], uint8_t hdr_len, uint32_t V) {
        uint16_t h1 = hdr_len >= 1 ? hdr[hdr_len - 1] : uint16_t(V);
        uint16_t h2 = hdr_len >= 2 ? hdr[hdr_len - 2] : uint16_t(V);
        uint16_t h3 = hdr_len >= 3 ? hdr[hdr_len - 3] : uint16_t(V);
        return hash_u32_pair((uint32_t(h3) << 16) | h2, uint32_t(h1), 631);
    }

    void record_post(const uint16_t hdr[3], uint8_t hdr_len, uint16_t prev2, uint16_t prev,
                     uint16_t p_prev_tok, uint16_t target, const ClassView& cv_c, uint32_t V) {
        uint64_t hs = hdr_sig(hdr, hdr_len, V);
        uint16_t pc = p_prev_tok < V ? cv_c.get(p_prev_tok) : cv_c.K;
        uint16_t c1 = prev < V ? cv_c.get(prev) : cv_c.K;
        uint16_t c2 = prev2 < V ? cv_c.get(prev2) : cv_c.K;
        post_exact.add(hash_u64_mix(hs, hash_u32_pair((uint32_t(prev2) << 16) | prev, p_prev_tok, 641)), target, 1);
        post_cls.add(hash_u64_mix(hs, hash_u32_pair((uint32_t(c2) << 16) | c1, pc, 647)), target, 1);
        post_hdr_tok.add(hash_u64_mix(hs, uint64_t(prev) + 1ULL), target, 1);
    }

    bool predict_post_dist(const uint16_t hdr[3], uint8_t hdr_len, uint16_t prev2, uint16_t prev,
                           uint16_t p_prev_tok, const ClassView& cv_c, uint32_t V, double* out) const {
        uint64_t hs = hdr_sig(hdr, hdr_len, V);
        uint16_t pc = p_prev_tok < V ? cv_c.get(p_prev_tok) : cv_c.K;
        uint16_t c1 = prev < V ? cv_c.get(prev) : cv_c.K;
        uint16_t c2 = prev2 < V ? cv_c.get(prev2) : cv_c.K;

        CompactDistView dv;
        bool any = false;
        std::vector<double> tmp(V, 0.0);
        auto add_dv = [&](const CompactDistView& d, double w, double alpha) {
            if (!any) { for (uint32_t v = 0; v < V; ++v) out[v] = 0.0; any = true; }
            else { for (uint32_t v = 0; v < V; ++v) out[v] *= (1.0 - w); }
            double denom = double(d.total) + alpha * double(V);
            double uni = w * alpha / denom;
            for (uint32_t v = 0; v < V; ++v) out[v] += uni;
            double sc = w / denom;
            for (int i = 0; i < d.len; ++i) out[d.tok_at(i)] += sc * double(d.cnt_at(i));
        };

        if (post_hdr_tok.find(hash_u64_mix(hs, uint64_t(prev) + 1ULL), dv) && dv.total >= 1) {
            add_dv(dv, 1.0, 0.05);
        }
        if (post_cls.find(hash_u64_mix(hs, hash_u32_pair((uint32_t(c2) << 16) | c1, pc, 647)), dv) && dv.total >= 1) {
            add_dv(dv, double(dv.total) / (double(dv.total) + 1.0), 0.02);
        }
        if (post_exact.find(hash_u64_mix(hs, hash_u32_pair((uint32_t(prev2) << 16) | prev, p_prev_tok, 641)), dv) && dv.total >= 1) {
            add_dv(dv, double(dv.total) / (double(dv.total) + 0.5), 0.01);
        }
        return any;
    }

    void train(const std::vector<uint16_t>& data, uint32_t V, const ClassView& cv_coarse,
               bool reset_on_eos, int32_t eos_id, bool enabled = true) {
        active = false;
        reset_on_eos_mode = reset_on_eos;
        if (!enabled || !reset_on_eos || eos_id < 0 || data.size() < 200) return;

        start_gate3.init(256); start_gate2.init(128);
        std::vector<uint16_t> seg; seg.reserve(128);
        for (size_t t = 0; t < data.size(); ++t) {
            uint16_t x = data[t];
            if (int32_t(x) == eos_id) { seg.clear(); continue; }
            if (seg.size() >= 4) {
                bool is_p0 = (x == seg[0]);
                uint16_t t1 = seg[seg.size() - 1], t2 = seg[seg.size() - 2], t3 = seg[seg.size() - 3];
                start_gate3.add(hash_u32_pair((uint32_t(t3) << 16) | t2, uint32_t(t1), 601), is_p0);
                start_gate2.add(hash_u32_pair(uint32_t(t2), uint32_t(t1), 613), is_p0);
            }
            if (seg.size() < CursorRuntime::MAX_LEN) seg.push_back(x);
        }
        start_gate3.finalize(5); start_gate2.finalize(5);

        bool found_strong = false;
        for (const auto& e : start_gate3.tab) if (e.used && e.total >= 10 && double(e.hits) / double(e.total) >= 0.65) { found_strong = true; break; }
        if (!found_strong) {
            for (const auto& e : start_gate2.tab) if (e.used && e.total >= 10 && double(e.hits) / double(e.total) >= 0.65) { found_strong = true; break; }
        }
        if (!found_strong) { start_gate3 = GateTable{}; start_gate2 = GateTable{}; return; }

        active = true;
        act_exact.init_build(512); act_cls3.init_build(512); act_cls2.init_build(256); act_cls1.init_build(128);
        post_exact.init_build(512); post_cls.init_build(512); post_hdr_tok.init_build(256);

        CursorRuntime rt; rt.reset();
        bool in_post = false;
        uint16_t post_hdr[3] = {0, 0, 0};
        uint8_t post_hdr_len = 0;
        uint16_t post_p_prev_tok = V;

        for (size_t t = 0; t < data.size(); ++t) {
            uint16_t x = data[t];
            if (int32_t(x) == eos_id) {
                if (rt.in_copy) {
                    uint64_t ke, k3, k2, k1;
                    rt.action_keys(cv_coarse, V, ke, k3, k2, k1);
                    act_exact.add(ke, ACT_OTHER, 1); act_cls3.add(k3, ACT_OTHER, 1);
                    act_cls2.add(k2, ACT_OTHER, 1); act_cls1.add(k1, ACT_OTHER, 1);
                    if (!rt.seg.empty()) {
                        uint16_t prev = rt.seg.back();
                        uint16_t prev2 = rt.seg.size() >= 2 ? rt.seg[rt.seg.size() - 2] : uint16_t(V);
                        uint16_t ppt = (rt.p >= 1 && rt.p - 1 < rt.seg.size()) ? rt.seg[rt.p - 1] : uint16_t(V);
                        record_post(rt.hdr, rt.hdr_len, prev2, prev, ppt, x, cv_coarse, V);
                    }
                } else if (in_post && !rt.seg.empty()) {
                    uint16_t prev = rt.seg.back();
                    uint16_t prev2 = rt.seg.size() >= 2 ? rt.seg[rt.seg.size() - 2] : uint16_t(V);
                    record_post(post_hdr, post_hdr_len, prev2, prev, post_p_prev_tok, x, cv_coarse, V);
                }
                rt.reset(); in_post = false; continue;
            }

            if (rt.in_copy) {
                uint64_t ke, k3, k2, k1;
                rt.action_keys(cv_coarse, V, ke, k3, k2, k1);
                uint8_t act = ACT_OTHER;
                if (rt.can_copy() && x == rt.tok_copy()) act = ACT_COPY;
                else if (rt.can_dbl() && x == rt.tok_dbl()) act = ACT_COPY_DBL;
                else if (rt.can_skip() && x == rt.tok_skip()) act = ACT_SKIP;
                act_exact.add(ke, act, 1); act_cls3.add(k3, act, 1);
                act_cls2.add(k2, act, 1); act_cls1.add(k1, act, 1);

                if (act == ACT_OTHER) {
                    in_post = true;
                    post_hdr_len = rt.hdr_len;
                    for (int k = 0; k < 3; ++k) post_hdr[k] = rt.hdr[k];
                    post_p_prev_tok = (rt.p >= 1 && rt.p - 1 < rt.seg.size()) ? rt.seg[rt.p - 1] : uint16_t(V);
                    uint16_t prev = rt.seg.back();
                    uint16_t prev2 = rt.seg.size() >= 2 ? rt.seg[rt.seg.size() - 2] : uint16_t(V);
                    record_post(post_hdr, post_hdr_len, prev2, prev, post_p_prev_tok, x, cv_coarse, V);
                }
                rt.observe(x, reset_on_eos, eos_id, false);
            } else {
                if (in_post && !rt.seg.empty()) {
                    uint16_t prev = rt.seg.back();
                    uint16_t prev2 = rt.seg.size() >= 2 ? rt.seg[rt.seg.size() - 2] : uint16_t(V);
                    record_post(post_hdr, post_hdr_len, prev2, prev, post_p_prev_tok, x, cv_coarse, V);
                }
                rt.observe(x, reset_on_eos, eos_id, is_start_trigger(rt));
            }
        }
        act_exact.finalize(ACT_NUM, 1, false); act_cls3.finalize(ACT_NUM, 1, false);
        act_cls2.finalize(ACT_NUM, 1, false); act_cls1.finalize(ACT_NUM, 1, false);
        post_exact.finalize(V, 1, false); post_cls.finalize(V, 1, false); post_hdr_tok.finalize(V, 1, false);
    }

    double start_prob(const CursorRuntime& rt) const {
        if (!active || rt.in_copy || rt.seg.size() < 4) return 0.0;
        uint16_t t1 = rt.seg[rt.seg.size() - 1], t2 = rt.seg[rt.seg.size() - 2], t3 = rt.seg[rt.seg.size() - 3];
        uint32_t h = 0, tot = 0;
        if (start_gate3.find(hash_u32_pair((uint32_t(t3) << 16) | t2, uint32_t(t1), 601), h, tot) && tot >= 5) {
            return (double(h) + 0.05) / (double(tot) + 0.1);
        }
        if (start_gate2.find(hash_u32_pair(uint32_t(t2), uint32_t(t1), 613), h, tot) && tot >= 5) {
            return (double(h) + 0.05) / (double(tot) + 0.1);
        }
        return 0.0;
    }

    bool is_start_trigger(const CursorRuntime& rt) const { return start_prob(rt) >= 0.50; }

    bool predict_action_probs(const CursorRuntime& rt, const ClassView& cv_coarse, uint32_t V,
                              double p_act[ACT_NUM]) const {
        if (!active || !rt.in_copy) return false;
        uint64_t ke, k3, k2, k1;
        rt.action_keys(cv_coarse, V, ke, k3, k2, k1);
        CompactDistView dv;
        bool any = false;
        double prior[ACT_NUM] = {0.25, 0.25, 0.25, 0.25};
        auto blend = [&](const CompactCountTable& tab, uint64_t key, double damp, double alpha) {
            if (!tab.find(key, dv) || dv.total == 0) return;
            uint32_t c[ACT_NUM] = {0, 0, 0, 0};
            for (int i = 0; i < dv.len; ++i) c[dv.tok_at(i)] = dv.cnt_at(i);
            double w = any ? (double(dv.total) / (double(dv.total) + damp)) : 1.0;
            for (int a = 0; a < ACT_NUM; ++a) {
                double p = (double(c[a]) + alpha) / (double(dv.total) + alpha * double(ACT_NUM));
                prior[a] = w * p + (1.0 - w) * prior[a];
            }
            any = true;
        };
        blend(act_cls1, k1, 4.0, 0.05);
        blend(act_cls2, k2, 2.0, 0.03);
        blend(act_cls3, k3, 1.5, 0.02);
        blend(act_exact, ke, 1.0, 0.01);
        if (!any) return false;
        if (!rt.can_copy()) prior[ACT_COPY] = 0.0;
        if (!rt.can_dbl()) prior[ACT_COPY_DBL] = 0.0;
        if (!rt.can_skip()) prior[ACT_SKIP] = 0.0;
        double s = prior[0] + prior[1] + prior[2] + prior[3];
        if (s <= 0.0) return false;
        for (int a = 0; a < ACT_NUM; ++a) p_act[a] = prior[a] / s;
        return true;
    }

    void serialize(BinWriter& w) const {
        w.u8(active ? 1 : 0); w.u8(reset_on_eos_mode ? 1 : 0);
        start_gate3.serialize(w); start_gate2.serialize(w);
        act_exact.serialize(w); act_cls3.serialize(w); act_cls2.serialize(w); act_cls1.serialize(w);
        post_exact.serialize(w); post_cls.serialize(w); post_hdr_tok.serialize(w);
    }
    void deserialize(BinReader& r) {
        active = (r.u8() != 0); reset_on_eos_mode = (r.u8() != 0);
        start_gate3.deserialize(r); start_gate2.deserialize(r);
        act_exact.deserialize(r); act_cls3.deserialize(r); act_cls2.deserialize(r); act_cls1.deserialize(r);
        post_exact.deserialize(r); post_cls.deserialize(r); post_hdr_tok.deserialize(r);
    }
    size_t disk_bytes() const {
        return 2 + start_gate3.disk_bytes() + start_gate2.disk_bytes()
             + act_exact.disk_bytes() + act_cls3.disk_bytes() + act_cls2.disk_bytes() + act_cls1.disk_bytes()
             + post_exact.disk_bytes() + post_cls.disk_bytes() + post_hdr_tok.disk_bytes();
    }
};

} // namespace ec_fcam
