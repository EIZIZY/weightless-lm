#pragma once

#include "common.hpp"
#include "token_codes.hpp"
#include <array>
#include <cmath>
#include <numeric>
#include <unordered_map>

namespace hdc_blt {

// Helper: LEB128 varint encoding for compact exact on-disk state_bytes
inline void write_varint(BinWriter& bw, uint64_t x) {
    while (x >= 0x80) {
        bw.write<uint8_t>(static_cast<uint8_t>((x & 0x7F) | 0x80));
        x >>= 7;
    }
    bw.write<uint8_t>(static_cast<uint8_t>(x));
}

// Compact sparse bucket table for SDM & role-bound context counts.
// v2 Upgrade:
//   - Compact on-disk encoding: uint8_t tok when V<=256, varint counts, NO redundant totals array!
//   - Stores exact (n1, n2, n3, n4) count-of-counts for Chen-Goodman D1/D2/D3+ discounting (0 learned weights!).
//   - Zero 2^k fan-in explosion!
struct SparseBucketTable {
    struct Entry {
        uint16_t tok;
        uint16_t cnt;
    };

    std::vector<uint64_t> keys;
    std::vector<uint32_t> totals;
    std::vector<uint32_t> offsets;
    std::vector<uint16_t> lens;
    std::vector<Entry> pool;

    // Exact closed-form Chen-Goodman count-of-counts discounts (estimated strictly from train counts)
    double D1 = 0.70, D2 = 0.90, D3 = 1.15;

    std::vector<int32_t> ht;
    uint64_t ht_mask = 0;

    struct BuildMap {
        std::vector<std::pair<uint64_t, std::vector<Entry>>> items;
        std::unordered_map<uint64_t, uint32_t> idx;
        void clear() { items.clear(); idx.clear(); }
        inline void add(uint64_t key, uint16_t tok) {
            auto it = idx.find(key);
            if (it == idx.end()) {
                uint32_t id = static_cast<uint32_t>(items.size());
                idx.emplace(key, id);
                items.emplace_back(key, std::vector<Entry>{{tok, 1}});
                return;
            }
            auto& vec = items[it->second].second;
            for (auto& e : vec) {
                if (e.tok == tok) {
                    if (e.cnt < 65535) e.cnt++;
                    return;
                }
            }
            vec.push_back({tok, 1});
        }
    };

    void estimate_discounts() {
        uint64_t n1 = 0, n2 = 0, n3 = 0, n4 = 0;
        for (const auto& e : pool) {
            if (e.cnt == 1) n1++;
            else if (e.cnt == 2) n2++;
            else if (e.cnt == 3) n3++;
            else if (e.cnt == 4) n4++;
        }
        if (n1 > 0 && n2 > 0) {
            double Y = double(n1) / (double(n1) + 2.0 * double(n2));
            D1 = std::clamp(1.0 - 2.0 * Y * double(n2) / double(n1), 0.15, 0.98);
            if (n3 > 0) D2 = std::clamp(2.0 - 3.0 * Y * double(n3) / double(n2), 0.30, 1.85);
            else D2 = D1;
            if (n4 > 0 && n3 > 0) D3 = std::clamp(3.0 - 4.0 * Y * double(n4) / double(n3), 0.50, 2.75);
            else D3 = D2;
        }
    }

    inline double discount_for(uint16_t c) const {
        if (c == 1) return D1;
        if (c == 2) return D2;
        return D3;
    }

    void freeze_from(BuildMap& bm, uint32_t min_total = 1, uint32_t min_entry = 1, size_t max_entries = 0) {
        keys.clear(); totals.clear(); offsets.clear(); lens.clear(); pool.clear();
        // Estimate discounts BEFORE pruning so D1/D2/D3 reflect true train count distribution!
        uint64_t n1 = 0, n2 = 0, n3 = 0, n4 = 0;
        for (const auto& [k, vec] : bm.items) {
            for (const auto& e : vec) {
                if (e.cnt == 1) n1++; else if (e.cnt == 2) n2++; else if (e.cnt == 3) n3++; else if (e.cnt == 4) n4++;
            }
        }
        if (n1 > 0 && n2 > 0) {
            double Y = double(n1) / (double(n1) + 2.0 * double(n2));
            D1 = std::clamp(1.0 - 2.0 * Y * double(n2) / double(n1), 0.15, 0.98);
            if (n3 > 0) D2 = std::clamp(2.0 - 3.0 * Y * double(n3) / double(n2), 0.30, 1.85);
            else D2 = D1;
            if (n4 > 0 && n3 > 0) D3 = std::clamp(3.0 - 4.0 * Y * double(n4) / double(n3), 0.50, 2.75);
            else D3 = D2;
        }

        // Optional budget cap: sort buckets by descending total if max_entries > 0
        std::vector<uint32_t> ord(bm.items.size());
        std::iota(ord.begin(), ord.end(), 0);
        if (max_entries > 0) {
            std::vector<uint32_t> btot(bm.items.size(), 0);
            for (size_t i = 0; i < bm.items.size(); ++i) {
                for (const auto& e : bm.items[i].second) btot[i] += e.cnt;
            }
            std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return btot[a] > btot[b]; });
        }

        for (uint32_t bi : ord) {
            auto& [k, vec] = bm.items[bi];
            uint32_t tot = 0;
            uint16_t kept = 0;
            for (const auto& e : vec) {
                if (e.cnt >= min_entry) { tot += e.cnt; kept++; }
            }
            if (tot < min_total || kept == 0) continue;
            if (max_entries > 0 && pool.size() + kept > max_entries) break;
            keys.push_back(k);
            totals.push_back(tot);
            offsets.push_back(static_cast<uint32_t>(pool.size()));
            uint16_t added = 0;
            for (const auto& e : vec) {
                if (e.cnt >= min_entry && added < 65535) {
                    pool.push_back(e);
                    added++;
                }
            }
            lens.push_back(added);
        }
        bm.clear();
        quantize_discounts();
        rebuild_ht();
    }

    void rebuild_ht() {
        size_t n = keys.size();
        if (n == 0) { ht.clear(); ht_mask = 0; return; }
        size_t cap = 16;
        while (cap < n * 2) cap <<= 1;
        ht.assign(cap, -1);
        ht_mask = cap - 1;
        for (size_t i = 0; i < n; ++i) {
            size_t slot = static_cast<size_t>(mix64(keys[i])) & ht_mask;
            while (ht[slot] != -1) slot = (slot + 1) & ht_mask;
            ht[slot] = static_cast<int32_t>(i);
        }
    }

    inline int32_t find(uint64_t key) const {
        if (ht.empty()) return -1;
        size_t slot = static_cast<size_t>(mix64(key)) & ht_mask;
        while (true) {
            int32_t id = ht[slot];
            if (id < 0) return -1;
            if (keys[id] == key) return id;
            slot = (slot + 1) & ht_mask;
        }
    }

    // Exact collision-free serialization (full 64-bit keys + quantized Q8 D1/D2/D3 + varint lens/counts).
    // Round-trip identical: in-RAM evaluation quantizes D1/D2/D3 identically via quantize_discounts().
    void quantize_discounts() {
        D1 = std::clamp(std::round(D1 * 100.0), 0.0, 255.0) / 100.0;
        D2 = std::clamp(std::round(D2 * 100.0), 0.0, 255.0) / 100.0;
        D3 = std::clamp(std::round(D3 * 100.0), 0.0, 255.0) / 100.0;
    }

    void serialize(BinWriter& bw, int V) const {
        uint64_t n = keys.size();
        write_varint(bw, n);
        if (n == 0) return;
        bw.write<uint8_t>(static_cast<uint8_t>(std::clamp(std::round(D1 * 100.0), 0.0, 255.0)));
        bw.write<uint8_t>(static_cast<uint8_t>(std::clamp(std::round(D2 * 100.0), 0.0, 255.0)));
        bw.write<uint8_t>(static_cast<uint8_t>(std::clamp(std::round(D3 * 100.0), 0.0, 255.0)));
        for (size_t i = 0; i < n; ++i) {
            bw.write<uint64_t>(keys[i]);
            write_varint(bw, lens[i]);
            uint32_t off = offsets[i];
            for (uint16_t j = 0; j < lens[i]; ++j) {
                if (V <= 256) bw.write<uint8_t>(static_cast<uint8_t>(pool[off + j].tok));
                else bw.write<uint16_t>(pool[off + j].tok);
                write_varint(bw, pool[off + j].cnt);
            }
        }
    }

    void deserialize(BinReader& br, int V) {
        keys.clear(); totals.clear(); offsets.clear(); lens.clear(); pool.clear();
        uint64_t n = read_varint_b(br);
        if (n == 0) { ht.clear(); ht_mask = 0; return; }
        D1 = br.read<uint8_t>() / 100.0;
        D2 = br.read<uint8_t>() / 100.0;
        D3 = br.read<uint8_t>() / 100.0;
        keys.resize(static_cast<size_t>(n));
        totals.resize(static_cast<size_t>(n));
        offsets.resize(static_cast<size_t>(n));
        lens.resize(static_cast<size_t>(n));
        for (size_t i = 0; i < n; ++i) {
            keys[i] = br.read<uint64_t>();
            uint16_t l = static_cast<uint16_t>(read_varint_b(br));
            lens[i] = l;
            offsets[i] = static_cast<uint32_t>(pool.size());
            uint32_t tot = 0;
            for (uint16_t j = 0; j < l; ++j) {
                uint16_t tok = (V <= 256) ? uint16_t(br.read<uint8_t>()) : br.read<uint16_t>();
                uint16_t cnt = static_cast<uint16_t>(read_varint_b(br));
                pool.push_back({tok, cnt});
                tot += cnt;
            }
            totals[i] = tot;
        }
        rebuild_ht();
    }

    bool empty() const { return keys.empty(); }
};

// Self-learned Balanced Push/Pop Stack Cell Discovery (zero hardcoded bracket IDs!).
struct StackAutomaton {
    bool active = false;
    std::vector<int16_t> role;      // 0 = neutral, +1..+M = open pair id, -1..-M = close pair id
    std::vector<uint16_t> open_of;
    std::vector<uint16_t> close_of;

    void serialize(BinWriter& bw) const {
        bw.write(active);
        if (!active) return;
        bw.write_vec(open_of);
        bw.write_vec(close_of);
    }

    void deserialize(BinReader& br, int V) {
        active = br.read<bool>();
        role.assign(V, 0);
        open_of.clear();
        close_of.clear();
        if (!active) return;
        br.read_vec(open_of);
        br.read_vec(close_of);
        for (size_t i = 0; i < open_of.size(); ++i) {
            role[open_of[i]] = static_cast<int16_t>(i + 1);
            role[close_of[i]] = -static_cast<int16_t>(i + 1);
        }
    }

    void discover(const DataSet& ds) {
        active = false;
        const int V = ds.V;
        role.assign(V, 0);
        open_of.clear();
        close_of.clear();
        if (V < 4 || ds.tokens.size() < 200) return;

        std::vector<uint64_t> cnt(V, 0);
        for (uint16_t t : ds.tokens) cnt[t]++;
        std::vector<int> cands;
        for (int v = 0; v < V; ++v) if (v != ds.eos_id && cnt[v] >= 20) cands.push_back(v);
        if (cands.size() < 2 || cands.size() > 256) return;

        size_t N = ds.tokens.size();
        std::vector<std::pair<size_t, size_t>> segs;
        if (ds.reset_on_eos && ds.eos_id >= 0) {
            size_t s = 0;
            for (size_t i = 0; i < N && segs.size() < 2000; ++i) {
                if (ds.tokens[i] == ds.eos_id) {
                    if (i > s) segs.emplace_back(s, i);
                    s = i + 1;
                }
            }
        } else {
            // Continuous stream: check nesting across fixed 256-token chunks (unbiased, zero reset_on_eos gate!)
            for (size_t s = 0; s + 64 <= N && segs.size() < 1000; s += 256) {
                segs.emplace_back(s, std::min(s + 256, N));
            }
        }
        if (segs.size() < 20) return;

        int C = static_cast<int>(cands.size());
        std::vector<int> tok2c(V, -1);
        for (int i = 0; i < C; ++i) tok2c[cands[i]] = i;

        std::vector<uint32_t> seg_cnt(segs.size() * C, 0);
        std::vector<int32_t> first_pos(segs.size() * C, -1);
        for (size_t si = 0; si < segs.size(); ++si) {
            auto [a, b] = segs[si];
            for (size_t i = a; i < b; ++i) {
                int ci = tok2c[ds.tokens[i]];
                if (ci >= 0) {
                    seg_cnt[si * C + ci]++;
                    if (first_pos[si * C + ci] < 0) first_pos[si * C + ci] = static_cast<int32_t>(i - a);
                }
            }
        }

        struct PairCand { int a, b; uint64_t score; };
        std::vector<PairCand> found;
        for (int i = 0; i < C; ++i) {
            for (int j = 0; j < C; ++j) {
                if (i == j) continue;
                uint64_t ca = cnt[cands[i]], cb = cnt[cands[j]];
                if (ca * 10 < cb * 9 || cb * 10 < ca * 9) continue;
                size_t both_nz = 0, eq_cnt = 0, a_first = 0;
                for (size_t si = 0; si < segs.size(); ++si) {
                    uint32_t xa = seg_cnt[si * C + i];
                    uint32_t xb = seg_cnt[si * C + j];
                    if (xa == xb) eq_cnt++;
                    if (xa > 0 || xb > 0) {
                        both_nz++;
                        int32_t pa = first_pos[si * C + i];
                        int32_t pb = first_pos[si * C + j];
                        if (pa >= 0 && (pb < 0 || pa < pb)) a_first++;
                    }
                }
                if (both_nz < 15) continue;
                if (eq_cnt * 100 < segs.size() * 98) continue;
                if (a_first * 100 < both_nz * 98) continue;
                int ta = cands[i], tb = cands[j];
                size_t bad = 0;
                for (size_t si = 0; si < segs.size(); ++si) {
                    int bal = 0;
                    auto [a, b] = segs[si];
                    for (size_t p = a; p < b; ++p) {
                        int t = ds.tokens[p];
                        if (t == ta) ++bal;
                        else if (t == tb) { --bal; if (bal < 0) { ++bad; break; } }
                    }
                    if (bal != 0) ++bad;
                }
                if (bad * 100 <= segs.size() * 2) found.push_back({i, j, ca + cb});
            }
        }
        if (found.empty()) return;
        std::sort(found.begin(), found.end(), [](const auto& x, const auto& y) { return x.score > y.score; });

        std::vector<bool> used(C, false);
        for (const auto& pc : found) {
            if (used[pc.a] || used[pc.b]) continue;
            int ta = cands[pc.a], tb = cands[pc.b];
            int pid = static_cast<int>(open_of.size()) + 1;
            std::vector<int> stk;
            size_t close_ok = 0, close_tot = 0;
            for (size_t si = 0; si < segs.size(); ++si) {
                stk.clear();
                auto [a, b] = segs[si];
                for (size_t p = a; p < b; ++p) {
                    int t = ds.tokens[p];
                    int r = (t == ta) ? pid : (t == tb) ? -pid : role[t];
                    if (r > 0) stk.push_back(r);
                    else if (r < 0) {
                        ++close_tot;
                        if (!stk.empty() && stk.back() == -r) { stk.pop_back(); ++close_ok; }
                    }
                }
            }
            if (close_tot > 0 && close_ok * 100 >= close_tot * 98) {
                used[pc.a] = true; used[pc.b] = true;
                role[ta] = static_cast<int16_t>(pid);
                role[tb] = static_cast<int16_t>(-pid);
                open_of.push_back(static_cast<uint16_t>(ta));
                close_of.push_back(static_cast<uint16_t>(tb));
            }
        }
        active = !open_of.empty();
    }
};

// Self-learned Discrete 2:1 Boolean MUX Latch Cell (zero backprop, inspired by Ovin & Liwicki 2026).
// v2 Upgrade:
//   - Also supports BOS-relative latches (prev_cls = 0xFFFE => segment offset 0 or 1!)
//   - Scores triggers by MAX per-context conditional entropy gain (discovers long-range dependencies
//     even when the target slot is only 2% of a mixed corpus, e.g. S-V agreement inside syntax_ood!)
struct MuxLatchCell {
    bool active = false;
    uint16_t prev_cls = 0;   // 0xFFFF = wildcard, 0xFFFE = segment start (pos 0/1/2), else cls_local(x_{t-1})
    uint16_t cur_cls = 0;    // for BOS latch: seg_pos (0, 1, 2); else cls_local(x_t) or 0xFFFF
    uint8_t n_bits = 0;      // 0 = disabled/raw, >0 = learned MDL multi-bit cluster map (1..3 bits -> 1..8 states)
    std::vector<uint8_t> tok_map; // compact integer state ID (0 = unknown/skip, 1..K = cluster)
    std::vector<uint8_t> trig_pcs; // MDL-verified prev_cls triggers (ONLY fire latch on these classes!)
    double info_gain = 0.0;

    inline bool has_map() const { return n_bits > 0 && !tok_map.empty(); }
    inline int mapped(int tok) const { return (tok >= 0 && tok < int(tok_map.size())) ? int(tok_map[tok]) : 0; }
    inline bool allow_pc(int pc) const { return pc >= 0 && pc < int(trig_pcs.size()) && trig_pcs[pc] != 0; }

    void serialize(BinWriter& bw) const {
        bw.write(active);
        bw.write(prev_cls);
        bw.write(cur_cls);
        bw.write(n_bits);
        if (n_bits > 0) { bw.write_vec(tok_map); bw.write_vec(trig_pcs); }
    }

    inline bool fires(int seg_pos, int c_prev, int c_cur) const {
        if (!active) return false;
        if (prev_cls == 0xFFFE) return seg_pos == int(cur_cls);
        bool mp = (prev_cls == 0xFFFF) || (c_prev == prev_cls);
        bool mc = (cur_cls == 0xFFFF) || (c_cur == cur_cls);
        return mp && mc;
    }
};

struct MuxLatchBank {
    std::vector<MuxLatchCell> cells;

    void serialize(BinWriter& bw) const {
        write_varint(bw, cells.size());
        for (const auto& c : cells) c.serialize(bw);
    }

    void deserialize(BinReader& br) {
        size_t n = static_cast<size_t>(read_varint_b(br));
        cells.resize(n);
        for (size_t i = 0; i < n; ++i) {
            cells[i].active = br.read<bool>();
            cells[i].prev_cls = br.read<uint16_t>();
            cells[i].cur_cls = br.read<uint16_t>();
            cells[i].n_bits = br.read<uint8_t>();
            if (cells[i].n_bits > 0) { br.read_vec(cells[i].tok_map); br.read_vec(cells[i].trig_pcs); }
        }
    }

    void discover(const DataSet& ds, const TokenCodebook& cb, int max_cells = 4) {
        cells.clear();
        const size_t N = ds.tokens.size();
        if (N < 500 || cb.K_local < 2) return;

        const int K = cb.K_local;
        std::vector<uint32_t> trig_cnt(K * K, 0);
        for (size_t i = 1; i < N; ++i) {
            if (ds.reset_on_eos && ds.tokens[i - 1] == ds.eos_id) continue;
            trig_cnt[cb.cls_local[ds.tokens[i - 1]] * K + cb.cls_local[ds.tokens[i]]]++;
        }

        struct Cand { uint16_t pc, cc; uint32_t cnt; double score; };
        std::vector<Cand> cands;
        // Always test segment-start BOS-relative latches (pos 0, 1, 2) if reset_on_eos!
        if (ds.reset_on_eos) {
            cands.push_back({0xFFFE, 0, 1000, 0.0});
            cands.push_back({0xFFFE, 1, 1000, 0.0});
            cands.push_back({0xFFFE, 2, 1000, 0.0});
        }
        // Top (prev_cls, cur_cls) triggers
        std::vector<Cand> pc_cands;
        for (int a = 0; a < K; ++a) {
            for (int b = 0; b < K; ++b) {
                uint32_t c = trig_cnt[a * K + b];
                if (c >= 40 && c * 4 < N) pc_cands.push_back({static_cast<uint16_t>(a), static_cast<uint16_t>(b), c, 0.0});
            }
        }
        std::sort(pc_cands.begin(), pc_cands.end(), [](const auto& x, const auto& y) { return x.cnt > y.cnt; });
        if (pc_cands.size() > 32) pc_cands.resize(32);
        cands.insert(cands.end(), pc_cands.begin(), pc_cands.end());

        // Single-class triggers
        std::vector<uint32_t> single_cnt(K, 0);
        for (int a = 0; a < K; ++a) for (int b = 0; b < K; ++b) single_cnt[b] += trig_cnt[a * K + b];
        for (int b = 0; b < K; ++b) {
            if (single_cnt[b] >= 60 && single_cnt[b] * 4 < N) {
                cands.push_back({0xFFFF, static_cast<uint16_t>(b), single_cnt[b], 0.0});
            }
        }

        const size_t eval_N = std::min<size_t>(N, 80000);
        int prev_eos = ds.reset_on_eos ? ds.eos_id : -1;

        for (auto& cand : cands) {
            int latch = -1, age = 0, seg_pos = 0;
            // Measure conditional entropy reduction I(cls_wide(latch) ; x_t | cls_local(x_{t-1})=c)
            // for EACH context bin c at distance >= 3 from last write!
            std::unordered_map<uint64_t, uint32_t> joint, m_ctx, prev_tok;
            std::vector<uint32_t> m_prev(K, 0);
            uint64_t obs = 0;
            for (size_t i = 1; i < eval_N; ++i) {
                int xprev = ds.tokens[i - 1];
                if (xprev == prev_eos) { latch = -1; age = 0; seg_pos = 0; continue; }
                // Update latch with xprev (which sits at seg_pos)
                int cp2 = (i >= 2 && ds.tokens[i - 2] != prev_eos && seg_pos > 0) ? cb.cls_local[ds.tokens[i - 2]] : -1;
                int cc2 = cb.cls_local[xprev];
                if (MuxLatchCell{true, cand.pc, cand.cc, 0, {}, {}, 0.0}.fires(seg_pos, cp2, cc2)) { latch = xprev; age = 0; }
                else if (latch >= 0) age++;

                int xcur = ds.tokens[i];
                if (latch >= 0 && age >= 2) {
                    int cp = cb.cls_local[xprev];
                    int cl = cb.cls_wide[latch];
                    joint[(uint64_t(cp) << 32) | (uint64_t(cl) << 16) | uint64_t(xcur)]++;
                    m_ctx[(uint64_t(cp) << 16) | uint64_t(cl)]++;
                    prev_tok[(uint64_t(cp) << 16) | uint64_t(xcur)]++;
                    m_prev[cp]++;
                    obs++;
                }
                seg_pos++;
            }
            if (obs < 100) { cand.score = 0.0; continue; }

            // Per-context entropy reduction (catches targeted long-range rules like S-V agreement!)
            std::vector<double> h_base(K, 0.0), h_cond(K, 0.0);
            std::vector<uint32_t> n_bins(K, 0);
            for (const auto& [kp, c] : prev_tok) {
                int cp = static_cast<int>(kp >> 16);
                double p = double(c) / m_prev[cp];
                h_base[cp] -= p * std::log2(p);
            }
            for (const auto& [kc, ct] : m_ctx) {
                n_bins[static_cast<int>(kc >> 16)]++;
            }
            for (const auto& [kj, c] : joint) {
                int cp = static_cast<int>(kj >> 32);
                uint64_t kc = kj >> 16;
                double p = double(c) / m_ctx[kc];
                h_cond[cp] -= (double(c) / m_prev[cp]) * std::log2(p);
            }
            double total_gain_bits = 0.0;
            for (int cp = 0; cp < K; ++cp) {
                if (m_prev[cp] < 30) continue;
                double pen = 0.5 * double(n_bins[cp]) / double(m_prev[cp]);
                double ig = (h_base[cp] - h_cond[cp]) - pen;
                if (ig > 0.08) total_gain_bits += ig * double(m_prev[cp]);
            }
            cand.score = total_gain_bits / double(eval_N);
        }

        std::sort(cands.begin(), cands.end(), [](const auto& x, const auto& y) { return x.score > y.score; });
        for (const auto& c : cands) {
            if (static_cast<int>(cells.size()) >= max_cells) break;
            if (c.score <= 0.002) break;
            // Avoid exact duplicates
            bool dup = false;
            for (const auto& ex : cells) {
                if (ex.prev_cls == c.pc && ex.cur_cls == c.cc) dup = true;
            }
            if (dup) continue;
            cells.push_back({true, c.pc, c.cc, 0, {}, {}, c.score});
        }
        // v7: Learn compact multi-bit MDL equivalence maps for each discovered latch!
        // Works identically on continuous (non-reset_on_eos) AND segmented streams!
        for (auto& cell : cells) {
            if (cb.V > 300) continue;
            std::unordered_map<uint16_t, std::unordered_map<uint16_t, std::unordered_map<uint16_t, uint32_t>>> pc_lt_x;
            std::unordered_map<uint16_t, std::unordered_map<uint16_t, uint32_t>> pc_lt_n;
            std::unordered_map<uint16_t, uint32_t> pc_n;
            int latch = -1, age = 0, seg_pos = 0;
            for (size_t i = 1; i < eval_N; ++i) {
                int xprev = ds.tokens[i - 1];
                if (xprev == prev_eos) { latch = -1; age = 0; seg_pos = 0; continue; }
                int cp2 = (i >= 2 && ds.tokens[i - 2] != prev_eos && seg_pos > 0) ? cb.cls_local[ds.tokens[i - 2]] : -1;
                int cc2 = cb.cls_local[xprev];
                if (cell.fires(seg_pos, cp2, cc2)) { latch = xprev; age = 0; }
                else if (latch >= 0) age++;
                int xcur = ds.tokens[i];
                if (latch >= 0 && age >= 2) {
                    uint16_t pc = uint16_t(cb.cls_local[xprev]);
                    pc_lt_x[pc][uint16_t(latch)][uint16_t(xcur)]++;
                    pc_lt_n[pc][uint16_t(latch)]++;
                    pc_n[pc]++;
                }
                seg_pos++;
            }
            // Pick strongest trigger pc and merge equivalent latched tokens via G-test!
            uint16_t best_pc = 0; uint32_t best_n = 0;
            for (const auto& [pc, np] : pc_n) {
                if (np >= 100 && pc_lt_n[pc].size() >= 2 && pc_lt_n[pc].size() <= 64 && np > best_n) {
                    best_n = np; best_pc = pc;
                }
            }
            if (best_n == 0) continue;
            const auto& tm = pc_lt_x[best_pc];
            const auto& tt = pc_lt_n[best_pc];
            std::vector<uint16_t> ltoks;
            for (const auto& [lt, cnt] : tt) if (cnt >= 12) ltoks.push_back(lt);
            if (ltoks.size() < 2) continue;
            size_t nl = ltoks.size();
            std::vector<std::unordered_map<uint16_t, uint32_t>> prof(nl);
            std::vector<uint32_t> pn(nl, 0);
            for (size_t a = 0; a < nl; ++a) { prof[a] = tm.at(ltoks[a]); pn[a] = tt.at(ltoks[a]); }
            std::vector<uint8_t> alive(nl, 1);
            std::vector<uint16_t> parent(nl);
            for (size_t a = 0; a < nl; ++a) parent[a] = uint16_t(a);
            size_t curK = nl;
            auto g_bits = [](const std::unordered_map<uint16_t, uint32_t>& A, uint32_t Na,
                             const std::unordered_map<uint16_t, uint32_t>& B, uint32_t Nb, uint32_t& df_out) -> double {
                if (Na == 0 || Nb == 0) { df_out = 0; return 0.0; }
                double Nab = double(Na + Nb), d_nat = 0.0; uint32_t df = 0;
                for (const auto& [k, ca] : A) {
                    auto it = B.find(k); uint32_t cbv = (it != B.end()) ? it->second : 0;
                    double s = double(ca + cbv);
                    d_nat += double(ca) * std::log(double(ca) / (double(Na) * s / Nab));
                    if (cbv > 0) d_nat += double(cbv) * std::log(double(cbv) / (double(Nb) * s / Nab));
                    ++df;
                }
                for (const auto& [k, cbv] : B) if (A.find(k) == A.end()) {
                    d_nat += double(cbv) * std::log(double(cbv) / (double(Nb) * double(cbv) / Nab)); ++df;
                }
                df_out = (df > 0) ? (df - 1) : 0;
                return d_nat / std::log(2.0);
            };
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
                for (const auto& [x, cnt] : prof[bb]) prof[ba][x] += cnt;
                pn[ba] += pn[bb]; prof[bb].clear(); pn[bb] = 0; alive[bb] = 0;
                for (size_t i = 0; i < nl; ++i) if (parent[i] == bb) parent[i] = uint16_t(ba);
                curK--;
            }
            if (curK >= 2 && curK <= 8) {
                std::vector<uint8_t> remap(nl, 0); uint8_t cid = 1;
                for (size_t a = 0; a < nl; ++a) if (alive[a]) remap[a] = cid++;
                std::vector<uint8_t> tmap(cb.V, 0);
                for (size_t a = 0; a < nl; ++a) tmap[ltoks[a]] = remap[parent[a]];
                // Check strict BIC/MDL gain > 100 bits AND > 0.05 bpt on every pc!
                std::vector<uint8_t> tpcs(cb.K_local, 0);
                bool any_pc = false;
                for (const auto& [pc, np] : pc_n) {
                    if (np < 100 || pc >= cb.K_local) continue;
                    std::unordered_map<uint16_t, uint32_t> bm;
                    std::unordered_map<uint64_t, uint32_t> cm;
                    std::vector<uint32_t> ct(curK + 1, 0);
                    for (const auto& [lt, xm] : pc_lt_x[pc]) {
                        uint8_t cl = tmap[lt];
                        for (const auto& [x, cnt] : xm) {
                            bm[x] += cnt;
                            cm[(uint64_t(cl) << 16) | x] += cnt;
                            ct[cl] += cnt;
                        }
                    }
                    if (bm.size() < 2) continue;
                    double alpha = 0.5, bn = 0.0, ln = 0.0;
                    for (const auto& [x, cnt] : bm) bn += double(cnt) * (-std::log2((double(cnt) + alpha) / (double(np) + alpha * cb.V)));
                    for (const auto& [kx, cnt] : cm) {
                        uint8_t cl = uint8_t(kx >> 16);
                        ln += double(cnt) * (-std::log2((double(cnt) + alpha) / (double(ct[cl]) + alpha * cb.V)));
                    }
                    double pen = 0.5 * double((curK - 1) * (bm.size() - 1)) * std::log2(double(np));
                    if ((bn - ln - pen) > 100.0 && (bn - ln) / double(np) > 0.05) {
                        tpcs[pc] = 1; any_pc = true;
                    }
                }
                if (any_pc) {
                    cell.tok_map = std::move(tmap);
                    cell.trig_pcs = std::move(tpcs);
                    cell.n_bits = uint8_t(curK <= 2 ? 1 : (curK <= 4 ? 2 : 3));
                }
            }
        }
    }
};

struct HdcSdmConfig {
    int k_local = 24;
    int k_wide = 64;
    int k_pair = 64;
    int max_order = 6;
    int min_exact_cnt = 1;
    int min_cls_cnt = 1;
    int min_simhash_cnt = 2;
    size_t max_entries_per_table = 0; // 0 = unlimited; >0 enforces strict memory budget!
    int cam_window = 512;
    bool use_simhash_sdm = true;
    bool use_class_sdm = true;
    bool use_exact_sdm = true;
    bool use_cam = true;
    bool use_cursor = true;       // domain-agnostic learned segment-start copy-cursor!
    bool use_holo_kv = false;     // ablation: pure bipolar holographic superposed KV bundle
    bool use_stack = true;
    bool use_mux_latch = true;
    bool use_bma_mix = false;     // v6: principled 3-expert convex BMA (exact MKN + class + SimHash)
    int simhash_probes = 8;       // compact: 8 probes (down from 24 in v1!)
    int simhash_bits = 12;
    uint64_t seed = 42;
};

struct HdcSdmLM {
    HdcSdmConfig cfg;
    TokenCodebook cb;
    StackAutomaton stack_auto;
    MuxLatchBank latches;

    // v6: 3 quantized uint8_t BMA expert mixture weights (sum = 255): [exact, class, simhash]
    // Discovered on held-out tail of train via pure 3-scalar Bayesian Model Averaging (0 weight matrices!)
    std::array<uint8_t, 3> bma_w_q8 = {230, 20, 5};

    // Continuation unigram distribution (exact distinct preceding token counts — Chen-Goodman KN floor!)
    std::vector<uint32_t> cont_cnt;
    uint64_t cont_total = 0;

    struct ProbeMask {
        int view;
        uint64_t mask;
    };
    std::vector<ProbeMask> sh_masks;
    std::vector<SparseBucketTable> sh_tables;

    struct ClassView {
        std::array<int8_t, 6> lags{};
        uint8_t n_lags = 0;
        uint8_t kind = 0; // 0 = cls_local, 1 = cls_wide, 2 = cls_pair, 3 = mixed (exact t-1 + cls_pair)
    };
    std::vector<ClassView> cls_views;
    std::vector<SparseBucketTable> cls_tables;

    std::vector<SparseBucketTable> exact_tables;

    // Tier M1: Stack automaton
    SparseBucketTable stack_tok_table;      // (stack_top, hist[0]) -> next
    SparseBucketTable stack_cls_table;      // (stack_top, cls_local(hist[0])) -> next
    SparseBucketTable stack_depth_table;    // (stack_top, min(depth,8), cls_local(hist[0])) -> next

    // Tier M2: MUX latch bank (both cls_wide and exact latch token views!)
    std::vector<SparseBucketTable> latch_cls_tables;   // (cls_local(hist[0]), cls_wide(latch_c)) -> next
    std::vector<SparseBucketTable> latch_tok_tables;   // (hist[0], cls_wide(latch_c)) -> next
    std::vector<SparseBucketTable> latch_raw_tables;   // (cls_local(hist[0]), latch_c) -> next

    // Tier I: Causal sparse binary CAM + online learned copy-gates
    std::vector<uint32_t> cam1_hit, cam1_tot;
    std::array<uint32_t, 5> cam_ord_hit{}, cam_ord_tot{};
    std::array<uint32_t, 4> ptr_hit{}, ptr_tot{};
    uint32_t holo_hit = 0, holo_tot = 0;

    // Domain-agnostic learned segment-start copy-cursor!
    // Discovers from raw train counts which trigger token r starts an echo/copy of seg_start + k!
    std::vector<uint32_t> cursor_trig_hit, cursor_trig_tot;
    std::vector<uint8_t> cursor_triggers; // learned tokens r with P(next == seg[0] | prev == r) >= 0.45
    // Learned cursor-aligned transition table: (aligned_tok, aligned_next, hist[0], prev_tag) -> next
    SparseBucketTable cursor_align_table;
    SparseBucketTable cursor_copy_table;  // (aprev, aprev2_cls, tag, after_end) -> next
    SparseBucketTable cursor_coda_table;  // (aprev, atok_is_trig, tag, after_end) -> next
    SparseBucketTable cursor_cls_table;   // (cls_wide(aprev), atok_is_trig, tag, after_end) -> next
    std::array<uint32_t, 2> cursor_hit{}, cursor_tot{}; // [aligned_match_prev]

    // Diagnostic counts
    int n_cursor_triggers = 0;

    void init_views() {
        sh_masks.clear();
        if (cfg.use_simhash_sdm) {
            SplitMix64 rng(cfg.seed ^ 0xCAFEBABEULL);
            int per_view = std::max(1, cfg.simhash_probes / 4);
            for (int v = 0; v < 4; ++v) {
                for (int p = 0; p < per_view; ++p) {
                    uint64_t m = 0;
                    int bits = cfg.simhash_bits + ((p & 1) ? 2 : 0);
                    while (std::popcount(m) < bits) m |= (1ULL << (rng() & 63));
                    sh_masks.push_back({v, m});
                }
            }
        }

        // Compact set of 16 general, domain-agnostic compositional lag stencils!
        cls_views = {
            {{-1}, 1, 0},                    // coarse local (-1)
            {{-1, -2}, 2, 0},                // coarse local (-1,-2)
            {{-1, -2}, 2, 1},                // wide (-1,-2)
            {{-1, -2, -3}, 3, 1},            // wide (-1,-2,-3)
            {{-1, -2, -3, -4}, 4, 1},        // wide 4-gram
            {{-1, -2, -4}, 3, 1},            // skip (-1,-2,-4)
            {{-1, -2, -4, -5}, 4, 1},        // skip (-1,-2,-4,-5)
            {{-1, -2, -5}, 3, 1},            // skip (-1,-2,-5)
            {{-1, -2, -6}, 3, 1},            // skip (-1,-2,-6)
            // 2-pass class-conditional equivalence (cls_pair)
            {{-1, -2}, 2, 2},
            {{-1, -2, -3}, 3, 2},
            {{-1, -2, -3, -4}, 4, 2},
            {{-1, -2, -4, -5}, 4, 2},
            {{-1, -2, -6}, 3, 2},
            // Mixed exact t-1 + cls_pair rest
            {{-1, -2}, 2, 3},
            {{-1, -2, -3}, 3, 3},
        };
    }

    inline uint64_t make_sh_key(int view, const int* hist, int hlen) const {
        if (hlen < 1) return 0;
        switch (view) {
            case 0: return cb.Z[hist[0]].w[0];
            case 1: return cb.Z[hist[0]].w[0] ^ (hlen >= 2 ? rotl64(cb.Z[hist[1]].w[0], 17) : 0ULL);
            case 2: return cb.Z[hist[0]].w[1] ^ (hlen >= 2 ? rotl64(cb.Z[hist[1]].w[1], 13) : 0ULL)
                                                ^ (hlen >= 3 ? rotl64(cb.Z[hist[2]].w[1], 29) : 0ULL);
            case 3: return (hlen >= 2 ? cb.Z[hist[1]].w[1] : 0ULL)
                         ^ (hlen >= 3 ? rotl64(cb.Z[hist[2]].w[1], 19) : 0ULL);
            default: return cb.Z[hist[0]].w[0];
        }
    }

    inline uint64_t make_cls_key(const ClassView& cv, const int* hist, int hlen, bool& ok) const {
        uint64_t h = 0xCBF29CE484222325ULL ^ (uint64_t(cv.kind) * 0x100000001B3ULL);
        for (int i = 0; i < cv.n_lags; ++i) {
            int d = -cv.lags[i] - 1;
            if (d < 0 || d >= hlen) { ok = false; return 0; }
            int tok = hist[d];
            uint64_t sym = 0;
            if (cv.kind == 0) sym = cb.cls_local[tok];
            else if (cv.kind == 1) sym = cb.cls_wide[tok];
            else if (cv.kind == 2) sym = cb.cls_pair[tok];
            else sym = (i == 0) ? uint64_t(tok) : uint64_t(cb.cls_pair[tok]);
            h = hash_pair(h, sym + uint64_t(i + 1) * 131071ULL);
        }
        ok = true;
        return h;
    }

    inline uint64_t make_exact_key(int ord, const int* hist, int hlen) const {
        uint64_t h = 0x811C9DC5ULL ^ (uint64_t(ord) * 0x9E3779B97F4A7C15ULL);
        for (int i = 0; i < ord && i < hlen; ++i) {
            h = hash_pair(h, uint64_t(hist[i]) + uint64_t(i + 1) * 65537ULL);
        }
        return h;
    }

    struct OnlineMemory {
        std::vector<int> buf;
        int seg_start = 0;
        int cam_w = 512;
        int prev_ptr_off = -1;
        int ptr_streak = 0;

        // Domain-agnostic segment-start copy cursor (activates after learned trigger token)
        bool cur_active = false;
        int cur_pos = 0;
        int cur_tag_tok = -1;      // token immediately preceding the trigger (e.g. tag in copy/transduce)
        int cur_tag_tok2 = -1;     // 2 tokens before trigger
        int cur_prev_matched = 0;  // 1 if buf[t-1] matched buf[cur_pos-1]
        int cur_after_end = 0;     // steps past aligned match mismatch (tracks suffix position!)

        std::vector<int> latch_val;
        std::vector<int> stk;
        std::array<int16_t, 256> holo_kv{};

        std::vector<int> last_pos1;
        std::vector<int> ht2_pos;
        std::vector<uint64_t> ht2_key;
        std::vector<int> ht3_pos;
        std::vector<uint64_t> ht3_key;
        static constexpr uint32_t HT_SZ = 4096;
        static constexpr uint32_t HT_MASK = HT_SZ - 1;

        void init(int V, int n_latches, int window) {
            cam_w = window;
            buf.clear(); buf.reserve(4096);
            latch_val.assign(n_latches, -1);
            stk.clear();
            holo_kv.fill(0);
            last_pos1.assign(V, -1);
            ht2_pos.assign(HT_SZ, -1); ht2_key.assign(HT_SZ, 0);
            ht3_pos.assign(HT_SZ, -1); ht3_key.assign(HT_SZ, 0);
            seg_start = 0; prev_ptr_off = -1; ptr_streak = 0;
            cur_active = false; cur_pos = 0; cur_tag_tok = -1; cur_tag_tok2 = -1;
            cur_prev_matched = 0; cur_after_end = 0;
        }

        void reset_segment(int n_latches) {
            for (size_t i = seg_start; i < buf.size(); ++i) {
                last_pos1[buf[i]] = -1;
                if (i >= static_cast<size_t>(seg_start) + 1) {
                    ht2_pos[hash_pair(buf[i - 1], buf[i]) & HT_MASK] = -1;
                }
                if (i >= static_cast<size_t>(seg_start) + 2) {
                    ht3_pos[hash_pair(hash_pair(buf[i - 2], buf[i - 1]), buf[i]) & HT_MASK] = -1;
                }
            }
            buf.clear(); seg_start = 0;
            latch_val.assign(n_latches, -1);
            stk.clear();
            holo_kv.fill(0);
            prev_ptr_off = -1; ptr_streak = 0;
            cur_active = false; cur_pos = 0; cur_tag_tok = -1; cur_tag_tok2 = -1;
            cur_prev_matched = 0; cur_after_end = 0;
        }

        void observe(int tok, const HdcSdmLM& model) {
            int pos = static_cast<int>(buf.size());
            int prev = (pos > seg_start) ? buf[pos - 1] : -1;
            int prev2 = (pos > seg_start + 1) ? buf[pos - 2] : -1;
            int seg_pos = pos - seg_start;

            // Update cursor state strictly from past tokens
            if (cur_active) {
                if (cur_after_end == 0 && cur_pos < pos && buf[cur_pos] == tok) {
                    cur_pos++;
                    cur_prev_matched = 1;
                } else {
                    cur_prev_matched = 0;
                    cur_after_end = std::min(cur_after_end + 1, 8);
                }
            }
            // Count occurrences of tok in current segment (for occurrence-conditioned copy-cursor)
            int tok_occ = 0;
            if (model.cfg.use_cursor && !model.cursor_triggers.empty() && model.cursor_triggers[tok] > 0) {
                for (int j = seg_start; j < pos; ++j) if (buf[j] == tok) tok_occ++;
                tok_occ++; // include current occurrence
            }
            if (model.cfg.use_cursor && !model.cursor_triggers.empty() && model.cursor_triggers[tok] > 0 &&
                tok_occ >= static_cast<int>(model.cursor_triggers[tok]) && seg_pos >= 2) {
                cur_active = true;
                cur_pos = seg_start;
                cur_tag_tok = prev;
                cur_tag_tok2 = prev2;
                cur_prev_matched = 1;
                cur_after_end = 0;
            }

            // Update persistent copy pointer streak
            if (prev_ptr_off > 0 && pos - prev_ptr_off >= seg_start) {
                if (buf[pos - prev_ptr_off] == tok) ptr_streak = std::min(ptr_streak + 1, 16);
                else { prev_ptr_off = -1; ptr_streak = 0; }
            }
            if (prev_ptr_off < 0) {
                int lp = last_pos1[tok];
                if (lp >= seg_start && (pos - lp) <= cam_w && (pos - lp) >= 2 &&
                    prev >= 0 && lp > seg_start && buf[lp - 1] == prev) {
                    prev_ptr_off = pos - lp;
                    ptr_streak = 2;
                }
            }

            // Optional holographic KV bundle
            if (model.cfg.use_holo_kv && prev >= 0) {
                const HV256& hk = model.cb.Z[prev];
                const HV256& hv = model.cb.Z[tok];
                for (int b = 0; b < 256; ++b) {
                    int sk = hk.bit(b) ? 1 : -1;
                    int sv = hv.bit(b) ? 1 : -1;
                    holo_kv[b] = static_cast<int16_t>(holo_kv[b] + sk * sv);
                }
            }

            buf.push_back(tok);
            if (prev >= 0) last_pos1[prev] = pos - 1;
            if (prev2 >= 0 && prev >= 0) {
                uint64_t k2 = hash_pair(prev2, prev);
                ht2_key[k2 & HT_MASK] = k2;
                ht2_pos[k2 & HT_MASK] = pos - 1;
            }
            if (pos >= seg_start + 3 && prev2 >= 0 && prev >= 0) {
                uint64_t k3 = hash_pair(hash_pair(buf[pos - 3], prev2), prev);
                ht3_key[k3 & HT_MASK] = k3;
                ht3_pos[k3 & HT_MASK] = pos - 1;
            }

            // Update MUX latch cells
            int cp = (prev >= 0) ? model.cb.cls_local[prev] : -1;
            int cc = model.cb.cls_local[tok];
            for (size_t c = 0; c < model.latches.cells.size(); ++c) {
                if (model.latches.cells[c].fires(seg_pos, cp, cc)) latch_val[c] = tok;
            }

            // Update self-learned stack automaton
            if (model.stack_auto.active) {
                int r = model.stack_auto.role[tok];
                if (r > 0) stk.push_back(tok);
                else if (r < 0 && !stk.empty() && model.stack_auto.role[stk.back()] == -r) stk.pop_back();
            }
        }
    };

    int holo_query(const OnlineMemory& mem, int q_tok) const {
        const HV256& hk = cb.Z[q_tok];
        HV256 pred{};
        for (int b = 0; b < 256; ++b) {
            int sk = hk.bit(b) ? 1 : -1;
            if (mem.holo_kv[b] * sk > 0) pred.w[b >> 6] |= (1ULL << (b & 63));
        }
        int best_v = -1, best_d = 9999;
        for (int v = 0; v < cb.V; ++v) {
            int d = pred.hamming(cb.Z[v]);
            if (d < best_d) { best_d = d; best_v = v; }
        }
        return best_v;
    }

    struct CamHit {
        int order = 0;
        int tok = -1;
        int ptr_tok = -1;
        int streak = 0;
        int holo_tok = -1;
    };

    CamHit cam_query(const OnlineMemory& mem) const {
        CamHit res;
        int n = static_cast<int>(mem.buf.size());
        if (n <= mem.seg_start) return res;
        int last = mem.buf[n - 1];

        if (mem.prev_ptr_off > 0 && n - mem.prev_ptr_off >= mem.seg_start && n - mem.prev_ptr_off < n) {
            res.ptr_tok = mem.buf[n - mem.prev_ptr_off];
            res.streak = mem.ptr_streak;
        }
        if (n - mem.seg_start >= 3) {
            int p2 = mem.buf[n - 2], p3 = mem.buf[n - 3];
            uint64_t k3 = hash_pair(hash_pair(p3, p2), last);
            int pos = mem.ht3_pos[k3 & OnlineMemory::HT_MASK];
            if (pos >= mem.seg_start + 2 && pos < n - 1 && (n - 1 - pos) <= cfg.cam_window &&
                mem.ht3_key[k3 & OnlineMemory::HT_MASK] == k3 &&
                mem.buf[pos] == last && mem.buf[pos - 1] == p2 && mem.buf[pos - 2] == p3) {
                int ord = 3;
                if (n - mem.seg_start >= 4 && pos >= mem.seg_start + 3 && mem.buf[pos - 3] == mem.buf[n - 4]) ord = 4;
                res.order = ord; res.tok = mem.buf[pos + 1];
                return res;
            }
        }
        if (n - mem.seg_start >= 2) {
            int p2 = mem.buf[n - 2];
            uint64_t k2 = hash_pair(p2, last);
            int pos = mem.ht2_pos[k2 & OnlineMemory::HT_MASK];
            if (pos >= mem.seg_start + 1 && pos < n - 1 && (n - 1 - pos) <= cfg.cam_window &&
                mem.ht2_key[k2 & OnlineMemory::HT_MASK] == k2 &&
                mem.buf[pos] == last && mem.buf[pos - 1] == p2) {
                res.order = 2; res.tok = mem.buf[pos + 1];
                return res;
            }
        }
        int pos1 = mem.last_pos1[last];
        if (pos1 >= mem.seg_start && pos1 < n - 1 && (n - 1 - pos1) <= cfg.cam_window) {
            res.order = 1; res.tok = mem.buf[pos1 + 1];
        }
        if (cfg.use_holo_kv) res.holo_tok = holo_query(mem, last);
        return res;
    }

    // Domain-agnostic discovery of segment-start copy-cursor trigger tokens!
    // Scans raw train stream: for every token r seen >= 2nd time in a segment, count how often
    // the immediately following token equals buf[seg_start]! Zero hardcoded delimiters!
    void discover_cursor_triggers(const DataSet& ds) {
        cursor_triggers.assign(cb.V, 0);
        n_cursor_triggers = 0;
        if (!cfg.use_cursor || !ds.reset_on_eos || ds.eos_id < 0) return;

        static constexpr int MAX_OCC = 7;
        std::vector<std::array<uint32_t, MAX_OCC>> hit(cb.V), tot(cb.V);
        for (int v = 0; v < cb.V; ++v) { hit[v].fill(0); tot[v].fill(0); }
        std::vector<uint8_t> seen(cb.V, 0);
        std::vector<int> touched;
        int seg_tok0 = -1;
        size_t seg_pos = 0;
        for (size_t i = 0; i < ds.tokens.size(); ++i) {
            int t = ds.tokens[i];
            if (t == ds.eos_id) {
                for (int u : touched) seen[u] = 0;
                touched.clear();
                seg_tok0 = -1; seg_pos = 0;
                continue;
            }
            if (seg_pos == 0) seg_tok0 = t;
            if (i > 0 && ds.tokens[i - 1] != ds.eos_id) {
                int prev = ds.tokens[i - 1];
                int occ = seen[prev];
                if (occ >= 2 && occ < MAX_OCC) {
                    tot[prev][occ]++;
                    if (t == seg_tok0) hit[prev][occ]++;
                }
            }
            if (seen[t] == 0) touched.push_back(t);
            if (seen[t] < MAX_OCC) seen[t]++;
            seg_pos++;
        }
        for (int v = 0; v < cb.V; ++v) {
            for (int occ = 2; occ < MAX_OCC; ++occ) {
                if (tot[v][occ] >= 20 && hit[v][occ] * 100 >= tot[v][occ] * 70) {
                    cursor_triggers[v] = static_cast<uint8_t>(occ);
                    n_cursor_triggers++;
                    break;
                }
            }
        }
    }

    void fit(const DataSet& ds) {
        init_views();
        cb.fit(ds, cfg.k_local, cfg.k_wide, cfg.k_pair, cfg.seed);
        if (cfg.use_stack) stack_auto.discover(ds);
        if (cfg.use_mux_latch) latches.discover(ds, cb, 6);
        discover_cursor_triggers(ds);

        std::vector<SparseBucketTable::BuildMap> sh_bm(sh_masks.size());
        std::vector<SparseBucketTable::BuildMap> cls_bm(cls_views.size());
        std::vector<SparseBucketTable::BuildMap> ex_bm(cfg.max_order);
        SparseBucketTable::BuildMap stk_tok_bm, stk_cls_bm, stk_dep_bm;
        std::vector<SparseBucketTable::BuildMap> lat_cls_bm(latches.cells.size());
        std::vector<SparseBucketTable::BuildMap> lat_tok_bm(latches.cells.size());
        std::vector<SparseBucketTable::BuildMap> lat_raw_bm(latches.cells.size());
        SparseBucketTable::BuildMap cur_align_bm, cur_copy_bm, cur_coda_bm, cur_cls_bm;

        const int KL = cb.K_local;
        cam1_hit.assign(KL * KL, 0); cam1_tot.assign(KL * KL, 0);
        cam_ord_hit.fill(0); cam_ord_tot.fill(0);
        ptr_hit.fill(0); ptr_tot.fill(0);
        cursor_hit.fill(0); cursor_tot.fill(0);
        holo_hit = 0; holo_tot = 0;

        OnlineMemory mem;
        mem.init(cb.V, static_cast<int>(latches.cells.size()), cfg.cam_window);
        int hist[16];
        const size_t N = ds.tokens.size();
        for (size_t i = 0; i < N; ++i) {
            int tok = ds.tokens[i];
            if (i > 0 && ds.reset_on_eos && ds.tokens[i - 1] == ds.eos_id) {
                mem.reset_segment(static_cast<int>(latches.cells.size()));
            }
            int nbuf = static_cast<int>(mem.buf.size());
            int hlen = std::min(nbuf - mem.seg_start, 12);
            for (int k = 0; k < hlen; ++k) hist[k] = mem.buf[nbuf - 1 - k];

            if (hlen >= 1) {
                if (cfg.use_simhash_sdm) {
                    uint64_t view_val[4];
                    for (int v = 0; v < 4; ++v) view_val[v] = make_sh_key(v, hist, hlen);
                    for (size_t p = 0; p < sh_masks.size(); ++p) {
                        sh_bm[p].add(pext64(view_val[sh_masks[p].view], sh_masks[p].mask), static_cast<uint16_t>(tok));
                    }
                }
                if (cfg.use_class_sdm) {
                    for (size_t vi = 0; vi < cls_views.size(); ++vi) {
                        bool ok = false;
                        uint64_t k = make_cls_key(cls_views[vi], hist, hlen, ok);
                        if (ok) cls_bm[vi].add(k, static_cast<uint16_t>(tok));
                    }
                }
                if (cfg.use_exact_sdm) {
                    for (int ord = 1; ord <= cfg.max_order && ord <= hlen; ++ord) {
                        ex_bm[ord - 1].add(make_exact_key(ord, hist, hlen), static_cast<uint16_t>(tok));
                    }
                }
                if (stack_auto.active && !mem.stk.empty()) {
                    int stop = mem.stk.back();
                    int dbin = std::min<int>(static_cast<int>(mem.stk.size()), 6);
                    stk_tok_bm.add(hash_pair(stop, hist[0]), static_cast<uint16_t>(tok));
                    stk_cls_bm.add(hash_pair(stop, cb.cls_local[hist[0]]), static_cast<uint16_t>(tok));
                    stk_dep_bm.add(hash_pair(hash_pair(stop, dbin), cb.cls_local[hist[0]]), static_cast<uint16_t>(tok));
                }
                for (size_t c = 0; c < latches.cells.size(); ++c) {
                    if (mem.latch_val[c] >= 0) {
                        int lv = mem.latch_val[c];
                        int cl = latches.cells[c].has_map() ? latches.cells[c].mapped(lv) : cb.cls_wide[lv];
                        if (latches.cells[c].has_map() && cl == 0) continue;
                        lat_cls_bm[c].add(hash_pair(cb.cls_local[hist[0]], cl), static_cast<uint16_t>(tok));
                        lat_tok_bm[c].add(hash_pair(hist[0], cl), static_cast<uint16_t>(tok));
                        lat_raw_bm[c].add(hash_pair(cb.cls_local[hist[0]], lv), static_cast<uint16_t>(tok));
                    }
                }
                // Segment-start copy cursor training statistics
                if (n_cursor_triggers > 0 && mem.cur_active && mem.cur_pos < nbuf) {
                    int atok = mem.buf[mem.cur_pos];
                    int anext = (mem.cur_pos + 1 < nbuf) ? mem.buf[mem.cur_pos + 1] : 0xFFFF;
                    int aprev = (mem.cur_pos > mem.seg_start) ? mem.buf[mem.cur_pos - 1] : 0xFFFF;
                    int aprev2 = (mem.cur_pos > mem.seg_start + 1) ? mem.buf[mem.cur_pos - 2] : 0xFFFF;
                    int mflag = mem.cur_prev_matched ? 1 : 0;
                    cursor_tot[mflag]++;
                    if (atok == tok) cursor_hit[mflag]++;
                    // Rich aligned-boundary context for suffix/inflection transitions!
                    uint64_t k_tag = hash_pair(mem.cur_tag_tok + 1, mem.cur_tag_tok2 + 1);
                    uint64_t k_al  = hash_pair(hash_pair(aprev + 1, atok + 1), anext + 1);
                    cur_align_bm.add(hash_pair(hash_pair(k_tag, k_al), uint64_t(mem.cur_after_end * 16 + mflag)), static_cast<uint16_t>(tok));
                    // Also coarser version using (aprev2, aprev, atok, tag, after_end) for phonological coda rules!
                    uint64_t k_coda = hash_pair(hash_pair(aprev + 1, mem.cur_after_end), hash_pair(k_tag, hist[0]));
                    cur_copy_bm.add(hash_pair(k_coda, (aprev2 >= 0 && aprev2 < cb.V) ? cb.cls_wide[aprev2] : 0), static_cast<uint16_t>(tok));
                    int at_trig = cursor_triggers[atok] ? 1 : 0;
                    uint64_t k_c1 = hash_pair(hash_pair(k_tag, hash_pair(aprev + 1, aprev2 + 1)), uint64_t(at_trig * 32 + mem.cur_after_end));
                    cur_coda_bm.add(hash_pair(k_c1, hist[0]), static_cast<uint16_t>(tok));
                    int ap_cls = (aprev >= 0 && aprev < cb.V) ? cb.cls_wide[aprev] : 0;
                    uint64_t k_c2 = hash_pair(hash_pair(k_tag, ap_cls), uint64_t(at_trig * 32 + mem.cur_after_end));
                    cur_cls_bm.add(hash_pair(k_c2, hist[0]), static_cast<uint16_t>(tok));
                }
                if (cfg.use_cam || cfg.use_holo_kv) {
                    CamHit ch = cam_query(mem);
                    if (cfg.use_cam) {
                        if (ch.order == 1 && hlen >= 2) {
                            int idx = cb.cls_local[hist[1]] * KL + cb.cls_local[hist[0]];
                            cam1_tot[idx]++;
                            if (ch.tok == tok) cam1_hit[idx]++;
                        } else if (ch.order >= 2 && ch.order <= 4) {
                            cam_ord_tot[ch.order]++;
                            if (ch.tok == tok) cam_ord_hit[ch.order]++;
                        }
                        if (ch.ptr_tok >= 0) {
                            int sb = std::min(ch.streak, 3);
                            ptr_tot[sb]++;
                            if (ch.ptr_tok == tok) ptr_hit[sb]++;
                        }
                    }
                    if (cfg.use_holo_kv && ch.holo_tok >= 0) {
                        holo_tot++;
                        if (ch.holo_tok == tok) holo_hit++;
                    }
                }
            }
            mem.observe(tok, *this);
        }

        // Compute exact continuation unigram counts from exact bigram table (order 1)!
        cont_cnt.assign(cb.V, 0);
        cont_total = 0;
        if (!ex_bm.empty()) {
            for (const auto& [k, vec] : ex_bm[0].items) {
                for (const auto& e : vec) {
                    cont_cnt[e.tok]++;
                    cont_total++;
                }
            }
        }

        // Freeze all tables with clean pruning / optional budget cap!
        size_t cap_sh = cfg.max_entries_per_table ? (cfg.max_entries_per_table / 2) : 0;
        sh_tables.resize(sh_bm.size());
        for (size_t p = 0; p < sh_bm.size(); ++p) {
            sh_tables[p].freeze_from(sh_bm[p], cfg.min_simhash_cnt, 1, cap_sh);
        }
        cls_tables.resize(cls_bm.size());
        for (size_t vi = 0; vi < cls_bm.size(); ++vi) {
            uint32_t m_tot = (cls_views[vi].n_lags >= 3) ? cfg.min_cls_cnt : 1;
            cls_tables[vi].freeze_from(cls_bm[vi], m_tot, 1, cfg.max_entries_per_table);
        }
        exact_tables.resize(ex_bm.size());
        for (size_t oi = 0; oi < ex_bm.size(); ++oi) {
            uint32_t m_tot = (oi >= 2) ? cfg.min_exact_cnt : 1;
            exact_tables[oi].freeze_from(ex_bm[oi], m_tot, 1, cfg.max_entries_per_table);
        }
        stack_tok_table.freeze_from(stk_tok_bm, 1);
        stack_cls_table.freeze_from(stk_cls_bm, 1);
        stack_depth_table.freeze_from(stk_dep_bm, 1);
        latch_cls_tables.resize(lat_cls_bm.size());
        latch_tok_tables.resize(lat_tok_bm.size());
        latch_raw_tables.resize(lat_raw_bm.size());
        for (size_t c = 0; c < lat_cls_bm.size(); ++c) {
            latch_cls_tables[c].freeze_from(lat_cls_bm[c], 1);
            latch_tok_tables[c].freeze_from(lat_tok_bm[c], 1);
            latch_raw_tables[c].freeze_from(lat_raw_bm[c], 1);
        }
        cursor_align_table.freeze_from(cur_align_bm, 1);
        cursor_copy_table.freeze_from(cur_copy_bm, 1);
        cursor_coda_table.freeze_from(cur_coda_bm, 1);
        cursor_cls_table.freeze_from(cur_cls_bm, 1);
    }

    void serialize(BinWriter& bw) const {
        cb.serialize(bw);
        bw.write(cfg.use_simhash_sdm);
        bw.write(cfg.use_class_sdm);
        bw.write(cfg.use_exact_sdm);
        bw.write(cfg.use_cam);
        bw.write(cfg.use_cursor);
        bw.write(cfg.use_holo_kv);
        bw.write(cfg.use_bma_mix);
        bw.write(cfg.max_order);
        bw.write(cfg.cam_window);
        bw.write(bma_w_q8);
        bw.write_vec(cont_cnt);
        bw.write(cont_total);
        stack_auto.serialize(bw);
        latches.serialize(bw);
        write_varint(bw, sh_masks.size());
        for (const auto& pm : sh_masks) { bw.write(pm.view); bw.write(pm.mask); }
        write_varint(bw, sh_tables.size());
        for (const auto& t : sh_tables) t.serialize(bw, cb.V);
        write_varint(bw, cls_tables.size());
        for (const auto& t : cls_tables) t.serialize(bw, cb.V);
        write_varint(bw, exact_tables.size());
        for (const auto& t : exact_tables) t.serialize(bw, cb.V);
        stack_tok_table.serialize(bw, cb.V);
        stack_cls_table.serialize(bw, cb.V);
        stack_depth_table.serialize(bw, cb.V);
        write_varint(bw, latch_cls_tables.size());
        for (size_t c = 0; c < latch_cls_tables.size(); ++c) {
            latch_cls_tables[c].serialize(bw, cb.V);
            latch_tok_tables[c].serialize(bw, cb.V);
            latch_raw_tables[c].serialize(bw, cb.V);
        }
        bw.write(n_cursor_triggers);
        bw.write_vec(cursor_triggers);
        if (n_cursor_triggers > 0) {
            cursor_align_table.serialize(bw, cb.V);
            cursor_copy_table.serialize(bw, cb.V);
            cursor_coda_table.serialize(bw, cb.V);
            cursor_cls_table.serialize(bw, cb.V);
        }
        bw.write_vec(cam1_hit);
        bw.write_vec(cam1_tot);
        bw.write(cam_ord_hit);
        bw.write(cam_ord_tot);
        bw.write(ptr_hit);
        bw.write(ptr_tot);
        bw.write(cursor_hit);
        bw.write(cursor_tot);
        bw.write(holo_hit);
        bw.write(holo_tot);
    }

    void deserialize(BinReader& br) {
        init_views();
        cb.deserialize(br);
        cfg.use_simhash_sdm = br.read<bool>();
        cfg.use_class_sdm = br.read<bool>();
        cfg.use_exact_sdm = br.read<bool>();
        cfg.use_cam = br.read<bool>();
        cfg.use_cursor = br.read<bool>();
        cfg.use_holo_kv = br.read<bool>();
        cfg.use_bma_mix = br.read<bool>();
        cfg.max_order = br.read<int>();
        cfg.cam_window = br.read<int>();
        bma_w_q8 = br.read<std::array<uint8_t, 3>>();
        br.read_vec(cont_cnt);
        cont_total = br.read<uint64_t>();
        stack_auto.deserialize(br, cb.V);
        latches.deserialize(br);
        size_t n_pm = static_cast<size_t>(read_varint_b(br));
        sh_masks.resize(n_pm);
        for (size_t i = 0; i < n_pm; ++i) { sh_masks[i].view = br.read<int>(); sh_masks[i].mask = br.read<uint64_t>(); }
        size_t n_sh = static_cast<size_t>(read_varint_b(br));
        sh_tables.resize(n_sh);
        for (size_t i = 0; i < n_sh; ++i) sh_tables[i].deserialize(br, cb.V);
        size_t n_cl = static_cast<size_t>(read_varint_b(br));
        cls_tables.resize(n_cl);
        for (size_t i = 0; i < n_cl; ++i) cls_tables[i].deserialize(br, cb.V);
        size_t n_ex = static_cast<size_t>(read_varint_b(br));
        exact_tables.resize(n_ex);
        for (size_t i = 0; i < n_ex; ++i) exact_tables[i].deserialize(br, cb.V);
        stack_tok_table.deserialize(br, cb.V);
        stack_cls_table.deserialize(br, cb.V);
        stack_depth_table.deserialize(br, cb.V);
        size_t n_lat = static_cast<size_t>(read_varint_b(br));
        latch_cls_tables.resize(n_lat);
        latch_tok_tables.resize(n_lat);
        latch_raw_tables.resize(n_lat);
        for (size_t c = 0; c < n_lat; ++c) {
            latch_cls_tables[c].deserialize(br, cb.V);
            latch_tok_tables[c].deserialize(br, cb.V);
            latch_raw_tables[c].deserialize(br, cb.V);
        }
        n_cursor_triggers = br.read<int>();
        br.read_vec(cursor_triggers);
        if (n_cursor_triggers > 0) {
            cursor_align_table.deserialize(br, cb.V);
            cursor_copy_table.deserialize(br, cb.V);
            cursor_coda_table.deserialize(br, cb.V);
            cursor_cls_table.deserialize(br, cb.V);
        }
        br.read_vec(cam1_hit);
        br.read_vec(cam1_tot);
        cam_ord_hit = br.read<std::array<uint32_t, 5>>();
        cam_ord_tot = br.read<std::array<uint32_t, 5>>();
        ptr_hit = br.read<std::array<uint32_t, 4>>();
        ptr_tot = br.read<std::array<uint32_t, 4>>();
        cursor_hit = br.read<std::array<uint32_t, 2>>();
        cursor_tot = br.read<std::array<uint32_t, 2>>();
        holo_hit = br.read<uint32_t>();
        holo_tot = br.read<uint32_t>();
    }

    // Helper: Kneser-Ney count-dependent discounted blend of a SparseBucketTable onto out_p!
    static inline void blend_kn(std::vector<double>& p, const SparseBucketTable& tb, int32_t bid, double weight_scale = 1.0) {
        if (bid < 0) return;
        uint32_t tot = tb.totals[bid];
        uint16_t len = tb.lens[bid];
        if (tot == 0 || len == 0) return;
        uint32_t off = tb.offsets[bid];
        double disc_sum = 0.0;
        for (uint16_t j = 0; j < len; ++j) {
            disc_sum += std::min(tb.discount_for(tb.pool[off + j].cnt), double(tb.pool[off + j].cnt) * 0.99);
        }
        double lam = ((double(tot) - disc_sum) / double(tot)) * weight_scale;
        double keep = 1.0 - lam;
        for (double& x : p) x *= keep;
        double scale = weight_scale / double(tot);
        for (uint16_t j = 0; j < len; ++j) {
            const auto& e = tb.pool[off + j];
            double d = std::min(tb.discount_for(e.cnt), double(e.cnt) * 0.99);
            p[e.tok] += (double(e.cnt) - d) * scale;
        }
    }

    // Helper: compute entropy of a probability vector (bits)
    static inline double entropy_bits(const std::vector<double>& p) {
        double h = 0.0;
        for (double x : p) if (x > 1e-12) h -= x * std::log2(x);
        return h;
    }

    // v6: Principled 3-expert convex Bayesian Model Averaging (ZERO heuristic threshold cascades!):
    //   P_base = w_e * P_exact_MKN + w_c * P_class_SDM + w_s * P_simhash_SDM
    //   (3 quantized uint8_t scalar weights summing to 255!)
    //   On sparse/OOD contexts (max exact match order <= 1), smoothly shifts mass toward class+SimHash.
    //   Followed cleanly by Stack / Latch (when strictly sharper) and optional CAM induction gate!
    void predict_bma(const OnlineMemory& mem, std::vector<double>& out_p) const {
        const int V = cb.V;
        std::vector<double> p0(V, 0.0);
        double denom_c = double(cont_total) + 0.25 * V;
        double denom_u = double(cb.total_tokens) + 0.5 * V;
        if (cont_total > 0) {
            for (int v = 0; v < V; ++v) {
                p0[v] = 0.85 * ((double(cont_cnt[v]) + 0.25) / denom_c) +
                        0.15 * ((double(cb.unigram[v]) + 0.5) / denom_u);
            }
        } else {
            for (int v = 0; v < V; ++v) p0[v] = (double(cb.unigram[v]) + 0.5) / denom_u;
        }

        int nbuf = static_cast<int>(mem.buf.size());
        int hlen = std::min(nbuf - mem.seg_start, 12);
        if (hlen <= 0) { out_p = p0; ensure_strict_probs(out_p); return; }
        int hist[16];
        for (int k = 0; k < hlen; ++k) hist[k] = mem.buf[nbuf - 1 - k];

        // Expert 1: Pure Recursive Chen-Goodman MKN (orders 1..max_order)
        std::vector<double> p_ex = p0;
        int max_hit_ord = 0;
        if (cfg.use_exact_sdm) {
            for (int ord = 1; ord <= cfg.max_order && ord <= hlen; ++ord) {
                int32_t bid = exact_tables[ord - 1].find(make_exact_key(ord, hist, hlen));
                if (bid < 0) continue;
                blend_kn(p_ex, exact_tables[ord - 1], bid, 1.0);
                max_hit_ord = ord;
            }
        }

        // Expert 2: Pure Tier C Compositional Equivalence-Class SDM
        std::vector<double> p_cl = p0;
        bool cl_hit = false;
        double cl_ent = 1e9;
        if (cfg.use_class_sdm && !cls_tables.empty()) {
            double best_e = 1e9;
            int best_vi = -1, best_bid = -1;
            for (size_t vi = 0; vi < cls_views.size(); ++vi) {
                bool ok = false;
                uint64_t k = make_cls_key(cls_views[vi], hist, hlen, ok);
                if (!ok) continue;
                int32_t bid = cls_tables[vi].find(k);
                if (bid < 0) continue;
                uint32_t bt = cls_tables[vi].totals[bid];
                uint16_t bl = cls_tables[vi].lens[bid];
                if (bt < 2 || bl == 0) continue;
                double hb = 0.0;
                uint32_t off = cls_tables[vi].offsets[bid];
                for (uint16_t j = 0; j < bl; ++j) {
                    double pv = double(cls_tables[vi].pool[off + j].cnt) / bt;
                    hb -= pv * std::log2(pv);
                }
                double eff_e = hb + (double(bl) / (double(bt) + 1.0)) * 1.25;
                if (eff_e < best_e) { best_e = eff_e; best_vi = static_cast<int>(vi); best_bid = bid; }
            }
            if (best_vi >= 0) {
                blend_kn(p_cl, cls_tables[best_vi], best_bid, 1.0);
                cl_hit = true;
                cl_ent = best_e;
            }
        }

        // Expert 3: Pure Tier S Multi-Probe SimHash SDM
        std::vector<double> p_sh = p0;
        bool sh_hit = false;
        if (cfg.use_simhash_sdm && !sh_tables.empty()) {
            uint64_t view_val[4];
            for (int v = 0; v < 4; ++v) view_val[v] = make_sh_key(v, hist, hlen);
            std::vector<double> acc(V, 0.0);
            double wsum = 0.0;
            for (size_t p = 0; p < sh_masks.size(); ++p) {
                int32_t bid = sh_tables[p].find(pext64(view_val[sh_masks[p].view], sh_masks[p].mask));
                if (bid < 0) continue;
                uint32_t tot = sh_tables[p].totals[bid];
                uint16_t len = sh_tables[p].lens[bid];
                if (tot < 2) continue;
                double w = double(tot) / (double(tot) + double(len) + 4.0);
                double sc = w / double(tot);
                uint32_t off = sh_tables[p].offsets[bid];
                for (uint16_t j = 0; j < len; ++j) acc[sh_tables[p].pool[off + j].tok] += double(sh_tables[p].pool[off + j].cnt) * sc;
                wsum += w;
            }
            if (wsum > 0.0) {
                double lam = wsum / (wsum + 4.0);
                double keep = 1.0 - lam, inv = lam / wsum;
                for (int v = 0; v < V; ++v) p_sh[v] = p0[v] * keep + acc[v] * inv;
                sh_hit = true;
            }
        }

        // Combine strictly via the 3-scalar BMA weights (with exact entropy preference when Tier C is sharper!)
        double we = cfg.use_exact_sdm ? double(bma_w_q8[0]) : 0.0;
        double wc = (cfg.use_class_sdm && cl_hit) ? double(bma_w_q8[1]) : 0.0;
        double ws = (cfg.use_simhash_sdm && sh_hit) ? double(bma_w_q8[2]) : 0.0;
        // Exact MDL/information-theoretic fallback: if class view is strictly sharper than exact MKN
        // (e.g. unseen svo_comp tuple!), let Bayesian evidence favor the sharper distribution!
        double h_ex = entropy_bits(p_ex);
        if (cl_hit && cl_ent + 0.5 < h_ex) {
            wc += we * 0.90;
            we *= 0.10;
        } else if (max_hit_ord <= 1 && (cl_hit || sh_hit)) {
            // OOD/sparse exact context -> lift class+SimHash weight slightly!
            wc *= 2.0;
            ws *= 2.0;
        }
        double wtot = we + wc + ws;
        if (wtot <= 0.0) { out_p = p_ex; }
        else {
            out_p.assign(V, 0.0);
            double inv = 1.0 / wtot;
            for (int v = 0; v < V; ++v) out_p[v] = (we * p_ex[v] + wc * p_cl[v] + ws * p_sh[v]) * inv;
        }

        // Dynamic Stack & Latch (only when sharper than convex base!)
        if (stack_auto.active && !mem.stk.empty()) {
            int stop = mem.stk.back();
            int dbin = std::min<int>(static_cast<int>(mem.stk.size()), 6);
            double h_cur = entropy_bits(out_p);
            auto try_s = [&](const SparseBucketTable& tb, uint64_t key) {
                int32_t bid = tb.find(key);
                if (bid < 0 || tb.totals[bid] < 3) return;
                double hb = 0.0; uint32_t off = tb.offsets[bid]; uint32_t bt = tb.totals[bid];
                for (uint16_t j = 0; j < tb.lens[bid]; ++j) { double pv = double(tb.pool[off + j].cnt) / bt; hb -= pv * std::log2(pv); }
                if (hb + 0.08 < h_cur) { blend_kn(out_p, tb, bid, 0.99); h_cur = hb; }
            };
            try_s(stack_cls_table, hash_pair(stop, cb.cls_local[hist[0]]));
            try_s(stack_depth_table, hash_pair(hash_pair(stop, dbin), cb.cls_local[hist[0]]));
            try_s(stack_tok_table, hash_pair(stop, hist[0]));
        }

        // Tier M2 (v7 FIX): Self-learned 2:1 Boolean MUX Latch Cells wired into predict_bma()!
        if (!latches.cells.empty()) {
            double h_cur = entropy_bits(out_p);
            int pc_cur = cb.cls_local[hist[0]];
            for (size_t c = 0; c < latches.cells.size(); ++c) {
                if (!latches.cells[c].has_map() || !latches.cells[c].allow_pc(pc_cur)) continue;
                int lv = mem.latch_val[c];
                if (lv < 0) continue;
                int cl = latches.cells[c].mapped(lv);
                if (cl == 0) continue;
                auto try_lat = [&](const SparseBucketTable& tb, uint64_t key) {
                    int32_t bid = tb.find(key);
                    if (bid < 0) return;
                    uint32_t bt = tb.totals[bid];
                    uint16_t bl = tb.lens[bid];
                    if (bt < 4) return;
                    double hb = 0.0;
                    uint32_t off = tb.offsets[bid];
                    for (uint16_t j = 0; j < bl; ++j) {
                        double pv = double(tb.pool[off + j].cnt) / bt;
                        hb -= pv * std::log2(pv);
                    }
                    if (hb + 0.05 < h_cur) {
                        double lam = (double(bt) / (double(bt) + double(bl) * 0.5 + 1.0)) * 0.985;
                        double keep = 1.0 - lam;
                        for (int v = 0; v < V; ++v) out_p[v] *= keep;
                        double sc = lam / double(bt);
                        for (uint16_t j = 0; j < bl; ++j) {
                            const auto& e = tb.pool[off + j];
                            out_p[e.tok] += double(e.cnt) * sc;
                        }
                        h_cur = hb;
                    }
                };
                try_lat(latch_cls_tables[c], hash_pair(cb.cls_local[hist[0]], cl));
                try_lat(latch_raw_tables[c], hash_pair(cb.cls_local[hist[0]], lv));
                try_lat(latch_tok_tables[c], hash_pair(hist[0], cl));
            }
        }

        // Tier I1: Domain-agnostic segment-start copy-cursor (handles echo/inflection/transduction!)
        if (n_cursor_triggers > 0 && mem.cur_active && mem.cur_pos < nbuf) {
            int atok = mem.buf[mem.cur_pos];
            int anext = (mem.cur_pos + 1 < nbuf) ? mem.buf[mem.cur_pos + 1] : 0xFFFF;
            int aprev = (mem.cur_pos > mem.seg_start) ? mem.buf[mem.cur_pos - 1] : 0xFFFF;
            int aprev2 = (mem.cur_pos > mem.seg_start + 1) ? mem.buf[mem.cur_pos - 2] : 0xFFFF;
            int mflag = mem.cur_prev_matched ? 1 : 0;
            uint64_t k_tag = hash_pair(mem.cur_tag_tok + 1, mem.cur_tag_tok2 + 1);
            uint64_t k_al  = hash_pair(hash_pair(aprev + 1, atok + 1), anext + 1);
            int32_t ba = cursor_align_table.find(hash_pair(hash_pair(k_tag, k_al), uint64_t(mem.cur_after_end * 16 + mflag)));
            uint64_t k_coda = hash_pair(hash_pair(aprev + 1, mem.cur_after_end), hash_pair(k_tag, hist[0]));
            int32_t bc = cursor_copy_table.find(hash_pair(k_coda, (aprev2 >= 0 && aprev2 < cb.V) ? cb.cls_wide[aprev2] : 0));
            int at_trig = cursor_triggers[atok] ? 1 : 0;
            uint64_t k_c1 = hash_pair(hash_pair(k_tag, hash_pair(aprev + 1, aprev2 + 1)), uint64_t(at_trig * 32 + mem.cur_after_end));
            int32_t bcd = cursor_coda_table.find(hash_pair(k_c1, hist[0]));
            int ap_cls = (aprev >= 0 && aprev < cb.V) ? cb.cls_wide[aprev] : 0;
            uint64_t k_c2 = hash_pair(hash_pair(k_tag, ap_cls), uint64_t(at_trig * 32 + mem.cur_after_end));
            int32_t bcl = cursor_cls_table.find(hash_pair(k_c2, hist[0]));
            bool used_align = false;
            if (!at_trig && mflag == 1 && cursor_tot[1] >= 10) {
                double p_cur = (double(cursor_hit[1]) + 0.5) / (double(cursor_tot[1]) + 2.0);
                if (p_cur > 0.70) {
                    double g = std::min(p_cur, 0.9995), keep = 1.0 - g;
                    for (int v = 0; v < V; ++v) out_p[v] *= keep;
                    out_p[atok] += g;
                    used_align = true;
                }
            }
            if (!used_align && ba >= 0 && cursor_align_table.totals[ba] >= 3) { blend_kn(out_p, cursor_align_table, ba, 0.99); used_align = true; }
            if (!used_align && bc >= 0 && cursor_copy_table.totals[bc] >= 3) { blend_kn(out_p, cursor_copy_table, bc, 0.985); used_align = true; }
            if (!used_align && bcd >= 0 && cursor_coda_table.totals[bcd] >= 2) { blend_kn(out_p, cursor_coda_table, bcd, 0.985); used_align = true; }
            if (!used_align && bcl >= 0 && cursor_cls_table.totals[bcl] >= 2) { blend_kn(out_p, cursor_cls_table, bcl, 0.96); used_align = true; }
            if (!used_align && !at_trig && cursor_tot[mflag] >= 10) {
                double p_cur = (double(cursor_hit[mflag]) + 0.5) / (double(cursor_tot[mflag]) + 2.0);
                if (p_cur > 0.35) {
                    double g = std::min(p_cur, 0.999), keep = 1.0 - g;
                    for (int v = 0; v < V; ++v) out_p[v] *= keep;
                    out_p[atok] += g;
                }
            }
        }

        // Online causal CAM induction & copy-pointer (when enabled)
        if (cfg.use_cam) {
            CamHit ch = cam_query(mem);
            double g = 0.0;
            int copy_tok = -1;
            if (ch.order >= 2 && ch.order <= 4 && cam_ord_tot[ch.order] >= 5) {
                double p_hit = (double(cam_ord_hit[ch.order]) + 0.5) / (double(cam_ord_tot[ch.order]) + 2.0);
                if (p_hit > 0.15) { g = std::min(p_hit, 0.999); copy_tok = ch.tok; }
            } else if (ch.order == 1 && hlen >= 2) {
                int idx = cb.cls_local[hist[1]] * cb.K_local + cb.cls_local[hist[0]];
                if (cam1_tot[idx] >= 5) {
                    double p_hit = (double(cam1_hit[idx]) + 0.5) / (double(cam1_tot[idx]) + 2.0);
                    if (p_hit > 0.20) { g = std::min(p_hit, 0.9995); copy_tok = ch.tok; }
                }
            }
            if (ch.ptr_tok >= 0) {
                int sb = std::min(ch.streak, 3);
                if (ptr_tot[sb] >= 5) {
                    double p_ptr = (double(ptr_hit[sb]) + 0.5) / (double(ptr_tot[sb]) + 2.0);
                    if (p_ptr > g && p_ptr > 0.25) { g = std::min(p_ptr, 0.9995); copy_tok = ch.ptr_tok; }
                }
            }
            if (copy_tok >= 0 && g > 0.0 && !(n_cursor_triggers > 0 && mem.cur_active && mem.cur_pos < nbuf && mem.cur_after_end > 0)) {
                double keep = 1.0 - g;
                for (int v = 0; v < V; ++v) out_p[v] *= keep;
                out_p[copy_tok] += g;
            }
        }
        ensure_strict_probs(out_p);
    }

    // Predict next-token calibrated distribution strictly causally (ZERO float weights, ZERO matmul!)
    void predict(const OnlineMemory& mem, std::vector<double>& out_p) const {
        if (cfg.use_bma_mix) { predict_bma(mem, out_p); return; }
        const int V = cb.V;
        out_p.assign(V, 0.0);

        // 0) Continuation unigram floor (strictly > 0 via 0.25 KT floor — matches Modified Kneser-Ney!)
        double denom_c = double(cont_total) + 0.25 * V;
        double denom_u = double(cb.total_tokens) + 0.5 * V;
        if (cont_total > 0) {
            for (int v = 0; v < V; ++v) {
                double pc = (double(cont_cnt[v]) + 0.25) / denom_c;
                double pu = (double(cb.unigram[v]) + 0.5) / denom_u;
                out_p[v] = 0.75 * pc + 0.25 * pu;
            }
        } else {
            for (int v = 0; v < V; ++v) out_p[v] = (double(cb.unigram[v]) + 0.5) / denom_u;
        }

        int nbuf = static_cast<int>(mem.buf.size());
        int hlen = std::min(nbuf - mem.seg_start, 12);
        if (hlen <= 0) { ensure_strict_probs(out_p); return; }
        int hist[16];
        for (int k = 0; k < hlen; ++k) hist[k] = mem.buf[nbuf - 1 - k];

        // 1) Tier S: Soft Multi-Probe SimHash SDM (noise-tolerant Hamming-ball prior!)
        if (cfg.use_simhash_sdm && !sh_tables.empty()) {
            uint64_t view_val[4];
            for (int v = 0; v < 4; ++v) view_val[v] = make_sh_key(v, hist, hlen);
            std::vector<double> sh_acc(V, 0.0);
            double sh_wsum = 0.0;
            for (size_t p = 0; p < sh_masks.size(); ++p) {
                int32_t bid = sh_tables[p].find(pext64(view_val[sh_masks[p].view], sh_masks[p].mask));
                if (bid < 0) continue;
                uint32_t tot = sh_tables[p].totals[bid];
                uint16_t len = sh_tables[p].lens[bid];
                if (tot < 2) continue;
                double w = double(tot) / (double(tot) + double(len) + 4.0);
                double sc = w / double(tot);
                uint32_t off = sh_tables[p].offsets[bid];
                for (uint16_t j = 0; j < len; ++j) {
                    sh_acc[sh_tables[p].pool[off + j].tok] += double(sh_tables[p].pool[off + j].cnt) * sc;
                }
                sh_wsum += w;
            }
            if (sh_wsum > 0.0) {
                double lam = (sh_wsum / (sh_wsum + 3.0)) * 0.70;
                double keep = 1.0 - lam;
                double inv = lam / sh_wsum;
                for (int v = 0; v < V; ++v) out_p[v] = out_p[v] * keep + sh_acc[v] * inv;
            }
        }

        // 2) Tier E (order 1 ONLY — base bigram prior before Tier C sharpens!)
        // FIXED v1 BUG: ord=1 now runs BEFORE Tier C so it can NEVER overwrite sharper compositional class views!
        if (cfg.use_exact_sdm && !exact_tables.empty()) {
            int32_t b1 = exact_tables[0].find(make_exact_key(1, hist, hlen));
            blend_kn(out_p, exact_tables[0], b1, 1.0);
        }

        // 3) Tier C: Equivalence-Class Role-Bound SDM (compositional skip/class views!)
        // Combines top sharpest buckets via parameter-free exp(-ΔH) Bayesian weighting,
        // and only overrides out_p proportionally to genuine entropy reduction + support!
        if (cfg.use_class_sdm && !cls_tables.empty()) {
            double h_cur = entropy_bits(out_p);
            struct Match { size_t vi; int32_t bid; double ent; double tot; double len; double conf; };
            std::vector<Match> matches;
            matches.reserve(cls_views.size());
            for (size_t vi = 0; vi < cls_views.size(); ++vi) {
                bool ok = false;
                uint64_t k = make_cls_key(cls_views[vi], hist, hlen, ok);
                if (!ok) continue;
                int32_t bid = cls_tables[vi].find(k);
                if (bid < 0) continue;
                uint32_t bt = cls_tables[vi].totals[bid];
                uint16_t bl = cls_tables[vi].lens[bid];
                if (bt < 2 || bl == 0) continue;
                double hb = 0.0;
                uint32_t off = cls_tables[vi].offsets[bid];
                for (uint16_t j = 0; j < bl; ++j) {
                    double pv = double(cls_tables[vi].pool[off + j].cnt) / bt;
                    hb -= pv * std::log2(pv);
                }
                // Effective entropy includes exact KT small-sample penalty so tiny spurious buckets lose!
                double eff_ent = hb + (double(bl) / (double(bt) + 1.0)) * 1.5;
                double conf = double(bt) / (double(bt) + double(bl) * 0.5 + 1.0);
                matches.push_back({vi, bid, eff_ent, double(bt), double(bl), conf});
            }
            if (!matches.empty()) {
                std::sort(matches.begin(), matches.end(), [](const auto& a, const auto& b) { return a.ent < b.ent; });
                // Only strongly inject Tier C when the sharpest class view is genuinely informative vs ord=1!
                if (matches[0].ent + 0.05 < h_cur) {
                    std::vector<double> c_dist(V, 0.0);
                    double w_sum = 0.0;
                    double min_e = matches[0].ent;
                    int take = std::min<int>(static_cast<int>(matches.size()), 4);
                    for (int m = 0; m < take; ++m) {
                        const auto& mt = matches[m];
                        double w = mt.conf * std::pow(2.0, -(mt.ent - min_e) * 1.5);
                        if (w < 1e-4) continue;
                        double sc = w / mt.tot;
                        uint32_t off = cls_tables[mt.vi].offsets[mt.bid];
                        for (uint16_t j = 0; j < static_cast<uint16_t>(mt.len); ++j) {
                            const auto& e = cls_tables[mt.vi].pool[off + j];
                            c_dist[e.tok] += double(e.cnt) * sc;
                        }
                        w_sum += w;
                    }
                    if (w_sum > 0.0) {
                        double lam = matches[0].tot / (matches[0].tot + matches[0].len * 0.5 + 0.5);
                        lam = std::min(lam, 0.99);
                        double keep = 1.0 - lam;
                        double inv = lam / w_sum;
                        for (int v = 0; v < V; ++v) out_p[v] = out_p[v] * keep + c_dist[v] * inv;
                    }
                } else {
                    // Mild OOD smoothing blend (helps real-text OOD cross-domain generalization!)
                    double lam = matches[0].conf * 0.25;
                    double keep = 1.0 - lam;
                    double sc = lam / matches[0].tot;
                    uint32_t off = cls_tables[matches[0].vi].offsets[matches[0].bid];
                    for (int v = 0; v < V; ++v) out_p[v] *= keep;
                    for (uint16_t j = 0; j < static_cast<uint16_t>(matches[0].len); ++j) {
                        const auto& e = cls_tables[matches[0].vi].pool[off + j];
                        out_p[e.tok] += double(e.cnt) * sc;
                    }
                }
            }
        }

        // 4) Tier E (orders 2..max_order) with exact Chen-Goodman D1/D2/D3+ count-dependent discounting!
        // CRITICAL FIX (v4b): A COARSER exact marginal (e.g. (p1, m) with H=4.0 bits) must NEVER blindly
        // overwrite a SHARPER compositional Tier C distribution (e.g. (c(p1), c(m), c(s)) with H=2.0 bits)!
        // Use exact KT-penalized entropy arbitration (0 learned floats, 0 task rules!).
        if (cfg.use_exact_sdm && exact_tables.size() >= 2) {
            double h_cur_c = cfg.use_class_sdm ? entropy_bits(out_p) : 1e9;
            for (int ord = 2; ord <= cfg.max_order && ord <= hlen; ++ord) {
                int32_t bid = exact_tables[ord - 1].find(make_exact_key(ord, hist, hlen));
                if (bid < 0) continue;
                uint32_t bt = exact_tables[ord - 1].totals[bid];
                uint16_t bl = exact_tables[ord - 1].lens[bid];
                if (bt == 0 || bl == 0) continue;
                double ws = (cfg.use_class_sdm && bt <= 2) ? 0.50 : 1.0;
                if (cfg.use_class_sdm) {
                    // Check bucket's KT-penalized effective entropy vs current distribution
                    double hb = 0.0;
                    uint32_t off = exact_tables[ord - 1].offsets[bid];
                    for (uint16_t j = 0; j < bl; ++j) {
                        double pv = double(exact_tables[ord - 1].pool[off + j].cnt) / bt;
                        hb -= pv * std::log2(pv);
                    }
                    double eff_hb = hb + (double(bl) / (double(bt) + 1.0)) * 0.75;
                    if (eff_hb > h_cur_c + 0.15) {
                        // Exact n-gram is significantly LESS informative than current class-bound distribution!
                        ws = 0.0; // keep sharper compositional prior intact!
                    } else if (eff_hb < h_cur_c) {
                        h_cur_c = eff_hb;
                    }
                }
                if (ws > 0.0) blend_kn(out_p, exact_tables[ord - 1], bid, ws);
            }
        }

        // 5) Tier M1: Self-learned Balanced Push/Pop Stack Automaton
        if (stack_auto.active && !mem.stk.empty()) {
            int stop = mem.stk.back();
            int dbin = std::min<int>(static_cast<int>(mem.stk.size()), 6);
            double h_cur = entropy_bits(out_p);
            auto try_stk = [&](const SparseBucketTable& tb, uint64_t key) {
                int32_t bid = tb.find(key);
                if (bid < 0) return;
                uint32_t bt = tb.totals[bid];
                uint16_t bl = tb.lens[bid];
                if (bt < 3) return;
                double hb = 0.0;
                uint32_t off = tb.offsets[bid];
                for (uint16_t j = 0; j < bl; ++j) {
                    double pv = double(tb.pool[off + j].cnt) / bt;
                    hb -= pv * std::log2(pv);
                }
                if (hb + 0.08 < h_cur) {
                    double lam = (double(bt) / (double(bt) + double(bl) * 0.5 + 0.5)) * 0.995;
                    double keep = 1.0 - lam;
                    for (int v = 0; v < V; ++v) out_p[v] *= keep;
                    double sc = lam / double(bt);
                    for (uint16_t j = 0; j < bl; ++j) {
                        const auto& e = tb.pool[off + j];
                        out_p[e.tok] += double(e.cnt) * sc;
                    }
                    h_cur = hb;
                }
            };
            try_stk(stack_cls_table, hash_pair(stop, cb.cls_local[hist[0]]));
            try_stk(stack_depth_table, hash_pair(hash_pair(stop, dbin), cb.cls_local[hist[0]]));
            try_stk(stack_tok_table, hash_pair(stop, hist[0]));
        }

        // 6) Tier M2: Self-learned 2:1 Boolean MUX Latch Cells
        if (!latches.cells.empty()) {
            double h_cur = entropy_bits(out_p);
            int pc_cur = cb.cls_local[hist[0]];
            for (size_t c = 0; c < latches.cells.size(); ++c) {
                if (!latches.cells[c].has_map() || !latches.cells[c].allow_pc(pc_cur)) continue;
                int lv = mem.latch_val[c];
                if (lv < 0) continue;
                int cl = latches.cells[c].mapped(lv);
                if (cl == 0) continue;
                auto try_lat = [&](const SparseBucketTable& tb, uint64_t key) {
                    int32_t bid = tb.find(key);
                    if (bid < 0) return;
                    uint32_t bt = tb.totals[bid];
                    uint16_t bl = tb.lens[bid];
                    if (bt < 4) return;
                    double hb = 0.0;
                    uint32_t off = tb.offsets[bid];
                    for (uint16_t j = 0; j < bl; ++j) {
                        double pv = double(tb.pool[off + j].cnt) / bt;
                        hb -= pv * std::log2(pv);
                    }
                    if (hb + 0.08 < h_cur) {
                        double gain = std::min(0.99, (h_cur - hb) * 0.90);
                        double lam = (double(bt) / (double(bt) + double(bl) * 0.5 + 1.0)) * gain;
                        double keep = 1.0 - lam;
                        for (int v = 0; v < V; ++v) out_p[v] *= keep;
                        double sc = lam / double(bt);
                        for (uint16_t j = 0; j < bl; ++j) {
                            const auto& e = tb.pool[off + j];
                            out_p[e.tok] += double(e.cnt) * sc;
                        }
                        h_cur = hb;
                    }
                };
                try_lat(latch_cls_tables[c], hash_pair(cb.cls_local[hist[0]], cl));
                try_lat(latch_raw_tables[c], hash_pair(cb.cls_local[hist[0]], lv));
                try_lat(latch_tok_tables[c], hash_pair(hist[0], cl));
            }
        }

        // 7) Tier I1: Domain-agnostic segment-start copy-cursor (handles echo/inflection/transduction!)
        if (n_cursor_triggers > 0 && mem.cur_active && mem.cur_pos < nbuf) {
            int atok = mem.buf[mem.cur_pos];
            int anext = (mem.cur_pos + 1 < nbuf) ? mem.buf[mem.cur_pos + 1] : 0xFFFF;
            int aprev = (mem.cur_pos > mem.seg_start) ? mem.buf[mem.cur_pos - 1] : 0xFFFF;
            int aprev2 = (mem.cur_pos > mem.seg_start + 1) ? mem.buf[mem.cur_pos - 2] : 0xFFFF;
            int mflag = mem.cur_prev_matched ? 1 : 0;

            uint64_t k_tag = hash_pair(mem.cur_tag_tok + 1, mem.cur_tag_tok2 + 1);
            uint64_t k_al  = hash_pair(hash_pair(aprev + 1, atok + 1), anext + 1);
            int32_t ba = cursor_align_table.find(hash_pair(hash_pair(k_tag, k_al), uint64_t(mem.cur_after_end * 16 + mflag)));
            uint64_t k_coda = hash_pair(hash_pair(aprev + 1, mem.cur_after_end), hash_pair(k_tag, hist[0]));
            int32_t bc = cursor_copy_table.find(hash_pair(k_coda, (aprev2 >= 0 && aprev2 < cb.V) ? cb.cls_wide[aprev2] : 0));

            int at_trig = cursor_triggers[atok] ? 1 : 0;
            uint64_t k_c1 = hash_pair(hash_pair(k_tag, hash_pair(aprev + 1, aprev2 + 1)), uint64_t(at_trig * 32 + mem.cur_after_end));
            int32_t bcd = cursor_coda_table.find(hash_pair(k_c1, hist[0]));
            int ap_cls = (aprev >= 0 && aprev < cb.V) ? cb.cls_wide[aprev] : 0;
            uint64_t k_c2 = hash_pair(hash_pair(k_tag, ap_cls), uint64_t(at_trig * 32 + mem.cur_after_end));
            int32_t bcl = cursor_cls_table.find(hash_pair(k_c2, hist[0]));

            bool used_align = false;
            if (!at_trig && mflag == 1 && cursor_tot[1] >= 10) {
                double p_cur = (double(cursor_hit[1]) + 0.5) / (double(cursor_tot[1]) + 2.0);
                if (p_cur > 0.70) {
                    // Clean echoed prefix character (works on 100% unseen novel stems!)
                    double g = std::min(p_cur, 0.9995);
                    double keep = 1.0 - g;
                    for (int v = 0; v < V; ++v) out_p[v] *= keep;
                    out_p[atok] += g;
                    used_align = true;
                }
            }
            if (!used_align && ba >= 0 && cursor_align_table.totals[ba] >= 3) {
                blend_kn(out_p, cursor_align_table, ba, 0.99);
                used_align = true;
            }
            if (!used_align && bc >= 0 && cursor_copy_table.totals[bc] >= 3) {
                blend_kn(out_p, cursor_copy_table, bc, 0.985);
                used_align = true;
            }
            if (!used_align && bcd >= 0 && cursor_coda_table.totals[bcd] >= 2) {
                blend_kn(out_p, cursor_coda_table, bcd, 0.985);
                used_align = true;
            }
            if (!used_align && bcl >= 0 && cursor_cls_table.totals[bcl] >= 2) {
                blend_kn(out_p, cursor_cls_table, bcl, 0.96);
                used_align = true;
            }
            if (!used_align && !at_trig && cursor_tot[mflag] >= 10) {
                double p_cur = (double(cursor_hit[mflag]) + 0.5) / (double(cursor_tot[mflag]) + 2.0);
                if (p_cur > 0.35) {
                    double g = std::min(p_cur, 0.999);
                    double keep = 1.0 - g;
                    for (int v = 0; v < V; ++v) out_p[v] *= keep;
                    out_p[atok] += g;
                }
            }
        }

        // 8) Tier I2: Causal Sparse Binary CAM Induction & Copy-Pointer Memory (online learned copy-gate!)
        if (cfg.use_cam || cfg.use_holo_kv) {
            CamHit ch = cam_query(mem);
            double g = 0.0;
            int copy_tok = -1;
            if (cfg.use_cam) {
                if (ch.order >= 2 && ch.order <= 4 && cam_ord_tot[ch.order] >= 5) {
                    double p_hit = (double(cam_ord_hit[ch.order]) + 0.5) / (double(cam_ord_tot[ch.order]) + 2.0);
                    if (p_hit > 0.15) { g = std::min(p_hit, 0.999); copy_tok = ch.tok; }
                } else if (ch.order == 1 && hlen >= 2) {
                    int idx = cb.cls_local[hist[1]] * cb.K_local + cb.cls_local[hist[0]];
                    if (cam1_tot[idx] >= 5) {
                        double p_hit = (double(cam1_hit[idx]) + 0.5) / (double(cam1_tot[idx]) + 2.0);
                        if (p_hit > 0.20) { g = std::min(p_hit, 0.9995); copy_tok = ch.tok; }
                    }
                }
                if (ch.ptr_tok >= 0) {
                    int sb = std::min(ch.streak, 3);
                    if (ptr_tot[sb] >= 5) {
                        double p_ptr = (double(ptr_hit[sb]) + 0.5) / (double(ptr_tot[sb]) + 2.0);
                        if (p_ptr > g && p_ptr > 0.25) { g = std::min(p_ptr, 0.9995); copy_tok = ch.ptr_tok; }
                    }
                }
            }
            if (cfg.use_holo_kv && ch.holo_tok >= 0 && holo_tot >= 10 && g < 0.1) {
                double p_h = (double(holo_hit) + 0.5) / (double(holo_tot) + 2.0);
                if (p_h > 0.05) { g = std::min(p_h, 0.99); copy_tok = ch.holo_tok; }
            }
            if (copy_tok >= 0 && g > 0.0) {
                // Only apply CAM copy when cursor didn't already commit an aligned edit!
                if (!(n_cursor_triggers > 0 && mem.cur_active && mem.cur_pos < nbuf && mem.cur_after_end > 0)) {
                    double keep = 1.0 - g;
                    for (int v = 0; v < V; ++v) out_p[v] *= keep;
                    out_p[copy_tok] += g;
                }
            }
        }

        ensure_strict_probs(out_p);
    }

    EvalStats evaluate(const DataSet& ds) const {
        EvalStats st;
        OnlineMemory mem;
        mem.init(cb.V, static_cast<int>(latches.cells.size()), cfg.cam_window);
        std::vector<double> probs(cb.V);
        const size_t N = ds.tokens.size();
        for (size_t i = 0; i < N; ++i) {
            if (i > 0) {
                if (ds.reset_on_eos && ds.tokens[i - 1] == ds.eos_id) {
                    mem.reset_segment(static_cast<int>(latches.cells.size()));
                }
                predict(mem, probs);
                uint8_t m = ds.mask.empty() ? 0 : ds.mask[i];
                uint8_t s = ds.subtask.empty() ? 0 : ds.subtask[i];
                st.update(probs, ds.tokens[i], m, s);
            }
            mem.observe(ds.tokens[i], *this);
        }
        return st;
    }

    bool verify_causality(int V, int length = 48, int probe_pos = 24) const {
        SplitMix64 rng(99999);
        std::vector<int> a(length), b(length);
        for (int i = 0; i < length; ++i) a[i] = static_cast<int>(rng() % V);
        b = a;
        for (int i = probe_pos; i < length; ++i) b[i] = (b[i] + 1 + static_cast<int>(rng() % std::max(V - 1, 1))) % V;
        OnlineMemory ma, mb;
        ma.init(cb.V, static_cast<int>(latches.cells.size()), cfg.cam_window);
        mb.init(cb.V, static_cast<int>(latches.cells.size()), cfg.cam_window);
        std::vector<double> pa(V), pb(V);
        double max_diff = 0.0;
        for (int i = 0; i < length; ++i) {
            if (i > 0 && i <= probe_pos) {
                predict(ma, pa); predict(mb, pb);
                for (int v = 0; v < V; ++v) max_diff = std::max(max_diff, std::abs(pa[v] - pb[v]));
            }
            ma.observe(a[i], *this); mb.observe(b[i], *this);
        }
        return max_diff <= 1e-12;
    }
};

} // namespace hdc_blt
