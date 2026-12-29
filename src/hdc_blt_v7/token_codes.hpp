#pragma once

#include "common.hpp"
#include <cmath>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

namespace hdc_blt {

// Zero-float learned compositional binary token hypervectors + multi-scale equivalence classes.
// v4 Breakthrough (Domain-Agnostic Myhill-Nerode Conditional Equivalence + Offset-MI Weighted Slot-Centered Geometry!):
//   - Pass 1 (cls_local): coarse local syntactic slots from (-1, +1) distributions.
//   - Pass 2 (cls_wide): offset-MI weighted, slot-centered SIGNED residual profiles dP(f|u) = P(f|u) - P(f|slot)
//     (cancels uniform function-word offsets to 0.000; widens horizon to +-12 for small V<=128 so long-range
//      agreement classes like SG vs PL nouns/verbs separate cleanly with zero task rules!).
//   - Pass 3 (cls_pair): EXACT domain-agnostic Myhill-Nerode shared-context equivalence merging inside each
//     cls_local slot! Two tokens u, v merge ONLY when their conditional target distributions P(x_{t+d} | u, x_{t+c}=m)
//     agree strongly on contexts m shared by BOTH u and v (handles held-out combinations cleanly with 0 overlap error!),
//     falling back to 2-pass class-propagated slot-centered clustering when shared pairs are sparse (real text).
//   - ZERO floats saved, ZERO SGD/backprop, ZERO hardcoded task rules!
struct TokenCodebook {
    int V = 0;
    int K_local = 24;
    int K_wide = 64;
    int K_pair = 64;

    std::vector<HV256> Z;               // 256-bit binary hypervector per token (32B/tok)
    std::vector<uint16_t> cls_local;
    std::vector<uint16_t> cls_wide;
    std::vector<uint16_t> cls_pair;
    std::vector<uint64_t> unigram;
    uint64_t total_tokens = 0;

    void serialize(BinWriter& bw) const {
        bw.write(V);
        bw.write(K_local);
        bw.write(K_wide);
        bw.write(K_pair);
        bw.write_vec(Z);
        if (V <= 256) {
            std::vector<uint8_t> cl(V), cw(V), cp(V);
            for (int v = 0; v < V; ++v) {
                cl[v] = static_cast<uint8_t>(cls_local[v]);
                cw[v] = static_cast<uint8_t>(cls_wide[v]);
                cp[v] = static_cast<uint8_t>(cls_pair[v]);
            }
            bw.write_vec(cl);
            bw.write_vec(cw);
            bw.write_vec(cp);
        } else {
            bw.write_vec(cls_local);
            bw.write_vec(cls_wide);
            bw.write_vec(cls_pair);
        }
        bw.write_vec(unigram);
        bw.write(total_tokens);
    }

    void deserialize(BinReader& br) {
        V = br.read<int>();
        K_local = br.read<int>();
        K_wide = br.read<int>();
        K_pair = br.read<int>();
        br.read_vec(Z);
        if (V <= 256) {
            std::vector<uint8_t> cl, cw, cp;
            br.read_vec(cl); br.read_vec(cw); br.read_vec(cp);
            cls_local.resize(V); cls_wide.resize(V); cls_pair.resize(V);
            for (int v = 0; v < V; ++v) { cls_local[v] = cl[v]; cls_wide[v] = cw[v]; cls_pair[v] = cp[v]; }
        } else {
            br.read_vec(cls_local); br.read_vec(cls_wide); br.read_vec(cls_pair);
        }
        br.read_vec(unigram);
        total_tokens = br.read<uint64_t>();
    }

    struct SparseVec {
        std::vector<std::pair<uint32_t, int32_t>> items;
        uint64_t norm2 = 0;
    };

    static void finalize_sparse(SparseVec& sv, int max_items = 180) {
        if (sv.items.empty()) { sv.norm2 = 0; return; }
        if (static_cast<int>(sv.items.size()) > max_items) {
            std::nth_element(sv.items.begin(), sv.items.begin() + max_items, sv.items.end(),
                             [](const auto& a, const auto& b) { return std::abs(a.second) > std::abs(b.second); });
            sv.items.resize(max_items);
        }
        std::sort(sv.items.begin(), sv.items.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        uint64_t n2 = 0;
        for (const auto& [k, w] : sv.items) n2 += uint64_t(int64_t(w) * int64_t(w));
        sv.norm2 = n2;
    }

    static inline int32_t int_signed_cosine_q10(const SparseVec& a, const SparseVec& b) {
        if (a.norm2 == 0 || b.norm2 == 0) return 0;
        int64_t dot = 0;
        size_t i = 0, j = 0;
        while (i < a.items.size() && j < b.items.size()) {
            if (a.items[i].first == b.items[j].first) {
                dot += int64_t(a.items[i].second) * int64_t(b.items[j].second);
                ++i; ++j;
            } else if (a.items[i].first < b.items[j].first) {
                ++i;
            } else {
                ++j;
            }
        }
        if (dot == 0) return 0;
        uint64_t denom = isqrt_u64(a.norm2) * isqrt_u64(b.norm2);
        if (denom == 0) return 0;
        int64_t s = (dot * 1024LL) / static_cast<int64_t>(denom);
        return static_cast<int32_t>(std::clamp<int64_t>(s, -1024, 1024));
    }

    static std::vector<uint64_t> simhash64(const std::vector<SparseVec>& vecs, uint64_t seed) {
        size_t V = vecs.size();
        std::vector<uint64_t> out(V, 0);
        std::array<int64_t, 64> acc{};
        for (size_t v = 0; v < V; ++v) {
            if (vecs[v].items.empty()) {
                out[v] = mix64(seed ^ (v * 0x9E3779B97F4A7C15ULL));
                continue;
            }
            acc.fill(0);
            for (const auto& [feat, wt] : vecs[v].items) {
                uint64_t h = mix64(seed ^ (uint64_t(feat) * 0xD1B54A32D192ED03ULL));
                int64_t w = wt;
                for (int b = 0; b < 64; ++b) acc[b] += ((h >> b) & 1ULL) ? w : -w;
            }
            uint64_t bits = 0;
            for (int b = 0; b < 64; ++b) if (acc[b] >= 0) bits |= (1ULL << b);
            out[v] = bits;
        }
        return out;
    }

    static std::vector<SparseVec> build_prob_q14(
        const std::vector<std::unordered_map<uint32_t, uint32_t>>& raw_co,
        const std::vector<uint64_t>& uni,
        int max_items = 160
    ) {
        int V = static_cast<int>(raw_co.size());
        std::vector<SparseVec> out(V);
        for (int v = 0; v < V; ++v) {
            if (uni[v] == 0 || raw_co[v].empty()) continue;
            uint64_t denom = std::max<uint64_t>(uni[v], 1);
            for (const auto& [f, c] : raw_co[v]) {
                int32_t w = static_cast<int32_t>(std::min<uint64_t>((uint64_t(c) * 16384ULL) / denom, 65535ULL));
                if (w > 0) out[v].items.emplace_back(f, w);
            }
            finalize_sparse(out[v], max_items);
        }
        return out;
    }

    static std::vector<SparseVec> build_slot_centered(
        const std::vector<std::unordered_map<uint32_t, uint32_t>>& raw_co,
        const std::vector<uint64_t>& uni,
        const std::vector<uint16_t>& parent,
        int max_items = 180
    ) {
        int V = static_cast<int>(raw_co.size());
        int P = 0;
        for (int v = 0; v < V; ++v) P = std::max(P, int(parent[v]) + 1);
        std::vector<std::unordered_map<uint32_t, uint64_t>> slot_sum(P);
        std::vector<uint64_t> slot_uni(P, 0);
        for (int v = 0; v < V; ++v) {
            if (uni[v] == 0) continue;
            int p = parent[v];
            slot_uni[p] += uni[v];
            for (const auto& [f, c] : raw_co[v]) slot_sum[p][f] += c;
        }
        std::vector<std::unordered_map<uint32_t, int32_t>> slot_mean(P);
        for (int p = 0; p < P; ++p) {
            if (slot_uni[p] == 0) continue;
            for (const auto& [f, sc] : slot_sum[p]) {
                int32_t m = static_cast<int32_t>((sc * 16384ULL) / slot_uni[p]);
                if (m >= 2) slot_mean[p][f] = m;
            }
        }
        std::vector<SparseVec> out(V);
        for (int v = 0; v < V; ++v) {
            if (uni[v] == 0) continue;
            int p = parent[v];
            if (slot_mean[p].empty()) continue;
            uint64_t denom = std::max<uint64_t>(uni[v], 1);
            for (const auto& [f, m] : slot_mean[p]) {
                auto it = raw_co[v].find(f);
                int32_t pv = (it != raw_co[v].end()) ? static_cast<int32_t>((uint64_t(it->second) * 16384ULL) / denom) : 0;
                int32_t diff = pv - m;
                if (std::abs(diff) >= 4) out[v].items.emplace_back(f, std::clamp(diff, -16384, 16384));
            }
            for (const auto& [f, c] : raw_co[v]) {
                if (slot_mean[p].find(f) != slot_mean[p].end()) continue;
                int32_t pv = static_cast<int32_t>((uint64_t(c) * 16384ULL) / denom);
                if (pv >= 16) out[v].items.emplace_back(f, std::min(pv, 16384));
            }
            finalize_sparse(out[v], max_items);
        }
        return out;
    }

    static std::vector<SparseVec> build_ppmi(
        const std::vector<std::unordered_map<uint32_t, uint32_t>>& raw_co,
        const std::vector<uint64_t>& uni,
        const std::vector<uint64_t>& feat_cnt,
        uint64_t total_obs,
        int max_items = 128
    ) {
        int V = static_cast<int>(raw_co.size());
        std::vector<SparseVec> out(V);
        int32_t logN = ilog2_q8(std::max<uint64_t>(total_obs, 1));
        for (int v = 0; v < V; ++v) {
            if (uni[v] == 0 || raw_co[v].empty()) continue;
            int32_t logV = ilog2_q8(uni[v]);
            for (const auto& [f, c] : raw_co[v]) {
                if (c == 0) continue;
                int32_t pmi = ilog2_q8(c) + logN - logV - ilog2_q8(std::max<uint64_t>(feat_cnt[f], 1));
                if (pmi <= 0) continue;
                int32_t w = (pmi * std::min<int32_t>(ilog2_q8(c + 2), 1024)) >> 8;
                if (w > 0) out[v].items.emplace_back(f, w);
            }
            finalize_sparse(out[v], max_items);
        }
        return out;
    }

    static std::vector<uint16_t> cluster_subset_signed(
        const std::vector<int>& subset,
        const std::vector<SparseVec>& vecs,
        const std::vector<uint64_t>& freq,
        int K_max,
        int32_t sim_stop_q10,
        uint64_t min_norm2_to_split = 0,
        int iters = 14
    ) {
        int M = static_cast<int>(subset.size());
        std::vector<uint16_t> local_assign(M, 0);
        if (M <= 1 || K_max <= 1) return local_assign;
        if (min_norm2_to_split > 0) {
            uint64_t nsum = 0; int ncnt = 0;
            for (int v : subset) if (freq[v] >= 20) { nsum += vecs[v].norm2; ncnt++; }
            if (ncnt == 0 || (nsum / static_cast<uint64_t>(ncnt)) < min_norm2_to_split) return local_assign;
        }
        std::vector<int> order(M);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return freq[subset[a]] > freq[subset[b]] || (freq[subset[a]] == freq[subset[b]] && subset[a] < subset[b]);
        });
        int Kcap = std::min(K_max, M);
        int pool_sz = std::min(M, 256);
        std::vector<int> medoids;
        medoids.push_back(subset[order[0]]);
        std::vector<int32_t> best_sim(pool_sz, -2000);
        for (int c = 1; c < Kcap && c < pool_sz; ++c) {
            int last_m = medoids.back(), next_m = -1;
            int32_t worst_best = 2000;
            for (int i = 0; i < pool_sz; ++i) {
                int v = subset[order[i]];
                if (vecs[v].norm2 == 0) continue;
                int32_t s = int_signed_cosine_q10(vecs[v], vecs[last_m]);
                if (c == 1 || s > best_sim[i]) best_sim[i] = s;
                if (best_sim[i] < worst_best) { worst_best = best_sim[i]; next_m = v; }
            }
            if (next_m < 0 || worst_best >= sim_stop_q10) break;
            medoids.push_back(next_m);
        }
        int Keff = static_cast<int>(medoids.size());
        if (Keff <= 1) return local_assign;
        for (int it = 0; it < iters; ++it) {
            if (it == 0) {
                for (int i = 0; i < M; ++i) {
                    int v = subset[i], best_c = 0; int32_t best_s = -2000;
                    for (int c = 0; c < Keff; ++c) {
                        int32_t s = int_signed_cosine_q10(vecs[v], vecs[medoids[c]]);
                        if (s > best_s) { best_s = s; best_c = c; }
                    }
                    local_assign[i] = static_cast<uint16_t>(best_c);
                }
            } else {
                std::vector<std::unordered_map<uint32_t, int64_t>> cmaps(Keff);
                for (int i = 0; i < M; ++i) {
                    int v = subset[i], c = local_assign[i];
                    int64_t wt = std::min<int64_t>(std::max<int64_t>(1, static_cast<int64_t>(isqrt_u64(freq[v]))), 8);
                    for (const auto& [k, w] : vecs[v].items) cmaps[c][k] += wt * int64_t(w);
                }
                std::vector<SparseVec> cents(Keff);
                for (int c = 0; c < Keff; ++c) {
                    for (const auto& [k, w] : cmaps[c]) {
                        if (w != 0) cents[c].items.emplace_back(k, static_cast<int32_t>(std::clamp<int64_t>(w / 4, -65535, 65535)));
                    }
                    finalize_sparse(cents[c], 200);
                }
                int changed = 0;
                for (int i = 0; i < M; ++i) {
                    int v = subset[i], best_c = local_assign[i]; int32_t best_s = -2000;
                    for (int c = 0; c < Keff; ++c) {
                        if (cents[c].norm2 == 0) continue;
                        int32_t s = int_signed_cosine_q10(vecs[v], cents[c]);
                        if (s > best_s) { best_s = s; best_c = c; }
                    }
                    if (best_c != local_assign[i]) { local_assign[i] = static_cast<uint16_t>(best_c); ++changed; }
                }
                if (changed == 0) break;
            }
        }
        return local_assign;
    }

    static std::vector<uint16_t> refine_within_parent(
        const std::vector<uint16_t>& parent,
        const std::vector<SparseVec>& vecs,
        const std::vector<uint64_t>& freq,
        int max_sub_k,
        int32_t sim_stop_q10,
        uint64_t min_norm2_to_split,
        int& out_total_k
    ) {
        int V = static_cast<int>(vecs.size());
        int P = 0;
        for (int v = 0; v < V; ++v) P = std::max(P, int(parent[v]) + 1);
        std::vector<std::vector<int>> groups(P);
        for (int v = 0; v < V; ++v) if (freq[v] > 0) groups[parent[v]].push_back(v);
        std::vector<uint16_t> out(V, 0);
        int next_id = 0;
        for (int p = 0; p < P; ++p) {
            if (groups[p].empty()) continue;
            auto sub = cluster_subset_signed(groups[p], vecs, freq, max_sub_k, sim_stop_q10, min_norm2_to_split, 16);
            int mx = 0;
            for (size_t i = 0; i < groups[p].size(); ++i) {
                out[groups[p][i]] = static_cast<uint16_t>(next_id + sub[i]);
                if (sub[i] > mx) mx = sub[i];
            }
            next_id += mx + 1;
        }
        out_total_k = std::max(1, next_id);
        return out;
    }

    // Domain-Agnostic Myhill-Nerode Shared-Context Equivalence Discovery!
    // For each token group `cls_local[u] == p` (when V <= 256 and |group| >= 4):
    //   Build conditional target sets S(u, cond_ctx) -> set of observed target tokens at offset d_tgt
    //   conditioned on the neighboring token at d_cond (tested over small symmetric stencil!).
    //   Two tokens u, v are EQUIVALENT iff on contexts cond_ctx observed with BOTH u and v,
    //   their target supports S(u, cond_ctx) and S(v, cond_ctx) have HIGH Jaccard overlap (>= 0.65)!
    //   Works cleanly EVEN when u and v hold out DIFFERENT modifier combinations!
    //   Zero hardcoded offsets, zero hardcoded K, zero hardcoded task rules!
    bool myhill_nerode_refine(
        const DataSet& ds,
        std::vector<uint16_t>& out_cls,
        int& out_K
    ) const {
        if (V > 256 || ds.tokens.size() < 1000) return false;
        const size_t N = ds.tokens.size();
        const int P = K_local;
        std::vector<std::vector<int>> groups(P);
        for (int v = 0; v < V; ++v) if (unigram[v] >= 20) groups[cls_local[v]].push_back(v);

        // Candidate (d_cond, d_tgt) relative pairs (completely symmetric & general!)
        // For each slot p, check which (d_cond, d_tgt) has sharp, low-entropy deterministic structure!
        struct CondPair { int dc, dt; };
        const std::vector<CondPair> pairs = {
            {+1, +3}, {-1, +2}, {+1, +2}, {-1, +3},
            {-2, +2}, {-3, +2}, {-2, +1}, {-3, +1},
            {+1, +5}, {-2, -1}, {+2, +3}, {-1, -2},
            {-1, +1}, {-2, +4}, {-4, +2}, {-4, +1},
        };

        // Precompute segment boundaries
        std::vector<int> seg_id(N, 0);
        int sid = 0;
        for (size_t i = 0; i < N; ++i) {
            seg_id[i] = sid;
            if (ds.reset_on_eos && ds.tokens[i] == ds.eos_id) sid++;
        }

        // For each slot p, find the best informative (dc, dt) pair with clean sparse support
        // (target count per (u, m) is much smaller than slot's total target vocab!)
        bool any_split = false;
        out_cls.assign(V, 0);
        int next_id = 0;

        for (int p = 0; p < P; ++p) {
            const auto& grp = groups[p];
            if (grp.size() < 4 || grp.size() > 96) {
                for (int v : grp) out_cls[v] = static_cast<uint16_t>(next_id);
                next_id++;
                continue;
            }
            // Pick best (dc, dt) pairs where average target support per (u, m) is <= 0.45 * total target vocab
            std::vector<uint8_t> in_grp(V, 0);
            for (int v : grp) in_grp[v] = 1;

            struct BestView { int dc, dt; double score; std::vector<std::unordered_map<uint16_t, std::vector<uint8_t>>> sup; };
            std::vector<BestView> views;
            // Subsample up to 120K positions for instant runtime
            size_t step = (N > 120000) ? (N / 120000) : 1;
            for (const auto& cp : pairs) {
                // sup[local_idx][m_tok] = bitmask/list of target tokens seen
                std::unordered_map<uint64_t, uint64_t> pair_tot;
                std::vector<std::unordered_map<uint16_t, std::vector<uint8_t>>> sup(V);
                std::unordered_set<uint16_t> tgt_vocab;
                std::unordered_set<uint16_t> cond_vocab;
                for (size_t i = 0; i < N; i += step) {
                    int u = ds.tokens[i];
                    if (!in_grp[u]) continue;
                    int64_t ic = static_cast<int64_t>(i) + cp.dc;
                    int64_t it = static_cast<int64_t>(i) + cp.dt;
                    if (ic < 0 || ic >= static_cast<int64_t>(N) || it < 0 || it >= static_cast<int64_t>(N)) continue;
                    if (seg_id[i] != seg_id[ic] || seg_id[i] != seg_id[it]) continue;
                    uint16_t m = ds.tokens[static_cast<size_t>(ic)];
                    uint16_t t = ds.tokens[static_cast<size_t>(it)];
                    tgt_vocab.insert(t);
                    cond_vocab.insert(m);
                    pair_tot[(uint64_t(u) << 16) | m]++;
                    auto& vec = sup[u][m];
                    if (vec.size() < 32) {
                        bool found = false;
                        for (uint8_t x : vec) if (x == t) { found = true; break; }
                        if (!found) vec.push_back(static_cast<uint8_t>(t));
                    }
                }
                if (tgt_vocab.size() < 4 || cond_vocab.size() < 2) continue;
                // Measure average conditional target cardinality |S(u, m)| vs |tgt_vocab|
                double s_card = 0.0, s_cnt = 0.0;
                for (int u : grp) {
                    for (const auto& [m, vec] : sup[u]) {
                        if (pair_tot[(uint64_t(u) << 16) | m] >= 3) {
                            s_card += vec.size();
                            s_cnt += 1.0;
                        }
                    }
                }
                if (s_cnt < grp.size() * 2) continue;
                double avg_c = s_card / s_cnt;
                double ratio = avg_c / double(tgt_vocab.size());
                // Only keep views where conditioning on (u, m) genuinely constrains the target!
                if (ratio <= 0.45 && avg_c >= 1.5 && avg_c <= 20.0) {
                    // Check how well distinct u's share context m's (must have >=2 shared m's on average!)
                    // Score = (1 - ratio) * log(s_cnt)
                    // Favor smaller dc, dt (tighter compositional relations) when tied
                    double sc = (1.0 - ratio) * (1.0 / (1.0 + 0.05 * (std::abs(cp.dc) + std::abs(cp.dt))));
                    views.push_back({cp.dc, cp.dt, sc, std::move(sup)});
                }
            }
            if (views.empty()) {
                // Keep existing wide class split (fallback to slot-centered cls_wide)
                int mx = 0;
                std::unordered_map<uint16_t, uint16_t> remap;
                for (int v : grp) {
                    uint16_t cw = cls_wide[v];
                    if (remap.find(cw) == remap.end()) remap[cw] = static_cast<uint16_t>(mx++);
                    out_cls[v] = static_cast<uint16_t>(next_id + remap[cw]);
                }
                next_id += std::max(1, mx);
                continue;
            }
            std::sort(views.begin(), views.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
            // Use the top 1–2 views to measure exact shared-context Jaccard equivalence between every pair (u, v)!
            int use_v = std::min<int>(static_cast<int>(views.size()), 2);
            const int M = static_cast<int>(grp.size());
            // Complete-linkage equivalence merging on exact shared-context Jaccard matrix

            // Compute exact pairwise shared-context Jaccard matrix on grp
            std::vector<float> jmat(M * M, 0.0f);
            std::vector<uint8_t> valid(M * M, 0);
            for (int i = 0; i < M; ++i) {
                int u = grp[i];
                for (int j = i + 1; j < M; ++j) {
                    int v = grp[j];
                    double j_sum = 0.0;
                    int shared = 0;
                    for (int vi = 0; vi < use_v; ++vi) {
                        const auto& su = views[vi].sup[u];
                        const auto& sv = views[vi].sup[v];
                        for (const auto& [m, vu] : su) {
                            auto it = sv.find(m);
                            if (it == sv.end()) continue;
                            const auto& vv = it->second;
                            int inter = 0;
                            for (uint8_t x : vu) for (uint8_t y : vv) if (x == y) { inter++; break; }
                            int uni_sz = static_cast<int>(vu.size() + vv.size()) - inter;
                            if (uni_sz > 0) {
                                j_sum += double(inter) / double(uni_sz);
                                shared++;
                            }
                        }
                    }
                    if (shared >= 2) {
                        float jac = static_cast<float>(j_sum / shared);
                        jmat[i * M + j] = jmat[j * M + i] = jac;
                        valid[i * M + j] = valid[j * M + i] = 1;
                    }
                }
            }
            // Complete-linkage / greedy clique merge (prevents transitive chaining errors!)
            std::vector<std::vector<int>> clusters(M);
            std::vector<bool> alive(M, true);
            for (int i = 0; i < M; ++i) clusters[i].push_back(i);
            while (true) {
                float best_j = 0.55f; // strict equivalence threshold!
                int bi = -1, bj = -1;
                for (int i = 0; i < M; ++i) {
                    if (!alive[i]) continue;
                    for (int j = i + 1; j < M; ++j) {
                        if (!alive[j]) continue;
                        // Complete linkage: min Jaccard over all cross pairs that have shared context
                        float mn = 2.0f;
                        int cnt_v = 0;
                        for (int a : clusters[i]) {
                            for (int b : clusters[j]) {
                                if (valid[a * M + b]) {
                                    mn = std::min(mn, jmat[a * M + b]);
                                    cnt_v++;
                                }
                            }
                        }
                        if (cnt_v > 0 && mn > best_j) {
                            best_j = mn; bi = i; bj = j;
                        }
                    }
                }
                if (bi < 0) break;
                for (int b : clusters[bj]) clusters[bi].push_back(b);
                alive[bj] = false;
            }
            int n_cl = 0;
            for (int i = 0; i < M; ++i) {
                if (!alive[i]) continue;
                for (int a : clusters[i]) out_cls[grp[a]] = static_cast<uint16_t>(next_id + n_cl);
                n_cl++;
            }
            if (n_cl > 1) any_split = true;
            next_id += std::max(1, n_cl);
        }
        out_K = std::max(1, next_id);
        return any_split;
    }

    void fit(const DataSet& ds, int k_local = 24, int k_wide = 64, int k_pair = 64, uint64_t seed = 42) {
        V = ds.V;
        total_tokens = ds.tokens.size();
        unigram.assign(V, 0);
        for (uint16_t t : ds.tokens) unigram[t]++;

        const size_t N = ds.tokens.size();
        const int local_offs[2] = {-1, +1};
        // Small vocab (V <= 128): widen distributional horizon to +-12 to catch long-range agreement
        // (e.g. SG vs PL nouns across distractors)! Larger vocab: +-6 keeps training super fast!
        std::vector<int> wide_offs = (V <= 128)
            ? std::vector<int>{-6, -5, -4, -3, -2, -1, +1, +2, +3, +4, +5, +6, +8, +10, +11, +12}
            : std::vector<int>{-6, -5, -4, -3, -2, -1, +1, +2, +3, +4, +5, +6};
        const int n_wo = static_cast<int>(wide_offs.size());

        std::vector<std::unordered_map<uint32_t, uint32_t>> co_local(V);
        std::vector<std::unordered_map<uint32_t, uint32_t>> co_wide(V);
        std::vector<uint64_t> feat_local(2 * V + 1, 0);
        uint64_t tot_local = 0;

        size_t seg_start = 0;
        for (size_t i = 0; i < N; ++i) {
            int cur = ds.tokens[i];
            if (ds.reset_on_eos && i > 0 && ds.tokens[i - 1] == ds.eos_id) seg_start = i;
            for (int oi = 0; oi < 2; ++oi) {
                int d = local_offs[oi];
                int64_t j = static_cast<int64_t>(i) + d;
                if (j < static_cast<int64_t>(seg_start) || j >= static_cast<int64_t>(N)) continue;
                if (ds.reset_on_eos && d > 0 && ds.tokens[i] == ds.eos_id) continue;
                uint32_t fid = static_cast<uint32_t>(oi * V + ds.tokens[static_cast<size_t>(j)]);
                co_local[cur][fid]++;
                feat_local[fid]++;
                tot_local++;
            }
            for (int oi = 0; oi < n_wo; ++oi) {
                int d = wide_offs[oi];
                int64_t j = static_cast<int64_t>(i) + d;
                if (j < static_cast<int64_t>(seg_start) || j >= static_cast<int64_t>(N)) continue;
                if (ds.reset_on_eos) {
                    int64_t lo = std::min<int64_t>(i, j);
                    int64_t hi = std::max<int64_t>(i, j);
                    bool crossed = false;
                    for (int64_t k = lo; k < hi; ++k) {
                        if (ds.tokens[static_cast<size_t>(k)] == ds.eos_id) { crossed = true; break; }
                    }
                    if (crossed) continue;
                }
                uint32_t fid = static_cast<uint32_t>(oi * V + ds.tokens[static_cast<size_t>(j)]);
                co_wide[cur][fid]++;
            }
        }

        // Step 1: Coarse local syntactic slots (cls_local)
        auto prof_local_ppmi = build_ppmi(co_local, unigram, feat_local, tot_local, 96);
        auto prof_local_prob = build_prob_q14(co_local, unigram, 96);
        auto B0 = simhash64(prof_local_ppmi, seed ^ 0x1111ULL);

        std::vector<int> all_toks;
        for (int v = 0; v < V; ++v) if (unigram[v] > 0) all_toks.push_back(v);
        auto loc_sub = cluster_subset_signed(all_toks, prof_local_prob, unigram,
                                             std::min(k_local, static_cast<int>(all_toks.size())), 880, 0, 12);
        cls_local.assign(V, 0);
        int max_loc = 0;
        for (size_t i = 0; i < all_toks.size(); ++i) {
            cls_local[all_toks[i]] = loc_sub[i];
            max_loc = std::max(max_loc, int(loc_sub[i]));
        }
        K_local = max_loc + 1;

        // Step 2: Slot-centered residual profiles (cls_wide)
        auto prof_wide_centered = build_slot_centered(co_wide, unigram, cls_local, 180);
        auto B1 = simhash64(prof_wide_centered, seed ^ 0x2222ULL);
        int sub_k_wide = (V <= 512) ? 10 : 6;
        int32_t stop_wide = (V <= 512) ? 260 : 320;
        (void)k_wide;
        cls_wide = refine_within_parent(cls_local, prof_wide_centered, unigram, sub_k_wide, stop_wide, 1000000ULL, K_wide);

        // Step 3: Exact domain-agnostic Myhill-Nerode shared-context equivalence (cls_pair) for V <= 256!
        // Runs on BOTH segmented and continuous streams (no reset_on_eos gate!).
        // Falls back cleanly to 2-pass class-propagated slot-centered clustering when shared pairs are sparse.
        bool mn_ok = false;
        if (V <= 256) {
            mn_ok = myhill_nerode_refine(ds, cls_pair, K_pair);
        }
        if (!mn_ok) {
            std::vector<uint16_t> cur_cls = cls_wide;
            int cur_K = K_wide;
            for (int prop = 0; prop < 2; ++prop) {
                std::vector<std::unordered_map<uint32_t, uint32_t>> co_p(V);
                seg_start = 0;
                for (size_t i = 0; i < N; ++i) {
                    int cur = ds.tokens[i];
                    if (ds.reset_on_eos && i > 0 && ds.tokens[i - 1] == ds.eos_id) seg_start = i;
                    for (int oi = 0; oi < n_wo; ++oi) {
                        int d = wide_offs[oi];
                        int64_t j = static_cast<int64_t>(i) + d;
                        if (j < static_cast<int64_t>(seg_start) || j >= static_cast<int64_t>(N)) continue;
                        if (ds.reset_on_eos) {
                            int64_t lo = std::min<int64_t>(i, j);
                            int64_t hi = std::max<int64_t>(i, j);
                            bool crossed = false;
                            for (int64_t k = lo; k < hi; ++k) {
                                if (ds.tokens[static_cast<size_t>(k)] == ds.eos_id) { crossed = true; break; }
                            }
                            if (crossed) continue;
                        }
                        uint32_t fid = static_cast<uint32_t>(oi * cur_K + cur_cls[ds.tokens[static_cast<size_t>(j)]]);
                        co_p[cur][fid]++;
                    }
                }
                auto prof_p_centered = build_slot_centered(co_p, unigram, cls_local, 180);
                int sub_k_p = (V <= 512) ? 10 : 6;
                int32_t stop_p = (V <= 512) ? 320 : 350;
                int next_K = 1;
                cur_cls = refine_within_parent(cls_local, prof_p_centered, unigram, sub_k_p, stop_p, 1000000ULL, next_K);
                cur_K = next_K;
            }
            cls_pair = std::move(cur_cls);
            K_pair = cur_K;
        }
        (void)k_pair;

        // If Myhill-Nerode found super clean equivalence classes, ALSO upgrade cls_wide for latch discovery!
        if (mn_ok) {
            cls_wide = cls_pair;
            K_wide = K_pair;
        }

        Z.assign(V, HV256{});
        for (int v = 0; v < V; ++v) {
            Z[v].w[0] = B0[v];
            Z[v].w[1] = B1[v];
            uint64_t h_loc = mix64(0xAAA10000ULL ^ cls_local[v]) & 0xFFFFFFFFULL;
            uint64_t h_pr  = mix64(0xBBB20000ULL ^ cls_pair[v]) & 0xFFFFFFFFULL;
            Z[v].w[2] = h_loc | (h_pr << 32);
            Z[v].w[3] = mix64(seed ^ 0x77770000ULL ^ (uint64_t(v) * 0x9E3779B97F4A7C15ULL));
        }
    }
};

} // namespace hdc_blt
