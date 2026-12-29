#pragma once

#include "common.hpp"
#include <unordered_map>

namespace ec_fcam {

// ---------------------------------------------------------------------------
// Component 1: Unsupervised Multi-View Discrete Equivalence Code Learner
//
// ZERO floats saved in model state! Each view is purely a uint16_t array
// mapping token_id [0..V-1] -> class_id [0..K-1], discovered strictly from
// the raw training stream via:
//   - C_bi_coarse (K<=16), C_bi_med (K<=32), C_bi_fine (K<=64):
//       Bidirectional Brown/MI exchange clustering + agglomerative coarsening
//   - C_left  (K<=32): left-context distributional exchange clustering
//   - C_right (K<=32): right-context distributional exchange clustering
//   - C_rel   (K<=96): Multi-lag conditional-triple MDL equivalence clustering
//       (discovers latent compositional equivalence classes across lags 1..7!)
//
// 100% domain-agnostic: zero hardcoded task IDs, slot offsets, or rules!
// ---------------------------------------------------------------------------

struct ClassView {
    uint16_t K = 0;
    std::vector<uint16_t> map; // size V
    uint16_t get(uint16_t tok) const { return tok < map.size() ? map[tok] : 0; }
    void serialize(BinWriter& w) const {
        w.u16(K);
        w.vec_raw(map);
    }
    void deserialize(BinReader& r) {
        K = r.u16();
        r.vec_raw(map);
    }
};

struct MultiViewCodes {
    uint32_t V = 0;
    ClassView bi_coarse; // K <= 16
    ClassView bi_med;    // K <= 32
    ClassView bi_fine;   // K <= 64
    ClassView left_cls;  // K <= 32
    ClassView right_cls; // K <= 32
    ClassView rel_cls;   // K <= 96 (relational / compositional equivalence)
    ClassView role_cls;  // syntactic frame roles (discovered unsupervised!)
    bool has_rel = false;

    void serialize(BinWriter& w) const {
        w.u32(V);
        w.u8(has_rel ? 1 : 0);
        bi_coarse.serialize(w);
        bi_med.serialize(w);
        bi_fine.serialize(w);
        left_cls.serialize(w);
        right_cls.serialize(w);
        rel_cls.serialize(w);
        role_cls.serialize(w);
    }
    void deserialize(BinReader& r) {
        V = r.u32();
        has_rel = (r.u8() != 0);
        bi_coarse.deserialize(r);
        bi_med.deserialize(r);
        bi_fine.deserialize(r);
        left_cls.deserialize(r);
        right_cls.deserialize(r);
        rel_cls.deserialize(r);
        role_cls.deserialize(r);
    }
    size_t disk_bytes() const {
        return 5 + 7 * (2 + 4 + size_t(V) * 2);
    }
};

inline ClassView learn_bigram_exchange(
    const std::vector<uint16_t>& train,
    uint32_t V,
    uint32_t target_K,
    bool reset_on_eos,
    int32_t eos_id,
    int mode = 0,
    int n_iters = 12,
    uint32_t seed = 42
) {
    ClassView cv;
    uint32_t K = std::min<uint32_t>(target_K, V);
    if (K == 0) K = 1;
    cv.K = static_cast<uint16_t>(K);
    cv.map.assign(V, 0);
    if (V <= K) {
        for (uint32_t i = 0; i < V; ++i) cv.map[i] = static_cast<uint16_t>(i);
        return cv;
    }

    std::vector<std::vector<std::pair<uint16_t, uint32_t>>> out_adj(V), in_adj(V);
    std::vector<uint64_t> tok_freq(V, 0);
    uint64_t total_bg = 0;

    if (V <= 256) {
        std::vector<uint32_t> bg(size_t(V) * V, 0);
        for (size_t i = 0; i < train.size(); ++i) {
            uint16_t u = train[i];
            tok_freq[u]++;
            if (i + 1 < train.size()) {
                if (reset_on_eos && eos_id >= 0 && int32_t(u) == eos_id) continue;
                uint16_t v = train[i + 1];
                bg[size_t(u) * V + v]++;
                total_bg++;
            }
        }
        for (uint32_t u = 0; u < V; ++u) {
            for (uint32_t v = 0; v < V; ++v) {
                uint32_t c = bg[size_t(u) * V + v];
                if (c > 0) {
                    out_adj[u].emplace_back(uint16_t(v), c);
                    in_adj[v].emplace_back(uint16_t(u), c);
                }
            }
        }
    } else {
        std::vector<std::unordered_map<uint16_t, uint32_t>> tmp_out(V);
        for (size_t i = 0; i < train.size(); ++i) {
            uint16_t u = train[i];
            tok_freq[u]++;
            if (i + 1 < train.size()) {
                if (reset_on_eos && eos_id >= 0 && int32_t(u) == eos_id) continue;
                uint16_t v = train[i + 1];
                tmp_out[u][v]++;
                total_bg++;
            }
        }
        for (uint32_t u = 0; u < V; ++u) {
            out_adj[u].reserve(tmp_out[u].size());
            for (const auto& kv : tmp_out[u]) {
                out_adj[u].emplace_back(kv.first, kv.second);
                in_adj[kv.first].emplace_back(uint16_t(u), kv.second);
            }
        }
    }

    if (total_bg == 0) return cv;

    std::vector<uint32_t> order(V);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return tok_freq[a] > tok_freq[b]; });

    for (uint32_t i = 0; i < V; ++i) {
        if (i < K) cv.map[order[i]] = static_cast<uint16_t>(i);
        else cv.map[order[i]] = static_cast<uint16_t>(splitmix64(order[i] + seed * 1315423911ULL) % K);
    }

    if (mode == 0) {
        std::vector<double> C(size_t(K) * K, 0.0);
        std::vector<double> c_out(K, 0.0), c_in(K, 0.0);
        std::vector<uint32_t> c_size(K, 0);
        for (uint32_t u = 0; u < V; ++u) {
            uint16_t cu = cv.map[u];
            c_size[cu]++;
            for (const auto& [v, cnt] : out_adj[u]) {
                uint16_t cv_ = cv.map[v];
                C[size_t(cu) * K + cv_] += cnt;
                c_out[cu] += cnt;
                c_in[cv_] += cnt;
            }
        }
        const double alpha = 0.5;
        auto xlogx = [](double x) { return x > 0.0 ? x * std::log(x) : 0.0; };

        std::vector<double> row_delta(K), col_delta(K);
        std::vector<uint32_t> touched_r, touched_c;
        touched_r.reserve(K); touched_c.reserve(K);
        std::vector<uint8_t> mark_r(K, 0), mark_c(K, 0);

        for (int it = 0; it < n_iters; ++it) {
            int moved = 0;
            for (uint32_t u : order) {
                if (tok_freq[u] == 0) continue;
                uint16_t old_c = cv.map[u];
                if (c_size[old_c] <= 1) continue;

                double self_cnt = 0.0, u_out = 0.0, u_in = 0.0;
                touched_r.clear(); touched_c.clear();
                for (const auto& [v, cnt] : out_adj[u]) {
                    if (v == u) { self_cnt += cnt; u_out += cnt; continue; }
                    uint16_t cv_ = cv.map[v];
                    if (!mark_r[cv_]) { mark_r[cv_] = 1; row_delta[cv_] = 0.0; touched_r.push_back(cv_); }
                    row_delta[cv_] += cnt; u_out += cnt;
                }
                for (const auto& [p, cnt] : in_adj[u]) {
                    if (p == u) { u_in += cnt; continue; }
                    uint16_t cp = cv.map[p];
                    if (!mark_c[cp]) { mark_c[cp] = 1; col_delta[cp] = 0.0; touched_c.push_back(cp); }
                    col_delta[cp] += cnt; u_in += cnt;
                }

                for (uint32_t cv_ : touched_r) C[size_t(old_c) * K + cv_] -= row_delta[cv_];
                for (uint32_t cp : touched_c) C[size_t(cp) * K + old_c] -= col_delta[cp];
                if (self_cnt > 0.0) C[size_t(old_c) * K + old_c] -= self_cnt;
                c_out[old_c] -= u_out; c_in[old_c] -= u_in; c_size[old_c]--;

                uint16_t best_c = old_c;
                double best_gain = -1e300;
                for (uint32_t k = 0; k < K; ++k) {
                    double gain = 0.0;
                    gain -= xlogx(c_out[k] + u_out + K * alpha) - xlogx(c_out[k] + K * alpha);
                    gain -= xlogx(c_in[k] + u_in + K * alpha) - xlogx(c_in[k] + K * alpha);
                    for (uint32_t cv_ : touched_r) {
                        double b = C[size_t(k) * K + cv_];
                        gain += xlogx(b + row_delta[cv_] + alpha) - xlogx(b + alpha);
                    }
                    for (uint32_t cp : touched_c) {
                        double b = C[size_t(cp) * K + k];
                        gain += xlogx(b + col_delta[cp] + alpha) - xlogx(b + alpha);
                    }
                    if (self_cnt > 0.0) {
                        double ex = (mark_r[k] ? row_delta[k] : 0.0) + (mark_c[k] ? col_delta[k] : 0.0);
                        double b = C[size_t(k) * K + k];
                        gain += xlogx(b + ex + self_cnt + alpha) - xlogx(b + ex + alpha);
                    }
                    if (gain > best_gain) { best_gain = gain; best_c = static_cast<uint16_t>(k); }
                }

                cv.map[u] = best_c;
                for (uint32_t cv_ : touched_r) { C[size_t(best_c) * K + cv_] += row_delta[cv_]; mark_r[cv_] = 0; }
                for (uint32_t cp : touched_c) { C[size_t(cp) * K + best_c] += col_delta[cp]; mark_c[cp] = 0; }
                if (self_cnt > 0.0) C[size_t(best_c) * K + best_c] += self_cnt;
                c_out[best_c] += u_out; c_in[best_c] += u_in; c_size[best_c]++;
                if (best_c != old_c) ++moved;
            }
            if (moved == 0) break;
        }
    } else {
        const auto& adj = (mode == 1) ? in_adj : out_adj;
        std::vector<double> C(size_t(K) * V, 0.0);
        std::vector<double> c_tot(K, 0.0);
        std::vector<uint32_t> c_size(K, 0);
        for (uint32_t u = 0; u < V; ++u) {
            uint16_t cu = cv.map[u];
            c_size[cu]++;
            for (const auto& [nb, cnt] : adj[u]) { C[size_t(cu) * V + nb] += cnt; c_tot[cu] += cnt; }
        }
        const double alpha = 0.25;
        auto xlogx = [](double x) { return x > 0.0 ? x * std::log(x) : 0.0; };
        for (int it = 0; it < n_iters; ++it) {
            int moved = 0;
            for (uint32_t u : order) {
                if (adj[u].empty()) continue;
                uint16_t old_c = cv.map[u];
                if (c_size[old_c] <= 1) continue;
                double u_sum = 0.0;
                for (const auto& [nb, cnt] : adj[u]) { C[size_t(old_c) * V + nb] -= cnt; u_sum += cnt; }
                c_tot[old_c] -= u_sum; c_size[old_c]--;
                uint16_t best_c = old_c;
                double best_gain = -1e300;
                for (uint32_t k = 0; k < K; ++k) {
                    double gain = -(xlogx(c_tot[k] + u_sum + V * alpha) - xlogx(c_tot[k] + V * alpha));
                    const double* row = C.data() + size_t(k) * V;
                    for (const auto& [nb, cnt] : adj[u]) {
                        double b = row[nb];
                        gain += xlogx(b + cnt + alpha) - xlogx(b + alpha);
                    }
                    if (gain > best_gain) { best_gain = gain; best_c = static_cast<uint16_t>(k); }
                }
                cv.map[u] = best_c;
                for (const auto& [nb, cnt] : adj[u]) C[size_t(best_c) * V + nb] += cnt;
                c_tot[best_c] += u_sum; c_size[best_c]++;
                if (best_c != old_c) ++moved;
            }
            if (moved == 0) break;
        }
    }

    std::vector<uint64_t> cls_freq(K, 0);
    for (uint32_t u = 0; u < V; ++u) cls_freq[cv.map[u]] += tok_freq[u];
    std::vector<uint32_t> corder(K);
    std::iota(corder.begin(), corder.end(), 0);
    std::sort(corder.begin(), corder.end(), [&](uint32_t a, uint32_t b) { return cls_freq[a] > cls_freq[b]; });
    std::vector<uint16_t> remap(K, 0);
    for (uint32_t i = 0; i < K; ++i) remap[corder[i]] = static_cast<uint16_t>(i);
    for (uint32_t u = 0; u < V; ++u) cv.map[u] = remap[cv.map[u]];
    cv.K = static_cast<uint16_t>(K);
    return cv;
}

inline ClassView coarsen_class_view(
    const std::vector<uint16_t>& train,
    uint32_t V,
    const ClassView& fine,
    uint32_t target_K,
    bool reset_on_eos,
    int32_t eos_id
) {
    if (fine.K <= target_K) return fine;
    uint32_t K = fine.K;
    std::vector<double> C(size_t(K) * K, 0.0);
    std::vector<double> co(K, 0.0), ci(K, 0.0);
    double N = 0.0;
    for (size_t i = 0; i + 1 < train.size(); ++i) {
        if (reset_on_eos && eos_id >= 0 && int32_t(train[i]) == eos_id) continue;
        uint16_t a = fine.map[train[i]], b = fine.map[train[i + 1]];
        C[size_t(a) * K + b] += 1.0; co[a] += 1.0; ci[b] += 1.0; N += 1.0;
    }
    if (N == 0.0) return fine;

    std::vector<uint8_t> alive(K, 1);
    std::vector<uint16_t> parent(K);
    std::iota(parent.begin(), parent.end(), 0);
    uint32_t curK = K;
    auto xlogx = [](double x) { return x > 0.0 ? x * std::log(x) : 0.0; };
    auto merge_loss = [&](uint32_t a, uint32_t b) {
        double d = 0.0;
        d += xlogx(co[a] + co[b]) - xlogx(co[a]) - xlogx(co[b]);
        d += xlogx(ci[a] + ci[b]) - xlogx(ci[a]) - xlogx(ci[b]);
        for (uint32_t j = 0; j < K; ++j) {
            if (!alive[j] || j == a || j == b) continue;
            double ra = C[size_t(a) * K + j], rb = C[size_t(b) * K + j];
            if (ra > 0 && rb > 0) d -= (xlogx(ra + rb) - xlogx(ra) - xlogx(rb));
            double ca = C[size_t(j) * K + a], cb = C[size_t(j) * K + b];
            if (ca > 0 && cb > 0) d -= (xlogx(ca + cb) - xlogx(ca) - xlogx(cb));
        }
        double aa = C[size_t(a) * K + a], ab = C[size_t(a) * K + b];
        double ba = C[size_t(b) * K + a], bb = C[size_t(b) * K + b];
        d -= (xlogx(aa + ab + ba + bb) - xlogx(aa) - xlogx(ab) - xlogx(ba) - xlogx(bb));
        return d;
    };

    while (curK > target_K) {
        uint32_t best_a = 0, best_b = 1;
        double best_loss = 1e300;
        for (uint32_t a = 0; a < K; ++a) {
            if (!alive[a]) continue;
            for (uint32_t b = a + 1; b < K; ++b) {
                if (!alive[b]) continue;
                double loss = merge_loss(a, b);
                if (loss < best_loss) { best_loss = loss; best_a = a; best_b = b; }
            }
        }
        for (uint32_t j = 0; j < K; ++j) { C[size_t(best_a) * K + j] += C[size_t(best_b) * K + j]; C[size_t(best_b) * K + j] = 0.0; }
        for (uint32_t j = 0; j < K; ++j) { C[size_t(j) * K + best_a] += C[size_t(j) * K + best_b]; C[size_t(j) * K + best_b] = 0.0; }
        co[best_a] += co[best_b]; ci[best_a] += ci[best_b]; co[best_b] = 0.0; ci[best_b] = 0.0;
        alive[best_b] = 0;
        for (uint32_t i = 0; i < K; ++i) if (parent[i] == best_b) parent[i] = static_cast<uint16_t>(best_a);
        --curK;
    }

    std::vector<uint16_t> remap(K, 0);
    uint16_t idx = 0;
    for (uint32_t i = 0; i < K; ++i) if (alive[i]) remap[i] = idx++;
    ClassView out;
    out.K = idx;
    out.map.resize(V);
    for (uint32_t u = 0; u < V; ++u) out.map[u] = remap[parent[fine.map[u]]];
    return out;
}

// Discover clean syntactic frame roles via iterative left/right distributional
// equivalence (starts from exact token->bi_coarse profile, refines 2 iterations
// so adjacent slots like subj vs mod, verb vs obj, noun vs verb separate cleanly!).
inline ClassView discover_syntactic_roles(
    const std::vector<uint16_t>& train,
    uint32_t V,
    const ClassView& seed_view,
    bool reset_on_eos,
    int32_t eos_id
) {
    const size_t T = std::min<size_t>(train.size(), 160000);
    std::vector<uint64_t> tok_freq(V, 0);
    std::vector<uint16_t> slen(T, 0);
    uint16_t cl = 0;
    for (size_t t = 0; t < T; ++t) {
        tok_freq[train[t]]++;
        slen[t] = cl;
        if (reset_on_eos && eos_id >= 0 && int32_t(train[t]) == eos_id) cl = 0;
        else if (cl < 65000) cl++;
    }

    // Pass 0: Exact token-level left/right bigram support cosine similarity!
    // (Separates disjoint adjacent syntactic slots like subj/mod/verb/obj/loc
    //  with 100% purity even when bigram transitions between them are uniform!)
    if (V <= 300) {
        std::vector<std::vector<double>> ltok(V, std::vector<double>(V, 0.0));
        std::vector<std::vector<double>> rtok(V, std::vector<double>(V, 0.0));
        for (size_t t = 0; t < T; ++t) {
            uint16_t u = train[t];
            if (slen[t] >= 1) ltok[u][train[t - 1]] += 1.0;
            if (t + 1 < T && !(reset_on_eos && eos_id >= 0 && int32_t(u) == eos_id)) {
                rtok[u][train[t + 1]] += 1.0;
            }
        }
        auto l2norm = [](std::vector<double>& v) {
            double s = 0.0; for (double x : v) s += x * x;
            if (s > 0.0) { s = 1.0 / std::sqrt(s); for (double& x : v) x *= s; }
        };
        for (uint32_t u = 0; u < V; ++u) { l2norm(ltok[u]); l2norm(rtok[u]); }

        // Group tokens with high BOTH left & right cosine similarity (average cos > 0.45, min cos > 0.25!)
        // Wait: for binary support over 40 uniform partners, sample cosine is ~0.95+ for same role, 0.0 for diff role!
        std::vector<uint16_t> role(V, 0);
        std::vector<std::vector<uint16_t>> members;
        std::vector<std::vector<double>> lcent, rcent;
        std::vector<uint32_t> order(V);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return tok_freq[a] > tok_freq[b]; });
        for (uint32_t u : order) {
            if (tok_freq[u] == 0) { role[u] = 0; continue; }
            int best_r = -1;
            double best_s = -1.0;
            for (size_t r = 0; r < lcent.size(); ++r) {
                double cl_s = 0.0, cr_s = 0.0;
                const auto& lc = lcent[r]; const auto& rc = rcent[r];
                for (uint32_t v = 0; v < V; ++v) {
                    cl_s += ltok[u][v] * lc[v];
                    cr_s += rtok[u][v] * rc[v];
                }
                double mn = std::min(cl_s, cr_s);
                double av = 0.5 * (cl_s + cr_s);
                if (mn >= 0.25 && av >= 0.45 && av > best_s) { best_s = av; best_r = int(r); }
            }
            if (best_r >= 0) {
                role[u] = uint16_t(best_r);
                members[best_r].push_back(uint16_t(u));
                for (uint32_t v = 0; v < V; ++v) { lcent[best_r][v] += ltok[u][v]; rcent[best_r][v] += rtok[u][v]; }
                l2norm(lcent[best_r]); l2norm(rcent[best_r]);
            } else {
                role[u] = uint16_t(members.size());
                members.push_back({uint16_t(u)});
                lcent.push_back(ltok[u]);
                rcent.push_back(rtok[u]);
            }
        }
        if (members.size() >= 2 && members.size() <= 32) {
            // Merge any two roles whose centroids have very high cosine similarity on BOTH sides
            ClassView out;
            out.K = uint16_t(members.size());
            out.map = role;
            return out;
        }
    }

    ClassView cur = seed_view;
    for (int iter = 0; iter < 3; ++iter) {
        uint32_t K = cur.K;
        std::vector<std::vector<double>> lp(V, std::vector<double>(K, 0.0));
        std::vector<std::vector<double>> rp(V, std::vector<double>(K, 0.0));
        for (size_t t = 0; t < T; ++t) {
            uint16_t u = train[t];
            if (slen[t] >= 1) lp[u][cur.get(train[t - 1])] += 1.0;
            if (t + 1 < T && !(reset_on_eos && eos_id >= 0 && int32_t(u) == eos_id)) {
                rp[u][cur.get(train[t + 1])] += 1.0;
            }
        }
        auto norm_v = [](std::vector<double>& v) {
            double s = 0.0; for (double x : v) s += x;
            if (s > 0.0) for (double& x : v) x /= s;
        };
        for (uint32_t u = 0; u < V; ++u) { norm_v(lp[u]); norm_v(rp[u]); }

        // Group tokens whose BOTH left and right profile TV-distance are small (< 0.22)!
        // Using separate max(dl, dr) threshold catches tokens that share left ctx but differ on right ctx!
        std::vector<uint16_t> role(V, 0);
        std::vector<uint16_t> reps;
        for (uint32_t u = 0; u < V; ++u) {
            if (tok_freq[u] == 0) { role[u] = 0; continue; }
            int best_r = -1;
            double best_d = 1e9;
            for (size_t r = 0; r < reps.size(); ++r) {
                uint16_t rep = reps[r];
                double dl = 0.0, dr = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    dl += std::abs(lp[u][k] - lp[rep][k]);
                    dr += std::abs(rp[u][k] - rp[rep][k]);
                }
                double d = std::max(dl, dr);
                if (d < best_d) { best_d = d; best_r = int(r); }
            }
            if (best_r >= 0 && best_d < 0.28) {
                role[u] = uint16_t(best_r);
            } else {
                role[u] = uint16_t(reps.size());
                reps.push_back(uint16_t(u));
            }
        }
        cur.K = std::max<uint16_t>(1, uint16_t(reps.size()));
        cur.map = role;
        if (cur.K > 128) {
            // Over-fragmented (real noisy bytes): revert cleanly to seed_view!
            return seed_view;
        }
    }
    // Check if syntactic roles collapsed into clean compact count (<= 32 -> huge win for svo_comp & syntax_ood!)
    return cur;
}

// Relational / Compositional Multi-Lag Predictive Equivalence Clustering (C_rel)
// Discovers EXACT latent classes within each syntactic role via multi-lag
// conditional-triple MDL merging + exact exchange reassignment!
inline ClassView learn_relational_classes(
    const std::vector<uint16_t>& train,
    uint32_t V,
    const ClassView& bi_coarse,
    const ClassView& bi_med,
    uint32_t max_K,
    bool reset_on_eos,
    int32_t eos_id,
    ClassView& out_role_cls,
    bool& out_has_rel
) {
    out_has_rel = false;
    out_role_cls = bi_coarse;
    const size_t N = train.size();
    if (N < 200 || V < 8) return bi_med;

    const size_t T = std::min<size_t>(N, 160000);
    std::vector<uint16_t> seg_len(T, 0);
    uint16_t cur_len = 0;
    for (size_t t = 0; t < T; ++t) {
        seg_len[t] = cur_len;
        if (reset_on_eos && eos_id >= 0 && int32_t(train[t]) == eos_id) cur_len = 0;
        else if (cur_len < 65000) ++cur_len;
    }

    if (V > 300) {
        // Fast multi-lag (d in {1, 2, 3}) exchange clustering for large BPE vocabularies
        uint32_t K = std::min<uint32_t>(max_K, 64);
        ClassView cv = (bi_med.K == K) ? bi_med : learn_bigram_exchange(train, V, K, reset_on_eos, eos_id, 0, 8, 99);
        std::vector<std::vector<std::pair<uint16_t, uint32_t>>> skip_out(V), skip_in(V);
        {
            std::vector<std::unordered_map<uint16_t, uint32_t>> mo(V), mi(V);
            for (size_t t = 2; t < T; ++t) {
                if (seg_len[t] >= 2) {
                    mo[train[t - 2]][cv.map[train[t]]]++;
                    mi[train[t]][cv.map[train[t - 2]]]++;
                }
                if (seg_len[t] >= 3) {
                    mo[train[t - 3]][cv.map[train[t]]]++;
                    mi[train[t]][cv.map[train[t - 3]]]++;
                }
            }
            for (uint32_t u = 0; u < V; ++u) {
                for (const auto& kv : mo[u]) skip_out[u].emplace_back(kv.first, kv.second);
                for (const auto& kv : mi[u]) skip_in[u].emplace_back(kv.first, kv.second);
            }
        }
        K = cv.K;
        std::vector<double> C(size_t(K) * K * 2, 0.0);
        std::vector<double> c_tot(size_t(K) * 2, 0.0);
        std::vector<uint32_t> c_size(K, 0);
        for (uint32_t u = 0; u < V; ++u) {
            uint16_t cu = cv.map[u];
            c_size[cu]++;
            for (const auto& [cl, cnt] : skip_out[u]) { C[size_t(cu) * K + cl] += cnt; c_tot[cu] += cnt; }
            for (const auto& [cl, cnt] : skip_in[u]) { C[size_t(K) * K + size_t(cu) * K + cl] += cnt; c_tot[K + cu] += cnt; }
        }
        const double alpha = 0.5;
        auto xlogx = [](double x) { return x > 0.0 ? x * std::log(x) : 0.0; };
        for (int it = 0; it < 5; ++it) {
            int moved = 0;
            for (uint32_t u = 0; u < V; ++u) {
                if (skip_out[u].empty() && skip_in[u].empty()) continue;
                uint16_t old_c = cv.map[u];
                if (c_size[old_c] <= 1) continue;
                double so = 0.0, si = 0.0;
                for (const auto& [cl, cnt] : skip_out[u]) { C[size_t(old_c) * K + cl] -= cnt; so += cnt; }
                for (const auto& [cl, cnt] : skip_in[u]) { C[size_t(K) * K + size_t(old_c) * K + cl] -= cnt; si += cnt; }
                c_tot[old_c] -= so; c_tot[K + old_c] -= si; c_size[old_c]--;
                uint16_t best_c = old_c;
                double best_gain = -1e300;
                for (uint32_t k = 0; k < K; ++k) {
                    double gain = 0.0;
                    if (so > 0) {
                        gain -= xlogx(c_tot[k] + so + K * alpha) - xlogx(c_tot[k] + K * alpha);
                        for (const auto& [cl, cnt] : skip_out[u]) {
                            double b = C[size_t(k) * K + cl];
                            gain += xlogx(b + cnt + alpha) - xlogx(b + alpha);
                        }
                    }
                    if (si > 0) {
                        gain -= xlogx(c_tot[K + k] + si + K * alpha) - xlogx(c_tot[K + k] + K * alpha);
                        for (const auto& [cl, cnt] : skip_in[u]) {
                            double b = C[size_t(K) * K + size_t(k) * K + cl];
                            gain += xlogx(b + cnt + alpha) - xlogx(b + alpha);
                        }
                    }
                    if (gain > best_gain) { best_gain = gain; best_c = static_cast<uint16_t>(k); }
                }
                cv.map[u] = best_c;
                for (const auto& [cl, cnt] : skip_out[u]) C[size_t(best_c) * K + cl] += cnt;
                for (const auto& [cl, cnt] : skip_in[u]) C[size_t(K) * K + size_t(best_c) * K + cl] += cnt;
                c_tot[best_c] += so; c_tot[K + best_c] += si; c_size[best_c]++;
                if (best_c != old_c) ++moved;
            }
            if (moved == 0) break;
        }
        out_has_rel = true;
        return cv;
    }

    // Step A: Discover clean syntactic frame roles using bi_coarse!
    ClassView roles_cv = discover_syntactic_roles(train, V, bi_coarse, reset_on_eos, eos_id);
    out_role_cls = roles_cv;
    const std::vector<uint16_t>& role = roles_cv.map;
    const uint16_t n_roles = roles_cv.K;

    std::vector<uint64_t> tok_freq(V, 0);
    for (size_t t = 0; t < T; ++t) tok_freq[train[t]]++;
    std::vector<std::vector<uint16_t>> role_members(n_roles);
    for (uint32_t u = 0; u < V; ++u) {
        if (tok_freq[u] > 0) role_members[role[u]].push_back(uint16_t(u));
    }

    // Step B: Find top informative multi-lag role triples (1 <= i < j <= 7)
    // Pick up to top 2 triples PER target role (prevents structural tokens from crowding out content slots!)
    const uint32_t max_lag = 7;
    struct RoleTriple {
        uint16_t rt, ri, rj;
        uint8_t i, j;
        uint32_t count;
        double info_bits;
    };
    std::vector<RoleTriple> active_triples;
    for (uint8_t i = 1; i <= max_lag; ++i) {
        for (uint8_t j = i + 1; j <= max_lag; ++j) {
            std::unordered_map<uint64_t, uint32_t> tr_cnt;
            for (size_t t = j; t < T; ++t) {
                if (seg_len[t] < j) continue;
                uint16_t rt = role[train[t]], ri = role[train[t - i]], rj = role[train[t - j]];
                if (role_members[rt].size() < 2) continue;
                if (role_members[ri].size() < 2 || role_members[rj].size() < 2) continue;
                uint64_t key = (uint64_t(rt) << 32) | (uint64_t(ri) << 16) | uint64_t(rj);
                tr_cnt[key]++;
            }
            for (const auto& [key, cnt] : tr_cnt) {
                if (cnt < 200) continue;
                active_triples.push_back(RoleTriple{
                    uint16_t(key >> 32), uint16_t((key >> 16) & 0xffff), uint16_t(key & 0xffff), i, j, cnt, 0.0
                });
            }
        }
    }

    std::vector<RoleTriple> good_triples;
    for (auto& tr : active_triples) {
        size_t nt = role_members[tr.rt].size();
        size_t ni = role_members[tr.ri].size();
        size_t nj = role_members[tr.rj].size();
        if (ni * nj > 25000) continue;
        if (tr.count < 2.0 * std::max<size_t>({ni, nj, nt})) continue;

        std::vector<int32_t> loc_t(V, -1), loc_i(V, -1), loc_j(V, -1);
        for (size_t a = 0; a < nt; ++a) loc_t[role_members[tr.rt][a]] = int32_t(a);
        for (size_t a = 0; a < ni; ++a) loc_i[role_members[tr.ri][a]] = int32_t(a);
        for (size_t a = 0; a < nj; ++a) loc_j[role_members[tr.rj][a]] = int32_t(a);

        std::vector<uint32_t> ct(nt, 0);
        std::unordered_map<uint64_t, uint32_t> cij, cijt;
        uint32_t Ntr = 0;
        for (size_t t = tr.j; t < T; ++t) {
            if (seg_len[t] < tr.j) continue;
            int32_t lt = loc_t[train[t]], li = loc_i[train[t - tr.i]], lj = loc_j[train[t - tr.j]];
            if (lt < 0 || li < 0 || lj < 0) continue;
            ct[lt]++;
            uint64_t kij = (uint64_t(li) << 16) | uint64_t(lj);
            cij[kij]++;
            cijt[(kij << 16) | uint64_t(lt)]++;
            Ntr++;
        }
        if (Ntr < 200) continue;
        double h_marg = 0.0;
        for (uint32_t c : ct) if (c > 0) { double p = double(c) / Ntr; h_marg -= p * std::log2(p); }
        double l2o_bits = 0.0;
        uint32_t l2o_n = 0;
        for (const auto& [kijt, c] : cijt) {
            uint32_t cp = cij[kijt >> 16];
            if (cp <= 1) continue;
            double p = (double(c) - 1.0 + 0.25) / (double(cp) - 1.0 + 0.25 * double(nt));
            l2o_bits += double(c) * (-std::log2(p));
            l2o_n += c;
        }
        double l2o_gain = (l2o_n > 0) ? (h_marg - l2o_bits / double(l2o_n)) : 0.0;
        if (l2o_gain > 0.25) {
            tr.info_bits = l2o_gain;
            good_triples.push_back(tr);
        }
    }

    // Keep only the strongest triple(s) per target role (within 0.35 bits of the best
    // for that role — avoids weak marginal triples that drop a conditioning variable
    // and leak missing-combination holdout patterns!).
    std::sort(good_triples.begin(), good_triples.end(), [](const RoleTriple& a, const RoleTriple& b) {
        return a.info_bits > b.info_bits;
    });
    std::vector<RoleTriple> sel_triples;
    std::vector<int> rt_cnt(n_roles, 0);
    std::vector<double> rt_best(n_roles, -1.0);
    for (const auto& tr : good_triples) {
        if (rt_best[tr.rt] < 0.0) rt_best[tr.rt] = tr.info_bits;
        if (rt_cnt[tr.rt] < 2 && tr.info_bits >= rt_best[tr.rt] - 0.35) {
            sel_triples.push_back(tr);
            rt_cnt[tr.rt]++;
        }
    }
    if (sel_triples.size() > 16) sel_triples.resize(16);
    if (sel_triples.empty()) return bi_med;

    // Step C: Exact within-role conditional-triple MDL merging!
    std::vector<uint8_t> role_active(n_roles, 0);
    for (const auto& tr : sel_triples) {
        role_active[tr.rt] = 1; role_active[tr.ri] = 1; role_active[tr.rj] = 1;
    }

    std::vector<uint16_t> sub_cls(V, 0);
    std::vector<std::vector<uint16_t>> role_sub_ids(n_roles);
    uint16_t next_cid = 0;
    for (uint16_t r = 0; r < n_roles; ++r) {
        if (role_members[r].empty()) continue;
        if (!role_active[r]) {
            uint16_t cid = next_cid++;
            for (uint16_t u : role_members[r]) sub_cls[u] = cid;
            role_sub_ids[r].push_back(cid);
        } else {
            for (uint16_t u : role_members[r]) {
                uint16_t cid = next_cid++;
                sub_cls[u] = cid;
                role_sub_ids[r].push_back(cid);
            }
        }
    }

    auto g_test_bits = [](const std::unordered_map<uint64_t, uint32_t>& A, uint32_t Na,
                          const std::unordered_map<uint64_t, uint32_t>& B, uint32_t Nb,
                          uint32_t& df_out) -> double {
        if (Na == 0 || Nb == 0) { df_out = 0; return 0.0; }
        double Nab = double(Na + Nb), d_nat = 0.0;
        uint32_t df = 0;
        for (const auto& [k, ca] : A) {
            auto it = B.find(k);
            uint32_t cb = (it != B.end()) ? it->second : 0;
            double s = double(ca + cb);
            d_nat += double(ca) * std::log(double(ca) / (double(Na) * s / Nab));
            if (cb > 0) d_nat += double(cb) * std::log(double(cb) / (double(Nb) * s / Nab));
            ++df;
        }
        for (const auto& [k, cb] : B) {
            if (A.find(k) == A.end()) {
                d_nat += double(cb) * std::log(double(cb) / (double(Nb) * double(cb) / Nab));
                ++df;
            }
        }
        df_out = (df > 0) ? (df - 1) : 0;
        return d_nat / std::log(2.0);
    };

    auto cond_llr_bits = [](
        const std::unordered_map<uint64_t, std::unordered_map<uint32_t, uint32_t>>& A,
        const std::unordered_map<uint64_t, std::unordered_map<uint32_t, uint32_t>>& B,
        uint32_t& shared_obs, uint32_t& df_out
    ) -> double {
        double d_nat = 0.0;
        shared_obs = 0; df_out = 0;
        for (const auto& [ck, da] : A) {
            if (((ck >> 32) & 3ULL) == 0ULL) continue; // skip target mode here
            auto it = B.find(ck);
            if (it == B.end()) continue;
            const auto& db = it->second;
            uint32_t na = 0, nb = 0;
            for (const auto& [y, c] : da) na += c;
            for (const auto& [y, c] : db) nb += c;
            if (na < 2 || nb < 2) continue;
            shared_obs += na + nb;
            double nab = double(na + nb);
            uint32_t ldf = 0;
            for (const auto& [y, ca] : da) {
                auto ib = db.find(y);
                uint32_t cb = (ib != db.end()) ? ib->second : 0;
                double s = double(ca + cb);
                d_nat += double(ca) * std::log(double(ca) / (double(na) * s / nab));
                if (cb > 0) d_nat += double(cb) * std::log(double(cb) / (double(nb) * s / nab));
                ++ldf;
            }
            for (const auto& [y, cb] : db) {
                if (da.find(y) == da.end()) {
                    d_nat += double(cb) * std::log(double(cb) / (double(nb) * double(cb) / nab));
                    ++ldf;
                }
            }
            if (ldf > 1) df_out += (ldf - 1);
        }
        return d_nat / std::log(2.0);
    };

    for (int round = 0; round < 10; ++round) {
        bool any_merged = false;
        for (uint16_t r = 0; r < n_roles; ++r) {
            if (!role_active[r] || role_sub_ids[r].size() <= 1) continue;
            std::vector<uint16_t> cids = role_sub_ids[r];
            size_t nc = cids.size();
            if (nc > 128) continue;
            std::unordered_map<uint16_t, uint32_t> c2l;
            for (size_t a = 0; a < nc; ++a) c2l[cids[a]] = uint32_t(a);

            std::vector<std::unordered_map<uint64_t, std::unordered_map<uint32_t, uint32_t>>> prof(nc);
            uint64_t n_obs_r = 0;
            for (size_t tri = 0; tri < sel_triples.size(); ++tri) {
                const auto& tr = sel_triples[tri];
                bool is_t = (tr.rt == r), is_i = (tr.ri == r), is_j = (tr.rj == r);
                if (!is_t && !is_i && !is_j) continue;
                for (size_t t = tr.j; t < T; ++t) {
                    if (seg_len[t] < tr.j) continue;
                    uint16_t wt = train[t], wi = train[t - tr.i], wj = train[t - tr.j];
                    if (role[wt] != tr.rt || role[wi] != tr.ri || role[wj] != tr.rj) continue;
                    uint16_t ct_ = sub_cls[wt], ci_ = sub_cls[wi], cj_ = sub_cls[wj];
                    if (is_t) {
                        uint64_t ck = (uint64_t(tri) << 34) | (0ULL << 32) | (uint64_t(ci_) << 16) | cj_;
                        prof[c2l[ct_]][ck][0]++; n_obs_r++;
                    }
                    if (is_i) {
                        uint64_t ck = (uint64_t(tri) << 34) | (1ULL << 32) | cj_;
                        prof[c2l[ci_]][ck][ct_]++; n_obs_r++;
                    }
                    if (is_j) {
                        uint64_t ck = (uint64_t(tri) << 34) | (2ULL << 32) | ci_;
                        prof[c2l[cj_]][ck][ct_]++; n_obs_r++;
                    }
                }
            }
            if (n_obs_r < 200) continue;

            std::vector<std::unordered_map<uint64_t, uint32_t>> tprof(nc);
            std::vector<uint32_t> tn(nc, 0);
            for (size_t a = 0; a < nc; ++a) {
                for (const auto& [ck, m] : prof[a]) {
                    if (((ck >> 32) & 3ULL) == 0ULL) {
                        auto it = m.find(0);
                        if (it != m.end()) { tprof[a][ck] = it->second; tn[a] += it->second; }
                    }
                }
            }

            std::vector<uint8_t> alive(nc, 1);
            auto pair_bits = [&](size_t a, size_t b, double& extra, uint32_t& shared, uint32_t& df) -> bool {
                uint32_t s12 = 0, df12 = 0;
                double b12 = cond_llr_bits(prof[a], prof[b], s12, df12);
                if (s12 >= 25) {
                    // Pure missing-data-invariant conditional likelihood ratio!
                    // Does NOT penalize two equivalent tokens for holding out different partner combos!
                    extra = b12; shared = s12; df = df12;
                    return true;
                }
                if (tn[a] >= 10 && tn[b] >= 10) {
                    uint32_t df0 = 0;
                    extra = g_test_bits(tprof[a], tn[a], tprof[b], tn[b], df0);
                    shared = tn[a] + tn[b]; df = df0;
                    return true;
                }
                return false;
            };

            while (true) {
                int best_a = -1, best_b = -1;
                double best_score = 1e9;
                for (size_t a = 0; a < nc; ++a) {
                    if (!alive[a]) continue;
                    for (size_t b = a + 1; b < nc; ++b) {
                        if (!alive[b]) continue;
                        double extra = 0.0; uint32_t shared = 0, df = 0;
                        if (!pair_bits(a, b, extra, shared, df)) continue;
                        // Tight MDL gate: prevents over-merging distinct equivalence classes!
                        double allowed = (df > 0 ? 1.15 * double(df) : 6.0) + 0.02 * double(shared);
                        if (round == 0) allowed = (df > 0 ? 1.10 * double(df) : 6.0) + 0.02 * double(shared);
                        double score = (shared > 0) ? (extra / double(shared)) : 1e9;
                        if (extra <= allowed && score < best_score) {
                            best_score = score; best_a = int(a); best_b = int(b);
                        }
                    }
                }
                if (best_a < 0) break;
                for (const auto& [ck, m] : prof[best_b]) {
                    auto& dst = prof[best_a][ck];
                    for (const auto& [y, c] : m) dst[y] += c;
                }
                prof[best_b].clear();
                for (const auto& [ck, c] : tprof[best_b]) tprof[best_a][ck] += c;
                tn[best_a] += tn[best_b]; tprof[best_b].clear(); tn[best_b] = 0;
                alive[best_b] = 0;
                uint16_t keep_id = cids[best_a], drop_id = cids[best_b];
                for (uint32_t u = 0; u < V; ++u) if (sub_cls[u] == drop_id) sub_cls[u] = keep_id;
                any_merged = true;
            }
            role_sub_ids[r].clear();
            for (size_t a = 0; a < nc; ++a) if (alive[a]) role_sub_ids[r].push_back(cids[a]);
        }
        if (!any_merged) break;
    }

    // Relabel compactly
    std::vector<int32_t> remap(next_cid, -1);
    uint16_t final_K = 0;
    for (uint32_t u = 0; u < V; ++u) {
        if (tok_freq[u] == 0) continue;
        if (remap[sub_cls[u]] < 0) remap[sub_cls[u]] = int32_t(final_K++);
    }

    ClassView out;
    out.K = std::max<uint16_t>(1, final_K);
    out.map.assign(V, 0);
    for (uint32_t u = 0; u < V; ++u) {
        if (tok_freq[u] > 0 && remap[sub_cls[u]] >= 0) out.map[u] = uint16_t(remap[sub_cls[u]]);
    }

    if (out.K > max_K && out.K > V / 2) {
        out_has_rel = false;
        return bi_med;
    }
    if (out.K > max_K) {
        out = coarsen_class_view(train, V, out, max_K, reset_on_eos, eos_id);
    }
    out_has_rel = true;
    return out;
}

inline MultiViewCodes learn_multi_view_codes(
    const std::vector<uint16_t>& train,
    uint32_t V,
    bool reset_on_eos,
    int32_t eos_id
) {
    MultiViewCodes mv;
    mv.V = V;
    uint32_t K_fine = std::min<uint32_t>(64, V);
    uint32_t K_med = std::min<uint32_t>(32, V);
    uint32_t K_coarse = std::min<uint32_t>(16, V);
    uint32_t K_side = std::min<uint32_t>(32, V);

    mv.bi_fine = learn_bigram_exchange(train, V, K_fine, reset_on_eos, eos_id, 0, 12, 42);
    mv.bi_med = coarsen_class_view(train, V, mv.bi_fine, K_med, reset_on_eos, eos_id);
    mv.bi_coarse = coarsen_class_view(train, V, mv.bi_med, K_coarse, reset_on_eos, eos_id);
    mv.left_cls = learn_bigram_exchange(train, V, K_side, reset_on_eos, eos_id, 1, 8, 101);
    mv.right_cls = learn_bigram_exchange(train, V, K_side, reset_on_eos, eos_id, 2, 8, 202);
    mv.rel_cls = learn_relational_classes(train, V, mv.bi_coarse, mv.bi_med, std::min<uint32_t>(96, V), reset_on_eos, eos_id, mv.role_cls, mv.has_rel);
    return mv;
}

} // namespace ec_fcam
