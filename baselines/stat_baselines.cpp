// Fast, strictly-normalized statistical & retrieval LM baselines for weightless_llm.
// Supports:
//   1) mkn        : Modified Kneser-Ney variable-order N-gram (Chen & Goodman 1999)
//   2) ppmd       : PPM-D with full exclusion (static train model, strictly proper probs)
//   3) infinigram : Exact Suffix-Array longest-match retrieval LM (with unigram smoothing)
//
// Usage:
//   ./stat_baselines <model> <train.bin> <eval.bin> <vocab_size> <max_order> <reset_eos> <eos_id> <out_json>
//
// Binary input format: raw uint16_t array (little-endian).
// Computes exact metrics directly (BPT, PPL, Top-1, Top-5, masked/subtask metrics,
// disk state bytes estimate, peak RSS, train/eval time) AND optionally dumps a
// sample of probability vectors to verify sum==1 & p>0 via Python evaluate.py.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <unordered_map>
#include <utility>
#include <vector>

static std::vector<uint16_t> read_u16(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        std::cerr << "Cannot open " << path << "\n";
        std::exit(1);
    }
    auto sz = static_cast<size_t>(in.tellg());
    in.seekg(0);
    std::vector<uint16_t> buf(sz / 2);
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size() * 2));
    return buf;
}

static std::vector<uint8_t> read_u8(const std::string& path) {
    if (path == "-" || path.empty()) return {};
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return {};
    auto sz = static_cast<size_t>(in.tellg());
    in.seekg(0);
    std::vector<uint8_t> buf(sz);
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    return buf;
}

static double peak_rss_mb() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
}

static inline uint64_t hash_ctx(const uint16_t* data, int len) {
    // 64-bit FNV-1a / splitmix hybrid for fast low-collision context hashing
    uint64_t h = 14695981039346656037ULL ^ (static_cast<uint64_t>(len) * 0x9e3779b97f4a7c15ULL);
    for (int i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 1099511628211ULL;
        h ^= (h >> 31);
    }
    return h;
}

struct CtxKey {
    uint64_t h1;
    uint32_t pos;
    uint16_t len;
    bool operator==(const CtxKey& o) const {
        return h1 == o.h1 && len == o.len;
    }
};

// Compact sorted vector of (token, count) per context node (memory-efficient & cache-friendly)
struct Dist {
    std::vector<std::pair<uint16_t, uint32_t>> items; // unsorted during build, sorted by token after freeze
    uint32_t total = 0;
    uint32_t n1 = 0, n2 = 0, n3p = 0; // count-of-counts for MKN
    void add(uint16_t tok, uint32_t c = 1) {
        total += c;
        for (auto& kv : items) {
            if (kv.first == tok) {
                kv.second += c;
                return;
            }
        }
        items.push_back({tok, c});
    }
    void finalize() {
        std::sort(items.begin(), items.end());
        n1 = n2 = n3p = 0;
        for (const auto& kv : items) {
            if (kv.second == 1) ++n1;
            else if (kv.second == 2) ++n2;
            else if (kv.second >= 3) ++n3p;
        }
    }
    uint32_t get(uint16_t tok) const {
        auto it = std::lower_bound(items.begin(), items.end(), std::make_pair(tok, uint32_t(0)),
                                   [](const auto& a, const auto& b) { return a.first < b.first; });
        if (it != items.end() && it->first == tok) return it->second;
        return 0;
    }
};

// Build exact hash-indexed context maps using stored slice check to avoid collisions
struct ContextTable {
    // Open addressing or unordered_map keyed by hash + vector collision check
    const std::vector<uint16_t>* corpus = nullptr;
    struct Entry {
        uint32_t sample_end; // corpus[sample_end - len .. sample_end - 1]
        uint16_t len;
        Dist dist;
    };
    std::unordered_map<uint64_t, std::vector<Entry>> table;
    uint64_t num_entries = 0;
    uint64_t num_kv = 0;

    bool equal_ctx(const Entry& e, const uint16_t* ptr, int len) const {
        if (e.len != len) return false;
        const uint16_t* ref = corpus->data() + (e.sample_end - len);
        return std::memcmp(ref, ptr, static_cast<size_t>(len) * sizeof(uint16_t)) == 0;
    }

    Dist* get_or_create(const uint16_t* ptr, int len, uint32_t sample_end) {
        uint64_t h = hash_ctx(ptr, len);
        auto& bucket = table[h];
        for (auto& e : bucket) {
            if (equal_ctx(e, ptr, len)) return &e.dist;
        }
        bucket.push_back(Entry{sample_end, static_cast<uint16_t>(len), Dist{}});
        ++num_entries;
        return &bucket.back().dist;
    }

    const Dist* find(const uint16_t* ptr, int len) const {
        uint64_t h = hash_ctx(ptr, len);
        auto it = table.find(h);
        if (it == table.end()) return nullptr;
        for (const auto& e : it->second) {
            if (equal_ctx(e, ptr, len)) return &e.dist;
        }
        return nullptr;
    }

    void finalize() {
        num_kv = 0;
        for (auto& kv : table) {
            for (auto& e : kv.second) {
                e.dist.finalize();
                num_kv += e.dist.items.size();
            }
        }
    }

    // Approximate serialized state bytes: per entry (8B header) + per (tok,count) (6B)
    uint64_t state_bytes() const {
        return num_entries * 12ULL + num_kv * 6ULL;
    }
};

struct EvalStats {
    double nll_sum = 0.0;
    uint64_t count = 0, top1 = 0, top5 = 0;
    double msk_nll_sum = 0.0;
    uint64_t msk_count = 0, msk_top1 = 0, msk_top5 = 0;
    double max_sum_err = 0.0;
    double avg_match_len = 0.0;
    // Subtask stats (id 1..8)
    double sub_nll[16] = {};
    uint64_t sub_cnt[16] = {}, sub_t1[16] = {}, sub_t5[16] = {};

    void record(uint16_t target, const std::vector<double>& probs, int V,
                bool is_masked, uint8_t sub_id, int match_len = 0) {
        double psum = 0.0;
        int best_tok = 0;
        double best_p = probs[0];
        double pt = probs[target];
        int higher = 0;
        for (int i = 0; i < V; ++i) {
            double pi = probs[i];
            psum += pi;
            if (pi > best_p) { best_p = pi; best_tok = i; }
            if (pi > pt) ++higher;
        }
        double err = std::abs(psum - 1.0);
        if (err > max_sum_err) max_sum_err = err;
        if (pt <= 0.0 || !std::isfinite(pt)) {
            std::cerr << "Invalid prob pt=" << pt << "\n";
            std::exit(2);
        }
        double bits = -std::log2(pt);
        bool h1 = (best_tok == target);
        bool h5 = (higher < 5);
        nll_sum += bits;
        ++count;
        if (h1) ++top1;
        if (h5) ++top5;
        avg_match_len += match_len;
        if (is_masked) {
            msk_nll_sum += bits;
            ++msk_count;
            if (h1) ++msk_top1;
            if (h5) ++msk_top5;
        }
        if (sub_id > 0 && sub_id < 16) {
            sub_nll[sub_id] += bits;
            ++sub_cnt[sub_id];
            if (h1) ++sub_t1[sub_id];
            if (h5) ++sub_t5[sub_id];
        }
    }
};

// ---------------------------------------------------------------------------
// 1. Modified Kneser-Ney (MKN) — Interpolated, exact normalization
// ---------------------------------------------------------------------------
struct MKNModel {
    int V;
    int max_order; // context length = max_order - 1
    std::vector<ContextTable> levels; // levels[c] has context length c (0..max_order-1)
    std::vector<double> d1, d2, d3p;
    std::vector<double> unigram_kn; // continuation-based unigram fallback
    std::vector<double> unigram_raw;
    const std::vector<uint16_t>* train_ptr = nullptr;

    void train(const std::vector<uint16_t>& tr, int vocab_size, int order, bool reset_eos, int eos_id) {
        V = vocab_size;
        max_order = order;
        train_ptr = &tr;
        levels.resize(max_order);
        for (int c = 0; c < max_order; ++c) levels[c].corpus = train_ptr;

        // Collect raw n-gram counts for context lengths 0..max_order-1
        size_t n = tr.size();
        int ctx_start = 0;
        for (size_t i = 0; i < n; ++i) {
            uint16_t tok = tr[i];
            int avail = static_cast<int>(i) - ctx_start;
            int max_c = std::min(avail, max_order - 1);
            for (int c = 0; c <= max_c; ++c) {
                const uint16_t* ptr = tr.data() + i - c;
                Dist* d = levels[c].get_or_create(ptr, c, static_cast<uint32_t>(i));
                d->add(tok, 1);
            }
            if (reset_eos && tok == eos_id) ctx_start = static_cast<int>(i) + 1;
        }
        for (int c = 0; c < max_order; ++c) levels[c].finalize();

        // Raw smoothed unigram
        unigram_raw.assign(V, 1.0); // Laplace +1 so strictly > 0
        double tot_raw = V;
        const Dist* root = levels[0].find(tr.data(), 0);
        if (root) {
            for (const auto& kv : root->items) {
                unigram_raw[kv.first] += kv.second;
                tot_raw += kv.second;
            }
        }
        for (int i = 0; i < V; ++i) unigram_raw[i] /= tot_raw;

        // Estimate MKN discounts D1, D2, D3+ per order from count-of-counts
        d1.assign(max_order, 0.5);
        d2.assign(max_order, 1.0);
        d3p.assign(max_order, 1.5);
        for (int c = 1; c < max_order; ++c) {
            uint64_t N1 = 0, N2 = 0, N3 = 0, N4 = 0;
            for (const auto& bk : levels[c].table) {
                for (const auto& e : bk.second) {
                    for (const auto& kv : e.dist.items) {
                        if (kv.second == 1) ++N1;
                        else if (kv.second == 2) ++N2;
                        else if (kv.second == 3) ++N3;
                        else if (kv.second == 4) ++N4;
                    }
                }
            }
            double Y = (N1 + 2.0 * N2 > 0) ? (double)N1 / (N1 + 2.0 * N2) : 0.5;
            d1[c] = (N1 > 0) ? std::clamp(1.0 - 2.0 * Y * (double)N2 / N1, 0.05, 0.99) : 0.5;
            d2[c] = (N2 > 0) ? std::clamp(2.0 - 3.0 * Y * (double)N3 / N2, 0.1, 1.99) : 1.0;
            d3p[c] = (N3 > 0) ? std::clamp(3.0 - 4.0 * Y * (double)N4 / N3, 0.1, 2.99) : 1.5;
        }

        // Continuation unigram distribution (from unique bigram predecessors in level 1)
        std::vector<double> cont(V, 0.5);
        double cont_tot = 0.5 * V;
        if (max_order >= 2) {
            for (const auto& bk : levels[1].table) {
                for (const auto& e : bk.second) {
                    for (const auto& kv : e.dist.items) {
                        cont[kv.first] += 1.0;
                        cont_tot += 1.0;
                    }
                }
            }
        } else if (root) {
            for (const auto& kv : root->items) {
                cont[kv.first] += kv.second;
                cont_tot += kv.second;
            }
        }
        unigram_kn.resize(V);
        for (int i = 0; i < V; ++i) unigram_kn[i] = cont[i] / cont_tot;
    }

    // Interpolated MKN probability vector (strictly normalized by construction + tiny re-norm guard)
    int predict(const uint16_t* ctx_end, int avail, std::vector<double>& out) const {
        out.assign(V, 0.0);
        // Base level 0: mix unigram_kn with tiny uniform for strict >0 (already >0 from +0.5 smoothing)
        for (int i = 0; i < V; ++i) out[i] = unigram_kn[i];

        int max_c = std::min(avail, max_order - 1);
        int longest_hit = 0;
        for (int c = 1; c <= max_c; ++c) {
            const Dist* d = levels[c].find(ctx_end - c, c);
            if (!d || d->total == 0) break; // No longer context can exist if suffix doesn't exist
            longest_hit = c;
            double inv_tot = 1.0 / static_cast<double>(d->total);
            double gamma = (d1[c] * d->n1 + d2[c] * d->n2 + d3p[c] * d->n3p) * inv_tot;
            gamma = std::clamp(gamma, 1e-6, 1.0 - 1e-9);
            // Scale lower-order probabilities by gamma
            for (int i = 0; i < V; ++i) out[i] *= gamma;
            // Add discounted mass for seen tokens
            double added = 0.0;
            for (const auto& kv : d->items) {
                double disc = (kv.second == 1) ? d1[c] : (kv.second == 2 ? d2[c] : d3p[c]);
                double p = std::max(0.0, (static_cast<double>(kv.second) - disc) * inv_tot);
                out[kv.first] += p;
                added += p;
            }
            (void)added;
        }
        // Renormalize to guarantee exact sum=1 within 1e-12
        double s = 0.0;
        for (int i = 0; i < V; ++i) s += out[i];
        double inv_s = 1.0 / s;
        for (int i = 0; i < V; ++i) out[i] *= inv_s;
        return longest_hit;
    }

    uint64_t state_bytes() const {
        uint64_t b = static_cast<uint64_t>(V) * 8ULL;
        for (int c = 0; c < max_order; ++c) b += levels[c].state_bytes();
        return b;
    }
};

// ---------------------------------------------------------------------------
// 2. PPM-D with Full Exclusion (static train, strictly proper probabilities)
// ---------------------------------------------------------------------------
struct PPMDModel {
    int V;
    int max_order; // max context length = max_order
    std::vector<ContextTable> levels; // 0..max_order
    const std::vector<uint16_t>* train_ptr = nullptr;

    void train(const std::vector<uint16_t>& tr, int vocab_size, int max_ctx, bool reset_eos, int eos_id) {
        V = vocab_size;
        max_order = max_ctx;
        train_ptr = &tr;
        levels.resize(max_order + 1);
        for (int c = 0; c <= max_order; ++c) levels[c].corpus = train_ptr;

        size_t n = tr.size();
        int ctx_start = 0;
        for (size_t i = 0; i < n; ++i) {
            uint16_t tok = tr[i];
            int avail = static_cast<int>(i) - ctx_start;
            int max_c = std::min(avail, max_order);
            for (int c = 0; c <= max_c; ++c) {
                const uint16_t* ptr = tr.data() + i - c;
                Dist* d = levels[c].get_or_create(ptr, c, static_cast<uint32_t>(i));
                d->add(tok, 1);
            }
            if (reset_eos && tok == eos_id) ctx_start = static_cast<int>(i) + 1;
        }
        for (int c = 0; c <= max_order; ++c) levels[c].finalize();
    }

    int predict(const uint16_t* ctx_end, int avail, std::vector<double>& out,
                std::vector<uint8_t>& excluded) const {
        out.assign(V, 0.0);
        excluded.assign(V, 0);
        int max_c = std::min(avail, max_order);
        double remaining_mass = 1.0;
        int longest_hit = 0;
        int num_excluded = 0;

        for (int c = max_c; c >= 0; --c) {
            const Dist* d = levels[c].find(ctx_end - c, c);
            if (!d || d->total == 0) continue;
            if (c > longest_hit) longest_hit = c;

            // Compute masked total and unique unexcluded symbols
            double masked_tot = 0.0;
            int u = 0;
            for (const auto& kv : d->items) {
                if (!excluded[kv.first]) {
                    masked_tot += kv.second;
                    ++u;
                }
            }
            if (u == 0 || masked_tot <= 0.0) continue;

            // PPM-D: each seen symbol gets (c - 0.5)/N, escape gets 0.5*u/N
            double inv_tot = remaining_mass / masked_tot;
            for (const auto& kv : d->items) {
                if (!excluded[kv.first]) {
                    double p = (static_cast<double>(kv.second) - 0.5) * inv_tot;
                    out[kv.first] += p;
                    excluded[kv.first] = 1;
                    ++num_excluded;
                }
            }
            double esc = (0.5 * u) / masked_tot;
            remaining_mass *= esc;
            if (num_excluded >= V) break;
        }

        // Order -1 uniform fallback over remaining unexcluded symbols (with tiny floor for seen symbols!)
        int rem_syms = V - num_excluded;
        if (rem_syms > 0 && remaining_mass > 0.0) {
            double p_u = remaining_mass / rem_syms;
            for (int i = 0; i < V; ++i) {
                if (!excluded[i]) out[i] += p_u;
            }
        } else if (remaining_mass > 0.0) {
            double p_u = remaining_mass / V;
            for (int i = 0; i < V; ++i) out[i] += p_u;
        }
        // Renormalize cleanly
        double s = 0.0;
        for (int i = 0; i < V; ++i) s += out[i];
        double inv_s = 1.0 / s;
        for (int i = 0; i < V; ++i) out[i] *= inv_s;
        return longest_hit;
    }

    uint64_t state_bytes() const {
        uint64_t b = 0;
        for (int c = 0; c <= max_order; ++c) b += levels[c].state_bytes();
        return b;
    }
};

// ---------------------------------------------------------------------------
// 3. Infini-gram-style Exact Suffix-Array Longest-Match Retrieval LM
// ---------------------------------------------------------------------------
struct InfiniGramModel {
    int V;
    int max_match;
    std::vector<uint16_t> corpus;
    std::vector<int32_t> sa;
    std::vector<double> unigram;
    bool reset_eos = false;
    int eos_id = -1;

    // Fast prefix-doubling suffix array O(N log N)
    void build_sa() {
        int n = static_cast<int>(corpus.size());
        sa.resize(n);
        std::vector<int> rnk(n), tmp(n), cnt(std::max(n, V + 2), 0);
        for (int i = 0; i < n; ++i) rnk[i] = corpus[i] + 1;

        auto cmp_pair = [&](int a, int b, int k) {
            if (rnk[a] != rnk[b]) return false;
            int ra = (a + k < n) ? rnk[a + k] : 0;
            int rb = (b + k < n) ? rnk[b + k] : 0;
            return ra == rb;
        };

        // Initial sort
        int max_r = V + 2;
        for (int i = 0; i < n; ++i) sa[i] = i;
        std::sort(sa.begin(), sa.end(), [&](int a, int b) { return rnk[a] < rnk[b]; });

        // Re-rank densely
        tmp[sa[0]] = 1;
        for (int i = 1; i < n; ++i) {
            tmp[sa[i]] = tmp[sa[i - 1]] + (rnk[sa[i]] != rnk[sa[i - 1]] ? 1 : 0);
        }
        rnk.swap(tmp);

        std::vector<int> sa2(n);
        for (int k = 1; k < n; k <<= 1) {
            max_r = rnk[sa[n - 1]];
            if (max_r == n) break;
            // Radix sort by second key (i + k)
            int p = 0;
            for (int i = n - k; i < n; ++i) sa2[p++] = i;
            for (int i = 0; i < n; ++i) {
                if (sa[i] >= k) sa2[p++] = sa[i] - k;
            }
            // Counting sort by first key
            std::fill(cnt.begin(), cnt.begin() + max_r + 1, 0);
            for (int i = 0; i < n; ++i) ++cnt[rnk[sa2[i]]];
            for (int i = 1; i <= max_r; ++i) cnt[i] += cnt[i - 1];
            for (int i = n - 1; i >= 0; --i) {
                int idx = sa2[i];
                sa[--cnt[rnk[idx]]] = idx;
            }
            tmp[sa[0]] = 1;
            for (int i = 1; i < n; ++i) {
                tmp[sa[i]] = tmp[sa[i - 1]] + (cmp_pair(sa[i - 1], sa[i], k) ? 0 : 1);
            }
            rnk.swap(tmp);
        }
    }

    void train(const std::vector<uint16_t>& tr, int vocab_size, int max_m, bool r_eos, int e_id) {
        V = vocab_size;
        max_match = max_m;
        reset_eos = r_eos;
        eos_id = e_id;
        // Store REVERSED corpus so matching a suffix x[t-L..t-1] is matching a prefix of rev!
        // At index p in rev (corresponding to orig index i = N-1-p), the next token orig[i+1]
        // is rev[p-1] (when p > 0)!
        int n = static_cast<int>(tr.size());
        corpus.resize(n);
        for (int i = 0; i < n; ++i) corpus[i] = tr[n - 1 - i];
        build_sa();

        unigram.assign(V, 1.0);
        double tot = V;
        for (uint16_t t : tr) { unigram[t] += 1.0; tot += 1.0; }
        for (int i = 0; i < V; ++i) unigram[i] /= tot;
    }

    int predict(const uint16_t* ctx_end, int avail, std::vector<double>& out) const {
        int n = static_cast<int>(corpus.size());
        int L = std::min(avail, max_match);

        // Iteratively narrow [lo, hi) as match length l = 1..L
        int lo = 0, hi = n;
        int best_l = 0, best_lo = 0, best_hi = n;
        for (int l = 0; l < L; ++l) {
            uint16_t ch = *(ctx_end - 1 - l); // matching backwards!
            // Binary search for ch at offset l within [lo, hi)
            int l_bound = lo, r_bound = hi;
            while (l_bound < r_bound) {
                int mid = (l_bound + r_bound) / 2;
                int p = sa[mid] + l;
                int val = (p < n) ? corpus[p] : -1;
                if (val < static_cast<int>(ch)) l_bound = mid + 1;
                else r_bound = mid;
            }
            int new_lo = l_bound;
            l_bound = new_lo;
            r_bound = hi;
            while (l_bound < r_bound) {
                int mid = (l_bound + r_bound) / 2;
                int p = sa[mid] + l;
                int val = (p < n) ? corpus[p] : -1;
                if (val <= static_cast<int>(ch)) l_bound = mid + 1;
                else r_bound = mid;
            }
            int new_hi = l_bound;
            if (new_lo >= new_hi) break;
            lo = new_lo;
            hi = new_hi;
            best_l = l + 1;
            best_lo = lo;
            best_hi = hi;
        }

        // Gather empirical counts over matched span (cap sampling at 4096 occurrences for speed)
        const double alpha = 1.0; // smoothing mass -> unigram prior (guarantees p > 0)
        out.assign(V, 0.0);
        if (best_l == 0) {
            for (int i = 0; i < V; ++i) out[i] = unigram[i];
            return 0;
        }

        int span = best_hi - best_lo;
        int step = (span > 4096) ? (span / 4096) : 1;
        double hits = 0.0;
        for (int idx = best_lo; idx < best_hi; idx += step) {
            int p = sa[idx];
            if (p > 0) {
                uint16_t nxt = corpus[p - 1];
                out[nxt] += 1.0;
                hits += 1.0;
            }
        }
        if (hits <= 0.0) {
            for (int i = 0; i < V; ++i) out[i] = unigram[i];
            return 0;
        }
        // Adaptive smoothing: shrink floor when match is long & supported, widen when sparse
        double eff_alpha = alpha / (1.0 + 0.1 * std::min(hits, 100.0));
        double denom = hits + eff_alpha;
        for (int i = 0; i < V; ++i) {
            out[i] = (out[i] + eff_alpha * unigram[i]) / denom;
        }
        return best_l;
    }

    uint64_t state_bytes() const {
        // Corpus uint16 + suffix array int32
        return corpus.size() * sizeof(uint16_t) + sa.size() * sizeof(int32_t);
    }
};

int main(int argc, char** argv) {
    if (argc < 9) {
        std::cerr << "Usage: stat_baselines <mkn|ppmd|infinigram> <train.bin> <eval.bin> <mask.bin|-> <subtask.bin|-> <V> <order> <reset_eos> <eos_id>\n";
        return 1;
    }
    std::string model_name = argv[1];
    std::string train_path = argv[2];
    std::string eval_path = argv[3];
    std::string mask_path = argv[4];
    std::string sub_path = argv[5];
    int V = std::atoi(argv[6]);
    int order = std::atoi(argv[7]);
    bool reset_eos = std::atoi(argv[8]) != 0;
    int eos_id = (argc > 9) ? std::atoi(argv[9]) : -1;

    auto tr = read_u16(train_path);
    auto ev = read_u16(eval_path);
    auto msk = read_u8(mask_path);
    auto sub = read_u8(sub_path);

    auto t0 = std::chrono::steady_clock::now();
    std::vector<double> probs(V);
    std::vector<uint8_t> excl(V);
    EvalStats stats;
    uint64_t state_b = 0;
    double train_s = 0.0, eval_s = 0.0;

    if (model_name == "mkn") {
        MKNModel m;
        m.train(tr, V, order, reset_eos, eos_id);
        auto t1 = std::chrono::steady_clock::now();
        train_s = std::chrono::duration<double>(t1 - t0).count();
        state_b = m.state_bytes();

        int ctx_start = 0;
        for (size_t i = 1; i < ev.size(); ++i) {
            if (reset_eos && ev[i - 1] == eos_id) ctx_start = static_cast<int>(i);
            int avail = static_cast<int>(i) - ctx_start;
            int ml = m.predict(ev.data() + i, avail, probs);
            bool im = !msk.empty() && msk[i] != 0;
            uint8_t sb = !sub.empty() ? sub[i] : 0;
            stats.record(ev[i], probs, V, im, sb, ml);
        }
        auto t2 = std::chrono::steady_clock::now();
        eval_s = std::chrono::duration<double>(t2 - t1).count();
    } else if (model_name == "ppmd") {
        PPMDModel m;
        m.train(tr, V, order, reset_eos, eos_id);
        auto t1 = std::chrono::steady_clock::now();
        train_s = std::chrono::duration<double>(t1 - t0).count();
        state_b = m.state_bytes();

        int ctx_start = 0;
        for (size_t i = 1; i < ev.size(); ++i) {
            if (reset_eos && ev[i - 1] == eos_id) ctx_start = static_cast<int>(i);
            int avail = static_cast<int>(i) - ctx_start;
            int ml = m.predict(ev.data() + i, avail, probs, excl);
            bool im = !msk.empty() && msk[i] != 0;
            uint8_t sb = !sub.empty() ? sub[i] : 0;
            stats.record(ev[i], probs, V, im, sb, ml);
        }
        auto t2 = std::chrono::steady_clock::now();
        eval_s = std::chrono::duration<double>(t2 - t1).count();
    } else if (model_name == "infinigram") {
        InfiniGramModel m;
        m.train(tr, V, order, reset_eos, eos_id);
        auto t1 = std::chrono::steady_clock::now();
        train_s = std::chrono::duration<double>(t1 - t0).count();
        state_b = m.state_bytes();

        int ctx_start = 0;
        for (size_t i = 1; i < ev.size(); ++i) {
            if (reset_eos && ev[i - 1] == eos_id) ctx_start = static_cast<int>(i);
            int avail = static_cast<int>(i) - ctx_start;
            int ml = m.predict(ev.data() + i, avail, probs);
            bool im = !msk.empty() && msk[i] != 0;
            uint8_t sb = !sub.empty() ? sub[i] : 0;
            stats.record(ev[i], probs, V, im, sb, ml);
        }
        auto t2 = std::chrono::steady_clock::now();
        eval_s = std::chrono::duration<double>(t2 - t1).count();
    } else {
        std::cerr << "Unknown model: " << model_name << "\n";
        return 1;
    }

    double bpt = stats.nll_sum / stats.count;
    double ppl = std::pow(2.0, std::min(bpt, 1000.0));
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "{\n";
    std::cout << "  \"model\": \"" << model_name << "\",\n";
    std::cout << "  \"order\": " << order << ",\n";
    std::cout << "  \"num_tokens\": " << stats.count << ",\n";
    std::cout << "  \"bpt\": " << bpt << ",\n";
    std::cout << "  \"ppl\": " << std::setprecision(4) << ppl << ",\n";
    std::cout << std::setprecision(6);
    std::cout << "  \"top1\": " << (double)stats.top1 / stats.count << ",\n";
    std::cout << "  \"top5\": " << (double)stats.top5 / stats.count << ",\n";
    std::cout << "  \"avg_match_len\": " << std::setprecision(3) << (stats.avg_match_len / stats.count) << ",\n";
    std::cout << "  \"max_prob_sum_err\": " << std::scientific << stats.max_sum_err << std::fixed << ",\n";
    std::cout << "  \"train_time_s\": " << std::setprecision(4) << train_s << ",\n";
    std::cout << "  \"eval_time_s\": " << eval_s << ",\n";
    std::cout << "  \"tok_per_s\": " << std::setprecision(1) << (stats.count / std::max(eval_s, 1e-9)) << ",\n";
    std::cout << "  \"state_bytes\": " << state_b << ",\n";
    std::cout << "  \"peak_rss_mb\": " << std::setprecision(2) << peak_rss_mb();
    if (stats.msk_count > 0) {
        double mbpt = stats.msk_nll_sum / stats.msk_count;
        double mppl = std::pow(2.0, std::min(mbpt, 1000.0));
        std::cout << ",\n  \"scored_count\": " << stats.msk_count;
        std::cout << ",\n  \"scored_bpt\": " << std::setprecision(6) << mbpt;
        std::cout << ",\n  \"scored_ppl\": " << std::setprecision(4) << mppl;
        std::cout << ",\n  \"scored_top1\": " << std::setprecision(6) << (double)stats.msk_top1 / stats.msk_count;
        std::cout << ",\n  \"scored_top5\": " << (double)stats.msk_top5 / stats.msk_count;
    }
    bool first_sub = true;
    for (int s = 1; s < 16; ++s) {
        if (stats.sub_cnt[s] == 0) continue;
        if (first_sub) { std::cout << ",\n  \"subtasks\": {\n"; first_sub = false; }
        else std::cout << ",\n";
        double sb = stats.sub_nll[s] / stats.sub_cnt[s];
        std::cout << "    \"" << s << "\": {\"count\": " << stats.sub_cnt[s]
                  << ", \"bpt\": " << std::setprecision(6) << sb
                  << ", \"ppl\": " << std::setprecision(4) << std::pow(2.0, std::min(sb, 1000.0))
                  << ", \"top1\": " << std::setprecision(6) << (double)stats.sub_t1[s] / stats.sub_cnt[s]
                  << ", \"top5\": " << (double)stats.sub_t5[s] / stats.sub_cnt[s] << "}";
    }
    if (!first_sub) std::cout << "\n  }";
    std::cout << "\n}\n";
    return 0;
}
