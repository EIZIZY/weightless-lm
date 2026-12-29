#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <sys/resource.h>
#include <utility>
#include <vector>

namespace ec_fcam {

// ---------------------------------------------------------------------------
// File I/O & system helpers
// ---------------------------------------------------------------------------

inline std::vector<uint16_t> read_u16(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        std::cerr << "ERROR: cannot open " << path << "\n";
        std::exit(1);
    }
    size_t sz = static_cast<size_t>(in.tellg());
    in.seekg(0);
    std::vector<uint16_t> buf(sz / 2);
    if (!buf.empty()) {
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size() * 2));
    }
    return buf;
}

inline std::vector<uint8_t> read_u8(const std::string& path) {
    if (path.empty() || path == "-") return {};
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return {};
    size_t sz = static_cast<size_t>(in.tellg());
    in.seekg(0);
    std::vector<uint8_t> buf(sz);
    if (sz > 0) {
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    }
    return buf;
}

inline double peak_rss_mb() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
}

// ---------------------------------------------------------------------------
// Fast 64-bit hashing (splitmix64 / FNV-1a hybrid)
// ---------------------------------------------------------------------------

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t hash_seq(const uint16_t* data, int len, uint64_t salt = 0) {
    uint64_t h = 0xcbf29ce484222325ULL ^ splitmix64(static_cast<uint64_t>(len) ^ (salt * 0x9e3779b97f4a7c15ULL));
    for (int i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h *= 0x100000001b3ULL;
    }
    return splitmix64(h);
}

inline uint64_t hash_u32_pair(uint32_t a, uint32_t b, uint64_t salt = 0) {
    return splitmix64((static_cast<uint64_t>(a) << 32) ^ static_cast<uint64_t>(b) ^ (salt * 0xbf58476d1ce4e5b9ULL));
}

inline uint64_t hash_u64_mix(uint64_t a, uint64_t b) {
    return splitmix64(a ^ splitmix64(b));
}

// ---------------------------------------------------------------------------
// Integer serialization helpers (ZERO floats allowed in saved model state!)
// ---------------------------------------------------------------------------

struct BinWriter {
    std::vector<uint8_t> buf;
    void u8(uint8_t v) { buf.push_back(v); }
    void u16(uint16_t v) {
        buf.push_back(uint8_t(v & 0xff));
        buf.push_back(uint8_t((v >> 8) & 0xff));
    }
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) buf.push_back(uint8_t((v >> (8 * i)) & 0xff));
    }
    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) buf.push_back(uint8_t((v >> (8 * i)) & 0xff));
    }
    template <typename T>
    void vec_raw(const std::vector<T>& v) {
        static_assert(std::is_integral_v<T>, "ZERO FLOATS: only integral types may be serialized!");
        u32(static_cast<uint32_t>(v.size()));
        if (!v.empty()) {
            const auto* p = reinterpret_cast<const uint8_t*>(v.data());
            buf.insert(buf.end(), p, p + v.size() * sizeof(T));
        }
    }
    bool save(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out) return false;
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        return out.good();
    }
};

struct BinReader {
    std::vector<uint8_t> buf;
    size_t pos = 0;
    bool load(const std::string& path) {
        buf = read_u8(path);
        pos = 0;
        return !buf.empty();
    }
    void need(size_t n) const {
        if (pos + n > buf.size()) {
            std::cerr << "ERROR: truncated model file at " << pos << "/" << buf.size() << "\n";
            std::exit(1);
        }
    }
    uint8_t u8() { need(1); return buf[pos++]; }
    uint16_t u16() { need(2); uint16_t v = uint16_t(buf[pos]) | (uint16_t(buf[pos + 1]) << 8); pos += 2; return v; }
    uint32_t u32() {
        need(4);
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= uint32_t(buf[pos + i]) << (8 * i);
        pos += 4;
        return v;
    }
    int32_t i32() { return static_cast<int32_t>(u32()); }
    uint64_t u64() {
        need(8);
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= uint64_t(buf[pos + i]) << (8 * i);
        pos += 8;
        return v;
    }
    template <typename T>
    void vec_raw(std::vector<T>& v) {
        static_assert(std::is_integral_v<T>, "ZERO FLOATS: only integral types may be deserialized!");
        uint32_t n = u32();
        v.resize(n);
        if (n > 0) {
            size_t nb = size_t(n) * sizeof(T);
            need(nb);
            std::memcpy(v.data(), buf.data() + pos, nb);
            pos += nb;
        }
    }
};

// ---------------------------------------------------------------------------
// Fixed-point integer log2 / exp2 lookup helpers (for zero-float inference)
// ---------------------------------------------------------------------------

struct FixedMath {
    // Q16 log2(x) for integer x in [1..4096], plus scaling for larger x via CLZ.
    // Returns log2(x) * 256 (Q8 bits) as int32_t.
    std::array<int32_t, 4097> log2_q8{};
    std::array<uint32_t, 4097> exp2_q16{}; // exp2(-i / 256.0) * 65536 for i in [0..4096]

    FixedMath() {
        log2_q8[0] = 0;
        for (int i = 1; i <= 4096; ++i) {
            log2_q8[i] = static_cast<int32_t>(std::llround(std::log2(static_cast<double>(i)) * 256.0));
        }
        for (int i = 0; i <= 4096; ++i) {
            double v = std::pow(2.0, -static_cast<double>(i) / 256.0) * 65536.0;
            exp2_q16[i] = static_cast<uint32_t>(std::max<long long>(1LL, std::min<long long>(65536LL, std::llround(v))));
        }
    }

    int32_t ilog2_q8(uint64_t x) const {
        if (x == 0) return 0;
        if (x <= 4096) return log2_q8[x];
        int lz = __builtin_clzll(x);
        int msb = 63 - lz;
        int shift = msb - 11; // keep top 12 bits in [2048..4095]
        uint64_t m = x >> shift;
        return log2_q8[m] + (shift << 8);
    }

    uint32_t iexp2_neg_q16(int32_t neg_bits_q8) const {
        if (neg_bits_q8 <= 0) return 65536u;
        if (neg_bits_q8 >= 4096) return 1u;
        return exp2_q16[neg_bits_q8];
    }
};

// ---------------------------------------------------------------------------
// Compact CSR Integer Count Table (ZERO floats, ultra-compact on disk)
// Supports building with exact counts and freezing to flat open-addressed
// hash table + quantized uint16/uint8 (tok, cnt) entries.
// ---------------------------------------------------------------------------

struct CompactDistView {
    const uint16_t* toks = nullptr; // or nullptr when byte_tok is true
    const uint8_t* btoks = nullptr;
    const uint16_t* cnts = nullptr;
    const uint8_t* bcnts = nullptr;
    uint32_t total = 0;
    uint16_t len = 0;
    uint16_t n1 = 0;
    uint16_t n2 = 0;
    bool byte_tok = false;
    bool byte_cnt = false;

    uint16_t tok_at(int i) const { return byte_tok ? static_cast<uint16_t>(btoks[i]) : toks[i]; }
    uint32_t cnt_at(int i) const { return byte_cnt ? static_cast<uint32_t>(bcnts[i]) : static_cast<uint32_t>(cnts[i]); }
};

class CompactCountTable {
public:
    // Build-time temporary storage
    struct BuildNode {
        uint64_t key = 0;
        std::vector<std::pair<uint16_t, uint32_t>> items;
        uint32_t total = 0;
        void add(uint16_t tok, uint32_t c = 1) {
            total += c;
            for (auto& kv : items) {
                if (kv.first == tok) {
                    kv.second += c;
                    return;
                }
            }
            items.emplace_back(tok, c);
        }
    };

    // Frozen compact representation (100% integral arrays!)
    bool byte_tok = false;
    bool byte_cnt = false;
    uint32_t num_nodes = 0;
    uint32_t table_mask = 0; // power of 2 - 1

    std::vector<uint64_t> ht_keys;
    std::vector<uint32_t> ht_vals; // node index + 1 (0 = empty)

    std::vector<uint32_t> node_off;   // size = num_nodes + 1
    std::vector<uint32_t> node_total; // size = num_nodes
    std::vector<uint16_t> node_n1;    // count of singletons (for MKN/PPM-D!)
    std::vector<uint16_t> node_n2;    // count of doubletons

    std::vector<uint16_t> entries_tok16;
    std::vector<uint8_t> entries_tok8;
    std::vector<uint16_t> entries_cnt16;
    std::vector<uint8_t> entries_cnt8;

    // Build helpers
    std::vector<BuildNode> build_nodes;
    std::vector<uint64_t> build_ht_keys;
    std::vector<uint32_t> build_ht_vals;
    uint32_t build_mask = 0;

    void init_build(size_t reserve_nodes = 1024) {
        clear();
        size_t cap = 16;
        while (cap < reserve_nodes * 2) cap <<= 1;
        build_ht_keys.assign(cap, 0);
        build_ht_vals.assign(cap, 0);
        build_mask = static_cast<uint32_t>(cap - 1);
        build_nodes.reserve(reserve_nodes);
    }

    void rehash_build() {
        size_t cap = build_ht_keys.size() * 2;
        build_ht_keys.assign(cap, 0);
        build_ht_vals.assign(cap, 0);
        build_mask = static_cast<uint32_t>(cap - 1);
        for (uint32_t i = 0; i < build_nodes.size(); ++i) {
            uint64_t k = build_nodes[i].key;
            uint32_t idx = static_cast<uint32_t>(k) & build_mask;
            while (build_ht_vals[idx] != 0) idx = (idx + 1) & build_mask;
            build_ht_keys[idx] = k;
            build_ht_vals[idx] = i + 1;
        }
    }

    void add(uint64_t key, uint16_t tok, uint32_t c = 1) {
        if ((build_nodes.size() + 1) * 10 >= build_ht_keys.size() * 7) {
            rehash_build();
        }
        uint32_t idx = static_cast<uint32_t>(key) & build_mask;
        while (true) {
            uint32_t v = build_ht_vals[idx];
            if (v == 0) {
                uint32_t ni = static_cast<uint32_t>(build_nodes.size());
                build_nodes.push_back(BuildNode{key, {}, 0});
                build_nodes.back().add(tok, c);
                build_ht_keys[idx] = key;
                build_ht_vals[idx] = ni + 1;
                return;
            }
            if (build_ht_keys[idx] == key) {
                build_nodes[v - 1].add(tok, c);
                return;
            }
            idx = (idx + 1) & build_mask;
        }
    }

    void finalize(uint32_t vocab_size, uint32_t min_node_total = 1, bool use_byte_cnt_cap = false) {
        byte_tok = (vocab_size <= 256);
        byte_cnt = use_byte_cnt_cap;

        // Filter nodes by min_node_total
        std::vector<uint32_t> kept;
        kept.reserve(build_nodes.size());
        size_t total_items = 0;
        for (uint32_t i = 0; i < build_nodes.size(); ++i) {
            if (build_nodes[i].total >= min_node_total && !build_nodes[i].items.empty()) {
                kept.push_back(i);
                total_items += build_nodes[i].items.size();
            }
        }
        num_nodes = static_cast<uint32_t>(kept.size());
        size_t cap = 16;
        while (cap * 7 < size_t(num_nodes) * 10 + 16) cap <<= 1;
        table_mask = static_cast<uint32_t>(cap - 1);
        ht_keys.assign(cap, 0);
        ht_vals.assign(cap, 0);

        node_off.resize(num_nodes + 1);
        node_total.resize(num_nodes);
        node_n1.resize(num_nodes);
        node_n2.resize(num_nodes);

        if (byte_tok) entries_tok8.reserve(total_items);
        else entries_tok16.reserve(total_items);
        if (byte_cnt) entries_cnt8.reserve(total_items);
        else entries_cnt16.reserve(total_items);

        uint32_t off = 0;
        uint32_t max_c = byte_cnt ? 255u : 65535u;
        for (uint32_t ni = 0; ni < num_nodes; ++ni) {
            auto& bn = build_nodes[kept[ni]];
            std::sort(bn.items.begin(), bn.items.end());
            // Rescale counts by integer halving only if max count exceeds storage width
            uint32_t mx = 0;
            for (const auto& kv : bn.items) mx = std::max(mx, kv.second);
            uint32_t shift = 0;
            while ((mx >> shift) > max_c) ++shift;

            node_off[ni] = off;
            uint32_t tot = 0;
            uint16_t n1 = 0, n2 = 0;
            for (const auto& kv : bn.items) {
                uint32_t c = kv.second >> shift;
                if (c == 0) c = 1; // keep observed symbol alive with min count 1
                tot += c;
                if (c == 1) ++n1;
                else if (c == 2) ++n2;
                if (byte_tok) entries_tok8.push_back(static_cast<uint8_t>(kv.first));
                else entries_tok16.push_back(kv.first);
                if (byte_cnt) entries_cnt8.push_back(static_cast<uint8_t>(c));
                else entries_cnt16.push_back(static_cast<uint16_t>(c));
                ++off;
            }
            node_total[ni] = tot;
            node_n1[ni] = n1;
            node_n2[ni] = n2;

            uint32_t idx = static_cast<uint32_t>(bn.key) & table_mask;
            while (ht_vals[idx] != 0) idx = (idx + 1) & table_mask;
            ht_keys[idx] = bn.key;
            ht_vals[idx] = ni + 1;
        }
        node_off[num_nodes] = off;

        // Release build buffers immediately
        std::vector<BuildNode>().swap(build_nodes);
        std::vector<uint64_t>().swap(build_ht_keys);
        std::vector<uint32_t>().swap(build_ht_vals);
    }


    // Online/Finalize MDL Gain-Per-Byte Eviction (strictly caps disk/RAM bytes!)
    // Ranks every context node by (MDL bits saved over unigram backoff) / (exact serialized byte cost).
    // Uses pure integer Q8 log2 lookup (zero floats serialized; ZERO raw min_ctx guesswork!).
    size_t finalize_mdl_cap(
        uint32_t vocab_size,
        uint32_t min_node_total,
        bool use_byte_cnt_cap,
        size_t max_table_bytes,
        const std::vector<uint32_t>& uni_cnt,
        uint64_t uni_tot,
        const FixedMath& fm,
        uint64_t* evicted_out = nullptr
    ) {
        byte_tok = (vocab_size <= 256);
        byte_cnt = use_byte_cnt_cap;
        const size_t item_sz = (byte_tok ? 1 : 2) + (byte_cnt ? 1 : 2);
        const int32_t log_ut = fm.ilog2_q8(uni_tot + vocab_size);

        struct ScoredNode { uint32_t idx; int64_t score_q16; uint32_t nbytes; };
        std::vector<ScoredNode> cands;
        cands.reserve(build_nodes.size());
        uint64_t ev_cnt = 0;

        for (uint32_t i = 0; i < build_nodes.size(); ++i) {
            const auto& bn = build_nodes[i];
            if (bn.total < min_node_total || bn.items.empty()) { ev_cnt++; continue; }
            uint32_t nb = uint32_t(20 + bn.items.size() * item_sz);
            // Exact integer Q8 bits saved vs unigram prior:
            //   gain_q8 = sum_k c_k * [ (log2(T_uni+V) - log2(u_k+1)) - (log2(T+L) - log2(c_k+1)) ]
            int32_t log_t = fm.ilog2_q8(uint64_t(bn.total) + bn.items.size());
            int64_t gain_q8 = 0;
            for (const auto& kv : bn.items) {
                uint32_t uk = (kv.first < uni_cnt.size()) ? uni_cnt[kv.first] : 0;
                int32_t l_uni = log_ut - fm.ilog2_q8(uint64_t(uk) + 1);
                int32_t l_nod = log_t - fm.ilog2_q8(uint64_t(kv.second) + 1);
                gain_q8 += int64_t(kv.second) * int64_t(l_uni - l_nod);
            }
            // Subtract tiny fixed parameter overhead penalty (4 bits per distinct entry)
            gain_q8 -= int64_t(bn.items.size()) * 1024;
            // Keep all nodes ranked strictly by MDL gain-per-byte; only evict once max_table_bytes is exceeded!
            if (bn.total == 0) { ev_cnt++; continue; }
            int64_t gpb_q16 = (gain_q8 << 8) / int64_t(nb);
            cands.push_back({i, gpb_q16, nb});
        }

        if (max_table_bytes > 0) {
            std::sort(cands.begin(), cands.end(), [](const ScoredNode& a, const ScoredNode& b) {
                return a.score_q16 > b.score_q16;
            });
            size_t used = 10;
            size_t keep_n = 0;
            for (; keep_n < cands.size(); ++keep_n) {
                if (used + cands[keep_n].nbytes > max_table_bytes && keep_n > 0) break;
                used += cands[keep_n].nbytes;
            }
            ev_cnt += (cands.size() - keep_n);
            cands.resize(keep_n);
        }
        if (evicted_out) *evicted_out += ev_cnt;

        // Materialize kept nodes
        num_nodes = static_cast<uint32_t>(cands.size());
        size_t total_items = 0;
        for (const auto& sn : cands) total_items += build_nodes[sn.idx].items.size();

        size_t cap = 16;
        while (cap * 7 < size_t(num_nodes) * 10 + 16) cap <<= 1;
        table_mask = static_cast<uint32_t>(cap - 1);
        ht_keys.assign(cap, 0);
        ht_vals.assign(cap, 0);
        node_off.resize(num_nodes + 1);
        node_total.resize(num_nodes);
        node_n1.resize(num_nodes);
        node_n2.resize(num_nodes);
        if (byte_tok) entries_tok8.reserve(total_items);
        else entries_tok16.reserve(total_items);
        if (byte_cnt) entries_cnt8.reserve(total_items);
        else entries_cnt16.reserve(total_items);

        uint32_t off = 0;
        uint32_t max_c = byte_cnt ? 255u : 65535u;
        for (uint32_t ni = 0; ni < num_nodes; ++ni) {
            auto& bn = build_nodes[cands[ni].idx];
            std::sort(bn.items.begin(), bn.items.end());
            uint32_t mx = 0;
            for (const auto& kv : bn.items) mx = std::max(mx, kv.second);
            uint32_t shift = 0;
            while ((mx >> shift) > max_c) ++shift;
            node_off[ni] = off;
            uint32_t tot = 0; uint16_t n1 = 0, n2 = 0;
            for (const auto& kv : bn.items) {
                uint32_t c = kv.second >> shift;
                if (c == 0) c = 1;
                tot += c;
                if (c == 1) ++n1; else if (c == 2) ++n2;
                if (byte_tok) entries_tok8.push_back(static_cast<uint8_t>(kv.first));
                else entries_tok16.push_back(kv.first);
                if (byte_cnt) entries_cnt8.push_back(static_cast<uint8_t>(c));
                else entries_cnt16.push_back(static_cast<uint16_t>(c));
                ++off;
            }
            node_total[ni] = tot; node_n1[ni] = n1; node_n2[ni] = n2;
            uint32_t idx = static_cast<uint32_t>(bn.key) & table_mask;
            while (ht_vals[idx] != 0) idx = (idx + 1) & table_mask;
            ht_keys[idx] = bn.key;
            ht_vals[idx] = ni + 1;
        }
        node_off[num_nodes] = off;
        size_t final_b = disk_bytes();
        std::vector<BuildNode>().swap(build_nodes);
        std::vector<uint64_t>().swap(build_ht_keys);
        std::vector<uint32_t>().swap(build_ht_vals);
        return final_b;
    }

    // Online streaming eviction while building over huge corpora (keeps peak RAM strictly capped!)
    size_t prune_build_mdl(
        size_t max_nodes,
        uint32_t vocab_size,
        const std::vector<uint32_t>& uni_cnt,
        uint64_t uni_tot,
        const FixedMath& fm,
        uint64_t* evicted_out = nullptr
    ) {
        if (build_nodes.size() <= max_nodes) return 0;
        const size_t item_sz = (vocab_size <= 256 ? 1 : 2) + 1;
        const int32_t log_ut = fm.ilog2_q8(uni_tot + vocab_size);
        struct SN { uint32_t idx; int64_t gpb; };
        std::vector<SN> sc; sc.reserve(build_nodes.size());
        for (uint32_t i = 0; i < build_nodes.size(); ++i) {
            const auto& bn = build_nodes[i];
            if (bn.total <= 1) { sc.push_back({i, -1000000}); continue; }
            int32_t log_t = fm.ilog2_q8(uint64_t(bn.total) + bn.items.size());
            int64_t gain_q8 = 0;
            for (const auto& kv : bn.items) {
                uint32_t uk = (kv.first < uni_cnt.size()) ? uni_cnt[kv.first] : 0;
                gain_q8 += int64_t(kv.second) * int64_t((log_ut - fm.ilog2_q8(uint64_t(uk) + 1)) - (log_t - fm.ilog2_q8(uint64_t(kv.second) + 1)));
            }
            gain_q8 -= int64_t(bn.items.size()) * 1024;
            int64_t nb = int64_t(20 + bn.items.size() * item_sz);
            sc.push_back({i, (gain_q8 << 8) / nb});
        }
        size_t keep_n = max_nodes * 3 / 4; // evict bottom 25% by MDL gain-per-byte in one sweep!
        std::nth_element(sc.begin(), sc.begin() + keep_n, sc.end(), [](const SN& a, const SN& b) { return a.gpb > b.gpb; });
        std::vector<BuildNode> kept; kept.reserve(keep_n);
        for (size_t i = 0; i < keep_n; ++i) kept.push_back(std::move(build_nodes[sc[i].idx]));
        size_t ev = build_nodes.size() - keep_n;
        if (evicted_out) *evicted_out += ev;
        build_nodes = std::move(kept);
        // Rebuild hash table
        size_t cap = 16;
        while (cap * 7 < build_nodes.size() * 10 + 16) cap <<= 1;
        build_ht_keys.assign(cap, 0);
        build_ht_vals.assign(cap, 0);
        build_mask = uint32_t(cap - 1);
        for (uint32_t i = 0; i < build_nodes.size(); ++i) {
            uint32_t idx = uint32_t(build_nodes[i].key) & build_mask;
            while (build_ht_vals[idx] != 0) idx = (idx + 1) & build_mask;
            build_ht_keys[idx] = build_nodes[i].key;
            build_ht_vals[idx] = i + 1;
        }
        return ev;
    }

    bool find(uint64_t key, CompactDistView& out) const {
        if (num_nodes == 0) return false;
        uint32_t idx = static_cast<uint32_t>(key) & table_mask;
        while (true) {
            uint32_t v = ht_vals[idx];
            if (v == 0) return false;
            if (ht_keys[idx] == key) {
                uint32_t ni = v - 1;
                uint32_t off = node_off[ni];
                uint32_t len = node_off[ni + 1] - off;
                out.byte_tok = byte_tok;
                out.byte_cnt = byte_cnt;
                out.toks = byte_tok ? nullptr : (entries_tok16.data() + off);
                out.btoks = byte_tok ? (entries_tok8.data() + off) : nullptr;
                out.cnts = byte_cnt ? nullptr : (entries_cnt16.data() + off);
                out.bcnts = byte_cnt ? (entries_cnt8.data() + off) : nullptr;
                out.total = node_total[ni];
                out.len = static_cast<uint16_t>(len);
                out.n1 = node_n1[ni];
                out.n2 = node_n2[ni];
                return true;
            }
            idx = (idx + 1) & table_mask;
        }
    }

    void clear() {
        byte_tok = false;
        byte_cnt = false;
        num_nodes = 0;
        table_mask = 0;
        ht_keys.clear();
        ht_vals.clear();
        node_off.clear();
        node_total.clear();
        node_n1.clear();
        node_n2.clear();
        entries_tok16.clear();
        entries_tok8.clear();
        entries_cnt16.clear();
        entries_cnt8.clear();
        build_nodes.clear();
        build_ht_keys.clear();
        build_ht_vals.clear();
        build_mask = 0;
    }

    // Compact serialization: store only (key, total, n1, n2, len, entries...) without empty hash slots!
    void serialize(BinWriter& w) const {
        w.u8(byte_tok ? 1 : 0);
        w.u8(byte_cnt ? 1 : 0);
        w.u32(num_nodes);
        // Invert ht_keys/ht_vals to emit keys in node order
        std::vector<uint64_t> nkeys(num_nodes, 0);
        for (size_t i = 0; i < ht_vals.size(); ++i) {
            if (ht_vals[i] != 0) nkeys[ht_vals[i] - 1] = ht_keys[i];
        }
        w.vec_raw(nkeys);
        w.vec_raw(node_off);
        w.vec_raw(node_total);
        w.vec_raw(node_n1);
        w.vec_raw(node_n2);
        if (byte_tok) w.vec_raw(entries_tok8);
        else w.vec_raw(entries_tok16);
        if (byte_cnt) w.vec_raw(entries_cnt8);
        else w.vec_raw(entries_cnt16);
    }

    void deserialize(BinReader& r) {
        clear();
        byte_tok = (r.u8() != 0);
        byte_cnt = (r.u8() != 0);
        num_nodes = r.u32();
        std::vector<uint64_t> nkeys;
        r.vec_raw(nkeys);
        r.vec_raw(node_off);
        r.vec_raw(node_total);
        r.vec_raw(node_n1);
        r.vec_raw(node_n2);
        if (byte_tok) r.vec_raw(entries_tok8);
        else r.vec_raw(entries_tok16);
        if (byte_cnt) r.vec_raw(entries_cnt8);
        else r.vec_raw(entries_cnt16);

        size_t cap = 16;
        while (cap * 7 < size_t(num_nodes) * 10 + 16) cap <<= 1;
        table_mask = static_cast<uint32_t>(cap - 1);
        ht_keys.assign(cap, 0);
        ht_vals.assign(cap, 0);
        for (uint32_t ni = 0; ni < num_nodes; ++ni) {
            uint32_t idx = static_cast<uint32_t>(nkeys[ni]) & table_mask;
            while (ht_vals[idx] != 0) idx = (idx + 1) & table_mask;
            ht_keys[idx] = nkeys[ni];
            ht_vals[idx] = ni + 1;
        }
    }

    size_t disk_bytes() const {
        if (num_nodes == 0) return 6;
        size_t n_items = byte_tok ? entries_tok8.size() : entries_tok16.size();
        size_t item_sz = (byte_tok ? 1 : 2) + (byte_cnt ? 1 : 2);
        return 6 + size_t(num_nodes) * (8 + 4 + 4 + 2 + 2) + 4 + n_items * item_sz;
    }
};

// ---------------------------------------------------------------------------
// Ultra-compact Dense Class-Transition / Small-Count Table (zero floats!)
// Stores integer counts[ctx * out_dim + y] as uint16_t (or uint32_t if needed)
// ---------------------------------------------------------------------------

struct DenseCountTable {
    uint32_t n_ctx = 0;
    uint32_t out_dim = 0;
    std::vector<uint32_t> counts;
    std::vector<uint32_t> totals;

    void init(uint32_t nc, uint32_t od) {
        n_ctx = nc;
        out_dim = od;
        counts.assign(size_t(nc) * od, 0);
        totals.assign(nc, 0);
    }
    void add(uint32_t c, uint32_t y, uint32_t amt = 1) {
        counts[size_t(c) * out_dim + y] += amt;
        totals[c] += amt;
    }
    void serialize(BinWriter& w) const {
        w.u32(n_ctx);
        w.u32(out_dim);
        w.vec_raw(counts);
        w.vec_raw(totals);
    }
    void deserialize(BinReader& r) {
        n_ctx = r.u32();
        out_dim = r.u32();
        r.vec_raw(counts);
        r.vec_raw(totals);
    }
};

} // namespace ec_fcam
