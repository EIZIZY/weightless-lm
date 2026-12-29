#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <limits>
#include <string>
#include <vector>

namespace hdc_blt {

// Fast deterministic SplitMix64 PRNG (zero external deps)
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed = 0x9E3779B97F4A7C15ULL) : s(seed) {}
    inline uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    inline uint64_t operator()() { return next(); }
};

inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline uint64_t hash_pair(uint64_t a, uint64_t b) {
    return mix64(a ^ mix64(b + 0x517CC1B727220A95ULL));
}

inline uint64_t rotl64(uint64_t x, int r) {
    r &= 63;
    return r ? ((x << r) | (x >> (64 - r))) : x;
}

inline uint64_t pext64(uint64_t x, uint64_t mask) {
#if defined(__BMI2__)
    return _pext_u64(x, mask);
#else
    uint64_t res = 0, bit = 1;
    while (mask) {
        uint64_t lsb = mask & (~mask + 1);
        if (x & lsb) res |= bit;
        mask ^= lsb;
        bit <<= 1;
    }
    return res;
#endif
}

// 256-bit binary hypervector partitioned into 4 semantic 64-bit blocks:
//   w[0] (B0): Local distributional SimHash (offsets -1, +1)
//   w[1] (B1): Medium/long-range distributional SimHash (offsets -5..-2, +2..+5)
//   w[2] (B2): Equivalence-class / 2-pass propagated binary code (learned discrete clusters)
//   w[3] (B3): Fixed orthogonal token identity signature (SplitMix64)
struct HV256 {
    uint64_t w[4] = {0, 0, 0, 0};

    inline HV256 operator^(const HV256& o) const {
        return {{w[0] ^ o.w[0], w[1] ^ o.w[1], w[2] ^ o.w[2], w[3] ^ o.w[3]}};
    }
    inline HV256 operator&(const HV256& o) const {
        return {{w[0] & o.w[0], w[1] & o.w[1], w[2] & o.w[2], w[3] & o.w[3]}};
    }
    inline HV256 operator|(const HV256& o) const {
        return {{w[0] | o.w[0], w[1] | o.w[1], w[2] | o.w[2], w[3] | o.w[3]}};
    }
    inline HV256 rotl_blocks(int r) const {
        return {{rotl64(w[0], r), rotl64(w[1], r + 7), rotl64(w[2], r + 13), rotl64(w[3], r + 29)}};
    }
    inline int popcnt() const {
        return std::popcount(w[0]) + std::popcount(w[1]) + std::popcount(w[2]) + std::popcount(w[3]);
    }
    inline int hamming(const HV256& o) const {
        return std::popcount(w[0] ^ o.w[0]) + std::popcount(w[1] ^ o.w[1]) +
               std::popcount(w[2] ^ o.w[2]) + std::popcount(w[3] ^ o.w[3]);
    }
    inline bool bit(int i) const {
        return (w[i >> 6] >> (i & 63)) & 1ULL;
    }
    inline uint64_t hash() const {
        return mix64(w[0] ^ rotl64(w[1], 17) ^ rotl64(w[2], 31) ^ rotl64(w[3], 47));
    }
};

// Pure-integer fixed-point log2 (Q8: returns floor(256 * log2(x))) for zero-float training
inline int32_t ilog2_q8(uint64_t x) {
    if (x == 0) return -16384;
    int e = 63 - std::countl_zero(x);
    // Extract top 8 fractional bits after the leading 1
    uint64_t mant = 0;
    if (e >= 8) mant = (x >> (e - 8)) & 0xFFULL;
    else mant = (x << (8 - e)) & 0xFFULL;
    // Linear approximation of log2(1 + m/256) in Q8 using precomputed integer table
    static constexpr uint8_t kFrac[16] = {
        0, 22, 43, 64, 83, 102, 120, 137, 154, 170, 186, 201, 215, 229, 243, 255
    };
    int hi = static_cast<int>(mant >> 4);
    int lo = static_cast<int>(mant & 0xF);
    int f0 = kFrac[hi];
    int f1 = (hi < 15) ? kFrac[hi + 1] : 256;
    int frac = f0 + ((f1 - f0) * lo >> 4);
    return (e << 8) + frac;
}

// Pure-integer floor sqrt
inline uint64_t isqrt_u64(uint64_t x) {
    if (x <= 1) return x;
    uint64_t r = 1ULL << ((63 - std::countl_zero(x)) / 2 + 1);
    while (true) {
        uint64_t nr = (r + x / r) >> 1;
        if (nr >= r) return r;
        r = nr;
    }
}

// Fixed-size binary serialization writer/reader (measures exact disk state_bytes)
struct BinWriter {
    std::vector<uint8_t> buf;
    template <typename T>
    void write(const T& v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(T));
    }
    template <typename T>
    void write_vec(const std::vector<T>& v) {
        uint64_t n = v.size();
        write(n);
        if (n > 0) {
            const auto* p = reinterpret_cast<const uint8_t*>(v.data());
            buf.insert(buf.end(), p, p + n * sizeof(T));
        }
    }
    size_t size() const { return buf.size(); }
    bool save(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        return static_cast<bool>(f);
    }
};

struct BinReader {
    std::vector<uint8_t> buf;
    size_t pos = 0;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        auto sz = static_cast<size_t>(f.tellg());
        f.seekg(0);
        buf.resize(sz);
        if (sz > 0) f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
        pos = 0;
        return static_cast<bool>(f);
    }
    template <typename T>
    T read() {
        T v{};
        if (pos + sizeof(T) > buf.size()) throw std::runtime_error("BinReader EOF");
        std::memcpy(&v, buf.data() + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    template <typename T>
    void read_vec(std::vector<T>& v) {
        uint64_t n = read<uint64_t>();
        if (pos + n * sizeof(T) > buf.size()) throw std::runtime_error("BinReader vec EOF");
        v.resize(static_cast<size_t>(n));
        if (n > 0) {
            std::memcpy(v.data(), buf.data() + pos, static_cast<size_t>(n) * sizeof(T));
            pos += static_cast<size_t>(n) * sizeof(T);
        }
    }
};

inline void write_varint_b(BinWriter& bw, uint64_t x) {
    while (x >= 0x80) {
        bw.write<uint8_t>(static_cast<uint8_t>((x & 0x7F) | 0x80));
        x >>= 7;
    }
    bw.write<uint8_t>(static_cast<uint8_t>(x));
}

inline uint64_t read_varint_b(BinReader& br) {
    uint64_t res = 0;
    int shift = 0;
    while (true) {
        uint8_t b = br.read<uint8_t>();
        res |= uint64_t(b & 0x7F) << shift;
        if (!(b & 0x80)) break;
        shift += 7;
    }
    return res;
}

struct DataSet {
    std::vector<uint16_t> tokens;
    std::vector<uint8_t> mask;
    std::vector<uint8_t> subtask;
    int V = 0;
    bool reset_on_eos = false;
    int eos_id = -1;
};

inline std::vector<uint16_t> read_u16_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open " + path);
    auto sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<uint16_t> out(sz / 2);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * 2));
    return out;
}

inline std::vector<uint8_t> read_u8_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open " + path);
    auto sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<uint8_t> out(sz);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz));
    return out;
}

// Strict probability validation + normalization (guarantees p > 0, |sum - 1| < 1e-12)
inline void ensure_strict_probs(std::vector<double>& p) {
    const double floor_eps = 1e-12;
    double sum = 0.0;
    for (double& x : p) {
        if (!std::isfinite(x) || x < floor_eps) x = floor_eps;
        sum += x;
    }
    double inv = 1.0 / sum;
    for (double& x : p) x *= inv;
}

// Compact evaluation accumulator matching benchmarks/evaluate.py exact formulas
struct EvalStats {
    size_t all_n = 0;
    double all_nll = 0.0;
    size_t all_top1 = 0, all_top5 = 0;

    size_t msk_n = 0;
    double msk_nll = 0.0;
    size_t msk_top1 = 0, msk_top5 = 0;

    double max_sum_err = 0.0;
    double min_prob = 1.0;

    struct Sub {
        size_t n = 0;
        double nll = 0.0;
        size_t top1 = 0, top5 = 0;
    };
    std::array<Sub, 32> subs{};

    // Extra diagnostics (e.g. copy hit rate)
    double diag_copy_rate = 0.0;
    double diag_match_len = 0.0;

    inline void update(const std::vector<double>& probs, int target, uint8_t m = 0, uint8_t sid = 0) {
        int V = static_cast<int>(probs.size());
        double sum = 0.0;
        double pt = probs[target];
        if (!std::isfinite(pt) || pt <= 0.0) {
            throw std::runtime_error("Non-positive or non-finite probability encountered!");
        }
        int greater_cnt = 0;
        for (int v = 0; v < V; ++v) {
            double pv = probs[v];
            if (!std::isfinite(pv) || pv <= 0.0) {
                throw std::runtime_error("Non-positive or non-finite probability in distribution!");
            }
            sum += pv;
            if (pv < min_prob) min_prob = pv;
            if (pv > pt || (pv == pt && v < target)) ++greater_cnt;
        }
        double err = std::abs(sum - 1.0);
        if (err > max_sum_err) max_sum_err = err;
        if (err > 1e-5) throw std::runtime_error("Probability sum check failed (>1e-5)!");

        double bits = -std::log2(pt);
        int h1 = (greater_cnt == 0) ? 1 : 0;
        int h5 = (greater_cnt < 5) ? 1 : 0;

        ++all_n;
        all_nll += bits;
        all_top1 += h1;
        all_top5 += h5;

        if (m) {
            ++msk_n;
            msk_nll += bits;
            msk_top1 += h1;
            msk_top5 += h5;
        }
        if (sid > 0 && sid < 32) {
            subs[sid].n++;
            subs[sid].nll += bits;
            subs[sid].top1 += h1;
            subs[sid].top5 += h5;
        }
    }
};

inline void print_eval_json(
    const EvalStats& st,
    size_t state_bytes,
    double train_time_s,
    double eval_time_s,
    const std::string& extra_json = ""
) {
    double bpt = st.all_n ? (st.all_nll / st.all_n) : 0.0;
    double ppl = std::pow(2.0, std::min(bpt, 1000.0));
    double tps = st.all_n / std::max(eval_time_s, 1e-9);
    std::printf("{\n");
    std::printf("  \"num_tokens\": %zu,\n", st.all_n);
    std::printf("  \"bpt\": %.6f,\n", bpt);
    std::printf("  \"ppl\": %.4f,\n", ppl);
    std::printf("  \"top1\": %.6f,\n", st.all_n ? double(st.all_top1) / st.all_n : 0.0);
    std::printf("  \"top5\": %.6f,\n", st.all_n ? double(st.all_top5) / st.all_n : 0.0);
    std::printf("  \"max_prob_sum_err\": %.3e,\n", st.max_sum_err);
    std::printf("  \"min_prob\": %.3e,\n", st.min_prob);
    std::printf("  \"state_bytes\": %zu,\n", state_bytes);
    std::printf("  \"train_time_s\": %.4f,\n", train_time_s);
    std::printf("  \"eval_time_s\": %.4f,\n", eval_time_s);
    std::printf("  \"tok_per_s\": %.1f", tps);
    if (st.msk_n > 0) {
        double sbpt = st.msk_nll / st.msk_n;
        std::printf(",\n  \"scored_count\": %zu,\n", st.msk_n);
        std::printf("  \"scored_bpt\": %.6f,\n", sbpt);
        std::printf("  \"scored_ppl\": %.4f,\n", std::pow(2.0, std::min(sbpt, 1000.0)));
        std::printf("  \"scored_top1\": %.6f,\n", double(st.msk_top1) / st.msk_n);
        std::printf("  \"scored_top5\": %.6f", double(st.msk_top5) / st.msk_n);
    }
    bool has_sub = false;
    for (int i = 1; i < 32; ++i) if (st.subs[i].n > 0) has_sub = true;
    if (has_sub) {
        std::printf(",\n  \"subtasks\": {\n");
        bool first = true;
        for (int i = 1; i < 32; ++i) {
            if (st.subs[i].n == 0) continue;
            if (!first) std::printf(",\n");
            first = false;
            double sb = st.subs[i].nll / st.subs[i].n;
            std::printf("    \"%d\": {\"count\": %zu, \"bpt\": %.6f, \"ppl\": %.4f, \"top1\": %.6f, \"top5\": %.6f}",
                        i, st.subs[i].n, sb, std::pow(2.0, std::min(sb, 1000.0)),
                        double(st.subs[i].top1) / st.subs[i].n,
                        double(st.subs[i].top5) / st.subs[i].n);
        }
        std::printf("\n  }");
    }
    if (!extra_json.empty()) {
        std::printf(",\n  %s", extra_json.c_str());
    }
    std::printf("\n}\n");
}

} // namespace hdc_blt
