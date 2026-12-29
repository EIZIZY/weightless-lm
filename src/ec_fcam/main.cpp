#include "ec_fcam.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>

using namespace ec_fcam;

static uint64_t file_size_bytes(const std::string& path) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0) return 0;
    return static_cast<uint64_t>(st.st_size);
}

static void eval_split_stream(
    const EcFcamModel& model,
    const std::string& eval_bin,
    const std::string& mask_bin,
    const std::string& sub_bin,
    const std::string& out_json,
    const std::string& dump_probs_path,
    uint32_t max_eval_tokens,
    double train_time_s,
    uint64_t disk_bytes
) {
    auto tokens = read_u16(eval_bin);
    if (max_eval_tokens > 0 && tokens.size() > max_eval_tokens) tokens.resize(max_eval_tokens);
    auto mask = read_u8(mask_bin);
    if (mask.size() > tokens.size()) mask.resize(tokens.size());
    auto sub = read_u8(sub_bin);
    if (sub.size() > tokens.size()) sub.resize(tokens.size());

    const uint32_t V = model.cfg.vocab_size;
    std::vector<double> probs(V);

    std::ofstream pf;
    if (!dump_probs_path.empty()) {
        pf.open(dump_probs_path, std::ios::binary);
    }

    EcFcamModel::EvalState st;
    st.reset();
    // Seed state with token 0 (evaluate.py scores t >= 1!)
    if (!tokens.empty()) model.step_state(st, tokens[0]);

    double all_nll = 0.0;
    uint64_t all_cnt = 0, all_t1 = 0, all_t5 = 0;
    double msk_nll = 0.0;
    uint64_t msk_cnt = 0, msk_t1 = 0, msk_t5 = 0;
    double max_sum_err = 0.0;
    double min_prob_seen = 1.0;

    std::unordered_map<int, std::array<double, 4>> sub_stats; // [nll, t1, t5, cnt]

    auto t0 = std::chrono::steady_clock::now();
    for (size_t t = 1; t < tokens.size(); ++t) {
        uint16_t target = tokens[t];
        model.predict_and_step(st, target, probs.data());

        if (pf.is_open()) {
            std::vector<float> pf32(V);
            for (uint32_t v = 0; v < V; ++v) pf32[v] = static_cast<float>(probs[v]);
            pf.write(reinterpret_cast<const char*>(pf32.data()), static_cast<std::streamsize>(V * sizeof(float)));
        }

        double psum = 0.0;
        double pt = probs[target];
        int better = 0;
        for (uint32_t v = 0; v < V; ++v) {
            double pv = probs[v];
            psum += pv;
            if (pv < min_prob_seen) min_prob_seen = pv;
            if (v != target && (pv > pt || (pv == pt && v < target))) ++better;
        }
        max_sum_err = std::max(max_sum_err, std::abs(psum - 1.0));
        double nll = -std::log2(std::max(1e-300, pt));
        bool hit1 = (better == 0);
        bool hit5 = (better < 5);

        all_nll += nll;
        all_cnt++;
        if (hit1) all_t1++;
        if (hit5) all_t5++;

        if (!mask.empty() && t < mask.size() && mask[t]) {
            msk_nll += nll;
            msk_cnt++;
            if (hit1) msk_t1++;
            if (hit5) msk_t5++;
        }
        if (!sub.empty() && t < sub.size() && sub[t] > 0) {
            auto& s = sub_stats[int(sub[t])];
            s[0] += nll;
            s[1] += hit1 ? 1.0 : 0.0;
            s[2] += hit5 ? 1.0 : 0.0;
            s[3] += 1.0;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double eval_s = std::chrono::duration<double>(t1 - t0).count();

    double bpt = all_cnt > 0 ? all_nll / double(all_cnt) : 0.0;
    double ppl = std::pow(2.0, std::min(bpt, 1000.0));

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    oss << "{\n";
    oss << "  \"num_tokens\": " << all_cnt << ",\n";
    oss << "  \"bpt\": " << bpt << ",\n";
    oss << "  \"ppl\": " << std::setprecision(4) << ppl << ",\n" << std::setprecision(6);
    oss << "  \"top1\": " << (all_cnt ? double(all_t1) / double(all_cnt) : 0.0) << ",\n";
    oss << "  \"top5\": " << (all_cnt ? double(all_t5) / double(all_cnt) : 0.0) << ",\n";
    oss << "  \"min_prob\": " << std::scientific << std::setprecision(3) << min_prob_seen << ",\n";
    oss << "  \"max_prob_sum_err\": " << max_sum_err << ",\n" << std::fixed << std::setprecision(4);
    oss << "  \"train_time_s\": " << train_time_s << ",\n";
    oss << "  \"eval_time_s\": " << eval_s << ",\n";
    oss << "  \"tok_per_s\": " << std::setprecision(1) << (all_cnt / std::max(eval_s, 1e-9)) << ",\n";
    oss << "  \"state_bytes\": " << disk_bytes << ",\n";
    oss << "  \"peak_rss_mb\": " << std::setprecision(2) << peak_rss_mb() << ",\n";
    if (msk_cnt > 0) {
        double sb = msk_nll / double(msk_cnt);
        oss << std::setprecision(6);
        oss << "  \"scored_count\": " << msk_cnt << ",\n";
        oss << "  \"scored_bpt\": " << sb << ",\n";
        oss << "  \"scored_ppl\": " << std::setprecision(4) << std::pow(2.0, std::min(sb, 1000.0)) << ",\n" << std::setprecision(6);
        oss << "  \"scored_top1\": " << double(msk_t1) / double(msk_cnt) << ",\n";
        oss << "  \"scored_top5\": " << double(msk_t5) / double(msk_cnt) << ",\n";
    }
    oss << "  \"meta_classes\": {\n";
    oss << "    \"bi_coarse_K\": " << model.codes.bi_coarse.K << ",\n";
    oss << "    \"bi_med_K\": " << model.codes.bi_med.K << ",\n";
    oss << "    \"bi_fine_K\": " << model.codes.bi_fine.K << ",\n";
    oss << "    \"rel_K\": " << model.codes.rel_cls.K << ",\n";
    oss << "    \"has_rel\": " << (model.codes.has_rel ? "true" : "false") << ",\n";
    oss << "    \"n_pairs\": " << model.pair_templates.size() << ",\n";
    oss << "    \"stack_pairs\": " << (model.automata.stack.active ? model.automata.stack.open_tok.size() : 0) << ",\n";
    oss << "    \"n_latches\": " << model.automata.latches.size() << ",\n";
    oss << "    \"cursor_active\": " << (model.cursor.active ? "true" : "false") << ",\n";
    oss << "    \"ind_active\": " << (model.induction.active ? "true" : "false") << "\n";
    oss << "  }";
    if (!sub_stats.empty()) {
        oss << ",\n  \"subtasks\": {\n";
        size_t idx = 0;
        std::vector<int> keys;
        for (const auto& kv : sub_stats) keys.push_back(kv.first);
        std::sort(keys.begin(), keys.end());
        for (int sid : keys) {
            const auto& s = sub_stats[sid];
            double b = s[0] / s[3];
            oss << std::setprecision(6);
            oss << "    \"" << sid << "\": {\"count\": " << uint64_t(s[3])
                << ", \"bpt\": " << b
                << ", \"ppl\": " << std::setprecision(4) << std::pow(2.0, std::min(b, 1000.0)) << std::setprecision(6)
                << ", \"top1\": " << (s[1] / s[3])
                << ", \"top5\": " << (s[2] / s[3]) << "}";
            if (++idx < keys.size()) oss << ",";
            oss << "\n";
        }
        oss << "  }";
    }
    oss << "\n}\n";

    if (!out_json.empty() && out_json != "-") {
        std::ofstream o(out_json);
        o << oss.str();
    } else {
        std::cout << oss.str();
    }
}

// Strict causality canary: loads model and evaluates sequence A vs sequence B (mutated after probe_pos)
// and writes raw float64 probs for both to stdout/files to verify max diff <= 1e-12!
static int run_canary(const EcFcamModel& model, const std::string& seq_bin, const std::string& out_probs_bin) {
    auto tokens = read_u16(seq_bin);
    if (tokens.size() < 2) return 1;
    const uint32_t V = model.cfg.vocab_size;
    std::vector<double> probs(V);
    EcFcamModel::EvalState st;
    st.reset();
    model.step_state(st, tokens[0]);
    std::ofstream out(out_probs_bin, std::ios::binary);
    if (!out) return 1;
    for (size_t t = 1; t < tokens.size(); ++t) {
        model.predict_and_step(st, tokens[t], probs.data());
        out.write(reinterpret_cast<const char*>(probs.data()), static_cast<std::streamsize>(V * sizeof(double)));
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage:\n"
                  << "  ec_fcam train --train <bin> --save <model> --vocab <V> [options]\n"
                  << "  ec_fcam eval  --load <model> --eval <bin> [--mask <bin>] [--sub <bin>] [--out <json>] [--max-tokens <N>] [--dump-probs <bin>]\n"
                  << "  ec_fcam canary --load <model> --seq <bin> --out <probs_f64.bin>\n";
        return 1;
    }
    std::string mode = argv[1];
    std::string train_path, save_path, load_path, eval_path, mask_path, sub_path, out_path, dump_probs_path, seq_path;
    uint32_t max_tokens = 0;
    Config cfg;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "Missing arg after " << a << "\n"; std::exit(1); }
            return argv[++i];
        };
        if (a == "--train") train_path = next();
        else if (a == "--save") save_path = next();
        else if (a == "--load") load_path = next();
        else if (a == "--eval") eval_path = next();
        else if (a == "--mask") mask_path = next();
        else if (a == "--sub") sub_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--dump-probs") dump_probs_path = next();
        else if (a == "--seq") seq_path = next();
        else if (a == "--vocab") cfg.vocab_size = uint32_t(std::stoul(next()));
        else if (a == "--order") cfg.max_order = uint32_t(std::stoul(next()));
        else if (a == "--min-ctx") cfg.min_ctx_count = uint32_t(std::stoul(next()));
        else if (a == "--max-pairs") cfg.max_pairs = uint32_t(std::stoul(next()));
        else if (a == "--reset-eos") cfg.reset_on_eos = (std::stoi(next()) != 0);
        else if (a == "--eos-id") cfg.eos_id = std::stoi(next());
        else if (a == "--byte-cnt") cfg.use_byte_cnt = (std::stoi(next()) != 0);
        else if (a == "--max-tokens") max_tokens = uint32_t(std::stoul(next()));
        else if (a == "--no-classes") cfg.use_classes = false;
        else if (a == "--no-rel-pairs") cfg.use_rel_pairs = false;
        else if (a == "--no-induction") cfg.use_induction = false;
        else if (a == "--no-cursor") cfg.use_cursor = false;
        else if (a == "--no-stack") cfg.use_stack = false;
        else if (a == "--no-latches") cfg.use_latches = false;
        else if (a == "--no-cts") cfg.use_cts_fusion = false;
        else if (a == "--no-pair-tok") cfg.use_pair_tok = false;
        else {
            std::cerr << "Unknown option: " << a << "\n";
            return 1;
        }
    }

    EcFcamModel model;
    if (mode == "train") {
        auto data = read_u16(train_path);
        auto t0 = std::chrono::steady_clock::now();
        model.train(data, cfg);
        auto t1 = std::chrono::steady_clock::now();
        double tr_s = std::chrono::duration<double>(t1 - t0).count();
        model.print_summary();
        if (!save_path.empty()) {
            if (!model.save(save_path)) {
                std::cerr << "ERROR: failed to save " << save_path << "\n";
                return 1;
            }
            std::cerr << "[EC-FCAM] saved " << save_path << " (" << file_size_bytes(save_path) << " bytes) in "
                      << std::fixed << std::setprecision(3) << tr_s << "s\n";
        }
        if (!out_path.empty()) {
            std::ofstream o(out_path);
            o << "{\"train_time_s\": " << std::fixed << std::setprecision(4) << tr_s
              << ", \"state_bytes\": " << (save_path.empty() ? 0 : file_size_bytes(save_path))
              << ", \"peak_rss_mb\": " << std::setprecision(2) << peak_rss_mb() << "}\n";
        }
        return 0;
    } else if (mode == "eval") {
        if (!model.load(load_path)) return 1;
        uint64_t disk_bytes = file_size_bytes(load_path);
        double tr_s = 0.0;
        eval_split_stream(model, eval_path, mask_path, sub_path, out_path, dump_probs_path, max_tokens, tr_s, disk_bytes);
        return 0;
    } else if (mode == "canary") {
        if (!model.load(load_path)) return 1;
        return run_canary(model, seq_path, out_path);
    } else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    }
}
