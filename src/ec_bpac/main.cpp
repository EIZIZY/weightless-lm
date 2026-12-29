#include "ec_bpac.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>

using namespace ec_bpac;

static uint64_t file_size_bytes(const std::string& path) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0) return 0;
    return uint64_t(st.st_size);
}

static void eval_split(
    const EcBpacModel& model,
    const std::string& eval_bin,
    const std::string& mask_bin,
    const std::string& sub_bin,
    const std::string& out_json,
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
    EcBpacModel::EvalState st(model.cfg.ind_window);
    if (!tokens.empty()) model.step_state(st, tokens[0]);

    double all_nll = 0.0, msk_nll = 0.0, max_sum_err = 0.0, min_prob_seen = 1.0;
    uint64_t all_cnt = 0, all_t1 = 0, all_t5 = 0, msk_cnt = 0, msk_t1 = 0, msk_t5 = 0;
    std::unordered_map<int, std::array<double, 4>> sub_stats;

    auto t0 = std::chrono::steady_clock::now();
    for (size_t t = 1; t < tokens.size(); ++t) {
        uint16_t target = tokens[t];
        model.predict_and_step(st, target, probs.data());
        double psum = 0.0, pt = probs[target]; int better = 0;
        for (uint32_t v = 0; v < V; ++v) {
            double pv = probs[v]; psum += pv;
            if (pv < min_prob_seen) min_prob_seen = pv;
            if (v != target && (pv > pt || (pv == pt && v < target))) ++better;
        }
        max_sum_err = std::max(max_sum_err, std::abs(psum - 1.0));
        double nll = -std::log2(std::max(1e-300, pt));
        bool h1 = (better == 0), h5 = (better < 5);
        all_nll += nll; all_cnt++; if (h1) all_t1++; if (h5) all_t5++;
        if (!mask.empty() && t < mask.size() && mask[t]) {
            msk_nll += nll; msk_cnt++; if (h1) msk_t1++; if (h5) msk_t5++;
        }
        if (!sub.empty() && t < sub.size() && sub[t] > 0) {
            auto& s = sub_stats[int(sub[t])];
            s[0] += nll; s[1] += h1 ? 1.0 : 0.0; s[2] += h5 ? 1.0 : 0.0; s[3] += 1.0;
        }
    }
    double eval_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double bpt = all_cnt ? all_nll / double(all_cnt) : 0.0;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6) << "{\n";
    oss << "  \"num_tokens\": " << all_cnt << ",\n";
    oss << "  \"bpt\": " << bpt << ",\n";
    oss << "  \"ppl\": " << std::setprecision(4) << std::pow(2.0, std::min(bpt, 1000.0)) << ",\n" << std::setprecision(6);
    oss << "  \"top1\": " << (all_cnt ? double(all_t1) / double(all_cnt) : 0.0) << ",\n";
    oss << "  \"top5\": " << (all_cnt ? double(all_t5) / double(all_cnt) : 0.0) << ",\n";
    oss << "  \"min_prob\": " << std::scientific << std::setprecision(3) << min_prob_seen << ",\n";
    oss << "  \"max_prob_sum_err\": " << max_sum_err << ",\n" << std::fixed << std::setprecision(4);
    oss << "  \"train_time_s\": " << train_time_s << ",\n";
    oss << "  \"eval_time_s\": " << eval_s << ",\n";
    oss << "  \"tok_per_s\": " << std::setprecision(1) << (all_cnt / std::max(eval_s, 1e-9)) << ",\n";
    oss << "  \"state_bytes\": " << disk_bytes << ",\n";
    oss << "  \"evicted_nodes\": " << model.total_evicted_nodes << ",\n";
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
    oss << "  \"meta\": {\"hazard_active\": " << (model.hazard.active ? "true" : "false")
        << ", \"router_lut4\": " << (model.router.active ? "true" : "false")
        << ", \"router_bytes\": " << model.router.disk_bytes()
        << ", \"stack_pairs\": " << (model.automata.stack.active ? model.automata.stack.open_tok.size() : 0)
        << ", \"n_latches\": " << model.automata.latches.size() << "}";
    if (!sub_stats.empty()) {
        oss << ",\n  \"subtasks\": {\n";
        std::vector<int> ks; for (const auto& kv : sub_stats) ks.push_back(kv.first); std::sort(ks.begin(), ks.end());
        for (size_t i = 0; i < ks.size(); ++i) {
            const auto& s = sub_stats[ks[i]]; double b = s[0] / s[3];
            oss << std::setprecision(6) << "    \"" << ks[i] << "\": {\"count\": " << uint64_t(s[3])
                << ", \"bpt\": " << b << ", \"top1\": " << (s[1] / s[3]) << ", \"top5\": " << (s[2] / s[3]) << "}"
                << (i + 1 < ks.size() ? "," : "") << "\n";
        }
        oss << "  }";
    }
    oss << "\n}\n";
    if (!out_json.empty() && out_json != "-") { std::ofstream o(out_json); o << oss.str(); }
    else std::cout << oss.str();
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::string mode = argv[1];
    std::string train_path, save_path, load_path, eval_path, mask_path, sub_path, out_path, seq_path;
    uint32_t max_tokens = 0;
    Config cfg;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string { return argv[++i]; };
        if (a == "--train") train_path = nx();
        else if (a == "--save") save_path = nx();
        else if (a == "--load") load_path = nx();
        else if (a == "--eval") eval_path = nx();
        else if (a == "--mask") mask_path = nx();
        else if (a == "--sub") sub_path = nx();
        else if (a == "--out") out_path = nx();
        else if (a == "--seq") seq_path = nx();
        else if (a == "--vocab") cfg.vocab_size = uint32_t(std::stoul(nx()));
        else if (a == "--order") cfg.max_order = uint32_t(std::stoul(nx()));
        else if (a == "--min-ctx") cfg.min_ctx_count = uint32_t(std::stoul(nx()));
        else if (a == "--max-pairs") cfg.max_pairs = uint32_t(std::stoul(nx()));
        else if (a == "--max-state-bytes") cfg.max_state_bytes = std::stoull(nx());
        else if (a == "--ind-window") cfg.ind_window = uint32_t(std::stoul(nx()));
        else if (a == "--reset-eos") cfg.reset_on_eos = (std::stoi(nx()) != 0);
        else if (a == "--eos-id") cfg.eos_id = std::stoi(nx());
        else if (a == "--byte-cnt") cfg.use_byte_cnt = (std::stoi(nx()) != 0);
        else if (a == "--max-tokens") max_tokens = uint32_t(std::stoul(nx()));
        else if (a == "--no-classes") cfg.use_classes = false;
        else if (a == "--no-rel-pairs") cfg.use_rel_pairs = false;
        else if (a == "--no-induction") cfg.use_induction = false;
        else if (a == "--no-cursor") cfg.use_cursor = false;
        else if (a == "--no-stack") cfg.use_stack = false;
        else if (a == "--no-latches") cfg.use_latches = false;
        else if (a == "--no-hazard") cfg.use_hazard = false;
        else if (a == "--no-router") cfg.use_bpac_router = false;
        else if (a == "--no-cts") cfg.use_cts_q8 = false;
        else if (a == "--no-pair-tok") cfg.use_pair_tok = false;
    }

    EcBpacModel model;
    if (mode == "train") {
        auto data = read_u16(train_path);
        auto t0 = std::chrono::steady_clock::now();
        model.train(data, cfg);
        double tr_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        model.print_summary();
        if (!save_path.empty()) {
            if (!model.save(save_path)) return 1;
            std::cerr << "[EC-B-PAC] saved " << save_path << " (" << file_size_bytes(save_path) << " bytes) in " << tr_s << "s\n";
        }
        if (!out_path.empty()) {
            std::ofstream o(out_path);
            o << "{\"train_time_s\": " << std::fixed << std::setprecision(4) << tr_s
              << ", \"state_bytes\": " << (save_path.empty() ? 0 : file_size_bytes(save_path))
              << ", \"evicted_nodes\": " << model.total_evicted_nodes
              << ", \"peak_rss_mb\": " << std::setprecision(2) << peak_rss_mb() << "}\n";
        }
        return 0;
    } else if (mode == "eval") {
        if (!model.load(load_path)) return 1;
        eval_split(model, eval_path, mask_path, sub_path, out_path, max_tokens, 0.0, file_size_bytes(load_path));
        return 0;
    } else if (mode == "canary") {
        if (!model.load(load_path)) return 1;
        auto tokens = read_u16(seq_path);
        std::vector<double> probs(model.cfg.vocab_size);
        EcBpacModel::EvalState st(model.cfg.ind_window);
        model.step_state(st, tokens[0]);
        std::ofstream out(out_path, std::ios::binary);
        for (size_t t = 1; t < tokens.size(); ++t) {
            model.predict_and_step(st, tokens[t], probs.data());
            out.write(reinterpret_cast<const char*>(probs.data()), std::streamsize(model.cfg.vocab_size * sizeof(double)));
        }
        return 0;
    }
    return 1;
}
