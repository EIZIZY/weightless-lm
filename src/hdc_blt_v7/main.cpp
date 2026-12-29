#include "common.hpp"
#include "token_codes.hpp"
#include "hdc_sdm_lm.hpp"
#include "bpac_tree_lm.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace hdc_blt;

struct SplitArg {
    std::string name;
    std::string tok_path;
    std::string mask_path;
    std::string sub_path;
};

static double elapsed_s(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char** argv) {
    if (argc < 7) {
        std::fprintf(stderr,
            "Usage: %s <mode: hdc_sdm|bpac_t1|bpac_t2> <train.bin> <V> <reset_eos:0|1> <eos_id> "
            "--eval name:tok.bin:mask.bin:sub.bin [--eval ...] [options]\n", argv[0]);
        return 1;
    }

    std::string mode = argv[1];
    std::string train_path = argv[2];
    int V = std::atoi(argv[3]);
    bool reset_eos = std::atoi(argv[4]) != 0;
    int eos_id = std::atoi(argv[5]);

    HdcSdmConfig sdm_cfg;
    BpacConfig bpac_cfg;
    std::vector<SplitArg> evals;
    std::string save_state_path;

    for (int i = 6; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--eval" && i + 1 < argc) {
            std::string spec = argv[++i];
            std::stringstream ss(spec);
            SplitArg sa;
            std::getline(ss, sa.name, ':');
            std::getline(ss, sa.tok_path, ':');
            std::getline(ss, sa.mask_path, ':');
            std::getline(ss, sa.sub_path, ':');
            evals.push_back(sa);
        } else if (a == "--save-state" && i + 1 < argc) {
            save_state_path = argv[++i];
        } else if (a == "--no-simhash") sdm_cfg.use_simhash_sdm = false;
        else if (a == "--no-class") sdm_cfg.use_class_sdm = false;
        else if (a == "--no-exact") sdm_cfg.use_exact_sdm = false;
        else if (a == "--no-cam") sdm_cfg.use_cam = false;
        else if (a == "--no-cursor") sdm_cfg.use_cursor = false;
        else if (a == "--holo") sdm_cfg.use_holo_kv = true;
        else if (a == "--no-stack") sdm_cfg.use_stack = false;
        else if (a == "--no-latch") sdm_cfg.use_mux_latch = false;
        else if (a == "--bma-mix") sdm_cfg.use_bma_mix = true;
        else if (a == "--max-order" && i + 1 < argc) sdm_cfg.max_order = std::atoi(argv[++i]);
        else if (a == "--min-exact" && i + 1 < argc) sdm_cfg.min_exact_cnt = std::atoi(argv[++i]);
        else if (a == "--min-cls" && i + 1 < argc) sdm_cfg.min_cls_cnt = std::atoi(argv[++i]);
        else if (a == "--min-sh" && i + 1 < argc) sdm_cfg.min_simhash_cnt = std::atoi(argv[++i]);
        else if (a == "--max-entries" && i + 1 < argc) sdm_cfg.max_entries_per_table = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--cam-w" && i + 1 < argc) { int w = std::atoi(argv[++i]); sdm_cfg.cam_window = bpac_cfg.cam_window = w; }
        else if (a == "--probes" && i + 1 < argc) sdm_cfg.simhash_probes = std::atoi(argv[++i]);
        else if (a == "--sh-bits" && i + 1 < argc) sdm_cfg.simhash_bits = std::atoi(argv[++i]);
        else if (a == "--k-local" && i + 1 < argc) { int k = std::atoi(argv[++i]); sdm_cfg.k_local = bpac_cfg.k_local = k; }
        else if (a == "--k-wide" && i + 1 < argc) { int k = std::atoi(argv[++i]); sdm_cfg.k_wide = bpac_cfg.k_wide = k; }
        else if (a == "--k-pair" && i + 1 < argc) { int k = std::atoi(argv[++i]); sdm_cfg.k_pair = bpac_cfg.k_pair = k; }
        else if (a == "--n-l1" && i + 1 < argc) bpac_cfg.n_l1 = std::atoi(argv[++i]);
        else if (a == "--n-l2" && i + 1 < argc) bpac_cfg.n_l2 = std::atoi(argv[++i]);
        else if (a == "--sig-bits" && i + 1 < argc) bpac_cfg.sig_bits = std::atoi(argv[++i]);
        else if (a == "--bpac-passes" && i + 1 < argc) bpac_cfg.bpac_passes = std::atoi(argv[++i]);
        else if (a == "--max-samples" && i + 1 < argc) bpac_cfg.max_node_samples = std::atoi(argv[++i]);
        else if (a == "--trials" && i + 1 < argc) bpac_cfg.cand_trials = std::atoi(argv[++i]);
        else if (a == "--lut4") bpac_cfg.use_lut4 = true;
        else if (a == "--lut2") bpac_cfg.use_lut4 = false;
        else if (a == "--bpac-dyn") bpac_cfg.use_dyn_pins = true;
        else if (a == "--seed" && i + 1 < argc) { uint64_t s = std::strtoull(argv[++i], nullptr, 10); sdm_cfg.seed = bpac_cfg.seed = s; }
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 1;
        }
    }

    DataSet train_ds;
    train_ds.tokens = read_u16_file(train_path);
    train_ds.V = V;
    train_ds.reset_on_eos = reset_eos;
    train_ds.eos_id = eos_id;

    auto load_eval = [&](const SplitArg& sa) -> DataSet {
        DataSet ds;
        ds.tokens = read_u16_file(sa.tok_path);
        if (!sa.mask_path.empty() && sa.mask_path != "-") ds.mask = read_u8_file(sa.mask_path);
        if (!sa.sub_path.empty() && sa.sub_path != "-") ds.subtask = read_u8_file(sa.sub_path);
        ds.V = V;
        ds.reset_on_eos = reset_eos;
        ds.eos_id = eos_id;
        return ds;
    };

    auto print_split_entry = [&](const std::string& name, const EvalStats& st, double ev_s, bool is_last) {
        double bpt = st.all_n ? (st.all_nll / st.all_n) : 0.0;
        double ppl = std::pow(2.0, std::min(bpt, 1000.0));
        double tps = st.all_n / std::max(ev_s, 1e-9);
        std::printf("    \"%s\": {\n", name.c_str());
        std::printf("      \"num_tokens\": %zu, \"bpt\": %.6f, \"ppl\": %.4f, \"top1\": %.6f, \"top5\": %.6f,\n",
                    st.all_n, bpt, ppl,
                    st.all_n ? double(st.all_top1) / st.all_n : 0.0,
                    st.all_n ? double(st.all_top5) / st.all_n : 0.0);
        std::printf("      \"max_prob_sum_err\": %.3e, \"min_prob\": %.3e, \"eval_time_s\": %.4f, \"tok_per_s\": %.1f",
                    st.max_sum_err, st.min_prob, ev_s, tps);
        if (st.msk_n > 0) {
            double sbpt = st.msk_nll / st.msk_n;
            std::printf(",\n      \"scored_count\": %zu, \"scored_bpt\": %.6f, \"scored_ppl\": %.4f, \"scored_top1\": %.6f, \"scored_top5\": %.6f",
                        st.msk_n, sbpt, std::pow(2.0, std::min(sbpt, 1000.0)),
                        double(st.msk_top1) / st.msk_n, double(st.msk_top5) / st.msk_n);
        }
        bool has_sub = false;
        for (int i = 1; i < 32; ++i) if (st.subs[i].n > 0) has_sub = true;
        if (has_sub) {
            std::printf(",\n      \"subtasks\": {");
            bool first = true;
            for (int i = 1; i < 32; ++i) {
                if (st.subs[i].n == 0) continue;
                if (!first) std::printf(", ");
                first = false;
                double sb = st.subs[i].nll / st.subs[i].n;
                std::printf("\"%d\": {\"count\": %zu, \"bpt\": %.6f, \"ppl\": %.4f, \"top1\": %.6f, \"top5\": %.6f}",
                            i, st.subs[i].n, sb, std::pow(2.0, std::min(sb, 1000.0)),
                            double(st.subs[i].top1) / st.subs[i].n,
                            double(st.subs[i].top5) / st.subs[i].n);
            }
            std::printf("}");
        }
        std::printf("\n    }%s\n", is_last ? "" : ",");
    };

    if (mode == "hdc_sdm") {
        HdcSdmLM model;
        model.cfg = sdm_cfg;
        auto t0 = std::chrono::steady_clock::now();
        model.fit(train_ds);
        double tr_s = elapsed_s(t0);

        BinWriter bw;
        model.serialize(bw);
        std::string tmp_state = save_state_path.empty() ? "/tmp/hdc_sdm_rt.state" : save_state_path;
        bw.save(tmp_state);
        size_t sbytes = bw.size();

        // True round-trip save->load verification! Evaluate the RELOADED model from disk!
        HdcSdmLM reloaded;
        BinReader br;
        bool loaded = br.load(tmp_state);
        if (!loaded) { std::fprintf(stderr, "Round-trip load failed!\n"); return 2; }
        reloaded.deserialize(br);

        bool causal_ok = reloaded.verify_causality(V);
        bool rt_ok = (br.pos == br.buf.size());
        if (rt_ok && !evals.empty()) {
            // Compare first 32 predictions on eval[0] between in-RAM and reloaded-from-disk
            DataSet ev0 = load_eval(evals[0]);
            size_t chk = std::min<size_t>(ev0.tokens.size(), 64);
            HdcSdmLM::OnlineMemory m1, m2;
            m1.init(V, static_cast<int>(model.latches.cells.size()), model.cfg.cam_window);
            m2.init(V, static_cast<int>(reloaded.latches.cells.size()), reloaded.cfg.cam_window);
            std::vector<double> p1(V), p2(V);
            double md = 0.0;
            for (size_t i = 0; i < chk; ++i) {
                if (i > 0) {
                    if (ev0.reset_on_eos && ev0.tokens[i - 1] == ev0.eos_id) {
                        m1.reset_segment(static_cast<int>(model.latches.cells.size()));
                        m2.reset_segment(static_cast<int>(reloaded.latches.cells.size()));
                    }
                    model.predict(m1, p1);
                    reloaded.predict(m2, p2);
                    for (int v = 0; v < V; ++v) md = std::max(md, std::abs(p1[v] - p2[v]));
                }
                m1.observe(ev0.tokens[i], model);
                m2.observe(ev0.tokens[i], reloaded);
            }
            if (md > 1e-12) rt_ok = false;
        }

        std::printf("{\n");
        std::printf("  \"mode\": \"hdc_sdm\",\n");
        std::printf("  \"purity_tier\": \"Tier 2 (Pure Weightless Discrete/Count, 0 float weights, 0 backprop)\",\n");
        std::printf("  \"train_time_s\": %.4f,\n", tr_s);
        std::printf("  \"state_bytes\": %zu,\n", sbytes);
        std::printf("  \"causality_ok\": %s,\n", causal_ok ? "true" : "false");
        std::printf("  \"roundtrip_ok\": %s,\n", rt_ok ? "true" : "false");
        std::printf("  \"diag\": {\"stack_pairs\": %zu, \"mux_latches\": %zu, \"cursor_trigs\": %d, \"K_local\": %d, \"K_wide\": %d, \"K_pair\": %d, \"bma_mix\": %s, \"holo_hit\": %u, \"holo_tot\": %u, \"n_sh_probes\": %zu, \"n_cls_views\": %zu},\n",
                    reloaded.stack_auto.open_of.size(), reloaded.latches.cells.size(), reloaded.n_cursor_triggers,
                    reloaded.cb.K_local, reloaded.cb.K_wide, reloaded.cb.K_pair,
                    reloaded.cfg.use_bma_mix ? "true" : "false",
                    reloaded.holo_hit, reloaded.holo_tot, reloaded.sh_tables.size(), reloaded.cls_tables.size());
        std::printf("  \"splits\": {\n");
        for (size_t i = 0; i < evals.size(); ++i) {
            DataSet ev = load_eval(evals[i]);
            auto te = std::chrono::steady_clock::now();
            EvalStats st = reloaded.evaluate(ev);
            double ev_s = elapsed_s(te);
            print_split_entry(evals[i].name, st, ev_s, i + 1 == evals.size());
        }
        std::printf("  }\n}\n");
    } else if (mode == "bpac_t1" || mode == "bpac_t2") {
        bpac_cfg.tier1_pure_bool = (mode == "bpac_t1");
        BpacTreeLM model;
        model.cfg = bpac_cfg;
        auto t0 = std::chrono::steady_clock::now();
        model.fit(train_ds);
        double tr_s = elapsed_s(t0);

        BinWriter bw;
        model.serialize(bw);
        std::string tmp_state = save_state_path.empty() ? "/tmp/bpac_rt.state" : save_state_path;
        bw.save(tmp_state);
        size_t sbytes = bw.size();

        // True round-trip save->load verification! Evaluate the RELOADED model from disk!
        BpacTreeLM reloaded;
        BinReader br;
        bool loaded = br.load(tmp_state);
        if (!loaded) { std::fprintf(stderr, "Round-trip load failed!\n"); return 2; }
        reloaded.deserialize(br);

        bool causal_ok = reloaded.verify_causality(V);
        bool rt_ok = (br.pos == br.buf.size());
        if (rt_ok && !evals.empty()) {
            DataSet ev0 = load_eval(evals[0]);
            size_t chk = std::min<size_t>(ev0.tokens.size(), 64);
            BpacTreeLM::DynState s1, s2;
            s1.init(V); s2.init(V);
            std::vector<double> p1(V), p2(V);
            double md = 0.0;
            for (size_t i = 0; i < chk; ++i) {
                if (i > 0) {
                    if (ev0.reset_on_eos && ev0.tokens[i - 1] == ev0.eos_id) { s1.reset_seg(); s2.reset_seg(); }
                    model.predict_from_state(s1, p1);
                    reloaded.predict_from_state(s2, p2);
                    for (int v = 0; v < V; ++v) md = std::max(md, std::abs(p1[v] - p2[v]));
                }
                s1.observe(ev0.tokens[i], model);
                s2.observe(ev0.tokens[i], reloaded);
            }
            if (md > 1e-12) rt_ok = false;
        }

        std::printf("{\n");
        std::printf("  \"mode\": \"%s\",\n", mode.c_str());
        std::printf("  \"purity_tier\": \"%s\",\n",
                    bpac_cfg.tier1_pure_bool
                        ? "Tier 1 (Pure Boolean LUT Circuit, 0 floats, 0 counters at inference)"
                        : "Tier 2 (B-PAC LUT Circuit + KT 2-Counter Node Calibration, 0 floats, 0 backprop)");
        std::printf("  \"train_time_s\": %.4f,\n", tr_s);
        std::printf("  \"state_bytes\": %zu,\n", sbytes);
        std::printf("  \"causality_ok\": %s,\n", causal_ok ? "true" : "false");
        std::printf("  \"roundtrip_ok\": %s,\n", rt_ok ? "true" : "false");
        std::printf("  \"diag\": {\"n_internal_nodes\": %zu, \"n_l1\": %d, \"n_l2\": %d, \"lut\": %d, \"dyn_pins\": %s, \"stack_pairs\": %zu, \"latch_active\": %s, \"bpac_passes\": %d},\n",
                    reloaded.circuits.size(), bpac_cfg.n_l1, bpac_cfg.n_l2, bpac_cfg.use_lut4 ? 4 : 2,
                    bpac_cfg.use_dyn_pins ? "true" : "false", reloaded.stack_auto.open_of.size(),
                    reloaded.dyn_latch.active ? "true" : "false", bpac_cfg.bpac_passes);
        std::printf("  \"splits\": {\n");
        for (size_t i = 0; i < evals.size(); ++i) {
            DataSet ev = load_eval(evals[i]);
            auto te = std::chrono::steady_clock::now();
            EvalStats st = reloaded.evaluate(ev);
            double ev_s = elapsed_s(te);
            print_split_entry(evals[i].name, st, ev_s, i + 1 == evals.size());
        }
        std::printf("  }\n}\n");
    } else {
        std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
        return 1;
    }

    return 0;
}
