// mf_train: trains the same MLP natively with the multiplication-free
// Trainer (RR gap weights or ternary) and the FP32 baselines, and reports
// test accuracy, training time and training-state memory.
//
//   mf_train --train digits_train.bin --test digits_test.bin
//            [--epochs 40] [--seeds 3] [--hidden 128,128] [--batch 32]
//            [--modes rr,ternary,fp32-hinge,fp32-adam] [--halve-every E]
//            [--json] [--dump PREFIX] [--log] [--set key=value]
//
// --halve-every E halves every trainer's step size after each E epochs:
// lr_shift goes down by one for the multiplication-free trainer, the
// learning rate is multiplied by 1/2 for FP32. 0 (default) keeps it fixed.
// --set changes one field of the multiplication-free Config (thr,
// lr_shift, drop_shift, abits, gbits, ubits, latent_bits, clip, leak_shift,
// optimizer, lion_b1, mom_shift, mean_shift).
//
// Datasets: tools/multfree/export_dataset.py writes them (SANPUDS1 format).
// --dump writes each multiplication-free run's latent weights to
// PREFIX_<mode>_seed<S>.bin (int16, layers in order) for
// tools/multfree/check_cpp_matches.py.

#include "softaccelnpu/mftrain.h"
#include "softaccelnpu/thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace softaccelnpu;

namespace {

struct Run {
    std::string mode;
    int seed = 0;
    double accuracy = 0, train_s = 0, epoch_ms_median = 0;
    size_t state_bytes = 0, weights = 0;
    mf::PhaseTimes phases;
    double fp_ms = 0;
};

std::vector<size_t> parse_list(const std::string& s) {
    std::vector<size_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ','))
        if (!item.empty()) out.push_back(static_cast<size_t>(std::atoi(item.c_str())));
    return out;
}

std::vector<std::string> parse_words(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ','))
        if (!item.empty()) out.push_back(item);
    return out;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

// Sustained load before timing, so the first trainer does not run on an
// idle clock (docs/benchmark_checklist.md, item 8).
void warm_up_cpu(double seconds) {
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
        get_thread_pool().parallel_for(0, get_thread_pool().num_threads(), [](size_t, size_t) {
            volatile unsigned x = 1;  // unsigned: wraps without undefined behaviour
            for (unsigned i = 0; i < 1000000; ++i) x = x + i;
        });
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string train_path, test_path, dump;
    int epochs = 40, seeds = 3, batch = 32, halve_every = 0;
    bool json = false, log = false;
    std::vector<size_t> hidden = {128, 128};
    std::vector<std::pair<std::string, int>> overrides;  // --set key=value for the multiplication-free config
    std::vector<std::string> modes = {"rr", "ternary", "fp32-hinge", "fp32-adam"};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--train") train_path = next();
        else if (a == "--test") test_path = next();
        else if (a == "--epochs") epochs = std::max(1, std::atoi(next().c_str()));
        else if (a == "--seeds") seeds = std::max(1, std::atoi(next().c_str()));
        else if (a == "--batch") batch = std::max(1, std::atoi(next().c_str()));
        else if (a == "--halve-every") halve_every = std::max(0, std::atoi(next().c_str()));
        else if (a == "--hidden") hidden = parse_list(next());
        else if (a == "--modes") modes = parse_words(next());
        else if (a == "--dump") dump = next();
        else if (a == "--json") json = true;
        else if (a == "--log") log = true;
        else if (a == "--set") {
            const std::string kv = next();
            const size_t eq = kv.find('=');
            if (eq == std::string::npos) {
                std::fprintf(stderr, "--set expects key=value\n");
                return 2;
            }
            overrides.emplace_back(kv.substr(0, eq), std::atoi(kv.c_str() + eq + 1));
        }
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (train_path.empty() || test_path.empty()) {
        std::fprintf(stderr, "usage: mf_train --train FILE --test FILE [--epochs N] [--seeds N] [--hidden 128,128] "
                             "[--batch 32] [--modes rr,ternary,fp32-hinge,fp32-adam] [--halve-every E] [--json] "
                             "[--dump PREFIX] [--log] [--set key=value]\n");
        return 2;
    }
    mf::Dataset train, test;
    try {
        train = mf::load_dataset(train_path);
        test = mf::load_dataset(test_path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    std::vector<size_t> sizes = {train.d};
    sizes.insert(sizes.end(), hidden.begin(), hidden.end());
    sizes.push_back(train.classes);
    size_t nweights = 0;
    for (size_t l = 0; l + 1 < sizes.size(); ++l) nweights += sizes[l] * sizes[l + 1];

    std::string arch;
    for (size_t i = 0; i < sizes.size(); ++i) arch += (i ? "-" : "") + std::to_string(sizes[i]);
    if (!json)
        std::printf("mf_train: MLP %s, %d epochs, batch %d, %d seeds, train %zu, test %zu, %zu threads%s\n",
                    arch.c_str(), epochs, batch, seeds, train.n, test.n, get_thread_pool().num_threads(),
                    halve_every ? (", step halved every " + std::to_string(halve_every) + " epochs").c_str() : "");

    warm_up_cpu(1.0);
    std::vector<Run> runs;
    for (const std::string& mode : modes) {
        for (int seed = 1; seed <= seeds; ++seed) {
            Run r;
            r.mode = mode;
            r.seed = seed;
            r.weights = nweights;
            std::vector<double> ep_ms;
            const auto t_all = std::chrono::steady_clock::now();
            if (mode == "rr" || mode == "ternary") {
                mf::Config cfg = mode == "rr" ? mf::rr_config(sizes) : mf::ternary_config(sizes);
                cfg.seed = seed;
                cfg.batch = batch;
                for (const auto& kv : overrides) {
                    int* field = kv.first == "thr" ? &cfg.thr : kv.first == "lr_shift" ? &cfg.lr_shift
                               : kv.first == "drop_shift" ? &cfg.drop_shift : kv.first == "abits" ? &cfg.abits
                               : kv.first == "gbits" ? &cfg.gbits : kv.first == "ubits" ? &cfg.ubits
                               : kv.first == "latent_bits" ? &cfg.latent_bits : kv.first == "clip" ? &cfg.clip
                               : kv.first == "leak_shift" ? &cfg.leak_shift
                               : kv.first == "optimizer" ? &cfg.optimizer : kv.first == "lion_b1" ? &cfg.lion_b1
                               : kv.first == "mom_shift" ? &cfg.mom_shift
                               : kv.first == "mean_shift" ? &cfg.mean_shift
                               : nullptr;
                    if (!field) {
                        std::fprintf(stderr, "unknown --set key %s\n", kv.first.c_str());
                        return 2;
                    }
                    *field = kv.second;
                }
                std::unique_ptr<mf::Trainer> tp;
                try {
                    tp = std::make_unique<mf::Trainer>(cfg, train);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "%s\n", e.what());
                    return 2;
                }
                mf::Trainer& t = *tp;
                for (int e = 0; e < epochs; ++e) {
                    if (halve_every) t.set_lr_shift(std::max(0, cfg.lr_shift - e / halve_every));
                    const auto t0 = std::chrono::steady_clock::now();
                    t.train_epoch(train);
                    ep_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                    if (log) {
                        std::printf("    %s seed %d epoch %d: test %.4f |", mode.c_str(), seed, e + 1,
                                    static_cast<double>(t.count_correct(test)) / static_cast<double>(test.n));
                        for (const auto& st : t.stats(test))
                            std::printf(" dens %.2f dead %.2f zero %.2f mean %.1f sh %d |", st.density, st.dead,
                                        st.zero_acts, st.mean_act, st.shift);
                        std::printf("\n");
                    }
                }
                r.accuracy = static_cast<double>(t.count_correct(test)) / static_cast<double>(test.n);
                r.state_bytes = mf::Trainer::state_bytes_per_weight() * nweights;
                r.phases = t.times();
                if (!dump.empty()) {
                    std::ofstream out(dump + "_" + mode + "_seed" + std::to_string(seed) + ".bin", std::ios::binary);
                    for (size_t l = 0; l < t.layers(); ++l)
                        out.write(reinterpret_cast<const char*>(t.latent(l).data()),
                                  static_cast<std::streamsize>(t.latent(l).size() * sizeof(int16_t)));
                }
            } else if (mode == "fp32-hinge" || mode == "fp32-adam") {
                mf::FloatConfig cfg;
                cfg.sizes = sizes;
                cfg.adam = mode == "fp32-adam";
                cfg.seed = seed;
                cfg.batch = batch;
                mf::FloatTrainer t(cfg, train);
                for (int e = 0; e < epochs; ++e) {
                    if (halve_every) t.set_lr_scale(1.0f / static_cast<float>(1 << std::min(e / halve_every, 30)));
                    const auto t0 = std::chrono::steady_clock::now();
                    t.train_epoch(train);
                    ep_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                }
                r.accuracy = static_cast<double>(t.count_correct(test)) / static_cast<double>(test.n);
                r.state_bytes = t.state_bytes_per_weight() * nweights;
                r.fp_ms = t.forward_backward_ms();
            } else {
                std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
                return 2;
            }
            r.train_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
            r.epoch_ms_median = median(ep_ms);
            runs.push_back(r);
            if (!json) {
                std::printf("  %-11s seed %d  test %.4f  train %.2f s  epoch %.1f ms", mode.c_str(), seed, r.accuracy,
                            r.train_s, r.epoch_ms_median);
                if (mode == "rr" || mode == "ternary")
                    std::printf("  (weights %.0f, forward %.0f, backward %.0f, update %.0f ms)", r.phases.weights_ms,
                                r.phases.forward_ms, r.phases.backward_ms, r.phases.update_ms);
                std::printf("\n");
                std::fflush(stdout);
            }
        }
    }

    if (json) {
        std::printf("{\"arch\":\"%s\",\"epochs\":%d,\"batch\":%d,\"halve_every\":%d,\"train\":%zu,\"test\":%zu,"
                    "\"threads\":%zu,\"runs\":[",
                    arch.c_str(), epochs, batch, halve_every, train.n, test.n, get_thread_pool().num_threads());
        for (size_t i = 0; i < runs.size(); ++i) {
            const Run& r = runs[i];
            std::printf("%s{\"mode\":\"%s\",\"seed\":%d,\"accuracy\":%.4f,\"train_s\":%.3f,\"epoch_ms\":%.2f,"
                        "\"state_bytes\":%zu,\"weights\":%zu",
                        i ? "," : "", r.mode.c_str(), r.seed, r.accuracy, r.train_s, r.epoch_ms_median, r.state_bytes,
                        r.weights);
            if (r.mode == "rr" || r.mode == "ternary")
                std::printf(",\"phases_ms\":{\"weights\":%.1f,\"forward\":%.1f,\"backward\":%.1f,\"update\":%.1f}",
                            r.phases.weights_ms, r.phases.forward_ms, r.phases.backward_ms, r.phases.update_ms);
            std::printf("}");
        }
        std::printf("]}\n");
    } else {
        std::printf("\n| mode        | test accuracy (mean, range)   | epoch time (median of seeds) | state per weight |\n");
        std::printf("|-------------|-------------------------------|------------------------------|------------------|\n");
        for (const std::string& mode : modes) {
            std::vector<double> acc, ep;
            size_t sb = 0;
            for (const Run& r : runs)
                if (r.mode == mode) {
                    acc.push_back(r.accuracy);
                    ep.push_back(r.epoch_ms_median);
                    sb = r.state_bytes / r.weights;
                }
            double mean = 0;
            for (double a : acc) mean += a;
            mean /= static_cast<double>(acc.size());
            std::printf("| %-11s | %.4f (%.3f - %.3f)        | %10.1f ms                | %2zu bytes         |\n",
                        mode.c_str(), mean, *std::min_element(acc.begin(), acc.end()),
                        *std::max_element(acc.begin(), acc.end()), median(ep), sb);
        }
    }
    return 0;
}
