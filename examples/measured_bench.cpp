// Measured throughput for the README. Every number printed here is real work:
// each run's output is checked against a reference before its time counts,
// each case runs several times, and the median and range are reported.
// Usage: measured_bench [runs]   (default 5)

#include "softaccelnpu/ops.h"
#include "softaccelnpu/thread_pool.h"
#include "softaccelnpu/tensor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

using namespace softaccelnpu;

namespace {

struct Stats { double median, lo, hi; };

Stats run_timed(int runs, const std::function<void()>& setup, const std::function<void()>& work,
                const std::function<bool()>& verify, bool* all_ok) {
    std::vector<double> secs;
    setup();
    work();  // warmup, not timed
    for (int r = 0; r < runs; ++r) {
        setup();
        auto t0 = std::chrono::steady_clock::now();
        work();
        auto t1 = std::chrono::steady_clock::now();
        if (!verify()) *all_ok = false;
        secs.push_back(std::chrono::duration<double>(t1 - t0).count());
    }
    std::sort(secs.begin(), secs.end());
    return {secs[secs.size() / 2], secs.front(), secs.back()};
}

void report(const char* name, size_t M, size_t N, size_t K, const Stats& s, double unit, const char* unit_name) {
    const double ops = 2.0 * M * N * K;
    std::printf("| %-26s | %4zux%4zux%4zu | %8.2f %s | %6.2f - %6.2f | %8.2f ms |\n",
                name, M, N, K, ops / s.median / unit, unit_name,
                ops / s.hi / unit, ops / s.lo / unit, s.median * 1e3);
}


// Sustained load first, so the CPU leaves its idle clock before timing
// starts. On the shared cloud VM the same kernel still flips between two
// speeds (about 9 ms and 16 ms for INT8 1024^3) from one process to the
// next, so compare paths inside one run (docs/benchmark_checklist.md, item 8).
void warm_up_cpu(double seconds = 1.5) {
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
        get_thread_pool().parallel_for(0, get_thread_pool().num_threads(), [](size_t, size_t) {
            volatile double x = 1.0;
            for (int i = 0; i < 1000000; ++i) x = x * 1.0000001;
        });
    }
}

}  // namespace

int main(int argc, char** argv) {
    const int runs = argc > 1 ? std::max(1, std::atoi(argv[1])) : 5;
    const size_t n = 1024;
    std::printf("SoftAccelNPU measured benchmark: %d runs per case, median (range), %u hardware threads\n\n",
                runs, std::thread::hardware_concurrency());
    std::printf("| %-26s | %-14s | %-13s | %-15s | %-11s |\n", "Kernel", "M x N x K", "Throughput", "Range", "Median time");
    std::printf("|----------------------------|----------------|---------------|-----------------|-------------|\n");

    warm_up_cpu();
    bool ok = true;

    // FP32 tiled AVX2 GEMM
    {
        Tensor A(n, n), B(n, n), C(n, n);
        A.randomize();
        B.randomize();
        const float* a = A.data_as_fp32();
        const float* b = B.data_as_fp32();
        auto verify = [&] {
            const float* c = C.data_as_fp32();
            for (size_t m : {size_t{0}, n / 2, n - 1}) {
                for (size_t col : {size_t{0}, n / 3, n - 1}) {
                    double want = 0.0;
                    for (size_t k = 0; k < n; ++k) want += static_cast<double>(a[m * n + k]) * b[k * n + col];
                    if (std::fabs(c[m * n + col] - want) > 1e-5 * n) return false;
                }
            }
            return true;
        };
        auto s = run_timed(runs, [&] { C.fill(0.0f); }, [&] { GemmOps::gemm_tiled(A, B, C); }, verify, &ok);
        report("FP32 gemm_tiled (AVX2)", n, n, n, s, 1e9, "GFLOPS");
    }

    // INT8 GEMM
    {
        Tensor A(n, n, DataType::INT8), B(n, n, DataType::INT8), C(n, n, DataType::INT32);
        A.randomize();
        B.randomize();
        const int8_t* a = A.data_as_int8();
        const int8_t* b = B.data_as_int8();
        auto verify = [&] {
            const int32_t* c = reinterpret_cast<const int32_t*>(C.data());
            for (size_t m : {size_t{0}, n / 2, n - 1}) {
                for (size_t col : {size_t{0}, n / 3, n - 1}) {
                    int32_t want = 0;
                    for (size_t k = 0; k < n; ++k) want += int32_t{a[m * n + k]} * b[k * n + col];
                    if (c[m * n + col] != want) return false;
                }
            }
            return true;
        };
        auto s = run_timed(runs, [] {}, [&] { GemmOps::gemm_int8(A, B, C); }, verify, &ok);
        report("INT8 gemm_int8 (AVX2)", n, n, n, s, 1e9, "GOPS  ");
    }

    // INT4 path (quantize + INT4 GEMM + dequantize). K stays 256 so the
    // numbers compare with earlier runs.
    {
        const size_t k4 = 256;
        Tensor A(n, k4), B(k4, n), C(n, n);
        for (size_t i = 0; i < A.size(); ++i) A.data_as_fp32()[i] = static_cast<float>(static_cast<int>(i % 15) - 7);
        for (size_t i = 0; i < B.size(); ++i) B.data_as_fp32()[i] = static_cast<float>(static_cast<int>((i * 7) % 15) - 7);
        const float* a = A.data_as_fp32();
        const float* b = B.data_as_fp32();
        auto verify = [&] {  // integer inputs in [-7, 7] make the INT4 path exact
            const float* c = C.data_as_fp32();
            for (size_t m : {size_t{0}, n / 2, n - 1}) {
                for (size_t col : {size_t{0}, n / 3, n - 1}) {
                    double want = 0.0;
                    for (size_t k = 0; k < k4; ++k) want += static_cast<double>(a[m * k4 + k]) * b[k * n + col];
                    if (c[m * n + col] != static_cast<float>(want)) return false;
                }
            }
            return true;
        };
        auto s = run_timed(runs, [] {}, [&] { GemmOps::gemm_extreme(A, B, C); }, verify, &ok);
        report("INT4 gemm_extreme", n, n, k4, s, 1e9, "GOPS  ");
    }

    std::printf("\nOutput check: %s\n", ok ? "all runs matched the reference" : "MISMATCH, numbers above are invalid");
    return ok ? 0 : 1;
}
