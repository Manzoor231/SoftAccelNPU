// npu_lab: runs every GEMM path, old and new, checks each run's output, and
// reports timings. The browser UI (tools/npu_ui) calls this with --json.
//
// Usage: npu_lab [--json] [--runs N] [--size N] [--group NAME]
//   groups: fp32, int8, int4, strassen, sparse, tune, decode, combo, young, ternary, lut
//
// Rules (docs/benchmark_checklist.md): a run counts only if its output
// matches a reference; each case runs N times after a warmup; we report the
// median and range.

#include "softaccelnpu/fastgemm.h"
#include "softaccelnpu/int4_kernel.h"
#include "softaccelnpu/ops.h"
#include "softaccelnpu/thread_pool.h"
#include "softaccelnpu/tensor.h"
#include "../src/kernels/internal_kernels.h"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace softaccelnpu;

namespace {

struct Result {
    std::string group, name, shape, unit, note;
    double ops = 0, median_ms = 0, min_ms = 0, max_ms = 0;
    bool verified = false;
    double max_err = 0;  // largest absolute error over the checked entries (0 for exact paths)
};

std::vector<Result> g_results;
bool g_json = false;

std::mt19937& rng() {
    static std::mt19937 r(2026);
    return r;
}
void fill(std::vector<float>& v) {
    std::uniform_real_distribution<float> d(-1, 1);
    for (auto& x : v) x = d(rng());
}
template <typename T>
void fill_int(std::vector<T>& v, int lo, int hi) {
    std::uniform_int_distribution<int> d(lo, hi);
    for (auto& x : v) x = static_cast<T>(d(rng()));
}

// Times `work` `runs` times after one warmup; `verify` runs after each timed
// run and returns the max error, or a negative value on mismatch.
void bench(const std::string& group, const std::string& name, const std::string& shape, double ops,
           const std::string& unit, int runs, const std::function<void()>& work,
           const std::function<double()>& verify, const std::string& note = "") {
    work();
    std::vector<double> ms;
    bool ok = true;
    double err = 0;
    for (int r = 0; r < runs; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        work();
        auto t1 = std::chrono::steady_clock::now();
        const double e = verify();
        if (e < 0) ok = false;
        err = std::max(err, e);
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    Result res{group, name, shape, unit, note, ops, ms[ms.size() / 2], ms.front(), ms.back(), ok, ok ? err : -1};
    g_results.push_back(res);
    if (!g_json) {
        const double g = ops / (res.median_ms * 1e-3) / 1e9;
        std::printf("| %-8s | %-34s | %-15s | %9.2f %-6s | %8.2f ms | %8.2f - %8.2f | %-8s | %.2e |\n", group.c_str(),
                    name.c_str(), shape.c_str(), g, unit.c_str(), res.median_ms, res.min_ms, res.max_ms,
                    ok ? "ok" : "MISMATCH", res.max_err);
        std::fflush(stdout);
    }
}

std::string sh(size_t m, size_t n, size_t k) {
    return std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k);
}

// Checks `samples` random entries of an FP32 result against a double
// reference. Returns the max error, or -1 if any exceeds tol.
double check_fp32(const float* A, const float* B, const float* C, size_t M, size_t N, size_t K, double tol,
                  int samples = 96) {
    std::mt19937 r(5);
    double worst = 0;
    for (int s = 0; s < samples; ++s) {
        const size_t m = (s == 0) ? M - 1 : r() % M, n = (s == 0) ? N - 1 : r() % N;
        double want = 0;
        for (size_t k = 0; k < K; ++k) want += double(A[m * K + k]) * B[k * N + n];
        worst = std::max(worst, std::fabs(C[m * N + n] - want));
    }
    return worst <= tol ? worst : -1;
}

template <typename T>
double check_int(const T* A, const T* B, const int32_t* C, size_t M, size_t N, size_t K, int samples = 96) {
    std::mt19937 r(5);
    for (int s = 0; s < samples; ++s) {
        const size_t m = (s == 0) ? M - 1 : r() % M, n = (s == 0) ? N - 1 : r() % N;
        int64_t want = 0;
        for (size_t k = 0; k < K; ++k) want += int64_t(A[m * K + k]) * B[k * N + n];
        if (C[m * N + n] != want) return -1;
    }
    return 0;
}

// The INT8 kernel before this change (vpmulld, 8 products per instruction),
// kept here only as the baseline for comparison.
void legacy_int8(const int8_t* A, const int8_t* B, int32_t* C, size_t M, size_t N, size_t K) {
    get_thread_pool().parallel_for(0, M, [&](size_t m0, size_t m1) {
        for (size_t m = m0; m < m1; ++m) {
            size_t n = 0;
            for (; n + 8 <= N; n += 8) {
                __m256i acc = _mm256_setzero_si256();
                for (size_t k = 0; k < K; ++k) {
                    __m256i a = _mm256_set1_epi32(A[m * K + k]);
                    __m256i b = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(&B[k * N + n])));
                    acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(a, b));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&C[m * N + n]), acc);
            }
            for (; n < N; ++n) {
                int32_t acc = 0;
                for (size_t k = 0; k < K; ++k) acc += int32_t(A[m * K + k]) * B[k * N + n];
                C[m * N + n] = acc;
            }
        }
    });
}

// The INT4 kernel before this change: unpacks every nibble inside the
// innermost loop, single-threaded.
void legacy_int4(const uint8_t* Ap, const uint8_t* Bp, int32_t* C, size_t M, size_t N, size_t K) {
    auto nib = [](const uint8_t* p, size_t i) {
        int8_t v = (i % 2 == 0) ? (p[i / 2] & 0x0F) : (p[i / 2] >> 4);
        if (v & 0x08) v = static_cast<int8_t>(v | 0xF0);
        return v;
    };
    std::fill(C, C + M * N, 0);
    for (size_t m = 0; m < M; ++m)
        for (size_t k = 0; k < K; ++k) {
            const int a = nib(Ap, m * K + k);
            for (size_t n = 0; n < N; ++n) C[m * N + n] += a * nib(Bp, k * N + n);
        }
}

void run_fp32(size_t n, int runs) {
    std::vector<float> A(n * n), B(n * n), C(n * n);
    fill(A);
    fill(B);
    const double ops = 2.0 * n * n * n, tol = 1e-5 * n;
    Tensor TA(n, n), TB(n, n), TC(n, n);
    std::memcpy(TA.data_as_fp32(), A.data(), A.size() * 4);
    std::memcpy(TB.data_as_fp32(), B.data(), B.size() * 4);
    Avx2Kernel legacy;  // a kernel object other than the default makes gemm_tiled use the old tile loop
    bench("fp32", "before: tiled, 6x16 only on exact tiles", sh(n, n, n), ops, "GFLOPS", runs,
          [&] { TC.fill(0.0f); GemmOps::gemm_tiled(TA, TB, TC, &legacy); },
          [&] { return check_fp32(A.data(), B.data(), TC.data_as_fp32(), n, n, n, tol); });
    bench("fp32", "after: packed panels, vector tails", sh(n, n, n), ops, "GFLOPS", runs,
          [&] { fast::sgemm(n, n, n, A.data(), n, B.data(), n, C.data(), n, false); },
          [&] { return check_fp32(A.data(), B.data(), C.data(), n, n, n, tol); });
    // Single-token decode shape: one row times a square weight matrix.
    std::vector<float> x(n), y(n);
    fill(x);
    Tensor TX(1, n), TY(1, n);
    std::memcpy(TX.data_as_fp32(), x.data(), n * 4);
    bench("fp32", "before: 1-row (LLM decode) GEMV", sh(1, n, n), 2.0 * n * n, "GFLOPS", runs,
          [&] { TY.fill(0.0f); GemmOps::gemm_tiled(TX, TB, TY, &legacy); },
          [&] { return check_fp32(x.data(), B.data(), TY.data_as_fp32(), 1, n, n, tol, 32); });
    bench("fp32", "after: 1-row (LLM decode) GEMV", sh(1, n, n), 2.0 * n * n, "GFLOPS", runs,
          [&] { fast::sgemm(1, n, n, x.data(), n, B.data(), n, y.data(), n, false); },
          [&] { return check_fp32(x.data(), B.data(), y.data(), 1, n, n, tol, 32); },
          "memory-bound: reads the whole weight matrix for 2 FLOP per weight");
}

void run_int8(size_t n, int runs) {
    std::vector<int8_t> A(n * n), B(n * n);
    std::vector<int32_t> C(n * n);
    fill_int(A, -128, 127);
    fill_int(B, -128, 127);
    const double ops = 2.0 * n * n * n;
    bench("int8", "before: vpmulld, 8 MAC/instr", sh(n, n, n), ops, "GOPS", runs,
          [&] { legacy_int8(A.data(), B.data(), C.data(), n, n, n); },
          [&] { return check_int(A.data(), B.data(), C.data(), n, n, n); });
    bench("int8", "after: packed vpmaddwd, 16 MAC/instr", sh(n, n, n), ops, "GOPS", runs,
          [&] { fast::igemm_s8(n, n, n, A.data(), n, B.data(), n, C.data(), n, false); },
          [&] { return check_int(A.data(), B.data(), C.data(), n, n, n); });
}

void run_int4(size_t n, int runs) {
    const size_t k = n;
    std::vector<int8_t> A(n * k), B(k * n);
    fill_int(A, -8, 7);
    fill_int(B, -8, 7);
    std::vector<uint8_t> Ap((A.size() + 1) / 2), Bp((B.size() + 1) / 2);
    pack_int4(A.data(), Ap.data(), A.size());
    pack_int4(B.data(), Bp.data(), B.size());
    std::vector<int32_t> C(n * n);
    const size_t ns = std::min<size_t>(n, 256);  // the old kernel is too slow for full size
    std::vector<int8_t> as(A.begin(), A.begin() + ns * ns), bs(B.begin(), B.begin() + ns * ns);
    std::vector<uint8_t> asp((as.size() + 1) / 2), bsp((bs.size() + 1) / 2);
    pack_int4(as.data(), asp.data(), as.size());
    pack_int4(bs.data(), bsp.data(), bs.size());
    bench("int4", "before: nibble decode in inner loop", sh(ns, ns, ns), 2.0 * ns * ns * ns, "GOPS", runs,
          [&] { legacy_int4(asp.data(), bsp.data(), C.data(), ns, ns, ns); },
          [&] { return check_int(as.data(), bs.data(), C.data(), ns, ns, ns); },
          "smaller shape: single-threaded scalar");
    bench("int4", "after: unpack once, vpmaddwd", sh(n, n, k), 2.0 * n * n * k, "GOPS", runs,
          [&] { fast::igemm_s4(n, n, k, Ap.data(), Bp.data(), C.data(), false); },
          [&] { return check_int(A.data(), B.data(), C.data(), n, n, k); });
}

void run_strassen(size_t n, int runs) {
    std::vector<float> A(n * n), B(n * n), C(n * n);
    fill(A);
    fill(B);
    const double ops = 2.0 * n * n * n;  // classical count, so rates compare directly
    const double tol = 1e-5 * n * 16;
    bench("strassen", "fp32 classical (packed)", sh(n, n, n), ops, "GFLOPS*", runs,
          [&] { fast::sgemm(n, n, n, A.data(), n, B.data(), n, C.data(), n, false); },
          [&] { return check_fp32(A.data(), B.data(), C.data(), n, n, n, tol); });
    for (int L : {1, 2}) {
        bench("strassen", "fp32 Strassen-Winograd, " + std::to_string(L) + " level", sh(n, n, n), ops, "GFLOPS*",
              runs, [&] { fast::sgemm_strassen(n, n, n, A.data(), n, B.data(), n, C.data(), n, L, 256); },
              [&] { return check_fp32(A.data(), B.data(), C.data(), n, n, n, tol); },
              "error column: max abs error vs double on sampled entries");
    }
    std::vector<int8_t> a(n * n), b(n * n);
    std::vector<int32_t> c(n * n);
    fill_int(a, -128, 127);
    fill_int(b, -128, 127);
    bench("strassen", "int8 classical (vpmaddwd)", sh(n, n, n), ops, "GOPS*", runs,
          [&] { fast::igemm_s8(n, n, n, a.data(), n, b.data(), n, c.data(), n, false); },
          [&] { return check_int(a.data(), b.data(), c.data(), n, n, n); });
    for (int L : {1, 2}) {
        bench("strassen", "int8 Strassen-Winograd, " + std::to_string(L) + " level (exact)", sh(n, n, n), ops,
              "GOPS*", runs, [&] { fast::igemm_strassen_s8(n, n, n, a.data(), b.data(), c.data(), L, 256); },
              [&] { return check_int(a.data(), b.data(), c.data(), n, n, n); });
    }
}

void run_sparse(size_t n, int runs) {
    const size_t M = 256, K = n, N = n, b = 64, nb = n / b;
    std::vector<float> X(M * K), W(K * N), Y(M * N);
    fill(X);
    fill(W);
    bench("sparse", "dense baseline", sh(M, N, K), 2.0 * M * N * K, "GFLOPS*", runs,
          [&] { fast::sgemm(M, N, K, X.data(), K, W.data(), N, Y.data(), N, false); },
          [&] { return check_fp32(X.data(), W.data(), Y.data(), M, N, K, 1e-5 * K); });
    for (size_t d : {nb / 4, nb / 8}) {
        if (d < 2) continue;
        auto mask = fast::random_regular_bipartite_mask(nb, d, 1);
        const double s2 = fast::second_singular_value(mask, nb);
        std::vector<float> Wm(W);
        for (size_t i = 0; i < nb; ++i)
            for (size_t j = 0; j < nb; ++j)
                if (!mask[i * nb + j])
                    for (size_t r = 0; r < b; ++r) std::fill_n(&Wm[(i * b + r) * N + j * b], b, 0.0f);
        auto S = fast::make_block_sparse(W.data(), K, N, b, mask);
        char note[160];
        std::snprintf(note, sizeof note, "%zu of %zu blocks per column; lambda2 = %.2f, Ramanujan bound 2*sqrt(d-1) = %.2f",
                      d, nb, s2, 2 * std::sqrt(double(d - 1)));
        bench("sparse", "Ramanujan-graph block mask, density 1/" + std::to_string(nb / d), sh(M, N, K),
              2.0 * M * N * K, "GFLOPS*", runs, [&] { fast::sgemm_block_sparse(M, X.data(), K, S, Y.data(), N); },
              [&] { return check_fp32(X.data(), Wm.data(), Y.data(), M, N, K, 1e-5 * K); }, note);
    }
}


// Highly composite numbers vs powers of two as cache-block sizes. A short
// verified search per family (3 runs each), then the winners and the
// default are re-measured with the full run count, interleaved.
void run_tune(size_t n, int runs) {
    std::vector<float> A(n * n), B(n * n), C(n * n);
    fill(A);
    fill(B);
    const double ops = 2.0 * n * n * n, tol = 1e-5 * n;
    const fast::SgemmBlocking saved = fast::get_sgemm_blocking();
    auto time_cfg = [&](const fast::SgemmBlocking& b, int reps) {
        fast::set_sgemm_blocking(b);
        fast::sgemm(n, n, n, A.data(), n, B.data(), n, C.data(), n, false);
        std::vector<double> ms;
        for (int r = 0; r < reps; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            fast::sgemm(n, n, n, A.data(), n, B.data(), n, C.data(), n, false);
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        return check_fp32(A.data(), B.data(), C.data(), n, n, n, tol) < 0 ? 1e30 : ms[ms.size() / 2];
    };
    struct Family { const char* name; std::vector<size_t> kc, mc; };
    const Family fams[] = {
        {"powers of two", {128, 256, 512}, {48, 96, 192, 384}},             // mc = 6 * 2^j (mc must be a multiple of 6)
        {"highly composite", {120, 240, 360, 720}, {60, 120, 180, 240, 360}},
    };
    fast::SgemmBlocking best[2];
    for (int f = 0; f < 2; ++f) {
        double best_ms = 1e30;
        for (size_t kc : fams[f].kc)
            for (size_t mc : fams[f].mc) {
                const fast::SgemmBlocking b{mc, kc, saved.nc};
                const double t = time_cfg(b, 3);
                if (t < best_ms) { best_ms = t; best[f] = b; }
            }
    }
    auto label = [](const char* fam, const fast::SgemmBlocking& b) {
        return std::string(fam) + ": mc " + std::to_string(b.mc) + ", kc " + std::to_string(b.kc);
    };
    const fast::SgemmBlocking cfgs[3] = {saved, best[0], best[1]};
    const std::string names[3] = {label("default", saved), label("best power of two", best[0]),
                                  label("best highly composite", best[1])};
    for (int c = 0; c < 3; ++c) {
        bench("tune", names[c], sh(n, n, n), ops, "GFLOPS", runs,
              [&] { fast::set_sgemm_blocking(cfgs[c]); fast::sgemm(n, n, n, A.data(), n, B.data(), n, C.data(), n, false); },
              [&] { return check_fp32(A.data(), B.data(), C.data(), n, n, n, tol); },
              c == 0 ? "" : "picked by a 3-run verified search over the family; nc fixed at 3072");
    }
    fast::set_sgemm_blocking(saved);
}

// LLM decode: one or a few activation rows times a large weight matrix.
// Every weight is read once per token, so bytes per weight decide the speed.
void run_decode(size_t n, int runs) {
    const size_t K = n, N = n;
    std::vector<float> Wf(K * N), xf(4 * K), yf(4 * N);
    std::vector<int8_t> W8(K * N), W4(K * N), x8(4 * K);
    std::vector<int32_t> y(4 * N);
    fill(Wf);
    fill(xf);
    fill_int(W8, -128, 127);
    fill_int(W4, -8, 7);
    fill_int(x8, -128, 127);
    std::vector<uint8_t> W4p((W4.size() + 1) / 2);
    pack_int4(W4.data(), W4p.data(), W4.size());
    const auto W4f = fast::pack_int4_weights(W4.data(), K, N, N);
    char note[160];
    for (size_t M : {size_t{1}, size_t{4}}) {
        const double ops = 2.0 * M * K * N;
        const std::string shape = sh(M, N, K);
        std::snprintf(note, sizeof note, "weights %.0f MB", K * N * 4 / 1e6);
        bench("decode", "fp32 weights, packed sgemm path", shape, ops, "GOPS", runs,
              [&] { fast::sgemm(M, N, K, xf.data(), K, Wf.data(), N, yf.data(), N, false); },
              [&] { return check_fp32(xf.data(), Wf.data(), yf.data(), M, N, K, 1e-5 * K, 32); }, note);
        std::snprintf(note, sizeof note, "weights %.0f MB", K * N / 1e6);
        bench("decode", "int8 weights, igemm_s8", shape, ops, "GOPS", runs,
              [&] { fast::igemm_s8(M, N, K, x8.data(), K, W8.data(), N, y.data(), N, false); },
              [&] { return check_int(x8.data(), W8.data(), y.data(), M, N, K, 32); }, note);
        if (M == 1) {
            std::vector<int8_t> x1(x8.begin(), x8.begin() + K);
            std::vector<uint8_t> x1p((K + 1) / 2);
            std::vector<int8_t> x4(K);
            for (size_t k = 0; k < K; ++k) x4[k] = static_cast<int8_t>(std::max(-8, std::min(7, x1[k] / 16)));
            pack_int4(x4.data(), x1p.data(), K);
            bench("decode", "before: int4 igemm_s4 (unpacks every call)", shape, ops, "GOPS", runs,
                  [&] { fast::igemm_s4(1, N, K, x1p.data(), W4p.data(), y.data(), false); },
                  [&] { return check_int(x4.data(), W4.data(), y.data(), 1, N, K, 32); },
                  "int4 activations too; the old path re-expands all weights to int8 each call");
        }
        std::snprintf(note, sizeof note, "weights %.0f MB, kept 4-bit; offset nibbles + vpmaddubsw", K * N / 2e6);
        bench("decode", "int4 weights, fused gemm_s8s4", shape, ops, "GOPS", runs,
              [&] { fast::gemm_s8s4(M, x8.data(), K, W4f, y.data(), N); },
              [&] { return check_int(x8.data(), W4.data(), y.data(), M, N, K, 32); }, note);
    }
}

// Ramanujan-graph sparsity combined with 4-bit weights, and the load-balance
// question: a d-regular mask gives every block column the same work, while a
// random mask of the same density does not.
void run_combo(size_t n, int runs) {
    const size_t K = n, N = n, b = 64, nb = n / b, M = 1;
    std::vector<int8_t> W(K * N), x(M * K);
    std::vector<int32_t> y(M * N);
    fill_int(W, -8, 7);
    fill_int(x, -128, 127);
    const auto Wd = fast::pack_int4_weights(W.data(), K, N, N);
    bench("combo", "int4 dense decode", sh(M, N, K), 2.0 * M * N * K, "GOPS*", runs,
          [&] { fast::gemm_s8s4(M, x.data(), K, Wd, y.data(), N); },
          [&] { return check_int(x.data(), W.data(), y.data(), M, N, K, 32); });
    for (size_t d : {nb / 4, nb / 8}) {
        if (d < 2) continue;
        const auto reg = fast::random_regular_bipartite_mask(nb, d, 3);
        const auto ber = fast::random_bernoulli_mask(nb, double(d) / nb, 3);
        for (int which = 0; which < 2; ++which) {
            const auto& mask = which == 0 ? reg : ber;
            size_t lo = SIZE_MAX, hi = 0, total = 0;
            for (size_t j = 0; j < nb; ++j) {
                size_t c = 0;
                for (size_t i = 0; i < nb; ++i) c += mask[i * nb + j];
                lo = std::min(lo, c); hi = std::max(hi, c); total += c;
            }
            std::vector<int8_t> Wm(W);
            for (size_t i = 0; i < nb; ++i)
                for (size_t j = 0; j < nb; ++j)
                    if (!mask[i * nb + j])
                        for (size_t r = 0; r < b; ++r) std::fill_n(&Wm[(i * b + r) * N + j * b], b, int8_t{0});
            const auto S = fast::make_block_sparse_int4(W.data(), K, N, b, mask);
            for (auto sched : {fast::Schedule::Contiguous, fast::Schedule::Balanced}) {
                if (which == 0 && sched == fast::Schedule::Balanced) continue;  // identical for a regular mask
                char note[200];
                std::snprintf(note, sizeof note, "%zu blocks stored of %zu; blocks per column %zu to %zu%s", total,
                              nb * nb, lo, hi, which == 0 ? "; Ramanujan bound checked in tests" : "");
                const std::string name = std::string(which == 0 ? "Ramanujan mask" : "random mask") + " int4, density 1/" +
                                         std::to_string(nb / d) +
                                         (which == 1 ? (sched == fast::Schedule::Balanced ? ", balanced split" : ", even split") : "");
                bench("combo", name, sh(M, N, K), 2.0 * M * N * K, "GOPS*", runs,
                      [&] { fast::gemm_s8s4_block_sparse(M, x.data(), K, S, y.data(), N, sched); },
                      [&] { return check_int(x.data(), Wm.data(), y.data(), M, N, K, 32); }, note);
            }
        }
    }
}


// Young-diagram (staircase) weights vs a scattered block mask of the same
// density, for prefill (256 rows) and decode (1 row).
void run_young(size_t n, int runs) {
    const size_t K = n, N = n, b = 64, nb = n / b;
    std::vector<float> W(K * N);
    fill(W);
    // A staircase of density 1/4: block column j keeps a prefix that shrinks
    // linearly from 1/2 of K to nearly 0, rounded to whole blocks (a partition).
    std::vector<uint32_t> kprefix(nb);
    size_t kept_blocks = 0;
    for (size_t j = 0; j < nb; ++j) {
        const size_t blocks = std::max<size_t>(1, static_cast<size_t>((nb / 2.0) * (1.0 - double(j) / nb) + 0.5));
        kprefix[j] = static_cast<uint32_t>(blocks * b);
        kept_blocks += blocks;
    }
    // The same number of blocks, scattered: a regular (Ramanujan) mask.
    const size_t d = std::max<size_t>(1, kept_blocks / nb);
    // Trim the staircase to exactly d * nb blocks, keeping it non-increasing.
    while (kept_blocks > d * nb) {
        for (size_t j = 0; j < nb && kept_blocks > d * nb; ++j)
            if (kprefix[j] > b && (j + 1 == nb || kprefix[j] - b >= kprefix[j + 1])) {
                kprefix[j] -= static_cast<uint32_t>(b);
                --kept_blocks;
            }
    }
    const auto mask = fast::random_regular_bipartite_mask(nb, d, 5);
    const auto S = fast::make_block_sparse(W.data(), K, N, b, mask);
    std::vector<float> Wy(W), Wr(W);
    for (size_t k = 0; k < K; ++k)
        for (size_t c = 0; c < N; ++c) {
            if (k >= kprefix[c / b]) Wy[k * N + c] = 0.0f;
            if (!mask[(k / b) * nb + c / b]) Wr[k * N + c] = 0.0f;
        }
    for (size_t M : {size_t{256}, size_t{1}}) {
        std::vector<float> X(M * K), Y(M * N);
        fill(X);
        const double ops = 2.0 * M * N * K;
        const double tol = 1e-5 * K;
        char note[160];
        bench("young", "dense", sh(M, N, K), ops, "GFLOPS*", runs,
              [&] { fast::sgemm(M, N, K, X.data(), K, W.data(), N, Y.data(), N, false); },
              [&] { return check_fp32(X.data(), W.data(), Y.data(), M, N, K, tol, 32); });
        std::snprintf(note, sizeof note, "%zu of %zu blocks, scattered, gathered per column", d * nb, nb * nb);
        bench("young", "Ramanujan block mask", sh(M, N, K), ops, "GFLOPS*", runs,
              [&] { fast::sgemm_block_sparse(M, X.data(), K, S, Y.data(), N); },
              [&] { return check_fp32(X.data(), Wr.data(), Y.data(), M, N, K, tol, 32); }, note);
        std::snprintf(note, sizeof note, "%zu of %zu blocks as a Young diagram; contiguous prefixes, no gather", kept_blocks,
                      nb * nb);
        for (auto sched : {fast::Schedule::Contiguous, fast::Schedule::Balanced}) {
            bench("young", std::string("Young diagram (staircase), ") + (sched == fast::Schedule::Balanced ? "balanced split" : "even split"),
                  sh(M, N, K), ops, "GFLOPS*", runs,
                  [&] { fast::sgemm_staircase(M, X.data(), K, W.data(), N, N, kprefix, b, Y.data(), N, sched); },
                  [&] { return check_fp32(X.data(), Wy.data(), Y.data(), M, N, K, tol, 32); }, note);
        }
    }
}


// Multiplication-free layer product: ternary weights, int8 activations,
// vpsignw + vpaddw only, against FP32 and INT8 kernels on the same shape.
void run_ternary(size_t n, int runs) {
    const size_t M = 256, K = n, N = n;
    std::vector<float> Xf(M * K), Wf(K * N), Yf(M * N);
    std::vector<int8_t> X8(M * K), W8(K * N), Wt(K * N);
    std::vector<int32_t> Y(M * N);
    fill(Xf);
    fill(Wf);
    fill_int(X8, -128, 127);
    fill_int(W8, -128, 127);
    fill_int(Wt, -1, 1);
    const double ops = 2.0 * M * N * K;
    char note[160];
    std::snprintf(note, sizeof note, "weights %.1f MB at 32 bits", K * N * 4 / 1e6);
    bench("ternary", "fp32 (vfmadd)", sh(M, N, K), ops, "GOPS", runs,
          [&] { fast::sgemm(M, N, K, Xf.data(), K, Wf.data(), N, Yf.data(), N, false); },
          [&] { return check_fp32(Xf.data(), Wf.data(), Yf.data(), M, N, K, 1e-5 * K); }, note);
    std::snprintf(note, sizeof note, "weights %.1f MB at 8 bits", K * N / 1e6);
    bench("ternary", "int8 (vpmaddwd)", sh(M, N, K), ops, "GOPS", runs,
          [&] { fast::igemm_s8(M, N, K, X8.data(), K, W8.data(), N, Y.data(), N, false); },
          [&] { return check_int(X8.data(), W8.data(), Y.data(), M, N, K); }, note);
    const auto packed = fast::pack_ternary_base3(Wt.data(), Wt.size());
    std::snprintf(note, sizeof note, "no multiply instruction; weights %.2f MB stored base-3 (1.6 bits)", packed.size() / 1e6);
    bench("ternary", "ternary, multiplication-free (vpsignw)", sh(M, N, K), ops, "GOPS", runs,
          [&] { fast::gemm_ternary(M, N, K, X8.data(), K, Wt.data(), N, Y.data(), N); },
          [&] { return check_int(X8.data(), Wt.data(), Y.data(), M, N, K); }, note);
}

// Rogers-Ramanujan gap weights through the table-lookup kernel: 4 weights per
// vpshufb, no multiply instruction. Weights come from the same DP projection
// the trainer uses (density about 40%), activations are 6-bit as in training.
std::vector<int8_t> random_rr_weights(size_t K, size_t N, int thr) {
    std::vector<int16_t> L(K * N);
    std::mt19937 r(11);
    std::uniform_int_distribution<int> d(-2048, 2047);
    for (auto& v : L) v = static_cast<int16_t>(d(r));
    std::vector<int8_t> W(K * N);
    fast::project_rr(L.data(), K, N, thr, W.data());
    return W;
}

void run_lut(size_t n, int runs) {
    char note[200];
    {   // batched: training and prefill shape
        const size_t M = 256, K = n, N = n;
        std::vector<float> Xf(M * K), Wf(K * N), Yf(M * N);
        std::vector<int8_t> X8(M * K), X6(M * K), W8(K * N), Wt(K * N);
        std::vector<int32_t> Y(M * N);
        fill(Xf);
        fill(Wf);
        fill_int(X8, -128, 127);
        fill_int(X6, -63, 63);
        fill_int(W8, -128, 127);
        fill_int(Wt, -1, 1);
        const auto Wr = random_rr_weights(K, N, 256);
        const auto P = fast::pack_rr_weights(Wr.data(), K, N, N);
        size_t nnz = 0;
        for (int8_t w : Wr) nnz += w != 0;
        const double ops = 2.0 * M * N * K;
        std::snprintf(note, sizeof note, "weights %.1f MB at 32 bits", K * N * 4 / 1e6);
        bench("lut", "fp32 (vfmadd)", sh(M, N, K), ops, "GOPS", runs,
              [&] { fast::sgemm(M, N, K, Xf.data(), K, Wf.data(), N, Yf.data(), N, false); },
              [&] { return check_fp32(Xf.data(), Wf.data(), Yf.data(), M, N, K, 1e-5 * K); }, note);
        std::snprintf(note, sizeof note, "weights %.1f MB at 8 bits", K * N / 1e6);
        bench("lut", "int8 (vpmaddwd)", sh(M, N, K), ops, "GOPS", runs,
              [&] { fast::igemm_s8(M, N, K, X8.data(), K, W8.data(), N, Y.data(), N, false); },
              [&] { return check_int(X8.data(), W8.data(), Y.data(), M, N, K); }, note);
        bench("lut", "ternary, no multiply (vpsignw)", sh(M, N, K), ops, "GOPS", runs,
              [&] { fast::gemm_ternary(M, N, K, X8.data(), K, Wt.data(), N, Y.data(), N); },
              [&] { return check_int(X8.data(), Wt.data(), Y.data(), M, N, K); },
              "repacks weights to int16 on every call");
        std::snprintf(note, sizeof note,
                      "no multiply; 4 weights per lookup; codes %.2f MB (2 bits), file 1.03 bits; density %.0f%%",
                      P.codes.size() / 1e6, 100.0 * nnz / Wr.size());
        bench("lut", "RR gap weights, table lookup (vpshufb)", sh(M, N, K), ops, "GOPS", runs,
              [&] { fast::gemm_rr_lut(M, X6.data(), K, P, Y.data(), N); },
              [&] { return check_int(X6.data(), Wr.data(), Y.data(), M, N, K); }, note);
    }
    {   // one token: LLM decode shape
        const size_t K = 2 * n, N = 2 * n;
        std::vector<float> Wf(K * N), xf(K), yf(N);
        std::vector<int8_t> W4(K * N), x8(K), x6(K);
        std::vector<int32_t> y(N);
        fill(Wf);
        fill(xf);
        fill_int(W4, -8, 7);
        fill_int(x8, -128, 127);
        fill_int(x6, -63, 63);
        const auto W4f = fast::pack_int4_weights(W4.data(), K, N, N);
        const auto Wr = random_rr_weights(K, N, 256);
        const auto P = fast::pack_rr_weights(Wr.data(), K, N, N);
        const double ops = 2.0 * K * N;
        std::snprintf(note, sizeof note, "weights %.0f MB", K * N * 4 / 1e6);
        bench("lut", "decode: fp32 weights (sgemm small-M)", sh(1, N, K), ops, "GOPS", runs,
              [&] { fast::sgemm(1, N, K, xf.data(), K, Wf.data(), N, yf.data(), N, false); },
              [&] { return check_fp32(xf.data(), Wf.data(), yf.data(), 1, N, K, 1e-5 * K, 32); }, note);
        std::snprintf(note, sizeof note, "weights %.1f MB; vpmaddubsw", K * N / 2e6);
        bench("lut", "decode: int4 weights (gemm_s8s4)", sh(1, N, K), ops, "GOPS", runs,
              [&] { fast::gemm_s8s4(1, x8.data(), K, W4f, y.data(), N); },
              [&] { return check_int(x8.data(), W4.data(), y.data(), 1, N, K, 32); }, note);
        std::snprintf(note, sizeof note, "no multiply; codes %.1f MB", P.codes.size() / 1e6);
        bench("lut", "decode: RR gap weights (vpshufb)", sh(1, N, K), ops, "GOPS", runs,
              [&] { fast::gemm_rr_lut(1, x6.data(), K, P, y.data(), N); },
              [&] { return check_int(x6.data(), Wr.data(), y.data(), 1, N, K, 32); }, note);
    }
}

std::string cpu_name() {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("model name", 0) == 0) return line.substr(line.find(':') + 2);
    const char* env = std::getenv("PROCESSOR_IDENTIFIER");  // Windows
    return env ? env : "unknown";
}

std::string esc(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        o += c;
    }
    return o;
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
    int runs = 5;
    size_t size = 1024;
    std::string group = "all";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--json") g_json = true;
        else if (a == "--runs" && i + 1 < argc) runs = std::max(1, std::atoi(argv[++i]));
        else if (a == "--size" && i + 1 < argc) size = std::max(64, std::atoi(argv[++i])) / 64 * 64;
        else if (a == "--group" && i + 1 < argc) group = argv[++i];
    }
    if (!g_json) {
        std::printf("npu_lab: %s, %u threads, %d runs, size %zu\n", cpu_name().c_str(),
                    std::thread::hardware_concurrency(), runs, size);
        std::printf("* = classical 2n^3 operation count divided by time, so paths that do less work show as faster\n\n");
        std::printf("| group    | path                               | shape           | rate             | median      | range (ms)          | output   | max err  |\n");
        std::printf("|----------|------------------------------------|-----------------|------------------|-------------|---------------------|----------|----------|\n");
    }
    warm_up_cpu();
    auto want = [&](const char* g) { return group == "all" || group == g; };
    if (want("fp32")) run_fp32(size, runs);
    if (want("int8")) run_int8(size, runs);
    if (want("int4")) run_int4(size, runs);
    if (want("strassen")) run_strassen(size * 2, runs);
    if (want("sparse")) run_sparse(size * 2, runs);
    if (want("tune")) run_tune(size, runs);
    if (want("decode")) run_decode(size * 4, runs);
    if (want("combo")) run_combo(size * 4, runs);
    if (want("young")) run_young(size * 2, runs);
    if (want("ternary")) run_ternary(size * 2, runs);
    if (want("lut")) run_lut(size * 2, runs);

    bool all_ok = true;
    for (auto& r : g_results) all_ok &= r.verified;
    if (g_json) {
        char date[32];
        std::time_t t = std::time(nullptr);
        std::strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&t));
        std::printf("{\"cpu\":\"%s\",\"threads\":%u,\"runs\":%d,\"size\":%zu,\"date\":\"%s\",\"all_verified\":%s,\"results\":[",
                    esc(cpu_name()).c_str(), std::thread::hardware_concurrency(), runs, size, date,
                    all_ok ? "true" : "false");
        for (size_t i = 0; i < g_results.size(); ++i) {
            const Result& r = g_results[i];
            std::printf("%s{\"group\":\"%s\",\"name\":\"%s\",\"shape\":\"%s\",\"unit\":\"%s\",\"rate\":%.3f,"
                        "\"median_ms\":%.4f,\"min_ms\":%.4f,\"max_ms\":%.4f,\"verified\":%s,\"max_err\":%.3e,\"note\":\"%s\"}",
                        i ? "," : "", esc(r.group).c_str(), esc(r.name).c_str(), r.shape.c_str(), r.unit.c_str(),
                        r.ops / (r.median_ms * 1e-3) / 1e9, r.median_ms, r.min_ms, r.max_ms,
                        r.verified ? "true" : "false", r.max_err, esc(r.note).c_str());
        }
        std::printf("]}\n");
    } else {
        std::printf("\nOutput check: %s\n", all_ok ? "every timed run matched the reference" : "MISMATCH, numbers above are invalid");
    }
    return all_ok ? 0 : 1;
}
