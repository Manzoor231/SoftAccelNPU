// Differential tests: every optimized kernel is compared against a plain
// reference computed here, on random data and on shapes that hit tile tails.
// Any optimized path that disagrees with the reference fails the test run.

#include "softaccelnpu/ops.h"
#include "softaccelnpu/tensor.h"
#include "softaccelnpu/int4_kernel.h"
#include "softaccelnpu/fastgemm.h"
#include "../src/kernels/internal_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace softaccelnpu;

namespace {

int g_failures = 0;
int g_checks = 0;
bool g_verbose = false;  // -v prints passing checks too (the browser UI uses it)

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL: %s\n", what.c_str());
    } else if (g_verbose) {
        std::printf("PASS: %s\n", what.c_str());
    }
}

struct Shape { size_t M, N, K; };

// Shapes chosen to hit: single elements, the 6x16 micro-tile exactly, partial
// micro-tiles in M and N, K crossing the KC=256 block, N crossing NC=512, and
// widths that are not multiples of the 8-lane AVX2 vector.
const Shape kShapes[] = {
    {1, 1, 1}, {1, 8, 3}, {6, 16, 1}, {6, 16, 37}, {7, 13, 5},
    {13, 17, 19}, {37, 45, 29}, {64, 64, 64}, {130, 150, 270},
    {5, 520, 9}, {33, 9, 300},
};

std::string shape_str(const Shape& s) {
    return std::to_string(s.M) + "x" + std::to_string(s.N) + "x" + std::to_string(s.K);
}

std::mt19937& rng() {
    static std::mt19937 gen(1234);
    return gen;
}

void fill_fp32(float* p, size_t n) {
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) p[i] = d(rng());
}

void fill_int(int8_t* p, size_t n, int lo, int hi) {
    std::uniform_int_distribution<int> d(lo, hi);
    for (size_t i = 0; i < n; ++i) p[i] = static_cast<int8_t>(d(rng()));
}

std::vector<double> ref_gemm_fp32(const float* A, const float* B, size_t M, size_t N, size_t K) {
    std::vector<double> C(M * N, 0.0);
    for (size_t m = 0; m < M; ++m)
        for (size_t k = 0; k < K; ++k)
            for (size_t n = 0; n < N; ++n)
                C[m * N + n] += static_cast<double>(A[m * K + k]) * B[k * N + n];
    return C;
}

std::vector<int32_t> ref_gemm_int(const int8_t* A, const int8_t* B, size_t M, size_t N, size_t K) {
    std::vector<int32_t> C(M * N, 0);
    for (size_t m = 0; m < M; ++m)
        for (size_t k = 0; k < K; ++k)
            for (size_t n = 0; n < N; ++n)
                C[m * N + n] += static_cast<int32_t>(A[m * K + k]) * B[k * N + n];
    return C;
}

// FP32 results differ from the double reference only by rounding. The bound
// scales with K because each output is a K-term sum of products in [-1, 1].
bool close_fp32(const float* got, const std::vector<double>& want, size_t K, std::string* where) {
    const double tol = 1e-5 * static_cast<double>(K) + 1e-6;
    for (size_t i = 0; i < want.size(); ++i) {
        if (!(std::fabs(got[i] - want[i]) <= tol)) {
            *where = "index " + std::to_string(i) + ": got " + std::to_string(got[i]) +
                     ", want " + std::to_string(want[i]);
            return false;
        }
    }
    return true;
}

bool equal_int(const int32_t* got, const std::vector<int32_t>& want, std::string* where) {
    for (size_t i = 0; i < want.size(); ++i) {
        if (got[i] != want[i]) {
            *where = "index " + std::to_string(i) + ": got " + std::to_string(got[i]) +
                     ", want " + std::to_string(want[i]);
            return false;
        }
    }
    return true;
}

void test_gemm_tiled_fp32() {
    for (const Shape& s : kShapes) {
        Tensor A(s.M, s.K), B(s.K, s.N), C(s.M, s.N);
        fill_fp32(A.data_as_fp32(), A.size());
        fill_fp32(B.data_as_fp32(), B.size());
        C.fill(0.0f);
        GemmOps::gemm_tiled(A, B, C);
        auto want = ref_gemm_fp32(A.data_as_fp32(), B.data_as_fp32(), s.M, s.N, s.K);
        std::string where;
        { bool ok_ = close_fp32(C.data_as_fp32(), want, s.K, &where);
        check(ok_, "gemm_tiled fp32 " + shape_str(s) + " " + where); }
    }
}

void test_gemm_tiled_large_square() {
    // 1024^3: large enough to use every thread and several cache blocks.
    const size_t n = 1024;
    Tensor A(n, n), B(n, n), C(n, n);
    fill_fp32(A.data_as_fp32(), A.size());
    fill_fp32(B.data_as_fp32(), B.size());
    C.fill(0.0f);
    GemmOps::gemm_tiled(A, B, C);
    // Spot-check rows spread across every thread's chunk.
    const float* a = A.data_as_fp32();
    const float* b = B.data_as_fp32();
    const float* c = C.data_as_fp32();
    bool ok = true;
    std::string where;
    for (size_t m : {size_t{0}, size_t{311}, size_t{777}, n - 1}) {
        for (size_t col : {size_t{0}, size_t{15}, size_t{500}, n - 1}) {
            double want = 0.0;
            for (size_t k = 0; k < n; ++k) want += static_cast<double>(a[m * n + k]) * b[k * n + col];
            if (!(std::fabs(c[m * n + col] - want) <= 1e-5 * n)) {
                ok = false;
                where = "(" + std::to_string(m) + "," + std::to_string(col) + ")";
            }
        }
    }
    check(ok, "gemm_tiled fp32 1024^3 " + where);
}

void test_scalar_kernel_matches_avx2() {
    for (const Shape& s : kShapes) {
        std::vector<float> A(s.M * s.K), B(s.K * s.N), C1(s.M * s.N, 0.0f), C2(s.M * s.N, 0.0f);
        fill_fp32(A.data(), A.size());
        fill_fp32(B.data(), B.size());
        ScalarKernel scalar;
        Avx2Kernel avx2;
        scalar.gemm(A.data(), B.data(), C1.data(), s.M, s.N, s.K, s.K, s.N, s.N);
        avx2.gemm(A.data(), B.data(), C2.data(), s.M, s.N, s.K, s.K, s.N, s.N);
        auto want = ref_gemm_fp32(A.data(), B.data(), s.M, s.N, s.K);
        std::string where;
        { bool ok_ = close_fp32(C1.data(), want, s.K, &where);
        check(ok_, "ScalarKernel " + shape_str(s) + " " + where); }
        { bool ok_ = close_fp32(C2.data(), want, s.K, &where);
        check(ok_, "Avx2Kernel " + shape_str(s) + " " + where); }
    }
}

void test_gemm_int8() {
    for (const Shape& s : kShapes) {
        Tensor A(s.M, s.K, DataType::INT8), B(s.K, s.N, DataType::INT8), C(s.M, s.N, DataType::INT32);
        fill_int(A.data_as_int8(), A.size(), -127, 127);
        fill_int(B.data_as_int8(), B.size(), -127, 127);
        GemmOps::gemm_int8(A, B, C);
        auto want = ref_gemm_int(A.data_as_int8(), B.data_as_int8(), s.M, s.N, s.K);
        std::string where;
        { bool ok_ = equal_int(reinterpret_cast<const int32_t*>(C.data()), want, &where);
        check(ok_, "gemm_int8 " + shape_str(s) + " " + where); }
    }
}

void test_int4_pack_roundtrip() {
    for (size_t count : {size_t{1}, size_t{2}, size_t{15}, size_t{16}, size_t{257}}) {
        std::vector<int8_t> src(count), back(count);
        for (size_t i = 0; i < count; ++i) src[i] = static_cast<int8_t>(static_cast<int>(i % 16) - 8);
        std::vector<uint8_t> packed((count + 1) / 2);
        pack_int4(src.data(), packed.data(), count);
        unpack_int4_to_int8(packed.data(), back.data(), count);
        check(src == back, "int4 pack/unpack round trip, count " + std::to_string(count));
    }
}

void test_gemm_int4() {
    for (const Shape& s : kShapes) {
        std::vector<int8_t> A(s.M * s.K), B(s.K * s.N);
        fill_int(A.data(), A.size(), -8, 7);
        fill_int(B.data(), B.size(), -8, 7);
        std::vector<uint8_t> Ap((A.size() + 1) / 2), Bp((B.size() + 1) / 2);
        pack_int4(A.data(), Ap.data(), A.size());
        pack_int4(B.data(), Bp.data(), B.size());
        std::vector<int32_t> C(s.M * s.N, 0);
        Int4Avx2Kernel kernel;
        kernel.gemm_int4(Ap.data(), Bp.data(), C.data(), s.M, s.N, s.K, s.K, s.N, s.N);
        auto want = ref_gemm_int(A.data(), B.data(), s.M, s.N, s.K);
        std::string where;
        { bool ok_ = equal_int(C.data(), want, &where);
        check(ok_, "gemm_int4 " + shape_str(s) + " " + where); }
    }
}

void test_gemm_extreme_exact_on_int4_values() {
    // Inputs that are already integers in [-7, 7] (with 7 present) quantize with
    // scale 1, so the INT4 path must reproduce the exact product.
    for (const Shape& s : kShapes) {
        Tensor A(s.M, s.K), B(s.K, s.N), C(s.M, s.N);
        std::vector<int8_t> a(A.size()), b(B.size());
        fill_int(a.data(), a.size(), -7, 7);
        fill_int(b.data(), b.size(), -7, 7);
        a[0] = 7;
        b[0] = 7;
        for (size_t i = 0; i < a.size(); ++i) A.data_as_fp32()[i] = a[i];
        for (size_t i = 0; i < b.size(); ++i) B.data_as_fp32()[i] = b[i];
        GemmOps::gemm_extreme(A, B, C);
        auto want = ref_gemm_int(a.data(), b.data(), s.M, s.N, s.K);
        bool ok = true;
        std::string where;
        for (size_t i = 0; i < want.size() && ok; ++i) {
            if (C.data_as_fp32()[i] != static_cast<float>(want[i])) {
                ok = false;
                where = "index " + std::to_string(i);
            }
        }
        check(ok, "gemm_extreme " + shape_str(s) + " " + where);
    }
}

// ---- fast:: paths (include/softaccelnpu/fastgemm.h) ----

void test_fast_sgemm_ld_and_modes() {
    // Leading dimensions larger than the logical width, both overwrite and
    // accumulate modes, and the few-rows branch (M < 6 * threads).
    for (const Shape& s : kShapes) {
        const size_t lda = s.K + 3, ldb = s.N + 5, ldc = s.N + 7;
        std::vector<float> A(s.M * lda), B(s.K * ldb), C(s.M * ldc), C0;
        fill_fp32(A.data(), A.size());
        fill_fp32(B.data(), B.size());
        fill_fp32(C.data(), C.size());
        C0 = C;
        std::vector<float> Ad(s.M * s.K), Bd(s.K * s.N);
        for (size_t m = 0; m < s.M; ++m) for (size_t k = 0; k < s.K; ++k) Ad[m * s.K + k] = A[m * lda + k];
        for (size_t k = 0; k < s.K; ++k) for (size_t n = 0; n < s.N; ++n) Bd[k * s.N + n] = B[k * ldb + n];
        auto want = ref_gemm_fp32(Ad.data(), Bd.data(), s.M, s.N, s.K);

        fast::sgemm(s.M, s.N, s.K, A.data(), lda, B.data(), ldb, C.data(), ldc, false);
        bool ok = true;
        for (size_t m = 0; m < s.M; ++m) {
            for (size_t n = 0; n < s.N; ++n)
                ok &= std::fabs(C[m * ldc + n] - want[m * s.N + n]) <= 1e-5 * s.K + 1e-6;
            for (size_t n = s.N; n < ldc; ++n) ok &= C[m * ldc + n] == C0[m * ldc + n];  // padding untouched
        }
        check(ok, "fast::sgemm overwrite " + shape_str(s));

        C = C0;
        fast::sgemm(s.M, s.N, s.K, A.data(), lda, B.data(), ldb, C.data(), ldc, true);
        ok = true;
        for (size_t m = 0; m < s.M; ++m)
            for (size_t n = 0; n < s.N; ++n)
                ok &= std::fabs(C[m * ldc + n] - (C0[m * ldc + n] + want[m * s.N + n])) <= 1e-5 * s.K + 1e-5;
        check(ok, "fast::sgemm accumulate " + shape_str(s));
    }
}

void test_fast_igemm_s8_full_range() {
    // Full int8 range including -128, plus K past the 512 block and odd K.
    const Shape extra[] = {{3, 40, 1025}, {50, 33, 513}, {7, 7, 2}};
    std::vector<Shape> shapes(std::begin(kShapes), std::end(kShapes));
    shapes.insert(shapes.end(), std::begin(extra), std::end(extra));
    for (const Shape& s : shapes) {
        std::vector<int8_t> A(s.M * s.K), B(s.K * s.N);
        fill_int(A.data(), A.size(), -128, 127);
        fill_int(B.data(), B.size(), -128, 127);
        A[0] = -128; B[0] = -128;
        std::vector<int32_t> C(s.M * s.N, 99);
        fast::igemm_s8(s.M, s.N, s.K, A.data(), s.K, B.data(), s.N, C.data(), s.N, false);
        auto want = ref_gemm_int(A.data(), B.data(), s.M, s.N, s.K);
        std::string where;
        { bool ok_ = equal_int(C.data(), want, &where); check(ok_, "fast::igemm_s8 " + shape_str(s) + " " + where); }
        fast::igemm_s8(s.M, s.N, s.K, A.data(), s.K, B.data(), s.N, C.data(), s.N, true);
        for (auto& w : want) w *= 2;
        { bool ok_ = equal_int(C.data(), want, &where); check(ok_, "fast::igemm_s8 accumulate " + shape_str(s) + " " + where); }
    }
}

void test_fast_igemm_s16_wraps_exactly() {
    // All -32768: each vpmaddwd pair overflows int32 (2 * 2^30 = 2^31) and
    // the running sum wraps, but the true result 2^30 * K fits in int32 for
    // K = 1, and for K = 2 the true value 2^31 does not fit, so it must come
    // back as the value modulo 2^32: -2^31.
    for (size_t K : {size_t{1}, size_t{2}}) {
        std::vector<int16_t> A(K, -32768), B(K * 3, -32768);
        std::vector<int32_t> C(3);
        fast::igemm_s16(1, 3, K, A.data(), K, B.data(), 3, C.data(), 3, false);
        const int64_t truth = int64_t{1} << (30 + (K == 2 ? 1 : 0));
        const int32_t want = static_cast<int32_t>(static_cast<uint32_t>(truth));
        check(C[0] == want && C[1] == want && C[2] == want, "fast::igemm_s16 mod 2^32, K=" + std::to_string(K));
    }
    // Random int16 values small enough that results fit.
    for (const Shape& s : kShapes) {
        std::vector<int16_t> A(s.M * s.K), B(s.K * s.N);
        std::uniform_int_distribution<int> d(-2000, 2000);
        for (auto& x : A) x = static_cast<int16_t>(d(rng()));
        for (auto& x : B) x = static_cast<int16_t>(d(rng()));
        std::vector<int32_t> C(s.M * s.N);
        fast::igemm_s16(s.M, s.N, s.K, A.data(), s.K, B.data(), s.N, C.data(), s.N, false);
        bool ok = true;
        for (size_t m = 0; m < s.M; ++m)
            for (size_t n = 0; n < s.N; ++n) {
                int64_t w = 0;
                for (size_t k = 0; k < s.K; ++k) w += int64_t{A[m * s.K + k]} * B[k * s.N + n];
                ok &= C[m * s.N + n] == w;
            }
        check(ok, "fast::igemm_s16 " + shape_str(s));
    }
}

void test_fast_igemm_s4() {
    for (const Shape& s : kShapes) {
        std::vector<int8_t> A(s.M * s.K), B(s.K * s.N);
        fill_int(A.data(), A.size(), -8, 7);
        fill_int(B.data(), B.size(), -8, 7);
        std::vector<uint8_t> Ap((A.size() + 1) / 2), Bp((B.size() + 1) / 2);
        pack_int4(A.data(), Ap.data(), A.size());
        pack_int4(B.data(), Bp.data(), B.size());
        std::vector<int32_t> C(s.M * s.N);
        fast::igemm_s4(s.M, s.N, s.K, Ap.data(), Bp.data(), C.data(), false);
        std::string where;
        bool ok_ = equal_int(C.data(), ref_gemm_int(A.data(), B.data(), s.M, s.N, s.K), &where);
        check(ok_, "fast::igemm_s4 " + shape_str(s) + " " + where);
    }
}

void test_strassen_fp32_error_bound() {
    // Strassen trades accuracy for multiplies. The check: its max error is
    // within 8x per level of the plain kernel's error on the same inputs, and
    // under an absolute bound. Odd sizes must fall back to the plain kernel.
    const Shape shapes[] = {{256, 256, 256}, {512, 384, 640}, {130, 150, 270}, {255, 256, 256}};
    for (const Shape& s : shapes) {
        std::vector<float> A(s.M * s.K), B(s.K * s.N), C1(s.M * s.N), C2(s.M * s.N);
        fill_fp32(A.data(), A.size());
        fill_fp32(B.data(), B.size());
        auto want = ref_gemm_fp32(A.data(), B.data(), s.M, s.N, s.K);
        fast::sgemm(s.M, s.N, s.K, A.data(), s.K, B.data(), s.N, C1.data(), s.N, false);
        for (int levels : {1, 2}) {
            fast::sgemm_strassen(s.M, s.N, s.K, A.data(), s.K, B.data(), s.N, C2.data(), s.N, levels, 64);
            double e_plain = 0, e_str = 0;
            for (size_t i = 0; i < want.size(); ++i) {
                e_plain = std::max(e_plain, std::fabs(C1[i] - want[i]));
                e_str = std::max(e_str, std::fabs(C2[i] - want[i]));
            }
            const bool ok = e_str <= std::max(8.0 * levels * e_plain, 1e-6) && e_str <= 1e-5 * s.K * (1 << (2 * levels));
            check(ok, "sgemm_strassen L" + std::to_string(levels) + " " + shape_str(s) + " err " +
                          std::to_string(e_str) + " vs plain " + std::to_string(e_plain));
        }
    }
}

void test_strassen_int8_exact() {
    const Shape shapes[] = {{256, 256, 256}, {512, 384, 640}, {130, 150, 270}, {255, 256, 256}, {64, 64, 64}};
    for (const Shape& s : shapes) {
        std::vector<int8_t> A(s.M * s.K), B(s.K * s.N);
        fill_int(A.data(), A.size(), -128, 127);
        fill_int(B.data(), B.size(), -128, 127);
        auto want = ref_gemm_int(A.data(), B.data(), s.M, s.N, s.K);
        for (int levels : {1, 2, 3}) {
            std::vector<int32_t> C(s.M * s.N);
            fast::igemm_strassen_s8(s.M, s.N, s.K, A.data(), B.data(), C.data(), levels, 16);
            std::string where;
            bool ok_ = equal_int(C.data(), want, &where);
            check(ok_, "igemm_strassen_s8 L" + std::to_string(levels) + " " + shape_str(s) + " " + where);
        }
    }
}

void test_block_sparse_matches_masked_dense() {
    const size_t M = 37, K = 256, N = 192, b = 32;
    const size_t kb = K / b, nb = N / b;
    std::vector<float> X(M * K), W(K * N), Y(M * N);
    fill_fp32(X.data(), X.size());
    fill_fp32(W.data(), W.size());
    std::vector<uint8_t> mask(kb * nb);
    for (size_t i = 0; i < mask.size(); ++i) mask[i] = (i * 7 + 3) % 3 == 0;
    for (size_t j = 0; j < nb; ++j) mask[0 * nb + j] = j == 0 ? 0 : mask[j];  // column 0 may be empty
    for (size_t i = 0; i < kb; ++i) mask[i * nb + 0] = 0;                   // column 0 empty
    std::vector<float> Wm(W);
    for (size_t i = 0; i < kb; ++i)
        for (size_t j = 0; j < nb; ++j)
            if (!mask[i * nb + j])
                for (size_t r = 0; r < b; ++r)
                    for (size_t c = 0; c < b; ++c) Wm[(i * b + r) * N + j * b + c] = 0.0f;
    auto S = fast::make_block_sparse(W.data(), K, N, b, mask);
    fast::sgemm_block_sparse(M, X.data(), K, S, Y.data(), N);
    auto want = ref_gemm_fp32(X.data(), Wm.data(), M, N, K);
    std::string where;
    bool ok_ = close_fp32(Y.data(), want, K, &where);
    check(ok_, "sgemm_block_sparse vs masked dense " + where);
}

void test_expander_mask_is_regular_and_near_ramanujan() {
    const size_t n = 64, d = 8;
    auto mask = fast::random_regular_bipartite_mask(n, d, 42);
    bool regular = true;
    for (size_t i = 0; i < n; ++i) {
        size_t r = 0, c = 0;
        for (size_t j = 0; j < n; ++j) { r += mask[i * n + j]; c += mask[j * n + i]; }
        regular &= r == d && c == d;
    }
    check(regular, "expander mask is d-regular on both sides");
    const double s2 = fast::second_singular_value(mask, n);
    const double bound = 2.0 * std::sqrt(static_cast<double>(d - 1));
    // Random regular graphs are near-Ramanujan; allow 10% slack for finite n.
    check(s2 <= 1.1 * bound, "expander second singular value " + std::to_string(s2) + " vs Ramanujan bound " +
                                 std::to_string(bound));
}

void test_sgemm_blocking_values() {
    // The tuner may pick any block sizes; results must not depend on them.
    const fast::SgemmBlocking saved = fast::get_sgemm_blocking();
    const fast::SgemmBlocking tries[] = {{6, 1, 16}, {120, 240, 720}, {360, 360, 5040}, {13, 7, 33}};
    const Shape s{130, 150, 270};
    std::vector<float> A(s.M * s.K), B(s.K * s.N), C(s.M * s.N);
    fill_fp32(A.data(), A.size());
    fill_fp32(B.data(), B.size());
    auto want = ref_gemm_fp32(A.data(), B.data(), s.M, s.N, s.K);
    for (const auto& b : tries) {
        fast::set_sgemm_blocking(b);
        fast::sgemm(s.M, s.N, s.K, A.data(), s.K, B.data(), s.N, C.data(), s.N, false);
        std::string where;
        bool ok_ = close_fp32(C.data(), want, s.K, &where);
        check(ok_, "sgemm blocking mc=" + std::to_string(b.mc) + " kc=" + std::to_string(b.kc) + " nc=" +
                       std::to_string(b.nc) + " " + where);
    }
    fast::set_sgemm_blocking(saved);
}

void test_gemm_s8s4_decode() {
    const Shape shapes[] = {{1, 1, 1}, {1, 16, 4}, {1, 17, 5}, {3, 100, 77}, {5, 64, 4096}, {2, 4096, 300}, {1, 33, 1025}};
    for (const Shape& s : shapes) {
        std::vector<int8_t> A(s.M * s.K), W(s.K * s.N);
        fill_int(A.data(), A.size(), -128, 127);
        fill_int(W.data(), W.size(), -8, 7);
        A[0] = -128; W[0] = -8;  // extremes: largest product magnitude
        auto P = fast::pack_int4_weights(W.data(), s.K, s.N, s.N);
        std::vector<int32_t> C(s.M * s.N, 12345);
        fast::gemm_s8s4(s.M, A.data(), s.K, P, C.data(), s.N);
        std::string where;
        bool ok_ = equal_int(C.data(), ref_gemm_int(A.data(), W.data(), s.M, s.N, s.K), &where);
        check(ok_, "gemm_s8s4 " + shape_str(s) + " " + where);
    }
    // Worst case for the int16 delayed widening: every product -8 * -128.
    {
        const size_t K = 64, N = 16;
        std::vector<int8_t> A(K, -128), W(K * N, -8);
        auto P = fast::pack_int4_weights(W.data(), K, N, N);
        std::vector<int32_t> C(N);
        fast::gemm_s8s4(1, A.data(), K, P, C.data(), N);
        bool ok = true;
        for (int32_t c : C) ok &= c == 64 * 1024;
        std::vector<int8_t> A2(K, 127), W2(K * N, 7);
        auto P2 = fast::pack_int4_weights(W2.data(), K, N, N);
        fast::gemm_s8s4(1, A2.data(), K, P2, C.data(), N);
        for (int32_t c : C) ok &= c == 64 * 889;
        check(ok, "gemm_s8s4 extreme values, int16 partial sums do not saturate");
    }
}

std::vector<int32_t> masked_ref_int(const std::vector<int8_t>& A, std::vector<int8_t> W, const std::vector<uint8_t>& mask,
                                    size_t M, size_t K, size_t N, size_t b) {
    const size_t kb = K / b, nb = N / b;
    for (size_t i = 0; i < kb; ++i)
        for (size_t j = 0; j < nb; ++j)
            if (!mask[i * nb + j])
                for (size_t r = 0; r < b; ++r)
                    for (size_t c = 0; c < b; ++c) W[(i * b + r) * N + j * b + c] = 0;
    return ref_gemm_int(A.data(), W.data(), M, N, K);
}

void test_block_sparse_int4_and_schedules() {
    const size_t M = 3, K = 512, N = 384, b = 32, kb = K / b, nb = N / b;
    std::vector<int8_t> A(M * K), W(K * N);
    fill_int(A.data(), A.size(), -128, 127);
    fill_int(W.data(), W.size(), -8, 7);
    // Irregular mask with an empty column, and a regular expander mask.
    std::vector<uint8_t> irregular = fast::random_bernoulli_mask(std::max(kb, nb), 0.3, 9);
    std::vector<uint8_t> m1(kb * nb);
    for (size_t i = 0; i < kb; ++i)
        for (size_t j = 0; j < nb; ++j) m1[i * nb + j] = j == 2 ? 0 : irregular[i * std::max(kb, nb) + j];
    for (const auto sched : {fast::Schedule::Contiguous, fast::Schedule::Balanced}) {
        const std::string sname = sched == fast::Schedule::Balanced ? "balanced" : "contiguous";
        auto S = fast::make_block_sparse_int4(W.data(), K, N, b, m1);
        std::vector<int32_t> C(M * N, 7);
        fast::gemm_s8s4_block_sparse(M, A.data(), K, S, C.data(), N, sched);
        std::string where;
        bool ok_ = equal_int(C.data(), masked_ref_int(A, W, m1, M, K, N, b), &where);
        check(ok_, "gemm_s8s4_block_sparse irregular " + sname + " " + where);

        std::vector<float> X(M * K), Wf(K * N), Y(M * N);
        for (size_t i = 0; i < X.size(); ++i) X[i] = A[i];
        for (size_t i = 0; i < Wf.size(); ++i) Wf[i] = W[i];
        auto Sf = fast::make_block_sparse(Wf.data(), K, N, b, m1);
        fast::sgemm_block_sparse(M, X.data(), K, Sf, Y.data(), N, sched);
        auto want = masked_ref_int(A, W, m1, M, K, N, b);
        bool ok = true;
        for (size_t i = 0; i < want.size(); ++i) ok &= Y[i] == static_cast<float>(want[i]);
        check(ok, "sgemm_block_sparse irregular " + sname);
    }
}

void test_partition_work() {
    const std::vector<size_t> cost = {9, 1, 1, 1, 8, 1, 1, 1, 7, 2, 2, 2};
    for (const auto sched : {fast::Schedule::Contiguous, fast::Schedule::Balanced}) {
        auto parts = fast::partition_work(cost, 4, sched);
        std::vector<int> seen(cost.size(), 0);
        for (auto& p : parts) for (size_t i : p) ++seen[i];
        bool ok = std::all_of(seen.begin(), seen.end(), [](int c) { return c == 1; });
        check(ok, std::string("partition_work covers every item once, ") + (sched == fast::Schedule::Balanced ? "balanced" : "contiguous"));
    }
    auto makespan = [&](const std::vector<std::vector<size_t>>& parts) {
        size_t worst = 0;
        for (auto& p : parts) { size_t s = 0; for (size_t i : p) s += cost[i]; worst = std::max(worst, s); }
        return worst;
    };
    const size_t contiguous = makespan(fast::partition_work(cost, 4, fast::Schedule::Contiguous));
    const size_t balanced = makespan(fast::partition_work(cost, 4, fast::Schedule::Balanced));
    // Lower bound on the optimum: max(total / parts, largest item) = max(9, 9) = 9.
    check(balanced <= contiguous && balanced * 3 <= 9 * 4,
          "partition_work balanced makespan " + std::to_string(balanced) + " vs contiguous " + std::to_string(contiguous));
}

void test_staircase() {
    // Partition (block rows keep 5, 5, 3, 2, 0 blocks of 4 columns) -> its
    // conjugate gives how many block rows each block column keeps.
    const std::vector<uint32_t> lam = {5, 5, 3, 2, 0};
    const auto mu = fast::conjugate_partition(lam, 6);
    check(mu == std::vector<uint32_t>({4, 4, 3, 2, 2, 0}), "conjugate_partition of (5,5,3,2,0)");
    const auto back = fast::conjugate_partition(mu, 5);
    check(back == lam, "conjugate of the conjugate is the partition");

    for (const auto sched : {fast::Schedule::Contiguous, fast::Schedule::Balanced}) {
        const size_t M = 7, K = 5 * 16, N = 6 * 16 - 5, b = 16;  // last block column is partial
        std::vector<float> X(M * K), W(K * N), Y(M * N, 9.0f);
        fill_fp32(X.data(), X.size());
        fill_fp32(W.data(), W.size());
        std::vector<uint32_t> kprefix(mu.size());
        for (size_t j = 0; j < mu.size(); ++j) kprefix[j] = mu[j] * b;
        fast::sgemm_staircase(M, X.data(), K, W.data(), N, N, kprefix, b, Y.data(), N, sched);
        std::vector<float> Wm(W);
        for (size_t k = 0; k < K; ++k)
            for (size_t n = 0; n < N; ++n)
                if (k >= kprefix[n / b]) Wm[k * N + n] = 0.0f;
        auto want = ref_gemm_fp32(X.data(), Wm.data(), M, N, K);
        std::string where;
        bool ok_ = close_fp32(Y.data(), want, K, &where);
        check(ok_, std::string("sgemm_staircase vs masked dense, ") +
                       (sched == fast::Schedule::Balanced ? "balanced " : "contiguous ") + where);
    }
}

void test_ternary() {
    // Products of 2M multiply-adds or more use the thread pool: {50, 64, 1000}
    // splits rows across threads, {5, 1030, 520} (one row panel) splits columns.
    const Shape shapes[] = {{1, 1, 1}, {6, 32, 255}, {7, 33, 256}, {13, 70, 511}, {50, 64, 1000}, {3, 5, 2},
                            {5, 1030, 520}};
    for (const Shape& s : shapes) {
        std::vector<int8_t> X(s.M * s.K), W(s.K * s.N);
        fill_int(X.data(), X.size(), -128, 127);
        fill_int(W.data(), W.size(), -1, 1);
        std::vector<int32_t> C(s.M * s.N, 5);
        fast::gemm_ternary(s.M, s.N, s.K, X.data(), s.K, W.data(), s.N, C.data(), s.N);
        std::string where;
        bool ok_ = equal_int(C.data(), ref_gemm_int(X.data(), W.data(), s.M, s.N, s.K), &where);
        check(ok_, "gemm_ternary " + shape_str(s) + " " + where);
        std::vector<int8_t> Wt(s.N * s.K);
        for (size_t k = 0; k < s.K; ++k)
            for (size_t n = 0; n < s.N; ++n) Wt[n * s.K + k] = W[k * s.N + n];
        std::vector<int32_t> C2(s.M * s.N, 9);
        fast::gemm_ternary_bt(s.M, s.N, s.K, X.data(), s.K, Wt.data(), s.K, C2.data(), s.N);
        check(C2 == C, "gemm_ternary_bt matches gemm_ternary " + shape_str(s));
    }
    {   // int16 bound: every product is -128 * -1 = 128, K = 1000 crosses 3 blocks of 255
        const size_t K = 1000, N = 32;
        std::vector<int8_t> X(K, -128), W(K * N, -1);
        std::vector<int32_t> C(N);
        fast::gemm_ternary(1, N, K, X.data(), K, W.data(), N, C.data(), N);
        bool ok = true;
        for (int32_t c : C) ok &= c == 128000;
        check(ok, "gemm_ternary extreme values, int16 blocks do not overflow");
    }
    for (size_t count : {size_t{1}, size_t{5}, size_t{6}, size_t{243}, size_t{1001}}) {
        std::vector<int8_t> w(count), back(count);
        fill_int(w.data(), count, -1, 1);
        auto packed = fast::pack_ternary_base3(w.data(), count);
        fast::unpack_ternary_base3(packed.data(), count, back.data());
        check(w == back && packed.size() == (count + 4) / 5, "base-3 pack round trip, count " + std::to_string(count));
    }
}

// Random RR weights: project random int16 latents (whole-column gap rule).
std::vector<int8_t> random_rr(size_t K, size_t N, int thr) {
    std::vector<int16_t> L(K * N);
    std::uniform_int_distribution<int> d(-2000, 2000);
    for (auto& v : L) v = static_cast<int16_t>(d(rng()));
    std::vector<int8_t> W(K * N);
    fast::project_rr(L.data(), K, N, thr, W.data());
    return W;
}

bool no_adjacent_in_columns(const std::vector<int8_t>& W, size_t K, size_t N) {
    for (size_t k = 1; k < K; ++k)
        for (size_t n = 0; n < N; ++n)
            if (W[k * N + n] != 0 && W[(k - 1) * N + n] != 0) return false;
    return true;
}

template <class F>
bool throws_invalid(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void test_rr_lut() {
    // {33, 130, 1030} is large enough for the threaded paths of project_rr,
    // repack_rr_weights and gemm_rr_lut; the others run on one core.
    const Shape shapes[] = {{1, 1, 1}, {1, 32, 4}, {2, 31, 3}, {3, 33, 5}, {4, 64, 63}, {5, 70, 1025},
                            {9, 40, 128}, {1, 100, 2051}, {6, 1, 17}, {33, 130, 1030}};
    for (const Shape& s : shapes) {
        const auto W = random_rr(s.K, s.N, 300);
        check(no_adjacent_in_columns(W, s.K, s.N), "project_rr gives no adjacent nonzeros " + shape_str(s));
        const auto P = fast::pack_rr_weights(W.data(), s.K, s.N, s.N);
        std::vector<int8_t> back(s.K * s.N, 9);
        fast::unpack_rr_weights(P, back.data(), s.N);
        check(back == W, "pack_rr_weights round trip " + shape_str(s));
        fast::RRWeights R;
        R.codes.assign(5, 1);  // stale buffer must be overwritten
        fast::repack_rr_weights(W.data(), s.K, s.N, s.N, R);
        check(R.codes == P.codes && R.G == P.G && R.Np == P.Np, "repack_rr_weights matches pack " + shape_str(s));
        std::vector<int8_t> X(s.M * s.K);
        fill_int(X.data(), X.size(), -63, 63);
        std::vector<int32_t> C(s.M * s.N, 7);
        fast::gemm_rr_lut(s.M, X.data(), s.K, P, C.data(), s.N);
        std::string where;
        check(equal_int(C.data(), ref_gemm_int(X.data(), W.data(), s.M, s.N, s.K), &where),
              "gemm_rr_lut " + shape_str(s) + " " + where);
    }
    {   // all 21 group patterns, each as a column, both activation signs
        const size_t K = 4, N = 21;
        std::vector<int8_t> W(K * N);
        for (int u = -10; u <= 10; ++u) {
            const int a = u < 0 ? -u : u;
            const int naf[11][4] = {{0, 0, 0, 0}, {1, 0, 0, 0}, {0, 1, 0, 0}, {-1, 0, 1, 0}, {0, 0, 1, 0},
                                    {1, 0, 1, 0}, {0, -1, 0, 1}, {-1, 0, 0, 1}, {0, 0, 0, 1}, {1, 0, 0, 1},
                                    {0, 1, 0, 1}};
            int value = 0;
            for (size_t i = 0; i < 4; ++i) {
                const int w = u < 0 ? -naf[a][i] : naf[a][i];
                W[i * N + (u + 10)] = static_cast<int8_t>(w);
                value += w * (1 << i);
            }
            check(value == u, "NAF table digit sum for u = " + std::to_string(u));
        }
        const auto P = fast::pack_rr_weights(W.data(), K, N, N);
        std::vector<int8_t> X = {63, -63, 17, -5, -63, 63, -1, 40};
        std::vector<int32_t> C(2 * N);
        fast::gemm_rr_lut(2, X.data(), K, P, C.data(), N);
        std::string where;
        check(equal_int(C.data(), ref_gemm_int(X.data(), W.data(), 2, N, K), &where),
              "gemm_rr_lut all 21 group patterns " + where);
    }
    {   // int16 bound: every group contributes +-126 (two nonzeros, |x| = 63), K = 4096 is 4 blocks
        const size_t K = 4096, N = 64;
        std::vector<int8_t> W(K * N, 0), X(2 * K);
        for (size_t k = 0; k < K; ++k)
            for (size_t n = 0; n < N; ++n)
                if (k % 4 == 1 || k % 4 == 3) W[k * N + n] = static_cast<int8_t>(n % 2 ? -1 : 1);
        for (size_t k = 0; k < K; ++k) {
            X[k] = 63;
            X[K + k] = -63;
        }
        const auto P = fast::pack_rr_weights(W.data(), K, N, N);
        std::vector<int32_t> C(2 * N);
        fast::gemm_rr_lut(2, X.data(), K, P, C.data(), N);
        bool ok = true;
        for (size_t n = 0; n < N; ++n) {
            const int32_t want = (n % 2 ? -1 : 1) * 126 * 1024;
            ok &= C[n] == want && C[N + n] == -want;
        }
        check(ok, "gemm_rr_lut extreme values, int16 blocks do not overflow");
    }
    {   // invalid inputs are rejected
        std::vector<int8_t> W(4 * 3, 0);
        W[0 * 3 + 1] = 1;
        W[1 * 3 + 1] = -1;  // neighbours k = 0, 1 in column 1
        check(throws_invalid([&] { fast::pack_rr_weights(W.data(), 4, 3, 3); }), "pack_rr_weights rejects neighbours");
        std::vector<int8_t> W2(4 * 3, 0);
        W2[5] = 2;
        check(throws_invalid([&] { fast::pack_rr_weights(W2.data(), 4, 3, 3); }), "pack_rr_weights rejects 2");
        std::vector<int8_t> W3(8 * 3, 0);
        W3[3 * 3] = 1;
        W3[4 * 3] = 1;  // k = 3 and 4 are in different groups: allowed by the kernel format
        bool packed = !throws_invalid([&] { fast::pack_rr_weights(W3.data(), 8, 3, 3); });
        check(packed, "pack_rr_weights allows neighbours across a group boundary");
        const auto P = fast::pack_rr_weights(W3.data(), 8, 3, 3);
        std::vector<int8_t> X(8, 0);
        X[2] = 64;
        std::vector<int32_t> C(3);
        check(throws_invalid([&] { fast::gemm_rr_lut(1, X.data(), 8, P, C.data(), 3); }),
              "gemm_rr_lut rejects activation 64");
    }
    {   // DP projection is optimal: brute force over all gap-2 position sets
        bool ok = true;
        for (int trial = 0; trial < 200 && ok; ++trial) {
            const size_t K = 1 + trial % 10, N = 19;  // two 8-column AVX2 blocks and a 3-column scalar tail
            std::vector<int16_t> L(K * N);
            std::uniform_int_distribution<int> d(-2000, 2000);
            for (auto& v : L) v = static_cast<int16_t>(d(rng()));
            const int thr = trial * 4 % 800;
            std::vector<int8_t> W(K * N);
            fast::project_rr(L.data(), K, N, thr, W.data());
            ok &= no_adjacent_in_columns(W, K, N);
            for (size_t n = 0; n < N; ++n) {
                int best = 0, got = 0;
                for (unsigned mask = 0; mask < (1u << K); ++mask) {
                    if (mask & (mask >> 1)) continue;
                    int g = 0;
                    for (size_t k = 0; k < K; ++k)
                        if (mask >> k & 1) g += std::max(std::abs(L[k * N + n]) - thr, 0);
                    best = std::max(best, g);
                }
                for (size_t k = 0; k < K; ++k) {
                    const int8_t w = W[k * N + n];
                    if (w != 0) {
                        got += std::max(std::abs(L[k * N + n]) - thr, 0);
                        ok &= (w > 0) == (L[k * N + n] > 0) && std::abs(L[k * N + n]) > thr;
                    }
                }
                ok &= got == best;
            }
        }
        check(ok, "project_rr (AVX2 and scalar columns) matches brute-force optimum on 200 random cases");
    }
    {   // threaded projection (K * N large) equals the one-core result column block by column block
        const size_t K = 300, N = 130, NB = 9;
        std::vector<int16_t> L(K * N);
        std::uniform_int_distribution<int> d(-2000, 2000);
        for (auto& v : L) v = static_cast<int16_t>(d(rng()));
        std::vector<int8_t> W(K * N);
        fast::project_rr(L.data(), K, N, 250, W.data());
        bool ok = true;
        for (size_t n0 = 0; n0 < N; n0 += NB) {
            const size_t nb = std::min(NB, N - n0);
            std::vector<int16_t> Lb(K * nb);
            std::vector<int8_t> Wb(K * nb);
            for (size_t k = 0; k < K; ++k)
                for (size_t j = 0; j < nb; ++j) Lb[k * nb + j] = L[k * N + n0 + j];
            fast::project_rr(Lb.data(), K, nb, 250, Wb.data());
            for (size_t k = 0; k < K; ++k)
                for (size_t j = 0; j < nb; ++j) ok &= Wb[k * nb + j] == W[k * N + n0 + j];
        }
        check(ok, "project_rr threaded matches one-core column blocks, K = 300, N = 130");
    }
    for (size_t K : {size_t{1}, size_t{30}, size_t{31}, size_t{32}, size_t{62}, size_t{100}}) {
        const size_t N = 9;
        const auto W = random_rr(K, N, 200);
        const auto words = fast::pack_naf31(W.data(), K, N, N);
        std::vector<int8_t> back(K * N, 9);
        fast::unpack_naf31(words.data(), K, N, back.data(), N);
        check(back == W && words.size() == (K + 30) / 31 * N, "NAF31 pack round trip, K = " + std::to_string(K));
    }
    {
        std::vector<int8_t> W(2 * 1, 1);
        check(throws_invalid([&] { fast::pack_naf31(W.data(), 2, 1, 1); }), "pack_naf31 rejects adjacent nonzeros");
    }
    {   // the densest 31-weight window (alternating +-1) still fits in int32
        std::vector<int8_t> W(31, 0);
        for (size_t k = 0; k < 31; k += 2) W[k] = 1;
        const auto words = fast::pack_naf31(W.data(), 31, 1, 1);
        std::vector<int8_t> back(31);
        fast::unpack_naf31(words.data(), 31, 1, back.data(), 1);
        check(back == W && words[0] == 1431655765, "NAF31 densest window 0x55555555");
    }
    // {64, 70, 130} has enough nonzero rows for the threaded path
    const Shape oshapes[] = {{1, 1, 1}, {5, 15, 3}, {32, 16, 4}, {33, 17, 70}, {7, 40, 9}, {64, 10, 128}, {64, 70, 130}};
    for (const Shape& s : oshapes) {  // here M is B (rows of X and P), N columns of P, K columns of X
        const size_t B = s.M, N = s.N, K = s.K;
        std::vector<int8_t> X(B * K), P(B * N);
        fill_int(X.data(), X.size(), -128, 127);
        fill_int(P.data(), P.size(), -8, 8);
        for (size_t b = 0; b < B; b += 3) std::fill(P.begin() + b * N, P.begin() + (b + 1) * N, 0);  // zero rows
        std::vector<int32_t> C(K * N, 3);
        fast::gemm_pow2_outer(B, K, N, X.data(), K, P.data(), N, C.data(), N);
        std::vector<int32_t> want(K * N, 0);
        for (size_t b = 0; b < B; ++b)
            for (size_t k = 0; k < K; ++k)
                for (size_t n = 0; n < N; ++n) {
                    const int c = P[b * N + n];
                    const int32_t v = c == 0 ? 0 : (c > 0 ? (1 << (c - 1)) : -(1 << (-c - 1)));
                    want[k * N + n] += X[b * K + k] * v;
                }
        std::string where;
        check(equal_int(C.data(), want, &where),
              "gemm_pow2_outer B=" + std::to_string(B) + " K=" + std::to_string(K) + " N=" + std::to_string(N) + " " + where);
    }
}

}  // namespace

int main(int argc, char** argv) {
    g_verbose = argc > 1 && std::string(argv[1]) == "-v";
    test_gemm_tiled_fp32();
    test_gemm_tiled_large_square();
    test_scalar_kernel_matches_avx2();
    test_gemm_int8();
    test_int4_pack_roundtrip();
    test_gemm_int4();
    test_gemm_extreme_exact_on_int4_values();
    test_fast_sgemm_ld_and_modes();
    test_fast_igemm_s8_full_range();
    test_fast_igemm_s16_wraps_exactly();
    test_fast_igemm_s4();
    test_strassen_fp32_error_bound();
    test_strassen_int8_exact();
    test_block_sparse_matches_masked_dense();
    test_expander_mask_is_regular_and_near_ramanujan();
    test_sgemm_blocking_values();
    test_gemm_s8s4_decode();
    test_block_sparse_int4_and_schedules();
    test_partition_work();
    test_staircase();
    test_ternary();
    test_rr_lut();
    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
