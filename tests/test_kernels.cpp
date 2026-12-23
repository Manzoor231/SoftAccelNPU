// Differential tests: every optimized kernel is compared against a plain
// reference computed here, on random data and on shapes that hit tile tails.
// Any optimized path that disagrees with the reference fails the test run.

#include "softaccelnpu/ops.h"
#include "softaccelnpu/tensor.h"
#include "softaccelnpu/int4_kernel.h"
#include "../src/kernels/internal_kernels.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace softaccelnpu;

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL: %s\n", what.c_str());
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

}  // namespace

int main() {
    test_gemm_tiled_fp32();
    test_gemm_tiled_large_square();
    test_scalar_kernel_matches_avx2();
    test_gemm_int8();
    test_int4_pack_roundtrip();
    test_gemm_int4();
    test_gemm_extreme_exact_on_int4_values();
    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
