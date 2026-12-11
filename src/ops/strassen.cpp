// Strassen-Winograd matrix multiplication. See include/softaccelnpu/fastgemm.h.
//
// One level splits each matrix into 2 x 2 blocks and forms the product with
// 7 block multiplies and 15 block additions instead of 8 multiplies:
//   S1 = A21 + A22  S2 = S1 - A11   S3 = A11 - A21  S4 = A12 - S2
//   T1 = B12 - B11  T2 = B22 - T1   T3 = B22 - B12  T4 = T2 - B21
//   M1 = A11 B11  M2 = A12 B21  M3 = S4 B22  M4 = A22 T4
//   M5 = S1 T1    M6 = S2 T2    M7 = S3 T3
//   C11 = M1 + M2         U2 = M1 + M6   U3 = U2 + M7
//   C12 = U2 + M5 + M3    C21 = U3 - M4  C22 = U3 + M5
//
// FP32: each level adds rounding error (Higham, "Accuracy and Stability of
// Numerical Algorithms", ch. 23), so it is opt-in and the tests bound it.
// Integers: no rounding exists, so the result is exact. Block sums of int8
// inputs grow by at most 4x per level (S4 and T4 combine four blocks), so
// operands stay in int16 for up to 3 levels (128 * 4^3 = 8192 < 32767). All
// int32 sums wrap modulo 2^32, which keeps the final result exact whenever
// it fits in int32 (see fast_igemm.cpp).

#include "softaccelnpu/fastgemm.h"
#include "softaccelnpu/thread_pool.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

namespace softaccelnpu {
namespace fast {
namespace {

template <typename T>
struct View {
    T* p;
    size_t ld;
    T* at(size_t r, size_t c) const { return p + r * ld + c; }
};

template <typename T>
T add(T a, T b) { return a + b; }
template <typename T>
T sub(T a, T b) { return a - b; }
template <>
int32_t add(int32_t a, int32_t b) { return static_cast<int32_t>(static_cast<uint32_t>(a) + static_cast<uint32_t>(b)); }
template <>
int32_t sub(int32_t a, int32_t b) { return static_cast<int32_t>(static_cast<uint32_t>(a) - static_cast<uint32_t>(b)); }
template <>
int16_t add(int16_t a, int16_t b) { return static_cast<int16_t>(a + b); }
template <>
int16_t sub(int16_t a, int16_t b) { return static_cast<int16_t>(a - b); }

// dst = x op y, element-wise over rows x cols.
template <typename T, typename Op>
void ew(size_t rows, size_t cols, View<T> dst, View<const T> x, View<const T> y, Op op) {
    get_thread_pool().parallel_for(0, rows, [&](size_t r0, size_t r1) {
        for (size_t i = r0; i < r1; ++i) {
            T* d = dst.at(i, 0);
            const T* a = x.at(i, 0);
            const T* b = y.at(i, 0);
            for (size_t j = 0; j < cols; ++j) d[j] = op(a[j], b[j]);
        }
    });
}

template <typename In, typename Out, typename Mul>
void strassen(size_t M, size_t N, size_t K, View<const In> A, View<const In> B, View<Out> C,
              int levels, size_t cutoff, const Mul& mul) {
    if (levels <= 0 || (M | N | K) & 1 || std::min({M, N, K}) < cutoff) {
        mul(M, N, K, A.p, A.ld, B.p, B.ld, C.p, C.ld);
        return;
    }
    const size_t m = M / 2, n = N / 2, k = K / 2;
    const View<const In> A11{A.at(0, 0), A.ld}, A12{A.at(0, k), A.ld}, A21{A.at(m, 0), A.ld}, A22{A.at(m, k), A.ld};
    const View<const In> B11{B.at(0, 0), B.ld}, B12{B.at(0, n), B.ld}, B21{B.at(k, 0), B.ld}, B22{B.at(k, n), B.ld};
    const View<Out> C11{C.at(0, 0), C.ld}, C12{C.at(0, n), C.ld}, C21{C.at(m, 0), C.ld}, C22{C.at(m, n), C.ld};

    auto adder = [](In a, In b) { return add<In>(a, b); };
    auto subber = [](In a, In b) { return sub<In>(a, b); };
    // Uninitialized: every element is written before it is read.
    std::unique_ptr<In[]> s(new In[4 * m * k]), t(new In[4 * k * n]);
    View<In> S1{s.get(), k}, S2{s.get() + m * k, k}, S3{s.get() + 2 * m * k, k}, S4{s.get() + 3 * m * k, k};
    View<In> T1{t.get(), n}, T2{t.get() + k * n, n}, T3{t.get() + 2 * k * n, n}, T4{t.get() + 3 * k * n, n};
    auto c = [](View<In> v) { return View<const In>{v.p, v.ld}; };
    ew(m, k, S1, A21, A22, adder);
    ew(m, k, S2, c(S1), A11, subber);
    ew(m, k, S3, A11, A21, subber);
    ew(m, k, S4, A12, c(S2), subber);
    ew(k, n, T1, B12, B11, subber);
    ew(k, n, T2, B22, c(T1), subber);
    ew(k, n, T3, B22, B12, subber);
    ew(k, n, T4, c(T2), B21, subber);

    std::unique_ptr<Out[]> pbuf(new Out[5 * m * n]);
    View<Out> P2{pbuf.get(), n}, P3{pbuf.get() + m * n, n}, P4{pbuf.get() + 2 * m * n, n},
        P5{pbuf.get() + 3 * m * n, n}, P6{pbuf.get() + 4 * m * n, n};
    // M1 goes straight into C21 as scratch, M7 into C22.
    const View<Out> P1 = C21, P7 = C22;
    strassen(m, n, k, A11, B11, P1, levels - 1, cutoff, mul);
    strassen(m, n, k, A12, B21, P2, levels - 1, cutoff, mul);
    strassen(m, n, k, c(S4), B22, P3, levels - 1, cutoff, mul);
    strassen(m, n, k, A22, c(T4), P4, levels - 1, cutoff, mul);
    strassen(m, n, k, c(S1), c(T1), P5, levels - 1, cutoff, mul);
    strassen(m, n, k, c(S2), c(T2), P6, levels - 1, cutoff, mul);
    strassen(m, n, k, c(S3), c(T3), P7, levels - 1, cutoff, mul);

    get_thread_pool().parallel_for(0, m, [&](size_t r0, size_t r1) {
    for (size_t i = r0; i < r1; ++i) {
        for (size_t j = 0; j < n; ++j) {
            const Out m1 = *P1.at(i, j), m2 = *P2.at(i, j), m3 = *P3.at(i, j), m4 = *P4.at(i, j);
            const Out m5 = *P5.at(i, j), m6 = *P6.at(i, j), m7 = *P7.at(i, j);
            const Out u2 = add<Out>(m1, m6);
            const Out u3 = add<Out>(u2, m7);
            *C11.at(i, j) = add<Out>(m1, m2);
            *C12.at(i, j) = add<Out>(add<Out>(u2, m5), m3);
            *C21.at(i, j) = sub<Out>(u3, m4);
            *C22.at(i, j) = add<Out>(u3, m5);
        }
    }
    });
}

}  // namespace

void sgemm_strassen(size_t M, size_t N, size_t K, const float* A, size_t lda, const float* B, size_t ldb,
                    float* C, size_t ldc, int levels, size_t cutoff) {
    auto mul = [](size_t m, size_t n, size_t k, const float* a, size_t la, const float* b, size_t lb, float* c,
                  size_t lc) { sgemm(m, n, k, a, la, b, lb, c, lc, false); };
    strassen<float, float>(M, N, K, View<const float>{A, lda}, View<const float>{B, ldb}, View<float>{C, ldc},
                           levels, std::max<size_t>(cutoff, 2), mul);
}

void igemm_strassen_s8(size_t M, size_t N, size_t K, const int8_t* A, const int8_t* B, int32_t* C, int levels,
                       size_t cutoff) {
    levels = std::min(levels, 3);  // keeps block sums inside int16, see the comment at the top
    std::vector<int16_t> a(A, A + M * K), b(B, B + K * N);
    auto mul = [](size_t m, size_t n, size_t k, const int16_t* x, size_t lx, const int16_t* y, size_t ly, int32_t* z,
                  size_t lz) { igemm_s16(m, n, k, x, lx, y, ly, z, lz, false); };
    strassen<int16_t, int32_t>(M, N, K, View<const int16_t>{a.data(), K}, View<const int16_t>{b.data(), N},
                               View<int32_t>{C, N}, levels, std::max<size_t>(cutoff, 2), mul);
}

}  // namespace fast
}  // namespace softaccelnpu
