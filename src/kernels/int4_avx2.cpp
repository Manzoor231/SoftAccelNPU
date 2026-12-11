#include "../kernels/internal_kernels.h"
#include "softaccelnpu/ops.h"
#include "softaccelnpu/fastgemm.h"
#include <vector>
#include <iostream>
#include <immintrin.h>
#include <thread>
#include <chrono>
#include <algorithm>

namespace softaccelnpu {

void Int4Avx2Kernel::gemm(const float* A, const float* B, float* C, size_t M, size_t N, size_t K, size_t lda, size_t ldb, size_t ldc) {
    for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (size_t k = 0; k < K; ++k) acc += A[m * lda + k] * B[k * ldb + n];
            C[m * ldc + n] = acc;
        }
    }
}

void Int4Avx2Kernel::gemm_int4(
    const uint8_t* A_packed, const uint8_t* B_packed, int32_t* C,
    size_t M, size_t N, size_t K, size_t lda, size_t ldb, size_t ldc
) {
    // C += A * B. Element (r, c) of a packed operand with leading dimension
    // ld is nibble r * ld + c. Unpack once to int8 (O(MK + KN)), then run the
    // exact vpmaddwd kernel (O(MNK)).
    auto unpack = [](const uint8_t* src, size_t rows, size_t cols, size_t ld) {
        std::vector<int8_t> out(rows * cols);
        for (size_t r = 0; r < rows; ++r)
            for (size_t c = 0; c < cols; ++c) {
                const size_t i = r * ld + c;
                const uint8_t nib = (i & 1) ? (src[i / 2] >> 4) : (src[i / 2] & 0x0F);
                out[r * cols + c] = static_cast<int8_t>(static_cast<int8_t>(nib << 4) >> 4);
            }
        return out;
    };
    const std::vector<int8_t> A = unpack(A_packed, M, K, lda);
    const std::vector<int8_t> B = unpack(B_packed, K, N, ldb);
    fast::igemm_s8(M, N, K, A.data(), K, B.data(), N, C, ldc, /*accumulate=*/true);
}

} // namespace softaccelnpu
