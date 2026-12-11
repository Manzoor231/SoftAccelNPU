#include "../kernels/internal_kernels.h"
#include "softaccelnpu/ops.h"
#include "softaccelnpu/cache_model.h"
#include "softaccelnpu/power_model.h"
#include <immintrin.h>
#include <iostream>
#include <thread>
#include <chrono>
#include <algorithm>

namespace softaccelnpu {

void Int8Avx2Kernel::gemm(const float*, const float*, float*, size_t, size_t, size_t, size_t, size_t, size_t) {
    std::cerr << "Warning: Int8Avx2Kernel::gemm (FP32) called. Use gemm_int8 for performance." << std::endl;
}

void Int8Avx2Kernel::gemm_int8(
    const int8_t* A, const int8_t* B, int32_t* C,
    size_t M, size_t N, size_t K,
    size_t lda, size_t ldb, size_t ldc
) {
    for (size_t m = 0; m < M; ++m) {
        size_t n = 0;
        for (; n + 8 <= N; n += 8) {
            __m256i acc = _mm256_setzero_si256();
            for (size_t k = 0; k < K; ++k) {
                __m256i a = _mm256_set1_epi32(static_cast<int32_t>(A[m * lda + k]));
                __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&B[k * ldb + n]));
                __m256i b = _mm256_cvtepi8_epi32(b8);
                acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(a, b));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&C[m * ldc + n]), acc);
        }
        for (; n < N; ++n) {
            int32_t acc = 0;
            for (size_t k = 0; k < K; ++k) {
                acc += static_cast<int32_t>(A[m * lda + k]) * static_cast<int32_t>(B[k * ldb + n]);
            }
            C[m * ldc + n] = acc;
        }
    }
    PowerModel::record_activity(2 * M * N * K, (M * K + K * N), 0.75f);
}

bool Int8Avx2Kernel::is_supported() const { return true; }

} // namespace softaccelnpu
