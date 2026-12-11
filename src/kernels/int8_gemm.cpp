#include "../kernels/internal_kernels.h"
#include "softaccelnpu/ops.h"
#include "softaccelnpu/fastgemm.h"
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
    // C = A * B, exact (vpmaddwd kernel in fast_igemm.cpp).
    fast::igemm_s8(M, N, K, A, lda, B, ldb, C, ldc, /*accumulate=*/false);
}

bool Int8Avx2Kernel::is_supported() const { return true; }

} // namespace softaccelnpu
