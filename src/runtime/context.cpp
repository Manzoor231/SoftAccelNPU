#include "softaccelnpu/kernels.h"
#include "../kernels/internal_kernels.h"
#include <iostream>

namespace softaccelnpu {

// Returns a process-wide kernel owned by this function. Callers must not delete it.
MicroKernel* create_best_kernel() {
#ifdef __AVX2__
    static Avx2Kernel avx2;
    if (avx2.is_supported()) {
        return &avx2;
    }
#endif
    static ScalarKernel scalar;
    return &scalar;
}

} // namespace softaccelnpu
