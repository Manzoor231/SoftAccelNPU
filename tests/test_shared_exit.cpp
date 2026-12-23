// Uses the shared library through its C API, then exits normally. On Windows,
// joining the worker threads while the DLL unloads deadlocks, so a process
// that used the thread pool never ended. CTest fails this test on a timeout.

#include "softaccelnpu/c_api.h"

#include <cstdio>

int main() {
    NpuTensorHandle A = npu_create_tensor(64, 64);
    NpuTensorHandle B = npu_create_tensor(64, 64);
    NpuTensorHandle C = npu_create_tensor(64, 64);
    npu_randomize_tensor(A);
    npu_randomize_tensor(B);
    npu_execute_gemm_extreme(A, B, C, 0.0f);  // starts the thread pool inside the library
    npu_delete_tensor(A);
    npu_delete_tensor(B);
    npu_delete_tensor(C);
    std::printf("done, exiting\n");
    return 0;
}
