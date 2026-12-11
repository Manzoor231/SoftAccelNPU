#include "softaccelnpu/ops.h"
#include "softaccelnpu/tensor.h"
#include "softaccelnpu/hardware_info.h"
#include <iostream>
#include <chrono>
#include <iomanip>

using namespace softaccelnpu;

int main() {
    std::cout << "================================================================" << std::endl;
    std::cout << "   SoftAccelNPU: INT4 path (gemm_extreme) timing                " << std::endl;
    std::cout << "================================================================\n" << std::endl;
    
    size_t M = 1024, N = 1024, K = 1024;  // INT4 kernel is scalar; larger sizes take minutes
    Tensor A(M, K);
    Tensor B(K, N);
    Tensor C(M, N);
    
    A.randomize();
    B.randomize();
    C.fill(0.0f);

    GemmOps::tune_tiling();

    // Extreme Mode: INT4 + 50% Sparsity + Packing
    std::cout << "\n--- INT4 GEMM (quantize + INT4 multiply + dequantize) ---" << std::endl;
    auto start = std::chrono::high_resolution_clock::now();
    
    GemmOps::gemm_extreme(A, B, C, 0.5f);
    
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;
    
    double ops = 2.0 * M * N * K;
    
    std::cout << "\nResults:" << std::endl;
    std::cout << "Time: " << std::fixed << std::setprecision(6) << diff.count() << " s" << std::endl;
    std::cout << "Throughput (single run): " << std::setprecision(2) << ops / (diff.count() * 1e9) << " GOPS" << std::endl;
    std::cout << "For quotable numbers use measured_bench (verified outputs, median of runs)." << std::endl;

    return 0;
}
