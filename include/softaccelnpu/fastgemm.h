#pragma once

// Fast GEMM paths. All matrices are row-major with explicit leading
// dimensions. Every function here is checked against a plain reference in
// tests/test_kernels.cpp; see docs/math_review.md for the reasoning.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace softaccelnpu {
namespace fast {

// C = A * B (accumulate == false) or C += A * B (accumulate == true).
// BLIS-style: B is packed into 16-column panels, A into 6-row panels, both
// zero-padded, so every tile (tails included) runs the 6x16 AVX2 FMA kernel.
void sgemm(size_t M, size_t N, size_t K,
           const float* A, size_t lda,
           const float* B, size_t ldb,
           float* C, size_t ldc, bool accumulate);

// Same as sgemm on the calling thread only, for callers that parallelize
// at a coarser level.
void sgemm_serial(size_t M, size_t N, size_t K,
                  const float* A, size_t lda,
                  const float* B, size_t ldb,
                  float* C, size_t ldc, bool accumulate);

// C = A * B for int8 inputs with exact int32 results (vpmaddwd kernel).
// Exact for any int8 values, including -128, as long as each true result
// fits in int32 (always true for K <= 131072).
void igemm_s8(size_t M, size_t N, size_t K,
              const int8_t* A, size_t lda,
              const int8_t* B, size_t ldb,
              int32_t* C, size_t ldc, bool accumulate);

// Same kernel for int16 inputs. Arithmetic is modulo 2^32, so the result is
// exact whenever the true result fits in int32, even if a partial sum wraps.
void igemm_s16(size_t M, size_t N, size_t K,
               const int16_t* A, size_t lda,
               const int16_t* B, size_t ldb,
               int32_t* C, size_t ldc, bool accumulate);

// Packed INT4 (two's complement nibbles, element i in byte i/2, low nibble
// first, matching pack_int4) times packed INT4. Unpacks to int8 once
// (O(MK + KN) work), then runs igemm_s8 (O(MNK) work).
void igemm_s4(size_t M, size_t N, size_t K,
              const uint8_t* A_packed, const uint8_t* B_packed,
              int32_t* C, bool accumulate);

// Strassen-Winograd (7 multiplies, 15 additions per level) on top of sgemm.
// C = A * B. Recurses while M, N, K are even and >= cutoff, at most `levels`
// times. FP32 rounding error grows with each level; see docs/math_review.md.
void sgemm_strassen(size_t M, size_t N, size_t K,
                    const float* A, size_t lda,
                    const float* B, size_t ldb,
                    float* C, size_t ldc, int levels, size_t cutoff = 512);

// Integer Strassen-Winograd: int8 inputs, exact int32 output. Operand sums
// are formed in int16 (no rounding), products and sums in int32 modulo 2^32,
// so the result equals the plain product whenever that fits in int32.
void igemm_strassen_s8(size_t M, size_t N, size_t K,
                       const int8_t* A, const int8_t* B, int32_t* C,
                       int levels, size_t cutoff = 512);

// Block-sparse weights with a fixed block mask, for example a Ramanujan
// (optimal spectral expander) bipartite graph. Y = X * W where W is K x N in
// blocks of size `block`; mask[i * (N/block) + j] says whether block (i, j)
// is stored. Exact with respect to the dense product of X and the masked W.
struct BlockSparseMatrix {
    size_t K = 0, N = 0, block = 0;
    // For each block column j: the block-row indices that are stored, and the
    // stored blocks stacked vertically, (nnz_j * block) x block, row-major.
    std::vector<std::vector<uint32_t>> rows;
    std::vector<std::vector<float>> values;
};

BlockSparseMatrix make_block_sparse(const float* W, size_t K, size_t N, size_t block,
                                    const std::vector<uint8_t>& mask);

void sgemm_block_sparse(size_t M, const float* X, size_t ldx,
                        const BlockSparseMatrix& W, float* Y, size_t ldy);

// A random d-left-regular, d-right-regular bipartite graph on n + n vertices,
// as the union of d random perfect matchings (seeded). Friedman and later
// Marcus, Spielman and Srivastava show such graphs are close to, or can be
// chosen to be, Ramanujan. Returns an n x n 0/1 mask (row-major).
std::vector<uint8_t> random_regular_bipartite_mask(size_t n, size_t d, uint32_t seed);

// Second-largest singular value of the n x n 0/1 biadjacency matrix (power
// iteration with deflation of the top singular vector, which is all-ones for
// a biregular graph). A d-regular bipartite graph is Ramanujan when this is
// <= 2 * sqrt(d - 1).
double second_singular_value(const std::vector<uint8_t>& mask, size_t n, int iters = 300);

}  // namespace fast
}  // namespace softaccelnpu
