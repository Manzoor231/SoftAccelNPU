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

// Cache-blocking sizes used by sgemm. mc is rounded down to a multiple of 6
// and nc to a multiple of 16. Not thread-safe against concurrent sgemm calls.
struct SgemmBlocking { size_t mc, kc, nc; };
SgemmBlocking get_sgemm_blocking();
void set_sgemm_blocking(const SgemmBlocking& b);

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

// How block columns are split across threads. Contiguous gives each thread
// the same number of consecutive columns (what parallel_for does). Balanced
// solves the multiway number-partitioning problem greedily (longest first,
// onto the least-loaded thread), which matters when columns hold different
// numbers of blocks. A regular mask (every Ramanujan mask here) has equal
// columns, so both schedules coincide.
enum class Schedule { Contiguous, Balanced };

void sgemm_block_sparse(size_t M, const float* X, size_t ldx,
                        const BlockSparseMatrix& W, float* Y, size_t ldy,
                        Schedule schedule = Schedule::Contiguous);

// Splits items with the given costs into `parts` lists of item indices.
std::vector<std::vector<size_t>> partition_work(const std::vector<size_t>& cost, size_t parts, Schedule schedule);

// INT4 weights x INT8 activations, for LLM decode (M = 1 to a few rows).
// Weights are values in [-8, 7], packed once (offline) into 16-column
// panels of 4-bit offset nibbles. Exact int32 output. See int4_decode.cpp.
struct Int4Weights {
    size_t K = 0, N = 0, Kp = 0, Np = 0;  // Kp: K rounded up to 4; Np: N rounded up to 16
    std::vector<uint8_t> data;
};
Int4Weights pack_int4_weights(const int8_t* W, size_t K, size_t N, size_t ldw);
void gemm_s8s4(size_t M, const int8_t* A, size_t lda, const Int4Weights& W, int32_t* C, size_t ldc);

// Block-sparse version: same mask format as BlockSparseMatrix, block a
// multiple of 16. Combines 4-bit storage with block sparsity.
struct BlockSparseInt4 {
    size_t K = 0, N = 0, block = 0;
    std::vector<std::vector<uint32_t>> rows;  // stored block rows per block column
    std::vector<Int4Weights> cols;            // stacked stored blocks per block column
};
BlockSparseInt4 make_block_sparse_int4(const int8_t* W, size_t K, size_t N, size_t block,
                                       const std::vector<uint8_t>& mask);
void gemm_s8s4_block_sparse(size_t M, const int8_t* A, size_t lda, const BlockSparseInt4& W,
                            int32_t* C, size_t ldc, Schedule schedule = Schedule::Contiguous);

// Young-diagram (staircase) weights. After sorting a layer's input and
// output units by norm (free: the neighbouring layers absorb the
// permutation), keep a Young diagram of blocks: block column j keeps the
// first kprefix[j] rows of W, with kprefix non-increasing. kprefix is the
// conjugate of the partition that lists how many blocks each block row keeps.
// Then Y[:, block j] = X[:, 0:kprefix[j]] * W[0:kprefix[j], block j]: a dense
// GEMM on contiguous prefixes, no gather and no index lists.
void sgemm_staircase(size_t M, const float* X, size_t ldx, const float* W, size_t ldw, size_t N,
                     const std::vector<uint32_t>& kprefix, size_t block, float* Y, size_t ldy,
                     Schedule schedule = Schedule::Balanced);

// Conjugate partition: given parts lam[0] >= lam[1] >= ..., returns mu with
// mu[j] = number of i with lam[i] > j, for j < width.
std::vector<uint32_t> conjugate_partition(const std::vector<uint32_t>& lam, size_t width);

// Ternary weights in {-1, 0, 1} times int8 activations, exact int32 output,
// with no multiply instruction (vpsignw + vpaddw). C = X * W. See ternary.cpp.
void gemm_ternary(size_t M, size_t N, size_t K, const int8_t* X, size_t ldx, const int8_t* W, size_t ldw,
                  int32_t* C, size_t ldc);

// Base-3 storage: 5 ternary weights per byte (1.6 bits per weight).
std::vector<uint8_t> pack_ternary_base3(const int8_t* w, size_t count);
void unpack_ternary_base3(const uint8_t* packed, size_t count, int8_t* w);

// Each entry kept independently with probability p: same expected density
// as a d-regular mask with p = d / n, but columns hold different counts.
std::vector<uint8_t> random_bernoulli_mask(size_t n, double p, uint32_t seed);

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
