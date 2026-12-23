// Fused INT4-weight x INT8-activation GEMM for LLM decode (few rows).
// See include/softaccelnpu/fastgemm.h.
//
// The math (all exact, no rounding):
//
// 1. Offset decomposition. A weight w in [-8, 7] is stored as the unsigned
//    nibble u = w + 8 in [0, 15]. Then sum_k a_k w_k = sum_k a_k u_k
//    - 8 sum_k a_k. The second term is one row sum per activation row,
//    computed once and shared by every output column.
//
// 2. Why the offset matters: vpmaddubsw multiplies unsigned bytes by signed
//    bytes, 32 at a time, and adds neighbours into int16 with saturation.
//    With u <= 15 and |a| <= 128 each pair is at most 2 * 15 * 128 = 3840, so
//    it never saturates. (For int8 x int8 the same instruction overflows,
//    which is why the INT8 GEMM uses vpmaddwd instead.)
//
// 3. Delayed widening. 8 pair sums fit in int16 (8 * 3840 = 30720 < 32767),
//    so 8 vpmaddubsw results are added in int16 before one vpmaddwd widens
//    them to int32. That halves the widening work.
//
// Weights stay 4-bit in memory, a quarter of INT8 and an eighth of FP32.
// Decode reads every weight once per token, so bytes moved set the speed.

#include "softaccelnpu/fastgemm.h"
#include "softaccelnpu/thread_pool.h"

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <numeric>
#include <vector>

namespace softaccelnpu {
namespace fast {
namespace {

constexpr size_t PANEL = 16;  // output columns per panel
constexpr size_t QUAD = 4;    // K values per 32-byte group

// Byte i of a 32-byte group for k-quad t holds column (i / 4) of the low
// half in its low nibble and column 8 + i / 4 in its high nibble, both at
// k = 4t + i % 4. After masking, each half is the [k0 k1 k2 k3] x 8 columns
// layout vpmaddubsw + vpmaddwd reduce into 8 int32 column sums.
inline size_t group_offset(size_t panel, size_t quad, size_t quads) { return (panel * quads + quad) * 32; }

// One panel, one activation row: out[0..15] = sum_k u[k][col] * a[k].
inline void panel_dot(const uint8_t* wp, size_t quads, const int8_t* a, int32_t* out) {
    const __m256i mask = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc_lo = _mm256_setzero_si256(), acc_hi = _mm256_setzero_si256();
    size_t t = 0;
    while (t < quads) {
        const size_t end = std::min(quads, t + 8);  // 8 int16 additions stay below 32767
        __m256i s_lo = _mm256_setzero_si256(), s_hi = _mm256_setzero_si256();
        for (; t < end; ++t) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + t * 32));
            int32_t a4;
            std::memcpy(&a4, a + t * QUAD, 4);
            const __m256i av = _mm256_set1_epi32(a4);
            const __m256i lo = _mm256_and_si256(v, mask);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
            s_lo = _mm256_add_epi16(s_lo, _mm256_maddubs_epi16(lo, av));
            s_hi = _mm256_add_epi16(s_hi, _mm256_maddubs_epi16(hi, av));
        }
        acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(s_lo, ones));
        acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(s_hi, ones));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), acc_lo);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 8), acc_hi);
}

// Runs rows of A (each already padded to W.Kp) against panels [q0, q1).
void run_panels(size_t M, const int8_t* A, size_t lda, const Int4Weights& W, int32_t* C, size_t ldc,
                size_t q0, size_t q1, const std::vector<int32_t>& rowsum) {
    const size_t quads = W.Kp / QUAD;
    alignas(32) int32_t tmp[PANEL];
    for (size_t q = q0; q < q1; ++q) {
        const uint8_t* wp = W.data.data() + group_offset(q, 0, quads);
        const size_t n0 = q * PANEL, nv = std::min(PANEL, W.N - n0);
        for (size_t m = 0; m < M; ++m) {
            panel_dot(wp, quads, A + m * lda, tmp);
            const int32_t corr = 8 * rowsum[m];
            for (size_t j = 0; j < nv; ++j) C[m * ldc + n0 + j] = tmp[j] - corr;
        }
    }
}

// Copies M rows of A into rows of length Kp with zero padding, and returns
// each row's sum (for the offset correction).
std::vector<int8_t> pad_rows(size_t M, size_t K, size_t Kp, const int8_t* A, size_t lda, std::vector<int32_t>& rowsum) {
    std::vector<int8_t> out(M * Kp, 0);
    rowsum.assign(M, 0);
    for (size_t m = 0; m < M; ++m) {
        std::memcpy(out.data() + m * Kp, A + m * lda, K);
        rowsum[m] = std::accumulate(A + m * lda, A + m * lda + K, 0);
    }
    return out;
}

}  // namespace

Int4Weights pack_int4_weights(const int8_t* W, size_t K, size_t N, size_t ldw) {
    Int4Weights out;
    out.K = K;
    out.N = N;
    out.Kp = (K + QUAD - 1) / QUAD * QUAD;
    out.Np = (N + PANEL - 1) / PANEL * PANEL;
    const size_t quads = out.Kp / QUAD, panels = out.Np / PANEL;
    out.data.assign(panels * quads * 32, 0x88);  // padding stores u = 8, i.e. w = 0
    for (size_t q = 0; q < panels; ++q)
        for (size_t t = 0; t < quads; ++t) {
            uint8_t* g = out.data.data() + group_offset(q, t, quads);
            for (size_t i = 0; i < 32; ++i) {
                const size_t k = t * QUAD + i % 4;
                const size_t c_lo = q * PANEL + i / 4, c_hi = c_lo + 8;
                const uint8_t u_lo = (k < K && c_lo < N) ? static_cast<uint8_t>(W[k * ldw + c_lo] + 8) : 8;
                const uint8_t u_hi = (k < K && c_hi < N) ? static_cast<uint8_t>(W[k * ldw + c_hi] + 8) : 8;
                g[i] = static_cast<uint8_t>((u_lo & 0x0F) | ((u_hi & 0x0F) << 4));
            }
        }
    return out;
}

void gemm_s8s4(size_t M, const int8_t* A, size_t lda, const Int4Weights& W, int32_t* C, size_t ldc) {
    if (M == 0 || W.N == 0) return;
    std::vector<int32_t> rowsum;
    const std::vector<int8_t> Ap = pad_rows(M, W.K, W.Kp, A, lda, rowsum);
    const size_t panels = W.Np / PANEL;
    get_thread_pool().parallel_for(0, panels, [&](size_t q0, size_t q1) {
        run_panels(M, Ap.data(), W.Kp, W, C, ldc, q0, q1, rowsum);
    });
}

BlockSparseInt4 make_block_sparse_int4(const int8_t* W, size_t K, size_t N, size_t block,
                                       const std::vector<uint8_t>& mask) {
    BlockSparseInt4 S;
    S.K = K;
    S.N = N;
    S.block = block;
    const size_t kb = K / block, nb = N / block;
    S.rows.resize(nb);
    S.cols.resize(nb);
    std::vector<int8_t> stacked;
    for (size_t j = 0; j < nb; ++j) {
        stacked.clear();
        for (size_t i = 0; i < kb; ++i) {
            if (!mask[i * nb + j]) continue;
            S.rows[j].push_back(static_cast<uint32_t>(i));
            for (size_t r = 0; r < block; ++r) {
                const int8_t* src = W + (i * block + r) * N + j * block;
                stacked.insert(stacked.end(), src, src + block);
            }
        }
        S.cols[j] = pack_int4_weights(stacked.data(), S.rows[j].size() * block, block, block);
    }
    return S;
}

std::vector<std::vector<size_t>> partition_work(const std::vector<size_t>& cost, size_t parts, Schedule schedule) {
    std::vector<std::vector<size_t>> out(parts);
    if (schedule == Schedule::Contiguous) {
        // What parallel_for does: equal counts of consecutive items.
        const size_t per = (cost.size() + parts - 1) / parts;
        for (size_t i = 0; i < cost.size(); ++i) out[i / per].push_back(i);
        return out;
    }
    // Greedy longest-processing-time: largest item first, onto the least
    // loaded part. Graham (1969) bounds its makespan by 4/3 of optimal.
    std::vector<size_t> order(cost.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return cost[a] > cost[b]; });
    std::vector<size_t> load(parts, 0);
    for (size_t i : order) {
        const size_t p = static_cast<size_t>(std::min_element(load.begin(), load.end()) - load.begin());
        out[p].push_back(i);
        load[p] += cost[i];
    }
    return out;
}

void gemm_s8s4_block_sparse(size_t M, const int8_t* A, size_t lda, const BlockSparseInt4& W, int32_t* C,
                            size_t ldc, Schedule schedule) {
    const size_t b = W.block, nb = W.N / b;
    ThreadPool& pool = get_thread_pool();
    const size_t T = std::max<size_t>(1, pool.num_threads());
    std::vector<size_t> cost(nb);
    for (size_t j = 0; j < nb; ++j) cost[j] = W.rows[j].size() + 1;  // +1: an empty column still costs a write
    const auto assignment = partition_work(cost, T, schedule);
    pool.parallel_for(0, T, [&](size_t t0, size_t t1) {
        std::vector<int8_t> gathered;
        std::vector<int32_t> rowsum(M);
        for (size_t t = t0; t < t1; ++t)
            for (size_t j : assignment[t]) {
                const Int4Weights& Wj = W.cols[j];
                const size_t nnz = W.rows[j].size();
                if (nnz == 0) {
                    for (size_t m = 0; m < M; ++m) std::fill_n(C + m * ldc + j * b, b, 0);
                    continue;
                }
                // Gather the activation blocks this column reads, padded to Kp.
                gathered.assign(M * Wj.Kp, 0);
                for (size_t m = 0; m < M; ++m) {
                    int32_t s = 0;
                    for (size_t r = 0; r < nnz; ++r) {
                        const int8_t* src = A + m * lda + W.rows[j][r] * b;
                        std::memcpy(gathered.data() + m * Wj.Kp + r * b, src, b);
                        s += std::accumulate(src, src + b, 0);
                    }
                    rowsum[m] = s;
                }
                run_panels(M, gathered.data(), Wj.Kp, Wj, C + j * b, ldc, 0, Wj.Np / PANEL, rowsum);
            }
    });
}

}  // namespace fast
}  // namespace softaccelnpu
