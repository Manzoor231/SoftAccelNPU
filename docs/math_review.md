# Math review and number-theory experiments (2026-12-11)

Goal: a software NPU on a desktop CPU with no NPU hardware. This review checks the math in each kernel, fixes root causes, and tests ideas from Ramanujan's work and from fast matrix multiplication. An idea stays only if the differential tests prove it correct and `npu_lab` shows it faster. Negative results are listed too.

All numbers come from `build/bin/npu_lab`, which checks every timed run against a reference. They were measured on a shared 4-vCPU cloud VM (Intel Xeon @ 2.10 GHz, AVX2 code only) and are provisional. That VM changes speed between processes (see item 8 of [benchmark_checklist.md](benchmark_checklist.md)), so compare rows from the same run. Raw data: [results/cloud-xeon-4vcpu-2026-12-11.json](results/cloud-xeon-4vcpu-2026-12-11.json). The Ryzen 5 3600 has not been measured yet.

## Results at a glance

| Path | Shape | Before | After | Status |
|------|-------|--------|-------|--------|
| FP32 GEMM | 1024³ | 128 GFLOPS | 205 GFLOPS | default |
| FP32, 1 row (LLM decode) | 1x1024x1024 | 1.1 GFLOPS | 7.5 GFLOPS | default |
| INT8 GEMM | 1024³ | 57 GOPS | 197 GOPS | default, exact |
| INT4 GEMM | 256³ before, 1024³ after | 1.7 GOPS | 112 GOPS | default, exact |
| Strassen-Winograd FP32, 1 level | 2048³ | 159 GFLOPS classical | 132 GFLOPS* | opt-in, slower here |
| Strassen-Winograd INT8, 1 level | 2048³ | 228 GOPS classical | 130 GOPS* | opt-in, exact, slower here |
| Ramanujan-graph block sparsity, density 1/4 | 256x2048x2048 | 120 GFLOPS dense | 452 GFLOPS* | opt-in, exact vs masked dense |
| Ramanujan-graph block sparsity, density 1/8 | 256x2048x2048 | 120 GFLOPS dense | 891 GFLOPS* | opt-in, exact vs masked dense |

\* Classical operation count (2MNK) divided by time. A path that does fewer operations shows a rate above the hardware peak; that is the point of those paths, and the rate column is only for comparing times.

## 1. Kernel math review

### FP32: the vector kernel almost never ran

`gemm_tiled` called the 6x16 FMA kernel only when a tile was exactly 6x16. Any other tile ran a scalar triple loop. With 4 threads and M = 1024, each thread got 256 rows, and 256 = 42 x 6 + 4, so every thread ended in scalar code. The kernel also read B with stride N.

Fix (`src/kernels/fast_sgemm.cpp`): BLIS loop order. B is packed into 16-column panels and A into 6-row panels, both zero-padded, so every tile, tails included, runs the vector kernel with unit-stride loads. Edge tiles compute a full 6x16 block into registers and store only the valid corner. Threads split the rows in whole 6-row panels.

For 1 to 4 rows (one LLM token at a time), packing B costs as much as the product, so a separate path streams B directly. That shape is memory-bound: it reads each weight once for 2 FLOP.

### INT8: half the throughput it could have

The kernel widened each int8 to int32 and used `vpmulld`: 8 products per instruction, 10-cycle latency on Zen 2, and no register blocking.

Fix (`src/kernels/fast_igemm.cpp`): `vpmaddwd` multiplies 16 int16 pairs and adds neighbours into 8 int32 lanes. B is packed so rows 2p and 2p+1 of a column sit side by side, and A so that a[2p] and a[2p+1] form one int32 to broadcast. Same 6x16 blocking as FP32.

Why not `vpmaddubsw` (32 products per instruction)? It needs one unsigned operand and saturates at int16. Offsetting A by +128 gives 255 x 127 x 2 = 64,770, which overflows int16. The sign trick (`|a|` times `sign(b, a)`) avoids that but adds one instruction per product pair, which cancels the gain on AVX2. On CPUs with AVX-VNNI (`vpdpbusd`) the trade-off changes.

### Exactness without overflow checks: arithmetic modulo 2³²

This is the one place where number theory pays directly. Integer addition and multiplication modulo 2³² form a ring, so a sum computed with wrapping int32 adds equals the true sum modulo 2³². When the true result fits in int32, the wrapped result is the true result, even if a partial sum overflowed on the way. `vpmaddwd`'s single overflow case (-32768 x -32768 twice) returns 0x80000000, which is also correct modulo 2³². The kernels therefore need no overflow checks and no int64 accumulators. The test `fast::igemm_s16 mod 2^32` forces the overflow and checks the result. All int32 adds in C++ go through `uint32_t` so the wrap is defined behaviour.

### INT4: decoding nibbles in the innermost loop

The kernel decoded both operands' nibbles inside the K x N inner loop, single-threaded: about 1.7 GOPS.

Fix: unpack each operand to int8 once (O(MK + KN) work), then run the INT8 kernel (O(MNK)). Weights stay 4-bit in memory until the call.

## 2. Ramanujan and number-theory ideas

Each idea is a hypothesis with a test. None of this proves an open problem; the open problems below are listed to say why they do not help here.

### Kept: Ramanujan graphs for structured sparsity

A d-regular bipartite graph is Ramanujan when its second-largest singular value is at most 2√(d-1), the smallest value any infinite family can reach. Such graphs are the best possible spectral expanders: with few edges, every output still depends on many inputs and information spreads in few layers. Marcus, Spielman and Srivastava proved in 2013 that bipartite Ramanujan graphs of every degree exist.

[Vooturi, Varma and Kothapalli](https://arxiv.org/abs/2006.13486) use products of Ramanujan graphs as block-sparsity masks and report 5 to 9 times faster inference than unstructured sparsity on GPUs at matched accuracy on CIFAR. On a CPU, block sparsity matters because it keeps the dense 6x16 kernel busy.

Prototype (`src/ops/expander.cpp`): a mask from d random perfect matchings, a power-iteration check of the Ramanujan bound, and a block-sparse GEMM that gathers the input blocks each output block reads and runs one dense GEMM per block column. Measured masks: λ₂ = 4.35 against a bound of 5.29 (d = 8), and λ₂ = 3.29 against 3.46 (d = 4), so both are Ramanujan. Speed: 3.8x and 7.4x faster than dense at densities 1/4 and 1/8, close to the ideal 4x and 8x. Output equals the dense product with the masked weights (test `sgemm_block_sparse vs masked dense`).

Open question: accuracy. A model must be trained or fine-tuned with the mask. This repo has no training code, so that part is unproven here.

### Kept, opt-in: Strassen-Winograd

Strassen's 2x2 scheme uses 7 multiplies instead of 8; Winograd's variant needs 15 additions. Implemented for FP32 and for integers (`src/ops/strassen.cpp`).

- Integers: block sums of int8 grow by at most 4x per level, so operands stay inside int16 for 3 levels and use the same `vpmaddwd` kernel. With arithmetic modulo 2³² the result is exact. Tested at 1, 2 and 3 levels.
- FP32: error grows with each level. Measured max error at 2048³: 9e-6 classical, 3e-5 one level, 1.3e-4 two levels.
- Speed, negative result: one level took 20% (FP32) and 25% to 75% (INT8, varies by run) more time than the packed kernel at 2048³ on the cloud VM, and two levels slower still. At 4096³ one FP32 level was faster in one run (532 ms against 633 ms) but inside the VM's noise. The 7 half-size products run less efficiently than one large product, and the 15 extra passes over memory cost more than the eighth of the multiplies they save. [Huang, Smith and van de Geijn](https://arxiv.org/abs/1605.01078) fix this by folding the additions into the packing routines and the micro-kernel, which moves the break-even size down to about 500 on one core. That is the next step if Strassen is pursued.

### Research note: Chinese Remainder Theorem (Ozaki scheme II)

[Ozaki, Uchino and Imamura](https://arxiv.org/abs/2504.08009) compute high-precision products from several small-integer GEMMs taken modulo coprime moduli, then rebuild the result with the CRT. On INT8 tensor cores this beats native FP64. On Zen 2 the INT8 kernel here runs at about the FP32 rate, so several INT8 products cannot beat one FP32 product. It may pay on CPUs with AVX-VNNI or AMX. Not prototyped.

### Next step: table lookup instead of multiplication (T-MAC)

[T-MAC](https://arxiv.org/abs/2407.00088) replaces low-bit weight multiplies with `vpshufb` table lookups and reports up to 4x the throughput of llama.cpp on CPUs for 1- to 4-bit weights. AVX2 has `vpshufb`. For INT4 and ternary weights this is the most promising next kernel.

### Considered and dropped

- **Ramanujan's continued fractions and fast series** for exp, tanh and GELU. Rational approximations of this kind are standard for activation functions, but activations are O(n²) next to the O(n³) GEMM, so they are not the bottleneck at these sizes. Worth revisiting when a full transformer layer is profiled.
- **Ramanujan sums and the Ramanujan periodicity transform.** They give integer-valued bases for detecting periodic signals. No mapping to GEMM was found.
- **The matrix multiplication exponent ω.** The best bound fell to [ω < 2.371177](https://arxiv.org/abs/2608.16884) in August 2026, partly found with AlphaEvolve. These algorithms only win for matrices far larger than any memory, so they do not help a desktop NPU.
- **AlphaEvolve's 48-multiplication 4x4 scheme** ([DeepMind, 2025](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/)). It saves 1 of 49 multiplies and works over complex numbers. For real matrices on SIMD hardware the extra additions cost more than the saved multiply.

## 3. Findings that were not obvious

1. The old FP32 kernel's speed came almost entirely from scalar code, because 256 rows per thread is not a multiple of 6.
2. Wrapping int32 arithmetic is exact, not a bug, whenever the final answer fits. That removes every overflow check from the integer paths.
3. `vpmaddubsw`, the instruction most INT8 CPU kernels use, overflows for the full int8 range unless one operand avoids -128 or an extra instruction is spent. The `vpmaddwd` kernel is exact for all values.
4. Integer Strassen is exact, unlike FP32 Strassen. Its speed problem is memory traffic, not accuracy.
5. Random regular graphs already meet the Ramanujan bound at these sizes, so the mask needs no algebraic construction.
6. On the cloud VM the same binary runs one kernel at two speeds, about 9 ms and 16 ms, from one process to the next. Only same-run comparisons from that VM mean anything.

## 4. Round 2: partitions, highly composite numbers, and how AI labs attack math

Raw data for this section: [results/cloud-xeon-4vcpu-2026-12-11-round2.json](results/cloud-xeon-4vcpu-2026-12-11-round2.json), same cloud VM, same caveats.

### How AI systems have made progress on math, and what we copied

- Anthropic, August 2026: an unreleased Claude model [raised the proven share of Riemann zeta zeros on the critical line from 41.6% to 67.2%](https://www.anthropic.com/research/riemann-zeta). This is progress on a related bound, not a proof of the Riemann hypothesis. The method: about 650 ideas that failed, then about 60 subagents that wrote numerical checks, searched 54 papers for prior results, hunted counterexamples, and produced a Lean proof that passes the standard checker. A separate November 2026 claim by an Anthropic mathematician of a full proof, released as Lean code, was [still under assessment](https://www.opb.org/article/2026/11/21/anthropic-worker-claims-to-have-solved-a-holy-grail-of-math-problems-with-the-help-of-ai/) when this was written.
- OpenAI, May 2026: an unreleased model [disproved Erdős's unit distance conjecture](https://www.eweek.com/news/openai-ai-erdos-geometry-conjecture/), checked by outside mathematicians. Earlier "solved" Erdős problems turned out to be [already solved in the literature](https://www.quantamagazine.org/how-ai-tore-through-a-mathematical-community-20260803/), so literature search is part of the work.
- Google DeepMind's AlphaEvolve: a language model proposes programs, an automatic evaluator scores them, and the best survive.

The common pattern is to generate many candidates, run every one through an automatic verifier, and keep only what passes. This repo now works the same way. `tests/test_kernels.cpp` is the verifier, `npu_lab` is the scorer and rejects any timed run whose output is wrong, and `npu_lab --group tune` is a small verified search.

### Highly composite numbers as block sizes: negative result

Hypothesis: block sizes with many divisors (120, 180, 240, 360, 720), Ramanujan's highly composite numbers, leave fewer partial tiles than powers of two, so they should run faster.

Test: `npu_lab --group tune` searches K blocks {128, 256, 512} with M blocks {48, 96, 192, 384} (powers of two times the 6-row tile) against K blocks {120, 240, 360, 720} with M blocks {60, 120, 180, 240, 360}. Each candidate gets 3 verified runs, then the winners are re-measured.

Result: across four 1024³ runs and one 2048³ run, the winning family flipped (powers of two won 3 times, highly composite 2 times), and the gaps were inside the run-to-run range. Matrix sizes in models are powers of two (4096, 11008 = 2⁸ x 43), so divisibility of the block size does not remove tails anyway. An interleaved A/B test (25 alternating runs) found one real effect: K block 512 instead of 256 is 6% to 7% faster at both sizes (13.7 ms against 14.5 ms at 1024³; 63.3 ms against 68.3 ms at 2048³). The default stays at 256. The cloud Xeon has 48 KB L1 and 2 MB L2, the Ryzen 5 3600 has 32 KB and 512 KB, and a 512-deep B panel (32 KB) would fill the Ryzen's L1. Run `npu_lab --group tune` on the Ryzen before changing it.

### Where divisibility does matter: splitting work across 12 threads

The Ryzen 5 3600 has 12 hardware threads, and 12 is highly composite. Splitting work evenly needs the number of work units to be divisible by the thread count. Model calculation, not a benchmark (`python tools/balance_model.py`): with 64 block columns on 12 threads, the busiest thread gets 6 columns against a mean of 5.33, so it takes 12.5% longer than a perfect split. 64 is not divisible by 3. On 4 threads the split is exact.

### Partitions: work splitting and the offset decomposition

Ramanujan's partition work counts the ways to write n as a sum. Partition counting itself has no role in a GEMM. Two partition problems do.

1. Number partitioning across threads. Splitting block columns with different costs across threads so the busiest thread finishes first is the multiway number-partitioning problem (NP-hard). `partition_work` uses the greedy longest-first rule, which Graham proved is within 4/3 of optimal. Model results: with a random mask of the same density as a Ramanujan mask, an even split leaves the busiest of 12 threads 28% to 60% over the mean. Greedy partitioning brings that to 5% to 9%. A Ramanujan mask is regular, so every column has the same cost: the partition is trivial and only the divisibility loss above remains. Measured on 4 threads at 1x4096x4096, regular and random masks ran at the same speed (0.18 to 0.25 ms, inside the noise). With 16 columns per thread the random counts average out, and thread dispatch dominates a call this short. The 12-thread gap needs the Ryzen to confirm.
2. Splitting each weight as w = u - 8. This is the decomposition behind the new INT4 kernel, described next.

### Kept: exact fused INT4 decode kernel

LLM text generation multiplies one token's activations by every weight matrix, so it reads each weight once per token and memory traffic sets the speed. FP32 weights cost 4 bytes, INT4 half a byte.

`gemm_s8s4` (src/kernels/int4_decode.cpp) keeps weights 4-bit in memory and multiplies them by int8 activations. The math is all exact:

- Each weight w in [-8, 7] is stored as u = w + 8 in [0, 15], so sum a·w = sum a·u - 8 sum a. The second term is one number per token.
- `vpmaddubsw` multiplies 32 unsigned bytes by 32 signed bytes and adds neighbours into int16 with saturation. With u ≤ 15 and |a| ≤ 128, a pair is at most 2·15·128 = 3840, so it never saturates. For full int8 weights the same instruction overflows, which is why the INT8 GEMM uses `vpmaddwd`.
- 8 pair sums fit in int16 (8·3840 = 30720 < 32767), so 8 results are added before one widening step. The bound is tight: allowing 9 makes the worst-case test fail (checked by mutation).

Measured, 1x4096x4096 (one token, a 4096-wide layer): FP32 3.2 ms, INT8 through the GEMM path 8.3 ms, the old INT4 path 29.6 ms, fused INT4 0.68 ms. With 4 tokens: FP32 13.4 ms, fused INT4 1.24 ms.

### Combined: Ramanujan mask plus 4-bit weights

`gemm_s8s4_block_sparse` stores only the blocks a Ramanujan mask keeps, in the same 4-bit format. One token through a 4096-wide layer: dense INT4 0.79 ms, Ramanujan mask at density 1/4 0.25 ms, at density 1/8 0.18 ms. That is 17x less time than FP32 dense (3.2 ms), from 32x fewer weight bytes at density 1/4. The gain falls short of the density ratio because a 0.2 ms call is dominated by thread dispatch and gathering the activations. The model-accuracy question for masks is still open.

## 5. Open items

- Re-run `npu_lab` and `measured_bench` on the Ryzen 5 3600 and replace the provisional numbers.
- Strassen with additions fused into packing.
- A T-MAC style lookup kernel for INT4 and ternary weights.
- A fused INT8 decode kernel (INT8 weights at one token still go through the GEMM packing path: 8.3 ms).
- `npu_lab --group tune` and `--group combo` on the Ryzen: K block 512, and the 12-thread balance model.
- Train or fine-tune a small model with a Ramanujan block mask to measure accuracy.
