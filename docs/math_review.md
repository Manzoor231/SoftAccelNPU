# Math review and number-theory experiments (2026-12-11)

Goal: a software NPU on a desktop CPU with no NPU hardware. This review checks the math in each kernel, fixes root causes, and tests ideas from Ramanujan's work and from fast matrix multiplication. An idea stays only if the differential tests prove it correct and `npu_lab` shows it faster. Negative results are listed too.

All numbers come from `build/bin/npu_lab`, which checks every timed run against a reference. They were measured on a shared 4-vCPU cloud VM (Intel Xeon @ 2.10 GHz, AVX2 code only) and are provisional. That VM changes speed between processes (see item 8 of [benchmark_checklist.md](benchmark_checklist.md)), so compare rows from the same run. Raw data: [results/cloud-xeon-4vcpu-2026-12-11.json](results/cloud-xeon-4vcpu-2026-12-11.json). Round 5 ran on a different host of the same kind (Intel Xeon @ 2.80 GHz, see section 7). Ryzen 5 3600 results were added on 2026-12-24 in [benchmarks.md](benchmarks.md) and [results/ryzen-5-3600-2026-12-24.json](results/ryzen-5-3600-2026-12-24.json); this document still quotes the VM.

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
| Ternary, multiplication-free (`vpsignw`) | 256x2048x2048 | 20.0 ms FP32 | 21.9 ms | opt-in, exact, 1.6-bit weights, no speed win |
| RR gap weights, table lookup, no multiply (round 5, 2.80 GHz host) | 256x2048x2048 | 18.75 ms FP32 | 5.42 ms | opt-in, exact, 1 bit per weight of information, 6-bit activations |
| RR gap weights, one token (round 5, 2.80 GHz host) | 1x4096x4096 | 0.66 ms INT4 | 0.40 ms | opt-in, exact |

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

## 5. Round 3: partition theory for weights and ML

Raw outputs: [results/partition_lab-2026-12-11.txt](results/partition_lab-2026-12-11.txt) (accuracy, from `tools/partition_lab/`) and [results/cloud-xeon-4vcpu-2026-12-11-round3-young.json](results/cloud-xeon-4vcpu-2026-12-11-round3-young.json) (speed). Accuracy comes from a 64-256-256-10 MLP trained here with numpy on the scikit-learn digits set: 1,797 images of 8x8 pixels, 30% held out for testing (540 images, so one image is 0.19%). It is a small task. Mean of 5 seeds, with the range.

### What is new and what is not

We searched for prior work on each idea. Additive powers-of-two quantization ([Li et al., ICLR 2020](https://arxiv.org/abs/1909.13144)) already writes weights as sums of powers of two. Mixed-precision quantization already splits a bit budget across layers. Nested prefixes of units are known from [nested dropout](https://arxiv.org/abs/1402.0915) and Matryoshka models, and tile-wise sparsity exists. We did not find the following in our search, but we cannot rule out that it exists:

- Young-diagram weight masks: sort a layer's units by norm (free, because the neighbouring layers absorb the permutation), then keep a staircase of blocks chosen by an exact dynamic program over integer partitions of the block budget.
- Running that mask as dense GEMMs on contiguous prefixes, where the prefix lengths are the conjugate partition and the thread split balances the conjugate's parts.

### Young-diagram masks

A partition λ₁ ≥ λ₂ ≥ … of a block budget is a Young diagram: block row i keeps its first λᵢ blocks. The rectangle used by Matryoshka-style models is one special partition. Choosing the best diagram means choosing the partition that keeps the most squared weight. `young_dp` solves that exactly in O(rows x columns x budget). `test_young_dp.py` checks it against brute force over every partition on 73 cases. The first version failed that check when a part was wider than the remaining budget, and that was fixed.

Kernel: the conjugate partition μ gives, for each block column, how many rows it keeps. So each output block is one dense GEMM on a prefix of the input and of the weight rows: `sgemm_staircase`. It needs no index lists and no gather.

Results at the same density:

| Density | Mask | Weight energy kept | Accuracy after pruning | After 10 fine-tune epochs |
|--------:|------|-------------------:|-----------------------:|--------------------------:|
| 1/4 | best blocks by magnitude (unrestricted) | 0.349 | 83.9% | 98.3% |
| 1/4 | Young diagram (DP) | 0.347 | 80.7% | 98.3% |
| 1/4 | rectangle (Matryoshka shape) | 0.331 | 81.3% | 98.1% |
| 1/4 | Ramanujan random | 0.251 | 92.8% | 98.0% |
| 1/16 | best blocks by magnitude | 0.116 | 52.7% | 94.6% |
| 1/16 | Young diagram (DP) | 0.116 | 54.7% | 94.9% |
| 1/16 | rectangle | 0.111 | 57.6% | 95.1% |
| 1/16 | Ramanujan random | 0.063 | 65.8% | 96.6% |

Dense accuracy is 98.3%. Unstructured magnitude pruning, which has no fast CPU kernel, stays at 98.1% even at 1/16.

- The staircase restriction costs almost nothing: the Young diagram keeps 99% to 100% of the energy of the best unrestricted block choice, and matches its accuracy.
- Surprise: the Ramanujan mask, which ignores the weights and keeps the least energy, gives the best accuracy at low density, both before fine-tuning (65.8% against 52.7%) and after (96.6% against 94.6%, with ranges that do not overlap). Magnitude-based masks cut weak units off entirely, while an expander keeps every unit connected, and connectivity matters more than kept energy here. A hybrid that gives each row one expander block and fills the rest with a Young diagram landed in between (97.5% at 1/8, against 97.6% for the pure expander).

Speed, 2048x2048 weights at density 1/4 (256 of 1024 blocks), 4 threads:

| Rows | Dense | Ramanujan block mask | Young, even split | Young, balanced split |
|-----:|------:|---------------------:|------------------:|----------------------:|
| 256 (prefill) | 19.2 ms | 5.07 ms | 5.22 ms | 3.85 ms |
| 1 (decode) | 0.81 ms | 0.25 ms | 0.30 ms | 0.25 ms |

Across 5 runs at 256 rows, the balanced Young kernel took 3.05 to 3.85 ms, against 3.21 to 5.07 ms for the scattered mask. It skips the gather of the input columns. The balanced split, which applies partitioning to the conjugate's unequal parts, beat the even split in every run (by about 20%). At one row the two masks tie.

### Sum-of-parts codebook (multiply-free)

Each weight is stored as a scale times one of 15 levels, sums of at most two of {1, 1/2, 1/4, 1/8, 1/16} with a sign. A multiply becomes two shifts and an add. Accuracy with 4 bits and no fine-tuning: 98.3% (range 98.0 to 98.7) against 98.2% for uniform INT4. The two are equal within the noise, so the codebook keeps accuracy while removing multiplies. This is APoT's idea, confirmed on this task. It is not new. No AVX2 kernel yet: on a CPU, shifts are not cheaper than the multiply-add the INT4 kernel already uses, so the benefit is for multiplier-free hardware.

### Bit budget as a partition (and a mistake we caught)

Split a total number of bits across the rows of each layer (0 to 8 bits per row) by exact DP over the budget, weighting each row's error by the power of its inputs. The first run showed 94.1% against 62.8% for uniform 2-bit, but the uniform baseline scaled by the maximum weight, which is a poor choice at 2 bits. With the uniform scale also chosen to minimize error, the results are:

| Average bits | Uniform | DP allocation |
|-------------:|--------:|--------------:|
| 3 | 97.9% | 98.0% |
| 2 | 95.7% | 95.9% |
| 1.5 | not possible | 94.3% |
| 1 | 87.1% | 87.2% |

The DP allocation ties uniform at equal bits. Its real use is fractional budgets: 1.5 bits per weight gives 94.3%, between 1-bit (87.1%) and 2-bit (95.7%).

### Dropped

- Rogers-Ramanujan identities and q-series as activation approximations: no mechanism found that beats a standard polynomial or rational approximation, and activations are not the bottleneck.
- Counting partitions (p(n), the Hardy-Ramanujan formula) as a design tool: it measures how many masks or allocations exist, which justifies the DP over brute force, but it does not improve a result.

## 6. Round 4: multiplication-free training with Rogers-Ramanujan gap codes

Goal: train a small network using only adds, shifts, compares and table lookups, so that training needs no multiplier, and compare it fairly with ordinary training.

### Prior art (what is not new)

- Ternary weights: BitNet b1.58 and the MatMul-free LM. They train in float with a straight-through estimator; only inference is multiply-free.
- AdderNet (L1 distance instead of products) and DeepShift (power-of-two weights). Their training still uses float multiplies.
- LNS-Madam (arXiv 2106.13914): logarithmic number system training. It still uses constant multiplies through lookup tables and a square-root normalizer.
- Term quantization (Kung, McDanel, Zhang, SC 2020): keep the top few power-of-two terms of each value. It is the closest idea to ours, but used only for inference.

### What we built

**Rogers-Ramanujan gap codes (RR codes).** Each activation and gradient keeps its k leading digits in non-adjacent form: signed powers of two whose exponents differ by at least 2. That is the difference-2 condition in the first Rogers-Ramanujan identity, where partitions into parts that differ by at least 2 are counted. The condition is what makes truncation safe. The dropped tail is always smaller than one third of the last kept term, so the relative error is at most 1/2, 1/8 and 1/32 for k = 1, 2 and 3. These bounds are measured (`tools/multfree/test_mf_ops.py`). The mean errors are 17%, 3% and 0.5%. A first version used greedy nearest power of two and broke the gap condition (11 became 8 + 4 - 1); the test caught it.

**The training loop** (`tools/multfree/multfree_train.py`):
- ternary weights from integer latent weights by two compares;
- the forward and backward passes as selects and adds;
- weight gradients as exponent additions and shifts (code times code);
- a multiclass hinge loss, whose gradient is plus or minus one;
- normalization by a shift chosen from the top bit;
- momentum with decay 1 - 2^-3 and step 2^-3, both shifts.

**Proof that it does not multiply.** `check_no_multiply.py` walks the Python syntax tree. It rejects `*`, `@`, `/`, `//`, `**`, `%` and calls such as `dot`, `matmul`, `mean`, `exp` or `sqrt`. A planted `np.dot(...) * 3` was caught. CI runs this check.

**Combining the pieces is new as far as we found.** The parts are known: NAF digits, ternary weights, shifts. We found no published method that trains end to end with no multiplies at all, using gap-constrained power-of-two codes for activations and gradients. We cannot rule out work we did not find.

### Results (digits, 64-128-128-10, 40 epochs, 3 seeds, same split)

Hyperparameters were chosen on a validation split taken from the training set, never on the test set. Raw output: `docs/results/multfree-2026-12-12.txt`.

| Method | Test accuracy (mean) | Range |
|---|---:|---:|
| FP32, Adam, cross-entropy (normal training) | 98.1% | 97.6-98.7 |
| FP32, SGD, hinge (same loss as ours) | 97.5% | 97.2-97.8 |
| Ternary weights, float STE (BitNet-style) | 97.5% | 97.4-97.6 |
| **Multiplication-free, RR k=1** | 95.4% | 94.6-95.9 |
| **Multiplication-free, RR k=2** | **97.4%** | 96.1-98.5 |
| Multiplication-free, RR k=3 | 96.8% | 96.3-97.6 |

At k=2 the multiplication-free run matches float training with the same loss, and is 0.7 points below Adam. The spread across seeds is wider. k=3 coming out below k=2 is not explained: the step size was tuned at k=2.

**Memory per weight:**
- Training state: int16 latent weight plus int16 momentum, 32 bits. FP32 Adam keeps weight, gradient and two moments: 128 bits.
- Inference: ternary weights packed 5 per byte (base 3), 1.6 bits, compared with 32 bits for FP32.
- Activations at k=2: two signs and two exponents, about 10 bits.

**Speed:**
- The C++ kernel `fast::gemm_ternary` uses `vpsignw` and `vpaddw`. The object file contains no vector multiply instructions.
- At 256x2048x2048 on the cloud Xeon (`npu_lab --group ternary`, every run verified), it took 21.9 ms. FP32 FMA took 20.0 ms and INT8 `vpmaddwd` took 19.0 ms.
- **On a CPU with fused multiply-add there is no speed win.** Multipliers on these chips are cheap and fully pipelined. The benefit is the 20x smaller weights, plus hardware with no multiplier at all.
- The Python trainer is 50 to 100 times slower than the numpy float baselines, because it emulates codes with many integer array operations while the float baselines call optimized BLAS. Its timing says nothing about the method. Round 5 adds a native C++ trainer (section 7).

### Ramanujan ideas that were looked at and not used

- Mock theta functions and q-series: no operation in training needs them. We found no mechanism that turns them into fewer or cheaper operations.
- Ramanujan's continued fractions: good for approximating functions such as exp or tanh. The hinge loss and ReLU need none of those, so there was nothing to approximate.
- Partition congruences (p(5n+4) divisible by 5 and similar): no link to arithmetic cost found.

## 7. Round 5: Rogers-Ramanujan gap weights, a lookup kernel with no multiplies, and native training

Goal: move the multiplication-free path from Python into the library itself, as C++ kernels and a C++ trainer. Search the newest work first, invent what is missing, then run it on this NPU and check it. Round 4 showed that the ternary sign-flip kernel is not faster than FP32 on a CPU with fused multiply-add. So the first question was whether any multiplication-free kernel can actually beat FP32 here.

### Newest prior art (searched 2026-12-11 and 12)

- **Table lookup for low-bit weights in CPU inference.** bitnet.cpp TL1 and TL2 (arXiv 2502.11880), T-MAC (2407.00088) and Vec-LUT (2512.06443). The weights are trained in float.
- **Sherry (2601.07892, January 2026)** is the closest work. It uses 3:4 sparse ternary weights, stored as a sign plus a 4-bit index per group of 4 (1.25 bits per weight). Groups are looked up with `vpshufb`, and the model is trained with float quantization-aware training. "One small table per group of 4 weights" is therefore not new.
- **Multiply-free ternary products.** FairyFuse (2604.20913) does a ternary matrix-vector product on CPU with AVX-512 masked add and subtract. BITCOS (2609.16338) stores a presence bitmap plus signs, below 1.58 bits per weight. Sparse-BitNet (2603.05168) and TENET (2509.13765) cover sparse ternary.
- **Training.**
  - TernGrad: ternary gradients, used to save communication.
  - Lion (2302.06675): updates by the sign of the momentum.
  - SR-STE: N:M sparse training that decays the pruned weights.

  Every one of these trains with float arithmetic.

### The invention: gap weights are NAF digits

**RR gap weights.** These are ternary weights in which two nonzero weights in the same column are never neighbours along K. This is the Rogers-Ramanujan difference-2 condition, applied to positions rather than to the parts of a partition.

**Why the condition gives a small code.**
- A group of 4 such weights (w0, w1, w2, w3) is exactly the non-adjacent form (NAF) of the integer u = w0 + 2w1 + 4w2 + 8w3.
- Every u in [-10, 10] has exactly one NAF, so there are 21 possible groups, against 81 for unconstrained ternary.
- NAF(-u) = -NAF(u). A group can therefore be stored as |u| (4 bits) plus a sign bit.

**Why it can be computed without multiplies.**
- Each group has at most 2 nonzeros. Its product with 4 activations is therefore one of 11 signed sums of at most two activations: 0, x0, x1, x2 - x0, x2, x2 + x0, x3 - x1, x3 - x0, x3, x3 + x0, x3 + x1.
- With 6-bit activations (|x| <= 63), every entry fits in int8 (at most 126). One 16-entry `vpshufb` table then serves 32 columns at a time.
- Sherry's 3:4 groups can hold 3 nonzeros, and their sums reach 189. They do not fit int8 tables with 6-bit inputs.

**Capacity is exactly 1 bit per weight.**
- Count the length-n ternary strings with no two adjacent nonzeros. The count follows a(n) = a(n-1) + 2a(n-2), and a(n) = (2^(n+2) - (-1)^n) / 3.
- The growth rate is exactly 2, so the constraint holds 1 bit per weight, against log2(3) = 1.58 for free ternary.
- The finite count is a Jacobsthal-type sequence. Counting such strings by length and by number of nonzeros gives polynomials of the same kind as Schur's finite Rogers-Ramanujan polynomials.

**Storage at 1.03 bits per weight (`pack_naf31`).**
- a(31) < 2^32, so 31 weights fit in one 32-bit word: the word holds their NAF integer.
- The densest 31-weight pattern is 0x55555555, which is below 2^31.
- Unpacking takes five integer operations: x>>1, an add, an xor and two ands. They give the positive and the negative digit masks.

### Kernels added to the library (`fastgemm.h`)

| Function | What it does |
|---|---|
| `pack_rr_weights`, `unpack_rr_weights` | Checked packing. Throws on a value outside {-1, 0, 1} or on neighbours inside a group. |
| `repack_rr_weights` | Unchecked, threaded packing for training, where `project_rr` already guarantees the gap rule. |
| `gemm_rr_lut` | Batched and one-token product by table lookup: `vpshufb`, then `vpsllw` + `vpsignb` for the sign, then int16 adds. Flushes to int32 every 256 groups (256 x 126 = 32256). Throws if any activation has |x| > 63. |
| `project_rr` | Exact projection of latent weights onto the gap rule. A dynamic program finds the maximum-weight set with no two neighbours on each column, 8 columns per AVX2 register. |
| `pack_naf31`, `unpack_naf31` | The 1.03-bit storage format. |
| `gemm_pow2_outer` | Weight gradient X^T P, where every entry of P is a signed power of two: `vpsllvd` + `vpsignd` + `vpaddd`. All-zero rows are skipped. |
| `gemm_ternary_bt` | X W^T for ternary W, which gives the input gradient of the backward pass. |

`tests/test_kernels.cpp` checks every function against a reference:
- tail shapes for every function, all 21 patterns, and the int16 worst case;
- rejection of invalid inputs;
- `project_rr` against brute force over every gap-2 position set;
- the threaded and one-core paths of each kernel.

The suite now has 299 checks. Planted bugs were caught:
- a block of 300 groups;
- one wrong table entry;
- one panel dropped in the threaded path.

`objdump` finds no vector multiply or FMA instruction in `rr_lut.o`, `ternary.o` or `mf_train.o`:
- The scalar `imul` and `mul` instructions compute array offsets, loop bounds and divisions by constants (for example /31).
- The floating-point instructions in `train_epoch` and `stats` are the timers and the diagnostics.

### Native trainer (`mftrain.h`, `src/ops/mf_train.cpp`, `examples/mf_train.cpp`)

`mf::Trainer` trains an MLP with RR or ternary weights.

| Part of a step | How it runs |
|---|---|
| Latent weights | int16, projected each step with `project_rr` (or a threshold for ternary) |
| Forward pass | `gemm_rr_lut` or `gemm_ternary` |
| Input gradient | `gemm_ternary_bt` |
| Weight gradient | `gemm_pow2_outer`, with each gradient rounded to its leading NAF digit |
| Activation | leaky ReLU z>>3 |
| Activation and gradient precision | 6-bit activations, 7-bit gradients |
| Loss | hinge |
| Update | Lion-style sign-of-momentum step with shifts only: c = (2^3 - 1)M + 2^6 g, L -= sign(c) << s, M = M - M>>6 + g |

**Matches the reference bit for bit.** The trainer is bit-identical to the Python reference `tools/multfree/mf2_train.py`, which the AST check shows has no multiplies. `tools/multfree/check_cpp_matches.py` compares the latent weights after 2 epochs, and CI runs it. A planted change of one shift made it fail.

**Memory.** The training state is 4 bytes per weight (int16 latent and int16 momentum). FP32 Adam needs 12 bytes per weight plus the gradient.

**FP32 baseline.** `mf::FloatTrainer` is the baseline: the same network and batches on `fast::sgemm`. Before comparing speed, it was given everything the integer trainer has:
- threaded and vectorized SGD and Adam steps;
- no transpose of the full weight matrix in the backward pass;
- the same rule for running small products on one core;
- a fix for denormals. Optimizer moments whose gradient is often zero only decay, and after about 600 steps they reach the denormal range, where x86 float arithmetic takes microcode assists. Late in training the Adam epoch on digits doubled, from 6 to 12 ms. Moments below 1e-30 are now set to zero. Integer training cannot hit this.

Together these made the FP32 digits epoch 1.4x faster with hinge loss (8.5 to 6.0 ms) and 2.9x faster with Adam (16.2 to 5.6 ms). Accuracy did not change on digits (97.59% and 98.15%).

### What failed on the way

- **Stochastic ternary weight gradients.** They gave 77% validation accuracy on digits. Planes of 2 or 3 power-of-two terms gave 86 to 92%. Rounding each gradient to its leading NAF digit, deterministically, gave 94%.
- **Plain momentum on the wide 1024-512-512 network.** It left 80 to 100% of first-layer units dead, and accuracy collapsed to 10 to 63%.
  - A block-floating-point update did not help and was removed.
  - Leaky ReLU stopped the collapse.
  - Sign-of-momentum (Lion-style) steps fixed it.
- **RR weights without the leak** still collapse on the small network.
- **Threading.** Waking the thread pool costs about 50 µs on this VM. At batch 32 the small network spent about 90% of its time waking threads. Products below a size threshold now run on one core, and both trainers use the same rule. The digits epoch fell from 53 ms to 5.3 ms, with bit-identical results.
- **MNIST hyperparameters.** The digits settings were not enough. Halving the step every 3 epochs was chosen on a validation split (the last 10,000 training images), and the same schedule is used for all four trainers. Raw output: `docs/results/mf_train-mnist-validation-2026-12-12.txt`.

### Results

Cloud VM with 4 vCPUs, AVX2 code only. The session moved hosts during this round, so these numbers come from an Intel Xeon @ 2.80 GHz, while rounds 1 to 4 ran on a 2.10 GHz Xeon. The VM is noisy, so compare only rows from the same run.

**Kernel speed.** `npu_lab --group lut --runs 7`. Every timed output is checked; raw data: `docs/results/cloud-xeon-4vcpu-2026-12-12-round5-lut.json`.

| Product | Shape | Path | Median |
|---|---|---|---:|
| batched | 256x2048x2048 | FP32 FMA | 18.75 ms |
| | | INT8 `vpmaddwd` | 15.04 ms |
| | | ternary, `vpsignw` (round 4) | 14.04 ms |
| | | **RR gap weights, `vpshufb`, no multiply** | **5.42 ms** |
| one token | 1x4096x4096 | FP32 small-M | 6.86 (range 4.1 to 13.4) ms |
| | | INT4 `gemm_s8s4` | 0.66 ms |
| | | **RR gap weights, no multiply** | **0.40 ms** |

In this run the lookup kernel is 3.5x faster than FP32 for 256 rows and 1.6x faster than INT4 for one token. That makes it the first multiplication-free path here that beats the multiplying kernels. It works on fewer bits: 6-bit activations and weights at 1 bit of information each. So it is a speed win for networks trained for it, not a drop-in replacement for FP32.

**Training.** `mf_train`: the same network, batches and split for all four trainers.

| Data set (network, epochs, seeds) | RR gap weights | ternary | FP32 SGD + hinge | FP32 Adam |
|---|---:|---:|---:|---:|
| digits (64-128-128-10, 40, 3) | 96.8% (5.2 ms) | 96.4% (6.0 ms) | 97.6% (6.0 ms) | 98.2% (5.6 ms) |
| digits32 (1024-512-512-10, 20, 3) | 97.3% (145 ms) | 96.2% (172 ms) | 97.0% (199 ms) | 98.5% (196 ms) |
| MNIST (784-256-256-10, 10, 3) | 95.9% (3.48 s) | 95.9% (4.22 s) | 98.2% (4.55 s) | 98.4% (4.83 s) |
| training state per weight | 4 bytes | 4 bytes | 8 bytes | 12 bytes |

Each cell gives the mean test accuracy over the seeds and, in brackets, the median time per epoch. Raw output: `docs/results/mf_train-*-2026-12-12.txt`.

- digits32 is the digits images scaled up to 32x32. It carries no new information and only tests wide layers.

**Reading the results.**
- **Accuracy on digits.** The multiplication-free trainers are 1.2 to 2.3 points below Adam. Against FP32 with the same hinge loss, RR is 0.8 points lower on digits and 0.3 points higher on digits32; both differences are within the spread across seeds.
- **Accuracy on MNIST.** The gap is larger: 2.3 points below FP32 with the same loss and 2.5 below Adam at the same network size, even after the step schedule was chosen on a validation split. The 6-bit activations, 7-bit gradients and one-digit weight gradients cost accuracy on the larger task.
- **Speed.** Per epoch, RR was faster than this library's FP32 trainer with the same loss at every size tried: 1.15x on digits, 1.4x on digits32 and 1.3x on MNIST. Before the FP32 baseline got the denormal fix, the MNIST gap looked like 2.1x; the fair number is 1.3x. The ternary trainer uses the sign-flip kernel for its forward pass rather than table lookup. It runs at 1.0x to 1.16x the speed of FP32 with hinge loss, and on digits it is slower than FP32 Adam. This compares two trainers on the same kernels and threading rule. It is not a comparison with a tuned framework such as PyTorch.
- **Width did not help.** With hidden layers twice as wide (784-512-512-10, same settings, 3 seeds), RR dropped to 94.9% (94.0 to 95.4) on MNIST. Raw output: `docs/results/mf_train-mnist-rr512-2026-12-12.txt`. So the MNIST gap comes from the low-bit training arithmetic, not from network size. One measured symptom: each layer is scaled so that its largest activation is 63, and the mean hidden activation is then only 4 to 9. Typical values therefore use about 3 of the 6 bits. The next experiment is to scale by the mean, which shifts can compute, and saturate at 63.

### Limits

- **Evaluation batch.** Accuracy is measured with the whole test set as one batch, so activation shifts come from the maximum over the set; the Python reference does the same. A deployed model would fix one shift per layer from training data.
- **Activation range.** The lookup kernel needs |x| <= 63. The trainer's 6-bit activations guarantee it, and the kernel throws if it is broken.
- **Where the time goes.** The weight gradient (`gemm_pow2_outer`, about 12 GMAC/s) is now the largest part of a training step. A layout that keeps 8 pre-shifted copies of the activations would turn it into pure row additions.
- **Which machine.** Everything ran on the cloud VM. The kernels were later timed on a Ryzen 5 3600 (see [benchmarks.md](benchmarks.md)); training was not.

## 8. Round 6: closing the MNIST gap

Plan: find where the multiplication-free trainer loses accuracy on MNIST, fix the largest loss with shifts only, and choose every setting on validation splits. The test sets are used once, for the final run.

**Diagnosis.** Each hidden layer was scaled so that its largest value is 63. The mean activation was then only 4 to 9 (section 7), so typical values used about 3 of the 6 bits. Two other suspects were checked as well:
- Gradient precision: 5 or 6 gradient bits instead of 7 cost 4 to 8 points on validation, so the gradients already need all their bits.
- Training length: 20 epochs instead of 10 added only 0.1 points.

**Change: mean-based scaling (`Config::mean_shift`).**
- The mean is estimated as 2^(msb(sum |h|) - msb(count)), which needs only adds, compares and shifts.
- Each layer is then shifted so that its mean |h| is about 2^m, and values saturate at +-63.
- The Python reference got the same function (`mean_normalize` in `mf2_train.py`), and the AST check still passes.
- `check_cpp_matches.py` now also checks this setting ("rr-mean"). C++ and Python are bit-identical, and a planted off-by-one in the shift makes the check fail.

**Validation (MNIST, last 10,000 training images, 1 seed).** Raw data: `docs/results/mf_train-mnist-round6-validation-2026-12-12.txt`.

| Setting | RR |
|---|---:|
| round 5 (max scaling) | 96.2% |
| mean_shift 2 / 3 / 4 / 5 | 95.5% / 96.5% / 97.0% / 96.8% |
| mean_shift 4, update bits 9 (chosen) | 97.1% |

Tried and dropped, because no gain beyond noise showed on validation:
- the same mean scaling for gradients;
- two NAF digits for weight gradients (also 25% slower);
- other step sizes, thresholds and momentum.

Hidden layers twice as wide were still worse (94.8%).

On the digits validation split (250 images), mean scaling did not help: 96.1% against 96.7%, where one image is 0.4 points. So the default configurations stay as in round 5, and the MNIST runs pass `--set mean_shift=4 --set ubits=9`. The browser lab does the same for MNIST.

**Test result.** MNIST, 784-256-256-10, 10 epochs, step halved every 3 epochs, 3 seeds, all four trainers in one run. Raw output: `docs/results/mf_train-mnist-round6-2026-12-12.txt`.

| Trainer | Test accuracy | Range | Epoch |
|---|---:|---:|---:|
| RR gap weights, no multiplies | **96.9%** (round 5: 95.9%) | 96.9-97.0 | 2.84 s |
| ternary, no multiplies | 96.8% (round 5: 95.9%) | 96.4-97.2 | 3.42 s |
| FP32, SGD + hinge | 98.2% | 98.1-98.3 | 3.23 s |
| FP32, Adam | 98.4% | 98.4-98.5 | 3.48 s |

The gap to FP32 with the same loss fell from 2.3 to 1.3 points. In this run RR was 1.14x faster per epoch than FP32 with hinge loss. The VM ran faster overall than in round 5, so compare times only within one run.

**What is left.** The remaining cause is not identified. Fewer gradient bits hurt badly, while two-digit weight gradients and wider layers did not help. Untested candidates: stochastic rounding of the hidden gradients with a shift-register random source, and a per-layer fixed shift for deployment.

## 9. Open items

- Strassen with additions fused into packing.
- A lookup kernel for INT4 weights (RR gap weights have one since round 5).
- A fused INT8 decode kernel (INT8 weights at one token still go through the GEMM packing path: 8.3 ms).
- `npu_lab --group tune` and `--group combo` on the Ryzen: K block 512, and the 12-thread balance model.
- Young-diagram masks with INT4 storage for decode, and a test on a real language model layer (a larger task than digits).
- Train with a Ramanujan mask from the start rather than pruning a dense model.
- Train or fine-tune a small model with a Ramanujan block mask to measure accuracy.
- Close the rest of the MNIST gap (96.9% against 98.2% after round 6): stochastic rounding of hidden gradients, a fixed shift per layer for deployment, then a small language model.
- A faster weight-gradient kernel: keep 8 pre-shifted copies of the activations so that `gemm_pow2_outer` becomes pure row additions.
- Why RR k=3 trails k=2: tune the step size per k.
