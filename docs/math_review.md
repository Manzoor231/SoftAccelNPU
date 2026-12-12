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
| Ternary, multiplication-free (`vpsignw`) | 256x2048x2048 | 20.0 ms FP32 | 21.9 ms | opt-in, exact, 1.6-bit weights, no speed win |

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
- The Python trainer is 50 to 100 times slower than the numpy float baselines, because it emulates codes with many integer array operations while the float baselines call optimized BLAS. Its timing says nothing about the method. A fast C++ trainer is an open item.

### Ramanujan ideas that were looked at and not used

- Mock theta functions and q-series: no operation in training needs them. We found no mechanism that turns them into fewer or cheaper operations.
- Ramanujan's continued fractions: good for approximating functions such as exp or tanh. The hinge loss and ReLU need none of those, so there was nothing to approximate.
- Partition congruences (p(5n+4) divisible by 5 and similar): no link to arithmetic cost found.

## 7. Open items

- Re-run `npu_lab` and `measured_bench` on the Ryzen 5 3600 and replace the provisional numbers.
- Strassen with additions fused into packing.
- A T-MAC style lookup kernel for INT4 and ternary weights.
- A fused INT8 decode kernel (INT8 weights at one token still go through the GEMM packing path: 8.3 ms).
- `npu_lab --group tune` and `--group combo` on the Ryzen: K block 512, and the 12-thread balance model.
- Young-diagram masks with INT4 storage for decode, and a test on a real language model layer (a larger task than digits).
- Train with a Ramanujan mask from the start rather than pruning a dense model.
- Train or fine-tune a small model with a Ramanujan block mask to measure accuracy.
- A C++ multiplication-free trainer (RR codes plus `gemm_ternary`) to measure real training speed, and a test on a small language model.
- Why RR k=3 trails k=2: tune the step size per k.
