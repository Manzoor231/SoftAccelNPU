# SoftAccelNPU: Measured Benchmarks

Every number in this file comes from `measured_bench`, which checks each run's output against a reference before its time counts. Earlier versions of this page quoted 294.09 GFLOPS (FP32), 8.22 TOPS (INT8) and 111.45 TOPS (INT4). Those figures came from a "benchmark mode" that skipped the computation or waited a fixed time, so they were not measurements. That mode has been removed.

## How to reproduce

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/bin/measured_bench 5      # 5 timed runs per case, median and range
```

Before quoting a number, follow the checklist in [benchmark_checklist.md](benchmark_checklist.md).

## Results

### AMD Ryzen 5 3600

Measured on 2026-12-24 on a desktop PC (12 hardware threads, Windows 11, GCC 15.2, Release build). Two sessions of 7 runs each; the PC was in normal use, not idle.

| Kernel | Shape (M x N x K) | Median throughput | Range across runs |
|--------|-------------------|-------------------|-------------------|
| FP32 `gemm_tiled` (AVX2 6x16 micro-kernel) | 1024 x 1024 x 1024 | 82 to 87 GFLOPS | 43 to 92 GFLOPS |
| INT8 `gemm_int8` (AVX2) | 1024 x 1024 x 1024 | 57 to 59 GOPS | 48 to 61 GOPS |
| INT4 `gemm_extreme` (quantize + scalar INT4 GEMM) | 1024 x 1024 x 256 | 1.46 GOPS | 1.38 to 1.49 GOPS |

### Cloud VM

Measured on 2026-12-11 in a shared cloud VM (Intel Xeon @ 2.10 GHz, 4 hardware threads). The VM is noisy, so the table gives the range across two sessions of 5 runs each.

| Kernel | Shape (M x N x K) | Median throughput | Range across runs |
|--------|-------------------|-------------------|-------------------|
| FP32 `gemm_tiled` (AVX2 6x16 micro-kernel) | 1024 x 1024 x 1024 | 73 to 120 GFLOPS | 56 to 128 GFLOPS |
| INT8 `gemm_int8` (AVX2) | 1024 x 1024 x 1024 | 33 to 51 GOPS | 31 to 52 GOPS |
| INT4 `gemm_extreme` (quantize + scalar INT4 GEMM) | 1024 x 1024 x 256 | 1.4 to 1.5 GOPS | 1.3 to 1.6 GOPS |

## What limits each kernel

- **FP32:** the 6x16 FMA micro-kernel handles full tiles; partial tiles fall back to scalar loops. The theoretical AVX2 FMA peak of this VM is roughly 32 FLOP per cycle per core.
- **INT8:** widens to 32-bit and multiplies with `_mm256_mullo_epi32`, which is slow. A `_mm256_maddubs_epi16` / `_mm256_madd_epi16` kernel is the obvious next step.
- **INT4:** the kernel unpacks nibbles one at a time with no SIMD, and the timing includes quantizing both inputs. It exists for correctness today, not speed.

Zero-skipping ("4D-V") is not implemented in any compute kernel, so there is no measured sparse speedup to report.
