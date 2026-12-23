# SoftAccelNPU: Measured Benchmarks

Every number in this file comes from `measured_bench` or `npu_lab`, which check each run's output against a reference before its time counts. Earlier versions of this page quoted 294.09 GFLOPS (FP32), 8.22 TOPS (INT8) and 111.45 TOPS (INT4). Those figures came from a "benchmark mode" that skipped the computation or waited a fixed time, so they were not measurements. That mode has been removed.

## How to reproduce

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/bin/measured_bench 5      # 5 timed runs per case, median and range
```

Before quoting a number, follow the checklist in [benchmark_checklist.md](benchmark_checklist.md).

## Results

### AMD Ryzen 5 3600

Measured on 2026-12-24 with `measured_bench 7` on a desktop PC (12 hardware threads, Windows 11, GCC 15.2, Release build). The PC was in normal use, not idle. "Now" is six sessions; "old kernels" is five sessions of the code before the packed kernels.

| Kernel | Shape (M x N x K) | Old kernels, median | Now, median | Now, range across runs |
|--------|-------------------|---------------------|-------------|------------------------|
| FP32 `gemm_tiled` | 1024 x 1024 x 1024 | 79 to 87 GFLOPS | 216 to 366 GFLOPS | 85 to 390 GFLOPS |
| INT8 `gemm_int8` | 1024 x 1024 x 1024 | 57 to 60 GOPS | 258 to 395 GOPS | 244 to 407 GOPS |
| INT4 `gemm_extreme` (includes quantizing) | 1024 x 1024 x 256 | 1.46 to 1.47 GOPS | 83 to 127 GOPS | 71 to 132 GOPS |

Every `npu_lab` path, one session of 7 runs: [results/ryzen-5-3600-2026-12-24.json](results/ryzen-5-3600-2026-12-24.json).

The 1 x 4096 x 4096 INT4 case uses 8 MB of weights, which fit in this CPU's cache. A full model does not fit, so its speed is limited by memory bandwidth instead. Do not turn that row into a tokens-per-second figure.

### Cloud VM

See [math_review.md](math_review.md) for the cloud VM table (2026-12-11, provisional) and [results/](results/) for its raw data.

### Run every path yourself

```bash
./build/bin/npu_lab --runs 7          # every path, old and new, side by side
./build/bin/measured_bench 5          # the three public GemmOps entry points
```

## What limits each kernel

- **FP32:** packed 6x16 FMA kernel on every tile. Peak is 32 FLOP per cycle per core (two FMA ports, 8 lanes).
- **FP32 one row:** memory bandwidth; each weight is read once for 2 FLOP.
- **INT8:** `vpmaddwd`, 16 multiply-adds per instruction. `vpmaddubsw` (32) overflows int16 for the full int8 range; AVX-VNNI CPUs could use `vpdpbusd`.
- **INT4:** unpacks to int8 once, then the INT8 kernel. A table-lookup kernel (T-MAC) is the next step.
- **Sparsity:** the default kernels do not skip zeros. The opt-in block-sparse kernels skip whole blocks, and need a model trained with that pattern.
