# SoftAccelNPU

A C++17 matrix multiplication (GEMM) library for x86 CPUs, written to explore how NPU-style software works: tiling, AVX2 kernels, INT8/INT4 quantization, and a DirectML-style command list API. It runs on an ordinary CPU and does not use or need NPU hardware.

[![C/C++ CI](https://github.com/Manzoor231/SoftAccelNPU/actions/workflows/c-cpp.yml/badge.svg)](https://github.com/Manzoor231/SoftAccelNPU/actions/workflows/c-cpp.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Performance

Measured on an AMD Ryzen 5 3600 (12 threads, Windows 11, GCC 15.2) with `measured_bench`, which spot-checks the output of every timed run against a reference.

| Mode | Shape | Median throughput |
|------|-------|-------------------|
| FP32 (tiled, AVX2) | 1024 x 1024 x 1024 | 82 to 87 GFLOPS |
| INT8 (AVX2) | 1024 x 1024 x 1024 | 57 to 59 GOPS |
| INT4 (quantize + scalar kernel) | 1024 x 1024 x 256 | 1.46 GOPS |

Ranges, other machines and what limits each kernel are in [docs/benchmarks.md](docs/benchmarks.md).

> Earlier versions of this README quoted 294.09 GFLOPS, 8.22 TOPS and 111.45 TOPS. Those came from a simulated benchmark mode, not from real computation. That mode has been removed.

## What works today

- FP32 GEMM with cache blocking, a 6x16 AVX2/FMA micro-kernel and a thread pool
- Exact INT8 x INT8 -> INT32 GEMM with AVX2
- INT4 packing and GEMM. This one is correct but slow, because it has no SIMD yet
- A DirectML-style command list API in C++, plus a C API and a Python `ctypes` wrapper
- Tests that compare every kernel with a plain reference, run in CI with sanitizers

## What is simulated or not built yet

- **"4D-V" value-aware cache:** a simulation (`CacheModel`) of how much memory traffic zero-skipping could save. No compute kernel skips zeros, so it does not make anything faster. The `sparsity` arguments are ignored for the same reason.
- **Power and temperature reports:** estimates from fixed constants (`PowerModel`), not sensor readings.
- **GGUF models:** only the file header is read. Weights are not loaded, so it cannot run a model.
- **GPU / hybrid execution:** a placeholder. No work is sent to a GPU.

## Build and test

You need an x86-64 CPU with AVX2 and FMA, CMake 3.15+ and a C++17 compiler.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/bin/measured_bench 5
```

On Windows with MinGW, add `-G "MinGW Makefiles"` to the first command. After building, `run_profiler.bat` opens a menu with the profiler and demos.

## Use it

```cpp
#include "softaccelnpu/ops.h"
using namespace softaccelnpu;

Tensor A(1024, 1024), B(1024, 1024), C(1024, 1024);
A.randomize();
B.randomize();
C.fill(0.0f);
GemmOps::gemm_tiled(A, B, C);  // C += A * B
```

See the [usage guide](docs/usage.md) for the Python wrapper and command lists.

## Repository guide

| Path | Contents |
|------|----------|
| `include/softaccelnpu/` | Public C and C++ headers |
| `src/kernels/`, `src/ops/` | SIMD kernels and the tiling scheduler |
| `tests/` | Kernel tests against a reference |
| `examples/` | Benchmarks, demos and the profiler |
| `docs/` | [Architecture](docs/architecture.md), [benchmarks](docs/benchmarks.md), [project structure](docs/project_structure.md) |

MIT licensed. Created by Manzoor Strange.
