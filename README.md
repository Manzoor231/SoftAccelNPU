# SoftAccelNPU

A C++17 matrix multiplication (GEMM) library for x86 CPUs, written to explore how NPU-style software works: tiling, AVX2 kernels, INT8/INT4 quantization, and a DirectML-style command list API. It runs on an ordinary CPU and does not use or need NPU hardware.

[![C/C++ CI](https://github.com/Manzoor231/SoftAccelNPU/actions/workflows/c-cpp.yml/badge.svg)](https://github.com/Manzoor231/SoftAccelNPU/actions/workflows/c-cpp.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Performance

Measured on an AMD Ryzen 5 3600 (12 threads, Windows 11, GCC 15.2) with `measured_bench`, which spot-checks the output of every timed run against a reference. Medians from six sessions of 7 runs, on a PC in normal use.

| Mode | Shape | Old kernels | Now |
|------|-------|-------------|-----|
| FP32 | 1024 x 1024 x 1024 | 79 to 87 GFLOPS | 216 to 366 GFLOPS |
| INT8 (exact) | 1024 x 1024 x 1024 | 57 to 60 GOPS | 258 to 395 GOPS |
| INT4 (includes quantizing the inputs) | 1024 x 1024 x 256 | 1.5 GOPS | 83 to 127 GOPS |

Ranges, other machines and what limits each kernel are in [docs/benchmarks.md](docs/benchmarks.md).

> Earlier versions of this README quoted 294.09 GFLOPS, 8.22 TOPS and 111.45 TOPS. Those came from a simulated benchmark mode, not from real computation. That mode has been removed.

## What works today

- Packed FP32 GEMM with cache blocking, a 6x16 AVX2/FMA micro-kernel and a thread pool
- Exact INT8 x INT8 -> INT32 GEMM with AVX2
- Exact INT4 GEMM, plus a kernel for multiplying one row (one token) by 4-bit weights
- A DirectML-style command list API in C++, plus a C API and a Python `ctypes` wrapper
- Tests that compare every kernel with a plain reference, run in CI with sanitizers

## What is simulated or not built yet

- **"4D-V" value-aware cache:** a simulation (`CacheModel`) of how much memory traffic zero-skipping could save. The default kernels do not skip zeros, and the `sparsity` arguments are ignored. An opt-in block-sparse kernel does skip whole blocks of zeros; see below.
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

## Experiments (opt-in)

These are research code, not used by the default functions. Times are single-session medians on the Ryzen 5 3600 from `npu_lab`; raw data is in [docs/results/](docs/results/).

| Experiment | Shape | FP32 dense | Result |
|------------|-------|-----------|--------|
| Block-sparse GEMM, 1/4 of weights kept | 256 x 2048 x 2048 | 9.27 ms | 4.06 ms |
| Block-sparse GEMM, 1/8 of weights kept | 256 x 2048 x 2048 | 9.27 ms | 1.24 ms |
| "Gap" weights with table lookup, no multiplies | 256 x 2048 x 2048 | 7.29 ms | 2.61 ms |
| Ternary weights, no multiplies | 256 x 2048 x 2048 | 7.54 ms | 9.58 ms (slower) |
| Strassen-Winograd, one level | 2048 x 2048 x 2048 | 51.9 ms | 77.8 ms (slower) |

The sparse, gap and ternary versions only help a model that was trained for them. The dense time differs between rows because each group is timed separately.

The library also has a small trainer that uses no multiply instructions (`mf_train`). In cloud VM tests, not repeated on the Ryzen, it reached 96.9% on MNIST against 98.4% for FP32 with Adam (mean of 3 seeds). The method, prior art and failed ideas are in [docs/math_review.md](docs/math_review.md).

### Browser lab

Build, then run `python tools/npu_ui/server.py` and open http://127.0.0.1:8765 to run the tests and benchmarks with charts. It uses only the Python standard library, downloads nothing and listens only on your own computer. The training card needs data files made by `tools/multfree/export_dataset.py`.

## Repository guide

| Path | Contents |
|------|----------|
| `include/softaccelnpu/` | Public C and C++ headers |
| `src/kernels/`, `src/ops/` | SIMD kernels and the tiling scheduler |
| `tests/` | Kernel tests against a reference |
| `examples/` | Benchmarks, demos and the profiler |
| `tools/` | Browser lab and research scripts |
| `docs/` | [Architecture](docs/architecture.md), [benchmarks](docs/benchmarks.md), [project structure](docs/project_structure.md) |

MIT licensed. Created by Manzoor Strange.
