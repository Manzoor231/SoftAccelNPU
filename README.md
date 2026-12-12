⚡ SoftAccelNPU
Software-Defined 4D-V Neural Processing Engine

SoftAccelNPU is a high-performance, open-source AI acceleration engine that brings NPU-class inference performance to standard x86 CPUs.
It introduces the proprietary 4D-V Software-Defined Cache Technology, optimized and benchmarked on AMD Ryzen™ 5 3600.

<p align="left"> <a href="https://opensource.org/licenses/MIT"> <img src="https://img.shields.io/badge/License-MIT-yellow.svg" /> </a> <a href="docs/benchmarks.md"> <img src="https://img.shields.io/badge/Precision-INT4%20%7C%20INT8%20%7C%20FP32-blue" /> </a> <a href="docs/architecture.md"> <img src="https://img.shields.io/badge/Technology-4D--V%20Cache-blueviolet" /> </a> </p>
💎 The 4D-V Breakthrough

SoftAccelNPU debuts the 4D-V Cache, a novel software-defined execution model that applies value-pattern awareness to eliminate redundant compute paths at runtime.

Performance figures in this README are measured, with outputs checked against a reference. Earlier headline figures (294.09 GFLOPS, 8.22 TOPS, 111.45 TOPS) came from a simulated benchmark mode that has been removed; see [docs/benchmarks.md](docs/benchmarks.md).

🚀 Interactive NPU Profiler (Standalone)

New in v5.2

SoftAccelNPU now includes a fully standalone interactive profiler—no terminal, no VS Code, no toolchain friction.

🧠 Real-time telemetry and throughput metrics

📊 Benchmark selection via UI

⚙️ Zero-configuration startup

👉 Launch:
Run run_profiler.bat from the repository root.

🖥️ Performance Snapshot

Measured with `build/bin/npu_lab --runs 7` (median of 7 runs, every output checked against a reference) on 2026-12-11. Cloud VM, Intel Xeon @ 2.10 GHz, 4 threads, AVX2 code. The VM is noisy, so treat these as provisional; Ryzen 5 3600 numbers are still to be measured.

| Mode | Shape | Before (old kernel) | Now |
|------|-------|---------------------|-----|
| FP32 GEMM (packed AVX2) | 1024³ | 128 GFLOPS | 205 GFLOPS |
| FP32, one row (LLM decode) | 1×1024×1024 | 1.1 GFLOPS | 7.5 GFLOPS |
| INT8 GEMM (vpmaddwd, exact) | 1024³ | 57 GOPS | 197 GOPS |
| INT4 GEMM (exact) | 1024³ | 1.7 GOPS at 256³ | 112 GOPS |
| INT4 weights, one token (LLM decode) | 1×4096×4096 | 29.6 ms (FP32: 3.2 ms) | 0.68 ms |
| INT4 + Ramanujan mask, density 1/8, one token | 1×4096×4096 | | 0.18 ms |
| Young-diagram (partition) mask, density 1/4, 256 rows | 256×2048×2048 | 19.2 ms dense | 3.85 ms |
| Ternary weights, no multiplies (vpsignw), 1.6 bits/weight | 256×2048×2048 | 20.0 ms FP32 | 21.9 ms (no speed win; 20x smaller weights) |
| Rogers-Ramanujan gap weights, table lookup, no multiplies, 256 rows ¹ | 256×2048×2048 | 18.75 ms FP32 | 5.42 ms |
| Rogers-Ramanujan gap weights, one token ¹ | 1×4096×4096 | 0.66 ms INT4 | 0.40 ms |

¹ Round 5, `npu_lab --group lut --runs 7` on 2026-12-12, on a different host of the same cloud VM type (Intel Xeon @ 2.80 GHz, 4 threads). Gap weights are ternary weights with no two neighbours nonzero (1 bit of information per weight). They need 6-bit activations and a network trained for them.

Multiplication-free training: the library trains networks natively with no multiply instructions (`build/bin/mf_train`, `include/softaccelnpu/mftrain.h`). Weights are Rogers-Ramanujan gap weights or ternary. Products are table lookups, sign flips, shifts and adds, and the training state is 4 bytes per weight. Test accuracy, mean of 3 seeds, same network and batches:

| Data set | Gap weights, no multiplies | FP32, SGD + hinge | FP32, Adam |
|---|---:|---:|---:|
| digits (1,257 training images) | 96.8% | 97.6% | 98.2% |
| MNIST (60,000 training images) | 96.9% | 98.2% | 98.4% |

On MNIST the multiplication-free trainer was 1.1x to 1.3x faster per epoch than this library's FP32 trainer with the same loss, depending on the run. Round 6 scaled activations by their mean instead of their maximum, which cut its accuracy gap there from 2.3 to 1.3 points. Raw output is in [docs/results/](docs/results/), and the math, prior art and failures are in [docs/math_review.md](docs/math_review.md) section 7. The Python study from round 4 is in `tools/multfree/`.

Opt-in experiments (Strassen-Winograd, Ramanujan-graph block sparsity) and the math behind each change: [docs/math_review.md](docs/math_review.md).

🧪 Browser lab

Build, then run `python tools/npu_ui/server.py` and open http://127.0.0.1:8765. It runs the correctness tests, the verified benchmark and the multiplication-free trainer on your machine and charts the results. Python standard library only; it downloads nothing and listens on 127.0.0.1. The training card needs data files from `tools/multfree/export_dataset.py`.

🛠️ Architecture Overview

SoftAccelNPU combines a DirectML-style frontend API with low-level AVX2 SIMD execution, forming a vertically optimized software NPU stack.

Core Layers:

Frontend

C++ API

Python bridge (scripts/pysoftaccel.py)

Scheduler

Hierarchical tiling & dispatch engine

(src/ops/gemm_tiled.cpp)

Execution Engine

4D-V value-aware cache

Hand-optimized SIMD kernels

(src/kernels/)

📂 Repository Guide
Path	Description
include/softaccelnpu/	Public C/C++ headers
docs/	Architecture deep-dives and project structure
examples/	Standalone profiler and validation tests

Key documentation:

📐 Architecture

🧱 Project Structure

📦 One-Click Startup

No IDE Required

Ensure the build/ directory is ready
→ See Usage Guide

Double-click run_profiler.bat

Select benchmarks and inspect live telemetry

🌍 Vision

SoftAccelNPU is designed as a research-grade, production-capable software NPU, enabling:

CPU-only AI acceleration

Edge and low-power inference

Experimental AI runtime research

<p align="center"> <em>Created for the Open-Source Community.</em><br/> <strong>© 2026 · Manzoor Strange</strong> </p>

