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

Measured with `build/bin/measured_bench` (median of 5 runs, every output verified). Cloud VM, Intel Xeon @ 2.10 GHz, 4 threads; Ryzen 5 3600 numbers still to be re-measured.

| Mode | Shape | Measured throughput |
|------|-------|---------------------|
| FP32 (AVX2 tiled) | 1024³ | 73–120 GFLOPS |
| INT8 (AVX2) | 1024³ | 33–51 GOPS |
| INT4 (quantized, scalar kernel) | 1024×1024×256 | 1.4–1.5 GOPS |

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

