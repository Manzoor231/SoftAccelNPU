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

See [math_review.md](math_review.md) for the current table (2026-12-11, cloud VM, provisional) and [results/](results/) for raw JSON from `npu_lab --json`. Both benchmark programs check every timed run against a reference.

```bash
./build/bin/npu_lab --runs 7          # every path, old and new, side by side
./build/bin/measured_bench 5          # the three public GemmOps entry points
```

Numbers on an AMD Ryzen 5 3600 have not been measured yet.

## What limits each kernel

- **FP32:** packed 6x16 FMA kernel on every tile. Peak is 32 FLOP per cycle per core (two FMA ports, 8 lanes).
- **FP32 one row:** memory bandwidth; each weight is read once for 2 FLOP.
- **INT8:** `vpmaddwd`, 16 multiply-adds per instruction. `vpmaddubsw` (32) overflows int16 for the full int8 range; AVX-VNNI CPUs could use `vpdpbusd`.
- **INT4:** unpacks to int8 once, then the INT8 kernel. A table-lookup kernel (T-MAC) is the next step.
