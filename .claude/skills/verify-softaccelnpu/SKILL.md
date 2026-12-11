---
name: verify-softaccelnpu
description: Build SoftAccelNPU, run its kernel tests and measured benchmark, and capture evidence that a change works. Use after any change to src/, include/ or examples/, and before reporting results or opening a PR.
---

# Verify SoftAccelNPU

The surface is a library: the "user path" is calling `GemmOps` (C++), the C API, or `scripts/pysoftaccel.py`. Proof means outputs checked against a reference, not timings or "it compiles".

## Launch (build)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSOFTACCEL_WERROR=ON
cmake --build build -j
```

Ready when the build exits 0 and `build/bin/test_kernels` exists. For memory or UB questions use a separate `build-san` dir with `-DSOFTACCEL_SANITIZE=ON`.

## Drive

| Feature | Command | Proof |
|---|---|---|
| FP32 tiled GEMM, INT8 GEMM, INT4 pack and GEMM, gemm_extreme | `ctest --test-dir build --output-on-failure` | Last line `N checks, 0 failed` |
| Throughput | `./build/bin/measured_bench 5` | Ends with `all runs matched the reference`; quote the median and range |
| Python bridge | `cmake --build build --target softaccelnpu_shared` then `python3 scripts/pysoftaccel.py` | Ends with `Python -> C++ Shared Library bridge is working!` |

A change to a kernel is only verified when a test in `tests/test_kernels.cpp` covers its shapes, including sizes that are not multiples of 6, 8 or 16. Write that test first and watch it fail on the old code.

## Evidence

Save the ctest output and the `measured_bench` table into the PR description. For performance claims, also record the CPU model, thread count and `uptime` load.

## Cleanup

Build dirs (`build`, `build-san`) are disposable; nothing runs in the background.
