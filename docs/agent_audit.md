# Agent-reliability audit (2026-12-11)

Result of running the audit prompt from [Layton Gott's post](https://x.com/Layton_Gott/status/2130120800783266017), based on Lauren Tan's ["7 layers"](https://x.com/poteto/status/2130046873268334977). Goal: make it harder for coding agents to introduce mistakes. Items marked **done** landed with this audit; the rest is the roadmap.

## Findings

| # | Area | Problem | Files | Fix | Status |
|---|------|---------|-------|-----|--------|
| 1 | Historical failures | Benchmark mode returned early or busy-waited, producing the 294 GFLOPS / 8.22 TOPS / 111.45 TOPS figures; it was on by default, so `gemm_tiled` at 1024³ returned wrong results | `src/ops/gemm_tiled.cpp`, `src/kernels/*.cpp` | Removed the mode; README re-measured | done |
| 2 | Testing | INT8 kernel broadcast one product into all 8 lanes and dropped tails; INT4 kernel picked the wrong nibble for odd K or odd row widths. Nothing caught it | `src/kernels/int8_gemm.cpp`, `src/kernels/int4_avx2.cpp` | Differential tests vs a reference (failed 22 of 62 checks before the fix, 0 after) | done |
| 3 | Feedback loops | CI ran `./configure && make` on a CMake project, so it could never pass | `.github/workflows/c-cpp.yml` | CMake + CTest, `-Werror`, ASan/UBSan job | done |
| 4 | Runtime correctness | `create_best_kernel()` leaked a new kernel on every `gemm_tiled` call | `src/runtime/context.cpp` | Function-local static kernels | done |
| 5 | Static analysis | `int4_kernel.h` had no include guard | `include/softaccelnpu/int4_kernel.h` | `#pragma once` | done |
| 6 | Testing | `verify_accuracy` and other examples print timings and "PASS" banners without comparing outputs; agents can mistake them for tests | `examples/verify_*.cpp`, `examples/demo_gemm.cpp` | Move real checks into `tests/`, rename or delete the rest | roadmap, 0.5 day |
| 7 | Codebase shape | Simulation models (`CacheModel`, `PowerModel`, "4D-V" stats) sit inside compute kernels and report figures not tied to measured work | `src/core/power_model.cpp`, `include/softaccelnpu/cache_model.h` | Keep models out of kernels, label outputs as modelled | roadmap, 1 day |
| 8 | Codebase shape | Several examples print hard-coded comparisons (Apple M4, Coral) and "VICTORY" thresholds | `examples/extreme_bench.cpp`, `examples/demo_gemm.cpp` | Remove or source them | roadmap, 1 hour |
| 9 | Static analysis | No clang-tidy or clang-format | repo root | Add `.clang-tidy` (bugprone, performance, readability) as a CI job, failing only on new findings | roadmap, 0.5 day |
| 10 | Formal / property | Packing and tiling index math is the main bug source | `src/ops/packing.cpp`, `src/kernels/int4_avx2.cpp` | Property-based tests (RapidCheck) for pack/unpack and tile bounds; later `/pstack:create-formal-verification-skill` on `thread_pool.cpp` | roadmap, 1 to 2 days |
| 11 | Agent instructions | No agent guide existed | repo root | `CLAUDE.md` keeps only judgment rules; CI enforces the rest. pstack enabled in `.claude/settings.json`; project skill `verify-softaccelnpu` | done |

## Roadmap (by reliability per effort)

1. Item 6: turn example "verifications" into tests or delete them.
2. Item 9: clang-tidy in CI.
3. Item 8, then 7: remove hard-coded claims, separate models from kernels.
4. Item 10: property tests, then formal verification of the thread pool.
5. Performance (after the above): INT8 with `maddubs`/`madd`, a vectorized INT4 kernel, tail handling in the FP32 micro-kernel, each through the pstack hillclimb playbook and `docs/benchmark_checklist.md`.

Rerun the audit prompt after large changes.
