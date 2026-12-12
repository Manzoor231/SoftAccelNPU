# SoftAccelNPU agent guide

C++17 CPU GEMM library (FP32/INT8/INT4, AVX2) with a C API and a Python ctypes bridge.

## Build and check (run before every commit)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSOFTACCEL_WERROR=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Sanitizer build: add `-DSOFTACCEL_SANITIZE=ON` (use a separate build dir). CI runs both.

## Rules that need judgment (everything else is enforced by CI)

- Never print, document or commit a performance number that `build/bin/measured_bench` or `build/bin/npu_lab` (or a run with the same output verification) did not produce. Follow `docs/benchmark_checklist.md`.
- Every new or changed kernel gets a case in `tests/test_kernels.cpp` comparing it with the reference on tail shapes.
- Integer kernels rely on int32 wrapping modulo 2^32 for exactness: do the adds through `uint32_t`, never signed overflow. See `docs/math_review.md`.
- Strassen and block-sparse paths are opt-in. Do not make them default without a measured win on the target CPU.
- Do not add code paths that skip or fake computation for speed. Zero-skipping must produce the same results as the dense path and be covered by the differential tests.
- The multiplication-free trainer (`src/ops/mf_train.cpp`) must stay bit-identical to `tools/multfree/mf2_train.py`: change both together and run `tools/multfree/check_cpp_matches.py` (CI does). `gemm_rr_lut` needs activations in [-63, 63] (int8 tables); it throws otherwise.
- Tune training settings on a validation split (`export_dataset.py --val N`), never on the test files.

## Workflow

pstack is enabled for this project in `.claude/settings.json` (trust the marketplace when prompted).

- Non-trivial task: `/pstack:poteto-mode <task>`.
- Performance work: the poteto-mode hillclimb or perf playbook, with `/pstack:benchmark-checklist` before any number is reported.
- Before opening a PR: `/pstack:interrogate` or `/code-review` on the diff.
- Repeated agent mistakes: `/pstack:correct` turns them into checks.
- Proving behavior: the project skill `verify-softaccelnpu`.
