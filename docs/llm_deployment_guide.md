# SoftAccelNPU and large language models

SoftAccelNPU cannot run a full language model yet. It has no tokenizer, attention or generation loop, and it does not load model weights. What you can do is time the matrix multiplications that make up most of a model's work, at realistic sizes.

## No sparse speedup

An earlier version of this guide promised a 3x to 5x speedup from skipping zeros ("4D-V"). That was wrong: the default kernels do not skip zeros, and the `sparsity` argument is ignored. The opt-in block-sparse kernels need a model trained for them. Measured numbers are in [benchmarks.md](benchmarks.md).

## Time an LLM-sized layer

From C++:

```bash
./build/bin/llama_bench       # one Llama-2-7B-sized feed-forward block, random weights
```

From Python, after building the shared library (`cmake --build build --target softaccelnpu_shared`):

```bash
python scripts/llm_5b_tester.py
```

Both use `gemm_extreme`, which quantizes all the weights again on every call, so they are slow for one token. `fast::gemm_s8s4` in `fastgemm.h` packs the weights once and is the better kernel for this shape; `npu_lab --group decode` times it.

For running real models on a CPU, use a complete runtime such as llama.cpp.
