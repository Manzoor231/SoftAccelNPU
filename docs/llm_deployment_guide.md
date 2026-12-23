# SoftAccelNPU and large language models

SoftAccelNPU cannot run a full language model yet. It has no tokenizer, attention or generation loop, and it does not load model weights. What you can do is time the matrix multiplications that make up most of a model's work, at realistic sizes.

## No sparse speedup

An earlier version of this guide promised a 3x to 5x speedup from skipping zeros ("4D-V"). That was wrong: no compute kernel skips zeros, and the `sparsity` argument is ignored. Measured numbers are in [benchmarks.md](benchmarks.md).

## Time an LLM-sized layer

From C++:

```bash
./build/bin/llama_bench       # one Llama-2-7B-sized feed-forward block, random weights
```

From Python, after building the shared library (`cmake --build build --target softaccelnpu_shared`):

```bash
python scripts/llm_5b_tester.py
```

Both use the INT4 path, which is scalar today and therefore slow. The FP32 path (`GemmOps::gemm_tiled`) is currently much faster.

For running real models on a CPU, use a complete runtime such as llama.cpp.
