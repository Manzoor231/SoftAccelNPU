# SoftAccelNPU architecture

SoftAccelNPU is a CPU GEMM library with a simulated "value-aware" cache model beside it. The kernels do real work; the cache and power models only produce estimates.

## 1. The "4D-V" idea (simulated)

A normal cache moves a zero at the same cost as any other value. "4D-V" (4th dimension: value) is the idea of detecting zeros and skipping the work they cause.

### How it Works

Today this exists only as a simulation. `CacheModel` counts simulated accesses and estimates how many bytes zero compression could save. The default kernels do not skip zeros. Opt-in block-sparse kernels skip whole blocks, separately from this cache model (see [benchmarks.md](benchmarks.md)).

The diagram shows the intended design, not current behaviour:

```mermaid
graph LR
    subgraph "Standard Silicon"
        D[Data Pipe] --> ALU[Compute Unit]
    end

    subgraph "4D-V design (not implemented in kernels)"
        VD[Virtual Data] --> VM[Value Monitor]
        VM -- Skip --> VOUT[Virtual Output]
        VM -- Compute --> VALU[SIMD FMA Unit]
        VALU --> VOUT
    end

    style VM fill:#f96,stroke:#333,stroke-width:4px
    style VALU fill:#9f9,stroke:#333
```

## 2. Hierarchical Tiling (Zen 2 Optimization)

We use a multi-level blocking strategy designed specifically for the Zen 2 cache hierarchy.

| Level | Cache Layer | Size | Optimization Goal |
|-------|-------------|------|-------------------|
| **NC-Block** | **L3 (32 MB)** | Global | Thread-level load balancing across 12 logical cores. |
| **MC-Panel** | **L2 (256 KB)**| Macro | Ensuring Matrix A remains "hot" for multiple B-panels. |
| **KC-Inner** | **L1 (32 KB)** | Micro | Minimizing DRAM latency inside the FMA dot-product. |
| **Micro-Tile**| **Registers** | 6 x 16 | Saturating the AVX2 vector ports. |

## 3. The Math of Performance

SoftAccelNPU adheres to the strict industry definition of Floating Point Operations:
$$FLOPS = 2 \times M \times N \times K$$
*(The factor of 2 accounts for the Fused Multiply-Add operation).*

The kernels are compared with a plain reference in `tests/test_kernels.cpp`. INT8 and INT4 results must match exactly; FP32 must match within rounding error.
