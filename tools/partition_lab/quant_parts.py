#!/usr/bin/env python3
"""Partition ideas for weight quantization, tested on the same small MLP.

1. Sum-of-parts codebook. Each weight is s * (2^-i + 2^-j): a partition of
   its magnitude into at most two distinct powers of two, so x * w becomes two
   shifts and an add. 15 levels (4 bits), denser near zero. This is the idea
   of Additive Powers-of-Two quantization (Li et al., ICLR 2020).
2. Bit budget as a partition. Split a total budget of B bits across the rows
   of every layer (each row gets 0 to 8 bits) to minimize a weighted error;
   solved exactly by dynamic programming over the budget (a knapsack). This is
   mixed-precision quantization; the per-row granularity and the exact DP are
   the parts tested here.

Weighted error: the squared weight error of row r times the mean square of the
input feeding it, a diagonal proxy for the layer's output error (as in OBQ and
GPTQ). No fine-tuning after quantization.

Usage: python tools/partition_lab/quant_parts.py [--seeds 3]
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from young_masks import accuracy, forward, init, train  # noqa: E402
from sklearn.datasets import load_digits  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

PARTS_LEVELS = np.array(sorted({0.0, 1 / 16, 1 / 8, 1 / 4, 3 / 8, 1 / 2, 3 / 4, 1.0}))  # sums of <= 2 powers of two
BITS = [0, 1, 2, 3, 4, 5, 6, 8]  # 0 bits drops the row, 1 bit keeps sign times mean magnitude


def quant_uniform(w, bits):
    """Symmetric per-row uniform quantization; w is one row (input weights of a unit)."""
    if bits == 0:
        return np.zeros_like(w)
    if bits == 1:
        return np.sign(w) * np.abs(w).mean()
    qmax = 2 ** (bits - 1) - 1
    m = np.abs(w).max()
    if m == 0:
        return w
    # Clipping search: the scale that minimizes squared error, so low-bit
    # uniform is a fair baseline rather than max-scaled.
    best, best_err = w, np.inf
    for frac in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
        s = m * frac / qmax
        q = np.clip(np.round(w / s), -qmax - 1, qmax) * s
        err = ((q - w) ** 2).sum()
        if err < best_err:
            best, best_err = q, err
    return best


def quant_parts(w):
    """Nearest sum-of-parts level after per-row scaling; scale chosen by a small search."""
    m = np.abs(w).max()
    if m == 0:
        return w
    best, best_err = w, np.inf
    for frac in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
        s = m * frac
        mag = np.abs(w) / s
        idx = np.abs(mag[:, None] - PARTS_LEVELS[None, :]).argmin(1)
        q = np.sign(w) * PARTS_LEVELS[idx] * s
        err = ((q - w) ** 2).sum()
        if err < best_err:
            best, best_err = q, err
    return best


def allocate_bits(cost, budget):
    """cost[r][k]: error of row r at BITS[k]. Exact DP: minimize sum of costs
    with sum of bits <= budget. Returns bits per row."""
    R = len(cost)
    INF = np.inf
    dp = np.full(budget + 1, INF)
    dp[0] = 0.0
    choice = np.zeros((R, budget + 1), dtype=int)
    for r in range(R):
        new = np.full(budget + 1, INF)
        for k, b in enumerate(BITS):
            cand = np.full(budget + 1, INF)
            cand[b:] = dp[: budget + 1 - b] + cost[r][k]
            better = cand < new
            new[better] = cand[better]
            choice[r][better] = k
        dp = new
    u = int(np.argmin(dp))
    bits = [0] * R
    for r in range(R - 1, -1, -1):
        k = choice[r][u]
        bits[r] = BITS[k]
        u -= BITS[k]
    return bits


def quantize_model(params, Xtr, method, avg_bits):
    acts = forward(params, Xtr)
    out = []
    total_bits = 0
    for li, (W, b) in enumerate(params):
        h = acts[li]  # input to this layer
        power = (h ** 2).mean(0)  # mean square of each input feature
        Wq = np.empty_like(W)
        cols = W.T  # one row per output unit: its input weights
        if method == "uniform":
            for r, w in enumerate(cols):
                Wq[:, r] = quant_uniform(w, avg_bits)
            total_bits += avg_bits * W.size
        elif method == "parts":
            for r, w in enumerate(cols):
                Wq[:, r] = quant_parts(w)
            total_bits += 4 * W.size
        elif method == "dp-bits":
            cost = [[float((((quant_uniform(w, bb) - w) ** 2) * power).sum()) for bb in BITS] for w in cols]
            bits = allocate_bits(cost, int(avg_bits * len(cols)))
            for r, w in enumerate(cols):
                Wq[:, r] = quant_uniform(w, bits[r])
            total_bits += sum(bits) * W.shape[0]
        out.append((Wq, b))
    return out, total_bits / sum(W.size for W, _ in params)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    configs = [("uniform", 4), ("parts", 4), ("uniform", 3), ("dp-bits", 3), ("uniform", 2), ("dp-bits", 2),
               ("uniform", 1), ("dp-bits", 1.5), ("dp-bits", 1)]
    res = {c: [] for c in configs}
    dense = []
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        params = train(init(rng, [64, 256, 256, 10]), Xtr, ytr, epochs=40, lr=1e-3, rng=rng)
        dense.append(accuracy(params, Xte, yte))
        for c in configs:
            q, avg = quantize_model(params, Xtr, *c)
            res[c].append((accuracy(q, Xte, yte), avg))
    print(f"digits MLP, all layers quantized, no fine-tune; dense accuracy {np.mean(dense):.4f} ({args.seeds} seeds)")
    print(f"{'method':10} {'avg bits':>8} {'accuracy':>9} {'range':>14}")
    for c in configs:
        a = [r[0] for r in res[c]]
        print(f"{c[0]:10} {np.mean([r[1] for r in res[c]]):8.2f} {np.mean(a):9.4f}   {min(a):.3f}-{max(a):.3f}")


if __name__ == "__main__":
    main()
