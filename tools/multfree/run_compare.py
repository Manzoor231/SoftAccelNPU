#!/usr/bin/env python3
"""Compares multiplication-free training (RR codes + ternary weights) with
ordinary float training on the scikit-learn digits set, same network
(64-128-128-10), same train/test split, 3 seeds. Hyperparameters were chosen
on a validation split carved out of the training set, never on the test set.

This file may multiply: it holds the float baselines and the reporting.

Usage: python tools/multfree/run_compare.py [--seeds 3] [--epochs 40]
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "partition_lab"))
import multfree_train as mt  # noqa: E402
from sklearn.datasets import load_digits  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

SIZES = [64, 128, 128, 10]


def float_train(Xtr, ytr, Xte, yte, seed, epochs, mode):
    """mode: 'fp32-adam-ce' (standard), 'fp32-sgd-hinge' (same loss as the
    multiplication-free run), 'ternary-ste-ce' (BitNet-style ternary weights
    with float activations, straight-through estimator)."""
    rng = np.random.default_rng(seed)
    Ws = [rng.standard_normal((a, b)) * np.sqrt(2.0 / a) for a, b in zip(SIZES[:-1], SIZES[1:])]
    bs = [np.zeros(b) for b in SIZES[1:]]
    m = [np.zeros_like(W) for W in Ws]
    v = [np.zeros_like(W) for W in Ws]
    X, Xt = Xtr / 16.0, Xte / 16.0
    t = 0

    def eff(W):
        if mode != "ternary-ste-ce":
            return W
        d = 0.7 * np.abs(W).mean()
        return np.where(W > d, 1.0, np.where(W < -d, -1.0, 0.0)) * np.abs(W).mean()

    def fwd(x):
        acts, pre = [x], []
        h = x
        for i, W in enumerate(Ws):
            z = h @ eff(W) + bs[i]
            pre.append(z)
            h = np.maximum(z, 0) if i < len(Ws) - 1 else z
            acts.append(h)
        return acts, pre

    for _ in range(epochs):
        order = rng.permutation(len(X))
        for s in range(0, len(X), 32):
            idx = order[s:s + 32]
            acts, pre = fwd(X[idx])
            out = acts[-1]
            if mode.endswith("ce"):
                p = np.exp(out - out.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                g = p
                g[np.arange(len(idx)), ytr[idx]] -= 1
                g /= len(idx)
            else:
                yy = ytr[idx]
                wrong = out.copy()
                wrong[np.arange(len(idx)), yy] = -np.inf
                j = wrong.argmax(1)
                viol = out[np.arange(len(idx)), j] + 1.0 > out[np.arange(len(idx)), yy]
                g = np.zeros_like(out)
                g[np.arange(len(idx))[viol], j[viol]] = 1
                g[np.arange(len(idx))[viol], yy[viol]] -= 1
                g /= len(idx)
            t += 1
            for i in reversed(range(len(Ws))):
                gW, gb = acts[i].T @ g, g.sum(0)
                if i > 0:
                    g = (g @ eff(Ws[i]).T) * (pre[i - 1] > 0)
                if mode == "fp32-sgd-hinge":
                    m[i] = 0.9 * m[i] + gW
                    Ws[i] -= 0.05 * m[i]
                    bs[i] -= 0.05 * gb
                else:
                    m[i] = 0.9 * m[i] + 0.1 * gW
                    v[i] = 0.999 * v[i] + 0.001 * gW * gW
                    Ws[i] -= 1e-3 * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
                    bs[i] -= 1e-3 * gb
    acts, _ = fwd(Xt)
    return float((acts[-1].argmax(1) == yte).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()
    X, y = load_digits(return_X_y=True)
    X = X.astype(np.int64)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    rows = []
    for mode in ("fp32-adam-ce", "fp32-sgd-hinge", "ternary-ste-ce"):
        accs, t0 = [], time.time()
        for seed in range(args.seeds):
            accs.append(float_train(Xtr, ytr, Xte, yte, seed, args.epochs, mode))
        rows.append((mode, accs, (time.time() - t0) / args.seeds))
    for k in (1, 2, 3):
        accs, t0 = [], time.time()
        for seed in range(args.seeds):
            Ws = mt.train(Xtr, ytr, SIZES, k=k, epochs=args.epochs, seed=seed + 1, lr_shift=3, thr=512)
            c, n = mt.count_correct(Ws, Xte, yte, k)
            accs.append(c / n)
        rows.append((f"multfree RR k={k}", accs, (time.time() - t0) / args.seeds))
    print(f"digits, MLP {SIZES}, {args.epochs} epochs, {args.seeds} seeds, test set {len(yte)} images")
    print(f"{'method':22} {'test accuracy':>14} {'range':>14} {'s/seed':>8}")
    for name, accs, secs in rows:
        print(f"{name:22} {np.mean(accs):14.4f}   {min(accs):.3f}-{max(accs):.3f} {secs:8.1f}", flush=True)


if __name__ == "__main__":
    main()
