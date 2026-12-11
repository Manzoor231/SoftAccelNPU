#!/usr/bin/env python3
"""Partition-shaped (Young diagram) weight masks, tested on a small MLP.

Experiment, run on this machine in about a minute:
  1. Train a 64-256-256-10 MLP on the scikit-learn digits set (numpy only).
  2. Prune the 256x256 hidden layer to a fixed density with several masks.
  3. Report test accuracy before and after a short fine-tune with the mask fixed.

Masks compared at the same density, all at 16x16 block granularity except
"unstructured":
  unstructured      keep the largest |w| (upper bound, no fast kernel on CPU)
  block-magnitude   keep the blocks with the largest norm
  ramanujan-random  a d-regular random block mask (expander), weight-agnostic
  rectangle         keep a top-left r x c rectangle after sorting units by norm
                    (the Matryoshka / nested-dropout shape)
  young-dp          keep a Young diagram after sorting units by norm, chosen by
                    an exact dynamic program over partitions of the block budget
  young+expander    one block per row from a random perfect matching (keeps
                    every unit connected), the rest as the best Young diagram

Sorting hidden units is free: permuting the outputs of one layer and the inputs
of the next leaves the network's function unchanged.

Usage: python tools/partition_lab/young_masks.py [--density 0.25] [--seeds 3]
Needs numpy and scikit-learn (for the digits data only).
"""

import argparse
import json
import sys

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

BS = 16  # block size, matching the 16-column kernel panels


# ---------- tiny MLP in numpy ----------

def init(rng, sizes):
    return [(rng.standard_normal((a, b)) * np.sqrt(2.0 / a), np.zeros(b)) for a, b in zip(sizes[:-1], sizes[1:])]


def forward(params, x, masks=None):
    acts = [x]
    h = x
    for i, (W, b) in enumerate(params):
        Wm = W * masks[i] if masks and masks[i] is not None else W
        h = h @ Wm + b
        if i < len(params) - 1:
            h = np.maximum(h, 0)
        acts.append(h)
    return acts


def accuracy(params, x, y, masks=None):
    return float((forward(params, x, masks)[-1].argmax(1) == y).mean())


def train(params, x, y, epochs, lr, rng, masks=None, batch=64):
    m = [[np.zeros_like(W), np.zeros_like(b)] for W, b in params]
    v = [[np.zeros_like(W), np.zeros_like(b)] for W, b in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for s in range(0, len(x), batch):
            idx = order[s:s + batch]
            acts = forward(params, x[idx], masks)
            logits = acts[-1]
            p = np.exp(logits - logits.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            g = p
            g[np.arange(len(idx)), y[idx]] -= 1
            g /= len(idx)
            t += 1
            for i in reversed(range(len(params))):
                W, b = params[i]
                Wm = W * masks[i] if masks and masks[i] is not None else W
                gW, gb = acts[i].T @ g, g.sum(0)
                if masks and masks[i] is not None:
                    gW = gW * masks[i]
                if i > 0:
                    g = (g @ Wm.T) * (acts[i] > 0)
                for j, gr in enumerate((gW, gb)):
                    m[i][j] = 0.9 * m[i][j] + 0.1 * gr
                    v[i][j] = 0.999 * v[i][j] + 0.001 * gr * gr
                    step = lr * (m[i][j] / (1 - 0.9 ** t)) / (np.sqrt(v[i][j] / (1 - 0.999 ** t)) + 1e-8)
                    params[i] = (params[i][0] - step, params[i][1]) if j == 0 else (params[i][0], params[i][1] - step)
    return params


# ---------- free reparametrization: sort hidden units ----------

def sort_layer(params, li):
    """Permute rows (inputs) and columns (outputs) of layer li by norm, largest
    first, and permute the neighbouring layers to match. Function unchanged."""
    W, b = params[li]
    out_order = np.argsort(-np.linalg.norm(W, axis=0))
    in_order = np.argsort(-np.linalg.norm(W, axis=1))
    params = list(params)
    params[li] = (W[np.ix_(in_order, out_order)], b[out_order])
    Wp, bp = params[li - 1]
    params[li - 1] = (Wp[:, in_order], bp[in_order])
    Wn, bn = params[li + 1]
    params[li + 1] = (Wn[out_order, :], bn)
    return params


# ---------- masks ----------

def block_energy(W):
    R, C = W.shape[0] // BS, W.shape[1] // BS
    return (W.reshape(R, BS, C, BS) ** 2).sum(axis=(1, 3))


def expand(block_mask):
    return np.kron(block_mask, np.ones((BS, BS)))


def young_dp(E, budget):
    """Exact DP: choose widths lam[0] >= lam[1] >= ... >= 0 (a partition of at
    most `budget` blocks into at most R parts, each part <= C) maximizing the
    kept energy sum_i sum_{j < lam[i]} E[i, j]. O(R * C * budget)."""
    R, C = E.shape
    P = np.concatenate([np.zeros((R, 1)), np.cumsum(E, axis=1)], axis=1)  # prefix energy
    NEG = -np.inf
    # best[w, u]: best value of the rows so far, with last width w and u blocks used
    best = np.full((C + 1, budget + 1), NEG)
    for w in range(min(C, budget) + 1):
        best[w, w] = P[0, w]
    args = []
    for i in range(1, R):
        # suffix max over previous widths w' >= w, and which w' gave it
        smax = np.full((C + 2, budget + 1), NEG)
        sarg = np.zeros((C + 2, budget + 1), dtype=int)
        for w in range(C, -1, -1):
            take = best[w] > smax[w + 1]
            smax[w] = np.where(take, best[w], smax[w + 1])
            sarg[w] = np.where(take, w, sarg[w + 1])
        new = np.full((C + 1, budget + 1), NEG)
        arg = np.zeros((C + 1, budget + 1), dtype=int)
        for w in range(min(C, budget) + 1):
            new[w, w:] = smax[w, : budget + 1 - w] + P[i, w]
            arg[w, w:] = sarg[w, : budget + 1 - w]
        args.append(arg)
        best = new
    w, u = (int(v) for v in np.unravel_index(np.argmax(best), best.shape))
    lam = [0] * R
    for i in range(R - 1, 0, -1):
        lam[i] = w
        pw = int(args[i - 1][w, u])
        u -= w
        w = pw
    lam[0] = w
    return lam


def mask_from_widths(lam, C):
    return np.array([[1.0 if j < l else 0.0 for j in range(C)] for l in lam])


def make_mask(kind, W, density, rng):
    R, C = W.shape[0] // BS, W.shape[1] // BS
    budget = int(round(density * R * C))
    if kind == "unstructured":
        k = int(round(density * W.size))
        thr = np.sort(np.abs(W).ravel())[-k]
        return (np.abs(W) >= thr).astype(float)
    E = block_energy(W)
    if kind == "block-magnitude":
        keep = np.argsort(-E.ravel())[:budget]
        bm = np.zeros(R * C)
        bm[keep] = 1
        return expand(bm.reshape(R, C))
    if kind == "ramanujan-random":
        d = budget // R
        bm = np.zeros((R, C))
        for _ in range(d):
            while True:
                perm = rng.permutation(C)
                if not bm[np.arange(R), perm].any():
                    break
            bm[np.arange(R), perm] = 1
        return expand(bm)
    if kind == "rectangle":
        best, shape = -1, None
        for r in range(1, R + 1):
            c = min(C, budget // r)
            if c == 0:
                continue
            e = E[:r, :c].sum()
            if e > best:
                best, shape = e, (r, c)
        bm = np.zeros((R, C))
        bm[: shape[0], : shape[1]] = 1
        return expand(bm)
    if kind == "young-dp":
        return expand(mask_from_widths(young_dp(E, budget), C))
    if kind == "young+expander":
        # Spend one block per row on a random perfect matching (a 1-regular
        # bipartite graph, so every unit keeps a connection), the rest on the
        # best Young diagram for the remaining energy.
        bm = np.zeros((R, C))
        perm = rng.permutation(C)
        bm[np.arange(R), perm] = 1
        rest = young_dp(E * (1 - bm), budget - R)
        return expand(np.maximum(bm, mask_from_widths(rest, C)))
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--density", type=float, default=0.25)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    kinds = ["unstructured", "block-magnitude", "ramanujan-random", "rectangle", "young-dp", "young+expander"]
    rows = {k: {"pruned": [], "finetuned": [], "energy": []} for k in kinds}
    dense = []
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        params = train(init(rng, [64, 256, 256, 10]), Xtr, ytr, epochs=40, lr=1e-3, rng=rng)
        params = sort_layer(params, 1)
        dense.append(accuracy(params, Xte, yte))
        for k in kinds:
            mask = make_mask(k, params[1][0], args.density, np.random.default_rng(100 + seed))
            masks = [None, mask, None]
            W = params[1][0]
            rows[k]["energy"].append(float(((W * mask) ** 2).sum() / (W ** 2).sum()))
            rows[k]["pruned"].append(accuracy(params, Xte, yte, masks))
            p2 = train([(W.copy(), b.copy()) for W, b in params], Xtr, ytr, epochs=10, lr=5e-4,
                       rng=np.random.default_rng(200 + seed), masks=masks)
            rows[k]["finetuned"].append(accuracy(p2, Xte, yte, masks))
            rows[k]["density"] = float(mask.mean())
    out = {"task": "sklearn digits, MLP 64-256-256-10, prune 256x256 layer", "density": args.density,
           "seeds": args.seeds, "dense_acc": float(np.mean(dense)), "results": {}}
    for k in kinds:
        r = rows[k]
        out["results"][k] = {m: [float(np.mean(r[m])), float(np.min(r[m])), float(np.max(r[m]))]
                             for m in ("energy", "pruned", "finetuned")}
        out["results"][k]["density"] = r["density"]
    if args.json:
        print(json.dumps(out, indent=1))
        return
    print(f"{out['task']}; dense test accuracy {out['dense_acc']:.4f} (mean of {args.seeds} seeds)")
    print(f"{'mask':18} {'density':>7} {'energy kept':>12} {'acc pruned':>11} {'acc fine-tuned':>15}")
    for k in kinds:
        r = out["results"][k]
        print(f"{k:18} {r['density']:7.3f} {r['energy'][0]:12.3f} {r['pruned'][0]:11.4f} "
              f"{r['finetuned'][0]:9.4f} ({r['finetuned'][1]:.3f}-{r['finetuned'][2]:.3f})")


if __name__ == "__main__":
    sys.exit(main())
