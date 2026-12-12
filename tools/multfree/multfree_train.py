"""Training loop with no multiplications anywhere: forward, backward, loss
gradient, normalization and weight update. Uses only mf_ops and integer
adds, shifts, compares and selects. check_no_multiply.py enforces this.

Design (each piece replaces a multiply):
- weights: ternary {-1, 0, 1}, derived from integer latent weights by two
  compares (the latent weights are what training updates);
- activations and gradients: RR codes with k terms (see mf_ops);
- layer products: selects and adds (ternary x code);
- weight gradients: exponent additions and shifts (code x code);
- loss: multiclass hinge; its gradient is +1 on the highest-scoring wrong
  class and -1 on the true class when the margin is violated (compares);
- scaling: right shifts chosen from the position of the top bit;
- optimizer: momentum with decay 1 - 2^-3 and step size 2^-lr_shift, both
  shifts; per-layer gradient normalization by a shift.
"""

import numpy as np

import mf_ops as mf

I64 = np.int64


def init_latent(shape, seed, bits):
    """Uniform integers in [-2^(bits-1), 2^(bits-1)) from xorshift."""
    size = np.zeros(shape).size
    state = np.arange(1, size + 1, dtype=np.uint32) + np.uint32(seed)
    for _ in range(4):
        state = mf.xorshift32(state)
    mask = np.uint32((1 << bits) - 1)
    return ((state & mask).astype(I64) - (1 << (bits - 1))).reshape(shape)


def ternary(latent, thr):
    return np.where(latent > thr, 1, np.where(latent < -thr, -1, 0)).astype(I64)


def forward(Ws, x0, k, abits):
    """Returns per-layer codes (inputs to each layer), pre-activations, scores."""
    codes, pre = [], []
    s, e = mf.rr_encode(x0, k)
    x = mf.rr_decode(s, e)
    for li, W in enumerate(Ws):
        codes.append((s, e))
        z = mf.ternary_matmul(x, W)
        pre.append(z)
        if li == len(Ws) - 1:
            return codes, pre, z
        h = np.where(z > 0, z, 0)
        h, _ = mf.shift_normalize(h, abits)
        s, e = mf.rr_encode(h, k)
        x = mf.rr_decode(s, e)


def hinge_grad(scores, y):
    """dL/dscore for the multiclass hinge loss max(0, margin + max_wrong - true)."""
    B, C = scores.shape
    onehot = np.arange(C)[None, :] == y[:, None]
    lowest = scores.min() - 1
    wrong = np.where(onehot, lowest, scores)
    jstar = wrong.argmax(1)
    true = np.where(onehot, scores, lowest).max(1)
    top = wrong.max(1)
    margin = (np.abs(scores).max() >> 3) + 1
    violate = (top + margin) > true
    g = np.zeros((B, C), dtype=I64)
    g = np.where((np.arange(C)[None, :] == jstar[:, None]) & violate[:, None], 1, g)
    g = np.where(onehot & violate[:, None], -1, g)
    return g


def train(Xtr, ytr, sizes, k=2, epochs=30, batch=32, seed=1, lr_shift=2, thr=1 << 9, clip=1 << 12,
          abits=7, gbits=7, ubits=9, latent_bits=12):
    Ls = [init_latent((a, b), seed + i, latent_bits) for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:]))]
    Ms = [np.zeros_like(L) for L in Ls]
    order = np.arange(len(Xtr))
    state = np.arange(1, len(Xtr) + 1, dtype=np.uint32) + np.uint32(seed)
    for _ in range(epochs):
        state = mf.xorshift32(state)
        order = np.argsort(state)  # shuffle by sorting random keys
        for start in range(0, len(Xtr), batch):
            idx = order[start:start + batch]
            Ws = [ternary(L, thr) for L in Ls]
            codes, pre, scores = forward(Ws, Xtr[idx], k, abits)
            g = hinge_grad(scores, ytr[idx])
            gs, ge = mf.rr_encode(g, 1)
            for li in range(len(Ws) - 1, -1, -1):
                xs, xe = codes[li]
                gW = mf.code_outer_sum(xs, xe, gs, ge)
                if li > 0:
                    gx = mf.ternary_matmul_t(mf.rr_decode(gs, ge), Ws[li])
                    gx = np.where(pre[li - 1] > 0, gx, 0)
                    gx, _ = mf.shift_normalize(gx, gbits)
                    gs, ge = mf.rr_encode(gx, k)
                gn, _ = mf.shift_normalize(gW, ubits)
                Ms[li] = Ms[li] - (Ms[li] >> 3) + gn
                Ls[li] = np.clip(Ls[li] - (Ms[li] >> lr_shift), -clip, clip)
    return [ternary(L, thr) for L in Ls]


def count_correct(Ws, X, y, k, abits=7):
    _, _, scores = forward(Ws, X, k, abits)
    return int((scores.argmax(1) == y).sum()), len(y)
