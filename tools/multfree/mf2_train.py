"""Multiplication-free trainer, version 2: the reference for the native C++
trainer (src/ops/mf_train.cpp). Integer adds, shifts, compares and selects
only; check_no_multiply.py enforces this.

Changes from multfree_train.py (round 4), each aimed at a fast CPU kernel:
- weights: RR weights (rr_weights.py): ternary, and along every column the
  nonzero positions differ by at least 2. The forward pass then runs on the
  table-lookup kernel fast::gemm_rr_lut. "ternary" keeps plain ternary.
- activations: plain 6-bit integers after ReLU (shift-normalized to
  [0, 63]), so a table entry (at most 2 activations) fits in int8. Optional
  RR codes with k terms (k = 0 is off).
- weight gradient: dW = x^T t, where t is a stochastic ternary rounding of
  the layer gradient g (t = sign(g) when a random draw is below |g|, else 0;
  unbiased up to a power of two). dW is then a ternary product, the same
  kernel as the forward pass. "exact" uses every NAF digit plane of g.
- input gradient: dX = g W^T with int8 g, the ternary sign-and-add kernel.

All randomness is xorshift32 so the C++ trainer can match this bit for bit.
"""

import numpy as np

import mf_ops as mf
import rr_weights as rw

I64 = np.int64


def init_state(n, seed):
    s = np.arange(1, n + 1, dtype=np.uint32) + np.uint32(seed)
    for _ in range(4):
        s = mf.xorshift32(s)
    return s


def init_latent(I, J, seed, bits):
    st = init_state(np.zeros((I, J)).size, seed)
    mask = np.uint32((1 << bits) - 1)
    return ((st & mask).astype(I64) - (1 << (bits - 1))).reshape(I, J)


def project(L, thr, wcode):
    if wcode == "rr":
        return rw.project_rr(L, thr)
    if wcode == "rr-group":
        return rw.project_rr_group(L, thr)
    return rw.project_ternary(L, thr)


def act_code(h, k):
    if k == 0:
        return h
    s, e = mf.rr_encode(h, k)
    return mf.rr_decode(s, e)


def mean_normalize(h, abits, mean_shift):
    """Shift so the mean |h| is about 2^mean_shift, the mean estimated as
    2^(msb(sum |h|) - msb(count)); then saturate at +-(2^abits - 1).
    Matches Config::mean_shift in src/ops/mf_train.cpp."""
    total = int(np.abs(h).sum())
    if total == 0:
        return h
    lm = int(mf.msb(np.array([total]))[0]) - int(mf.msb(np.array([h.size]))[0])
    s = max(lm - mean_shift, 0)
    amax = (1 << abits) - 1
    return np.clip(h >> s, -amax, amax)


def forward(Ws, x0, k, abits, leak_shift=0, mean_shift=0):
    xs, pre = [], []
    x = act_code(x0, k)
    for li, W in enumerate(Ws):
        xs.append(x)
        z = mf.ternary_matmul(x, W)
        pre.append(z)
        if li == len(Ws) - 1:
            return xs, pre, z
        h = np.where(z > 0, z, (z >> leak_shift) if leak_shift else 0)
        if mean_shift:
            h = mean_normalize(h, abits, mean_shift)
        else:
            h, _ = mf.shift_normalize(h, abits)
        x = act_code(h, k)


def stochastic_ternary(g, gbits, state):
    """t = sign(g) where (random & (2^gbits - 1)) < |g|; |g| < 2^gbits."""
    r = (state[:g.size] & np.uint32((1 << gbits) - 1)).astype(I64).reshape(g.shape)
    a = np.abs(g)
    return np.where(r < a, np.where(g > 0, 1, -1), 0)


def stochastic_pow2(g, gbits, planes, state):
    """Unbiased stochastic rounding of g (|g| < 2^gbits) to 0 or a signed
    power of two 2^e with e in [gbits - planes + 1, gbits]. Returns the list
    of ternary planes (one per exponent, low first) and the lowest exponent.
    For |g| >= 2^lo: with e = msb(|g|), round up to 2^(e+1) when a random
    draw in [0, 2^e) is below |g| - 2^e, else down to 2^e. For |g| < 2^lo:
    2^lo when a draw in [0, 2^lo) is below |g|, else 0."""
    lo = gbits - planes + 1
    r = state[:g.size].astype(I64).reshape(g.shape)
    a = np.abs(g)
    e = mf.msb(np.where(a > 0, a, 1))
    big = a >= (1 << lo)
    low_part = a - np.left_shift(I64(1), e)
    up_big = (r & (np.left_shift(I64(1), e) - 1)) < low_part
    eb = np.where(up_big, e + 1, e)
    up_small = (r & ((1 << lo) - 1)) < a
    ee = np.where(big, eb, np.where(up_small, lo, -1))
    sg = np.where(g > 0, 1, -1)
    out = []
    for lev in range(lo, gbits + 1):
        out.append(np.where(ee == lev, sg, 0))
    return out, lo


def xbin_state(x, li, gstate):
    """Random draws for stochastic binary activations: reuse the layer's
    gradient stream, extended by xorshift when x is larger."""
    st = gstate[li]
    out = [st]
    total = st.size
    while total < x.size:
        st = mf.xorshift32(st)
        out.append(st)
        total = total + st.size
    return np.concatenate(out)[:x.size].astype(I64).reshape(x.shape)


def exact_outer(x, g, nbits=9):
    """sum over b of x[b, i] g[b, j] by NAF digit planes of g (exact)."""
    planes = rw.naf_digits(g, nbits)
    out = np.zeros((x.shape[1], g.shape[1]), dtype=I64)
    for e, d in enumerate(planes):
        out = out + (mf.ternary_matmul(x.T, d) << e)
    return out


def train(Xtr, ytr, sizes, epochs=30, batch=32, seed=1, lr_shift=3, thr=512, clip=4096,
          abits=6, gbits=7, ubits=9, latent_bits=12, wcode="rr", k=0, dw="stoch", on_epoch=None,
          drop_shift=0, leak_shift=0, optimizer=0, mom_shift=3, lion_b1=3, mean_shift=0):
    """optimizer 0: momentum, L -= M >> lr_shift. optimizer 1: sign of
    momentum as in the Lion optimizer: c = (2^b1 - 1) M + 2^mom_shift g,
    L -= sign(c) << lr_shift; in both, M = M - (M >> mom_shift) + g."""
    nl = len(sizes) - 1
    Ls = [init_latent(sizes[i], sizes[i + 1], seed + i, latent_bits) for i in range(nl)]
    Ms = [np.zeros_like(L) for L in Ls]
    gstate = [init_state(np.zeros((batch, sizes[i + 1])).size, seed + 100 + i) for i in range(nl)]
    state = np.arange(1, len(Xtr) + 1, dtype=np.uint32) + np.uint32(seed)
    for ep in range(epochs):
        state = mf.xorshift32(state)
        order = np.argsort(state, kind="stable")
        for start in range(0, len(Xtr), batch):
            idx = order[start:start + batch]
            Ws = [project(L, thr, wcode) for L in Ls]
            xs, pre, scores = forward(Ws, Xtr[idx], k, abits, leak_shift, mean_shift)
            g = hinge_grad(scores, ytr[idx])
            for li in range(nl - 1, -1, -1):
                if li == nl - 1:
                    t = g  # hinge gradient is already ternary
                elif dw == "stoch":
                    gstate[li] = mf.xorshift32(gstate[li])
                    t = stochastic_ternary(g, gbits, gstate[li])
                else:
                    t = None
                if t is not None:
                    gW = mf.ternary_matmul(xs[li].T, t)
                elif dw.startswith("planes"):
                    gstate[li] = mf.xorshift32(gstate[li])
                    planes, lo = stochastic_pow2(g, gbits, int(dw[6:]), gstate[li])
                    gW = np.zeros((xs[li].shape[1], g.shape[1]), dtype=I64)
                    for pi, d in enumerate(planes):
                        gW = gW + (mf.ternary_matmul(xs[li].T, d) << pi)
                elif dw.startswith("row"):
                    # per-sample power-of-two normalization before rounding:
                    # g_b << d_b, and x_b >> d_b keeps the product's scale
                    gstate[li] = mf.xorshift32(gstate[li])
                    rmax = np.abs(g).max(1)
                    rexp = mf.msb(np.where(rmax > 0, rmax, 1))
                    d = (rexp.max() - rexp)[:, None]
                    gr = g << d
                    xr = xs[li] >> d
                    if dw == "rowstoch":
                        t = stochastic_ternary(gr, gbits, gstate[li])
                        gW = mf.ternary_matmul(xr.T, t)
                    else:
                        planes, lo = stochastic_pow2(gr, gbits, int(dw[9:]), gstate[li])
                        gW = np.zeros((xs[li].shape[1], g.shape[1]), dtype=I64)
                        for pi, dd in enumerate(planes):
                            gW = gW + (mf.ternary_matmul(xr.T, dd) << pi)
                elif dw.startswith("rrg"):
                    # deterministic: g truncated to its top k NAF digits
                    sg_, eg_ = mf.rr_encode(g, int(dw[3:]))
                    gW = exact_outer(xs[li], mf.rr_decode(sg_, eg_))
                elif dw == "xbin":
                    gstate[li] = mf.xorshift32(gstate[li])
                    xr = (xbin_state(xs[li], li, gstate) & ((1 << abits) - 1))
                    xb = np.where(xr < xs[li], 1, 0)
                    gW = mf.ternary_matmul(g.T, xb).T
                else:
                    gW = exact_outer(xs[li], g)
                if li > 0:
                    gx = mf.ternary_matmul_t(g, Ws[li])
                    gx = np.where(pre[li - 1] > 0, gx, (gx >> leak_shift) if leak_shift else 0)
                    g, _ = mf.shift_normalize(gx, gbits)
                gn, _ = mf.shift_normalize(gW, ubits)
                if optimizer == 0:
                    Ms[li] = Ms[li] - (Ms[li] >> mom_shift) + gn
                    Ls[li] = np.clip(Ls[li] - (Ms[li] >> lr_shift), -clip, clip)
                else:
                    c = (Ms[li] << lion_b1) - Ms[li] + (gn << mom_shift)
                    step = np.where(c > 0, 1 << lr_shift, np.where(c < 0, -(1 << lr_shift), 0))
                    Ms[li] = Ms[li] - (Ms[li] >> mom_shift) + gn
                    Ls[li] = np.clip(Ls[li] - step, -clip, clip)
                if drop_shift:
                    # latent weights above the threshold that the gap rule
                    # dropped decay toward zero (as SR-STE does for N:M
                    # sparsity), so the chosen pattern stops flipping
                    dropped = (Ws[li] == 0) & (np.abs(Ls[li]) > thr)
                    Ls[li] = np.where(dropped, Ls[li] - (Ls[li] >> drop_shift), Ls[li])
        if on_epoch is not None:
            on_epoch(ep, [project(L, thr, wcode) for L in Ls])
    return [project(L, thr, wcode) for L in Ls], Ls


def hinge_grad(scores, y):
    """Same rule as multfree_train.hinge_grad: +1 on the top wrong class and
    -1 on the true class when the margin (max|score| >> 3) + 1 is violated."""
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


def count_correct(Ws, X, y, k=0, abits=6, leak_shift=0, mean_shift=0):
    _, _, scores = forward(Ws, X, k, abits, leak_shift, mean_shift)
    return int((scores.argmax(1) == y).sum()), len(y)
