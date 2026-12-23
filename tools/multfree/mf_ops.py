"""Multiplication-free arithmetic for training: integer adds, subtracts,
shifts, compares, selects, XOR and sums only.

check_no_multiply.py parses this file and multfree_train.py and fails if
either contains a multiply, divide, power, matrix product, or a call to
numpy's multiply/dot/matmul/einsum/prod/divide.

Number format: Rogers-Ramanujan gap codes (RR codes). A value is a signed
sum of at most k powers of two whose exponents differ by at least 2:
    v = s1 * 2^e1 + s2 * 2^e2 + ...,  e1 >= e2 + 2 >= e3 + 4 ...
The gap condition is the "parts differ by at least 2" condition of the first
Rogers-Ramanujan identity, applied to the exponents. In binary arithmetic the
same digits are the leading terms of the non-adjacent form (NAF), the signed
binary representation with the fewest nonzero digits. Multiplying two RR
codes with k terms each is k*k exponent additions and shifts.
"""

import numpy as np

I64 = np.int64


def xorshift32(state):
    """Pseudo-random uint32 stream using only shifts and XOR (Marsaglia)."""
    x = state.astype(np.uint32)
    x ^= (x << np.uint32(13))
    x ^= (x >> np.uint32(17))
    x ^= (x << np.uint32(5))
    return x


def msb(a):
    """Index of the highest set bit of each positive int64 (0 for a == 0),
    by binary search with shifts and compares."""
    a = a.astype(I64)
    p = np.zeros(a.shape, dtype=I64)
    for s in (32, 16, 8, 4, 2, 1):
        up = (a >> (p + s)) > 0
        p = np.where(up, p + s, p)
    return p


def rr_encode(v, k, nbits=40):
    """Leading k digits of the non-adjacent form of each value.
    Returns (sign, exp) arrays of shape (k,) + v.shape; sign in {-1, 0, 1}.
    NAF digits: while a > 0, if a is odd the digit is 2 - (a mod 4), which is
    +1 or -1, and a -= digit; then a >>= 1. Its nonzero digits are never
    adjacent, so the kept exponents differ by at least 2. Dropping the lower
    digits truncates toward the leading terms."""
    v = v.astype(I64)
    neg = v < 0
    a = np.abs(v)
    digits = []
    for _ in range(nbits):
        odd = (a & 1) == 1
        d = np.where(odd, 2 - (a & 3), 0)
        a = (a - d) >> 1
        digits.append(d)
    signs = [np.zeros(v.shape, dtype=I64) for _ in range(k)]
    exps = [np.zeros(v.shape, dtype=I64) for _ in range(k)]
    kept = np.zeros(v.shape, dtype=I64)
    for e in range(nbits - 1, -1, -1):
        d = digits[e]
        take = (d != 0) & (kept < k)
        for t in range(k):
            slot = take & (kept == t)
            sd = np.where(neg, -d, d)
            signs[t] = np.where(slot, sd, signs[t])
            exps[t] = np.where(slot, e, exps[t])
        kept = kept + take
    return np.stack(signs), np.stack(exps)


def rr_decode(signs, exps):
    out = np.zeros(signs.shape[1:], dtype=I64)
    for s, e in zip(signs, exps):
        t = np.left_shift(I64(1), e)
        out = out + np.where(s > 0, t, np.where(s < 0, -t, 0))
    return out


def shift_normalize(v, bits):
    """Arithmetic right shift so max |v| < 2^bits; returns (v, shift)."""
    m = np.abs(v).max()
    s = int(max(int(msb(np.array([m]))[0]) - bits + 1, 0)) if m > 0 else 0
    return v >> s, s


def ternary_matmul(x, w):
    """x (B, I) integers, w (I, J) in {-1, 0, 1}: out[b, j] = sum over i of
    x[b, i] where w = 1, minus x[b, i] where w = -1. Selects and adds only."""
    x3 = x[:, :, None]
    pos = np.where(w[None, :, :] > 0, x3, 0).sum(1)
    neg = np.where(w[None, :, :] < 0, x3, 0).sum(1)
    return pos - neg


def ternary_matmul_t(g, w):
    """g (B, J), w (I, J) ternary: out[b, i] = sum over j of w[i, j] g[b, j]."""
    g3 = g[:, None, :]
    pos = np.where(w[None, :, :] > 0, g3, 0).sum(2)
    neg = np.where(w[None, :, :] < 0, g3, 0).sum(2)
    return pos - neg


def code_outer_sum(xs, xe, gs, ge):
    """Weight gradient sum over b of x[b, i] g[b, j] with x and g as RR codes:
    every product of two terms is +-2^(ex + eg), an exponent add and a shift;
    the sign of a product is a compare (equal signs give +)."""
    I, J = xs.shape[2], gs.shape[2]
    out = np.zeros((I, J), dtype=I64)
    for a in range(xs.shape[0]):
        for c in range(gs.shape[0]):
            s1 = xs[a][:, :, None]
            s2 = gs[c][:, None, :]
            e = xe[a][:, :, None] + ge[c][:, None, :]
            t = np.left_shift(I64(1), e)
            live = (s1 != 0) & (s2 != 0)
            val = np.where(live, np.where(s1 == s2, t, -t), 0)
            out = out + val.sum(0)
    return out
