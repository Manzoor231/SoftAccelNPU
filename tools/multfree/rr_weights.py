"""Rogers-Ramanujan gap weights (RR weights): ternary weights in which no two
neighbouring inputs inside a group of 4 are both nonzero.

Multiplication-free: integer adds, subtracts, shifts, compares and selects
only. check_no_multiply.py enforces this.

Facts used here (each is checked in test_rr_weights.py):

1. A group of 4 ternary weights with no two adjacent nonzeros is exactly the
   non-adjacent form (NAF) of one integer u in [-10, 10]:
   u = w0 + 2 w1 + 4 w2 + 8 w3, and NAF is unique, so the map is a bijection.
   There are 21 such groups, against 81 unconstrained ternary groups.
2. Sign symmetry (NAF(-u) = -NAF(u)) leaves 11 magnitudes 0..10. A group is
   stored as a 4-bit magnitude and a sign bit: 5 bits per 4 weights, 1.25
   bits per weight. The magnitude indexes a 16-entry table (only 11 are
   used), which fits one AVX2 vpshufb lookup.
3. At most 2 of the 4 weights are nonzero, so a table entry is a signed sum
   of at most 2 activations. With activations in [-63, 63] every entry fits
   in int8, which lets the C++ kernel use byte tables.
4. Strings of length n over {-1, 0, 1} with no two adjacent nonzeros number
   a(n) = (2^(n+2) - (-1)^n) / 3 (a(n) = a(n-1) + 2 a(n-2)). Their growth
   rate is exactly 2, so the constraint has a capacity of exactly 1 bit per
   weight. Since such a string is the NAF of the integer sum(w_i 2^i), 31 of
   them fit in one int32 (a(31) < 2^32), and they are unpacked from it with
   x ^ 3x style bit tricks: about 1.03 bits per weight for storage.
"""

import numpy as np

I64 = np.int64

# Position subsets of {0, 1, 2, 3} with no two adjacent elements, smallest
# first (ties in the projection go to the earliest, i.e. fewest nonzeros).
SUBSETS = [(), (0,), (1,), (2,), (3,), (0, 2), (0, 3), (1, 3)]


def naf_digits(u, n):
    """NAF digits (low first) of each integer in u, n digits, as a list of
    arrays in {-1, 0, 1}. Shift-and-add form of x ^ 3x: xh = x >> 1,
    x3 = x + xh, c = xh ^ x3, positive digits = x3 & c, negative = xh & c."""
    x = np.asarray(u, dtype=I64)
    xh = x >> 1
    x3 = x + xh
    c = xh ^ x3
    pos = x3 & c
    neg = xh & c
    out = []
    for i in range(n):
        p = (pos >> i) & 1
        q = (neg >> i) & 1
        out.append(p - q)
    return out


def group_value(w4):
    """u = w0 + 2 w1 + 4 w2 + 8 w3 for groups of 4 weights (last axis 4)."""
    return w4[..., 0] + (w4[..., 1] << 1) + (w4[..., 2] << 2) + (w4[..., 3] << 3)


def is_rr(w, axis=0):
    """True if no two adjacent nonzeros inside any group of 4 along axis."""
    w = np.moveaxis(np.asarray(w, dtype=I64), axis, 0)
    n = w.shape[0]
    ok = True
    for g in range(0, n, 4):
        for i in range(g, min(g + 3, n - 1)):
            ok = ok and not bool(((w[i] != 0) & (w[i + 1] != 0)).any())
    return ok


def project_rr(latent, thr):
    """Best RR weights for integer latent weights of shape (I, J): along each
    column the nonzero positions differ by at least 2 (the Rogers-Ramanujan
    condition on the whole column, which also holds inside every group of 4
    and makes the column storable as NAF integers).

    Position i has gain max(|L| - thr, 0) and sign sign(L). The best set of
    positions is a maximum-weight independent set on a path, found by
    dynamic programming with adds and compares:
        take[i] = skip[i-1] + gain[i]
        skip[i] = max(take[i-1], skip[i-1])
    Ties go to skipping, so a position with zero gain is never kept and the
    result is a subset of the plain ternary pattern."""
    L = np.asarray(latent, dtype=I64)
    I, J = L.shape
    a = np.abs(L) - thr
    c = np.where(a > 0, a, 0)
    take = np.zeros(J, dtype=I64)
    skip = np.zeros(J, dtype=I64)
    from_take = []  # for skip[i]: was take[i-1] strictly better than skip[i-1]
    for i in range(I):
        ft = take > skip
        new_take = skip + c[i]
        skip = np.where(ft, take, skip)
        take = new_take
        from_take.append(ft)
    keep = np.zeros((I, J), dtype=bool)
    state = take > skip  # True: position I-1 kept
    for i in range(I - 1, -1, -1):
        keep[i] = state
        # kept at i means i-1 was skipped; skipped at i means follow from_take
        state = np.where(state, False, from_take[i])
    sign = np.where(L > 0, 1, -1)
    return np.where(keep, sign, 0)


def project_rr_group(latent, thr):
    """Like project_rr, but the condition holds only inside groups of 4 along
    I (neighbours across a group boundary may both be nonzero). Each group
    tries the 8 subsets of {0, 1, 2, 3} with no two neighbours."""
    L = np.asarray(latent, dtype=I64)
    I, J = L.shape
    pad = (-I) & 3
    if pad:
        L = np.concatenate([L, np.zeros((pad, J), dtype=I64)], 0)
    a = np.abs(L) - thr
    c = np.where(a > 0, a, 0).reshape(-1, 4, J)
    gains = []
    for sub in SUBSETS:
        g = np.zeros(c[:, 0].shape, dtype=I64)
        for p in sub:
            g = g + c[:, p]
        gains.append(g)
    best = np.argmax(np.stack(gains), axis=0)  # first maximum on ties
    keep = np.zeros(c.shape, dtype=bool)
    for si, sub in enumerate(SUBSETS):
        for p in sub:
            keep[:, p] = keep[:, p] | (best == si)
    sign = np.where(L.reshape(-1, 4, J) > 0, 1, -1)
    w = np.where(keep, sign, 0).reshape(-1, J)
    return w[:I]


def is_rr_column(w):
    """True if no two adjacent nonzeros anywhere along axis 0."""
    w = np.asarray(w, dtype=I64)
    return not bool(((w[1:] != 0) & (w[:-1] != 0)).any())


def project_ternary(latent, thr):
    L = np.asarray(latent, dtype=I64)
    return np.where(L > thr, 1, np.where(L < -thr, -1, 0)).astype(I64)


def count_rr_strings(n):
    """a(n) by the recurrence a(n) = a(n-1) + 2 a(n-2), a(0) = 1, a(1) = 3."""
    a, b = 1, 3
    if n == 0:
        return 1
    for _ in range(n - 1):
        a, b = b, b + a + a
    return b


def pack_naf31(w):
    """Pack RR strings (no two adjacent nonzeros along axis 0, any length) 31
    weights per int32 word: word = sum of w_i 2^i over the 31 positions.
    Returns an int64 array of words, shape (ceil(I / 31), J)."""
    w = np.asarray(w, dtype=I64)
    I, J = w.shape
    words = []
    for s in range(0, I, 31):
        v = np.zeros(J, dtype=I64)
        for i in range(s, min(s + 31, I)):
            v = v + (w[i] << (i - s))
        words.append(v)
    return np.stack(words)


def unpack_naf31(words, I):
    rows = []
    for t in range(words.shape[0]):
        d = naf_digits(words[t], 31)
        rows.extend(d[:min(31, I - len(rows))])
    return np.stack(rows)
