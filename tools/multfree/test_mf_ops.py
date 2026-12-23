#!/usr/bin/env python3
"""Checks mf_ops against ordinary arithmetic (this test file may multiply)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mf_ops as mf  # noqa: E402


def naf(n):
    """Non-adjacent form digits of n >= 0, least significant first."""
    d = []
    while n:
        if n & 1:
            z = 2 - (n % 4)
            n -= z
        else:
            z = 0
        d.append(z)
        n //= 2
    return d


def main():
    rng = np.random.default_rng(0)
    v = rng.integers(-5000, 5000, size=4000)
    assert (mf.msb(np.array([1, 2, 3, 4, 1023, 1024])) == [0, 1, 1, 2, 9, 10]).all()
    for k in (1, 2, 3):
        s, e = mf.rr_encode(v, k)
        approx = mf.rr_decode(s, e)
        # gap condition: exponents of consecutive nonzero terms differ by >= 2
        for t in range(k - 1):
            both = (s[t] != 0) & (s[t + 1] != 0)
            assert ((e[t] - e[t + 1])[both] >= 2).all(), "gap condition"
        # with enough terms the code is exact and equals the NAF
        if k == 3:
            for n in rng.integers(1, 5000, size=300):
                digits = naf(int(n))
                if sum(1 for z in digits if z) <= 3:
                    ss, ee = mf.rr_encode(np.array([n]), 3)
                    assert mf.rr_decode(ss, ee)[0] == n
        rel = np.abs(approx - v)[v != 0] / np.abs(v[v != 0])
        print(f"k={k}: max relative error {rel.max():.3f}, mean {rel.mean():.4f}")
    # ternary products
    x = rng.integers(-100, 100, size=(5, 7))
    w = rng.integers(-1, 2, size=(7, 3))
    assert (mf.ternary_matmul(x, w) == x @ w).all()
    g = rng.integers(-100, 100, size=(5, 3))
    assert (mf.ternary_matmul_t(g, w) == g @ w.T).all()
    # code outer sum equals the true product of the decoded codes
    xv = rng.integers(-200, 200, size=(6, 4))
    gv = rng.integers(-200, 200, size=(6, 5))
    xs, xe = mf.rr_encode(xv, 2)
    gs, ge = mf.rr_encode(gv, 2)
    want = mf.rr_decode(xs, xe).T @ mf.rr_decode(gs, ge)
    assert (mf.code_outer_sum(xs, xe, gs, ge) == want).all()
    s = mf.xorshift32(np.array([1, 2, 3], dtype=np.uint32))
    assert len(set(s.tolist())) == 3
    print("mf_ops tests passed")


if __name__ == "__main__":
    main()
