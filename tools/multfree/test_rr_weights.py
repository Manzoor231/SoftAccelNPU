#!/usr/bin/env python3
"""Checks the facts rr_weights.py relies on, by brute force where possible.
This test file may multiply (it is not part of the multiplication-free
code)."""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rr_weights as rw  # noqa: E402


def no_adjacent(t):
    return all(not (t[i] and t[i + 1]) for i in range(len(t) - 1))


def main():
    # 1. groups of 4: RR groups <-> NAF of u in [-10, 10]
    groups = [g for g in itertools.product((-1, 0, 1), repeat=4)]
    rr = [g for g in groups if no_adjacent(g)]
    assert len(groups) == 81 and len(rr) == 21, len(rr)
    vals = sorted(sum(d * (1 << i) for i, d in enumerate(g)) for g in rr)
    assert vals == list(range(-10, 11)), vals
    for g in rr:
        u = sum(d * (1 << i) for i, d in enumerate(g))
        d = [int(x[0]) for x in rw.naf_digits(np.array([u]), 4)]
        assert tuple(d) == g, (g, d)
    mags = {abs(sum(d * (1 << i) for i, d in enumerate(g))) for g in rr}
    assert len(mags) == 11 and max(sum(1 for d in g if d) for g in rr) == 2

    # 2. counting and capacity
    for n in range(0, 11):
        brute = sum(1 for t in itertools.product((-1, 0, 1), repeat=n) if no_adjacent(t))
        assert rw.count_rr_strings(n) == brute, n
        assert brute == ((1 << (n + 2)) - (-1) ** n) // 3
    assert rw.count_rr_strings(31) < (1 << 32) < rw.count_rr_strings(32)

    rng = np.random.default_rng(0)
    # 3. whole-column projection is optimal and valid
    for trial in range(300):
        I = int(rng.integers(1, 11))
        J = 3
        L = rng.integers(-2000, 2000, size=(I, J))
        thr = int(rng.integers(0, 800))
        w = rw.project_rr(L, thr)
        assert rw.is_rr_column(w)
        tern = rw.project_ternary(L, thr)
        assert np.all((w == 0) | (w == tern)), "must be a subset of the ternary pattern"
        gain = np.maximum(np.abs(L) - thr, 0)
        for j in range(J):
            best = 0
            for mask in range(1 << I):
                if mask & (mask >> 1):
                    continue
                best = max(best, sum(int(gain[i, j]) for i in range(I) if mask >> i & 1))
            got = int(sum(int(gain[i, j]) for i in range(I) if w[i, j] != 0))
            assert got == best, (trial, j, got, best)

    # 4. group projection is optimal per group and valid
    for trial in range(200):
        I = int(rng.integers(1, 13))
        L = rng.integers(-2000, 2000, size=(I, 2))
        thr = int(rng.integers(0, 800))
        w = rw.project_rr_group(L, thr)
        assert rw.is_rr(w)
        gain = np.maximum(np.abs(L) - thr, 0)
        for j in range(2):
            for g0 in range(0, I, 4):
                n = min(4, I - g0)
                best = 0
                for mask in range(1 << n):
                    if mask & (mask >> 1):
                        continue
                    best = max(best, sum(int(gain[g0 + i, j]) for i in range(n) if mask >> i & 1))
                got = sum(int(gain[g0 + i, j]) for i in range(n) if w[g0 + i, j] != 0)
                assert got == best

    # 5. 31 weights per int32 word, exact round trip
    for trial in range(50):
        I = int(rng.integers(1, 100))
        L = rng.integers(-3000, 3000, size=(I, 7))
        w = rw.project_rr(L, 300)
        words = rw.pack_naf31(w)
        assert words.min() >= -(1 << 31) and words.max() < (1 << 31)
        back = rw.unpack_naf31(words, I)
        assert np.array_equal(back, w), trial
    print("rr_weights tests passed: 21 groups = NAF(-10..10), a(n) matches brute force, "
          "DP projection optimal, 31 weights per int32 round-trip")


if __name__ == "__main__":
    main()
