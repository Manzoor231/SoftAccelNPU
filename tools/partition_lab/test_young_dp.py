#!/usr/bin/env python3
"""Checks young_dp against brute force over every partition that fits."""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from young_masks import young_dp  # noqa: E402


def brute(E, budget):
    R, C = E.shape
    best, arg = -1.0, None
    for lam in itertools.product(range(C + 1), repeat=R):
        if any(lam[i] < lam[i + 1] for i in range(R - 1)) or sum(lam) > budget:
            continue
        v = sum(E[i, :lam[i]].sum() for i in range(R))
        if v > best:
            best, arg = v, lam
    return best


def main():
    rng = np.random.default_rng(0)
    checks = 0
    for R, C in [(1, 1), (3, 4), (4, 4), (5, 3), (4, 6)]:
        for budget in range(0, R * C + 1):
            E = rng.random((R, C)) ** 3
            lam = young_dp(E, budget)
            assert all(lam[i] >= lam[i + 1] for i in range(R - 1)), lam
            assert sum(lam) <= budget, (lam, budget)
            got = sum(E[i, :lam[i]].sum() for i in range(R))
            assert abs(got - brute(E, budget)) < 1e-9, (R, C, budget, lam)
            checks += 1
    print(f"young_dp matches brute force on {checks} cases")


if __name__ == "__main__":
    main()
