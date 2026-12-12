#!/usr/bin/env python3
"""Model, not a benchmark: busiest-thread load over mean load when block columns
are split across T threads, for a regular (Ramanujan) mask vs a random mask of
the same density, with an even split or greedy longest-first partitioning.
Usage: python tools/balance_model.py"""
import random
def sim(nb, d, T, trials=2000, seed=1):
    rnd = random.Random(seed)
    p = d / nb
    res = {}
    for name in ("regular", "random-even", "random-LPT"):
        tot = 0.0
        for _ in range(trials):
            cost = [d]*nb if name == "regular" else [sum(rnd.random() < p for _ in range(nb)) for _ in range(nb)]
            mean = sum(cost)/T
            if name == "random-LPT":
                loads=[0]*T
                for c in sorted(cost, reverse=True):
                    i=loads.index(min(loads)); loads[i]+=c
            else:
                per=-(-nb//T); loads=[sum(cost[i:i+per]) for i in range(0,nb,per)]
            tot += max(loads)/mean
            if name=="regular": break
        res[name]= tot/(1 if name=="regular" else trials)
    return res
for nb,d in [(64,16),(64,8),(32,4)]:
    for T in (4,12):
        r=sim(nb,d,T,trials=400)
        print(f"nb={nb} d={d} T={T}: " + ", ".join(f"{k} {v:.3f}" for k,v in r.items()))
