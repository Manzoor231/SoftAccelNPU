#!/usr/bin/env python3
"""Checks that the native C++ multiplication-free trainer (mf_train) and the
Python reference (mf2_train.py) produce identical latent weights, bit for
bit, after the same number of epochs on the same data.

  python tools/multfree/check_cpp_matches.py --bin build/bin/mf_train \
      --train build/data/digits_train.bin --test build/data/digits_test.bin --epochs 2
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import export_dataset as ed  # noqa: E402
import mf2_train as m2  # noqa: E402

# Must match rr_config and ternary_config in src/ops/mf_train.cpp.
BASE = dict(dw="rrg1", thr=512, lr_shift=4, ubits=7, leak_shift=3, optimizer=1, mom_shift=6, lion_b1=3)
CONFIGS = {
    "rr": dict(BASE, wcode="rr", drop_shift=7),
    "ternary": dict(BASE, wcode="ternary", drop_shift=0),
}
# Variants run with --set on top of a mode: (name, mode, --set pairs, Python overrides).
# rr-mean is the MNIST setting of round 6 (mean-based activation scaling).
VARIANTS = [("rr-mean", "rr", {"mean_shift": 4, "ubits": 9})]


def input_shift(x, abits=6):
    m = int(x.max())
    return max(m.bit_length() - 1 - abits + 1, 0) if m > 0 else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--hidden", default="128,128")
    ap.add_argument("--modes", default="rr,ternary,rr-mean")
    args = ap.parse_args()
    xtr, ytr, classes = ed.read(args.train)
    xte, yte, _ = ed.read(args.test)
    sizes = [xtr.shape[1]] + [int(h) for h in args.hidden.split(",")] + [classes]
    s = input_shift(xtr)
    Xtr = xtr.astype(np.int64) >> s
    Xte = xte.astype(np.int64) >> s
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        prefix = os.path.join(tmp, "dump")
        variants = {name: (mode, sets) for name, mode, sets in VARIANTS}
        for name in args.modes.split(","):
            mode, sets = variants.get(name, (name, {}))
            cmd = [args.bin, "--train", args.train, "--test", args.test, "--epochs", str(args.epochs),
                   "--seeds", "1", "--hidden", args.hidden, "--modes", mode, "--dump", prefix + "_" + name]
            for key, val in sets.items():
                cmd += ["--set", f"{key}={val}"]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            cfg = dict(CONFIGS[mode], **sets)
            Ws, Ls = m2.train(Xtr, ytr.astype(np.int64), sizes, epochs=args.epochs, seed=1, **cfg)
            raw = np.fromfile(f"{prefix}_{name}_{mode}_seed1.bin", dtype=np.int16)
            off = 0
            same = True
            for L in Ls:
                n = L.size
                got = raw[off:off + n].reshape(L.shape).astype(np.int64)
                off += n
                same = same and np.array_equal(got, L)
            same = same and off == raw.size
            c, n = m2.count_correct(Ws, Xte, yte.astype(np.int64), leak_shift=cfg["leak_shift"],
                                    mean_shift=cfg.get("mean_shift", 0))
            print(f"{name}: C++ and Python latent weights {'identical' if same else 'DIFFER'} "
                  f"after {args.epochs} epochs ({sum(L.size for L in Ls)} weights); Python test accuracy {c / n:.4f}")
            ok = ok and same
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
