#!/usr/bin/env python3
"""Writes datasets in the SANPUDS1 format read by mf_train and
softaccelnpu::mf::load_dataset: 8 bytes "SANPUDS1", uint32 n, d, classes
(little endian), n * d feature bytes, n label bytes.

  python tools/multfree/export_dataset.py --out build/data
      digits (scikit-learn, bundled, no download): the same 70/30 split as
      run_compare.py (random_state 0, stratified) -> digits_train.bin,
      digits_test.bin
  python tools/multfree/export_dataset.py --out build/data --upscale 4
      digits upscaled by pixel replication to 32 x 32 (1024 features), for
      speed tests with wider layers -> digits32_train.bin, digits32_test.bin
  python tools/multfree/export_dataset.py --out build/data --mnist mnist.npz
      MNIST from a local mnist.npz (keys x_train, y_train, x_test, y_test)
      -> mnist_train.bin, mnist_test.bin
  add --val N to any of these to also write a validation split for tuning:
      the last N training examples -> <name>val_test.bin, the rest ->
      <name>val_train.bin. Tune on these, never on the test files.
"""
import argparse
import os
import struct

import numpy as np


def write(path, x, y, classes):
    x = np.asarray(x, dtype=np.uint8).reshape(len(y), -1)
    y = np.asarray(y, dtype=np.uint8)
    with open(path, "wb") as f:
        f.write(b"SANPUDS1")
        f.write(struct.pack("<III", x.shape[0], x.shape[1], classes))
        f.write(x.tobytes())
        f.write(y.tobytes())
    print(f"wrote {path}: {x.shape[0]} x {x.shape[1]}, {classes} classes")


def read(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"SANPUDS1"
        n, d, c = struct.unpack("<III", f.read(12))
        x = np.frombuffer(f.read(n * d), dtype=np.uint8).reshape(n, d)
        y = np.frombuffer(f.read(n), dtype=np.uint8)
    return x, y, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mnist", help="path to a local mnist.npz")
    ap.add_argument("--upscale", type=int, default=1, help="replicate each digits pixel f x f times")
    ap.add_argument("--val", type=int, default=0, help="also write a validation split of the last N training examples")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    def write_all(name, Xtr, ytr, Xte, yte):
        write(os.path.join(args.out, f"{name}_train.bin"), Xtr, ytr, 10)
        write(os.path.join(args.out, f"{name}_test.bin"), Xte, yte, 10)
        if args.val:
            Xtr, ytr = np.asarray(Xtr), np.asarray(ytr)
            if not 0 < args.val < len(ytr):
                raise SystemExit("--val must be between 1 and the training set size minus 1")
            cut = len(ytr) - args.val
            write(os.path.join(args.out, f"{name}val_train.bin"), Xtr[:cut], ytr[:cut], 10)
            write(os.path.join(args.out, f"{name}val_test.bin"), Xtr[cut:], ytr[cut:], 10)

    if args.mnist:
        m = np.load(args.mnist)
        write_all("mnist", m["x_train"], m["y_train"], m["x_test"], m["y_test"])
        return
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    X, y = load_digits(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X.astype(np.int64), y, test_size=0.3, random_state=0, stratify=y)
    f = args.upscale
    name = "digits" if f == 1 else f"digits{8 * f}"
    if f > 1:
        up = np.ones((f, f), dtype=np.int64)
        Xtr = np.stack([np.kron(img.reshape(8, 8), up).ravel() for img in Xtr])
        Xte = np.stack([np.kron(img.reshape(8, 8), up).ravel() for img in Xte])
    write_all(name, Xtr, ytr, Xte, yte)


if __name__ == "__main__":
    main()
