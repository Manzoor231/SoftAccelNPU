#!/usr/bin/env python3
"""Fails if the multiplication-free files contain a multiply, divide, power,
modulo, matrix product, or a call to a numpy function that multiplies."""
import ast
import os
import sys

FILES = ["mf_ops.py", "multfree_train.py", "rr_weights.py", "mf2_train.py"]
BANNED_OPS = (ast.Mult, ast.MatMult, ast.Div, ast.FloorDiv, ast.Pow, ast.Mod)
BANNED_CALLS = {"multiply", "dot", "matmul", "einsum", "prod", "divide", "true_divide", "floor_divide",
                "power", "outer", "inner", "tensordot", "kron", "cumprod", "mean", "average", "std", "var",
                "exp", "log", "sqrt", "tanh"}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    bad = []
    for name in FILES:
        tree = ast.parse(open(os.path.join(here, name), encoding="utf-8").read(), name)
        for node in ast.walk(tree):
            op = getattr(node, "op", None)
            if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(op, BANNED_OPS):
                bad.append(f"{name}:{node.lineno}: {type(op).__name__}")
            if isinstance(node, ast.Call):
                f = node.func
                fname = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
                if fname in BANNED_CALLS:
                    bad.append(f"{name}:{node.lineno}: call {fname}")
    if bad:
        print("multiplication found:\n  " + "\n  ".join(bad))
        return 1
    print(f"no multiply, divide, power or matrix product in {', '.join(FILES)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
