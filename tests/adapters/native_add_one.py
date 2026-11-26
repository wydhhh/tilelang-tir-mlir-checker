"""Minimal fixed-shape TileLang adapter for SG2044 native smoke testing."""
import numpy as np

from tir_mlir_checker.cases import TestCase

compile_options = {"target": "riscv", "out_idx": [1]}


def make_kernel():
    import tilelang.language as T

    @T.prim_func
    def add_one(x: T.Tensor((16,), "float32"), out: T.Tensor((16,), "float32")):
        with T.Kernel(1, threads=1):
            for i in T.serial(16):
                out[i] = x[i] + T.float32(1)

    return add_one


def make_cases(seed):
    rng = np.random.default_rng(seed)
    for name, x in (
        ("signed_range", np.arange(-8, 8, dtype=np.float32)),
        ("seeded", rng.integers(-2048, 2048, size=16).astype(np.float32) / np.float32(8)),
    ):
        yield TestCase(name, (x, np.empty_like(x)), (1,), (x + np.float32(1),))
