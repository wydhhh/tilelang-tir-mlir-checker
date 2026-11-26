"""Standalone ranked MemRef / scalar ABI for the isolated RV64 loader.

Argument order and bit representations follow TileLang 57c548cc, RISC-V
wrapper.py. The checker accepts only the verified Phase 5.5 entry subset.
"""
from __future__ import annotations

import ctypes
from dataclasses import asdict, dataclass
from pathlib import Path
import re


SCALAR_LLVM = {"i1": "i1", "i8": "i8", "i16": "i16", "i32": "i32", "i64": "i64",
               "index": "i64", "f32": "float", "f64": "double", "f16": "half", "bf16": "bfloat"}
MEMREF_TOKEN = re.compile(r"f16|bf16|f32|f64|f8E4M3FN|f8E5M2|i1|u?i(?:8|16|32|64)")
HALF = {"f16", "bf16"}
FP8 = {"f8E4M3FN", "f8E5M2"}
BRIDGE = "tir_mlir_native_scalar_bridge"

_CTYPES = {"i1": ctypes.c_bool, "i8": ctypes.c_int8, "i16": ctypes.c_int16,
           "i32": ctypes.c_int32, "i64": ctypes.c_int64, "index": ctypes.c_int64,
           "f32": ctypes.c_float, "f64": ctypes.c_double, "f16": ctypes.c_int16,
           "bf16": ctypes.c_int16}


def native_dtype(name):
    from .execution import Unsupported, dtype

    if name in ("f8E5M2", "float8_e5m2"):
        import numpy as np
        try:
            import ml_dtypes
        except ImportError as exc:
            raise Unsupported("E5M2 真机 ABI 需要 ml_dtypes") from exc
        return np.dtype(ml_dtypes.float8_e5m2)
    if re.fullmatch(r"ui(?:8|16|32|64)", name):
        name = "uint" + name[2:]
    return dtype(name)


@dataclass(frozen=True)
class MemRefParam:
    shape: tuple[int | None, ...]
    dtype_token: str
    mlir_type: str

    @property
    def rank(self):
        return len(self.shape)

    @property
    def dtype(self):
        return native_dtype(self.dtype_token)


@dataclass(frozen=True)
class ScalarParam:
    dtype_token: str
    mlir_type: str

    @property
    def dtype(self):
        return native_dtype(self.dtype_token)

    @property
    def ctype(self):
        return _CTYPES[self.dtype_token]


@dataclass(frozen=True)
class Signature:
    name: str
    params: tuple[MemRefParam | ScalarParam, ...]

    def record(self):
        return asdict(self)

    @classmethod
    def from_record(cls, raw):
        # Only used on the compile worker's checked ABI, never on user input.
        params = []
        for p in raw["params"]:
            token, text = p["dtype_token"], p["mlir_type"]
            if "shape" in p and MEMREF_TOKEN.fullmatch(token):
                params.append(MemRefParam(tuple(p["shape"]), token, text))
            elif "shape" not in p and token in SCALAR_LLVM:
                params.append(ScalarParam(token, text))
            else:
                raise ValueError(f"Invalid compiled ABI parameter: {text}")
        return cls(raw["name"], tuple(params))

    @property
    def host_entry(self):
        return BRIDGE if any(isinstance(p, ScalarParam) and p.dtype_token in HALF
                             for p in self.params) else self.name

    def llvm_types(self):
        return [t for p in self.params for t in
                (["ptr", "ptr", *(["i64"] * (1 + 2 * p.rank))] if isinstance(p, MemRefParam)
                 else [SCALAR_LLVM[p.dtype_token]])]


def dtype_compatible(actual, expected):
    return actual == expected or (expected.kind == "i" and actual.kind == "u"
                                  and actual.itemsize == expected.itemsize)


class HostLibrary:
    """Loads and calls the verified ELF. Instantiate only in the run worker."""

    def __init__(self, library, signature):
        self.path = Path(library)
        self.signature = signature
        self.function_name = signature.host_entry
        self._cdll = ctypes.CDLL(str(self.path))
        self._entry = getattr(self._cdll, self.function_name)
        self._entry.argtypes = [
            t for p in signature.params for t in
            ([ctypes.c_void_p, ctypes.c_void_p, *([ctypes.c_int64] * (1 + 2 * p.rank))]
             if isinstance(p, MemRefParam) else [p.ctype])
        ]
        self._entry.restype = None

    def _prepare_args(self, *args):
        import numpy as np

        if len(args) != len(self.signature.params):
            raise ValueError("参数数目与已核验的真机 ABI 不一致")
        flat = []
        for p, value in zip(self.signature.params, args):
            if isinstance(p, ScalarParam):
                if not isinstance(value, np.generic) or value.dtype != p.dtype:
                    raise TypeError(f"Expected {p.dtype} NumPy scalar for {p.mlir_type}")
                # ctypes has no f16/bf16 scalar type; the LLVM bridge restores the bits.
                scalar = value.view(np.int16) if p.dtype_token in HALF else value
                flat.append(p.ctype(scalar.item()))
                continue
            if not isinstance(value, np.ndarray) or not dtype_compatible(value.dtype, p.dtype):
                raise TypeError(f"Expected {p.dtype} NumPy array for {p.mlir_type}")
            if (not value.flags.c_contiguous or not value.flags.aligned or value.ndim != p.rank
                    or any(s is not None and s != v for s, v in zip(p.shape, value.shape))):
                raise ValueError(f"Expected a contiguous rank-{p.rank} array for {p.mlir_type}")
            if p.dtype_token in FP8:
                value = value.view(np.uint8)
            ptr = value.ctypes.data
            flat.extend((ptr, ptr, 0, *value.shape, *(s // value.itemsize for s in value.strides)))
        return flat

    def __call__(self, *args):
        self._entry(*self._prepare_args(*args))
