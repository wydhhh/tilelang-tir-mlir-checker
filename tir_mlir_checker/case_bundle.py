"""Read and write local frozen TestCase bundles (format v1)."""
from dataclasses import asdict
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .cases import Comparison, NATIVE_FLOAT_DTYPES, TestCase, argument_array, validate_case
from .output import output_path, reset_output
from .trace_io import InputError

_ADAPTER = """from pathlib import Path
from tir_mlir_checker.case_bundle import load_frozen_cases
def make_cases(seed):
    return load_frozen_cases(Path(__file__).parent)
"""


def _validate(cases):
    if not 1 <= len(cases) <= 32:
        raise InputError("冻结包必须包含 1–32 个用例")
    total = 0
    for case in cases:
        validate_case(case, native=True)
        for array in (*map(argument_array, case.arguments), *case.expected):
            total += array.nbytes
            if not array.flags.c_contiguous or not array.dtype.isnative:
                raise InputError("冻结包需要本机字节序、C 连续的数组")
    if total > 64 * 1024 * 1024:
        raise InputError("冻结包缓冲超过 64 MiB")


def save_frozen_cases(bundle_dir, cases, *, metadata):
    """Replace the output bundle; optional policies are keyed by case name."""
    cases = list(cases)
    arrays, entries = {}, []
    source = dict(metadata)
    policies = source.pop("policies", {})

    def encode(value, key):
        array = argument_array(value)
        token = array.dtype.name
        stored = array.view(np.uint16 if token == "bfloat16" else np.uint8) if token in NATIVE_FLOAT_DTYPES else array
        arrays[key] = stored
        return {"kind": "scalar" if isinstance(value, np.generic) else "array", "dtype": token,
                "shape": list(array.shape), "storage_dtype": stored.dtype.name, "npz_key": key}

    try:
        _validate(cases)
        for i, case in enumerate(cases):
            entries.append(dict(name=case.name, policy=policies.get(case.name, "baseline"),
                                outputs=case.outputs, inouts=case.inouts, symbols=case.symbols,
                                comparison=asdict(case.comparison),
                                output_comparisons={k: asdict(v) for k, v in case.output_comparisons.items()},
                                arguments=[encode(a, f"c{i}a{j}") for j, a in enumerate(case.arguments)],
                                expected=[encode(a, f"c{i}e{j}") for j, a in enumerate(case.expected)]))
        manifest = json.dumps({**source, "schema_version": 1, "cases": entries}, ensure_ascii=False)
        root = output_path(bundle_dir)
        reset_output(root)
        np.savez(root / "cases.npz", **arrays)
        (root / "cases.json").write_text(manifest + "\n", encoding="utf-8")
        (root / "adapter.py").write_text(_ADAPTER, encoding="utf-8")
    except (ValueError, TypeError, OSError) as exc:
        raise InputError(f"无法保存冻结包：{exc}") from exc


def load_frozen_cases(bundle_dir) -> list[TestCase]:
    root = Path(bundle_dir)
    try:
        manifest = json.loads((root / "cases.json").read_text(encoding="utf-8"))
        if manifest["schema_version"] != 1:
            raise InputError("未知冻结包版本")
        with np.load(root / "cases.npz", allow_pickle=False) as packed:
            def decode(spec):
                array = packed[spec["npz_key"]]
                token = spec["dtype"]
                if token in NATIVE_FLOAT_DTYPES:
                    import ml_dtypes
                    storage = np.uint16 if token == "bfloat16" else np.uint8
                    if array.dtype != storage:
                        raise InputError("低精度数组的原始位型错误")
                    array = array.view(getattr(ml_dtypes, token))
                if list(array.shape) != spec["shape"] or array.dtype.name != token:
                    raise InputError("冻结数组的形状或类型与清单不符")
                return array[()] if spec["kind"] == "scalar" else array

            cases = [TestCase(row["name"], tuple(map(decode, row["arguments"])), tuple(row["outputs"]),
                              tuple(map(decode, row["expected"])), symbols=row["symbols"],
                              inouts=tuple(row["inouts"]), comparison=Comparison(**row["comparison"]),
                              output_comparisons={int(k): Comparison(**v) for k, v in row["output_comparisons"].items()})
                     for row in manifest["cases"]]
        _validate(cases)
        return cases
    except (ValueError, TypeError, KeyError, OSError, ImportError, BadZipFile) as exc:
        raise InputError(f"无法加载冻结包：{exc}") from exc
