"""Version 1 of the portable, data-only frozen case format."""
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations, islice
import json
from math import prod
from pathlib import Path
import zipfile

import numpy as np

from .cases import Comparison, NATIVE_FLOAT_DTYPES, TestCase, argument_array, validate_case
from .dtypes import Unsupported
from .trace_io import InputError

_LIMIT = 64 * 1024 * 1024
_JSON_LIMIT = 2 * 1024 * 1024
_ARCHIVE_LIMIT = _LIMIT + 8 * 1024 * 1024
_ADAPTER = """from pathlib import Path
from tir_mlir_checker.case_bundle import load_frozen_cases
def make_cases(seed):
    return load_frozen_cases(Path(__file__).parent)
"""


def _require(condition, message):
    if not condition:
        raise InputError(message)


def _metadata(raw):
    _require(isinstance(raw, dict) and type(raw.get("seed")) is int, "冻结包需要整数 seed")
    names = ("generator", "mutakernel_commit", "operator")
    _require(all(isinstance(raw.get(k), str) and raw[k] for k in names), "冻结包来源字段缺失")
    return {k: raw[k] for k in (*names, "seed")}


def _verify_case(case):
    validate_case(case, native=True)
    _require(isinstance(case.symbols, dict) and all(isinstance(k, str) for k in case.symbols),
             "动态符号表无效")
    for policy in (case.comparison, *case.output_comparisons.values()):
        _policy(asdict(policy))
    for array in (*map(argument_array, case.arguments), *case.expected):
        _require(array.ndim <= 32 and all(n <= 1_000_000 for n in array.shape)
                 and array.dtype.itemsize <= 8, "冻结数组尺寸或元素宽度超限")
        _require(array.flags.c_contiguous and array.flags.aligned and array.dtype.isnative,
                 "冻结包只支持连续、对齐且采用本机字节序的数组")
    _require(not any(np.shares_memory(a, b) for a, b in combinations(
        (a for a in case.arguments if isinstance(a, np.ndarray)), 2)),
        "冻结包不能表达参数间的存储别名")


def _policy(raw):
    _require(isinstance(raw, dict) and set(raw) == set(asdict(Comparison())), "比较策略字段错误")
    _require(all(type(raw[k]) is bool for k in ("equal_nan", "signed_zero_equal"))
             and all(type(raw[k]) in (int, float) for k in ("rtol", "atol")), "比较策略类型错误")
    return Comparison(**raw)


def _digest(stream):
    # Support Python 3.10 (hashlib.file_digest was added in 3.11).
    result = sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(chunk)
    return result.hexdigest()


def save_frozen_cases(bundle_dir, cases, *, metadata):
    """Write a new directory. metadata may include policies keyed by case name."""
    root = Path(bundle_dir)
    source = _metadata(metadata)
    cases = list(islice(cases, 33))
    _require(1 <= len(cases) <= 32, "冻结包必须包含 1–32 个用例")
    policies = metadata.get("policies", {})
    _require(isinstance(policies, dict), "policies 必须按用例名索引")
    entries, arrays, names = [], {}, set()
    total = 0

    def encode(value, key):
        nonlocal total
        array = argument_array(value)
        total += array.nbytes
        _require(total <= _LIMIT, "冻结包缓冲超过 64 MiB")
        token = array.dtype.name
        if token in NATIVE_FLOAT_DTYPES:
            stored = array.view(np.uint16 if token == "bfloat16" else np.uint8)
        else:
            stored = array
        arrays[key] = stored
        return {"kind": "scalar" if isinstance(value, np.generic) else "array",
                "dtype": token, "shape": list(array.shape), "storage_dtype": stored.dtype.name,
                "npz_key": key}

    try:
        for i, case in enumerate(cases):
            _verify_case(case)
            _require(case.name not in names, "冻结用例名称重复")
            names.add(case.name)
            policy = policies.get(case.name, "baseline")
            _require(isinstance(policy, str) and policy, "冻结用例策略必须为非空字符串")
            entries.append({"name": case.name, "policy": policy, "outputs": case.outputs,
                            "inouts": case.inouts, "symbols": case.symbols,
                            "comparison": asdict(case.comparison),
                            "output_comparisons": {k: asdict(v) for k, v in case.output_comparisons.items()},
                            "arguments": [encode(a, f"c{i}a{j}") for j, a in enumerate(case.arguments)],
                            "expected": [encode(a, f"c{i}e{j}") for j, a in enumerate(case.expected)]})
        # Check serializability before creating the directory.
        manifest = {"schema_version": 1, **source, "cases": entries}
        _require(len(json.dumps(manifest, allow_nan=False).encode()) + 100 <= _JSON_LIMIT,
                 "冻结包清单过大")
        root.mkdir()
        np.savez(root / "cases.npz", **arrays)
        with (root / "cases.npz").open("rb") as stream:
            manifest["npz_sha256"] = _digest(stream)
        (root / "cases.json").write_text(json.dumps(manifest, ensure_ascii=False, allow_nan=False) + "\n",
                                        encoding="utf-8")
        (root / "adapter.py").write_text(_ADAPTER, encoding="utf-8")
    except (Unsupported, OSError, TypeError, ValueError, OverflowError) as exc:
        if isinstance(exc, InputError):
            raise
        raise InputError(f"无法保存冻结包：{exc}") from exc


def _dtype(token):
    if token in NATIVE_FLOAT_DTYPES:
        import ml_dtypes
        return np.dtype(getattr(ml_dtypes, token))
    dtype = np.dtype(token)
    _require(dtype.name == token and dtype.kind in "biuf" and dtype.itemsize <= 8,
             f"不支持的冻结数据类型：{token}")
    return dtype


def _read_cases(stream, rows):
    _require(isinstance(rows, list) and 1 <= len(rows) <= 32, "冻结包必须包含 1–32 个用例")
    used, names = set(), set()
    total = 0
    with zipfile.ZipFile(stream) as archive, np.load(stream, allow_pickle=False) as packed:
        infos = archive.infolist()
        _require(len({info.filename for info in infos}) == len(infos)
                 and sum(info.file_size for info in infos) <= _ARCHIVE_LIMIT, "NPZ 重复条目或超限")

        def decode(spec, *, scalar_allowed):
            nonlocal total
            kind, key, shape = spec["kind"], spec["npz_key"], spec["shape"]
            _require(kind == "array" or (scalar_allowed and kind == "scalar" and shape == []),
                     "冻结参数 kind 或标量形状错误")
            _require(isinstance(key, str) and key not in used and key in packed.files,
                     "NPZ 键重复或缺失")
            _require(isinstance(shape, list) and len(shape) <= 32
                     and all(type(n) is int and 0 <= n <= 1_000_000 for n in shape)
                     and prod(shape) <= 1_000_000, "冻结数组形状超限或非法")
            token = spec["dtype"]
            dtype = _dtype(token)
            storage = np.dtype("uint16" if token == "bfloat16" else "uint8") if token in NATIVE_FLOAT_DTYPES else dtype
            nbytes = prod(shape) * storage.itemsize
            total += nbytes
            _require(total <= _LIMIT and storage.name == spec["storage_dtype"], "冻结存储类型或大小不符")
            # Check the uncompressed NPY header before NumPy allocates or reads the array.
            with archive.open(key + ".npy") as item:
                version = np.lib.format.read_magic(item)
                readers = {(1, 0): np.lib.format.read_array_header_1_0,
                           (2, 0): np.lib.format.read_array_header_2_0}
                _require(version in readers, "不支持的 NPY 头版本")
                dims, fortran, actual_dtype = readers[version](item)
                _require(tuple(shape) == dims and not fortran and actual_dtype == storage
                         and archive.getinfo(key + ".npy").file_size == item.tell() + nbytes,
                         "NPY 头与清单不符或数组不连续")
            used.add(key)
            array = packed[key].view(dtype)
            return array[()] if kind == "scalar" else array

        cases = []
        for row in rows:
            _require(isinstance(row["policy"], str) and row["policy"], "冻结用例策略无效")
            _require(isinstance(row["output_comparisons"], dict)
                     and all(str(int(k)) == k for k in row["output_comparisons"]), "输出比较策略索引无效")
            case = TestCase(row["name"], tuple(decode(a, scalar_allowed=True) for a in row["arguments"]),
                            tuple(row["outputs"]), tuple(decode(a, scalar_allowed=False) for a in row["expected"]),
                            symbols=row["symbols"], inouts=tuple(row["inouts"]),
                            comparison=_policy(row["comparison"]),
                            output_comparisons={int(k): _policy(v) for k, v in row["output_comparisons"].items()})
            _verify_case(case)
            _require(case.name not in names, "冻结用例名称重复")
            names.add(case.name)
            cases.append(case)
        _require({key + ".npy" for key in used} == {info.filename for info in infos}, "NPZ 含未声明条目")
        return cases


def load_frozen_cases(bundle_dir) -> list[TestCase]:
    """Verify the NPZ digest before reading any payload and validate every case."""
    root = Path(bundle_dir)
    try:
        with (root / "cases.json").open("rb") as stream:
            raw = stream.read(_JSON_LIMIT + 1)
        _require(len(raw) <= _JSON_LIMIT, "冻结包清单过大")
        manifest = json.loads(raw)
        _require(type(manifest["schema_version"]) is int and manifest["schema_version"] == 1, "未知冻结包版本")
        _metadata(manifest)
        with (root / "cases.npz").open("rb") as stream:
            stream.seek(0, 2)
            _require(stream.tell() <= _ARCHIVE_LIMIT, "NPZ 文件超限")
            stream.seek(0)
            _require(_digest(stream) == manifest["npz_sha256"], "冻结包 NPZ SHA-256 不一致")
            stream.seek(0)
            return _read_cases(stream, manifest["cases"])
    except (ImportError, OSError, TypeError, ValueError, AttributeError, KeyError, OverflowError,
            EOFError, zipfile.BadZipFile) as exc:
        if isinstance(exc, InputError):
            raise
        raise InputError(f"无法加载冻结包：{exc}") from exc
