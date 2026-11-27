"""Execute the RV64 library produced by the captured TileLang compilation."""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
import platform
import re
import struct
import time
import traceback


def native_status(code, reason=None):
    return {
        "backend": "riscv64_native",
        "exit_code": code,
        "tool_status": {0: "ok", 1: "mismatch", 2: "input_error",
                        3: "tool_error", 4: "unsupported"}[code],
        "semantic_conclusion": {0: "native_samples_passed", 1: "native_counterexample"}.get(
            code, "not_established"),
        "executed": code in (0, 1),
        "summary": None,
        "diagnostics": [reason] if reason else [],
        "artifacts": {},
    }


def _rv64_elf(image):
    # ELF64, little endian, version 1, ET_DYN, EM_RISCV (243).
    return (len(image) >= 64 and image[:7] == b"\x7fELF\x02\x01\x01"
            and struct.unpack_from("<HHI", image, 16) == (3, 243, 1))


def load_cases(make_cases, seed, *, native_scalars=False):
    from .cases import argument_array, validate_case
    from .dtypes import Unsupported
    from .trace_io import InputError
    if not callable(make_cases):
        raise InputError("真机模式要求适配文件定义 make_cases(seed)")

    cases = list(itertools.islice(make_cases(seed), 33))
    if not 1 <= len(cases) <= 32:
        raise InputError("真机模式每次要求 1–32 个测试用例")
    names = set()
    size = 0
    for case in cases:
        try:
            validate_case(case, native=native_scalars)
        except Unsupported as exc:
            raise InputError(str(exc)) from exc
        if case.name in names:
            raise InputError("用例名称重复")
        if any(not a.dtype.isnative or not a.flags.aligned for a in map(argument_array, case.arguments)):
            raise InputError(f"{case.name}：真机输入要求原生字节序及对齐")
        names.add(case.name)
        size += sum(a.nbytes for a in (*case.arguments, *case.expected))
        if size > 64 * 1024 * 1024:
            raise Unsupported("真机模式的整批用例缓冲区超过 64 MiB")
    return cases


def _compare_cases(host, make_cases, seed, output):
    from .dtypes import Unsupported

    params = host.signature.params
    dense = r"memref<(?:(?:[1-9][0-9]*)x)*(?:i(?:1|8|16|32|64)|ui(?:8|16|32|64)|f16|bf16|f32|f64)>"
    if not params or any(not re.fullmatch(dense, p.mlir_type) for p in params):
        raise Unsupported("完整编译产物真机入口只支持静态、连续、默认地址空间的 memref 参数")
    cases = load_cases(make_cases, seed)
    if any(case.symbols for case in cases):
        raise Unsupported("完整编译产物真机入口暂不支持动态形状符号")
    return compare_cases(host, cases, seed, output)


def compare_cases(host, cases, seed, output, *, track_call=None):
    from .cases import cases_fingerprint, compare
    from .trace_io import InputError
    import numpy as np

    for case in cases:
        # Use the compiler's own ABI argument checks before any kernel call.
        try:
            host._prepare_args(*case.arguments)
        except (ValueError, TypeError) as exc:
            raise InputError(f"{case.name}：{exc}") from exc

    fingerprint = cases_fingerprint(cases)
    tests, arrays = [], {}
    elapsed = {}
    for number, case in enumerate(cases):
        bool_outputs = {pos for pos in case.outputs if pos not in case.inouts
                        and case.arguments[pos].dtype.kind == "b"}

        call_seconds = 0

        def invoke(bool_byte):
            nonlocal call_seconds
            args = tuple(a.copy(order="C") if isinstance(a, np.ndarray) else a for a in case.arguments)
            for pos in case.outputs:
                if pos not in case.inouts:
                    args[pos].reshape(-1).view(np.uint8).fill(bool_byte if pos in bool_outputs else 0xA5)
            if track_call:
                track_call(case.name, bool_byte)
            start = time.perf_counter()
            host(*args)
            call_seconds += time.perf_counter() - start
            if track_call:
                track_call(None, None)
            return args

        args = invoke(0)
        alternate = invoke(1) if bool_outputs else None
        elapsed[case.name] = round(call_seconds * 1000, 6)
        for pos, expected in zip(case.outputs, case.expected):
            actual = args[pos]
            policy = case.output_comparisons.get(pos, case.comparison)
            key = f"case{number}_arg{pos}"
            if pos in bool_outputs and alternate is not None and actual.shape == expected.shape and actual.dtype == expected.dtype:
                # Preserve observations from both invocations. Report a failing
                # byte wherever either invocation disagrees with the reference.
                other = alternate[pos]
                if other.shape == expected.shape and other.dtype == expected.dtype:
                    arrays[key + "_probe00"] = actual
                    arrays[key + "_probe01"] = other
                    equal = (actual.view(np.uint8) == expected.view(np.uint8)
                             if pos in bool_outputs and policy.mode == "bitwise" else actual == expected)
                    actual = actual.copy()
                    np.copyto(actual, other, where=equal)
                else:
                    actual = other
            stats = compare(actual, expected, policy)
            arrays[key + "_actual"] = actual
            arrays[key + "_expected"] = expected
            tests.append({"case": case.name, "output": pos, "array_key": key, **stats})
    # Store bytes rather than dtype-dependent NumPy descriptors (e.g. bf16).
    packed = {key: arr.reshape(-1).view(np.uint8) for key, arr in arrays.items()}
    for test in tests:
        arr = arrays[test["array_key"] + "_actual"]
        test["shape"], test["dtype"] = list(arr.shape), arr.dtype.name
    temp = output.with_suffix(".npz.tmp")
    with temp.open("wb") as file:
        np.savez(file, **packed)
    temp.replace(output)

    failed = [item for item in tests if not item["match"]]
    failed_cases = {t["case"] for t in failed}
    result = native_status(1 if failed else 0)
    result.update(seed=seed, cases_fingerprint=fingerprint, tests=tests,
                  call_ms=elapsed, execution_ms=round(sum(elapsed.values()), 6),
                  output_only_initial_byte={"bool": ["0x00", "0x01"], "other": "0xa5"},
                  summary={"cases": len(cases), "matched_cases": len(cases) - len(failed_cases),
                           "elements": sum(t["elements"] for t in tests),
                           "bitwise_equal_elements": sum(t["bitwise_equal_elements"] for t in tests),
                           "unequal_elements": sum(t["unequal_elements"] for t in tests)})
    if failed:
        first = failed[0]
        result["diagnostics"] = [f"真机输出与参考不符：{first['case']}，参数 {first['output']}，"
                                 f"{first.get('first_difference', {}).get('index', first.get('reason', '未知差异'))}"]
    return result


def run_compiled(compiled, make_cases, seed, out, run_id, *, compile_seconds=None):
    """Use this process's already loaded library; never rebuild or use QEMU."""
    from .dtypes import Unsupported
    from .trace_io import InputError

    binary = {}
    try:
        if platform.system() != "Linux" or platform.machine() != "riscv64":
            raise Unsupported("真机模式要求 riscv64 Linux")
        host = getattr(getattr(compiled, "adapter", None), "_host_library", None)
        if host is None:
            raise Unsupported("编译未提供已加载的 TileLang RISC-V 主机共享库")
        image = Path(host.path).read_bytes()
        if not _rv64_elf(image):
            raise Unsupported("编译产物不是 RV64 ELF 共享库")
        (out / "native.so").write_bytes(image)
        binary = {"filename": "native.so", "sha256": hashlib.sha256(image).hexdigest(),
                  "entry": host.function_name, "format": "ELF64 RISC-V ET_DYN"}
        result = _compare_cases(host, make_cases, seed, out / "native-outputs.npz")
    except InputError as exc:
        result = native_status(2, str(exc))
    except Unsupported as exc:
        result = native_status(4, str(exc))
    except Exception as exc:
        traceback.print_exc()
        result = native_status(3, f"{type(exc).__name__}: {exc}")
    result.update(run_id=run_id, compile_seconds=compile_seconds,
                  host={"machine": platform.machine(), "system": platform.system(),
                        "release": platform.release()}, binary=binary,
                  scope="仅验证当前用例的最终机器码输出；不验证各 IR 阶段、写覆盖或任意输入。")
    temp = out / "native.json.tmp"
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(out / "native.json")


def run_native_operator(adapter, out, *, timeout, **options):
    """Capture and check only the final binary for direct Python callers."""
    from . import _inspect
    from .capture import export_trace
    from .mlir_native import _finish_request

    trace = out / "trace"
    capture = export_trace(adapter, trace, timeout=timeout, native_seed=options.get("seed", 0))
    if capture["exit_code"] != 0:
        return capture
    native = capture["native_execution"]
    checked = _inspect(trace, timeout=timeout, **{key: value for key, value in options.items() if key != "seed"})
    checked["capture"] = {key: value for key, value in capture.items() if key != "native_execution"}
    return _finish_request(native, checked, out)
