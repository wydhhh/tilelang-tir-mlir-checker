from hashlib import sha256
import json
import platform
from pathlib import Path
import runpy
import shutil
import signal
import sys

import numpy as np
import pytest

from tir_mlir_checker import mlir_native as native, mcp_server
from tir_mlir_checker.mlir_native_worker import read_cases, write_cases
from tir_mlir_checker.trace_io import InputError
from tir_mlir_checker.cases import TestCase as OperatorCase, cases_fingerprint


ROOT = Path(__file__).resolve().parent
WHERE = ROOT / "fixtures/official_tir/where"
ADAPTER = WHERE.with_name("where_case.py")


def test_non_riscv_and_missing_tool_do_not_fall_back(monkeypatch, tmp_path):
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    out = tmp_path / "result"
    for mode in ("native", "hybrid"):
        result = native.check_native_trace(WHERE, out, mode=mode, case=ADAPTER, timeout=1)
        assert result["exit_code"] == 4 and result["ir_check"] is None and not out.exists()
        result = native.run_native_pipeline(ADAPTER, out, mode=mode, timeout=1)
        assert result["exit_code"] == 4 and result["ir_check"] is None and not out.exists()
    monkeypatch.setattr(platform, "machine", lambda: "riscv64")
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    result = native.check_native_trace(WHERE, out, mode="native", case=ADAPTER, timeout=1,
                                       mlir_opt=str(tmp_path / "missing"))
    assert result["exit_code"] == 4 and "找不到 mlir-opt" in result["diagnostics"][0]
    result = native.run_native_pipeline(ADAPTER, out, mode="native", timeout=1,
                                        mlir_opt=str(tmp_path / "missing"))
    assert result["exit_code"] == 4 and "找不到 mlir-opt" in result["diagnostics"][0]


def test_manifest_hash_required_before_execution(tmp_path):
    trace = tmp_path / "trace"
    shutil.copytree(WHERE, trace)
    path = trace / "03_mlir_linalg.mlir"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(InputError, match="sha256"):
        native.execute_mlir(trace, ADAPTER, tmp_path / "out")


@pytest.mark.parametrize("failure", [signal.SIGSEGV, signal.SIGILL, signal.SIGABRT, "timeout"])
def test_isolation_reports_signal_or_timeout(monkeypatch, tmp_path, failure):
    popen = native.subprocess.Popen
    setup = "import resource; resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); "
    code = ("import time; time.sleep(15)" if failure == "timeout" else
            f"import os; os.kill(os.getpid(), {failure.value})")
    monkeypatch.setattr(native.subprocess, "Popen",
                        lambda cmd, **kw: popen([sys.executable, "-c", setup + code], **kw))
    r = native._isolated(tmp_path / "worker", {}, timeout=1)
    assert r["exit_code"] == 3 and not r["executed"]
    if failure == "timeout":
        assert r["failure_kind"] == "timeout"
    else:
        assert r["signal"] == failure.name and r["failure_kind"] == "signal"
    assert Path(r["artifacts"]["worker_log"]).is_file()


def test_frozen_case_bundle_preserves_bits_and_disallows_changed_data(tmp_path):
    x = np.array([0x80000000, 0x7FC12345], dtype=np.uint32).view(np.float32)
    out = np.ones(2, dtype=np.float32)
    y = np.array([2, 4], dtype=np.int32)
    case = OperatorCase("two_outputs", (x, out, y), (1, 2), (x.copy(), y.copy()), inouts=(2,))
    path = tmp_path / "cases"
    fingerprint = write_cases(path, [case])
    restored, = read_cases(path, fingerprint)
    assert restored.arguments[0].tobytes() == x.tobytes()
    assert restored.arguments[1].tobytes() == bytes(out.nbytes)
    assert restored.arguments[2].tobytes() == y.tobytes()
    metadata = path / "cases.json"
    metadata.write_text(metadata.read_text().replace("two_outputs", "changed"))
    with pytest.raises(InputError, match="指纹不一致"):
        read_cases(path, fingerprint)


def test_attribution_tracks_boundary_and_binding():
    passed, mismatch = native.native_status(0), native.native_status(1)
    assert "03→04" in native._aggregate({"03_native": passed, "04_native": mismatch})["attribution"]
    assert "03_native 已" in native._aggregate({"03_native": mismatch, "04_native": passed})["attribution"]
    assert "完整编译产物" in native._aggregate(
        {"03_native": passed, "04_native": passed, "final_native": mismatch})["attribution"]
    a = dict(passed, cases_fingerprint="A")
    b = dict(mismatch, cases_fingerprint="B")
    assert native._aggregate({"03_native": a, "04_native": b})["failure_kind"] == "case_binding"


@pytest.mark.parametrize(("mode", "code", "replay"), [("native", 1, False), ("hybrid", 0, False),
                                                       ("hybrid", 1, True)])
def test_hybrid_dispatches_replay_only_for_numeric_mismatch(monkeypatch, tmp_path, mode, code, replay):
    import tir_mlir_checker
    from tir_mlir_checker import cli

    expected = native.MLIR_STAGES[0]
    bundle = tmp_path / "inputs"
    value = np.array([1], dtype=np.float32)
    cases = [OperatorCase(name, (value, value.copy()), (1,), (value.copy(),)) for name in ("ok", "bad")]
    selected = cases_fingerprint([cases[1]])
    data = {**native.native_status(code), "case_bundle": str(bundle), "cases_fingerprint": write_cases(bundle, cases),
            "case_preparation": {"case_fingerprints": {c.name: cases_fingerprint([c]) for c in cases}},
            "stages": {"03_native": {**native.native_status(code), "stage": expected, "source_sha256": "s1",
                                     "tests": [{"case": "ok", "match": True}, {"case": "bad", "match": False}]}}}
    checked = {**native.native_status(4 if replay else 0), "ir": [{"id": expected, "sha256": "s1"}],
               "dynamic": {"cases_fingerprint": selected if replay else None},
               "tir_verification": {"status": "passed"}}

    def check(trace, *, dynamic, case, **kwargs):
        assert trace == WHERE and dynamic is replay
        if replay:
            used = runpy.run_path(case)["make_cases"](0)
            assert [item.name for item in used] == ["bad"]
            assert cases_fingerprint(used) == selected
        else:
            assert case is None
        return checked

    monkeypatch.setattr(tir_mlir_checker, "check", check)
    monkeypatch.setattr(cli, "_response", lambda result: result.copy())
    result = native._finish_request(data, WHERE, tmp_path, mode=mode, timeout=120, options={})
    assert result["exit_code"] == code  # Diagnostic replay cannot erase a native counterexample.
    assert result["native_execution"]["exit_code"] == code
    assert result["official_verification"]["tir_verification"]["status"] == "passed"
    assert result["ir_check"].get("native_replay_binding") == ("matched" if replay else None)
    assert result["ir_check"].get("native_replay_cases") == (["bad"] if replay else None)


def test_mcp_native_and_hybrid_parameter_contract(monkeypatch, tmp_path):
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setenv("TIR_MLIR_DEFAULT_OUT_ROOT", str(tmp_path))
    args = {"trace_dir": str(WHERE), "execution_mode": "native"}
    for variant, code in ((args, 2), ({**args, "case": str(ADAPTER)}, 4),
                          ({**args, "case": str(ADAPTER), "execution_mode": "hybrid"}, 4),
                          ({**args, "dynamic": True}, 2)):
        result = mcp_server._call({"name": "check_trace", "arguments": variant})
        assert result["isError"] is (code in (2, 3))
        assert result["structuredContent"]["exit_code"] == code
    for mode in ("native", "hybrid"):
        result = mcp_server._call({"name": "run_operator", "arguments": {
            "adapter": str(ADAPTER), "execution_mode": mode, "static_only": True}})
        assert result["isError"] and result["structuredContent"]["exit_code"] == 2


def test_real_stage_elf_and_scalar_storage_abi(tmp_path):
    if platform.system() != "Linux" or platform.machine() != "riscv64":
        assert native.execute_mlir(WHERE, ADAPTER, tmp_path / "out")["exit_code"] == 4
        return
    # One kernel covers the advertised element ABI, including signless i8
    # carrying uint8 bits and bf16 storage. This does not use an interpreter.
    tokens = ("f32", "f64", "f16", "bf16", "i8", "i8", "i16", "i32", "i64", "i1")
    dtypes = ("float32", "float64", "float16", "bfloat16", "int8", "uint8", "int16", "int32", "int64", "bool")
    argtypes = [f"memref<2x{t}>" for t in tokens] * 2
    args = ", ".join(f"%a{i}: {t}" for i, t in enumerate(argtypes))
    n = len(tokens)
    body = "\n".join(f"    %v{i} = memref.load %a{i}[%i] : {t}\n"
                     f"    memref.store %v{i}, %a{n+i}[%i] : {t}" for i, t in enumerate(argtypes[:n]))
    mlir = (f"module {{\n  func.func @copy_abi({args}) {{\n"
            "    %c0 = arith.constant 0 : index\n    %c1 = arith.constant 1 : index\n"
            "    %c2 = arith.constant 2 : index\n    scf.for %i = %c0 to %c2 step %c1 {\n"
            f"{body}\n    }}\n    return\n  }}\n}}\n")
    trace = tmp_path / "trace"
    shutil.copytree(WHERE, trace)
    manifest_path = trace / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for record in manifest["stages"][3:]:
        raw = mlir.encode()
        (trace / record["file"]).write_bytes(raw)
        record.update(sha256=sha256(raw).hexdigest(), bytes=len(raw), lines=len(raw.splitlines()))
    manifest_path.write_text(json.dumps(manifest))
    adapter = tmp_path / "abi.py"
    adapter.write_text("import numpy as np\nimport ml_dtypes\nfrom tir_mlir_checker.cases import TestCase\n"
                       "def make_cases(seed):\n"
                       f"    names = {dtypes!r}\n"
                       "    x = tuple(np.array([0, 1], dtype=d) for d in names)\n"
                       "    x[5][1] = 255\n"
                       "    return [TestCase('types', x + tuple(map(np.empty_like,x)), "
                       "tuple(range(len(x), 2*len(x))), x)]\n")
    result = native.execute_mlir(trace, adapter, tmp_path / "out")
    assert result["exit_code"] == 0, result["diagnostics"]
    for label in ("03_native", "04_native"):
        s = result["stages"][label]
        assert s["elf_verified"] and s["summary"]["bitwise_equal_elements"] == 20
        assert s["compiler_framework_imports"] == ["mlir.ir"]
        assert s["runtime_framework_imports"] == []
        assert s["compile_worker_seconds"] > 0 and s["run_worker_seconds"] > 0
        assert "canonicalize" not in str(s["commands"]) and "cse" not in str(s["commands"])
    assert result["stages"]["03_native"]["pipeline"]["structural"]
    assert not result["stages"]["04_native"]["pipeline"]["structural"]


def _abi_trace(tmp_path, mlir, *, tvm=None, tir=None):
    trace = tmp_path / "trace"
    shutil.copytree(WHERE, trace)
    manifest_path = trace / "manifest.json"
    manifest = json.loads(manifest_path.read_text())

    def write(record, raw):
        (trace / record["file"]).write_bytes(raw)
        record.update(sha256=sha256(raw).hexdigest(), bytes=len(raw), lines=len(raw.splitlines()))

    for record in manifest["stages"][3:]:
        write(record, mlir.encode())
    if tir is not None:
        from tir_mlir_checker.tvm_frontend import identity

        record = manifest["stages"][0]
        write(record, tir.script().encode())
        name = native.STAGES[0] + "_object.json"
        raw = tvm.ir.save_json(tir).encode()
        (trace / name).write_bytes(raw)
        manifest.setdefault("tir_objects", {})[native.STAGES[0]] = {
            "file": name, "sha256": sha256(raw).hexdigest(), "text_sha256": record["sha256"],
            "tvm": identity(tvm),
        }
    manifest_path.write_text(json.dumps(manifest))
    return trace


def test_mixed_scalar_and_fp8_entry_real_abi(tmp_path):
    if platform.system() != "Linux" or platform.machine() != "riscv64":
        assert native.execute_mlir(WHERE, ADAPTER, tmp_path / "out")["exit_code"] == 4
        return
    # The i32 scalar follows the buffers, matching the formal blocked snapshots.
    tokens = ("i1", "i8", "i16", "i32", "i64", "index", "f32", "f64", "f16", "bf16")
    result_tokens = tuple("i64" if t == "index" else t for t in tokens)
    dtypes = ("bool", "int8", "int16", "int32", "int64", "int64", "float32", "float64",
              "float16", "bfloat16")
    values = (True, -73, -2231, 178234, 1 << 40, 117, -2.75, 1.25, -0., -1.75)
    outputs = [f"%a{i}: memref<1x{t}>" for i,t in enumerate(result_tokens)]
    inputs = [f"%v{i}: {t}" for i,t in enumerate(tokens)]
    fp8 = ["%x: memref<4xf8E4M3FN>", "%y: memref<4xf8E4M3FN>",
           "%p: memref<4xf8E5M2>", "%q: memref<4xf8E5M2>"]
    store = "\n".join(f"    memref.store {'%idx' if t == 'index' else f'%v{i}'}, %a{i}[%i] : memref<1x{dst}>"
                      for i,(t,dst) in enumerate(zip(tokens,result_tokens)))
    mlir = ("module {\n  func.func @mixed(" + ", ".join(outputs + fp8 + inputs[:3] + inputs[4:] + [inputs[3]]) +
            ") {\n    %i = arith.constant 0 : index\n    %j = arith.constant 1 : index\n"
            "    %n = arith.constant 4 : index\n    %idx = arith.index_cast %v5 : index to i64\n"
            + store + """
    scf.for %k = %i to %n step %j {
      %u = memref.load %x[%k] : memref<4xf8E4M3FN>
      memref.store %u, %y[%k] : memref<4xf8E4M3FN>
      %w = memref.load %p[%k] : memref<4xf8E5M2>
      memref.store %w, %q[%k] : memref<4xf8E5M2>
    }
    return
  }
}
""")
    trace = _abi_trace(tmp_path, mlir)
    adapter = tmp_path / "mixed_case.py"
    adapter.write_text(f"""
import numpy as np
import ml_dtypes
from tir_mlir_checker.cases import TestCase

def make_cases(seed):
    values = tuple(np.dtype(t).type(v) for t,v in zip({dtypes!r}, {values!r}))
    x = np.array([0x00, 0x80, 0x7F, 0x30], dtype=np.uint8).view(ml_dtypes.float8_e4m3fn)
    p = np.array([0x00, 0x80, 0x7C, 0x3A], dtype=np.uint8).view(ml_dtypes.float8_e5m2)
    expected = tuple(np.array([v]) for v in values) + (x.copy(), p.copy())
    args = tuple(map(np.empty_like, expected[:10])) + (x,np.empty_like(x),p,np.empty_like(p))
    args += values[:3] + values[4:] + (values[3],)
    return [TestCase('mixed', args, tuple(range(10)) + (11,13), expected)]
""")
    result = native.execute_mlir(trace, adapter, tmp_path / "out")
    assert result["exit_code"] == 0, result["diagnostics"]
    assert all(s["summary"]["bitwise_equal_elements"] == 18 for s in result["stages"].values())


def test_dynamic_entry_real_abi_rebinds_lengths_and_rejects_conflict(tmp_path):
    if platform.system() != "Linux" or platform.machine() != "riscv64":
        assert native.execute_mlir(WHERE, ADAPTER, tmp_path / "out")["exit_code"] == 4
        return
    from tilelang import tvm
    from tvm.script import tir as T

    tir = tvm.script.from_source("""
@T.prim_func
def dynamic_copy(a: T.handle, b: T.handle, n: T.int32):
    T.func_attr({"global_symbol": "dynamic_copy"})
    X = T.match_buffer(a, (n,), "float32")
    Y = T.match_buffer(b, (n,), "float32")
    for i in range(n):
        Y[i] = X[i]
""", extra_vars={"T": T})
    trace = _abi_trace(tmp_path, """
module {
  func.func @dynamic_copy(%a: memref<?xf32>, %b: memref<?xf32>, %n: i32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %len = arith.index_cast %n : i32 to index
    scf.for %i = %c0 to %len step %c1 {
      %v = memref.load %a[%i] : memref<?xf32>
      memref.store %v, %b[%i] : memref<?xf32>
    }
    return
  }
}
""", tvm=tvm, tir=tir)
    template = """
import numpy as np
from tir_mlir_checker.cases import TestCase

def make_cases(seed):
    for n in (3, 7):
        a = np.arange(n, dtype=np.float32)
        b = np.empty(n, dtype=np.float32)
        yield TestCase(f'length{{n}}', (a, b, {scalar}), (1,), (a.copy(),))
"""
    for tag, scalar, code, diagnostic in (
        ("good", "np.int32(n)", 0, ""),
        ("shape", "np.int32(n + 1)", 2, "00 TIR 约束"),
        ("scalar", "np.int64(n)", 2, "要求 int32 NumPy 标量"),
    ):
        adapter = tmp_path / f"{tag}_case.py"
        adapter.write_text(template.format(scalar=scalar))
        result = native.execute_mlir(trace, adapter, tmp_path / tag)
        assert result["exit_code"] == code, result["diagnostics"]
        for stage in result["stages"].values():
            if code == 0:
                assert stage["summary"]["matched_cases"] == 2
                assert stage["summary"]["bitwise_equal_elements"] == 10
                assert set(stage["compiler_framework_imports"]) == {"tvm", "mlir.ir"}
                assert stage["runtime_framework_imports"] == []
            else:
                assert not stage["executed"]
                assert diagnostic in " ".join(stage["diagnostics"])


def test_paired_dynamic_signature_rejects_conflicting_contracts():
    from collections import namedtuple
    from tir_mlir_checker.execution import Unsupported
    from tir_mlir_checker.mlir_native_worker import _same_signature

    param = namedtuple("MemRef", "shape dtype mlir_type")
    sig = namedtuple("Signature", "name params")
    f32 = np.dtype("f4")
    a = sig("f", (param((None, 4), f32, "memref<?x4xf32>"),))
    b = sig("f", (param((3, 4), f32, "memref<3x4xf32>"),))
    _same_signature(a, b)
    c = sig("f", (param((3, 5), f32, "memref<3x5xf32>"),))
    with pytest.raises(Unsupported, match="静态尺寸"):
        _same_signature(a, c)


def test_dynamic_abi_locates_editable_tilelang_build_from_source(monkeypatch, tmp_path):
    from importlib.machinery import ModuleSpec
    from tir_mlir_checker import mlir_native_worker as worker

    repo = tmp_path / "source"
    package = repo / "tilelang"
    spec = ModuleSpec("tilelang", None, origin=str(package / "__init__.py"), is_package=True)
    spec.submodule_search_locations = [str(tmp_path / "site-packages/tilelang"), str(package)]
    monkeypatch.setattr(worker.importlib.util, "find_spec", lambda name: spec)
    assert worker._tilelang_paths() == (
        repo / "3rdparty/tvm/python", (repo / "build/lib", repo / "build/tvm"))


def test_native_abi_descriptor_order_and_raw_low_precision_bits():
    import ctypes
    from tir_mlir_checker.native_abi import HostLibrary, MemRefParam, ScalarParam, Signature, native_dtype

    sig = Signature("demo", (MemRefParam((None, 3), "i8", "memref<?x3xi8>"),
                             ScalarParam("f16", "f16"),
                             MemRefParam((2,), "f8E4M3FN", "memref<2xf8E4M3FN>"),
                             ScalarParam("i32", "i32")))
    sig = Signature.from_record(json.loads(json.dumps(sig.record())))
    assert sig.host_entry == "tir_mlir_native_scalar_bridge"
    assert sig.llvm_types() == ["ptr", "ptr", *["i64"] * 5, "half",
                                "ptr", "ptr", *["i64"] * 3, "i32"]
    host = object.__new__(HostLibrary)  # Exercise the descriptor without loading host code.
    host.signature = sig
    a = np.array([[0, 255, 3], [4, 5, 6]], dtype=np.uint8)
    x = np.array([0x80, 0x7f], dtype=np.uint8).view(native_dtype("f8E4M3FN"))
    descriptor = host._prepare_args(a, np.float16(-0.), x, np.int32(-3))
    assert descriptor[:7] == [a.ctypes.data, a.ctypes.data, 0, 2, 3, 3, 1]
    assert isinstance(descriptor[7], ctypes.c_int16) and descriptor[7].value == -32768
    assert descriptor[8:13] == [x.ctypes.data, x.ctypes.data, 0, 2, 1]
    assert isinstance(descriptor[13], ctypes.c_int32) and descriptor[13].value == -3


def test_runtime_rejects_changed_elf_before_loading(monkeypatch, tmp_path):
    import struct
    from tir_mlir_checker import mlir_native_worker as worker

    header = b"\x7fELF\x02\x01\x01" + bytes(9) + struct.pack("<HHI", 3, 243, 1)
    binary = tmp_path / "stage.so"
    image = header + bytes(64 - len(header))
    binary.write_bytes(image + b"tampered")
    request = {"stage": native.MLIR_STAGES[0], "source_sha256": "stage",
               "cases_fingerprint": "input", "library": str(binary)}
    request["verified_abi"] = {**request, "binary_sha256": sha256(image).hexdigest()}
    monkeypatch.setattr(worker, "_verify_host", lambda: None)
    monkeypatch.setattr(worker, "HostLibrary", lambda *a: pytest.fail("unverified ELF was loaded"))
    with pytest.raises(InputError, match="文件头或编译指纹"):
        worker.run_stage(request)


def test_isolation_timeout_kills_descendant_process_group(monkeypatch, tmp_path):
    import fcntl
    import time

    popen = native.subprocess.Popen
    lock = tmp_path / "descendant.lock"
    ready = tmp_path / "descendant.ready"
    child = ("import fcntl, pathlib, time; "
             f"f = open({str(lock)!r}, 'w'); fcntl.flock(f, fcntl.LOCK_EX); "
             f"pathlib.Path({str(ready)!r}).touch(); time.sleep(60)")
    parent = ("import subprocess, sys, time; "
              f"subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(60)")
    monkeypatch.setattr(native.subprocess, "Popen",
                        lambda cmd, **kw: popen([sys.executable, "-c", parent], **kw))
    result = native._isolated(tmp_path / "worker", {}, timeout=2)
    assert result["exit_code"] == 3 and result["failure_kind"] == "timeout"
    assert ready.exists(), "child did not start before timeout"
    with lock.open("r") as handle:
        until = time.monotonic() + 1
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= until:
                    pytest.fail("timed-out process group left a live descendant")
                time.sleep(.02)
