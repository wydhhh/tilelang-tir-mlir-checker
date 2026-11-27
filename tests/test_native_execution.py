import json
import platform
import shutil
import struct
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from tir_mlir_checker import capture, native
from tir_mlir_checker.cases import TestCase as OperatorCase
from tir_mlir_checker.trace_io import InputError


def rv64_header(machine=243):
    header = bytearray(64)
    header[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<HHI", header, 16, 3, machine, 1)
    return header


def test_rejects_foreign_or_incomplete_binary():
    assert native._rv64_elf(rv64_header())
    assert not native._rv64_elf(rv64_header(183))  # AArch64
    assert not native._rv64_elf(rv64_header()[:20])


class HostStub:
    signature = SimpleNamespace(params=[SimpleNamespace(mlir_type="memref<2xi32>")] * 2)
    function_name = "sum_into"

    def __init__(self, path):
        self.path = path
        self.calls = 0

    def _prepare_args(self, *args):
        if len(args) != 2 or any(a.shape != (2,) for a in args):
            raise ValueError("wrong memref shape")

    def __call__(self, x, y):
        self.calls += 1
        y[:] += x
        x[:] = 0


def inputs():
    return np.array([3, 4], dtype=np.int32), np.array([10, 20], dtype=np.int32)


@pytest.mark.parametrize(("reference", "code"), [([13, 24], 0), ([13, 23], 1)])
def test_inout_reference_and_evidence(tmp_path, monkeypatch, reference, code):
    monkeypatch.setattr(platform, "machine", lambda: "riscv64")
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    library = tmp_path / "compiler.so"
    library.write_bytes(rv64_header())
    host = HostStub(library)
    compiled = SimpleNamespace(adapter=SimpleNamespace(_host_library=host))
    args = inputs()
    expected = np.array(reference, dtype=np.int32)

    def make_cases(seed):
        assert seed == 22
        yield OperatorCase("accumulate", args, (1,), (expected,), inouts=(1,))

    native.run_compiled(compiled, make_cases, 22, tmp_path, "test-run-id")
    result = json.loads((tmp_path / "native.json").read_text())
    assert result["run_id"] == "test-run-id" and result["exit_code"] == code
    assert result["summary"]["matched_cases"] == 1 - code and host.calls == 1
    assert result["binary"]["entry"] == "sum_into"
    assert (tmp_path / "native.so").read_bytes() == library.read_bytes()
    with np.load(tmp_path / "native-outputs.npz") as output:
        np.testing.assert_array_equal(output["case0_arg1_actual"].view(np.int32), [13, 24])
        np.testing.assert_array_equal(output["case0_arg1_expected"].view(np.int32), expected)
    np.testing.assert_array_equal(args[0], [3, 4])
    np.testing.assert_array_equal(args[1], [10, 20])
    if code:
        assert result["tests"][0]["first_difference"]["index"] == [1]


def test_invalid_shape_refused_before_any_case_runs(tmp_path):
    host = HostStub(None)
    ok = OperatorCase("ok", inputs(), (1,), (inputs()[1],))
    bad = OperatorCase("bad", (inputs()[0][:1], inputs()[1]), (1,), (inputs()[1],))
    with pytest.raises(InputError, match="wrong memref shape"):
        native._compare_cases(host, lambda seed: [ok, bad], 0, tmp_path / "output.npz")
    assert host.calls == 0


def test_native_crash_preserves_valid_export(tmp_path, monkeypatch):
    adapter = tmp_path / "adapter.py"
    adapter.touch()
    out = tmp_path / "trace"
    monkeypatch.setattr(capture, "load_trace", lambda out: SimpleNamespace(stages=[]))

    def start(command, **kwargs):
        request = json.loads(Path(command[-1]).read_text())
        assert request["native_seed"] == 5
        Path(request["response"]).write_text(json.dumps({
            "exit_code": 0, "tool_status": "ok", "run_id": "run-id", "diagnostics": [],
        }))
        return SimpleNamespace(returncode=-11, wait=lambda timeout: -11)

    monkeypatch.setattr(capture.subprocess, "Popen", start)
    result = capture.export_trace(adapter, out, native_seed=5)
    assert result["exit_code"] == 0
    failed = result["native_execution"]
    assert failed["exit_code"] == 3 and not failed["executed"] and "-11" in failed["diagnostics"][0]
    assert failed["signal"] == "SIGSEGV" and failed["failure_kind"] == "signal"
    with zipfile.ZipFile(result["artifacts"]["capture_evidence"]) as archive:
        assert json.loads(archive.read("native.json"))["run_id"] == result["run_id"]


def test_cli_native_result_does_not_claim_official_verification(tmp_path, monkeypatch, capsys):
    from tir_mlir_checker.cli import main
    from tir_mlir_checker import mlir_native

    fixture = Path(__file__).resolve().parent / "fixtures/official_tir/where"
    out = tmp_path / "test"
    adapter = tmp_path / "adapter.py"
    adapter.touch()

    def stub_export(adapter, trace, *, timeout, native_seed):
        assert trace == out / "trace" and native_seed == 11
        shutil.copytree(fixture, trace)
        return {"exit_code": 0, "artifacts": {"trace": str(trace)},
                "native_execution": native.native_status(0)}

    monkeypatch.setattr(capture, "export_trace", stub_export)
    monkeypatch.setattr(mlir_native, "_environment", lambda **options: ({}, None))
    monkeypatch.setattr(mlir_native, "execute_mlir", lambda *a, **kw:
                        mlir_native._aggregate({"03_native": native.native_status(0),
                                                "04_native": native.native_status(0)}))
    code = main(["run", "--adapter", str(adapter), "--out", str(out),
                 "--seed", "11", "--tir-backend", "tvm", "--mlir-backend", "official",
                 "--ir-python", str(tmp_path / "missing-python"),
                 "--mlir-opt", str(tmp_path / "missing-mlir-opt")])
    data = json.loads(capsys.readouterr().out)
    assert code == data["exit_code"] == 4
    assert data["native_execution"]["stages"]["final_native"]["exit_code"] == 0
    assert "ir_check" not in data
    assert data["tir_verification"]["status"] != "passed"
    assert data["mlir_python_verification"]["status"] != "passed"
    assert data["mlir_verification"]["status"] != "passed"


@pytest.mark.skipif(platform.system() != "Linux" or platform.machine() != "riscv64",
                    reason="requires a native riscv64 Linux host")
def test_sg2044_native_add_one(tmp_path):
    import hashlib

    pytest.importorskip("tilelang")
    adapter = Path(__file__).resolve().parent / "adapters/native_add_one.py"
    result = native.run_native_operator(adapter, tmp_path / "run", timeout=180,
                                        tir_backend="tvm", mlir_backend="official")
    assert result["exit_code"] == 0, result
    execution = result["native_execution"]
    assert execution["executed"] and execution["host"]["machine"] == "riscv64"
    assert execution["summary"] == {"cases": 2, "matched_cases": 2, "elements": 32,
                                     "bitwise_equal_elements": 32, "unequal_elements": 0}
    binary = Path(result["artifacts"]["native_library"]).read_bytes()
    assert native._rv64_elf(binary)
    assert hashlib.sha256(binary).hexdigest() == execution["binary"]["sha256"]
    assert execution["run_id"] == result["capture"]["run_id"]
    assert "ir_check" not in result
    assert result["official_verification"]["tir_verification"]["status"] == "passed"
    assert result["official_verification"]["mlir_python_verification"]["status"] == "passed"


@pytest.mark.parametrize("writes,expected_code", [(False, 1), (True, 0)])
def test_bool_double_sentinel_detects_unwritten_false(tmp_path, writes, expected_code):
    class BoolHost:
        def _prepare_args(self, output):
            pass

        def __call__(self, output):
            if writes:
                output[:] = False

    output = np.zeros(2, dtype=np.bool_)
    case = OperatorCase("false", (output,), (0,), (output.copy(),))
    result = native.compare_cases(BoolHost(), [case], 0, tmp_path / "out.npz")
    assert result["exit_code"] == expected_code
    if not writes:
        assert result["tests"][0]["first_difference"]["index"] == [0]
        assert result["tests"][0]["first_difference"]["actual"]["value"] == "True"
