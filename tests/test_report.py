"""Structural and numerical evidence stay separate in the saved report."""
import json
from pathlib import Path
import zipfile

from tir_mlir_checker import check, mlir_native
from tir_mlir_checker.native import native_status
from tir_mlir_checker.trace_io import load_trace


TRACE = Path(__file__).parent / "fixtures/official_tir/where"


def test_report_preserves_native_and_official_results(tmp_path, monkeypatch):
    def execute(trace, case, out, **options):
        out.mkdir(parents=True)
        (out / "stage03.stderr.log").write_text("test diagnostic")
        return mlir_native._aggregate({"03_native": native_status(1), "04_native": native_status(0)})

    monkeypatch.setattr(mlir_native, "execute_mlir", execute)
    result = check(TRACE, case=TRACE.with_name("where_case.py"), out_dir=tmp_path / "result")
    assert result["exit_code"] == 1
    assert "ir_check" not in result and "dynamic" not in result
    report = Path(result["artifacts"]["report"]).read_text()
    assert "`03_native` | mismatch" in report and "`04_native` | ok" in report
    assert "MLIR Python parse / verify | not_requested" in report
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(result["artifacts"]["evidence"]) as archive:
        saved = json.loads(archive.read("result.json"))
        assert saved["native_execution"]["exit_code"] == 1
        assert archive.read("native/mlir-native/stage03.stderr.log") == b"test diagnostic"
        archive.extractall(unpacked)
    assert load_trace(unpacked / "trace").text == load_trace(TRACE).text
