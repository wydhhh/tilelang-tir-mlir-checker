import json
from pathlib import Path

import numpy as np
import pytest

from tir_mlir_checker.cli import main
from tir_mlir_checker import diagnose as diagnostic
from tir_mlir_checker.case_bundle import load_frozen_cases
from tir_mlir_checker.cases import TestCase as Case
from tir_mlir_checker.mlir_native_worker import write_cases
from tir_mlir_checker.trace_io import InputError, STAGES


WHERE = Path(__file__).parent / "fixtures/official_tir/where"


def test_where_slice_crosses_buffer_and_region():
    text = (WHERE / "03_mlir_linalg.mlir").read_text()
    sliced = diagnostic.backward_slice_mlir(text, 3)
    hits = {op["line"]: op for op in sliced}
    assert list(hits) == sorted(hits)
    assert hits[226]["op"] == "memref.store" and hits[226]["role"] == "output_write"
    assert hits[167]["op"] == "arith.cmpi" and "cmpi ne" in hits[167]["text"]
    assert hits[168]["op"] == "scf.if"
    assert hits[187]["role"] == "buffer_write"
    assert diagnostic.backward_slice_mlir(text, 99) == []


def test_slice_through_alias_and_select_excludes_unrelated_operations():
    text = """module {
  func.func @main(%out: memref<1xf32>, %other: memref<1xf32>, %cond: i1) {
    %ix = arith.constant 0 : index
    %alias = memref.cast %out : memref<1xf32> to memref<?xf32>
    %a = arith.constant 1.0 : f32
    %b = arith.constant 2.0 : f32
    %v = arith.select %cond, %a, %b : f32
    %dead = arith.constant 3.0 : f32
    memref.store %dead, %other[%ix] : memref<1xf32>
    memref.store %v, %alias[%ix] : memref<?xf32>
    return
  }
}"""
    ops = diagnostic.backward_slice_mlir(text, 0)
    assert {op["line"] for op in ops} == {3, 4, 5, 6, 7, 10}


def test_linalg_region_yield():
    text = """#m = affine_map<(d0) -> (d0)>
module {
  func.func @main(%x: memref<1xf32>, %out: memref<1xf32>) {
    linalg.generic {indexing_maps = [#m, #m], iterator_types = ["parallel"]}
      ins(%x : memref<1xf32>)
      outs(%out : memref<1xf32>) {
      ^bb0(%v: f32, %old: f32):
        %c = arith.constant 2.0 : f32
        %z = arith.mulf %v, %c : f32
        linalg.yield %z : f32
    }
    return
  }
}"""
    assert [op["line"] for op in diagnostic.backward_slice_mlir(text, 1)] == [4, 8, 9, 10]


def test_pass_arguments_keep_nested_managers_atomic():
    assert diagnostic.parse_passes("cse,func.func(canonicalize,cse),canonicalize{max-iterations=2}") == (
        "cse", "func.func(canonicalize,cse)", "canonicalize{max-iterations=2}")
    for bad in ("", "cse,,canonicalize", "func.func(cse", "builtin.module(cse)", "--foo"):
        with pytest.raises(InputError):
            diagnostic.parse_passes(bad)


def test_bisect_and_diff(tmp_path):
    def evaluate(n):
        return (f"  %0 = arith.cmpi {'eq' if n >= 3 else 'ne'}, %a, %b : i8\n",
                {"status": "mismatch" if n >= 3 else "match"})

    result = diagnostic.bisect_mlir_passes(("a", "b", "bad", "d", "e"), evaluate, tmp_path)
    assert result["bisect_status"] == "localized"
    assert result["culprit_pass"] == "bad" and result["culprit_pass_index"] == 3
    assert [p["prefix"] for p in result["trajectory"][:4]] == [0, 5, 2, 3]
    assert len({p["prefix"] for p in result["trajectory"]}) == 6
    assert "cmpi ne" in (tmp_path / "before_pass.mlir").read_text()
    assert "cmpi eq" in (tmp_path / "after_pass.mlir").read_text()
    assert "+  %0 = arith.cmpi eq" in (tmp_path / "pass_diff.patch").read_text()
    assert [(o["side"], o["line"], o["op"]) for o in result["changed_ops"]] == [
        ("before", 1, "arith.cmpi"), ("after", 1, "arith.cmpi")]


@pytest.mark.parametrize("states,reason", [
    (["mismatch", "mismatch"], "前缀 0"),
    (["match", "match"], "全 Pass"),
    (["match", "mismatch", "match", "match", "mismatch"], "唯一"),
    (["match", "error", "mismatch"], "无法完成"),
])
def test_bisect_rejects_unproven_transition(tmp_path, states, reason):
    r = diagnostic.bisect_mlir_passes(["p"] * (len(states) - 1),
                                     lambda n: ("", {"status": states[n]}), tmp_path)
    assert r["bisect_status"] == "inconclusive" and reason in r["reason"]
    assert r["culprit_pass"] is None and not list(tmp_path.iterdir())


def test_diagnosis_cli_freezes_only_failed_case_and_writes_reports(tmp_path, monkeypatch, capsys):
    out = tmp_path / "report"
    source = np.array([1], dtype=np.float32)
    target = np.zeros_like(source)
    cases = [Case(name, (source, target), (1,), (source,)) for name in ("other", "failed")]

    def native(trace, adapter, work, **kwargs):
        assert kwargs["deterministic"]
        work.mkdir()
        packet = work / "inputs"
        fingerprint = write_cases(packet, cases)
        (work / f"{STAGES[3]}.mlir").write_bytes((WHERE / "03_mlir_linalg.mlir").read_bytes())
        return {"exit_code": 1, "tool_status": "mismatch", "artifacts": {}, "diagnostics": [],
                "case_bundle": str(packet), "cases_fingerprint": fingerprint,
                "stages": {"03_native": {"exit_code": 1, "tests": [
                    {"case": "other", "match": True},
                    {"case": "failed", "output": 3, "match": False,
                     "first_difference": {"index": [0], "actual": {"value": "0.0"},
                                          "expected": {"value": "1.0"}}}]},
                           "04_native": {"exit_code": 0}}}

    monkeypatch.setattr(diagnostic, "execute_mlir", native)
    assert main(["diagnose", "--trace", str(WHERE), "--case", "trusted.py", "--out", str(out)]) == 1
    report = json.loads((out / "diagnosis.json").read_text())
    assert report == json.loads(capsys.readouterr().out)
    assert report["pass_bisect"]["bisect_status"] == "not_run"
    assert report["failing_stage"] == "03_native" and "00→02→03" in report["attribution"]
    assert [c.name for c in load_frozen_cases(out / "counterexample")] == ["failed"]
    assert "L167 `arith.cmpi`" in (out / "diagnosis.md").read_text()


def test_non_riscv_diagnosis_is_explicit_unsupported(tmp_path, monkeypatch):
    monkeypatch.setattr("tir_mlir_checker.mlir_native.platform.machine", lambda: "arm64")
    out = tmp_path / "report"
    result = diagnostic.diagnose(WHERE, __file__, out)
    assert result["exit_code"] == 4 and result["diagnosis_status"] == "unsupported"
    assert (out / "diagnosis.json").is_file()
