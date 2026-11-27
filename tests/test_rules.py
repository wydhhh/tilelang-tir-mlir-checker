"""Static observations are line indexed, not execution verdicts."""
from tir_mlir_checker import check
from tir_mlir_checker.analysis import mlir_facts
from tir_mlir_checker.rules import mlir_inventory, tir_inventory
from tir_mlir_checker.trace_io import STAGES
from tests.support.trace import write_group


COPY_TIR = '''@I.ir_module
class Module:
    @T.prim_func
    def main(ha: T.handle, hb: T.handle):
        a = T.match_buffer(ha, (2, 3))
        b = T.match_buffer(hb, (2, 3))
        for i in T.serial(2):
            for j in T.serial(3):
                b[i, j] = a[i, j]
'''
COPY_MLIR = '''module {
  func.func @main(%a: memref<2x3xf32>, %b: memref<2x3xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    scf.for %i = %c0 to %c2 step %c1 {
      scf.for %j = %c0 to %c3 step %c1 {
        %x = memref.load %a[%i, %j] : memref<2x3xf32>
        memref.store %x, %b[%i, %j] : memref<2x3xf32>
      }
    }
    return
  }
}
'''


def test_tir_indexes_calls_and_excludes_metadata():
    source = COPY_TIR + ('        T.func_attr({"target": T.target({"x": "bf16"})})\n'
                         '        if False:\n            T.foo()\n'
                         '        T.reduce(a[0:2, 0:3], b[0:2, 0], "sum", 1, T.bool(False))\n')
    facts, findings = tir_inventory(source, STAGES[2])
    assert not findings
    calls = {record["operation"]: record["line"] for record in facts["operations"]}
    assert calls["T.foo"] == 12
    assert "T.target" not in calls
    assert facts["loops"][1]["enclosing_loops"] == [7]
    assert facts["reductions"][0]["arguments"][3:] == ["1", "T.bool(False)"]


def test_mlir_indexes_explicit_layout_and_named_operations():
    source = COPY_MLIR.replace("memref<2x3xf32>", "memref<2x3xbf16, strided<[3, 1]>>")
    source = source.replace("    return", "    %p = math.exp %x : bf16\n    return")
    indexed = mlir_inventory(mlir_facts(source))
    load = next(op for op in indexed["operations"] if op["operation"] == "memref.load")
    assert "strided<[3, 1]>" in source.splitlines()[load["line"] - 1]
    assert "math.exp" in {op["operation"] for op in indexed["operations"]}


def test_parameter_contract_difference_stays_uncertain(tmp_path):
    trace = write_group(tmp_path / "trace", [COPY_TIR] * 3 + [
        COPY_MLIR.replace("memref<2x3xf32>", "memref<3x2xf32>"), COPY_MLIR])
    result = check(trace)
    assert {f["status"] for f in result["findings"] if f["rule_id"] == "CONTRACT-SIGNATURE"} == {"uncertain"}
