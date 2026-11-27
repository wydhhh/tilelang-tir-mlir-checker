"""Real official MLIR tests run in the configured compiler environment."""
import hashlib
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from tests.support.timeouts import regression_timeout
from tir_mlir_checker import check
from tir_mlir_checker.trace_io import STAGES

ROOT=Path(__file__).resolve().parents[1]
FIXTURES=ROOT/'tests/fixtures/official_tir'
HAS_MLIR=importlib.util.find_spec('mlir') is not None
HAS_TVM=importlib.util.find_spec('tilelang') is not None

COPY='''module {
  func.func @main(%x: memref<4xf32>, %y: memref<4xf32>) {
    %zero = arith.constant 0 : index
    %four = arith.constant 4 : index
    %one = arith.constant 1 : index
    %c = arith.constant 1.0 : f32
    %tmp = memref.alloca() : memref<4xf32>
    linalg.fill ins(%c : f32) outs(%tmp : memref<4xf32>)
    scf.parallel (%i) = (%zero) to (%four) step (%one) {
      %a = memref.load %x[%i] : memref<4xf32>
      %b = memref.load %tmp[%i] : memref<4xf32>
      %v = arith.addf %a, %b : f32
      memref.store %v, %tmp[%i] : memref<4xf32>
      scf.reduce
    }
    memref.copy %tmp, %y : memref<4xf32> to memref<4xf32>
    return
  }
}'''

SUM='''module {
  func.func @sum(%x: memref<4x4xf32>, %y: memref<4xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %zero = arith.constant 0.0 : f32
    %acc = memref.alloca() : memref<4xf32>
    linalg.fill ins(%zero : f32) outs(%acc : memref<4xf32>)
    scf.for %i = %c0 to %c4 step %c1 {
      %base = memref.load %acc[%i] : memref<4xf32>
      %sum = scf.for %j = %c0 to %c4 step %c1 iter_args(%total = %base) -> (f32) {
        %v = memref.load %x[%i, %j] : memref<4x4xf32>
        %next = arith.addf %total, %v : f32
        scf.yield %next : f32
      }
      memref.store %sum, %y[%i] : memref<4xf32>
    }
    return
  }
}'''


class MLIRInputTests(unittest.TestCase):
    def test_configuration_errors_are_not_semantic_errors(self):
        for kwargs in ({'mlir_backend':'guess'},{'ir_python':'python'},
                       {'mlir_backend':'official','tir_backend':'tvm','ir_python':'a','tir_python':'b'}):
            self.assertEqual(check(FIXTURES/'where',**kwargs)['tool_status'],'input_error')
        result=check(FIXTURES/'where',mlir_backend='official',ir_python='/nonexistent/checker-python')
        self.assertEqual(result['tool_status'],'unsupported')
        self.assertEqual(result['semantic_conclusion'],'not_established')

    @unittest.skipIf(HAS_MLIR,'requires the lightweight host without MLIR')
    def test_missing_mlir_is_not_text_fallback(self):
        result=check(FIXTURES/'where',mlir_backend='official')
        self.assertEqual(result['tool_status'],'unsupported')
        self.assertEqual(len(result['mlir_python_verification']['runs']),2)
        self.assertTrue(all(r['failure_kind']=='dependency_unavailable' for r in result['mlir_python_verification']['runs']))


@unittest.skipUnless(HAS_MLIR,'requires configured official MLIR Python bindings')
class OfficialMLIRTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def group(self,name,source,second=None):
        trace=self.root/name;shutil.copytree(FIXTURES/'where',trace)
        manifest=json.loads((trace/'manifest.json').read_text())
        for record,text in zip(manifest['stages'][3:],(source,source if second is None else second)):
            raw=text.encode();(trace/record['file']).write_bytes(raw)
            record.update(sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),lines=len(raw.splitlines()))
        (trace/'manifest.json').write_text(json.dumps(manifest))
        return trace

    def test_official_static_check_is_separate_from_execution(self):
        result=check(FIXTURES/'where',mlir_backend='official',out_dir=self.root/'report')
        self.assertEqual(result['tool_status'],'ok',result)
        self.assertEqual(result['mlir_python_verification']['status'],'passed')
        self.assertEqual(result['semantic_conclusion'],'not_established')
        self.assertTrue(all(result['facts'][s]['official_object_verified'] for s in STAGES[3:]))

    def test_structured_loops_and_generic_assembly(self):
        import mlir.ir as ir

        with ir.Context() as ctx:
            ctx.load_all_available_dialects()
            generic = ir.Module.parse(COPY).operation.get_asm(print_generic_op_form=True)
        result = check(self.group('structured', '// comment\n'+generic, SUM),
                       mlir_backend='official', timeout=regression_timeout(120))
        self.assertEqual(result['mlir_python_verification']['status'], 'passed', result)

    def test_ssa_type_and_unknown_dialect_rejections(self):
        invalid=COPY.replace('arith.addf %a, %b','arith.addf %missing, %b')
        result=check(self.group('ssa',invalid,COPY),mlir_backend='official')
        self.assertEqual(result['tool_status'],'tool_error')
        runs=result['mlir_python_verification']['runs']
        self.assertEqual([r['status'] for r in runs],['invalid_ir','passed'])
        self.assertIn('undeclared SSA',runs[0]['diagnostic'])
        invalid=COPY.replace('arith.addf %a, %b : f32','arith.addi %a, %b : f32')
        self.assertEqual(check(self.group('type',invalid),mlir_backend='official')['tool_status'],'tool_error')
        unknown='module { "unavailable.side_effect"() : () -> () }'
        result=check(self.group('unknown_dialect',unknown),mlir_backend='official')
        self.assertEqual(result['tool_status'],'unsupported',result)
        self.assertTrue(all(r['failure_kind']=='dialect_incompatible' for r in result['mlir_python_verification']['runs']))

    def test_binding_fingerprint_is_enforced(self):
        trace=self.group('version',COPY)
        manifest=json.loads((trace/'manifest.json').read_text());manifest['mlir_environment']={'extension_sha256':'different'}
        (trace/'manifest.json').write_text(json.dumps(manifest))
        result=check(trace,mlir_backend='official')
        self.assertEqual(result['tool_status'],'unsupported')
        self.assertTrue(all(r['failure_kind']=='version_incompatible' for r in result['mlir_python_verification']['runs']))

    @unittest.skipUnless(HAS_TVM,'requires both matching frontends in one environment')
    def test_real_where_and_sum_all_five_official_stages(self):
        for name in ('where','sum'):
            with self.subTest(name=name):
                result=check(FIXTURES/name,tir_backend='tvm',mlir_backend='official',
                    timeout=regression_timeout(180),out_dir=self.root/(name+'_report'))
                self.assertEqual(result['tool_status'],'ok',result)
                self.assertEqual(result['tir_verification']['status'],'passed')
                self.assertEqual(result['mlir_python_verification']['status'],'passed')
if __name__=='__main__': unittest.main()
