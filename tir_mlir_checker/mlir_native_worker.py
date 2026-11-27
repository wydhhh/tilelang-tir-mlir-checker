"""Single-use compiler / ctypes worker. Machine code runs in an isolated process."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import resource
import subprocess
import sys
import time
import traceback

from .mlir_native import _sha, _write_json
from .native import _rv64_elf, compare_cases, load_cases, native_status
from .native_abi import (
    MEMREF_TOKEN, SCALAR_LLVM, HostLibrary, MemRefParam, ScalarParam, Signature,
    dtype_compatible, native_dtype,
)
from .trace_io import InputError, STAGES


# Fixed contract of TileLang 57c548cc. No CSE/canonicalize on either input.
LOOPS = ("func.func(convert-linalg-to-loops)",)


def _pipeline(passes):
    return "--pass-pipeline=builtin.module(" + ",".join(passes) + ")"


def write_cases(path, cases):
    import numpy as np
    from .cases import argument_array, cases_fingerprint

    path.mkdir()
    specs, arrays = [], {}
    for i, case in enumerate(cases):
        def encode(value, key, *, placeholder=False):
            array = argument_array(value)
            # Raw bytes keep custom NumPy dtypes (e.g. bf16) lossless.
            raw = array.reshape(-1).view(np.uint8)
            arrays[key] = np.zeros_like(raw) if placeholder else raw
            return {"key": key, "dtype": array.dtype.name, "shape": list(array.shape),
                    "scalar": isinstance(value, np.generic)}

        args = [encode(a, f"c{i}a{j}", placeholder=j in case.outputs and j not in case.inouts)
                for j, a in enumerate(case.arguments)]
        expected = [encode(a, f"c{i}e{j}") for j, a in enumerate(case.expected)]
        specs.append({"name": case.name, "args": args, "expected": expected, "outputs": case.outputs,
                      "inouts": case.inouts, "symbols": case.symbols, "comparison": asdict(case.comparison),
                      "output_comparisons": {k: asdict(v) for k, v in case.output_comparisons.items()}})
    np.savez(path / "arrays.npz", **arrays)
    _write_json(path / "cases.json", specs)
    return cases_fingerprint(cases)


def read_cases(path, fingerprint):
    import numpy as np
    from .cases import Comparison, TestCase, cases_fingerprint

    path = Path(path)
    specs = json.loads((path / "cases.json").read_text())
    with np.load(path / "arrays.npz", allow_pickle=False) as arrays:
        def decode(spec):
            array = arrays[spec["key"]].view(native_dtype(spec["dtype"])).reshape(spec["shape"])
            return array[()] if spec.get("scalar") else array

        cases = [
            TestCase(s["name"], tuple(map(decode, s["args"])), tuple(s["outputs"]),
                     tuple(map(decode, s["expected"])), symbols=s["symbols"], inouts=tuple(s["inouts"]),
                     comparison=Comparison(**s["comparison"]),
                     output_comparisons={int(k): Comparison(**v) for k, v in s["output_comparisons"].items()})
            for s in specs
        ]
    cases = load_cases(lambda seed: cases, 0, native_scalars=True)
    if cases_fingerprint(cases) != fingerprint:
        raise InputError("冻结用例的指纹不一致")
    return cases


def prepare(request):
    from .cases import cases_fingerprint

    path = Path(request["adapter"])
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != request["adapter_sha256"]:
        raise InputError("测试适配文件在读取后改动")
    sys.path.insert(0, str(path.parent))
    ns = {"__file__": str(path), "__name__": "checker_native_cases"}
    exec(compile(source, str(path), "exec"), ns)
    cases = load_cases(ns.get("make_cases"), request["seed"], native_scalars=True)
    result = native_status(0)
    result.update(executed=False, semantic_conclusion="not_established",
                  cases_fingerprint=write_cases(Path(request["bundle"]), cases),
                  case_fingerprints={c.name: cases_fingerprint([c]) for c in cases})
    return result


def _is_dynamic(signature, constraints):
    return any(s is not None and (None in p.shape or None in s)
               for p, s in zip(signature.params, constraints))


def _signatures(*sources):
    from mlir import ir
    from mlir.dialects import func  # noqa: F401  register op views

    with ir.Context() as ctx:
        ctx.load_all_available_dialects()
        return [_verified_signature(ir, source) for source in sources]


def _verified_signature(ir, source):
    from .dtypes import Unsupported

    mod = ir.Module.parse(source)
    if not mod.operation.verify():
        raise InputError("MLIR verifier 拒绝真机输入")
    ops = list(mod.body.operations)
    defined = [op for op in ops if op.operation.name == "func.func" and len(op.regions[0].blocks)]
    if len(defined) != 1 or any(op.operation.name != "func.func" for op in ops):
        raise Unsupported("真机 ABI 仅支持单个 func.func 入口")
    entry = defined[0]
    name = ir.StringAttr(entry.attributes["sym_name"]).value
    if (not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9.]*", name) or entry.type.results
            or "sym_visibility" in entry.attributes):
        raise Unsupported("真机 ABI 需要公开且无返回值的普通函数入口")
    inputs = list(entry.type.inputs)
    if not inputs or len(inputs) > 64:
        raise Unsupported("真机 ABI 需要 1–64 个参数")
    specs, constraints = [], []
    dyn = ir.ShapedType.get_dynamic_size()
    dyn_stride = ir.ShapedType.get_dynamic_stride_or_offset()
    for ty in inputs:
        if not isinstance(ty, ir.MemRefType):
            token = str(ty)
            if token not in SCALAR_LLVM:
                raise Unsupported(f"真机 ABI 未支持的入口标量：{ty}")
            # ctypes has no half/bfloat parameter type. Use a verified LLVM bridge.
            specs.append(ScalarParam(token, str(ty)))
            constraints.append(None)
            continue
        ty = ir.MemRefType(ty)
        token = str(ty.element_type)
        if token == "f4E2M1FN":
            raise Unsupported(f"FP4 ABI 未支持：上游 wrapper 按 nibble 打包，LLVM 合法化改为 i8：{ty}")
        if (not MEMREF_TOKEN.fullmatch(token)
                or ty.memory_space is not None or ty.rank > 8
                or any(value != dyn and value <= 0 for value in ty.shape)):
            raise Unsupported(f"真机 ABI 未支持：{ty}")
        try:
            strides, offset = ty.get_strides_and_offset()
        except (RuntimeError, ValueError) as exc:
            raise Unsupported(f"真机 ABI 需要可解码的 strided memref：{ty}") from exc
        if offset != 0 or any(s != dyn_stride and s <= 0 for s in strides):
            raise Unsupported(f"真机 ABI 要求零起始偏移和正 stride：{ty}")
        shape = tuple(None if value == dyn else value for value in ty.shape)
        constraints.append(tuple(None if s == dyn_stride else s for s in strides))
        specs.append(MemRefParam(shape, token, str(ty)))
    return Signature(name, tuple(specs)), constraints


def _tilelang_paths():
    """Find the fixed backend's dev/wheel paths without running its initializer."""
    spec = importlib.util.find_spec("tilelang")
    if spec is None or not spec.origin or not spec.submodule_search_locations:
        return None, ()
    # Editable installs may prepend a site-packages stub to __path__.
    # TileLang's env.py derives the build root from its actual source file.
    package = Path(spec.origin).resolve().parent
    if (package / "3rdparty").is_dir():
        return package / "3rdparty/tvm/python", (package / "lib",)
    repo = package.parent
    return repo / "3rdparty/tvm/python", (repo / "build/lib", repo / "build/tvm")


def _import_tvm():
    """Load standalone TVM without initializing the TileLang frontend."""
    tvm_python, libraries = _tilelang_paths()
    if tvm_python is not None:
        if not os.environ.get("TVM_LIBRARY_PATH"):
            paths = [str(path) for path in libraries if path.is_dir()]
            if paths:
                os.environ["TVM_LIBRARY_PATH"] = os.pathsep.join(paths)
        python_paths = os.getenv("TVM_IMPORT_PYTHON_PATH") or str(tvm_python)
    else:
        python_paths = os.getenv("TVM_IMPORT_PYTHON_PATH", "")
    for path in reversed(python_paths.split(os.pathsep)):
        if path and Path(path).is_dir() and path not in sys.path:
            sys.path.insert(0, path)
    # TVM FFI optionally preloads Torch to work around a Windows DLL
    # conflict. A shape-only Linux worker never shares tensors with Torch.
    # Let the actual TVM implementation load, with that optional integration
    # treated as unavailable for the duration of its import.
    class NoTorch:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.partition(".")[0] == "torch":
                raise ModuleNotFoundError("Torch is not used by the native shape verifier", name=fullname)
            return None

    blocker = NoTorch()
    sys.meta_path.insert(0, blocker)
    try:
        import tvm
    finally:
        sys.meta_path.remove(blocker)
    return tvm


def _register_tilelang_object_types():
    """Register the C++ node types used by TileLang's serialized TVM objects."""
    import ctypes

    _, libraries = _tilelang_paths()
    for path in libraries:
        library = path / "libtilelang.so"
        if library.is_file():
            # The Python wrapper uses lazy loading, too. The handle only registers
            # the installed backend's TVM types; it never loads the target kernel.
            return ctypes.CDLL(str(library), mode=os.RTLD_LAZY | os.RTLD_LOCAL)
    return None


def _dynamic_contract(binding, name):
    from .dtypes import Unsupported
    from .tvm_frontend import identity

    if not binding:
        raise Unsupported("动态 memref 需要已绑定 00 TIR 的对象快照以核对 shape 和 stride")
    try:
        tvm = _import_tvm()
    except (ImportError, OSError) as exc:
        raise Unsupported(f"动态 ABI 需要独立的、版本匹配的 TVM：{exc}") from exc
    expected, actual = binding.get("tvm", {}), identity(tvm)
    if any(expected.get(k) and expected[k] != actual.get(k) for k in ("version", "git_commit")):
        raise Unsupported("动态 ABI 的 TVM 对象版本不匹配")
    path = Path(binding["file"])
    if _sha(path) != binding["sha256"]:
        raise InputError("动态 ABI 的 00 对象指纹不一致")
    try:
        backend_types = _register_tilelang_object_types()
        mod = tvm.ir.load_json(path.read_text())
        canonical = mod.script()
        # Retain the extension handle while deserializing and rendering.
        del backend_types
    except Exception as exc:
        raise Unsupported(f"独立 TVM 无法读取或打印已绑定的 00 对象：{exc}") from exc
    if hashlib.sha256(canonical.encode()).hexdigest() != binding["text_sha256"]:
        raise Unsupported("动态 ABI 的 00 对象与捕获文本绑定失败")
    if isinstance(mod, tvm.IRModule) and len(mod.functions) == 1:
        mod = next(iter(mod.functions.values()))
    if (not isinstance(mod, tvm.tir.PrimFunc) or mod.attrs is None
            or str(mod.attrs.get("global_symbol", "")) != name):
        raise Unsupported("动态 ABI 需要对应的单入口 00 TIR Buffer 参数")
    buffers = [mod.buffer_map[p] if p in mod.buffer_map else None for p in mod.params]
    return buffers, list(mod.params)


def _row_major(shape):
    result = []
    stride = 1
    for size in reversed(shape):
        result.append(stride)
        stride *= size
    return tuple(reversed(result))


def _shape_expr(expr, variables):
    """Return a constant plus coefficients of unresolved shape variables."""
    from .dtypes import Unsupported
    kind = type(expr).__name__
    if kind == "IntImm":
        return int(expr.value), {}
    if kind in ("Var", "SizeVar"):
        name = str(expr.name)
        return (variables[name], {}) if name in variables else (0, {name: 1})
    if kind not in ("Add", "Sub", "Mul"):
        raise Unsupported(f"动态 ABI 不支持尺寸或 stride 表达式 {kind}：{expr}")
    a, x = _shape_expr(expr.a, variables)
    b, y = _shape_expr(expr.b, variables)
    if kind == "Mul":
        if x and y:
            raise Unsupported(f"动态 ABI 无法唯一分解非线性尺寸：{expr}")
        return a*b, {k: v*(b if x else a) for k,v in (x or y).items()}
    sign = -1 if kind == "Sub" else 1
    coeff = {k: x.get(k,0)+sign*y.get(k,0) for k in x.keys() | y.keys()}
    return a+sign*b, {k:v for k,v in coeff.items() if v}


def _same_signature(a, b):
    from .dtypes import Unsupported
    if len(a.params) != len(b.params) or a.name != b.name:
        raise Unsupported("03/04 入口名称或参数数量不一致")
    for i,(p,q) in enumerate(zip(a.params,b.params)):
        if hasattr(p,"shape") != hasattr(q,"shape") or p.dtype != q.dtype:
            raise Unsupported(f"03/04 参数 {i} ABI 不一致")
        if hasattr(p,"shape"):
            if len(p.shape)!=len(q.shape) or any(x is not None and y is not None and x!=y for x,y in zip(p.shape,q.shape)):
                raise Unsupported(f"03/04 参数 {i} rank 或静态尺寸不一致")
        elif p.dtype_token != q.dtype_token:
            raise Unsupported(f"03/04 参数 {i} 标量类型不一致")


def _check_layout(signature, constraints, cases, tir_contract):
    from .dtypes import Unsupported
    import numpy as np

    buffers, params = tir_contract if tir_contract is not None else (None, None)
    if buffers is not None and len(buffers) != len(signature.params):
        raise Unsupported("动态 ABI 的 MLIR 参数与 00 TIR 数量不一致")
    for case in cases:
        if len(case.arguments) != len(signature.params):
            raise InputError(f"{case.name}：用例参数数目与 MLIR ABI 不一致")
        equations = []
        scalar_bindings = []
        for i, (arg, spec, strides) in enumerate(zip(case.arguments, signature.params, constraints)):
            label=f"{case.name} arg{i}"
            expected=spec.dtype
            if strides is None:
                if not isinstance(arg,np.generic) or arg.dtype!=expected:
                    raise InputError(f"{label}：{spec.mlir_type} 要求 {expected} NumPy 标量")
                if buffers is not None:
                    if buffers[i] is not None or not dtype_compatible(expected, native_dtype(str(params[i].dtype))):
                        raise Unsupported(f"{label}：00 TIR 与 MLIR 标量约定冲突")
                    if expected.kind in "iu":
                        scalar_bindings.append((label, params[i], int(arg)))
                continue
            if not isinstance(arg,np.ndarray) or not dtype_compatible(arg.dtype,expected):
                raise InputError(f"{label}：{spec.mlir_type} 要求 {expected} NumPy 缓冲区")
            shape = arg.shape
            dense = _row_major(shape)
            if any(size <= 0 for size in shape) or arg.ndim != len(spec.shape):
                raise InputError(f"{label}：rank 不一致或存在空维度")
            if any(want is not None and want != got for want, got in zip(spec.shape, shape)):
                raise InputError(f"{label}：shape 与 MLIR ABI 不一致")
            if any(want is not None and want != got for want, got in zip(strides, dense)):
                raise Unsupported(f"{label}：MLIR layout 与连续行主序不一致")
            if arg.strides != tuple(s*arg.itemsize for s in dense):
                raise Unsupported(f"{label}：要求标准连续行主序 stride")
            if buffers is not None:
                buf=buffers[i]
                if buf is None or len(buf.shape)!=len(shape) or native_dtype(str(buf.dtype))!=arg.dtype:
                    raise InputError(f"{label}：rank/dtype 与 00 TIR 动态契约不一致")
                equations.extend((label,e,v) for e,v in zip(buf.shape,shape))
                if len(buf.strides):
                    if len(buf.strides)!=len(dense):
                        raise Unsupported(f"{label}：00 TIR stride rank 不一致")
                    equations.extend((label,e,v) for e,v in zip(buf.strides,dense))
                equations.append((label,buf.elem_offset,0))
        variables=dict(case.symbols)
        pending=list(equations)
        vars_by_name = {}

        def collect(expr):
            if type(expr).__name__ in ("Var", "SizeVar"):
                name = str(expr.name)
                if name in vars_by_name and not expr.same_as(vars_by_name[name]):
                    raise Unsupported(f"00 TIR 有多个同名尺寸变量：{name}")
                vars_by_name[name] = expr
            elif type(expr).__name__ in ("Add", "Sub", "Mul"):
                collect(expr.a)
                collect(expr.b)
        for _, expr, _ in pending:
            collect(expr)
        for label, var, value in scalar_bindings:
            name = str(var.name)
            if name in vars_by_name and var.same_as(vars_by_name[name]):
                if name in variables and variables[name] != value:
                    raise InputError(f"{label}：标量与 00 TIR 尺寸符号 {name} 冲突")
                variables[name] = value
        while pending:
            remaining=[]
            for label,e,want in pending:
                try:
                    value,coeff=_shape_expr(e,variables)
                except Unsupported:
                    remaining.append((label,e,want))
                    continue
                if not coeff:
                    if value!=want:
                        raise InputError(f"{label}：00 TIR 约束 {e} = {value}，实际 {want}")
                elif len(coeff)==1:
                    name,factor=next(iter(coeff.items()))
                    if not factor or (want-value)%factor or (want-value)//factor<=0:
                        raise InputError(f"{label}：00 TIR 约束不能匹配 {e} = {want}")
                    variables[name]=(want-value)//factor
                else:
                    remaining.append((label,e,want))
            if len(remaining)==len(pending):
                raise Unsupported(f"{case.name}：不能唯一验证 00 TIR 约束 {remaining[0][1]}")
            pending=remaining
        if buffers is not None and set(case.symbols)-vars_by_name.keys():
            raise Unsupported(f"{case.name}：存在无法验证的动态符号 {sorted(set(case.symbols)-vars_by_name.keys())}")


def _verify_llvm_signature(llvm, signature):
    from .dtypes import Unsupported
    entry = re.search(r"^define void @" + re.escape(signature.name) + r"\(([^\n]*)\)[^\n]*\{$", llvm, re.M)
    if not entry or [p.strip().split()[0] for p in entry[1].split(",")] != signature.llvm_types():
        raise Unsupported("LLVM 入口与预期 flattened ABI 不一致")


def _bridge(llvm, signature):
    from .dtypes import Unsupported

    name = signature.host_entry
    if name == signature.name:
        return llvm
    if "@" + name in llvm:
        raise Unsupported("LLVM 入口与内部标量桥接符号重名")
    types = signature.llvm_types()
    abi=[]; call=[]; body=[]
    for i,t in enumerate(types):
        half=t in ("half","bfloat")
        abi.append(f"{'i16' if half else t} %a{i}")
        if half:
            body.append(f"  %v{i} = bitcast i16 %a{i} to {t}")
        call.append(f"{t} %{'v' if half else 'a'}{i}")
    emitted="\n".join([f"define void @{name}({', '.join(abi)}) {{",*body,
                       f"  call void @{signature.name}({', '.join(call)})","  ret void","}",""])
    return llvm + "\n" + emitted


def _command(args):
    with Path("commands.jsonl").open("a") as log:
        log.write(json.dumps({"argv": args, "event": "start"}) + "\n")
    start = time.perf_counter()
    proc = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, end="")
    with Path("commands.jsonl").open("a") as log:
        log.write(json.dumps({"argv": args, "event": "end", "returncode": proc.returncode,
                              "seconds": round(time.perf_counter() - start, 6)}) + "\n")
    if proc.returncode:
        raise RuntimeError(f"{Path(args[0]).name} 返回 {proc.returncode}：{proc.stderr[-2500:].strip()}")
    return proc.stdout


def _verify_host():
    from .dtypes import Unsupported

    if platform.system() != "Linux" or platform.machine() != "riscv64" or os.getenv("LD_PRELOAD"):
        raise Unsupported("真机子进程需要 riscv64 Linux 且不接受 LD_PRELOAD")
    if "libbf16shim" in Path("/proc/self/maps").read_text():
        raise Unsupported("真机子进程不接受旧 bf16 shim")


def _read_source(record):
    data = Path(record["source"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != record["source_sha256"]:
        raise InputError("MLIR 编译快照指纹不一致")
    return data.decode("utf-8")


def _framework_imports():
    return [name for name in ("tilelang", "torch", "tvm", "mlir.ir") if name in sys.modules]


def compile_stage(request):
    from . import native_lowering

    _verify_host()
    started = time.perf_counter()
    source = _read_source(request)
    other = request.get("peer")
    specs = _signatures(source, _read_source(other)) if other is not None else _signatures(source)
    signature, _ = specs[0]
    if other is not None:
        _same_signature(signature, specs[1][0])
    verification = time.perf_counter() - started

    cases = read_cases(request["bundle"], request["cases_fingerprint"])
    layout_started = time.perf_counter()
    tir_contract = None
    if any(_is_dynamic(sig, constraints) for sig, constraints in specs):
        tir_contract = _dynamic_contract(request["tir_contract"], signature.name)
    for sig, constraints in specs:
        _check_layout(sig, constraints, cases, tir_contract if _is_dynamic(sig, constraints) else None)
    layout = time.perf_counter() - layout_started
    result = _build(request, source, signature, native_lowering)
    return {**native_status(0), **result, "executed": False, "semantic_conclusion": "not_established",
            "verified_abi": {"stage": request["stage"], "source_sha256": request["source_sha256"],
                             "cases_fingerprint": request["cases_fingerprint"],
                             "binary_sha256": result["binary"]["sha256"], "signature": signature.record()},
            "signature_verification_seconds": round(verification, 6),
            "layout_verification_seconds": round(layout, 6),
            "compiler_framework_imports": _framework_imports()}


def run_stage(request):
    _verify_host()
    abi = request["verified_abi"]
    for field in ("stage", "source_sha256", "cases_fingerprint"):
        if abi[field] != request[field]:
            raise InputError("执行请求与编译校验记录不一致")
    library = Path(request["library"])
    image = library.read_bytes()
    if not _rv64_elf(image) or hashlib.sha256(image).hexdigest() != abi["binary_sha256"]:
        raise InputError("执行前 RV64 ELF64 文件头或编译指纹不一致")
    cases = read_cases(request["bundle"], abi["cases_fingerprint"])
    started = time.perf_counter()
    host = HostLibrary(library, Signature.from_record(abi["signature"]))
    load_seconds = time.perf_counter() - started
    result = compare_cases(host, cases, request["seed"], Path(request["outputs"]))
    return {**result, "load_seconds": round(load_seconds, 6),
            "binary_sha256": abi["binary_sha256"], "runtime_framework_imports": _framework_imports()}


def _build(request, source, signature, lowering):
    """Compile one verified checkpoint without importing any frontend framework."""
    from .dtypes import Unsupported

    tools = request["tools"]
    started = time.perf_counter()
    opt = [tools["mlir-opt"]]
    if request.get("deterministic"):
        opt.append("--mlir-disable-threading")
    pre = LOOPS if request["stage"] == STAGES[3] else ()
    if pre:
        source = _command([*opt, _pipeline(pre), request["source"]])
        Path("structural.mlir").write_text(source, encoding="utf-8")
    source = lowering._legalize_low_precision_conversions_for_riscv(source)
    source = lowering._legalize_unsupported_math_ops_for_riscv(source)
    Path("legalized.mlir").write_text(source, encoding="utf-8")
    llvm_mlir = _command([*opt, _pipeline(lowering.LLVM_PASSES), "legalized.mlir"])
    Path("llvm.mlir").write_text(llvm_mlir, encoding="utf-8")
    llvm = _command([tools["mlir-translate"], "--mlir-to-llvmir", "llvm.mlir"])
    _verify_llvm_signature(llvm, signature)
    llvm = _bridge(llvm, signature)
    Path("kernel.ll").write_text(llvm, encoding="utf-8")
    helper = lowering._emit_host_helper_source(llvm)
    lib = tools["runtime_lib"]
    opt = os.getenv("TILELANG_RISCV_CLANG_OPT_LEVEL", "2").lower()
    if opt not in ("0", "1", "2", "3", "s", "z"):
        raise InputError("TILELANG_RISCV_CLANG_OPT_LEVEL 必须为 0/1/2/3/s/z")
    triple = os.getenv("TILELANG_HOST_TRIPLE") or _command([tools["clang"], "-dumpmachine"]).strip()
    if not triple.startswith("riscv64-") or "linux" not in triple:
        raise Unsupported(f"不支持的真机目标 triple：{triple}")
    cmd = [tools["clang"], "-shared", "-fPIC", f"-O{opt}", "-Wno-override-module",
           "-x", "ir", "kernel.ll"]
    if helper:
        Path("helpers.c").write_text(helper, encoding="utf-8")
        cmd += ["-x", "c", "helpers.c"]
    library = Path(request["library"])
    cmd += ["-o", str(library), "-L" + lib, "-Wl,-rpath," + lib,
            "-lmlir_c_runner_utils", "-lmlir_runner_utils", "-lm", "-target", triple]
    cmd += lowering._riscv_clang_flags(include_runtime_library_dirs=True)
    _command(cmd)
    image = library.read_bytes()
    if not _rv64_elf(image):
        raise RuntimeError("链接产物未通过 RV64 ELF64 ET_DYN 校验")
    progress = {"compile_seconds": round(time.perf_counter() - started, 6), "elf_verified": True,
                "binary": {"filename": library.name, "sha256": hashlib.sha256(image).hexdigest(),
                           "entry": signature.name, "format": "ELF64 RISC-V ET_DYN"},
                "pipeline": {"structural": pre, "llvm_conversion": lowering.LLVM_PASSES},
                "compiler_helpers": {
                    "tilelang_revision": "57c548cc8d6b3f581d6687427c44183faaded981",
                    lowering.__name__: _sha(Path(lowering.__file__)),
                },
                "host": {"machine": platform.machine(), "system": platform.system(), "release": platform.release()}}
    _write_json(Path("progress.json"), progress)
    return progress


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    from .dtypes import Unsupported

    request = json.loads(Path(sys.argv[1]).read_text())
    try:
        result = {"prepare": prepare, "compile": compile_stage, "run": run_stage}[request["action"]](request)
    except InputError as exc:
        result = native_status(2, str(exc))
    except (ImportError, Unsupported) as exc:
        result = native_status(4, str(exc))
    except Exception as exc:
        traceback.print_exc()
        result = native_status(3, f"{type(exc).__name__}: {exc}")
    _write_json(Path(sys.argv[2]), result)


if __name__ == "__main__":
    main()
