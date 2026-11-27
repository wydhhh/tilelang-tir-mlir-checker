"""Optional, version-matched TVM loading/verifiers. Imported only in a worker.

TVMScript parsing uses TVM's Python frontend, not a security sandbox. Only use
trusted captures. No compiler, target or source rewriting is performed here.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import sys

from .trace_io import STAGES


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
    # conflict. A Linux verification worker never shares tensors with Torch.
    # Let the actual TVM implementation load, with that optional integration
    # treated as unavailable for the duration of its import.
    class NoTorch:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.partition(".")[0] == "torch":
                raise ModuleNotFoundError("Torch is not used by the standalone TVM verifier", name=fullname)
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


def identity(tvm):
    return {"version": tvm.__version__,
            "git_commit": tvm.support.libinfo().get("GIT_COMMIT_HASH"),
            "python_module": str(Path(tvm.__file__).resolve())}


def verify_stages(group):
    """Return per-stage diagnostics from TVM, without falling back to AST."""
    result = {"status": "passed", "runs": [], "scope":
              "官方 SSA/结构检查；不证明边界安全、数值等价或真机正确。"}
    try:
        tvm = _import_tvm()
        backend_types = _register_tilelang_object_types()  # Keep registrations alive across verification.
        result["environment"] = identity(tvm)
    except (ImportError, OSError) as exc:
        result.update(status="unsupported", reason=f"匹配的 TileLang/TVM 不可用：{exc}")
        result["runs"] = [{"stage": s, "status": "unsupported", "failure_kind": "dependency_unavailable",
                           "diagnostic": str(exc)} for s in STAGES[:3]]
        return result
    for stage in STAGES[:3]:
        run = {"stage": stage, "status": "unsupported", "checks": [], "text_line_mapping": "unavailable"}
        result["runs"].append(run)
        entry = group.metadata.get("tir_objects", {}).get(stage)
        try:
            if entry:
                for field, actual in (("version", result["environment"]["version"]),
                                      ("git_commit", result["environment"]["git_commit"])):
                    expected = entry.get("tvm", {}).get(field)
                    if expected and expected != actual:
                        run.update(failure_kind="version_incompatible", diagnostic=f"TVM {field}: expected {expected}, actual {actual}")
                        break
                else:
                    obj = tvm.ir.load_json((group.root / entry["file"]).read_text())
                    run.update(loader="tvm.ir.load_json", object_sha256=entry["sha256"])
                    # The object and text must describe the same actual capture.
                    canonical = obj.script()
                    if hashlib.sha256(canonical.encode()).hexdigest() != entry["text_sha256"]:
                        run.update(failure_kind="object_text_incompatible", diagnostic="对象打印与绑定阶段不一致；未改用文本解析。")
                    else:
                        run["binding"] = "object_canonical_text_sha256"
                        run["status"] = "loaded"
                if run["status"] != "loaded":
                    continue
            else:
                # The official parser may not support all fork-specific extensions.
                from tvm.script import ir as I, tir as T
                obj = tvm.script.from_source(group.text[stage], extra_vars={"I": I, "T": T})
                run.update(status="loaded", loader="tvm.script.from_source", binding="stage_text")
            if isinstance(obj, tvm.tir.PrimFunc):
                fun = obj
            elif isinstance(obj, tvm.IRModule) and len(obj.functions) == 1:
                fun = list(obj.functions.values())[0]
            else:
                run.update(status="unsupported", failure_kind="function_contract", diagnostic="需要单个 TIR PrimFunc。")
                continue
            if not isinstance(fun, tvm.tir.PrimFunc):
                run.update(status="unsupported", failure_kind="function_contract", diagnostic="IR 不是 TIR PrimFunc。")
                continue
            for name in ("verify_ssa", "verify_well_formed"):
                checker = getattr(tvm.tir.analysis, name, None)
                if checker is None:
                    run["checks"].append({"name": name, "status": "unsupported", "diagnostic": "当前 TVM 未提供接口"})
                    continue
                try:
                    ok = bool(checker(fun))
                    run["checks"].append({"name": name, "status": "passed" if ok else "invalid_ir",
                                          "returned": ok})
                except Exception as exc:
                    run["checks"].append({"name": name, "status": "invalid_ir",
                                          "diagnostic": f"{type(exc).__name__}: {exc}"})
            states = {c["status"] for c in run["checks"]}
            run["status"] = "invalid_ir" if "invalid_ir" in states else ("unsupported" if "unsupported" in states else "passed")
        except Exception as exc:
            run.update(status="unsupported", failure_kind="object_or_parser_incompatible",
                       diagnostic=f"{type(exc).__name__}: {exc}")
    states = {r["status"] for r in result["runs"]}
    result["status"] = "error" if "invalid_ir" in states else ("unsupported" if states != {"passed"} else "passed")
    return result
