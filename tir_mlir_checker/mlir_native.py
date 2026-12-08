"""Build and execute verified MLIR checkpoints as independent RV64 libraries."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time

from .native import native_status
from .output import output_path, reset_output
from .trace_io import InputError, STAGES, load_trace


MLIR_STAGES = STAGES[3:]
STAGE_LABELS = dict(zip(MLIR_STAGES, ("03_native", "04_native")))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


OPT_BACKENDS = ("mlir", "buddy")


def _resolve_opt(*, backend, mlir_opt, buddy_opt, buddy_root, root):
    """Choose the MLIR optimizer driver for the requested backend.

    Both backends execute the same MLIR pass manager; ``buddy`` selects the
    binary produced by buddy-mlir's own build tree, ``mlir`` the LLVM tree.
    """
    if backend == "buddy":
        if buddy_opt:
            return os.path.expanduser(buddy_opt)
        if env := os.getenv("TIR_MLIR_BUDDY_OPT"):
            return os.path.expanduser(env)
        if buddy_root:
            return str(Path(buddy_root).expanduser() / "bin/buddy-opt")
        if root:
            # Standard layout: <buddy-mlir>/llvm/build is the LLVM root,
            # <buddy-mlir>/build is the buddy-mlir build.
            sibling = Path(root).expanduser().parent.parent / "build/bin/buddy-opt"
            if sibling.is_file():
                return str(sibling)
        return "buddy-opt"
    return mlir_opt or os.getenv("TIR_MLIR_MLIR_OPT") or (str(Path(root) / "bin/mlir-opt") if root else "mlir-opt")


def _toolchain(*, mlir_opt=None, mlir_translate=None, clang=None, llvm_root=None,
               opt_backend=None, buddy_opt=None, buddy_root=None):
    root = llvm_root or os.getenv("TIR_MLIR_LLVM_ROOT") or os.getenv("TILELANG_RISCV_LLVM_ROOT")
    backend = (opt_backend or os.getenv("TIR_MLIR_OPT_BACKEND")
               or ("buddy" if (buddy_opt or buddy_root) else "mlir")).lower()
    if backend not in OPT_BACKENDS:
        return {}, f"未知 opt backend：{backend}（可选 {'、'.join(OPT_BACKENDS)}）"
    opt = _resolve_opt(backend=backend, mlir_opt=mlir_opt, buddy_opt=buddy_opt,
                       buddy_root=buddy_root, root=root)
    opt_name = "buddy-opt" if backend == "buddy" else "mlir-opt"
    found = shutil.which(opt)
    if not found:
        return {}, f"找不到 {opt_name}：{opt}"
    # Keep the selected bin directory; individual binaries may be symlinks
    # into a different tree with a different runtime.
    bindir = Path(found).absolute().parent
    # buddy-opt lives outside the LLVM tree, so companion tools come from the
    # LLVM root first and only then from the opt binary's own directory.
    llvm_bindir = Path(root).expanduser() / "bin" if root else bindir
    tools = {"mlir-opt": str(Path(found).absolute()), "opt_backend": backend}
    for key, explicit, override in (("mlir-translate", mlir_translate, "TIR_MLIR_MLIR_TRANSLATE"),
                                    ("clang", clang, "TIR_MLIR_CLANG")):
        name = explicit or os.getenv(override)
        candidates = [name] if name else [str(llvm_bindir / key), str(bindir / key)]
        resolved = next((path for path in candidates if shutil.which(path)), None)
        if not resolved:
            return {}, f"找不到 {key}：{name or candidates[0]}"
        tools[key] = str(Path(shutil.which(resolved)).absolute())
    runtime = Path(llvm_root or os.getenv("TIR_MLIR_LLVM_ROOT")
                   or (bindir.parent if backend == "mlir" else llvm_bindir.parent)).expanduser()
    tools["runtime_lib"] = str(runtime.absolute() / "lib")
    for lib in ("libmlir_c_runner_utils.so", "libmlir_runner_utils.so"):
        if not (Path(tools["runtime_lib"]) / lib).is_file():
            return {}, f"找不到编译运行库：{Path(tools['runtime_lib']) / lib}"
    # libgen uses llc for .o/.s only. Record availability; the .so path uses clang.
    tools["llc"] = shutil.which(str(llvm_bindir / "llc")) or shutil.which(str(bindir / "llc"))
    return tools, None


def _environment(**tools):
    if platform.system() != "Linux" or platform.machine() != "riscv64":
        return {}, "仅支持 riscv64 Linux 真机；未回退到解释器或 QEMU"
    if os.getenv("LD_PRELOAD"):
        return {}, "真机执行不接受 LD_PRELOAD"
    return _toolchain(**tools)


def _validate_timeout(timeout):
    if type(timeout) is not int or not 1 <= timeout <= 3600:
        raise InputError("真机 timeout 必须为 1..3600 秒")


def _isolated(work, request, timeout, *, deadline=None):
    work.mkdir(parents=True, exist_ok=False)
    result_path = work / "result.json"
    request_path = work / "request.json"
    _write_json(request_path, request)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent) + os.pathsep + env.get("PYTHONPATH", "")
    command = [sys.executable, "-B", "-m", "tir_mlir_checker.mlir_native_worker",
               str(request_path), str(result_path)]
    log = work / "worker.log"
    started = time.perf_counter()
    if deadline is None:
        deadline = started + timeout
    with log.open("wb") as output:
        proc = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                env=env, cwd=work, start_new_session=True)
        try:
            proc.wait(max(0, deadline - time.perf_counter()))
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    progress = work / "progress.json"
    partial = json.loads(progress.read_text()) if progress.is_file() else {}
    if timed_out:
        result = {**native_status(3, f"真机子进程超时（{timeout} 秒）"), "failure_kind": "timeout"}
    elif proc.returncode:
        received = signal.Signals(-proc.returncode).name if proc.returncode < 0 else None
        result = {**native_status(3, f"真机子进程异常退出：{received or proc.returncode}"),
                  "failure_kind": "signal" if received else "worker_exit",
                  "signal": received, "worker_returncode": proc.returncode}
    elif not result_path.is_file():
        result = {**native_status(3, "真机子进程没有生成结果"), "failure_kind": "missing_result"}
    else:
        result = json.loads(result_path.read_text())
    result = {**partial, **result}
    result["wall_seconds"] = round(time.perf_counter() - started, 6)
    result.setdefault("artifacts", {})["worker_log"] = str(log)
    commands = work / "commands.jsonl"
    if commands.is_file():
        result["commands"] = [json.loads(line) for line in commands.read_text().splitlines(keepends=True)
                              if line.endswith("\n")]
        result["artifacts"]["commands"] = str(commands)
    for key, file in (("native_library", request.get("library")), ("native_outputs", request.get("outputs"))):
        if file and Path(file).is_file():
            result["artifacts"][key] = file
    result["artifacts"]["result"] = str(result_path)
    _write_json(result_path, result)
    return result


def _aggregate(stages):
    codes = {s["exit_code"] for s in stages.values()}
    code = next(c for c in (2, 3, 1, 4, 0) if c in codes)
    attribution = None
    a, b, final = (stages.get(k, {}).get("exit_code") for k in ("03_native", "04_native", "final_native"))
    if a == 1:
        attribution = "03_native 已与参考不符；首个已观测的真机差异在 03。"
    elif a == 0 and b == 1:
        attribution = "03_native 通过、04_native 不符；差异跨 03→04 优化边界出现。"
    elif a == b == 0 and final == 1:
        attribution = "03_native 和 04_native 通过、final_native 不符；检查完整编译产物与其后段流水线。"
    bindings = {s.get("cases_fingerprint") for s in stages.values() if s["exit_code"] in (0, 1)}
    if len(bindings) > 1:
        return {**native_status(3, "各真机阶段用例指纹不一致，不能作跨阶段归因"), "stages": stages,
                "failure_kind": "case_binding"}
    result = native_status(code)
    result.update(stages=stages, executed=any(s.get("executed", False) for s in stages.values()),
                  cases_fingerprint=next(iter(bindings), None), attribution=attribution,
                  summary={k: s.get("summary") for k, s in stages.items()},
                  diagnostics=[f"{k}：{msg}" for k, s in stages.items() for msg in s["diagnostics"]])
    if attribution:
        result["diagnostics"].append(attribution)
    return result


def _execute_stage(work, request, timeout):
    """Use one deadline for the compiler and the isolated machine-code worker."""
    started = time.perf_counter()
    deadline = started + timeout
    work.mkdir()
    compiled = _isolated(work / "compile", {**request, "action": "compile"}, timeout, deadline=deadline)
    result = dict(compiled, compile_worker_seconds=compiled["wall_seconds"], run_worker_seconds=None)
    if compiled["exit_code"] == 0:
        if time.perf_counter() >= deadline:
            ran = {**native_status(3, f"真机阶段总预算已耗尽（{timeout} 秒）"), "failure_kind": "timeout"}
        else:
            runtime = {k: request[k] for k in ("stage", "source_sha256", "bundle", "seed",
                                               "cases_fingerprint", "library", "outputs")}
            ran = _isolated(work / "run", {**runtime, "action": "run",
                           "verified_abi": compiled["verified_abi"]}, timeout, deadline=deadline)
        if ran.get("active_kernel_case") is not None and ran.get("failure_kind") in {"signal", "timeout"}:
            ran.update(kernel_failure={"case": ran["active_kernel_case"], "kind": ran["failure_kind"],
                                       "signal": ran.get("signal"), "probe": ran.get("active_kernel_probe")},
                       executed=True)
        result.update({k: v for k, v in ran.items() if k not in ("artifacts", "wall_seconds")})
        result["run_worker_seconds"] = ran.get("wall_seconds")
        result["artifacts"] = {**compiled["artifacts"], **ran["artifacts"],
                               "compile_worker_log": compiled["artifacts"]["worker_log"]}
        if "worker_log" in ran["artifacts"]:
            result["artifacts"]["run_worker_log"] = ran["artifacts"]["worker_log"]
    result["wall_seconds"] = round(time.perf_counter() - started, 6)
    evidence = work / "result.json"
    result["artifacts"]["result"] = str(evidence)
    _write_json(evidence, result)
    return result


def execute_mlir(trace_dir, case, out_dir, *, stages=MLIR_STAGES, seed=0, timeout=120,
                 mlir_opt=None, mlir_translate=None, clang=None, llvm_root=None,
                 opt_backend=None, buddy_opt=None, buddy_root=None, deterministic=False):
    """Run one or both MLIR checkpoints; never call tilelang.compile or a simulator."""
    if not stages or len(set(stages)) != len(stages) or any(s not in MLIR_STAGES for s in stages):
        raise InputError("真机阶段必须是非空、不重复的 03_mlir_linalg / 04_mlir_final")
    _validate_timeout(timeout)
    if not case or not Path(case).expanduser().is_file():
        raise InputError("真机模式需要存在的测试适配文件 case（包含 make_cases(seed)）")
    case = Path(case).expanduser().resolve()
    group = load_trace(trace_dir)
    out = output_path(out_dir, trace=group.root, adapter=case)
    tools, reason = _environment(mlir_opt=mlir_opt, mlir_translate=mlir_translate, clang=clang,
                                 llvm_root=llvm_root, opt_backend=opt_backend,
                                 buddy_opt=buddy_opt, buddy_root=buddy_root)
    if reason:
        return native_status(4, reason)

    started = time.perf_counter()
    reset_output(out)
    packet = out / "inputs"
    manifest = [s for s in group.stages if s["id"] in stages]
    adapter_sha = _sha(case)
    prepare = _isolated(out / "prepare", {
        "action": "prepare", "adapter": str(case), "adapter_sha256": adapter_sha,
        "bundle": str(packet), "seed": seed,
    }, timeout)
    if prepare["exit_code"] != 0:
        return prepare
    fingerprint = prepare["cases_fingerprint"]
    original = group.metadata.get("tir_objects", {}).get(STAGES[0])
    binding = None
    if original:
        data = (group.root / original["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != original["sha256"]:
            raise InputError("00 TIR 对象在 Trace 校验后改动")
        contract = out / "00_tir_contract.json"
        contract.write_bytes(data)
        binding = {**original, "file": str(contract)}
    sources = {}
    for record in manifest:
        stage = record["id"]
        source = out / f"{stage}.mlir"
        source.write_bytes(group.text[stage].encode("utf-8"))
        sources[stage] = {"source": str(source), "source_sha256": record["sha256"]}
    def launch(record):
        stage = record["id"]
        label = STAGE_LABELS[stage]
        work = out / label
        peer = next((spec for key, spec in sources.items() if key != stage), None)
        result = _execute_stage(work, {
            "stage": stage, **sources[stage], "peer": peer,
            "tools": tools, "bundle": str(packet), "seed": seed, "cases_fingerprint": fingerprint,
            "deterministic": deterministic,
            "library": str(work / f"stage{stage[:2]}_native.so"),
            "outputs": str(work / "outputs.npz"), "tir_contract": binding,
        }, timeout)
        result.update(stage=stage, source_sha256=record["sha256"], run_id=group.run_id)
        return label, result

    if len(manifest) == 1:
        results = dict([launch(manifest[0])])
    else:
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="mlir-native") as pool:
            results = dict(pool.map(launch, manifest))
    result = _aggregate(results)
    result.update(run_id=group.run_id, toolchain=tools, adapter_sha256=adapter_sha,
                  wall_seconds=round(time.perf_counter() - started, 6),
                  case_preparation=prepare, case_bundle=str(packet),
                  scope="真机比较终值；跨阶段差异按同一冻结用例、不同 MLIR 输入独立复现。")
    evidence = out / "native.json"
    result["artifacts"].update(mlir_native_report=str(evidence), native_case_bundle=str(packet))
    _write_json(evidence, result)
    return result


def _finish_request(native, checked, out):
    from .report import write_report

    code = next(c for c in (2, 3, 1, 4, 0) if c in (native["exit_code"], checked["exit_code"]))
    official = {k: checked[k] for k in ("tir_verification", "mlir_python_verification", "mlir_verification")
                if k in checked}
    checked.update(exit_code=code, tool_status=native_status(code)["tool_status"],
                   semantic_conclusion=native["semantic_conclusion"], native_execution=native,
                   official_verification=official, static_summary=checked["summary"],
                   summary=native.get("summary"),
                   diagnostics=[*native["diagnostics"], *checked["diagnostics"]],
                   artifacts=dict(native["artifacts"]))
    if out is not None:
        write_report(checked, out, native_run=True)
    return checked


def check_native_trace(trace, out, *, case, timeout, native_tools=None, **options):
    from . import _inspect

    out = output_path(out, trace=trace, adapter=case)
    checked = _inspect(trace, timeout=timeout, **{k: v for k, v in options.items() if k != "seed"})
    if checked["exit_code"] == 2:
        return checked
    if not case or not Path(case).expanduser().is_file():
        raise InputError("真机模式需要存在的测试适配文件 case（包含 make_cases(seed)）")
    reset_output(out)
    native = execute_mlir(trace, case, out / "mlir-native", seed=options.get("seed", 0),
                          timeout=timeout, mlir_opt=options.get("mlir_opt"), **(native_tools or {}))
    return _finish_request(native, checked, out)


def run_native_pipeline(adapter, out, *, timeout, native_tools=None, **options):
    from . import _inspect
    from .capture import export_trace

    out = output_path(out, adapter=adapter)
    if not Path(adapter).expanduser().is_file():
        raise InputError(f"适配文件不存在：{adapter}")
    _validate_timeout(timeout)
    trace = out / "trace"
    # Check the independent compiler before asking TileLang to build the
    # final artifact, so missing tools have the same result as check.
    _, reason = _environment(mlir_opt=options.get("mlir_opt"), **(native_tools or {}))
    if reason:
        return native_status(4, reason)
    reset_output(out)
    capture = export_trace(adapter, trace, timeout=timeout, native_seed=options.get("seed", 0))
    if capture["exit_code"] != 0:
        return capture
    capture = dict(capture)
    final = capture.pop("native_execution")
    mlir_result = execute_mlir(trace, adapter, out / "mlir-native", timeout=timeout,
                               seed=options.get("seed", 0), mlir_opt=options.get("mlir_opt"),
                               **(native_tools or {}))
    stages = mlir_result.get("stages")
    if stages is None:
        stages = {k: mlir_result for k in STAGE_LABELS.values()}
    combined = {**mlir_result, **_aggregate({**stages, "final_native": final}),
                "artifacts": {**capture["artifacts"], **mlir_result["artifacts"],
                              "final_native_report": final["artifacts"].get("native_report")}}
    checked = _inspect(trace, timeout=timeout, **{k: v for k, v in options.items() if k != "seed"})
    checked["capture"] = capture
    return _finish_request(combined, checked, out)
