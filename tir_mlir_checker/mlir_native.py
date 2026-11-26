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
from .trace_io import InputError, STAGES, load_trace


MLIR_STAGES = STAGES[3:]
EXECUTION_MODES = ("ir", "native", "hybrid")
STAGE_LABELS = dict(zip(MLIR_STAGES, ("03_native", "04_native")))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def _toolchain(*, mlir_opt=None, mlir_translate=None, clang=None, llvm_root=None):
    root = llvm_root or os.getenv("TIR_MLIR_LLVM_ROOT") or os.getenv("TILELANG_RISCV_LLVM_ROOT")
    opt = mlir_opt or os.getenv("TIR_MLIR_MLIR_OPT") or (str(Path(root) / "bin/mlir-opt") if root else "mlir-opt")
    found = shutil.which(os.path.expanduser(opt))
    if not found:
        return {}, f"找不到 mlir-opt：{opt}"
    # Keep the selected bin directory; individual binaries may be symlinks
    # into a different tree with a different runtime.
    bindir = Path(found).absolute().parent
    tools = {"mlir-opt": str(Path(found).absolute())}
    for key, explicit, override in (("mlir-translate", mlir_translate, "TIR_MLIR_MLIR_TRANSLATE"),
                                    ("clang", clang, "TIR_MLIR_CLANG")):
        name = explicit or os.getenv(override) or str(bindir / key)
        found = shutil.which(os.path.expanduser(name))
        if not found:
            return {}, f"找不到 {key}：{name}"
        tools[key] = str(Path(found).absolute())
    runtime = Path(llvm_root or os.getenv("TIR_MLIR_LLVM_ROOT") or bindir.parent).expanduser()
    tools["runtime_lib"] = str(runtime.absolute() / "lib")
    for lib in ("libmlir_c_runner_utils.so", "libmlir_runner_utils.so"):
        if not (Path(tools["runtime_lib"]) / lib).is_file():
            return {}, f"找不到编译运行库：{Path(tools['runtime_lib']) / lib}"
    # libgen uses llc for .o/.s only. Record availability; the .so path uses clang.
    tools["llc"] = shutil.which(str(bindir / "llc"))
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
                 mlir_opt=None, mlir_translate=None, clang=None, llvm_root=None):
    """Run one or both MLIR checkpoints; never call tilelang.compile or a simulator."""
    if not stages or len(set(stages)) != len(stages) or any(s not in MLIR_STAGES for s in stages):
        raise InputError("真机阶段必须是非空、不重复的 03_mlir_linalg / 04_mlir_final")
    _validate_timeout(timeout)
    if not case or not Path(case).expanduser().is_file():
        raise InputError("真机模式需要存在的测试适配文件 case（包含 make_cases(seed)）")
    case = Path(case).expanduser().resolve()
    group = load_trace(trace_dir)
    if not group.metadata_source or any("sha256" not in s["verified_fields"] for s in group.stages):
        raise InputError("真机模式要求五阶段均有 manifest SHA-256，并全部通过校验")
    out = Path(out_dir).expanduser().resolve()
    if out.is_relative_to(group.root) or out.exists():
        raise InputError("真机输出必须是 Trace 之外的新目录")
    tools, reason = _environment(mlir_opt=mlir_opt, mlir_translate=mlir_translate, clang=clang, llvm_root=llvm_root)
    if reason:
        return native_status(4, reason)

    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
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


def _replay_case(native):
    """Pick the first counterexample at the earliest failing native stage."""
    for label in (*STAGE_LABELS.values(), "final_native"):
        stage = native["stages"].get(label, {})
        if stage.get("exit_code") == 1:
            for test in stage.get("tests", ()):
                if not test["match"]:
                    return test["case"]
    return None


def _finish_request(native, trace, out, *, mode, timeout, options):
    from . import check
    from .cli import _response

    response = {**native, "execution_mode": mode, "native_execution": native,
                "ir_check": None, "official_verification": {}}
    if "stages" not in native:
        return response
    wants_replay = mode == "hybrid" and native["exit_code"] == 1
    replay_name = _replay_case(native) if wants_replay else None
    expected = native.get("case_preparation", {}).get("case_fingerprints", {}).get(replay_name)
    bundle = native.get("case_bundle")
    replay = None
    if bundle and expected:
        replay = Path(bundle).parent / "replay.py"
        replay.write_text("from tir_mlir_checker.mlir_native_worker import read_cases\n"
                          "def make_cases(seed):\n"
                          f"    cases = read_cases({bundle!r}, {native['cases_fingerprint']!r})\n"
                          f"    return [case for case in cases if case.name == {replay_name!r}]\n",
                          encoding="utf-8")
    verification_started = time.perf_counter()
    checked = check(trace, out_dir=out / "ir-check", dynamic=bool(replay),
                    case=str(replay) if replay else None, timeout=timeout, **options)
    ir = _response(checked)
    ir["wall_seconds"] = round(time.perf_counter() - verification_started, 6)
    official = {k: checked[k] for k in ("tir_verification", "mlir_python_verification", "mlir_verification")
                if k in checked}
    ir.update(official)
    response.update(ir_check=ir, official_verification=official,
                    artifacts={**native["artifacts"], **ir["artifacts"]})
    if replay:
        case_binding = checked["dynamic"].get("cases_fingerprint")
        observed = {s["id"]: s["sha256"] for s in ir["ir"]}
        trace_bound = all(observed.get(s["stage"]) == s["source_sha256"]
                          for k, s in native["stages"].items() if k in STAGE_LABELS.values())
        response["artifacts"]["replay_adapter"] = str(replay)
        ir["native_replay_cases"] = [replay_name]
        ir["native_replay_binding"] = "matched" if case_binding == expected and trace_bound else "not_confirmed"
        if ir["native_replay_binding"] != "matched":
            response["diagnostics"] = [*native["diagnostics"], "IR 回放未确认与真机输入/快照绑定，不能据此定位。"]
        # Replay is a diagnostic aid. Its budget or support cannot erase a
        # counterexample already observed on native hardware.
        return response
    if wants_replay:
        ir["native_replay_binding"] = "not_confirmed"
        response["diagnostics"] = [*native["diagnostics"], "缺少可核验的失败用例，未启动 IR 回放。"]
        return response
    code = next(c for c in (2, 3, 1, 4, 0) if c in (native["exit_code"], ir["exit_code"]))
    response.update(exit_code=code, tool_status=native_status(code)["tool_status"],
                    diagnostics=native["diagnostics"] + ir["diagnostics"])
    return response


def check_native_trace(trace, out, *, case, mode, timeout, native_tools=None, **options):
    out = Path(out).expanduser().resolve()
    if out.exists() or out.is_relative_to(Path(trace).expanduser().resolve()):
        raise InputError("真机输出必须是 Trace 之外的新目录")
    native = execute_mlir(trace, case, out / "mlir-native", seed=options.get("seed", 0),
                          timeout=timeout, mlir_opt=options.get("mlir_opt"), **(native_tools or {}))
    return _finish_request(native, trace, out, mode=mode, timeout=timeout, options=options)


def run_native_pipeline(adapter, out, *, mode, timeout, native_tools=None, **options):
    from .capture import export_trace

    out = Path(out).expanduser().resolve()
    if out.exists():
        raise InputError("运行目录必须不存在")
    if not Path(adapter).expanduser().is_file():
        raise InputError(f"适配文件不存在：{adapter}")
    _validate_timeout(timeout)
    trace = out / "trace"
    # Check the independent compiler before asking TileLang to build the
    # final artifact, so missing tools have the same result as check.
    _, reason = _environment(mlir_opt=options.get("mlir_opt"), **(native_tools or {}))
    if reason:
        return _finish_request(native_status(4, reason), trace, out, mode=mode, timeout=timeout, options=options)
    capture = export_trace(adapter, trace, timeout=timeout, native_seed=options.get("seed", 0))
    if capture["exit_code"] != 0:
        return {**capture, "execution_mode": mode}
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
    return {**_finish_request(combined, trace, out, mode=mode, timeout=timeout, options=options),
            "capture": capture}
