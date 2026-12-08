"""Local RV64 counterexample diagnosis; no interpreter or remote services."""
from collections import defaultdict, deque
import difflib
from hashlib import sha256
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import time

from .mlir_native import _execute_stage, _validate_timeout, _write_json, execute_mlir
from .output import output_path, reset_output
from .trace_io import InputError, STAGES, load_trace

# TileLang 57c548cc, libgen.py::_PRE_LOW_PRECISION_LEGALIZATION_PASSES.
DEFAULT_PASSES = ("canonicalize", "cse", "func.func(convert-linalg-to-loops)", "canonicalize", "cse")
_SSA = r"%[\w.$-]+(?:#[0-9]+)?"
_OP = r"[\w]+\.[\w.]+"
_RESULT = rf"{_SSA}(?::[0-9]+)?"
_OP_LINE = re.compile(rf'^\s*(?:(?P<defs>{_RESULT}(?:\s*,\s*{_RESULT})*)\s*=\s*)?'
                      rf'(?P<quote>")?(?P<op>{_OP})(?(quote)")(?=\s|\(|$)')
_ALIAS = {"memref.subview", "memref.reinterpret_cast", "memref.cast",
          "memref.collapse_shape", "memref.expand_shape"}
# Ignore strings and line comments when recognizing scopes and operands.
_LEXICAL = re.compile(r'"(?:[^"\\]|\\.)*"|//[^\n]*')


def _masked(line):
    return _LEXICAL.sub(lambda m: " " * len(m[0]), line)


def _arguments(text):
    # Match declarations, not calls. Require exactly one printed function.
    funcs = list(re.finditer(r'(?m)^\s*func\.func\s+(?:(?:private|public|nested)\s+)?'
                             r'@(?:[\w.$-]+|"[^"]+")\s*\(', text))
    if len(funcs) != 1:
        return []
    start = funcs[0].end()
    depth = 1
    for pos, ch in enumerate(_masked(text[start:]), start):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return re.findall(rf"({_SSA})\s*:", _masked(text[start:pos]))
    return []


# Representative entries from 02-RISC-V后端降级规则清单.csv (57c548cc).
_RULES = {
    "memref.store": ("tir.BufferStore", "L11981–L12058"),
    "memref.load": ("tir.BufferLoad", "L12505–L12541"),
    "scf.if": ("tir.Select / tir.if_then_else", "L8028–L8054"),
    "arith.cmpi": ("tir.Select 条件转换（候选）", "L6496–L6523"),
    "arith.select": ("tir.Select（generic region）", "L1468–L1471 / L2015–L2025"),
}
_LOC = re.compile(r'\bloc\((.*)\)\s*$')


def backward_slice_mlir(text, output_arg_index, *, max_ops=512, details=None):
    """Bounded conservative slice of pretty-printed MLIR, with memory and region edges.

    Buffer edges are may-dependences, without index or reaching-store proofs.
    The result is a list of candidates, not proof of causality.
    """
    if details is not None:
        details["slice_truncated"] = len(text) > 8 * 1024 * 1024 or max_ops <= 0
    args = _arguments(text) if len(text) <= 8 * 1024 * 1024 else []
    if (output_arg_index is not None and not 0 <= output_arg_index < len(args)) or not args or max_ops <= 0:
        return []
    # (scope, SSA name) identities avoid merging reused names in sibling regions.
    scopes = [({}, None)]
    stack = [0]
    operations, yields, writes, aliases = {}, defaultdict(list), defaultdict(list), defaultdict(set)
    outputs = [("arg", args[output_arg_index])] if output_arg_index is not None else [("arg", a) for a in args]
    # MLIR's printer may wrap an op across lines. Keep its starting line as provenance.
    lines = text.splitlines()

    def resolve(name):
        for scope in reversed(stack):
            if name in scopes[scope][0]:
                return scopes[scope][0][name]
        return ("arg", name) if name in args else None

    pending = None
    for line, raw in enumerate(lines, 1):
        body = _masked(raw)
        leading = len(body.lstrip()) if body.strip() else 0
        clad = body[leading:]
        closed = None
        while clad.startswith("}"):
            if len(stack) > 1:
                closed = scopes[stack.pop()][1]
            clad = clad[1:].lstrip()
        match = _OP_LINE.match(raw)
        inherited = scopes[stack[-1]][1]
        declarations = []
        op_line = None
        if match:
            op = match["op"]
            rest = body[match.end():]
            # Named SSA definitions on the LHS bind after resolving the operands.
            declarations = re.findall(_SSA, (match["defs"] or ""))
            bound = set(re.findall(rf"({_SSA})\s*=", rest)) if op.startswith("scf.") else set()
            if op in {"scf.parallel", "scf.forall"}:
                if ivs := re.match(r"\s*\(([^)]*)\)", rest):
                    bound.update(re.findall(_SSA, ivs[1]))
            # Multi-line generic ins/outs clauses belong to the same operation.
            if op.startswith("linalg."):
                for next_line in lines[line:line + 16]:
                    stripped = _masked(next_line).strip()
                    if not stripped.startswith(("ins(", "outs(")):
                        break
                    rest += " " + stripped
            tokens = re.findall(_SSA, rest)
            refs = [resolve(t) for t in tokens if t not in bound]
            operations[line] = (op, raw.strip(), refs, inherited)
            op_line = line
            if op.endswith(".yield") and inherited is not None:
                yields[inherited].append(line)
            sink = []
            if op in {"memref.store", "affine.store", "memref.atomic_rmw", "memref.copy",
                      "vector.store", "vector.transfer_write"} and len(refs) >= 2:
                sink = refs[1:2]
            elif op.startswith("linalg."):
                for clause in re.findall(r"\bouts\(([^)]*)\)", rest):
                    sink.extend(resolve(t) for t in re.findall(_SSA, clause.split(":", 1)[0]))
            for ref in sink:
                if ref is not None:
                    writes[ref].append(line)
            for name in declarations:
                scopes[stack[-1]][0][name] = line
                # A result group such as %0:2 is used as %0#0 and %0#1.
                count = re.search(re.escape(name) + r":([0-9]+)", match["defs"] or "")
                if count and len(count[1]) < 4:
                    for n in range(int(count[1])):
                        scopes[stack[-1]][0][f"{name}#{n}"] = line
            if declarations and op in _ALIAS and refs and refs[0] is not None:
                aliases[line].add(refs[0])
                aliases[refs[0]].add(line)
            pending = (line, bound) if op.startswith("linalg.") else None
        elif clad.startswith("^"):
            for name in re.findall(rf"({_SSA})\s*:", clad):
                scopes[stack[-1]][0][name] = inherited
        # Braces in attributes are balanced within ordinary pretty-printed ops.
        # A leading close has already popped the prior region (including } else {).
        opened = clad.count("{") - clad.count("}")
        if opened > 0:
            owner = op_line if op_line is not None else closed
            if owner is None and pending is not None:
                owner = pending[0]
            for _ in range(opened):
                scopes.append(({name: owner for name in (bound if op_line is not None else ())}, owner))
                stack.append(len(scopes) - 1)
            pending = None
        elif opened < 0:
            for _ in range(min(-opened, len(stack) - 1)):
                stack.pop()

    def buffers(ref):
        seen, queue = {ref}, [ref]
        for value in queue:
            for other in aliases[value]:
                if other not in seen:
                    seen.add(other)
                    queue.append(other)
        return seen

    roots = sorted({line for output in outputs for alias in buffers(output) for line in writes[alias]})
    queue = deque((line, "output_write") for line in roots)
    roles = {}
    while queue and len(roles) < max_ops:
        line, role = queue.popleft()
        if line in roles or line not in operations:
            continue
        roles[line] = role
        op, _, deps, owner = operations[line]
        queue.extend((ref, "ssa_dependency") for ref in deps if isinstance(ref, int))
        if owner is not None and operations[owner][0] != "func.func":
            queue.append((owner, "region_control"))
        queue.extend((ref, "region_yield") for ref in yields[line])
        read_pos = {"memref.load": 0, "affine.load": 0, "vector.load": 0, "vector.transfer_read": 0,
                    "memref.copy": 0, "memref.atomic_rmw": 1}.get(op)
        if read_pos is not None and len(deps) > read_pos and deps[read_pos] is not None:
            queue.extend((store, "buffer_write") for alias in sorted(buffers(deps[read_pos]), key=str)
                         for store in writes[alias])
        if op.startswith("linalg."):
            queue.extend((store, "buffer_write") for ref in deps if ref is not None
                         for alias in sorted(buffers(ref), key=str) for store in writes[alias])
    if details is not None:
        details["slice_truncated"] = any(line in operations and line not in roles for line, _ in queue)
    locations = dict(re.findall(r"(?m)^\s*(#loc[\w.]*)\s*=\s*(loc\(.*\))\s*$", text))
    result = []
    for line in sorted(roles):
        op, source, *_ = operations[line]
        item = {"line": line, "op": op, "text": source, "role": roles[line]}
        if match := _LOC.search(source):
            item["loc"] = locations.get(match[1], "loc(" + match[1] + ")")
        if op in _RULES:
            tir, lines = _RULES[op]
            item["lowering_hint"] = {"tir": tir, "source": f"codegen_riscv.cc:{lines}"}
        result.append(item)
    return result


def parse_passes(value):
    """Split top-level commas, preserving nested pass managers and options."""
    if value is None:
        return DEFAULT_PASSES
    stack, result = [], []
    start = 0
    pairs = {")": "(", "}": "{", "]": "["}
    # A deliberately small syntax: no pipeline root, file/command arguments, or quotes.
    if len(value) > 4096 or not re.fullmatch(r"[-\w.(),{}\[\]=+ :]+", value, re.ASCII):
        raise InputError("无效的 --passes")
    for i, ch in enumerate(value):
        if ch in pairs.values():
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                raise InputError("--passes 的括号不匹配")
        elif ch == "," and not stack:
            result.append(value[start:i].strip())
            start = i + 1
    result.append(value[start:].strip())
    if stack or not 1 <= len(result) <= 32 or any(not re.fullmatch(r"[a-zA-Z][\w.-]*(?:\(.*\)|\{.*\})?", p)
                                                  or p.startswith("builtin.module(") for p in result):
        raise InputError("--passes 需要 1–32 个逗号分隔的 Pass 或嵌套 Pass 管理器")
    return tuple(result)


def _changes(before, after):
    def operations(lines, start, end, side):
        for offset in range(start, end):
            match = _OP_LINE.match(lines[offset])
            if match:
                yield {"side": side, "line": offset + 1, "op": match["op"], "text": lines[offset].strip()}
    a, b = before.splitlines(), after.splitlines()
    return [op for tag, i, j, k, l in difflib.SequenceMatcher(None, a, b).get_opcodes() if tag != "equal"
            for op in (*operations(a, i, j, "before"), *operations(b, k, l, "after"))]


def bisect_mlir_passes(passes, evaluate, out):
    """Bisect to a witnessed adjacent transition, assuming monotonic prefix behavior.

    evaluate(n) returns (IR text, evidence dict with status match/mismatch/error).
    """
    out = Path(out)
    probes, trajectory = {}, []
    result = {"bisect_status": "inconclusive", "passes": list(passes), "trajectory": trajectory,
              "culprit_pass": None, "changed_ops": [], "artifacts": {}}

    def probe(n, phase):
        if n not in probes:
            text, evidence = evaluate(n)
            probes[n] = text, evidence["status"]
            trajectory.append({**evidence, "prefix": n, "phase": phase})
        return probes[n][1]

    def inconclusive(reason):
        return {**result, "reason": reason}

    lo, hi = 0, len(passes)
    zero = probe(lo, "endpoint")
    if zero != "match":
        return inconclusive("前缀 0 已失败" if zero == "mismatch" else "前缀 0 无法完成真机验证")
    full = probe(hi, "endpoint")
    if full != "mismatch":
        return inconclusive("全 Pass 后仍通过，与原始 04 不一致" if full == "match"
                            else "全 Pass 未能复现原始 04 的首个差异")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        state = probe(mid, "bisect")
        if state == "match":
            lo = mid
        elif state == "mismatch":
            hi = mid
        else:
            return inconclusive(f"前缀 {mid} 无法完成真机验证")
    before, after = probes[lo][0], probes[hi][0]
    paths = {name: out / file for name, file in (("before_pass", "before_pass.mlir"),
             ("after_pass", "after_pass.mlir"), ("pass_diff", "pass_diff.patch"))}
    paths["before_pass"].write_text(before, encoding="utf-8")
    paths["after_pass"].write_text(after, encoding="utf-8")
    paths["pass_diff"].write_text("\n".join(difflib.unified_diff(
        before.splitlines(), after.splitlines(), "before_pass.mlir", "after_pass.mlir", lineterm="")) + "\n",
        encoding="utf-8")
    return {**result, "bisect_status": "localized", "culprit_pass": passes[hi - 1],
            "culprit_pass_index": hi, "scope": "已实测相邻前缀；未检查是否存在其他跃迁。", "changed_ops": _changes(before, after),
            "artifacts": {k: str(v) for k, v in paths.items()}}


def _run_prefix(source, target, passes, opt, timeout):
    command = [opt, "--mlir-disable-threading",
               "--pass-pipeline=builtin.module(" + ",".join(passes) + ")",
               str(source), "-o", str(target)]
    log = target.with_suffix(".log")
    with log.open("wb") as stream:
        proc = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            code = None
    return {"argv": command, "returncode": code, "log": str(log)}


def _first_failure(stage):
    if failure := stage.get("kernel_failure"):
        return {**failure, "output_arg_index": None, "index": None}
    item = next((item for item in stage.get("tests", ()) if not item["match"]), {})
    return {"case": item.get("case"), "output_arg_index": item.get("output"),
            "index": None, **(item.get("first_difference") or {"reason": item.get("reason", "未知差异")})}


def _same_failure(a, b):
    if a.get("kind") or b.get("kind"):
        return all(a.get(k) == b.get(k) for k in ("case", "kind", "signal", "probe"))
    if not all(a.get(k) == b.get(k) for k in ("case", "output_arg_index", "index")):
        return False
    return a["index"] is not None or a.get("reason") == b.get("reason")


def _prefix_evaluator(out, trace, native, case, counterexample, passes, seed, timeout):
    from .mlir_native_worker import write_cases

    work = out / "prefixes"
    work.mkdir()
    packet = work / "inputs"
    fingerprint = write_cases(packet, [case])
    start = out / "native" / (STAGES[3] + ".mlir")
    original = out / "native" / "00_tir_contract.json"
    binding = None
    if original.is_file():
        binding = {**trace.metadata["tir_objects"][STAGES[0]],
                   "file": str(original)}
    tools = native["toolchain"]

    def evaluate(count):
        prefix = work / f"prefix-{count:02}"
        prefix.mkdir()
        source = prefix / "input.mlir"
        evidence = {"ir": str(source)}
        if count:
            evidence["mlir_opt"] = _run_prefix(start, source, passes[:count], tools["mlir-opt"], timeout)
            if evidence["mlir_opt"]["returncode"] != 0:
                return "", {**evidence, "status": "error", "exit_code": 3}
        else:
            shutil.copyfile(start, source)
        raw = source.read_bytes()
        # Every prefix uses the same minimal 03 lowering as prefix zero. This
        # makes prefixes that still contain linalg executable without adding CSE.
        stage = _execute_stage(prefix / "native", {
            "stage": STAGES[3], "source": str(source), "source_sha256": sha256(raw).hexdigest(),
            "tools": tools, "bundle": str(packet), "seed": seed, "cases_fingerprint": fingerprint,
            "library": str(prefix / "kernel.so"), "outputs": str(prefix / "outputs.npz"),
            "tir_contract": binding, "deterministic": True,
        }, timeout)
        code = stage["exit_code"]
        evidence.update(exit_code=code, native_result=stage["artifacts"]["result"],
                        status={0: "match", 1: "mismatch"}.get(code, "error"))
        if code == 1 or stage.get("kernel_failure"):
            evidence["status"] = "mismatch"
            evidence["counterexample"] = _first_failure(stage)
            same = _same_failure(evidence["counterexample"], counterexample)
            evidence["reproduces_first_difference"] = same
            # A different mismatch cannot establish the transition that we are
            # diagnosing. Keep zero as mismatch regardless of its fingerprint.
            if count and not same:
                evidence["status"] = "different_mismatch"
        return raw.decode("utf-8"), evidence

    return evaluate


def _write_diagnosis(result, out):
    paths = {"diagnosis_json": str(out / "diagnosis.json"), "diagnosis_md": str(out / "diagnosis.md")}
    result["artifacts"].update(paths)
    _write_json(out / "diagnosis.json", result)
    lines = ["# RV64 真机诊断", "", f"状态：`{result['diagnosis_status']}`",
             f"出错阶段：`{result['failing_stage'] or '—'}`",
             f"区间：{result['attribution'] or '—'}", ""]
    lines.extend(result["diagnostics"])
    lines += ["", "覆盖范围：仅检查 03_native / 04_native；未覆盖 final_native。完整产物另用 run 检查。"]
    if item := result["first_counterexample"]:
        lines.append(f"首个故障：{item.get('case') or '未知用例'}，输出参数 {item.get('output_arg_index')}。")
        if item.get("actual") and item.get("expected"):
            lines.append(f"坐标 {item.get('index')}，实测 {item['actual'].get('value')}，参考 {item['expected'].get('value')}。")
        else:
            lines.append(str(item.get("signal") or item.get("kind") or item.get("reason") or "无数值坐标。"))
    bisect = result["pass_bisect"]
    lines += ["", f"Pass 二分：`{bisect['bisect_status']}`。{bisect.get('reason', '')}"]
    if bisect.get("culprit_pass"):
        lines.append(f"二分命中的通过→失败 Pass：`{bisect['culprit_pass']}`。"
                     "见 [IR Diff](pass_diff.patch)。")
    if result["slice_truncated"]:
        lines.append("反向切片已截断，仅列出预算内的候选。")
    if result["backward_slice"]:
        lines += ["", "静态反向切片（候选 OP，按原始行号排序）：", "",
                  *[f"- L{s['line']} `{s['op']}` ({s['role']})"
                    + (f"；{s['loc']}" if 'loc' in s else "")
                    + (f"；参考 {s['lowering_hint']['tir']}（{s['lowering_hint']['source']}）"
                       if 'lowering_hint' in s else "") for s in result["backward_slice"]]]
        lines += ["", f"切片来源：`{result['slice_source']}`。", "",
                  f"回查原始阶段：`{result.get('show_command', 'show')}`。"]
    (out / "diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def diagnose(trace_dir, case, out_dir, *, passes=None, seed=0, timeout=120, **tools):
    """Return exit 1 for observed mismatch, including an inconclusive localization."""
    started = time.perf_counter()
    out = output_path(out_dir, trace=trace_dir, adapter=case)
    reset_output(out)
    result = {"schema_version": 1, "failing_stage": None, "attribution": None,
              "first_counterexample": None, "backward_slice": [], "slice_source": None, "artifacts": {},
              "slice_truncated": False, "final_native": {"status": "not_checked"},
              "pass_bisect": {"bisect_status": "not_run"}, "tools": {"mlir_reduce_available": False}}
    try:
        passes = parse_passes(passes)
        _validate_timeout(timeout)
        trace = load_trace(trace_dir)
        native = execute_mlir(trace.root, case, out / "native", seed=seed, timeout=timeout,
                              deterministic=True, **tools)
        code = native["exit_code"]
        result.update(status=native["tool_status"], exit_code=code,
                      diagnosis_status={0: "no_difference", 1: "counterexample",
                                        2: "input_error", 3: "tool_error", 4: "unsupported"}[code],
                      artifacts=dict(native["artifacts"]), diagnostics=native["diagnostics"])
        opt = native.get("toolchain", {}).get("mlir-opt")
        result["tools"]["opt_backend"] = native.get("toolchain", {}).get("opt_backend")
        result["tools"]["mlir_opt"] = opt
        if opt:
            result["tools"]["mlir_reduce_available"] = shutil.which(str(Path(opt).parent / "mlir-reduce")) is not None
        stages = native.get("stages", {})
        failed_stages = [label for label, stage in stages.items() if stage["exit_code"] == 1 or stage.get("kernel_failure")]
        if failed_stages and native.get("failure_kind") != "case_binding":
            from .case_bundle import save_frozen_cases
            from .mlir_native_worker import read_cases

            label = min(failed_stages)
            index = 3 if label == "03_native" else 4
            point = _first_failure(stages[label])
            result.update(failing_stage=label, first_counterexample=point)
            runtime = stages[label].get("kernel_failure")
            if runtime:
                result.update(status="kernel_failure", diagnosis_status="kernel_failure", exit_code=3)
            fingerprint = native.get("cases_fingerprint") or native.get("case_preparation", {}).get("cases_fingerprint")
            cases = read_cases(native["case_bundle"], fingerprint)
            failed = next(c for c in cases if c.name == point["case"])
            minimal = out / "counterexample"
            save_frozen_cases(minimal, [failed], metadata={
                "seed": seed, "operator": trace.root.name, "generator": "tir-mlir-check diagnose",
                "mutakernel_commit": "not_applicable", "policies": {failed.name: "frozen_native_counterexample"},
            })
            result["artifacts"]["counterexample_adapter"] = str(minimal / "adapter.py")
            source = out / "native" / (STAGES[index] + ".mlir")
            if index == 3:
                result["attribution"] = ("00→02→03：前端或 TIR→MLIR 区间；03 内核运行失败。" if runtime else
                                         "00→02→03：前端或 TIR→MLIR 区间；03 已与独立参考不符。")
                result["pass_bisect"]["reason"] = "03 已失败，跳过 03→04 Pass 二分。"
            elif stages["03_native"]["exit_code"] == 0:
                result["attribution"] = "03→04：03 通过，04 内核运行失败。" if runtime else "03→04：03 通过，04 与独立参考不符。"
                bisect = bisect_mlir_passes(passes, _prefix_evaluator(
                    out, trace, native, failed, point, passes, seed, timeout), out)
                result["pass_bisect"] = bisect
                result["artifacts"].update(bisect["artifacts"])
                if bisect["bisect_status"] == "localized":
                    source = Path(bisect["artifacts"]["after_pass"])
                elif any(p.get("status") == "error" and p.get("exit_code") == 3 for p in bisect["trajectory"]):
                    result.update(exit_code=3, status="tool_error", diagnosis_status="tool_error")
            else:
                result["attribution"] = "04 已失败；03 未完成验证，无法确定差异从何时开始。"
                result["pass_bisect"] = {"bisect_status": "inconclusive", "reason": "缺少通过的 03 基线"}
            result["slice_source"] = str(source)
            result["backward_slice"] = backward_slice_mlir(source.read_text(encoding="utf-8"), point["output_arg_index"], details=result)
            result["slice_scope"] = "静态候选；内存边为可能依赖，未证明索引相同或某个 OP 为根因。"
            if not result["backward_slice"]:
                result["diagnostics"] = [*result["diagnostics"], "未找到可识别的输出写回；没有切片证据。"]
            original_source = source.name == STAGES[index] + ".mlir"
            original_slice = result["backward_slice"] if original_source else backward_slice_mlir(
                (out / "native" / (STAGES[index] + ".mlir")).read_text(encoding="utf-8"), point["output_arg_index"])
            preferred = next((op for op in original_slice if op["role"] == "output_write"), None)
            line = preferred["line"] if preferred else 1
            result["show_command"] = (f"tir-mlir-check show --trace {shlex.quote(str(trace.root))} --stage {index:02} "
                                      f"--start {max(1, line - 8)} --end {line + 8}")
    except InputError as exc:
        result.update(status="input_error", diagnosis_status="input_error", exit_code=2,
                      diagnostics=[str(exc)])
    except Exception as exc:
        result.update(status="tool_error", diagnosis_status="tool_error", exit_code=3,
                      diagnostics=[f"{type(exc).__name__}: {exc}"])
    result["wall_seconds"] = round(time.perf_counter() - started, 6)
    return _write_diagnosis(result, out)
