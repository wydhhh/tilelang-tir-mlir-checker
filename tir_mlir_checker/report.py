"""Markdown and self-contained evidence for local structural and native checks."""
import hashlib
import json
from pathlib import Path
import zipfile

from .diagnostics import agent_diagnostics, diagnostic_text
from .naming import artifact_names, identify_operator
from .trace_io import InputError


def validate_report_dir(out_dir, trace_dir, *, allow_capture=False):
    out, root = (Path(p).expanduser().resolve() for p in (out_dir, trace_dir))
    if out.is_relative_to(root):
        raise InputError("报告目录不得位于输入 Trace 目录中")
    if out.exists() and not (allow_capture and out == root.parent and
                             root.name == 'trace' and set(out.iterdir()) == {root}):
        raise InputError(f"报告目录已存在，请选择新的目录：{out}")
    return out


def render_report(result):
    name = result['operator']['name']
    native = result.get("native_execution")
    lines = [f"# {name} 自动检查记录", "", "## 1. 检查结论", "",
             f"状态：`{result['tool_status']}`（退出码 {result['exit_code']}）。",
             f"数值结论：`{result['semantic_conclusion']}`。"
             if native else "仅完成请求的静态检查范围；未执行机器码。"]
    if native and native.get("attribution"):
        lines.extend(["", native["attribution"]])
    lines.extend(["", "## 2. 结构验证与真机结果", "",
                  "| 证据 | 状态 |", "|---|---|"])
    for key, label in (("tir_verification", "TVM SSA / well-formed"),
                       ("mlir_python_verification", "MLIR Python parse / verify"),
                       ("mlir_verification", "mlir-opt")):
        record = result.get(key, {})
        lines.append(f"| {label} | {record.get('status', 'not_requested')} |")
    if native:
        for stage, run in native.get("stages", {}).items():
            summary = run.get("summary") or {}
            count = f"；用例 {summary['matched_cases']}/{summary['cases']}" if "matched_cases" in summary else ""
            lines.append(f"| `{stage}` | {run['tool_status']}{count} |")
        lines.extend(["", "数值结果仅覆盖已执行用例及其参考与比较策略。"])
    lines.extend(["", "## 3. 问题定位与原始 IR", ""])
    diagnostics = diagnostic_text(agent_diagnostics(result)).strip()
    for message in result.get("diagnostics", ()):
        lines.append(f"- {message}")
    if diagnostics:
        lines.extend(["", "~~~text", diagnostics, "~~~"])
    lines.extend(["", "用 `show` 核对原始阶段和行号；阶段差异不能单独归因到某个 Pass。",
                  f"完整记录见[检查证据](<{artifact_names(name)['evidence']}>)。"])
    return "\n".join(lines) + "\n"


def _trace_evidence(result, archive):
    info = result["input"]
    root = Path(info["root"])
    stages = info.get("stages", [])
    if not stages:
        return
    manifest = {"schema_version": 1, "stages": [], "run_id": info.get("run_id")}
    for record in stages:
        path = Path(record['file'])
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise InputError("阶段文本在检查后发生变化")
        relative = path.relative_to(root).as_posix()
        manifest["stages"].append({key: record[key] for key in ('id', 'sha256', 'bytes', 'lines')}
                                  | {"file": relative})
        archive.writestr(f"trace/{relative}", data)
    for key in ("tir_objects", "mlir_environment"):
        if key in info.get("metadata", {}):
            manifest[key] = info["metadata"][key]
    for record in manifest.get("tir_objects", {}).values():
        path = root / record["file"]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise InputError("TIR 对象在检查后发生变化")
        archive.writestr(f"trace/{record['file']}", data)
    archive.writestr("trace/manifest.json", json.dumps(manifest, ensure_ascii=False))


def write_report(result, out_dir, *, native_run=False):
    out = (Path(out_dir).resolve() if native_run else
           validate_report_dir(out_dir, result["input"]["root"], allow_capture=True))
    result['operator'] = result.get('operator') or identify_operator(result)
    names = artifact_names(result['operator']['name'])
    result['report_naming'] = {'final_report': names['final_report'], 'final_title': names['final_report'][:-3]}
    out.mkdir(parents=True, exist_ok=True)
    paths = {key: str(out / names[key]) for key in ('report', 'evidence')}
    result["artifacts"] = {**result.get("artifacts", {}), **paths}
    result["agent_diagnostics"] = agent_diagnostics(result)
    payload = {k: v for k, v in result.items() if k != "facts"}
    payload["facts_member"] = "facts.json"
    with zipfile.ZipFile(paths["evidence"], "x", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("result.json", json.dumps(payload, ensure_ascii=False, indent=2))
        archive.writestr("facts.json", json.dumps(result["facts"], ensure_ascii=False, indent=2))
        archive.writestr("diagnostics.txt", diagnostic_text(result["agent_diagnostics"]))
        _trace_evidence(result, archive)
        if native_run:
            for folder in (out / "mlir-native", out / "trace"):
                for file in sorted(folder.rglob("*")):
                    if (file.is_file() and not file.is_symlink() and file.resolve().is_relative_to(out)
                            and (folder.name == "mlir-native" or file.name in {"native.json", "native-outputs.npz", "采集证据.zip"})
                            and file.suffix in {".json", ".jsonl", ".npz", ".log", ".zip"}):
                        archive.write(file, "native/" + file.relative_to(out).as_posix())
    with Path(paths["report"]).open("x", encoding="utf-8") as target:
        target.write(render_report(result))
