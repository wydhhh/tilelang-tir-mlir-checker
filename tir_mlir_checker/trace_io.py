"""Read existing exports without executing TVMScript or extracting ZIPs."""
from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

STAGES = (
    "00_tir_initial", "01_tir_legalized", "02_tir_optimized",
    "03_mlir_linalg", "04_mlir_final",
)


class InputError(ValueError):
    """Missing, ambiguous, malformed, or integrity-inconsistent input."""


@dataclass
class TraceGroup:
    root: Path
    metadata: dict
    metadata_source: str | None
    run_id: str | None
    stages: list[dict]
    text: dict[str, str]

    def public(self):
        return {
            "root": str(self.root), "name": self.metadata.get("name", self.root.name),
            "run_id": self.run_id, "metadata_source": self.metadata_source,
            "config": self.metadata.get("config"), "metadata": self.metadata,
            "stages": self.stages,
        }


def _read_manifest(path, zipped=False):
    try:
        if zipped:
            with zipfile.ZipFile(path) as archive:
                entries = [info for info in archive.infolist() if info.filename == "manifest.json"]
                if len(entries) != 1 or entries[0].file_size > 16 * 1024 * 1024:
                    raise InputError(f"ZIP 中 manifest.json 缺失、重复或过大：{path}")
                value = json.loads(archive.read(entries[0]).decode("utf-8"))
        else:
            value = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(value, dict) or type(value.get("schema_version")) is not int
                or value.get("schema_version") != 1):
            raise InputError(f"仅支持 schema_version=1 的 manifest：{path}")
        return value
    except (OSError, UnicodeError, ValueError, zipfile.BadZipFile, RuntimeError) as exc:
        if isinstance(exc, InputError):
            raise
        raise InputError(f"无法读取清单 {path}：{exc}") from exc


def _read_metadata(root):
    direct = root / "manifest.json"
    if direct.exists():
        manifest = _read_manifest(direct)
        if "groups" in manifest:
            raise InputError("请指定一个算子组目录，而非整个批次目录")
        return manifest, root, str(direct), manifest.get("run_id")
    archive = root.parent / "验证与来源.zip"
    if archive.exists():
        manifest = _read_manifest(archive, zipped=True)
        groups = manifest.get("groups")
        if not isinstance(groups, list) or not all(isinstance(g, dict) for g in groups):
            raise InputError("批次 manifest.groups 格式错误")
        selected = [g for g in groups if g.get("name") == root.name]
        if len(selected) != 1:
            raise InputError(f"批次中无法唯一定位算子组：{root.name}")
        # Only metadata for this one group is exposed; historical execution is data.
        group = dict(selected[0])
        group["export_environment"] = manifest.get("environment")
        group["stage04_pipeline"] = manifest.get("stage04_pipeline")
        return group, root.parent, str(archive) + "!manifest.json", manifest.get("batch_id")
    return {}, root, None, None


def _metadata(root):
    # Historical manifests are useful when readable, but never gate IR text.
    try:
        return _read_metadata(root)
    except InputError:
        return {}, root, None, None


def _stage_index(entry):
    if not isinstance(entry, dict):
        raise InputError("阶段清单条目必须为对象")
    if "id" in entry:
        if entry["id"] not in STAGES:
            raise InputError(f"未知阶段 id：{entry['id']}")
        return STAGES.index(entry["id"])
    index = entry.get("stage")
    if type(index) is not int or not 0 <= index < len(STAGES):
        raise InputError(f"未知阶段编号：{index}")
    return index


def load_trace(trace_dir, *, only_stage=None):
    root = Path(trace_dir).expanduser().resolve()
    if not root.is_dir():
        raise InputError(f"Trace 目录不存在：{root}")
    metadata, base, source, run_id = _metadata(root)
    entries = metadata.get("stages")
    indexed = {}
    for entry in entries if isinstance(entries, list) else ():
        try:
            indexed.setdefault(_stage_index(entry), entry)
        except InputError:
            continue
    stages, text = [], {}
    for index, stage in enumerate(STAGES):
        if only_stage is not None and stage != only_stage:
            continue
        meta = indexed.get(index, {})
        candidates = [root / (stage + ext) for ext in
                      ((".tir", ".tvmscript") if index < 3 else (".mlir",))]
        relative = meta.get("file")
        declared = None
        if isinstance(relative, str) and not Path(relative).is_absolute():
            candidate = (base / relative).resolve()
            if candidate.is_relative_to(root) and candidate.is_file():
                declared = candidate
        existing = list(dict.fromkeys(p.resolve() for p in candidates if p.is_file()))
        if declared is None and len(existing) != 1:
            raise InputError(f"阶段缺失或同名文件有歧义：{stage}")
        path = declared or existing[0]
        if not path.is_relative_to(root):
            raise InputError(f"阶段路径越出所选算子目录：{path}")
        try:
            raw = path.read_bytes()
            value = raw.decode("utf-8")
        except (OSError, UnicodeError) as exc:
            raise InputError(f"阶段不可读：{stage}：{exc}") from exc
        if not value.strip():
            raise InputError(f"阶段为空：{stage}")
        actual = {"sha256": hashlib.sha256(raw).hexdigest(),
                  "bytes": len(raw), "lines": len(value.splitlines())}
        stages.append({"id": stage, "kind": "tir" if index < 3 else "mlir",
                       "file": str(path), **actual, "origin": meta.get("origin", meta.get("producer"))})
        text[stage] = value
    if only_stage is None:
        objects = metadata.pop("tir_objects", {})
        current = {record["id"]: record["sha256"] for record in stages[:3]}
        bound = {}
        for stage, entry in objects.items() if isinstance(objects, dict) else ():
            if (stage not in current or not isinstance(entry, dict)
                    or entry.get("file") != stage + "_object.json"
                    or entry.get("text_sha256") != current[stage]
                    or not isinstance(entry.get("tvm", {}), dict)):
                continue
            path = (root / entry["file"]).resolve()
            if not path.is_relative_to(root):
                continue
            try:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError:
                continue
            if digest == entry.get("sha256"):
                bound[stage] = entry
        if bound:
            metadata["tir_objects"] = bound
        if not isinstance(metadata.get("mlir_environment", {}), dict):
            metadata.pop("mlir_environment")
    return TraceGroup(root, metadata, source, run_id, stages, text)


def excerpt(trace_dir, stage, start=1, end=80):
    """Return current on-disk lines for Agent follow-up."""
    if not 1 <= start <= end or end - start >= 400:
        raise InputError("行号须为正且 start<=end，每次最多读取 400 行")
    if str(stage) not in {"00", "01", "02", "03", "04"}:
        raise InputError("stage 必须为 00、01、02、03 或 04")
    key = STAGES[int(stage)]
    group = load_trace(trace_dir, only_stage=key)
    record = group.stages[0]
    lines = group.text[key].splitlines()
    if start > len(lines):
        raise InputError(f"起始行超过文件总行数 {len(lines)}")
    return {"tool_status": "ok", "stage": key, "file": record["file"],
            "sha256": record["sha256"], "total_lines": len(lines),
            "lines": [{"line": i, "text": lines[i - 1]}
                      for i in range(start, min(end, len(lines)) + 1)]}
