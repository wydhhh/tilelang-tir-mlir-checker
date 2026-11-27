"""Manage replaceable output directories without deleting command inputs."""
from pathlib import Path
import shutil

from .trace_io import InputError


def output_path(out_dir, *, trace=None, adapter=None):
    path = Path(out_dir).expanduser()
    out = path.resolve()
    if trace is not None:
        source = Path(trace).expanduser().resolve()
        if out.is_relative_to(source) or source.is_relative_to(out):
            raise InputError("输出目录不能与输入 Trace 重叠")
    if adapter is not None and Path(adapter).expanduser().resolve().is_relative_to(out):
        raise InputError("输出目录不能包含输入适配器")
    if Path.cwd().is_relative_to(out) or out == Path.home().resolve():
        raise InputError("不能覆盖工作目录、其上级或用户主目录")
    if path.is_symlink() or (out.exists() and not out.is_dir()):
        raise InputError(f"输出路径必须是普通目录：{path}")
    return out


MARKER = ".tir-mlir-check-output"


def reset_output(out):
    """Replace a validated output directory with an empty one."""
    out = output_path(out)
    if out.exists() and any(out.iterdir()):
        marker = out / MARKER
        if marker.is_symlink() or not marker.is_file():
            raise InputError(f"拒绝覆盖非工具输出的非空目录：{out}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).touch()
