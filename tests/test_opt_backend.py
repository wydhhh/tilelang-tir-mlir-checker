from pathlib import Path

import pytest

from tir_mlir_checker import mlir_native as native


def _exe(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _llvm_root(base):
    root = base / "llvm" / "build"
    for name in ("mlir-opt", "mlir-translate", "clang", "llc"):
        _exe(root / "bin" / name)
    lib = root / "lib"
    lib.mkdir(parents=True)
    for name in ("libmlir_c_runner_utils.so", "libmlir_runner_utils.so"):
        (lib / name).write_bytes(b"")
    return root


def _buddy_root(base):
    root = base / "buddy-mlir" / "build"
    _exe(root / "bin" / "buddy-opt")
    return root


def test_default_backend_is_official_mlir(tmp_path, monkeypatch):
    monkeypatch.delenv("TIR_MLIR_OPT_BACKEND", raising=False)
    monkeypatch.delenv("TIR_MLIR_BUDDY_OPT", raising=False)
    root = _llvm_root(tmp_path)
    tools, reason = native._toolchain(llvm_root=str(root))
    assert reason is None
    assert tools["opt_backend"] == "mlir"
    assert tools["mlir-opt"] == str(root / "bin" / "mlir-opt")
    assert tools["mlir-translate"] == str(root / "bin" / "mlir-translate")


def test_buddy_backend_keeps_llvm_companion_tools(tmp_path):
    root = _llvm_root(tmp_path)
    buddy = _buddy_root(tmp_path)
    tools, reason = native._toolchain(llvm_root=str(root), opt_backend="buddy", buddy_root=str(buddy))
    assert reason is None
    assert tools["opt_backend"] == "buddy"
    assert tools["mlir-opt"] == str(buddy / "bin" / "buddy-opt")
    # buddy-opt 不在 LLVM 树内，translate/clang/runtime 必须仍取自 LLVM 根。
    assert tools["mlir-translate"] == str(root / "bin" / "mlir-translate")
    assert tools["clang"] == str(root / "bin" / "clang")
    assert tools["runtime_lib"] == str(root / "lib")
    assert tools["llc"] == str(root / "bin" / "llc")


def test_buddy_backend_inferred_from_buddy_options(tmp_path):
    root = _llvm_root(tmp_path)
    buddy = _buddy_root(tmp_path)
    tools, reason = native._toolchain(llvm_root=str(root), buddy_root=str(buddy))
    assert reason is None
    assert tools["opt_backend"] == "buddy"
    assert tools["mlir-opt"] == str(buddy / "bin" / "buddy-opt")


def test_backend_and_binary_from_environment(tmp_path, monkeypatch):
    root = _llvm_root(tmp_path)
    buddy_opt = _exe(tmp_path / "elsewhere" / "buddy-opt")
    monkeypatch.setenv("TIR_MLIR_OPT_BACKEND", "buddy")
    monkeypatch.setenv("TIR_MLIR_BUDDY_OPT", str(buddy_opt))
    tools, reason = native._toolchain(llvm_root=str(root))
    assert reason is None
    assert tools["mlir-opt"] == str(buddy_opt)
    assert tools["opt_backend"] == "buddy"


def test_sibling_buddy_build_is_discovered(tmp_path, monkeypatch):
    monkeypatch.delenv("TIR_MLIR_BUDDY_OPT", raising=False)
    root = _llvm_root(tmp_path)
    # 真实布局：<buddy-mlir>/llvm/build 与 <buddy-mlir>/build 并列。
    _exe(tmp_path / "build" / "bin" / "buddy-opt")
    tools, reason = native._toolchain(llvm_root=str(root), opt_backend="buddy")
    assert reason is None
    assert tools["mlir-opt"] == str(tmp_path / "build" / "bin" / "buddy-opt")


def test_missing_buddy_opt_is_reported_as_buddy(tmp_path):
    root = _llvm_root(tmp_path)
    tools, reason = native._toolchain(llvm_root=str(root), opt_backend="buddy",
                                      buddy_opt=str(tmp_path / "missing" / "buddy-opt"))
    assert tools == {}
    assert "找不到 buddy-opt" in reason


def test_unknown_backend_is_rejected(tmp_path):
    root = _llvm_root(tmp_path)
    tools, reason = native._toolchain(llvm_root=str(root), opt_backend="other")
    assert tools == {}
    assert "未知 opt backend" in reason


def test_check_forwards_backend_to_native_tools(tmp_path, monkeypatch):
    """check() 必须把后端参数放进 native_tools，而不是当成未知关键字。"""
    from tir_mlir_checker import check as run_check

    seen = {}

    def fake(trace_dir, out_dir, **kwargs):
        seen.update(kwargs)
        return {"exit_code": 0}

    monkeypatch.setattr(native, "check_native_trace", fake)
    assert run_check(tmp_path / "trace", out_dir=tmp_path / "out", case=tmp_path / "case.py",
                     opt_backend="buddy", buddy_opt="/opt/buddy-opt")["exit_code"] == 0
    assert seen["native_tools"] == {"opt_backend": "buddy", "buddy_opt": "/opt/buddy-opt"}


def test_opt_backend_reaches_execute_mlir(tmp_path, monkeypatch):
    """execute_mlir 应把后端参数交给工具链解析，而不是忽略。"""
    root = _llvm_root(tmp_path)
    buddy = _buddy_root(tmp_path)
    monkeypatch.setattr(native.platform, "machine", lambda: "riscv64")
    monkeypatch.setattr(native.platform, "system", lambda: "Linux")
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    tools, reason = native._environment(llvm_root=str(root), opt_backend="buddy",
                                       buddy_root=str(buddy))
    assert reason is None
    assert tools["mlir-opt"] == str(buddy / "bin" / "buddy-opt")
