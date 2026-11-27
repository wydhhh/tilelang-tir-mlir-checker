"""Offline CPU stress generation using the MutaKernel_v2 policy bank."""
from hashlib import sha256
import importlib
import os
from pathlib import Path
import sys

import numpy as np

from .cases import Comparison, TestCase, validate_case
from .trace_io import InputError

_INIT = "GIT_LFS_SKIP_SMUDGE=1 git submodule update --init third_party/MutaKernel_v2"


def mutakernel_root(explicit=None):
    return Path(explicit or os.getenv("TIR_MLIR_MUTAKERNEL_ROOT") or
                Path(__file__).resolve().parents[1] / "third_party/MutaKernel_v2").expanduser().resolve()


def _policy_bank(root):
    path = root / "src/stress/policy_bank.py"
    if not path.is_file():
        raise InputError(f"找不到 MutaKernel_v2 策略：{path}。请运行：{_INIT}")
    try:
        import torch
    except ImportError as exc:
        raise InputError(f"生成压力用例需要可用的 CPU PyTorch；如尚未初始化源码，请运行：{_INIT}") from exc
    src = sys.modules.get("src")
    if src is not None and str(root / "src") not in getattr(src, "__path__", ()):
        raise InputError("当前 Python 已加载其他仓库的 src；请使用新的生成进程")
    sys.path.insert(0, str(root))
    try:
        bank = importlib.import_module("src.stress.policy_bank")
    finally:
        sys.path.pop(0)
    if Path(bank.__file__).resolve() != path.resolve():
        raise InputError("当前 Python 的 MutaKernel 策略来自其他源码目录")
    return torch, bank.STRESS_POLICIES


def generate_stress_cases(base_inputs, reference, *, seed=0, policies=("alternating_sign",),
                          comparison=None, mutable_slots=None, domain_fn=None, max_cases=16,
                          mutakernel_source=None, extra_inputs=()) -> list[TestCase]:
    """Generate a baseline plus one candidate per policy and mutable input slot.

    reference(*inputs) returns a NumPy array or tuple of arrays. Output buffers
    are appended after the inputs. domain_fn(policy, array) can constrain a
    generated input, and extra_inputs can add explicit named test fixtures.
    """
    if type(max_cases) is not int or not 1 <= max_cases <= 32:
        raise InputError("max_cases 必须为 1..32")
    torch, bank = _policy_bank(mutakernel_root(mutakernel_source))
    base = tuple(base_inputs)
    floats = {i for i, val in enumerate(base) if isinstance(val, np.ndarray)
              and val.dtype.kind == "f" and val.size and val.flags.c_contiguous}
    slots = sorted(floats) if mutable_slots is None else tuple(mutable_slots)
    if any(type(i) is not int or i not in floats for i in slots):
        raise InputError("变异槽须为非空、C 连续的 NumPy 浮点数组")
    policies = tuple(policies)
    if unknown := set(policies).difference(bank):
        raise InputError(f"未知 MutaKernel 策略：{', '.join(sorted(unknown))}")

    def candidates():
        yield "baseline", base
        yield from extra_inputs
        for i, policy in enumerate(policies):
            for slot in slots:
                token = sha256(f"{seed}:{i}:{slot}".encode()).digest()
                stressed, = bank[policy]([torch.from_numpy(base[slot].copy())], int.from_bytes(token[:8], "little"))
                raw = stressed.detach().numpy()
                array = domain_fn(policy, raw) if domain_fn else raw
                if any(x.dtype != base[slot].dtype or x.shape != base[slot].shape or not x.flags.c_contiguous
                       for x in (raw, array)):
                    raise InputError(f"{policy}: 策略改变了 shape/dtype/布局")
                yield f"{policy}_arg{slot}", (*base[:slot], array.copy(), *base[slot + 1:])

    cases, seen = [], set()
    for name, inputs in candidates():
        key = tuple((x.shape, x.dtype.str, x.tobytes()) for x in inputs)
        if key in seen:
            continue
        seen.add(key)
        expected = reference(*inputs)
        outputs = expected if isinstance(expected, tuple) else (expected,)
        case = TestCase(name, (*inputs, *map(np.zeros_like, outputs)),
                        tuple(range(len(inputs), len(inputs) + len(outputs))), outputs,
                        comparison=comparison or Comparison())
        validate_case(case, native=True)
        cases.append(case)
        if len(cases) == max_cases:
            break
    return cases
