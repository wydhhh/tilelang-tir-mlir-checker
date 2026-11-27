"""Offline CPU stress generation using the MutaKernel_v2 policy bank."""
from hashlib import sha256
import importlib
import os
from pathlib import Path
import sys

import numpy as np

from .cases import Comparison, TestCase, validate_case
from .trace_io import InputError

_AUTO = ("relop_boundary_hit", "denormals", "near_overflow", "boundary_last_element",
         "reduction_adversarial", "alternating_sign", "sparse", "near_epsilon")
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


def generate_stress_cases(base_inputs, reference, *, seed=0, policies="auto",
                          comparison=None, mutable_slots=None, domain_fn=None, max_cases=16,
                          mutakernel_source=None, extra_inputs=(), allow_nonfinite=False, metadata=None) -> list[TestCase]:
    """Generate a baseline plus one candidate per policy and mutable input slot.

    reference(*inputs) returns a NumPy array or tuple of arrays. Output buffers
    are appended after the inputs. domain_fn(policy, array) can constrain a
    generated input, including integer index domains. extra_inputs can add
    explicit fixtures. A caller-provided metadata dict records rejected
    non-finite candidates. A non-finite baseline fails rather than disappearing.
    """
    if type(max_cases) is not int or not 1 <= max_cases <= 32:
        raise InputError("max_cases 必须为 1..32")
    torch, bank = _policy_bank(mutakernel_root(mutakernel_source))
    base = tuple(base_inputs)
    auto = policies == "auto"
    candidates_by_slot = {i: val.dtype.kind for i, val in enumerate(base) if isinstance(val, np.ndarray)
                          and val.dtype.kind in ("biuf" if auto else "f")
                          and val.size and val.flags.c_contiguous}
    slots = sorted(candidates_by_slot) if mutable_slots is None else tuple(mutable_slots)
    if any(type(i) is not int or i not in candidates_by_slot for i in slots):
        raise InputError("变异槽须为非空、C 连续的受支持 NumPy 数组")
    policies = _AUTO if auto else (policies,) if isinstance(policies, str) else tuple(policies)
    if unknown := set(policies).difference(bank):
        raise InputError(f"未知 MutaKernel 策略：{', '.join(sorted(unknown))}")

    def candidates():
        yield "baseline", base
        yield from extra_inputs
        for i, policy in enumerate(policies):
            for slot in slots:
                original = base[slot]
                if original.dtype.kind != "f":
                    continue
                token = sha256(f"{seed}:{i}:{slot}".encode()).digest()
                stressed, = bank[policy]([torch.from_numpy(original.copy())], int.from_bytes(token[:8], "little"))
                raw = stressed.detach().numpy()
                if raw.dtype != original.dtype or raw.shape != original.shape or not raw.flags.c_contiguous:
                    raise InputError(f"{policy}: 策略改变了 shape/dtype/布局")
                if auto and policy == "near_overflow":
                    limit = np.finfo(raw.dtype).max
                    # Keep magnitudes below a conservative squared-reduction bound.
                    raw = ((raw.astype(np.float64) / limit) * (np.sqrt(limit) / (4 * raw.size))).astype(raw.dtype)
                yield from probe(policy, slot, raw)
            # Interleave integral edges with float probes so a mixed workload
            # sees both categories before reaching its case budget.
            if auto:
                for slot in slots:
                    original = base[slot]
                    kind = original.dtype.kind
                    if kind == "f":
                        continue
                    values = (0, 1) if kind == "b" else (0, 1, -1, 128, "mask")
                    if i >= len(values):
                        continue
                    value = values[i]
                    if value == "mask":
                        raw = (np.arange(original.size) % 2).astype(original.dtype).reshape(original.shape)
                    else:
                        # Keep literal edges only if representable; -1 for
                        # unsigned uses all-bits-set, not an implicit cast.
                        if kind == "u" and value == -1:
                            value = np.iinfo(original.dtype).max
                        if kind != "b" and not np.iinfo(original.dtype).min <= value <= np.iinfo(original.dtype).max:
                            continue
                        raw = np.full_like(original, value)
                    yield from probe(f"edge_{values[i]}", slot, raw)

    def probe(policy, slot, raw):
        array = domain_fn(policy, raw) if domain_fn else raw
        if array.dtype != raw.dtype or array.shape != raw.shape or not array.flags.c_contiguous:
            raise InputError(f"{policy}: 域约束改变了 shape/dtype/布局")
        yield f"{policy}_arg{slot}", (*base[:slot], array.copy(), *base[slot + 1:])

    cases, seen = [], set()
    rejected = [] if metadata is None else metadata.setdefault("rejected_candidates", [])
    for name, inputs in candidates():
        key = tuple((x.shape, x.dtype.str, x.tobytes()) for x in inputs)
        if key in seen:
            continue
        seen.add(key)
        expected = reference(*inputs)
        outputs = expected if isinstance(expected, tuple) else (expected,)
        if not allow_nonfinite and any(not np.isfinite(a).all() for a in outputs):
            if name == "baseline":
                raise InputError("基准用例的独立参考含 NaN/Inf")
            rejected.append({"case": name, "reason": "nonfinite_reference"})
            continue
        case = TestCase(name, (*inputs, *map(np.zeros_like, outputs)),
                        tuple(range(len(inputs), len(inputs) + len(outputs))), outputs,
                        comparison=comparison or Comparison())
        validate_case(case, native=True)
        cases.append(case)
        if len(cases) == max_cases:
            break
    return cases
