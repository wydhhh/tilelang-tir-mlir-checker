"""Host-only generator. The exported adapter does not import this script."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tir_mlir_checker.case_bundle import save_frozen_cases
from tir_mlir_checker.cases import Comparison, TestCase
from tir_mlir_checker.output import output_path
from tir_mlir_checker.trace_io import InputError, STAGES, load_trace

WHERE = ("35xi8", "35xf32", "35xf32", "35xf32")
GEMM = ("5x16xf32", "16x7xf32", "5x7xf32")
SUM = ("2x33xf32", "2xf32")
SIGNATURES = {"Where": ("main", WHERE), "MatmulF32": ("_gemm_basic_main", GEMM), "Sum": ("main", SUM)}
POLICIES = {
    "Where": ("relop_boundary_hit", "denormals", "alternating_sign"),
    "MatmulF32": ("boundary_last_element", "reduction_adversarial", "near_overflow", "sparse"),
    "Sum": ("near_epsilon", "denormals", "near_overflow", "reduction_adversarial"),
}


def _verify_trace(path, operator):
    trace = load_trace(path)
    name, signature = SIGNATURES[operator]
    for stage in STAGES[3:]:
        entries = re.findall(r"\bfunc\.func\s+@([\w.$]+)\(([^\n()]*)\)", trace.text[stage])
        if len(entries) != 1 or entries[0][0] != name:
            raise InputError(f"{stage} 未找到预期唯一入口 {name}")
        params = tuple(re.findall(r"%[\w.$]+\s*:\s*memref<([^>]+)>", entries[0][1]))
        if params != signature or len(entries[0][1].split(",")) != len(signature):
            raise InputError(f"{stage} ABI 与 {operator} 的已审核签名不一致")


def _base(operator):
    if operator == "Where":
        i = np.arange(35)
        return (np.resize(np.array([0, 1, 127, 128, 255], dtype=np.uint8), 35),
                (i / 8 + 1).astype(np.float32), (-i / 8 - 1).astype(np.float32))
    if operator == "MatmulF32":
        # Positive dyadic B makes magnitude tests safe and lets K boundaries stand out.
        a = (np.arange(80).reshape(5, 16) % 11 - 5).astype(np.float32) / 8
        b = (np.arange(112).reshape(16, 7) % 7 + 1).astype(np.float32) / 32
        return (a, b)
    return ((np.arange(66).reshape(2, 33) % 17 - 8).astype(np.float32) / 8,)


def _domain(operator, policy, array):
    if policy == "near_overflow":
        # Bound worst-case accumulation well below FLT_MAX, before computing the reference.
        # Keep positive magnitudes for this overflow-specific probe; cancellation has its own probe.
        array = np.ldexp(np.abs(array), -5 if operator == "MatmulF32" else -6)
    if policy == "reduction_adversarial":
        # Exact 1/32 lattice: sum of absolute inputs stays < 2**24 lattice units.
        # This retains alternating signs and representable perturbations without testing
        # undefined expectations about reduction association.
        array = np.rint(array * 32) * np.float32(1 / 32)
    return array


def _reference(operator, inputs):
    if operator == "Where":
        return np.where(inputs[0] != 0, inputs[1], inputs[2])
    if operator == "MatmulF32":
        a, b = inputs
        return np.einsum("ik,kj->ij", a.astype(np.float64), b.astype(np.float64)).astype(np.float32)
    return np.sum(inputs[0], axis=1, dtype=np.float64).astype(np.float32)


def build_cases(operator, seed, bank, torch):
    base = _base(operator)
    candidates = [("baseline", base)]
    if operator == "Where":
        for name, cond in (("cond_zero", np.zeros(35, dtype=np.uint8)),
                           ("cond_high_bit", np.full(35, 128, dtype=np.uint8))):
            candidates.append((name, (cond, *base[1:])))
        candidates.append(("signed_zero", (base[0], np.full(35, -0., dtype=np.float32),
                                           np.zeros(35, dtype=np.float32))))
    for i, policy in enumerate(POLICIES[operator]):
        # Non-output, non-inout slots only. GEMM uses the reviewed A-only stress domain.
        slots = (1, 2) if operator == "Where" else (0,)
        for slot in slots:
            policy_seed = int.from_bytes(sha256(f"{operator}:{seed}:{i}:{slot}".encode()).digest()[:8], "little")
            stressed, = bank[policy]([torch.from_numpy(base[slot].copy())], policy_seed)
            raw = stressed.detach().numpy()
            if raw.dtype != base[slot].dtype or raw.shape != base[slot].shape or not raw.flags.c_contiguous:
                raise InputError(f"{policy}: 策略改变了已审核的 shape/dtype/布局")
            array = _domain(operator, policy, raw.copy())
            if not np.isfinite(array).all():
                raise InputError(f"{policy}: 超出已审核的有限值域")
            args = list(base)
            args[slot] = array
            candidates.append((f"{policy}_arg{slot}", tuple(args)))
    cases, provenance, seen = [], {}, set()
    policy = {"Where": Comparison(), "MatmulF32": Comparison("tolerance", rtol=1e-5, atol=1e-5),
              "Sum": Comparison("tolerance", rtol=1e-4, atol=1e-5, signed_zero_equal=True)}[operator]
    for name, inputs in candidates:
        key = tuple(a.tobytes() for a in inputs)
        if key in seen:
            continue
        seen.add(key)
        expected = _reference(operator, inputs)
        if not np.isfinite(expected).all():
            raise InputError(f"{operator}/{name}: 参考结果超出已审核的有限域")
        cases.append(TestCase(name, (*inputs, np.zeros_like(expected)), (len(inputs),),
                              (expected,), comparison=policy))
        label, sep, slot = name.rpartition("_arg")
        provenance[name] = label if sep and slot.isdigit() else name
    return cases, provenance


def _mutakernel_root(explicit):
    if explicit is not None:
        return explicit.expanduser()
    if configured := os.getenv("TIR_MLIR_MUTAKERNEL_ROOT"):
        return Path(configured).expanduser()
    return Path(__file__).resolve().parents[2] / "参考源码/MutaKernel_v2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mutakernel-root", type=Path,
                        help="源码目录；未指定时使用 TIR_MLIR_MUTAKERNEL_ROOT，再回退到参考源码目录")
    parser.add_argument("--operator", choices=SIGNATURES, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()
    _verify_trace(args.trace, args.operator)
    root = _mutakernel_root(args.mutakernel_root).resolve(strict=True)
    out = output_path(args.out, trace=args.trace, adapter=root / "src/stress/policy_bank.py")
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--show-prefix", "HEAD"],
            stderr=subprocess.DEVNULL, text=True)
        # A plain source copy inside another Git project is not a checkout.
        prefix, _, revision = commit.partition("\n")
        commit = revision.strip() if not prefix else "unknown"
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    sys.path.insert(0, str(root))
    import torch
    from src.stress import policy_bank

    if not Path(policy_bank.__file__).resolve().is_relative_to(root):
        raise InputError("加载了非指定仓库中的 MutaKernel 策略")
    cases, provenance = build_cases(args.operator, args.seed, policy_bank.STRESS_POLICIES, torch)
    save_frozen_cases(out, cases, metadata={"generator": "mutakernel_casegen",
                      "mutakernel_commit": commit, "operator": args.operator,
                      "seed": args.seed, "policies": provenance})
    print(f"{args.operator}: {len(cases)} frozen cases → {args.out}")


if __name__ == "__main__":
    main()
