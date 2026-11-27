import numpy as np
import pytest

from tir_mlir_checker import stress
from tir_mlir_checker.trace_io import InputError


def test_missing_source_reports_submodule_init(monkeypatch, tmp_path):
    monkeypatch.setenv("TIR_MLIR_MUTAKERNEL_ROOT", str(tmp_path))
    with pytest.raises(InputError, match=r"GIT_LFS_SKIP_SMUDGE=1 git submodule update --init third_party/MutaKernel_v2"):
        stress.generate_stress_cases((np.ones(3),), lambda x: x)


def test_policy_results_are_deduplicated_and_rechecked(monkeypatch):
    calls = []

    class Tensor:
        def __init__(self, array):
            self.array = array

        def detach(self):
            return self

        def numpy(self):
            return self.array

    class CPU:
        from_numpy = Tensor

    def perturb(inputs, seed):
        calls.append(seed)
        inputs[0].array[:] = -2
        return inputs

    monkeypatch.setattr(stress, "_policy_bank", lambda root: (CPU, {"a": perturb, "b": perturb}))
    x = np.array([1, 2], dtype=np.float32)
    cond = np.array([True, False])
    cases = stress.generate_stress_cases((x, cond), lambda a, b: np.where(b, a, 0),
                                        policies=("a", "b"), mutable_slots=(0,))
    assert len(calls) == 2 and calls[0] != calls[1]
    assert [c.name for c in cases] == ["baseline", "a_arg0"]
    np.testing.assert_array_equal(cases[1].expected[0], [-2, 0])
    np.testing.assert_array_equal(cases[1].arguments[1], cond)
    np.testing.assert_array_equal(x, [1, 2])


def test_auto_mixes_edges_and_policies_and_records_nonfinite(monkeypatch):
    class Tensor:
        def __init__(self, array):
            self.array = array

        def detach(self):
            return self

        def numpy(self):
            return self.array

    class CPU:
        from_numpy = Tensor

    def make_policy(index):
        def perturb(inputs, seed):
            inputs[0].array.fill(index + 2)
            return inputs
        return perturb

    bank = {name: make_policy(i) for i, name in enumerate(stress._AUTO)}
    monkeypatch.setattr(stress, "_policy_bank", lambda root: (CPU, bank))
    meta = {}
    inputs = (np.ones(4, np.float32), np.full(4, 3, np.int16), np.array([0, 1, 0, 1], np.bool_))

    def reference(x, i, flag):
        return np.full_like(x, np.inf) if x[0] == 2 else x + i + flag

    cases = stress.generate_stress_cases(inputs, reference, max_cases=32, metadata=meta)
    names = {c.name for c in cases}
    assert {"denormals_arg0", "near_epsilon_arg0", "edge_-1_arg1", "edge_128_arg1",
            "edge_mask_arg1", "edge_0_arg2", "edge_1_arg2"} <= names
    assert meta["rejected_candidates"] == [{"case": "relop_boundary_hit_arg0", "reason": "nonfinite_reference"}]
    assert all(np.isfinite(c.expected[0]).all() for c in cases)
