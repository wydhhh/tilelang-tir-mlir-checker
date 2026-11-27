import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
import pytest

from tir_mlir_checker.case_bundle import load_frozen_cases, save_frozen_cases
from tir_mlir_checker.cases import Comparison, TestCase as Case, cases_fingerprint
from tir_mlir_checker.native import load_cases
from tir_mlir_checker.trace_io import InputError

META = {"generator": "test", "mutakernel_commit": "0" * 40, "operator": "add", "seed": 7,
        "policies": {"typed": "test_policy"}}


def sample():
    x = np.arange(4, dtype=np.float32)
    initial = np.full(4, 3, dtype=np.float32)
    return Case("typed", (x, initial, np.int32(3)), (1,), (x + initial,),
                inouts=(1,), symbols={"n": 4},
                output_comparisons={1: Comparison("tolerance", rtol=1e-5)})


def test_roundtrip_and_adapter(tmp_path):
    root = tmp_path / "bundle"
    source = sample()
    save_frozen_cases(root, [source], metadata=META)
    loaded, = load_frozen_cases(root)
    assert cases_fingerprint([source]) == cases_fingerprint([loaded])
    assert isinstance(loaded.arguments[2], np.int32)
    np.testing.assert_array_equal(loaded.arguments[1], source.arguments[1])
    assert json.loads((root / "cases.json").read_text())["cases"][0]["policy"] == "test_policy"
    adapter = runpy.run_path(str(root / "adapter.py"))
    assert cases_fingerprint(load_cases(adapter["make_cases"], 7, native_scalars=True)) == cases_fingerprint([source])


def test_digest_rejects_tampering_before_numpy_load(tmp_path, monkeypatch):
    root = tmp_path / "bundle"
    save_frozen_cases(root, [sample()], metadata=META)
    path = root / "cases.npz"
    path.write_bytes(path.read_bytes() + b"changed")
    monkeypatch.setattr(np, "load", lambda *a, **kw: pytest.fail("parsed NPZ before hashing"))
    with pytest.raises(InputError, match="SHA-256"):
        load_frozen_cases(root)


def test_bfloat16_bits_and_storage(tmp_path):
    bf16 = pytest.importorskip("ml_dtypes").bfloat16
    bits = np.array([0x8000, 0x7FC1, 0x0001, 0x7F80], dtype=np.uint16)
    source = Case("bits", (bits.view(bf16), np.zeros(4, dtype=bf16)), (1,), (bits.copy().view(bf16),))
    root = tmp_path / "bundle"
    save_frozen_cases(root, [source], metadata=META)
    spec = json.loads((root / "cases.json").read_text())["cases"][0]["arguments"][0]
    assert spec["storage_dtype"] == "uint16" and spec["dtype"] == "bfloat16"
    with np.load(root / "cases.npz", allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw[spec["npz_key"]], bits)
    loaded, = load_frozen_cases(root)
    for array in (loaded.arguments[0], loaded.expected[0]):
        assert array.dtype == np.dtype(bf16)
        np.testing.assert_array_equal(array.view(np.uint16), bits)


@pytest.mark.parametrize("value", [np.arange(8)[::2], np.arange(4).astype(object),
                                   np.arange(4, dtype=">f4"), np.zeros(1_000_001)])
def test_save_refuses_invalid_input(tmp_path, value):
    case = sample()
    case.arguments = (value, *case.arguments[1:])
    root = tmp_path / "bundle"
    with pytest.raises(InputError):
        save_frozen_cases(root, [case], metadata=META)
    assert not root.exists()


def test_loader_refuses_noncontiguous_storage_even_with_matching_hash(tmp_path):
    root = tmp_path / "bundle"
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    save_frozen_cases(root, [Case("case", (arr, np.zeros_like(arr)), (1,), (arr.copy(),))], metadata=META)
    with np.load(root / "cases.npz", allow_pickle=False) as file:
        entries = dict(file.items())
    entries["c0a0"] = np.asfortranarray(entries["c0a0"])
    np.savez(root / "cases.npz", **entries)
    path = root / "cases.json"
    manifest = json.loads(path.read_text())
    manifest["npz_sha256"] = hashlib.sha256((root / "cases.npz").read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))
    with pytest.raises(InputError, match="不连续"):
        load_frozen_cases(root)


def test_case_count_and_budget_limits(tmp_path, monkeypatch):
    with pytest.raises(InputError, match="1–32"):
        save_frozen_cases(tmp_path / "many", (sample() for _ in range(33)), metadata=META)
    from tir_mlir_checker import case_bundle
    monkeypatch.setattr(case_bundle, "_LIMIT", 20)
    with pytest.raises(InputError, match="64 MiB"):
        save_frozen_cases(tmp_path / "over", [sample()], metadata=META)


def test_casegen_root_precedence(monkeypatch, tmp_path):
    script = Path(__file__).resolve().parents[1] / "tools/mutakernel_casegen.py"
    resolve_root = runpy.run_path(str(script))["_mutakernel_root"]
    configured = tmp_path / "from-env"
    explicit = tmp_path / "from-cli"
    monkeypatch.setenv("TIR_MLIR_MUTAKERNEL_ROOT", str(configured))
    assert resolve_root(None) == configured
    assert resolve_root(explicit) == explicit
    monkeypatch.delenv("TIR_MLIR_MUTAKERNEL_ROOT")
    assert resolve_root(None) == script.parents[2] / "参考源码/MutaKernel_v2"
