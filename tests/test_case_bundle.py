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


def test_overwrite_bundle_and_ignore_old_digest(tmp_path):
    root = tmp_path / "bundle"
    source = sample()
    save_frozen_cases(root, [source], metadata=META)
    source.name = "replacement"
    save_frozen_cases(root, [source], metadata=META)
    path = root / "cases.json"
    manifest = json.loads(path.read_text())
    manifest["npz_sha256"] = "stale"
    path.write_text(json.dumps(manifest))
    assert [case.name for case in load_frozen_cases(root)] == ["replacement"]


@pytest.mark.parametrize("token, storage, values", [
    ("bfloat16", np.uint16, [0x8000, 0x7FC1, 0x0001, 0x7F80]),
    ("float8_e4m3fn", np.uint8, [0x80, 0x7F, 0x01, 0x7E]),
    ("float8_e5m2", np.uint8, [0x80, 0x7F, 0x01, 0x7C]),
])
def test_low_precision_bits_and_storage(tmp_path, token, storage, values):
    dtype = getattr(pytest.importorskip("ml_dtypes"), token)
    bits = np.array(values, dtype=storage)
    source = Case("bits", (bits.view(dtype), np.zeros(4, dtype=dtype)), (1,), (bits.copy().view(dtype),))
    root = tmp_path / "bundle"
    save_frozen_cases(root, [source], metadata=META)
    spec = json.loads((root / "cases.json").read_text())["cases"][0]["arguments"][0]
    assert spec["storage_dtype"] == np.dtype(storage).name and spec["dtype"] == token
    with np.load(root / "cases.npz", allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw[spec["npz_key"]], bits)
    loaded, = load_frozen_cases(root)
    for array in (loaded.arguments[0], loaded.expected[0]):
        assert array.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(array.view(storage), bits)


@pytest.mark.parametrize("value", [np.arange(8)[::2], np.arange(4).astype(object),
                                   np.arange(4, dtype=">f4"), np.zeros(1_000_001)])
def test_save_refuses_invalid_input(tmp_path, value):
    case = sample()
    case.arguments = (value, *case.arguments[1:])
    root = tmp_path / "bundle"
    with pytest.raises(InputError):
        save_frozen_cases(root, [case], metadata=META)
    assert not root.exists()


def test_loader_refuses_noncontiguous_arrays(tmp_path):
    root = tmp_path / "bundle"
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    save_frozen_cases(root, [Case("case", (arr, np.zeros_like(arr)), (1,), (arr.copy(),))], metadata=META)
    with np.load(root / "cases.npz", allow_pickle=False) as file:
        entries = dict(file.items())
    entries["c0a0"] = np.asfortranarray(entries["c0a0"])
    np.savez(root / "cases.npz", **entries)
    with pytest.raises(InputError, match="连续"):
        load_frozen_cases(root)


def test_case_count_limit(tmp_path):
    with pytest.raises(InputError, match="1–32"):
        save_frozen_cases(tmp_path / "many", (sample() for _ in range(33)), metadata=META)


def test_casegen_root_precedence(monkeypatch, tmp_path):
    script = Path(__file__).resolve().parents[1] / "tools/mutakernel_casegen.py"
    resolve_root = runpy.run_path(str(script))["_mutakernel_root"]
    configured = tmp_path / "from-env"
    explicit = tmp_path / "from-cli"
    monkeypatch.setenv("TIR_MLIR_MUTAKERNEL_ROOT", str(configured))
    assert resolve_root(None) == configured
    assert resolve_root(explicit) == explicit
    monkeypatch.delenv("TIR_MLIR_MUTAKERNEL_ROOT")
    assert resolve_root(None) == (script.parents[1] / "third_party/MutaKernel_v2").resolve()
