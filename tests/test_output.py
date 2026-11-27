import pytest

from tir_mlir_checker.output import MARKER, reset_output
from tir_mlir_checker.trace_io import InputError


def test_only_marked_nonempty_outputs_can_be_replaced(tmp_path):
    output = tmp_path / "result"
    output.mkdir()
    user_file = output / "notes.txt"
    user_file.write_text("keep me")
    with pytest.raises(InputError, match="拒绝覆盖"):
        reset_output(output)
    assert user_file.read_text() == "keep me"
    user_file.unlink()
    reset_output(output)
    assert (output / MARKER).is_file()
    user_file.touch()
    reset_output(output)
    assert {p.name for p in output.iterdir()} == {MARKER}
