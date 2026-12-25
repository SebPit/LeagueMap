"""A model file must not be able to run code when it is loaded."""

import pytest


class _RunsCode:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (str(self.marker), "w"))


def test_a_model_file_with_code_is_rejected(tmp_path):
    torch = pytest.importorskip("torch")
    from leaguemap.detector import Detector

    marker = tmp_path / "ran"
    torch.save({"model": _RunsCode(marker)}, tmp_path / "bad.pt")
    with pytest.raises(Exception):
        Detector(str(tmp_path / "bad.pt"))
    assert not marker.exists()
