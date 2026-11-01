import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file  # noqa: E402

from train.merge_wise import merge  # noqa: E402


def test_wise_interpolates_keeps_dtypes_and_packaging(tmp_path):
    base, ft = tmp_path / "base", tmp_path / "ft"
    base.mkdir(); ft.mkdir()
    save_file({"w": torch.zeros(2, 2, dtype=torch.bfloat16), "a_log": torch.zeros(3, dtype=torch.float32),
               "mtp.fc.weight": torch.ones(1)}, str(base / "model.safetensors"))
    save_file({"w": torch.full((2, 2), 2.0, dtype=torch.bfloat16), "a_log": torch.full((3,), 4.0),
               "extra": torch.ones(1)}, str(ft / "model.safetensors"))
    (ft / "config.json").write_text("{}")
    stats = merge(base, ft, tmp_path / "out", 0.25)
    got = load_file(str(tmp_path / "out" / "model.safetensors"))
    assert got["w"].dtype == torch.bfloat16 and torch.allclose(got["w"].float(), torch.full((2, 2), 0.5))
    assert got["a_log"].dtype == torch.float32 and torch.allclose(got["a_log"], torch.full((3,), 1.0))
    assert "mtp.fc.weight" not in got and torch.equal(got["extra"], torch.ones(1))
    assert stats == {"merged": 2, "copied_ft_only": 1, "base_only_dropped": 1}
    assert (tmp_path / "out" / "config.json").exists()
    assert json.loads((tmp_path / "out" / "merge_wise.json").read_text())["alpha"] == 0.25
    with pytest.raises(SystemExit):
        merge(base, ft, tmp_path / "bad", 1.5)
