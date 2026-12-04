"""Tests for saving and loading GRAFT adapters, and for choosing the retain-only or full model at evaluation."""
import json

import pytest
torch = pytest.importorskip("torch")

from syco.train.graft_adapter import adapters
from syco.train.graft_io import CONFIG_FILE, is_graft_adapter, load_graft, save_graft
from test_graft_adapter import Tiny, X, tiny

CONFIG = {"width": 4, "scale": 2.0}


def fresh_base():
    torch.manual_seed(0)
    return Tiny()


class TestRoundTrip:
    def test_saved_adapter_loads_onto_a_fresh_base(self, tmp_path):
        trained = tiny()
        save_graft(trained, tmp_path, CONFIG)
        loaded = load_graft(fresh_base(), tmp_path, forget_scale=1.0)
        assert torch.allclose(trained(X), loaded(X))

    def test_forget_scale_zero_is_the_retain_only_model(self, tmp_path):
        trained = tiny()
        save_graft(trained, tmp_path, CONFIG)
        loaded = load_graft(fresh_base(), tmp_path, forget_scale=0.0)
        assert all(a.forget_scale == 0.0 and a.retain_scale == 1.0 for a in adapters(loaded))
        from syco.train.graft_adapter import scales
        with scales(trained, retain=1.0, forget=0.0):
            expected = trained(X)
        assert torch.allclose(loaded(X), expected)

    def test_writes_config(self, tmp_path):
        save_graft(tiny(), tmp_path, CONFIG)
        assert json.loads((tmp_path / CONFIG_FILE).read_text()) == CONFIG

    @pytest.mark.parametrize("scale", [-1.0, 0.5, 2.0])
    def test_forget_scale_is_zero_or_one(self, tmp_path, scale):
        save_graft(tiny(), tmp_path, CONFIG)
        with pytest.raises(ValueError):
            load_graft(fresh_base(), tmp_path, forget_scale=scale)


class TestDetect:
    def test_graft_dir(self, tmp_path):
        save_graft(tiny(), tmp_path, CONFIG)
        assert is_graft_adapter(tmp_path)

    def test_lora_dir_and_none(self, tmp_path):
        (tmp_path / "adapter_config.json").write_text("{}")
        assert not is_graft_adapter(tmp_path)
        assert not is_graft_adapter(None)
