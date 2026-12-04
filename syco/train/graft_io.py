"""Save a GRAFT run's dual adapters, and load them on a base model as the retain-only (deployed) or full model."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # torch only where adapters are saved or loaded, so is_graft_adapter works without it
    from torch import nn

CONFIG_FILE = "graft_config.json"
WEIGHTS_FILE = "graft_adapters.safetensors"


def is_graft_adapter(adapter_dir: str | Path | None) -> bool:
    return adapter_dir is not None and (Path(adapter_dir) / CONFIG_FILE).exists()


def save_graft(model: nn.Module, out_dir: str | Path, config: dict) -> None:
    from safetensors.torch import save_file

    from syco.train.graft_adapter import adapter_state

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_file(adapter_state(model), str(out / WEIGHTS_FILE))
    (out / CONFIG_FILE).write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")


def load_graft(model: nn.Module, adapter_dir: str | Path, *, forget_scale: float) -> nn.Module:
    """Wrap the base model's MLPs, load the trained adapters, and set the forget adapter on (1) or off (0)."""
    from safetensors.torch import load_file

    from syco.train.graft_adapter import inject_adapters, load_adapter_state, set_scales

    if forget_scale not in (0.0, 1.0):
        raise ValueError(f"forget scale must be 0 (retain only) or 1 (both adapters), got {forget_scale}")
    config = json.loads((Path(adapter_dir) / CONFIG_FILE).read_text())
    inject_adapters(model, width=config["width"], scale=config["scale"])
    load_adapter_state(model, load_file(str(Path(adapter_dir) / WEIGHTS_FILE)))
    set_scales(model, retain=1.0, forget=forget_scale)
    for p in model.parameters():
        p.requires_grad = False
    return model
