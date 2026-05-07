"""
I/O helpers: config loading, JSON persistence, checkpoint management.
"""

import json
import yaml
import torch
from pathlib import Path
from typing import Any, Dict, Optional


# ------------------------------------------------------------------ #
#  Config
# ------------------------------------------------------------------ #

def load_config(path: str) -> Dict[str, Any]:
    """Load a YAML configuration file and return as dict."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def merge_configs(*cfgs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deep-merge multiple config dicts (later dicts override earlier ones).
    """
    merged: Dict[str, Any] = {}
    for cfg in cfgs:
        _deep_update(merged, cfg)
    return merged


def _deep_update(base: dict, override: dict) -> dict:
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


# ------------------------------------------------------------------ #
#  JSON
# ------------------------------------------------------------------ #

def save_json(data: Any, path: str) -> None:
    """Write *data* as pretty-printed JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def load_json(path: str) -> Any:
    """Read JSON file and return parsed object."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ #
#  Checkpoints
# ------------------------------------------------------------------ #

def save_checkpoint(
    state: Dict[str, Any],
    path: str,
    filename: str = "checkpoint.pt",
) -> str:
    """
    Persist training state (model weights, optimizer, epoch, metrics).

    Returns:
        Absolute path of the saved checkpoint.
    """
    save_dir = Path(path)
    save_dir.mkdir(parents=True, exist_ok=True)
    filepath = save_dir / filename
    torch.save(state, filepath)
    return str(filepath)


def load_checkpoint(
    path: str,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Load a checkpoint dict, optionally mapping to *device*."""
    map_location = device if device is not None else "cpu"
    return torch.load(path, map_location=map_location, weights_only=False)


# ------------------------------------------------------------------ #
#  Misc
# ------------------------------------------------------------------ #

def ensure_dir(path: str) -> Path:
    """Create directory (and parents) if it does not exist."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
