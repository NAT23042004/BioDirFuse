from pathlib import Path
from typing import Any, Dict

import yaml

from .schema import PipelineConfig


def deep_update(base_dict: Dict[str, Any], override_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively updates a nested dictionary.
    Keys from override_dict will overwrite keys in base_dict.
    """
    for key, val in override_dict.items():
        if isinstance(val, dict) and key in base_dict and isinstance(base_dict[key], dict):
            base_dict[key] = deep_update(base_dict[key], val)
        else:
            base_dict[key] = val
    return base_dict


def _load_config_dict(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with open(path) as f:
        config = yaml.safe_load(f)
        if config is None:
            config = {}

    if "__base__" not in config:
        return config

    base_filename = config.pop("__base__")
    base_path = path.parent / base_filename
    base_config = _load_config_dict(base_path)

    # Deeply merge the child's overrides on top of the fully resolved base template.
    return deep_update(base_config, config)


def load_config(path: str) -> PipelineConfig:
    config = _load_config_dict(path)

    # Extract the nested pipeline dictionary to satisfy Pydantic
    return PipelineConfig(**config["pipeline"])
