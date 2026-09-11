from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

import torch
import yaml


def yaml_serialize_object(obj: Any) -> Any:
    """
    Recursively convert objects to YAML-serializable format.
    Handles Path objects and tuples.
    """
    if isinstance(obj, Path):
        return str(obj)
    elif isinstance(obj, tuple):
        return {"__tuple__": True, "items": [yaml_serialize_object(item) for item in obj]}
    elif isinstance(obj, dict):
        return {key: yaml_serialize_object(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [yaml_serialize_object(item) for item in obj]
    else:
        return obj


def yaml_deserialize_object(obj: Any) -> Any:
    """
    Recursively convert YAML-loaded objects back to original format.
    Handles Path objects and tuples.
    """
    if isinstance(obj, dict):
        if "__tuple__" in obj and obj["__tuple__"]:
            return tuple(yaml_deserialize_object(item) for item in obj["items"])
        else:
            return {key: yaml_deserialize_object(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [yaml_deserialize_object(item) for item in obj]
    else:
        return obj


def dataclass_to_dict(obj):
    """Recursively convert dataclasses to dictionaries."""
    if is_dataclass(obj):
        return {k: dataclass_to_dict(v) for k, v in asdict(obj).items()}
    elif isinstance(obj, (list, tuple)):
        return [dataclass_to_dict(v) for v in obj]
    elif isinstance(obj, dict):
        return {k: dataclass_to_dict(v) for k, v in obj.items()}
    elif hasattr(obj, "value"):
        return obj.value
    elif isinstance(obj, torch.Tensor):
        return f"torch.Tensor: {obj.shape} {obj.dtype}, mean={obj.mean():0.2f}, std={obj.std():0.2f}, min={obj.min():0.2f}, max={obj.max():0.2f}"
    elif hasattr(obj, "__dict__"):  # Objects
        return obj.__name__
    else:
        return obj


def save_config(data: dataclass, file_path: str):
    """Save config to a YAML file."""
    config_dict = dataclass_to_dict(data)
    with open(file_path, "w") as f:
        yaml.dump(config_dict, f, indent=4)
