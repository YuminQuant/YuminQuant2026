"""Registration and lifecycle tags for end-to-end factors."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
from types import MappingProxyType


@dataclass(frozen=True)
class FactorRegistration:
    factor_id: str
    config: Path
    display_name: str
    description: str
    tags: tuple[str, ...]


def factor_registry_path(config_path=None):
    override = os.environ.get("YQ_FACTOR_REGISTRY")
    if override:
        return Path(override).resolve(strict=True)
    if config_path is not None:
        for directory in Path(config_path).resolve().parents:
            candidate = directory / "factor_registry.toml"
            if candidate.is_file():
                return candidate
    return (Path(__file__).resolve().parents[1] / "factor_registry.toml").resolve(strict=True)


def factor_registry(config_path=None):
    path = factor_registry_path(config_path)
    return _read_registry(path, path.stat().st_mtime_ns)


@lru_cache(maxsize=8)
def _read_registry(path, _mtime_ns):
    from yq_ml_alpha.config import _read_toml

    entries = {}
    configs = set()
    for row in _read_toml(path)["factors"]:
        factor_id = row["factor_id"]
        config = Path(row["config"])
        tags = row["tags"]
        if not factor_id or factor_id in entries:
            raise ValueError(f"Duplicate or empty factor ID in {path}: {factor_id!r}")
        if config.is_absolute() or ".." in config.parts or config in configs:
            raise ValueError(f"Invalid or duplicate factor config in {path}: {config}")
        if not isinstance(tags, list) or any(not isinstance(tag, str) or not tag for tag in tags):
            raise ValueError(f"Invalid registration tags in {path} for {factor_id}")
        configs.add(config)
        entries[factor_id] = FactorRegistration(
            factor_id, path.parent / config, row["display_name"], row.get("description", ""), tuple(tags),
        )
    return MappingProxyType(entries)


def factor_registration(factor_id, config_path):
    entries = factor_registry(config_path)
    try:
        entry = entries[factor_id]
    except KeyError:
        raise ValueError(f"Factor {factor_id!r} is missing from factor_registry.toml") from None
    actual = Path(config_path).resolve()
    for registered in entries.values():
        if registered.config == actual and registered.factor_id != factor_id:
            raise ValueError(f"{actual} is registered as {registered.factor_id!r}, not {factor_id!r}")
    return entry
