"""配置加载。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Source:
    name: str
    url: str


@dataclass
class Config:
    sources: list[Source]
    interest_profile: str
    fetch_interval_minutes: int
    db_path: Path


def load_config(path: str | Path = "config.yaml") -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Config(
        sources=[Source(name=s["name"], url=s["url"]) for s in raw["sources"]],
        interest_profile=raw.get("interest_profile", ""),
        fetch_interval_minutes=raw.get("fetch_interval_minutes", 60),
        db_path=Path(raw.get("db_path", "data/intel_hub.db")),
    )
