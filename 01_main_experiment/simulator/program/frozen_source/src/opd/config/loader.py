from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from src.opd.config.models import ExperimentConfig


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return ExperimentConfig.model_validate(raw)


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def resolved_manifest(config: ExperimentConfig, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = config.model_dump()
    if extra:
        payload.update(extra)
    return payload
