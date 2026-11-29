"""Configuration loading and file integrity helpers for MP308."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS_PATH = PROJECT_ROOT / "params.yaml"


def load_params(params_path: Path | str = DEFAULT_PARAMS_PATH) -> dict[str, Any]:
    """Load pipeline parameters from YAML using yaml.safe_load."""
    path = Path(params_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the repository root."""
    path = Path(relative_or_abs)
    return path if path.is_absolute() else PROJECT_ROOT / path


def file_sha256(file_path: Path | str) -> str:
    """Compute the SHA-256 hex digest of a file without modifying it."""
    path = resolve_path(file_path)
    return hashlib.sha256(path.read_bytes()).hexdigest()
