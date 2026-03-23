from __future__ import annotations

from pathlib import Path


def package_root() -> Path:
    return Path(__file__).resolve().parents[1]


def project_root() -> Path:
    return package_root().parents[1]


def results_root() -> Path:
    return project_root() / "results"


def data_root() -> Path:
    return project_root() / "data"
