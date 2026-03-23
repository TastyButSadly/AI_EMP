from __future__ import annotations

from functools import lru_cache
from importlib.resources import files


@lru_cache(maxsize=None)
def load_node_policy(name: str) -> str:
    filename = name if name.endswith(".md") else f"{name}.md"
    return files(__package__).joinpath(filename).read_text(encoding="utf-8").strip()
