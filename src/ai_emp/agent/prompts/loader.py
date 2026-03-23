from __future__ import annotations

from functools import lru_cache
from importlib.resources import files


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    return files(__package__).joinpath(name).read_text(encoding="utf-8").strip()


def load_role_prompt(name: str) -> str:
    role_prompt = load_prompt(name)
    domain_prompt = load_prompt("domain_knowledge.md")
    return f"{role_prompt}\n\n{domain_prompt}"
