from __future__ import annotations

from functools import lru_cache
from pathlib import Path


PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8").strip()


def load_role_prompt(name: str) -> str:
    role_prompt = load_prompt(name)
    domain_prompt = load_prompt("domain_knowledge.md")
    return f"{role_prompt}\n\n{domain_prompt}"
