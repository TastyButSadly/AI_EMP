from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


def _load_env_file(env_file: Path | None) -> dict[str, str]:
    if env_file is None or not env_file.exists():
        return {}

    values: dict[str, str] = {}
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _env_value(name: str, defaults: dict[str, str], fallback: str) -> str:
    return os.environ.get(name, defaults.get(name, fallback))


@dataclass(slots=True, frozen=True)
class Settings:
    llm_api_key: str = ""
    llm_base_url: str = "https://llm-chat.sk.appliedai.ru/api"
    llm_model: str = "MiniMaxAI/MiniMax-M2.5"
    llm_timeout_s: float = 120.0
    llm_max_retries: int = 2

    @classmethod
    def load(cls, env_file: str | Path | None = ".env") -> Settings:
        path = Path(env_file) if env_file is not None else None
        defaults = _load_env_file(path)
        return cls(
            llm_api_key=_env_value("LLM_API_KEY", defaults, ""),
            llm_base_url=_env_value("LLM_BASE_URL", defaults, "https://llm-chat.sk.appliedai.ru/api"),
            llm_model=_env_value("LLM_MODEL", defaults, "MiniMaxAI/MiniMax-M2.5"),
            llm_timeout_s=float(_env_value("LLM_TIMEOUT_S", defaults, "120")),
            llm_max_retries=int(_env_value("LLM_MAX_RETRIES", defaults, "2")),
        )
