from __future__ import annotations

from pathlib import Path

from ai_emp.infra.settings import Settings


def test_settings_load_llm_values_from_env_file(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "\n".join(
            (
                "LLM_API_KEY=test-secret",
                "LLM_BASE_URL=https://llm-chat.sk.appliedai.ru/api",
                "LLM_MODEL=MiniMaxAI/MiniMax-M2.5",
                "LLM_TIMEOUT_S=15",
                "LLM_MAX_RETRIES=2",
            )
        ),
        encoding="utf-8",
    )

    settings = Settings.load(env_path)

    assert settings.llm_api_key == "test-secret"
    assert settings.llm_base_url == "https://llm-chat.sk.appliedai.ru/api"
    assert settings.llm_model == "MiniMaxAI/MiniMax-M2.5"
    assert settings.llm_timeout_s == 15.0
    assert settings.llm_max_retries == 2
