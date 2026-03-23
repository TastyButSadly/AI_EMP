from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ai_emp.infra.llm.openai_provider import OpenAIProvider
from ai_emp.infra.settings import Settings
from ai_emp.knowledge.ingest import ingest_corpus


@dataclass(slots=True, frozen=True)
class IngestResult:
    manifest: list[dict[str, object]]
    output_dir: Path


def run_corpus_ingest(
    input_dir: str | Path,
    *,
    output_dir: str | Path,
    env_file: str | Path | None = ".env",
) -> IngestResult:
    settings = Settings.load(env_file)
    provider = OpenAIProvider(settings)
    destination = Path(output_dir)
    manifest = ingest_corpus(input_dir, destination, provider=provider)
    return IngestResult(manifest=manifest, output_dir=destination)
