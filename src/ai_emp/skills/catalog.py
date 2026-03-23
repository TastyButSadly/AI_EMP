from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ai_emp.agent.state import SkillCatalogEntry
from ai_emp.infra.paths import project_root


@dataclass(slots=True, frozen=True)
class SkillConfig:
    skill_id: str
    version: str
    description: str
    kind: str
    preferred_method_id: str | None = None
    allowed_tools: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class SkillPackage:
    config: SkillConfig
    body: str
    path: Path


def skills_root() -> Path:
    return project_root() / ".agents" / "skills"


def discover_skill_catalog(root: Path | None = None) -> tuple[SkillCatalogEntry, ...]:
    resolved_root = root or skills_root()
    if not resolved_root.exists():
        return ()

    entries: list[SkillCatalogEntry] = []
    for skill_dir in sorted(path for path in resolved_root.iterdir() if path.is_dir()):
        if not (skill_dir / "skill.yaml").exists():
            continue
        package = load_skill(skill_dir.name, root=resolved_root)
        entries.append(
            SkillCatalogEntry(
                skill_id=package.config.skill_id,
                version=package.config.version,
                description=package.config.description,
                allowed_tools=package.config.allowed_tools,
                preferred_method_id=package.config.preferred_method_id,
                kind=package.config.kind,
            )
        )
    return tuple(entries)


def load_skill(skill_id: str, *, root: Path | None = None) -> SkillPackage:
    resolved_root = root or skills_root()
    skill_dir = resolved_root / skill_id
    config_path = skill_dir / "skill.yaml"
    body_path = skill_dir / "SKILL.md"
    if not config_path.exists():
        raise FileNotFoundError(f"Skill config does not exist: {skill_id}")
    if not body_path.exists():
        raise FileNotFoundError(f"Skill body does not exist: {skill_id}")

    config = _parse_skill_config(config_path)
    body = body_path.read_text(encoding="utf-8").strip()
    return SkillPackage(config=config, body=body, path=skill_dir)


def _parse_skill_config(path: Path) -> SkillConfig:
    payload = _parse_yaml_subset(path.read_text(encoding="utf-8"))
    return SkillConfig(
        skill_id=str(payload["skill_id"]),
        version=str(payload.get("version", "1")),
        description=str(payload["description"]),
        kind=str(payload.get("kind", "solving")),
        preferred_method_id=payload.get("preferred_method_id"),
        allowed_tools=tuple(payload.get("allowed_tools", [])),
    )


def _parse_yaml_subset(raw_text: str) -> dict[str, object]:
    fields: dict[str, object] = {}
    lines = raw_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            index += 1
            continue
        if ":" not in stripped:
            raise ValueError(f"Unsupported yaml line: {line}")

        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip()
        if value:
            fields[key] = _strip_quotes(value)
            index += 1
            continue

        items: list[str] = []
        index += 1
        while index < len(lines):
            candidate = lines[index]
            if not candidate.strip():
                index += 1
                continue
            indent = len(candidate) - len(candidate.lstrip(" "))
            if indent < 2:
                break
            stripped_candidate = candidate.strip()
            if not stripped_candidate.startswith("- "):
                raise ValueError(f"Unsupported yaml block line: {candidate}")
            items.append(_strip_quotes(stripped_candidate[2:].strip()))
            index += 1
        fields[key] = items
    return fields


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value
