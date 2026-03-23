from __future__ import annotations

from ai_emp.agent.runtime.policies import load_node_policy
from ai_emp.skills import load_skill


def describe_attempt_strategy(
    *,
    selected_skill_id: str | None,
    selected_method_id: str | None,
    skill_priority: tuple[str, ...],
) -> str:
    skill_order = ", ".join(skill_priority) or "none"
    skill_id = selected_skill_id or "unassigned"
    method_id = selected_method_id or "unassigned"
    return (
        f"Route into solving skill {skill_id}, keep fallback skill order [{skill_order}], "
        f"start from the initial method hypothesis {method_id}, reduce to a traveling wave, estimate the admissible "
        "degree window, run the profile solver, then execute deterministic family canonicalization, equivalence "
        "collapse, and exact verification. This initial hypothesis is only a starting default and may still fail or "
        "be rejected by deterministic verification and review."
    )


def render_skill_guidance(skill_id: str | None) -> str:
    if not skill_id:
        return "None."
    skill = load_skill(skill_id)
    return skill.body


__all__ = ("describe_attempt_strategy", "load_node_policy", "render_skill_guidance")
