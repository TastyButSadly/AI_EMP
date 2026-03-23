from __future__ import annotations

from ai_emp.agent.state import MethodCandidate, SkillCandidate
from ai_emp.skills.catalog import SkillPackage
from ai_emp.solver.types import EquationFeatures


def rank_solving_skills(
    *,
    skills: tuple[SkillPackage, ...],
    features: EquationFeatures | None,
    method_candidates: tuple[MethodCandidate, ...] = (),
) -> tuple[SkillCandidate, ...]:
    ranked: list[SkillCandidate] = []
    for skill in skills:
        score = 0
        reasons: list[str] = []

        if skill.config.skill_id == "logistic" and features is not None:
            if any(tag in features.equation_classes for tag in ("reaction-diffusion", "fisher-like")):
                score += 24
                reasons.append("reaction-diffusion / fisher-like structure (+24)")
            if "front-like" in features.expected_wave_behaviors:
                score += 12
                reasons.append("front-like behavior (+12)")
            if "newell-whitehead" in features.equation_classes:
                score -= 12
                reasons.append("newell-whitehead structure should defer to tanh symmetry (-12)")

        if skill.config.skill_id == "tanh" and features is not None:
            if "newell-whitehead" in features.equation_classes:
                score += 30
                reasons.append("newell-whitehead structure (+30)")
            if "front-like" in features.expected_wave_behaviors:
                score += 8
                reasons.append("front-like behavior (+8)")

        if skill.config.skill_id == "riccati" and features is not None:
            if any(tag in features.equation_classes for tag in ("burgers-like", "mixed-convective")):
                score += 28
                reasons.append("burgers-like / mixed-convective structure (+28)")
            if "shock-like" in features.expected_wave_behaviors:
                score += 10
                reasons.append("shock-like behavior (+10)")

        if skill.config.skill_id == "dispersive_solitary" and features is not None:
            if any(tag in features.equation_classes for tag in ("kdv-like", "mkdv-like")):
                score += 30
                reasons.append("dispersive structure (+30)")
            if "solitary-like" in features.expected_wave_behaviors:
                score += 10
                reasons.append("solitary-like behavior (+10)")

        if skill.config.preferred_method_id is not None:
            match = next(
                (item for item in method_candidates if item.method_id == skill.config.preferred_method_id),
                None,
            )
            if match is not None:
                method_score = 12 if method_candidates and method_candidates[0].method_id == match.method_id else 7
                score += method_score
                reasons.append(f"method alignment: {match.method_id} (+{method_score})")

        ranked.append(
            SkillCandidate(
                skill_id=skill.config.skill_id,
                title=skill.config.description,
                score=score,
                reasons=tuple(reasons) if reasons else ("default skill order",),
                preferred_method_id=skill.config.preferred_method_id,
            )
        )

    ranked.sort(key=lambda item: (-item.score, item.skill_id))
    return tuple(ranked)
