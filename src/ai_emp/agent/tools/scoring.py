from __future__ import annotations

from ai_emp.agent.state import AgentState, AttemptScore


def score_attempt_state(state: AgentState, attempt: int) -> AttemptScore:
    total_score = 0
    component_lines: list[str] = []

    if state.equation_features is not None:
        total_score += 10
        component_lines.append("structural inspection available (+10)")
    if state.knowledge_packet.total_records():
        note_bonus = min(12, 2 * state.knowledge_packet.total_records())
        total_score += note_bonus
        component_lines.append(
            f"typed corpus context retrieved ({state.knowledge_packet.total_records()} record(s), +{note_bonus})"
        )
    if state.method_candidates:
        candidate_bonus = min(10, state.method_candidates[0].score // 6)
        total_score += candidate_bonus
        component_lines.append(
            f"method candidates ranked; top={state.method_candidates[0].method_id} (+{candidate_bonus})"
        )
    if state.reduction is not None:
        total_score += 20
        component_lines.append("traveling-wave reduction recorded (+20)")
    if state.balance_recommendations:
        total_score += 12
        component_lines.append("dominant-balance guidance recorded (+12)")

    nontrivial_branches = [
        solution for solution in state.candidate_solutions if solution.branch_type == "nontrivial"
    ]
    if nontrivial_branches:
        branch_bonus = min(15, 3 * len(nontrivial_branches))
        total_score += branch_bonus
        component_lines.append(f"nontrivial algebraic branches generated ({len(nontrivial_branches)}, +{branch_bonus})")

    if state.solution_families:
        family_bonus = 40 + 5 * min(3, len(state.solution_families))
        total_score += family_bonus
        component_lines.append(f"unique exact families verified ({len(state.solution_families)}, +{family_bonus})")
        primary_family = state.solution_families[0]
        if primary_family.front_like_status == "proven":
            total_score += 8
            component_lines.append("selected family has proven front-like status (+8)")
        if not primary_family.is_stationary:
            total_score += 5
            component_lines.append("selected family is non-stationary (+5)")
    else:
        component_lines.append("no unique exact family has passed verification (+0)")

    if total_score >= 90:
        verdict = "strong"
    elif total_score >= 65:
        verdict = "promising"
    elif total_score >= 40:
        verdict = "partial"
    else:
        verdict = "weak"
    return AttemptScore(
        attempt=attempt,
        total_score=total_score,
        verdict=verdict,
        component_lines=tuple(component_lines),
    )
