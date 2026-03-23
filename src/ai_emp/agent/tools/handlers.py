from __future__ import annotations

from ai_emp.agent.state import AgentState, FAILURE_TAXONOMY, MethodCandidate, ToolExecution
from ai_emp.agent.tools.registry import ToolContext
from ai_emp.knowledge.corpus import METHOD_CARDS, knowledge_packet_detail_lines, retrieve_knowledge
from ai_emp.knowledge.types import BenchmarkCase, EquationFamilyNote, KnowledgePacket, MethodCard, MethodPlaybook
from ai_emp.solver.balance import recommend_balance
from ai_emp.solver.families import build_solution_families, render_solution_family_detail
from ai_emp.solver.features import extract_equation_features
from ai_emp.solver.profiles import MODIFIED_KUDRYASHOV_LOGISTIC, TANH_SECH2, resolve_profile
from ai_emp.solver.reduction import reduce_to_traveling_wave
from ai_emp.solver.solving import solve_with_profile
from ai_emp.solver.types import ExactSolution as SolverExactSolution
from ai_emp.solver.types import EquationFeatures


def inspect_equation_tool(context: ToolContext, _: dict[str, object]) -> ToolExecution:
    state = context.state
    features = extract_equation_features(state.problem)
    state.equation_features = features
    state.method_cards = list(METHOD_CARDS)
    summary = (
        f"Equation inspected: max x-order={features.max_x_order}, max t-order={features.max_t_order}, "
        f"estimated field degree={features.nonlinear_degree}."
    )
    details = (
        f"Equation classes: {', '.join(features.equation_classes)}",
        f"Derivative signature: {', '.join(features.derivative_signature) or 'none'}",
        f"Expected traveling-wave behaviors: {', '.join(features.expected_wave_behaviors)}",
    )
    execution = _execution(
        state,
        "inspect_equation",
        summary,
        details,
        raw_result={
            "equation_classes": features.equation_classes,
            "derivative_signature": features.derivative_signature,
            "expected_wave_behaviors": features.expected_wave_behaviors,
        },
        normalized_result={
            "max_x_order": features.max_x_order,
            "max_t_order": features.max_t_order,
            "nonlinear_degree": features.nonlinear_degree,
            "equation_classes": features.equation_classes,
        },
        machine_judgement="profile_complete",
    )
    state.executions.append(execution)
    return execution


def search_method_guidance_tool(context: ToolContext, arguments: dict[str, object]) -> ToolExecution:
    state = context.state
    query = str(arguments.get("query", ""))
    stage = str(arguments.get("stage", "active") or "active")
    node_stage = str(arguments.get("node_stage") or "").strip() or None
    skill_id = str(arguments.get("skill_id") or "").strip() or None
    skill_ids = tuple(str(item) for item in arguments.get("skill_ids", []) if item)
    if state.equation_features is None:
        state.equation_features = extract_equation_features(state.problem)
    packet = retrieve_knowledge(
        query,
        features=state.equation_features,
        stage=stage,
        node_stage=node_stage,
        skill_id=skill_id,
        skill_ids=skill_ids,
    )
    state.knowledge_packet = packet
    details = knowledge_packet_detail_lines(packet)
    status = "ok" if (packet.total_records() or packet.routing_signal_count()) else "empty"
    if stage == "routing":
        summary = (
            f"Retrieved a routing packet with {packet.routing_signal_count()} routing signal(s) "
            f"from {packet.total_records()} supporting corpus record(s)."
        )
        normalized_result = {
            "stage": stage,
            "node_stage": node_stage,
            "skill_id": skill_id,
            "skill_ids": skill_ids,
            "descriptors": packet.descriptors,
            "applicability_notes": packet.applicability_notes,
            "exclusion_rules": packet.exclusion_rules,
            "routing_hints": packet.routing_hints,
            "record_ids": packet.consulted_record_ids(),
        }
    else:
        summary = f"Retrieved active skill packet from {packet.total_records()} typed knowledge record(s)."
        normalized_result = {
            "stage": stage,
            "node_stage": node_stage,
            "skill_id": skill_id,
            "skill_ids": skill_ids,
            "record_counts": {
                "method_playbooks": len(packet.method_playbooks),
                "equation_family_notes": len(packet.equation_family_notes),
                "review_rules": len(packet.review_rules),
                "benchmark_cases": len(packet.benchmark_cases),
            },
            "method_playbook_ids": tuple(playbook.meta.record_id for playbook in packet.method_playbooks),
            "equation_family_note_ids": tuple(note.meta.record_id for note in packet.equation_family_notes),
            "review_rule_ids": tuple(rule.meta.record_id for rule in packet.review_rules),
            "benchmark_case_ids": tuple(case.meta.record_id for case in packet.benchmark_cases),
            "evidence_lines": packet.evidence_lines,
            "record_ids": packet.consulted_record_ids(),
        }
    execution = _execution(
        state,
        "search_method_guidance",
        summary,
        details or ("No validated knowledge records were retrieved.",),
        raw_result={
            "record_ids": packet.consulted_record_ids(),
            "stage": stage,
            "node_stage": node_stage,
            "skill_id": skill_id,
            "skill_ids": skill_ids,
        },
        normalized_result=normalized_result,
        status=status,
        machine_judgement="routing_packet_ready" if stage == "routing" else "active_packet_ready",
        warnings=packet.coverage_gaps,
    )
    state.executions.append(execution)
    return execution


def list_method_profiles_tool(context: ToolContext, _: dict[str, object]) -> ToolExecution:
    state = context.state
    details = tuple(
        (
            f"{card.method_id}: {card.summary} "
            f"Applicability: {card.applicability} "
            f"Classes: {', '.join(card.preferred_equation_classes)} "
            f"Parameter domain: {', '.join(card.parameter_domain) or 'generic real branch'}."
        )
        for card in METHOD_CARDS
        if card.method_id != "traveling_wave"
    )
    execution = _execution(
        state,
        "list_method_profiles",
        f"Listed {len(details)} implemented executable method families.",
        details,
        raw_result={"method_ids": tuple(card.method_id for card in METHOD_CARDS if card.method_id != "traveling_wave")},
        normalized_result={"count": len(details)},
        machine_judgement="registry_listed",
    )
    state.executions.append(execution)
    return execution


def propose_method_candidates_tool(context: ToolContext, _: dict[str, object]) -> ToolExecution:
    state = context.state
    state.method_candidates = build_method_candidates(state)
    details = tuple(_method_candidate_detail(candidate) for candidate in state.method_candidates[:3]) or (
        "No executable method candidate received positive support.",
    )
    execution = _execution(
        state,
        "propose_method_candidates",
        f"Ranked {len(state.method_candidates)} executable method candidate(s).",
        details,
        raw_result={"candidate_ids": tuple(candidate.method_id for candidate in state.method_candidates)},
        normalized_result={
            "top_method_id": state.method_candidates[0].method_id if state.method_candidates else None,
            "candidate_count": len(state.method_candidates),
        },
        machine_judgement="method_candidates_ranked",
    )
    state.executions.append(execution)
    return execution


def reduce_traveling_wave_tool(context: ToolContext, _: dict[str, object]) -> ToolExecution:
    state = context.state
    reduction = reduce_to_traveling_wave(state.problem)
    state.reduction = reduction
    details = tuple(
        f"{step.title}: {step.narrative}" + (f" | expr={step.expression}" if step.expression is not None else "")
        for step in reduction.steps
    )
    execution = _execution(
        state,
        "reduce_traveling_wave",
        f"Reduced the PDE to the ODE {reduction.reduced_equation}.",
        details,
        raw_result={
            "reduced_equation": str(reduction.reduced_equation),
            "wave_expression": str(reduction.wave_expression),
        },
        normalized_result={
            "z_symbol": str(reduction.z_symbol),
            "speed_symbol": str(reduction.speed_symbol),
            "reduced_equation": str(reduction.reduced_equation),
        },
        machine_judgement="reduction_ready",
    )
    state.executions.append(execution)
    return execution


def balance_profile_method_tool(context: ToolContext, arguments: dict[str, object]) -> ToolExecution:
    state = context.state
    if state.reduction is None:
        raise RuntimeError("Traveling-wave reduction must be executed before balance estimation.")
    profile = resolve_profile(str(arguments["profile_id"]))
    recommendation = recommend_balance(state.reduction, profile)
    state.balance_recommendations[profile.method_id] = recommendation
    details = (
        f"Recommended degree={recommendation.recommended_degree}",
        f"Degree window={recommendation.degree_window[0]}..{recommendation.degree_window[1]}",
        recommendation.rationale,
    )
    execution = _execution(
        state,
        "balance_profile_method",
        f"Computed dominant-balance guidance for profile {profile.method_id}.",
        details,
        raw_result={
            "profile_id": profile.method_id,
            "recommended_degree": recommendation.recommended_degree,
            "degree_window": recommendation.degree_window,
            "dominant_balance": recommendation.dominant_balance,
        },
        normalized_result={
            "profile_id": profile.method_id,
            "recommended_degree": recommendation.recommended_degree,
            "degree_window": recommendation.degree_window,
        },
        machine_judgement="balance_ready",
        supporting_conditions=tuple(recommendation.dominant_balance),
    )
    state.executions.append(execution)
    return execution


def run_profile_method_tool(context: ToolContext, arguments: dict[str, object]) -> ToolExecution:
    state = context.state
    if state.reduction is None:
        raise RuntimeError("Traveling-wave reduction must be executed before a profile method.")
    profile = resolve_profile(str(arguments.get("profile_id", MODIFIED_KUDRYASHOV_LOGISTIC.method_id)))
    balance = state.balance_recommendations.get(profile.method_id)
    if balance is None:
        balance = recommend_balance(state.reduction, profile)
        state.balance_recommendations[profile.method_id] = balance

    max_degree = arguments.get("max_degree")
    if max_degree is None:
        degree_window = balance.degree_window
    else:
        requested_max_degree = int(max_degree)
        lower_bound = balance.degree_window[0]
        if requested_max_degree < lower_bound:
            execution = _execution(
                state,
                "run_profile_method",
                (
                    f"Requested max_degree={requested_max_degree} is below the admissible "
                    f"lower bound {lower_bound} for profile {profile.method_id}."
                ),
                (
                    f"Balance-derived degree window starts at {lower_bound}.",
                    "Provide a max_degree that preserves a non-empty admissible search window.",
                ),
                raw_result={
                    "profile_id": profile.method_id,
                    "requested_max_degree": requested_max_degree,
                    "balance_degree_window": balance.degree_window,
                },
                normalized_result={
                    "profile_id": profile.method_id,
                    "requested_max_degree": requested_max_degree,
                    "balance_degree_window": balance.degree_window,
                },
                status="invalid_input",
                machine_judgement="degenerate_balance",
                supporting_conditions=tuple(balance.dominant_balance),
                warnings=("requested max_degree below the admissible lower bound",),
            )
            state.executions.append(execution)
            return execution
        degree_window = (lower_bound, requested_max_degree)
    solutions = solve_with_profile(
        state.problem,
        state.reduction,
        profile,
        degree_window=degree_window,
        balance=balance,
    )
    merged_solutions = _merge_solutions(state.candidate_solutions, solutions)
    warnings: tuple[str, ...] = ()
    if len(merged_solutions) > state.current_attempt.max_branch_candidates:
        merged_solutions = merged_solutions[: state.current_attempt.max_branch_candidates]
        warnings = ("raw branch candidate cap applied",)
    state.candidate_solutions = merged_solutions
    details = tuple(_solution_detail(solution) for solution in solutions) or ("No candidate solution found.",)
    execution = _execution(
        state,
        "run_profile_method",
        f"Profile {profile.method_id} produced {len(solutions)} algebraic branch(es).",
        details,
        raw_result={
            "produced_solution_ids": tuple(solution.solution_id for solution in solutions),
            "kept_solution_ids": tuple(solution.solution_id for solution in state.candidate_solutions),
        },
        normalized_result={
            "profile_id": profile.method_id,
            "produced_count": len(solutions),
            "kept_count": len(state.candidate_solutions),
            "branch_cap": state.current_attempt.max_branch_candidates,
        },
        status="ok" if solutions else "empty",
        machine_judgement="branches_generated" if solutions else "no_family_match",
        supporting_conditions=tuple(_collect_constraints(solutions)),
        warnings=warnings,
    )
    state.executions.append(execution)
    return execution


def verify_solutions_tool(context: ToolContext, _: dict[str, object]) -> ToolExecution:
    state = context.state
    verified_exact = [
        solution for solution in state.candidate_solutions if solution.verified and solution.branch_type != "trivial"
    ]
    verified_family_candidates = [solution for solution in verified_exact if solution.branch_type == "nontrivial"]
    verified_constant = [solution for solution in verified_exact if solution.branch_type == "constant"]
    if state.current_attempt.verification_pass_count >= state.current_attempt.max_verification_passes:
        canonicalization = _verification_canonicalization_payload(
            state.candidate_solutions,
            verified_exact,
            verified_family_candidates,
            verified_constant,
        )
        equivalence_collapse = _verification_equivalence_payload(state.solution_families, verified_family_candidates, ())
        verification_decision = _verification_decision_payload(
            raw_verified_count=len(verified_family_candidates),
            unique_family_count=len(state.solution_families),
            failed_checks=(),
            status="budget_exhausted",
            machine_judgement="verification_budget_exhausted",
            supporting_conditions=(),
            warnings=("verification pass cap reached",),
            exact_verified_count=len(verified_exact),
            constant_exact_count=len(verified_constant),
        )
        execution = _execution(
            state,
            "verify_solutions",
            "Verification pass cap reached for the current attempt.",
            ("No further verifier invocation was executed for this attempt.",),
            raw_result={"attempt": state.current_attempt.attempt_id},
            normalized_result={
                "canonicalization": canonicalization,
                "equivalence_collapse": equivalence_collapse,
                "verification_decision": verification_decision,
            },
            status="budget_exhausted",
            machine_judgement="verification_budget_exhausted",
            warnings=("verification pass cap reached",),
        )
        state.executions.append(execution)
        return execution
    state.current_attempt.verification_pass_count += 1
    canonicalization = _verification_canonicalization_payload(
        state.candidate_solutions,
        verified_exact,
        verified_family_candidates,
        verified_constant,
    )
    state.solution_families = build_solution_families(state.problem, verified_exact)
    branch_lines = tuple(
        (
            f"{solution.method_title}: branch={solution.branch_type}, verified={solution.verified}, "
            f"R_ODE={solution.reduced_residual}, R_PDE={solution.original_residual}"
        )
        for solution in state.candidate_solutions
    ) or ("No candidate solutions were available for verification.",)
    details = branch_lines
    family_lines: tuple[str, ...] = ()
    if state.solution_families:
        family_map = {solution.solution_id: solution for solution in state.candidate_solutions}
        family_lines = tuple(
            render_solution_family_detail(family, family_map[family.representative_solution_id])
            for family in state.solution_families
        )
        details = family_lines + details
    if verified_constant:
        details = details + (
            f"{len(verified_constant)} constant exact branch(es) were retained in audit but not promoted to wave families.",
        )
    failed_checks = list(_verification_failure_codes(state))
    collapse_warnings = []
    if len(verified_family_candidates) > len(state.solution_families) and state.solution_families:
        collapse_warnings.append("equivalent raw branches collapsed during consolidation")
    accepted = bool(state.solution_families) and not failed_checks
    if accepted:
        machine_judgement = "exact_family_verified"
    elif verified_constant and not verified_family_candidates:
        machine_judgement = "only_constant_exact_branches"
    else:
        machine_judgement = "no_verified_family"
    supporting_conditions = tuple(_collect_constraints(verified_exact))
    equivalence_collapse = _verification_equivalence_payload(
        state.solution_families,
        verified_family_candidates,
        tuple(collapse_warnings),
        family_lines=family_lines,
    )
    verification_decision = _verification_decision_payload(
        raw_verified_count=len(verified_family_candidates),
        unique_family_count=len(state.solution_families),
        failed_checks=tuple(failed_checks),
        status="accepted" if accepted else "rejected",
        machine_judgement=machine_judgement,
        supporting_conditions=supporting_conditions,
        warnings=(),
        exact_verified_count=len(verified_exact),
        constant_exact_count=len(verified_constant),
    )
    summary = (
        f"{len(verified_family_candidates)} raw verified nonconstant branch(es) collapsed to "
        f"{len(state.solution_families)} unique exact family(ies)."
    )
    if verified_constant:
        summary += f" {len(verified_constant)} constant exact branch(es) were tracked separately."
    execution = _execution(
        state,
        "verify_solutions",
        summary,
        details,
        raw_result={
            "branch_lines": branch_lines,
            "candidate_solution_ids": tuple(solution.solution_id for solution in state.candidate_solutions),
            "verified_solution_ids": tuple(solution.solution_id for solution in verified_exact),
            "verified_constant_solution_ids": tuple(solution.solution_id for solution in verified_constant),
            "verified_family_candidate_solution_ids": tuple(
                solution.solution_id for solution in verified_family_candidates
            ),
        },
        normalized_result={
            "canonicalization": canonicalization,
            "equivalence_collapse": equivalence_collapse,
            "verification_decision": verification_decision,
        },
        status="accepted" if accepted else "rejected",
        machine_judgement=machine_judgement,
        supporting_conditions=supporting_conditions,
        warnings=tuple(collapse_warnings),
    )
    state.executions.append(execution)
    return execution


def _verification_canonicalization_payload(
    candidate_solutions: list[SolverExactSolution],
    verified_exact: list[SolverExactSolution],
    verified_family_candidates: list[SolverExactSolution],
    verified_constant: list[SolverExactSolution],
) -> dict[str, object]:
    return {
        "candidate_solution_ids": tuple(solution.solution_id for solution in candidate_solutions),
        "verified_solution_ids": tuple(solution.solution_id for solution in verified_exact),
        "verified_family_candidate_solution_ids": tuple(
            solution.solution_id for solution in verified_family_candidates
        ),
        "verified_constant_solution_ids": tuple(solution.solution_id for solution in verified_constant),
    }


def _verification_equivalence_payload(
    solution_families,
    verified_nontrivial: list[SolverExactSolution],
    warnings: tuple[str, ...],
    *,
    family_lines: tuple[str, ...] = (),
) -> dict[str, object]:
    return {
        "family_lines": family_lines,
        "family_ids": tuple(family.family_id for family in solution_families),
        "raw_verified_solution_ids": tuple(solution.solution_id for solution in verified_nontrivial),
        "equivalence_map": {family.family_id: family.member_solution_ids for family in solution_families},
        "warnings": warnings,
    }


def _verification_decision_payload(
    *,
    raw_verified_count: int,
    unique_family_count: int,
    failed_checks: tuple[str, ...],
    status: str,
    machine_judgement: str,
    supporting_conditions: tuple[str, ...],
    warnings: tuple[str, ...],
    exact_verified_count: int = 0,
    constant_exact_count: int = 0,
) -> dict[str, object]:
    return {
        "raw_verified_count": raw_verified_count,
        "exact_verified_count": exact_verified_count,
        "constant_exact_count": constant_exact_count,
        "unique_family_count": unique_family_count,
        "failed_checks": failed_checks,
        "status": status,
        "machine_judgement": machine_judgement,
        "supporting_conditions": supporting_conditions,
        "warnings": warnings,
    }


def finish_tool(context: ToolContext, arguments: dict[str, object]) -> ToolExecution:
    summary = str(arguments.get("summary", "Tool loop finished."))
    execution = _execution(
        context.state,
        "finish",
        summary,
        (),
        raw_result={"summary": summary},
        normalized_result={"summary": summary},
        machine_judgement="attempt_finished",
    )
    context.state.executions.append(execution)
    return execution


def build_method_candidates(state: AgentState) -> list[MethodCandidate]:
    if state.equation_features is None:
        state.equation_features = extract_equation_features(state.problem)
    if state.knowledge_packet.total_records() == 0:
        state.knowledge_packet = retrieve_knowledge(features=state.equation_features, stage="routing")

    features = state.equation_features
    packet = state.knowledge_packet
    candidates: list[MethodCandidate] = []
    for card in METHOD_CARDS:
        if card.method_id == "traveling_wave":
            continue

        score = 0
        reasons: list[str] = []
        support_record_ids: list[str] = []

        class_overlap = sorted(set(card.preferred_equation_classes) & set(features.equation_classes))
        if class_overlap:
            class_score = 24 + 8 * len(class_overlap)
            score += class_score
            reasons.append(f"class overlap: {', '.join(class_overlap)} (+{class_score})")

        behavior_score, behavior_reason = _wave_behavior_support(card.method_id, features.expected_wave_behaviors)
        if behavior_score:
            score += behavior_score
            reasons.append(f"{behavior_reason} (+{behavior_score})")

        routing_score, routing_reasons, routing_support = _routing_packet_support(card, packet)
        score += routing_score
        reasons.extend(routing_reasons)
        support_record_ids.extend(routing_support)

        playbook_score, playbook_reasons, playbook_support = _playbook_support(card, features, packet.method_playbooks)
        score += playbook_score
        reasons.extend(playbook_reasons)
        support_record_ids.extend(playbook_support)

        family_score, family_reasons, family_support = _equation_note_support(card, features, packet.equation_family_notes)
        score += family_score
        reasons.extend(family_reasons)
        support_record_ids.extend(family_support)

        benchmark_score, benchmark_reasons, benchmark_support = _benchmark_support(card, features, packet.benchmark_cases)
        score += benchmark_score
        reasons.extend(benchmark_reasons)
        support_record_ids.extend(benchmark_support)

        penalty_score, penalty_reasons = _knowledge_penalties(card, features, packet, state)
        score -= penalty_score
        reasons.extend(penalty_reasons)
        if packet.stage == "routing":
            support_record_ids.extend(packet.routing_support_map.get(card.method_id, ()))

        if score <= 0:
            continue
        candidates.append(
            MethodCandidate(
                method_id=card.method_id,
                title=card.title,
                score=score,
                reasons=tuple(reasons),
                support_record_ids=tuple(dict.fromkeys(support_record_ids)),
            )
        )

    candidates.sort(key=lambda item: (-item.score, item.method_id))
    return candidates


def _solution_detail(solution: SolverExactSolution) -> str:
    return (
        f"{solution.method_title} (degree={solution.degree}, branch={solution.branch_type}, verified={solution.verified}): "
        f"u(x,t)={solution.canonical_field_solution}; R_PDE={solution.original_residual}"
    )


def _method_candidate_detail(candidate: MethodCandidate) -> str:
    reasons = "; ".join(candidate.reasons) or "no explicit support lines"
    return f"{candidate.method_id}: score={candidate.score}; {reasons}"


def _merge_solutions(existing: list[SolverExactSolution], incoming: list[SolverExactSolution]) -> list[SolverExactSolution]:
    seen = {solution.solution_id for solution in existing}
    merged = list(existing)
    for solution in incoming:
        if solution.solution_id not in seen:
            merged.append(solution)
            seen.add(solution.solution_id)
    return merged


def _execution(
    state: AgentState,
    tool_name: str,
    summary: str,
    details: tuple[str, ...],
    *,
    raw_result: dict[str, object] | None = None,
    normalized_result: dict[str, object] | None = None,
    status: str = "ok",
    machine_judgement: str = "informational",
    supporting_conditions: tuple[str, ...] = (),
    warnings: tuple[str, ...] = (),
) -> ToolExecution:
    return ToolExecution(
        tool_name=tool_name,
        summary=summary,
        details=details,
        attempt=state.current_attempt.attempt_id,
        raw_result=raw_result,
        normalized_result=normalized_result,
        status=status,
        machine_judgement=machine_judgement,
        supporting_conditions=supporting_conditions,
        warnings=warnings,
    )


def _collect_constraints(solutions: list[SolverExactSolution]) -> list[str]:
    constraints: list[str] = []
    for solution in solutions:
        for constraint in solution.parameter_constraints:
            if constraint not in constraints:
                constraints.append(constraint)
    return constraints


def _has_inconsistent_constraints(constraints: tuple[str, ...]) -> bool:
    return any(
        marker in constraint.lower()
        for constraint in constraints
        for marker in ("inconsistent", "contradiction", "impossible")
    )


def _verification_failure_codes(state: AgentState) -> tuple[str, ...]:
    failed: list[str] = []
    verified_family_candidates = [
        solution for solution in state.candidate_solutions if solution.verified and solution.branch_type == "nontrivial"
    ]
    if state.reduction is None:
        failed.append("reduction_not_admissible")
    if not state.solution_families:
        failed.append("no_family_match")
    if any(not _is_symbolically_zero(solution.original_residual) for solution in verified_family_candidates):
        failed.append("residual_not_zero")
    if any(_has_inconsistent_constraints(solution.parameter_constraints) for solution in verified_family_candidates):
        failed.append("inconsistent_constraints")
    return tuple(dict.fromkeys(code for code in failed if code in FAILURE_TAXONOMY))


def _is_symbolically_zero(expression) -> bool:
    if expression == 0:
        return True
    try:
        zero_equivalence = expression.equals(0)
    except Exception:
        return False
    return zero_equivalence is True


def _wave_behavior_support(method_id: str, expected_wave_behaviors: tuple[str, ...]) -> tuple[int, str]:
    expected = set(expected_wave_behaviors)
    if method_id == MODIFIED_KUDRYASHOV_LOGISTIC.method_id and "front-like" in expected:
        return 12, "expected front-like behavior matches the logistic family"
    if method_id == TANH_SECH2.method_id and "solitary-like" in expected:
        return 12, "expected solitary-like behavior matches the tanh / sech^2 family"
    if method_id == "general_riccati" and "shock-like" in expected:
        return 12, "expected shock-like behavior matches the Riccati family"
    return 0, ""


def _playbook_support(
    card: MethodCard,
    features: EquationFeatures,
    playbooks: tuple[MethodPlaybook, ...],
) -> tuple[int, list[str], list[str]]:
    score = 0
    reasons: list[str] = []
    support_record_ids: list[str] = []
    for playbook in playbooks:
        if playbook.method_id != card.method_id:
            continue
        local = 10
        class_overlap = sorted(set(features.equation_classes) & set(playbook.preferred_equation_classes))
        wave_overlap = sorted(set(features.expected_wave_behaviors) & set(playbook.expected_wave_behaviors))
        local += 6 * len(class_overlap)
        local += 5 * len(wave_overlap)
        score += local
        support_record_ids.append(playbook.meta.record_id)
        reasons.append(
            f"playbook {playbook.meta.record_id} supports {card.method_id} (+{local})"
            + (f"; classes={class_overlap}" if class_overlap else "")
            + (f"; wave={wave_overlap}" if wave_overlap else "")
        )
    return score, reasons, support_record_ids


def _routing_packet_support(
    card: MethodCard,
    packet: KnowledgePacket,
) -> tuple[int, list[str], list[str]]:
    if packet.stage != "routing":
        return 0, [], []

    method_tokens = _method_tokens(card.method_id)
    score = 0
    reasons: list[str] = []
    support_record_ids: list[str] = []

    positive_lines = [
        *packet.descriptors,
        *packet.applicability_notes,
        *packet.routing_hints,
    ]
    negative_lines = list(packet.exclusion_rules)

    if _routing_lines_match(positive_lines, method_tokens):
        score += 14
        reasons.append(f"routing packet points to {card.method_id} (+14)")
        support_record_ids.extend(_routing_support_ids(positive_lines, method_tokens))
    if _routing_lines_match(packet.applicability_notes, method_tokens):
        score += 8
        reasons.append(f"routing applicability supports {card.method_id} (+8)")
        support_record_ids.extend(_routing_support_ids(packet.applicability_notes, method_tokens))
    if _routing_negative_match(negative_lines, method_tokens):
        score -= 12
        reasons.append(f"routing exclusions disfavor {card.method_id} (-12)")

    if not support_record_ids:
        support_record_ids.extend(packet.record_ids[:2])
    return score, reasons, support_record_ids


def _equation_note_support(
    card: MethodCard,
    features: EquationFeatures,
    family_notes: tuple[EquationFamilyNote, ...],
) -> tuple[int, list[str], list[str]]:
    score = 0
    reasons: list[str] = []
    support_record_ids: list[str] = []
    for note in family_notes:
        if card.method_id not in note.preferred_methods_ranked:
            continue
        if not _note_matches_features(note, features):
            continue
        rank_bonus = max(6, 28 - 6 * note.preferred_methods_ranked.index(card.method_id))
        score += rank_bonus
        support_record_ids.append(note.meta.record_id)
        reasons.append(f"equation-family note {note.meta.record_id} ranks {card.method_id} favorably (+{rank_bonus})")
    return score, reasons, support_record_ids


def _benchmark_support(
    card: MethodCard,
    features: EquationFeatures,
    benchmark_cases: tuple[BenchmarkCase, ...],
) -> tuple[int, list[str], list[str]]:
    score = 0
    reasons: list[str] = []
    support_record_ids: list[str] = []
    for case in benchmark_cases:
        if case.expected_method != card.method_id:
            continue
        if not _benchmark_matches_features(case, features):
            continue
        local = 18
        if case.expected_degree_window[0] == case.expected_degree_window[1]:
            local += 2
        score += local
        support_record_ids.append(case.meta.record_id)
        reasons.append(f"benchmark case {case.meta.record_id} matches the current structure (+{local})")
    return score, reasons, support_record_ids


def _knowledge_penalties(
    card: MethodCard,
    features: EquationFeatures,
    packet: KnowledgePacket,
    state: AgentState,
) -> tuple[int, list[str]]:
    penalty = 0
    reasons: list[str] = []
    for playbook in packet.method_playbooks:
        if playbook.method_id != card.method_id:
            continue
        for item in playbook.avoid_when:
            if _text_matches_features(item, features):
                penalty += 18
                reasons.append(f"playbook {playbook.meta.record_id} avoid_when matched current features (-18)")
                break
        for item in playbook.required_preconditions:
            if not _precondition_satisfied(item, features):
                penalty += 8
                reasons.append(f"playbook {playbook.meta.record_id} has an unmet precondition (-8)")
                break
        if state.attempt_history and any(record.selected_method_id == card.method_id for record in state.attempt_history):
            if playbook.pivot_signals:
                penalty += 6
                reasons.append(f"pivot signals suggest not repeating {card.method_id} unchanged (-6)")

    for note in packet.equation_family_notes:
        if card.method_id in note.disfavored_methods and _note_matches_features(note, features):
            penalty += 14
            reasons.append(f"equation-family note {note.meta.record_id} disfavors {card.method_id} here (-14)")
    for case in packet.benchmark_cases:
        if case.expected_method != card.method_id and _benchmark_matches_features(case, features):
            penalty += 12
            reasons.append(f"benchmark case {case.meta.record_id} points to a different family (-12)")

    if packet.stage == "routing":
        if _routing_negative_match(packet.exclusion_rules, _method_tokens(card.method_id)):
            penalty += 10
            reasons.append(f"routing exclusions point away from {card.method_id} (-10)")
    return penalty, reasons


def _note_matches_features(note: EquationFamilyNote, features: EquationFeatures) -> bool:
    primary_class = _primary_equation_class(features)
    note_tokens = {note.equation_family_id, *note.meta.tags}
    if primary_class is not None:
        if primary_class in note_tokens:
            return True
        if primary_class in {"fisher-like", "scaled-fisher-like", "newell-whitehead", "burgers-like", "kdv-like", "mkdv-like"}:
            return False
    return bool(set(features.equation_classes) & set(note.meta.tags) or set(features.expected_wave_behaviors) & set(note.wave_regimes))


def _benchmark_matches_features(case: BenchmarkCase, features: EquationFeatures) -> bool:
    primary_class = _primary_equation_class(features)
    benchmark_tokens = {case.family, *case.meta.tags}
    if primary_class is not None:
        if primary_class in benchmark_tokens:
            return True
        if primary_class in {"fisher-like", "scaled-fisher-like", "newell-whitehead", "burgers-like", "kdv-like", "mkdv-like"}:
            return False
    return bool(set(features.equation_classes) & benchmark_tokens or set(features.expected_wave_behaviors) & benchmark_tokens)


def _primary_equation_class(features: EquationFeatures) -> str | None:
    for tag in ("newell-whitehead", "scaled-fisher-like", "mkdv-like", "kdv-like", "burgers-like", "fisher-like"):
        if tag in features.equation_classes:
            return tag
    if "reaction-diffusion" in features.equation_classes:
        return "reaction-diffusion"
    return None


def _precondition_satisfied(precondition: str, features: EquationFeatures) -> bool:
    lowered = precondition.lower()
    if "front-like" in lowered:
        return "front-like" in features.expected_wave_behaviors
    if "solitary-like" in lowered:
        return "solitary-like" in features.expected_wave_behaviors
    if "shock-like" in lowered:
        return "shock-like" in features.expected_wave_behaviors
    if "reaction-diffusion" in lowered:
        return "reaction-diffusion" in features.equation_classes
    if "kdv-like" in lowered:
        return "kdv-like" in features.equation_classes
    if "mkdv-like" in lowered:
        return "mkdv-like" in features.equation_classes
    if "burgers-like" in lowered or "convective" in lowered:
        return "burgers-like" in features.equation_classes or "mixed-convective" in features.equation_classes
    return True


def _text_matches_features(text: str, features: EquationFeatures) -> bool:
    lowered = text.lower()
    if "third-order" in lowered and features.max_x_order >= 3:
        return True
    if "front" in lowered and "front-like" in features.expected_wave_behaviors:
        return True
    if "solitary" in lowered and "solitary-like" in features.expected_wave_behaviors:
        return True
    if "shock" in lowered and "shock-like" in features.expected_wave_behaviors:
        return True
    context_tokens = _context_tokens(features)
    return bool(_tokenize(lowered) & context_tokens)


def _context_tokens(features: EquationFeatures) -> set[str]:
    payload = " ".join(
        (
            " ".join(features.equation_classes),
            " ".join(features.expected_wave_behaviors),
            " ".join(features.derivative_signature),
            str(features.max_x_order),
            str(features.max_t_order),
            "third-order" if features.max_x_order >= 3 else "",
            "second-order" if features.max_x_order == 2 else "",
            "dispersive" if any(tag in features.equation_classes for tag in ("kdv-like", "mkdv-like")) else "",
            "reaction-diffusion" if "reaction-diffusion" in features.equation_classes else "",
            "convective" if any(tag in features.equation_classes for tag in ("burgers-like", "mixed-convective")) else "",
        )
    )
    return _tokenize(payload)


def _tokenize(text: str) -> set[str]:
    return {token.lower() for token in text.replace("/", " ").replace("^2", " ").split() if token}


def _method_tokens(method_id: str) -> tuple[str, ...]:
    if method_id == MODIFIED_KUDRYASHOV_LOGISTIC.method_id:
        return ("modified_kudryashov_logistic", "logistic", "kudryashov")
    if method_id == TANH_SECH2.method_id:
        return ("tanh_sech2", "tanh", "sech", "dispersive_solitary")
    if method_id == "general_riccati":
        return ("general_riccati", "riccati")
    return (method_id,)


def _routing_lines_match(lines: list[str] | tuple[str, ...], method_tokens: tuple[str, ...]) -> bool:
    lowered_lines = [line.lower() for line in lines]
    return any(token in line for token in method_tokens for line in lowered_lines)


def _routing_negative_match(lines: list[str] | tuple[str, ...], method_tokens: tuple[str, ...]) -> bool:
    lowered_lines = [line.lower() for line in lines]
    return any(
        token in line and any(cue in line for cue in ("avoid", "disfavored", "reject", "not be routed"))
        for token in method_tokens
        for line in lowered_lines
    )


def _routing_support_ids(lines: list[str] | tuple[str, ...], method_tokens: tuple[str, ...]) -> list[str]:
    record_ids: list[str] = []
    for line in lines:
        lowered = line.lower()
        if not any(token in lowered for token in method_tokens):
            continue
        prefix, _, _ = line.partition(":")
        record_id = prefix.strip()
        if record_id and record_id not in record_ids:
            record_ids.append(record_id)
    return record_ids
