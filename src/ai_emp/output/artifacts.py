from __future__ import annotations

from dataclasses import dataclass

from ai_emp.agent.runtime.policy_context import describe_attempt_strategy
from ai_emp.agent.state import (
    AgentState,
    AttemptRecord,
    AttemptScore,
    BalanceRecommendation,
    PivotDecision,
    ProblemProfile,
    ReviewResult,
    SkillCandidate,
    SkillHistoryEntry,
    ToolExecution,
    VERIFIER_CRITICAL_TOOLS,
    VerificationResult,
    VerificationSnapshot,
    MethodCandidate,
    SolutionPlan,
)
from ai_emp.knowledge.types import KnowledgePacket, MethodCard
from ai_emp.solver.types import (
    EquationFeatures,
    EquationProblem,
    ExactSolution,
    ReductionResult,
    SolutionFamily,
    StepRecord,
)


@dataclass(slots=True, frozen=True)
class SolutionArtifact:
    problem: EquationProblem
    problem_name: str
    equation_features: EquationFeatures | None
    knowledge_packet: KnowledgePacket
    method_cards: tuple[MethodCard, ...]
    method_candidates: tuple[MethodCandidate, ...]
    balance_recommendations: dict[str, BalanceRecommendation]
    skill_candidates: tuple[SkillCandidate, ...]
    selected_skill_id: str | None
    selected_method_id: str | None
    selected_method_title: str | None
    strategy_summary: str | None
    attempt_scores: tuple[AttemptScore, ...]
    reduction: ReductionResult | None
    plans: tuple[SolutionPlan, ...]
    candidate_solutions: tuple[ExactSolution, ...]
    verified_solutions: tuple[ExactSolution, ...]
    solution_families: tuple[SolutionFamily, ...]
    attempt_history: tuple[AttemptRecord, ...]
    reviews: tuple[ReviewResult, ...]
    executions: tuple[ToolExecution, ...]
    raw_branch_count: int
    raw_verified_count: int
    confidence: float
    applied_skills: tuple[str, ...]
    primary_family: SolutionFamily | None
    primary_solution: ExactSolution | None
    alternative_families: tuple[SolutionFamily, ...]
    verification_result: VerificationResult | None
    pivot_decision: PivotDecision | None
    constraints: tuple[str, ...]


@dataclass(slots=True, frozen=True)
class AuditArtifact:
    problem_profile: ProblemProfile | None
    skill_history: tuple[SkillHistoryEntry, ...]
    attempt_history: tuple[AttemptRecord, ...]
    rejected_branches: tuple[ExactSolution, ...]
    failed_checks: tuple[str, ...]
    pivot_decisions: tuple[PivotDecision, ...]
    verification_result: VerificationResult | None
    review_result: ReviewResult | None
    verification_snapshots: tuple[VerificationSnapshot, ...]
    verifier_outputs: tuple[ToolExecution, ...]
    executions: tuple[ToolExecution, ...]
    knowledge_packet: KnowledgePacket
    method_cards: tuple[MethodCard, ...]
    method_candidates: tuple[MethodCandidate, ...]
    skill_candidates: tuple[SkillCandidate, ...]


@dataclass(slots=True, frozen=True)
class UserReportArtifact:
    solution: SolutionArtifact
    audit: AuditArtifact
    llm_summary: str | None
    title: str
    summary: str


def build_solution_artifact(state: AgentState) -> SolutionArtifact:
    primary_family = state.solution_families[0] if state.solution_families else None
    primary_solution = _family_representative(primary_family, state.candidate_solutions) if primary_family else None
    alternative_families = tuple(family for family in state.solution_families if family is not primary_family)
    raw_verified = tuple(
        solution for solution in state.candidate_solutions if solution.verified and solution.branch_type == "nontrivial"
    )
    confidence = state.pivot_decision.confidence if state.pivot_decision is not None else 0.0
    applied_skills = tuple(
        dict.fromkeys(
            entry.skill_id
            for entry in state.skill_history
            if entry.action == "activate"
        )
    )
    selected_method_title = next(
        (card.title for card in state.method_cards if card.method_id == state.selected_method_id),
        None,
    )
    return SolutionArtifact(
        problem_name=state.problem.name,
        equation_features=state.equation_features,
        knowledge_packet=state.knowledge_packet,
        method_cards=tuple(state.method_cards),
        method_candidates=tuple(state.method_candidates),
        balance_recommendations=dict(state.balance_recommendations),
        skill_candidates=tuple(state.skill_candidates),
        selected_skill_id=state.selected_skill_id,
        selected_method_id=state.selected_method_id,
        selected_method_title=selected_method_title,
        strategy_summary=describe_attempt_strategy(
            selected_skill_id=state.selected_skill_id,
            selected_method_id=state.selected_method_id,
            skill_priority=state.current_attempt.skill_priority,
        ),
        attempt_scores=tuple(state.attempt_scores),
        reduction=state.reduction,
        plans=tuple(state.plans),
        candidate_solutions=tuple(state.candidate_solutions),
        verified_solutions=raw_verified,
        solution_families=tuple(state.solution_families),
        attempt_history=tuple(state.attempt_history),
        reviews=tuple(state.reviews),
        executions=tuple(state.executions),
        problem=state.problem,
        raw_branch_count=len(state.candidate_solutions),
        raw_verified_count=len(raw_verified),
        confidence=confidence,
        applied_skills=applied_skills,
        primary_family=primary_family,
        primary_solution=primary_solution,
        alternative_families=alternative_families,
        verification_result=state.verification_result,
        pivot_decision=state.pivot_decision,
        constraints=tuple(dict.fromkeys(state.attempt_state.parameter_constraints)),
    )


def build_audit_artifact(state: AgentState) -> AuditArtifact:
    archived_rejection_reasons = tuple(
        reason
        for record in state.attempt_history
        for reason in record.rejection_reasons
    )
    archived_failed_checks = tuple(
        check
        for record in state.attempt_history
        if record.verification_result is not None
        for check in record.verification_result.failed_checks
    )
    failed_checks = tuple(
        dict.fromkeys(
            [
                *archived_rejection_reasons,
                *archived_failed_checks,
                *state.attempt_state.rejection_reasons,
                *(state.verification_result.failed_checks if state.verification_result is not None else ()),
                *(state.pivot_decision.failed_checks if state.pivot_decision is not None else ()),
            ]
        )
    )
    pivot_decisions = tuple(record.pivot_decision for record in state.attempt_history if record.pivot_decision is not None)
    verification_snapshots = tuple(state.attempt_state.verification_snapshots)
    rejected_branches = tuple(state.attempt_state.rejected_branches)
    verifier_outputs = tuple(
        execution
        for record in state.attempt_history
        for execution in record.executions
        if execution.tool_name in VERIFIER_CRITICAL_TOOLS
    )
    return AuditArtifact(
        problem_profile=state.problem_profile,
        skill_history=tuple(state.skill_history),
        attempt_history=tuple(state.attempt_history),
        rejected_branches=rejected_branches,
        failed_checks=failed_checks,
        pivot_decisions=pivot_decisions,
        verification_result=state.verification_result,
        review_result=state.review_result,
        verification_snapshots=verification_snapshots,
        verifier_outputs=verifier_outputs,
        executions=tuple(state.executions),
        knowledge_packet=state.knowledge_packet,
        method_cards=tuple(state.method_cards),
        method_candidates=tuple(state.method_candidates),
        skill_candidates=tuple(state.skill_candidates),
    )


def build_user_report(state: AgentState, llm_summary: str | None) -> UserReportArtifact:
    solution = build_solution_artifact(state)
    audit = build_audit_artifact(state)
    summary = (
        f"{solution.problem.name}: {len(solution.solution_families)} verified exact family(ies), "
        f"decision={state.pivot_decision.decision_type if state.pivot_decision is not None else 'unknown'}, "
        f"confidence={solution.confidence:.2f}."
    )
    return UserReportArtifact(
        solution=solution,
        audit=audit,
        llm_summary=llm_summary,
        title=f"{state.problem.name} Solution Report",
        summary=summary,
    )


def _family_representative(
    family: SolutionFamily | None,
    solutions: tuple[ExactSolution, ...],
) -> ExactSolution | None:
    if family is None:
        return None
    solution_map = {solution.solution_id: solution for solution in solutions}
    return solution_map.get(family.representative_solution_id)
