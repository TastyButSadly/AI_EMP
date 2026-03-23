from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ai_emp.knowledge.types import KnowledgePacket, MethodCard
from ai_emp.solver.types import (
    BalanceRecommendation,
    EquationFeatures,
    EquationProblem,
    ExactSolution,
    ReductionResult,
    SolutionFamily,
)

FAILURE_TAXONOMY: tuple[str, ...] = (
    "reduction_not_admissible",
    "no_family_match",
    "inconsistent_constraints",
    "residual_not_zero",
    "duplicate_branch",
    "degenerate_balance",
    "unsupported_structure",
    "ambiguous_equivalence",
)

VERIFIER_CRITICAL_TOOLS: tuple[str, ...] = (
    "inspect_equation",
    "search_method_guidance",
    "reduce_traveling_wave",
    "balance_profile_method",
    "run_profile_method",
    "verify_solutions",
)


@dataclass(slots=True, frozen=True)
class ToolExecution:
    tool_name: str
    summary: str
    details: tuple[str, ...] = ()
    attempt: int = 1
    raw_result: dict[str, Any] | None = None
    normalized_result: dict[str, Any] | None = None
    status: str = "ok"
    machine_judgement: str = "informational"
    supporting_conditions: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def render_for_prompt(self) -> str:
        body = "\n".join(f"- {line}" for line in self.details)
        if body:
            return f"{self.tool_name}: {self.summary}\n{body}"
        return f"{self.tool_name}: {self.summary}"


@dataclass(slots=True, frozen=True)
class MethodCandidate:
    method_id: str
    title: str
    score: int
    reasons: tuple[str, ...] = ()
    support_record_ids: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class SkillCatalogEntry:
    skill_id: str
    version: str
    description: str
    allowed_tools: tuple[str, ...] = ()
    preferred_method_id: str | None = None
    kind: str = "solving"


@dataclass(slots=True, frozen=True)
class SkillCandidate:
    skill_id: str
    title: str
    score: int
    reasons: tuple[str, ...] = ()
    preferred_method_id: str | None = None


@dataclass(slots=True, frozen=True)
class ActivatedSkill:
    skill_id: str
    version: str
    description: str
    allowed_tools: tuple[str, ...]
    preferred_method_id: str | None = None
    kind: str = "solving"


@dataclass(slots=True, frozen=True)
class SkillHistoryEntry:
    attempt: int
    skill_id: str
    action: str
    reason: str


@dataclass(slots=True, frozen=True)
class ProblemObservedFacts:
    equation_text: str
    normalized_equation_text: str
    variables: tuple[str, ...]
    parameters: tuple[str, ...]
    operators: tuple[str, ...]
    nonlinear_terms: tuple[str, ...]
    derivative_signature: tuple[str, ...]
    max_x_order: int
    max_t_order: int
    nonlinear_degree: int


@dataclass(slots=True, frozen=True)
class ProblemDerivedFeatures:
    candidate_class_tags: tuple[str, ...]
    expected_wave_behavior: tuple[str, ...]
    traveling_wave_admissible: bool
    candidate_reduction_structure: str
    structural_hints: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class ProblemHypotheses:
    likely_family_regime: str
    expected_profile_type: str
    preferred_skill_order: tuple[str, ...] = ()
    likely_constraint_pattern: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class ProblemProfile:
    observed_facts: ProblemObservedFacts
    derived_features: ProblemDerivedFeatures
    hypotheses: ProblemHypotheses


@dataclass(slots=True, frozen=True)
class AttemptScore:
    attempt: int
    total_score: int
    verdict: str
    component_lines: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class PlanStep:
    title: str
    tool_name: str
    arguments: dict[str, Any]
    rationale: str
    success_signal: str
    evidence: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class SolutionPlan:
    objective: str
    steps: tuple[PlanStep, ...]
    stop_condition: str


@dataclass(slots=True, frozen=True)
class ReviewResult:
    accepted: bool
    critique: str
    issues: tuple[str, ...] = ()
    next_step_hints: tuple[str, ...] = ()
    machine_judgement: str = "review_ok"


ReviewFeedback = ReviewResult


@dataclass(slots=True, frozen=True)
class VerificationSnapshot:
    attempt: int
    raw_verified_count: int
    unique_family_count: int
    failed_checks: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class VerificationResult:
    accepted: bool
    raw_result: tuple[str, ...]
    normalized_result: tuple[str, ...]
    status: str
    machine_judgement: str
    supporting_conditions: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    failed_checks: tuple[str, ...] = ()
    raw_verified_count: int = 0
    unique_family_count: int = 0


@dataclass(slots=True, frozen=True)
class PivotDecision:
    decision_type: str
    reason_code: str | None
    evidence: tuple[str, ...] = ()
    failed_checks: tuple[str, ...] = ()
    confidence: float = 0.0


@dataclass(slots=True)
class AttemptState:
    attempt_id: int
    active_skill: str | None = None
    selected_skill_id: str | None = None
    selected_method_id: str | None = None
    skill_priority: tuple[str, ...] = ()
    max_branch_candidates: int = 12
    max_verification_passes: int = 1
    verification_pass_count: int = 0
    executions: list[ToolExecution] = field(default_factory=list)
    plans: list[SolutionPlan] = field(default_factory=list)
    reviews: list[ReviewResult] = field(default_factory=list)
    attempt_scores: list[AttemptScore] = field(default_factory=list)
    reduction_result: ReductionResult | None = None
    balance_result: dict[str, BalanceRecommendation] = field(default_factory=dict)
    profile_equation: str | None = None
    branch_candidates: list[ExactSolution] = field(default_factory=list)
    accepted_branches: list[ExactSolution] = field(default_factory=list)
    rejected_branches: list[ExactSolution] = field(default_factory=list)
    rejection_reasons: list[str] = field(default_factory=list)
    parameter_constraints: list[str] = field(default_factory=list)
    normalization_choices: list[str] = field(default_factory=list)
    equivalence_map: dict[str, tuple[str, ...]] = field(default_factory=dict)
    verification_snapshots: list[VerificationSnapshot] = field(default_factory=list)
    solution_families: list[SolutionFamily] = field(default_factory=list)

@dataclass(slots=True, frozen=True)
class AttemptRecord:
    attempt: int
    selected_skill_id: str | None
    selected_method_id: str | None
    summary: str
    skill_priority: tuple[str, ...] = ()
    rejection_reasons: tuple[str, ...] = ()
    executions: tuple[ToolExecution, ...] = ()
    plans: tuple[SolutionPlan, ...] = ()
    reviews: tuple[ReviewResult, ...] = ()
    attempt_scores: tuple[AttemptScore, ...] = ()
    candidate_solutions: tuple[ExactSolution, ...] = ()
    solution_families: tuple[SolutionFamily, ...] = ()
    verification_result: VerificationResult | None = None
    pivot_decision: PivotDecision | None = None


@dataclass(slots=True)
class AgentState:
    problem: EquationProblem
    knowledge_packet: KnowledgePacket = field(default_factory=KnowledgePacket)
    method_cards: list[MethodCard] = field(default_factory=list)
    method_candidates: list[MethodCandidate] = field(default_factory=list)
    skill_candidates: list[SkillCandidate] = field(default_factory=list)
    equation_features: EquationFeatures | None = None
    problem_profile: ProblemProfile | None = None
    active_solving_skill: ActivatedSkill | None = None
    skill_history: list[SkillHistoryEntry] = field(default_factory=list)
    attempt_state: AttemptState = field(default_factory=lambda: AttemptState(attempt_id=1))
    attempt_history: list[AttemptRecord] = field(default_factory=list)
    verification_result: VerificationResult | None = None
    review_result: ReviewResult | None = None
    pivot_decision: PivotDecision | None = None
    final_summary: str | None = None

    @property
    def current_attempt(self) -> AttemptState:
        return self.attempt_state

    @current_attempt.setter
    def current_attempt(self, value: AttemptState) -> None:
        self.attempt_state = value

    @property
    def selected_method_id(self) -> str | None:
        return self.attempt_state.selected_method_id

    @selected_method_id.setter
    def selected_method_id(self, value: str | None) -> None:
        self.attempt_state.selected_method_id = value

    @property
    def selected_skill_id(self) -> str | None:
        return self.attempt_state.selected_skill_id

    @selected_skill_id.setter
    def selected_skill_id(self, value: str | None) -> None:
        self.attempt_state.selected_skill_id = value

    @property
    def executions(self) -> list[ToolExecution]:
        return self.attempt_state.executions

    @executions.setter
    def executions(self, value: list[ToolExecution]) -> None:
        self.attempt_state.executions = value

    @property
    def plans(self) -> list[SolutionPlan]:
        return self.attempt_state.plans

    @plans.setter
    def plans(self, value: list[SolutionPlan]) -> None:
        self.attempt_state.plans = value

    @property
    def reviews(self) -> list[ReviewResult]:
        return self.attempt_state.reviews

    @reviews.setter
    def reviews(self, value: list[ReviewResult]) -> None:
        self.attempt_state.reviews = value

    @property
    def attempt_scores(self) -> list[AttemptScore]:
        return self.attempt_state.attempt_scores

    @attempt_scores.setter
    def attempt_scores(self, value: list[AttemptScore]) -> None:
        self.attempt_state.attempt_scores = value

    @property
    def reduction(self) -> ReductionResult | None:
        return self.attempt_state.reduction_result

    @reduction.setter
    def reduction(self, value: ReductionResult | None) -> None:
        self.attempt_state.reduction_result = value

    @property
    def balance_recommendations(self) -> dict[str, BalanceRecommendation]:
        return self.attempt_state.balance_result

    @balance_recommendations.setter
    def balance_recommendations(self, value: dict[str, BalanceRecommendation]) -> None:
        self.attempt_state.balance_result = value

    @property
    def candidate_solutions(self) -> list[ExactSolution]:
        return self.attempt_state.branch_candidates

    @candidate_solutions.setter
    def candidate_solutions(self, value: list[ExactSolution]) -> None:
        self.attempt_state.branch_candidates = value

    @property
    def solution_families(self) -> list[SolutionFamily]:
        return self.attempt_state.solution_families

    @solution_families.setter
    def solution_families(self, value: list[SolutionFamily]) -> None:
        self.attempt_state.solution_families = value


@dataclass(slots=True, frozen=True)
class SolverReport:
    state: AgentState
    planner_mode: str
    llm_summary: str | None


@dataclass(slots=True, frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
