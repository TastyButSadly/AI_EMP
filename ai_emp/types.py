from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sympy import Expr, Symbol


@dataclass(slots=True, frozen=True)
class MethodCard:
    method_id: str
    title: str
    summary: str
    applicability: str
    paper_style_steps: tuple[str, ...]
    source_hint: str
    source_url: str | None = None


@dataclass(slots=True, frozen=True)
class CorpusSnippet:
    title: str
    body: str
    source_url: str | None
    tags: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class EquationProblem:
    name: str
    equation: Expr
    x: Symbol
    t: Symbol
    field: Expr
    description: str = ""


@dataclass(slots=True, frozen=True)
class StepRecord:
    title: str
    narrative: str
    expression: Expr | None = None
    extra_lines: tuple[str, ...] = ()
    math_lines: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class ReductionResult:
    equation: Expr
    reduced_equation: Expr
    z_symbol: Symbol
    speed_symbol: Symbol
    reduced_field: Expr
    wave_expression: Expr
    steps: tuple[StepRecord, ...]


@dataclass(slots=True, frozen=True)
class ExactSolution:
    method_id: str
    method_title: str
    degree: int
    field_expression: Expr
    profile_expression: Expr
    parameter_values: dict[str, str]
    parameter_math_lines: tuple[str, ...]
    residual: Expr
    verified: bool
    steps: tuple[StepRecord, ...]


@dataclass(slots=True, frozen=True)
class ToolExecution:
    tool_name: str
    summary: str
    details: tuple[str, ...] = ()
    attempt: int = 1

    def render_for_prompt(self) -> str:
        body = "\n".join(f"- {line}" for line in self.details)
        if body:
            return f"{self.tool_name}: {self.summary}\n{body}"
        return f"{self.tool_name}: {self.summary}"


@dataclass(slots=True, frozen=True)
class PlanStep:
    title: str
    tool_name: str
    arguments: dict[str, Any]
    rationale: str
    success_signal: str


@dataclass(slots=True, frozen=True)
class SolutionPlan:
    objective: str
    steps: tuple[PlanStep, ...]
    stop_condition: str


@dataclass(slots=True, frozen=True)
class ReviewFeedback:
    accepted: bool
    critique: str
    issues: tuple[str, ...] = ()
    next_step_hints: tuple[str, ...] = ()


@dataclass(slots=True)
class AgentState:
    problem: EquationProblem
    consulted_notes: list[CorpusSnippet] = field(default_factory=list)
    method_cards: list[MethodCard] = field(default_factory=list)
    executions: list[ToolExecution] = field(default_factory=list)
    plans: list[SolutionPlan] = field(default_factory=list)
    reviews: list[ReviewFeedback] = field(default_factory=list)
    reduction: ReductionResult | None = None
    candidate_solutions: list[ExactSolution] = field(default_factory=list)
    research_summary: str | None = None
    final_summary: str | None = None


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
