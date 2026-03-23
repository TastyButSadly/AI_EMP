from __future__ import annotations

from dataclasses import dataclass

from sympy import Expr, Symbol


@dataclass(slots=True, frozen=True)
class EquationProblem:
    name: str
    equation: Expr
    x: Symbol
    t: Symbol
    field: Expr
    description: str = ""


@dataclass(slots=True, frozen=True)
class EquationFeatures:
    max_x_order: int
    max_t_order: int
    nonlinear_degree: int
    derivative_signature: tuple[str, ...]
    equation_classes: tuple[str, ...]
    expected_wave_behaviors: tuple[str, ...]


@dataclass(slots=True, frozen=True)
class StepRecord:
    title: str
    narrative: str
    expression: Expr | None = None
    extra_lines: tuple[str, ...] = ()
    math_lines: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class BalanceRecommendation:
    profile_id: str
    recommended_degree: int
    degree_window: tuple[int, int]
    rationale: str
    dominant_balance: tuple[str, ...] = ()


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
    solution_id: str
    method_id: str
    method_title: str
    degree: int
    branch_type: str
    field_expression: Expr
    profile_expression: Expr
    unexpanded_ansatz: Expr
    auxiliary_profile_law: str
    auxiliary_profile_closed_form: Expr
    canonical_reduced_solution: Expr
    canonical_field_solution: Expr
    parameter_values: dict[str, str]
    parameter_math_lines: tuple[str, ...]
    parameter_constraints: tuple[str, ...]
    branch_notes: tuple[str, ...]
    reduced_residual: Expr
    original_residual: Expr
    residual: Expr
    verified: bool
    steps: tuple[StepRecord, ...]


@dataclass(slots=True, frozen=True)
class SolutionFamily:
    family_id: str
    representative_solution_id: str
    member_solution_ids: tuple[str, ...]
    raw_verified_count: int
    canonical_reduced_form: Expr
    canonical_field_form: Expr
    auxiliary_profile_kind: str
    auxiliary_profile_closed_form: Expr
    ansatz_degree: int
    is_stationary: bool
    is_traveling_wave: bool
    front_like_status: str
    family_notes: tuple[str, ...]
    representative_residual: Expr
