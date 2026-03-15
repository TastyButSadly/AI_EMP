from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sympy import Derivative, Expr, Poly, Symbol, latex, simplify
from sympy.polys.polyerrors import PolynomialError

from ai_emp.corpus import METHOD_CARDS, search_corpus
from ai_emp.methods import LOGISTIC_PROFILE, TANH_PROFILE, reduce_to_traveling_wave, solve_with_profile
from ai_emp.types import AgentState, ToolExecution, ToolSpec


@dataclass(slots=True)
class ToolContext:
    state: AgentState


ToolHandler = Callable[[ToolContext, dict[str, Any]], ToolExecution]


class ToolRegistry:
    def __init__(self) -> None:
        self._profiles = {
            LOGISTIC_PROFILE.method_id: LOGISTIC_PROFILE,
            TANH_PROFILE.method_id: TANH_PROFILE,
        }
        self._handlers: dict[str, ToolHandler] = {
            "inspect_equation": inspect_equation_tool,
            "search_method_guidance": search_method_guidance_tool,
            "list_method_profiles": list_method_profiles_tool,
            "reduce_traveling_wave": reduce_traveling_wave_tool,
            "run_profile_method": run_profile_method_tool,
            "run_logistic_method": run_logistic_method_tool,
            "run_tanh_method": run_tanh_method_tool,
            "verify_solutions": verify_solutions_tool,
            "finish": finish_tool,
        }
        self._specs: dict[str, ToolSpec] = {
            "inspect_equation": ToolSpec(
                name="inspect_equation",
                description="Extract structural features of the PDE before choosing an exact-solution method.",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
            ),
            "search_method_guidance": ToolSpec(
                name="search_method_guidance",
                description="Search the local method corpus and article notes for relevant exact-solution guidance.",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            ),
            "list_method_profiles": ToolSpec(
                name="list_method_profiles",
                description="List the currently implemented universal method families and their applicability.",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
            ),
            "reduce_traveling_wave": ToolSpec(
                name="reduce_traveling_wave",
                description="Apply the traveling-wave reduction u(x,t)=U(x-ct).",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
            ),
            "run_profile_method": ToolSpec(
                name="run_profile_method",
                description="Run a generic finite-profile exact-solution tool by profile id.",
                parameters={
                    "type": "object",
                    "properties": {
                        "profile_id": {"type": "string"},
                        "max_degree": {"type": "integer"},
                    },
                    "required": ["profile_id"],
                    "additionalProperties": False,
                },
            ),
            "run_logistic_method": ToolSpec(
                name="run_logistic_method",
                description="Run a finite polynomial ansatz in the logistic profile Q' = alpha*Q*(1-Q).",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
            ),
            "run_tanh_method": ToolSpec(
                name="run_tanh_method",
                description="Run a finite polynomial ansatz in the tanh profile Y' = alpha*(1-Y^2).",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
            ),
            "verify_solutions": ToolSpec(
                name="verify_solutions",
                description="Check all candidate solutions by direct substitution into the original PDE.",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
            ),
            "finish": ToolSpec(
                name="finish",
                description="Finish the tool-selection loop once enough evidence has been gathered.",
                parameters={
                    "type": "object",
                    "properties": {"summary": {"type": "string"}},
                    "required": ["summary"],
                    "additionalProperties": False,
                },
            ),
        }

    def schema(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self._specs.values()
        ]

    def execute(self, name: str, context: ToolContext, arguments: dict[str, Any] | None = None) -> ToolExecution:
        handler = self._handlers[name]
        return handler(context, arguments or {})

    def available_tool_names(self) -> tuple[str, ...]:
        return tuple(self._handlers)

    @property
    def profiles(self) -> dict[str, Any]:
        return dict(self._profiles)


def inspect_equation_tool(context: ToolContext, _: dict[str, Any]) -> ToolExecution:
    state = context.state
    problem = state.problem
    derivatives = sorted(problem.equation.atoms(Derivative), key=str)
    max_x_order = 0
    max_t_order = 0
    for derivative in derivatives:
        for variable, count in derivative.variable_count:
            if variable == problem.x:
                max_x_order = max(max_x_order, count)
            if variable == problem.t:
                max_t_order = max(max_t_order, count)

    nonlinear_degree = _estimate_field_degree(problem.equation, problem.field)
    summary = (
        f"Equation inspected: max x-order={max_x_order}, max t-order={max_t_order}, "
        f"estimated field degree={nonlinear_degree}."
    )
    details = (
        f"Equation: {problem.equation}",
        f"Detected derivatives: {', '.join(str(item) for item in derivatives) or 'none'}",
        "Traveling-wave reduction is a plausible first tool for translation-invariant PDEs.",
    )
    state.method_cards = list(METHOD_CARDS)
    execution = ToolExecution(tool_name="inspect_equation", summary=summary, details=details)
    state.executions.append(execution)
    return execution


def search_method_guidance_tool(context: ToolContext, arguments: dict[str, Any]) -> ToolExecution:
    state = context.state
    query = arguments.get("query", "")
    results = search_corpus(query)
    state.consulted_notes = results
    details = tuple(
        f"{snippet.title}: {snippet.body}" + (f" [source: {snippet.source_url}]" if snippet.source_url else "")
        for snippet in results
    )
    execution = ToolExecution(
        tool_name="search_method_guidance",
        summary=f"Retrieved {len(results)} local guidance snippets for query '{query}'.",
        details=details,
    )
    state.executions.append(execution)
    return execution


def list_method_profiles_tool(context: ToolContext, _: dict[str, Any]) -> ToolExecution:
    state = context.state
    details = tuple(
        f"{card.method_id}: {card.summary} Applicability: {card.applicability}"
        for card in METHOD_CARDS
        if card.method_id != "traveling_wave"
    )
    execution = ToolExecution(
        tool_name="list_method_profiles",
        summary=f"Listed {len(details)} implemented method families.",
        details=details,
    )
    state.executions.append(execution)
    return execution


def reduce_traveling_wave_tool(context: ToolContext, _: dict[str, Any]) -> ToolExecution:
    state = context.state
    reduction = reduce_to_traveling_wave(state.problem)
    state.reduction = reduction
    details = tuple(
        f"{step.title}: {step.narrative}" + (f" | expr={step.expression}" if step.expression is not None else "")
        for step in reduction.steps
    )
    execution = ToolExecution(
        tool_name="reduce_traveling_wave",
        summary=f"Reduced the PDE to the ODE {reduction.reduced_equation}.",
        details=details,
    )
    state.executions.append(execution)
    return execution


def run_logistic_method_tool(context: ToolContext, _: dict[str, Any]) -> ToolExecution:
    return run_profile_method_tool(context, {"profile_id": LOGISTIC_PROFILE.method_id, "max_degree": 2})


def run_tanh_method_tool(context: ToolContext, _: dict[str, Any]) -> ToolExecution:
    return run_profile_method_tool(context, {"profile_id": TANH_PROFILE.method_id, "max_degree": 2})


def run_profile_method_tool(context: ToolContext, arguments: dict[str, Any]) -> ToolExecution:
    state = context.state
    if state.reduction is None:
        raise RuntimeError("Traveling-wave reduction must be executed before a profile method.")
    profile_id = arguments.get("profile_id", LOGISTIC_PROFILE.method_id)
    max_degree = int(arguments.get("max_degree", 2))
    profile = {
        LOGISTIC_PROFILE.method_id: LOGISTIC_PROFILE,
        TANH_PROFILE.method_id: TANH_PROFILE,
    }[profile_id]
    solutions = solve_with_profile(state.problem, state.reduction, profile, max_degree=max_degree)
    state.candidate_solutions = _merge_solutions(state.candidate_solutions, solutions)
    details = tuple(_solution_detail(solution) for solution in solutions) or ("No candidate solution found.",)
    execution = ToolExecution(
        tool_name="run_profile_method",
        summary=f"Profile {profile_id} produced {len(solutions)} candidate solution(s).",
        details=details,
    )
    state.executions.append(execution)
    return execution


def verify_solutions_tool(context: ToolContext, _: dict[str, Any]) -> ToolExecution:
    state = context.state
    verified = [solution for solution in state.candidate_solutions if solution.verified]
    details = tuple(
        f"{solution.method_title}: verified={solution.verified}, residual={solution.residual}"
        for solution in state.candidate_solutions
    ) or ("No candidate solutions were available for verification.",)
    execution = ToolExecution(
        tool_name="verify_solutions",
        summary=f"{len(verified)} out of {len(state.candidate_solutions)} candidate solution(s) verified exactly.",
        details=details,
    )
    state.executions.append(execution)
    return execution


def finish_tool(context: ToolContext, arguments: dict[str, Any]) -> ToolExecution:
    summary = arguments.get("summary", "Tool loop finished.")
    context.state.final_summary = summary
    execution = ToolExecution(tool_name="finish", summary=summary, details=())
    context.state.executions.append(execution)
    return execution


def _estimate_field_degree(expression: Expr, field: Expr) -> int:
    replaced = simplify(expression.xreplace({field: Symbol("u0")}))
    try:
        polynomial = Poly(replaced, Symbol("u0"))
    except PolynomialError:
        return 1
    return polynomial.total_degree()


def _solution_detail(solution) -> str:
    return (
        f"{solution.method_title} (degree={solution.degree}, verified={solution.verified}): "
        f"u(x,t)={solution.field_expression}"
    )


def _merge_solutions(existing, incoming):
    seen = {str(solution.field_expression) for solution in existing}
    merged = list(existing)
    for solution in incoming:
        signature = str(solution.field_expression)
        if signature not in seen:
            merged.append(solution)
            seen.add(signature)
    return merged
