from __future__ import annotations

from dataclasses import replace

from sympy import cos, sin, symbols

from ai_emp.agent.state import AgentState
from ai_emp.agent.tools.handlers import _verification_failure_codes
from ai_emp.agent.tools.registry import ToolContext, ToolRegistry
from ai_emp.solver.examples import load_example
from ai_emp.solver.families import _sampled_difference_is_nonzero


def test_joint_field_sampling_uses_actual_space_time_points() -> None:
    x, t = symbols("x t")

    assert _sampled_difference_is_nonzero(
        x + t,
        0,
        (
            ((x, 0), (t, 0)),
            ((x, 1), (t, 0)),
        ),
    )


def test_verification_failure_codes_respect_symbolic_zero_residuals() -> None:
    state = AgentState(problem=load_example("fisher"))
    context = ToolContext(state=state)
    registry = ToolRegistry()

    registry.execute("inspect_equation", context, {})
    registry.execute("reduce_traveling_wave", context, {})
    registry.execute("balance_profile_method", context, {"profile_id": "modified_kudryashov_logistic"})
    registry.execute("run_profile_method", context, {"profile_id": "modified_kudryashov_logistic"})

    x, _t = state.problem.x, state.problem.t
    symbolic_zero = sin(x) ** 2 + cos(x) ** 2 - 1
    reportable = next(
        solution for solution in state.candidate_solutions if solution.verified and solution.branch_type == "nontrivial"
    )
    state.candidate_solutions = [replace(reportable, original_residual=symbolic_zero, residual=symbolic_zero)]
    state.solution_families = ()

    registry.execute("verify_solutions", context, {})

    assert "residual_not_zero" not in _verification_failure_codes(state)


def test_run_profile_method_rejects_empty_degree_window() -> None:
    state = AgentState(problem=load_example("fisher"))
    context = ToolContext(state=state)
    registry = ToolRegistry()

    registry.execute("inspect_equation", context, {})
    registry.execute("reduce_traveling_wave", context, {})
    registry.execute("balance_profile_method", context, {"profile_id": "modified_kudryashov_logistic"})

    execution = registry.execute("run_profile_method", context, {"profile_id": "modified_kudryashov_logistic", "max_degree": 0})

    assert execution.status == "invalid_input"
    assert execution.machine_judgement == "degenerate_balance"
    assert "requested max_degree below the admissible lower bound" in execution.warnings
