from __future__ import annotations

from sympy import Derivative, Expr, Function, Symbol, expand, simplify, symbols
from sympy.core.function import AppliedUndef

from ai_emp.solver.types import EquationProblem, ReductionResult, StepRecord


def reduce_to_traveling_wave(problem: EquationProblem) -> ReductionResult:
    z, c = symbols("z c")
    reduced_function = Function("U")
    reduced_field = reduced_function(z)

    transformed = problem.equation.replace(
        lambda item: isinstance(item, Derivative) and item.expr == problem.field,
        lambda item: _replace_derivative(item, problem, reduced_field, z, c),
    ).subs({problem.field: reduced_field})
    transformed = simplify(expand(transformed))

    steps = (
        StepRecord(
            title="Zero-form PDE",
            narrative="The input equation is interpreted in zero form.",
            expression=problem.equation,
        ),
        StepRecord(
            title="Traveling-wave ansatz",
            narrative="Apply the reduction u(x,t)=U(z), z=x-ct.",
            extra_lines=("The wave speed c is treated as an unknown parameter.",),
        ),
        StepRecord(
            title="Reduced ODE",
            narrative="After chain-rule substitution the PDE becomes an ODE in U(z).",
            expression=transformed,
        ),
    )
    return ReductionResult(
        equation=problem.equation,
        reduced_equation=transformed,
        z_symbol=z,
        speed_symbol=c,
        reduced_field=reduced_field,
        wave_expression=problem.x - c * problem.t,
        steps=steps,
    )


def _replace_derivative(
    derivative: Derivative,
    problem: EquationProblem,
    reduced_field: AppliedUndef,
    z_symbol: Symbol,
    speed_symbol: Symbol,
) -> Expr:
    x_order = 0
    t_order = 0
    for variable, count in derivative.variable_count:
        if variable == problem.x:
            x_order += count
        elif variable == problem.t:
            t_order += count
        else:
            raise ValueError(f"Unsupported variable in derivative: {variable}")
    total_order = x_order + t_order
    factor = (-speed_symbol) ** t_order
    if total_order == 0:
        return reduced_field
    return factor * Derivative(reduced_field, (z_symbol, total_order))
