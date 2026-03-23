from __future__ import annotations

from sympy import Derivative, Poly, Symbol, expand, simplify
from sympy.polys.polyerrors import PolynomialError

from ai_emp.solver.types import EquationFeatures, EquationProblem


def extract_equation_features(problem: EquationProblem) -> EquationFeatures:
    derivatives = sorted(problem.equation.atoms(Derivative), key=str)
    max_x_order = 0
    max_t_order = 0
    derivative_signature: set[str] = set()
    for derivative in derivatives:
        x_order = 0
        t_order = 0
        for variable, count in derivative.variable_count:
            if variable == problem.x:
                max_x_order = max(max_x_order, count)
                x_order += count
            if variable == problem.t:
                max_t_order = max(max_t_order, count)
                t_order += count
        if x_order:
            derivative_signature.add(f"x_order_{x_order}")
        if t_order:
            derivative_signature.add(f"t_order_{t_order}")

    nonlinear_degree = _estimate_field_degree(problem.equation, problem.field)
    equation_classes: list[str] = []
    expected_wave_behaviors: list[str] = []

    has_second_x = max_x_order == 2
    has_third_x = max_x_order >= 3
    has_mixed_convective = any(
        _term_has_field_factor_and_field_derivative(term, problem.field)
        for term in expand(problem.equation).as_ordered_terms()
    )

    if has_second_x and nonlinear_degree >= 2:
        equation_classes.extend(("reaction-diffusion", "fisher-like"))
        expected_wave_behaviors.append("front-like")
    if has_third_x:
        equation_classes.append("kdv-like")
        expected_wave_behaviors.append("solitary-like")
    if has_mixed_convective:
        equation_classes.append("burgers-like")
        expected_wave_behaviors.append("shock-like")
    if nonlinear_degree >= 3 and has_third_x:
        equation_classes.append("mkdv-like")
    if nonlinear_degree >= 3 and has_second_x:
        equation_classes.append("newell-whitehead")

    if not equation_classes:
        equation_classes.append("generic-traveling-wave")
    if not expected_wave_behaviors:
        expected_wave_behaviors.append("bounded-wave")

    return EquationFeatures(
        max_x_order=max_x_order,
        max_t_order=max_t_order,
        nonlinear_degree=nonlinear_degree,
        derivative_signature=tuple(sorted(derivative_signature)),
        equation_classes=tuple(dict.fromkeys(equation_classes)),
        expected_wave_behaviors=tuple(dict.fromkeys(expected_wave_behaviors)),
    )


def _estimate_field_degree(expression: object, field: object) -> int:
    replaced = simplify(expression.xreplace({field: Symbol("u0")}))
    try:
        polynomial = Poly(replaced, Symbol("u0"))
    except PolynomialError:
        return 1
    return polynomial.total_degree()


def _term_has_field_factor_and_field_derivative(term: object, field: object) -> bool:
    has_field_factor = False
    has_field_derivative = False
    for factor_expr in term.as_ordered_factors():
        if factor_expr == field or (factor_expr.is_Pow and factor_expr.base == field and factor_expr.exp.is_Integer):
            has_field_factor = True
        if isinstance(factor_expr, Derivative) and factor_expr.expr == field:
            has_field_derivative = True
        if factor_expr.is_Pow and isinstance(factor_expr.base, Derivative) and factor_expr.base.expr == field:
            has_field_derivative = True
    return has_field_factor and has_field_derivative
