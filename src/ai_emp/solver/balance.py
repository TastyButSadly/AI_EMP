from __future__ import annotations

from sympy import Derivative, Expr, expand, latex

from ai_emp.solver.profiles import SimplestProfile
from ai_emp.solver.types import BalanceRecommendation, ReductionResult


def recommend_balance(reduction: ReductionResult, profile: SimplestProfile) -> BalanceRecommendation:
    reduced_terms = [term for term in expand(reduction.reduced_equation).as_ordered_terms() if term != 0]
    degree_forms: list[tuple[Expr, tuple[int, int]]] = []
    for term in reduced_terms:
        degree_form = _term_degree_form(term, reduction.reduced_field, reduction.z_symbol)
        if degree_form is not None:
            degree_forms.append((term, degree_form))

    recommended_degree = 2
    dominant_balance: tuple[str, ...] = ()
    for candidate in range(1, 7):
        evaluated = [(term, form[0] * candidate + form[1]) for term, form in degree_forms]
        if not evaluated:
            break
        max_degree = max(value for _, value in evaluated)
        dominant_terms = [latex(term) for term, value in evaluated if value == max_degree]
        if len(dominant_terms) >= 2:
            recommended_degree = candidate
            dominant_balance = tuple(dominant_terms[:2])
            break

    lower_bound = max(1, recommended_degree - 1)
    degree_window = (lower_bound, recommended_degree)
    if dominant_balance:
        rationale = (
            "Balancing the dominant reduced-ODE terms suggests "
            f"a polynomial degree N={recommended_degree}."
        )
    else:
        rationale = "No stable dominant-balance equality was detected; defaulting to a conservative low-degree search."
    return BalanceRecommendation(
        profile_id=profile.method_id,
        recommended_degree=recommended_degree,
        degree_window=degree_window,
        rationale=rationale,
        dominant_balance=dominant_balance,
    )


def _term_degree_form(term: Expr, reduced_field: Expr, z_symbol) -> tuple[int, int] | None:
    factors = term.as_ordered_factors()
    coefficient = 0
    constant = 0
    found_dependent = False
    for factor_expr in factors:
        factor_coefficient, factor_constant, factor_found = _single_factor_degree_form(factor_expr, reduced_field, z_symbol)
        coefficient += factor_coefficient
        constant += factor_constant
        found_dependent = found_dependent or factor_found
    if not found_dependent:
        return None
    return coefficient, constant


def _single_factor_degree_form(factor_expr: Expr, reduced_field: Expr, z_symbol) -> tuple[int, int, bool]:
    if factor_expr == reduced_field:
        return 1, 0, True
    if isinstance(factor_expr, Derivative) and factor_expr.expr == reduced_field:
        order = sum(count for variable, count in factor_expr.variable_count if variable == z_symbol)
        return 1, order, True
    if factor_expr.is_Pow:
        base = factor_expr.base
        exponent = factor_expr.exp
        if exponent.is_Integer and exponent >= 0:
            base_coefficient, base_constant, found = _single_factor_degree_form(base, reduced_field, z_symbol)
            return int(exponent) * base_coefficient, int(exponent) * base_constant, found
    return 0, 0, False
