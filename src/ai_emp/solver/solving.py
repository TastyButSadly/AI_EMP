from __future__ import annotations

from hashlib import sha1

from sympy import Derivative, Eq, Expr, I, Poly, Symbol, cancel, diff, expand, factor, latex, simplify, solve, srepr, together, symbols
from sympy.polys.polyerrors import PolynomialError

from ai_emp.solver.profiles import SimplestProfile
from ai_emp.solver.types import BalanceRecommendation, EquationProblem, ExactSolution, ReductionResult, StepRecord


def solve_with_profile(
    problem: EquationProblem,
    reduction: ReductionResult,
    profile: SimplestProfile,
    *,
    max_degree: int | None = None,
    degree_window: tuple[int, int] | None = None,
    balance: BalanceRecommendation | None = None,
) -> list[ExactSolution]:
    results: list[ExactSolution] = []
    seen_signatures: set[str] = set()
    profile_symbol = symbols(profile.symbol_name)
    profile_parameters = {str(symbol): symbol for symbol in profile.auxiliary_symbols()}
    z = reduction.z_symbol

    if degree_window is None:
        if balance is not None:
            degree_window = balance.degree_window
        else:
            upper = max_degree or 2
            degree_window = (1, upper)

    max_order = _max_derivative_order(reduction.reduced_equation, reduction.reduced_field, z)
    for degree in range(degree_window[0], degree_window[1] + 1):
        coefficients = symbols(f"A0:{degree + 1}")
        ansatz = sum(coefficients[index] * profile_symbol**index for index in range(degree + 1))
        substitutions = {reduction.reduced_field: ansatz}
        current = ansatz
        for order in range(1, max_order + 1):
            current = _differentiate_with_profile(current, profile_symbol, profile_parameters, profile)
            substitutions[Derivative(reduction.reduced_field, (z, order))] = simplify(expand(current))

        substituted = simplify(expand(reduction.reduced_equation.xreplace(substitutions)))
        try:
            polynomial = Poly(substituted, profile_symbol)
        except PolynomialError:
            continue

        equations = [simplify(coefficient) for coefficient in polynomial.all_coeffs()]
        unknowns = [*coefficients, *profile_parameters.values(), reduction.speed_symbol]
        raw_solutions = solve(equations, unknowns, dict=True)
        for raw_solution in raw_solutions:
            if any(value.has(I) for value in raw_solution.values()):
                continue

            solved_parameters = {name: simplify(raw_solution.get(symbol, symbol)) for name, symbol in profile_parameters.items()}
            speed_value = simplify(raw_solution.get(reduction.speed_symbol, reduction.speed_symbol))
            profile_in_z = profile.closed_form(profile_symbol, solved_parameters, z)
            parameterized_ansatz = simplify(ansatz.subs(raw_solution))
            canonical_profile = canonicalize_reduced_solution(profile_in_z, z)
            canonical_reduced = canonicalize_reduced_solution(
                parameterized_ansatz.subs(profile_symbol, canonical_profile),
                z,
            )
            wave_profile = simplify(expand(parameterized_ansatz.subs(profile_symbol, profile_in_z)))
            field_expression = simplify(
                expand(wave_profile.subs(z, reduction.wave_expression.subs(reduction.speed_symbol, speed_value)))
            )
            canonical_field = canonicalize_field_solution(
                canonical_reduced.subs(z, reduction.wave_expression.subs(reduction.speed_symbol, speed_value)),
                problem.x,
                problem.t,
            )
            signature = str(canonical_field)
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)

            reduced_residual = _verify_reduced_solution(reduction, wave_profile, raw_solution)
            original_residual = _verify_original_solution(problem, field_expression)
            verified = original_residual == 0 or bool(original_residual.equals(0))
            branch_type = _classify_branch_type(raw_solution, coefficients, verified)
            parameter_values, parameter_math_lines, parameter_constraints = _build_parameter_payload(
                unknowns,
                raw_solution,
                profile.parameter_constraints,
            )
            branch_notes = _build_branch_notes(problem, canonical_field, branch_type, parameter_constraints, verified)

            result_steps: list[StepRecord] = []
            if balance is not None:
                result_steps.append(
                    StepRecord(
                        title="Dominant balance",
                        narrative="Estimate the polynomial degree of the auxiliary-profile ansatz before solving.",
                        extra_lines=(balance.rationale,),
                        math_lines=tuple(
                            rf"D_{{{index + 1}}} = {item}" for index, item in enumerate(balance.dominant_balance)
                        ),
                    )
                )
            result_steps.extend(
                (
                    StepRecord(
                        title="Simplest equation",
                        narrative="Use the auxiliary profile law shown below.",
                        extra_lines=(f"Polynomial degree search window: {degree_window[0]}..{degree_window[1]}.",),
                        math_lines=(profile.derivative_label,),
                    ),
                    StepRecord(
                        title="Auxiliary profile closed form",
                        narrative="Insert the solved profile parameters into the canonical auxiliary function.",
                        math_lines=(rf"{profile.symbol_name}(z) = {latex(canonical_profile)}",),
                    ),
                    StepRecord(
                        title="Polynomial ansatz",
                        narrative=f"Assume a degree-{degree} polynomial in the auxiliary profile.",
                        math_lines=(rf"U(z) = {latex(ansatz)}",),
                    ),
                    StepRecord(
                        title="Algebraic system",
                        narrative="Set every polynomial coefficient to zero.",
                        math_lines=tuple(latex(Eq(item, 0, evaluate=False)) for item in equations),
                    ),
                    StepRecord(
                        title="Recovered parameters",
                        narrative="Solve the algebraic compatibility system for the ansatz coefficients, profile parameters, and wave speed.",
                        math_lines=parameter_math_lines,
                        extra_lines=parameter_constraints,
                    ),
                    StepRecord(
                        title="Canonical reduced solution",
                        narrative="Insert the solved parameters into the reduced traveling-wave profile.",
                        math_lines=(rf"U(z) = {latex(canonical_reduced)}",),
                    ),
                    StepRecord(
                        title="Final field",
                        narrative="Substitute z=x-ct back into the reduced profile.",
                        math_lines=(rf"u(x,t) = {latex(canonical_field)}",),
                    ),
                    StepRecord(
                        title="Reduced ODE residual",
                        narrative="Direct substitution into the reduced ODE provides a diagnostic residual.",
                        math_lines=(rf"R_{{ODE}} = {latex(reduced_residual)}",),
                    ),
                    StepRecord(
                        title="Original PDE residual",
                        narrative="Direct substitution into the original PDE is the acceptance criterion for an exact branch.",
                        math_lines=(rf"R_{{PDE}} = {latex(original_residual)}",),
                        extra_lines=branch_notes,
                    ),
                )
            )

            results.append(
                ExactSolution(
                    solution_id=_build_solution_id(profile.method_id, degree, canonical_field, canonical_reduced),
                    method_id=profile.method_id,
                    method_title=profile.title,
                    degree=degree,
                    branch_type=branch_type,
                    field_expression=field_expression,
                    profile_expression=wave_profile,
                    unexpanded_ansatz=ansatz,
                    auxiliary_profile_law=profile.derivative_label,
                    auxiliary_profile_closed_form=canonical_profile,
                    canonical_reduced_solution=canonical_reduced,
                    canonical_field_solution=canonical_field,
                    parameter_values=parameter_values,
                    parameter_math_lines=parameter_math_lines,
                    parameter_constraints=parameter_constraints,
                    branch_notes=branch_notes,
                    reduced_residual=reduced_residual,
                    original_residual=original_residual,
                    residual=original_residual,
                    verified=verified,
                    steps=tuple(result_steps),
                )
            )

    return results


def canonicalize_reduced_solution(expression: Expr, z_symbol: Symbol) -> Expr:
    standard_z = Symbol("z")
    return _canonicalize_display_expression(expression.xreplace({z_symbol: standard_z}))


def canonicalize_field_solution(expression: Expr, x_symbol: Symbol, t_symbol: Symbol) -> Expr:
    standard_x = Symbol("x")
    standard_t = Symbol("t")
    return _canonicalize_display_expression(expression.xreplace({x_symbol: standard_x, t_symbol: standard_t}))


def _max_derivative_order(expression: Expr, reduced_field: Expr, z_symbol: Symbol) -> int:
    orders = [0]
    for derivative in expression.atoms(Derivative):
        if derivative.expr == reduced_field:
            order = 0
            for variable, count in derivative.variable_count:
                if variable == z_symbol:
                    order += count
            orders.append(order)
    return max(orders)


def _differentiate_with_profile(
    expression: Expr,
    profile_symbol: Symbol,
    parameters: dict[str, Symbol | Expr],
    profile: SimplestProfile,
) -> Expr:
    return simplify(expand(diff(expression, profile_symbol) * profile.derivative_rhs(profile_symbol, parameters)))


def _classify_branch_type(
    raw_solution: dict[Expr, Expr],
    coefficients: tuple[Symbol, ...],
    verified: bool,
) -> str:
    if _has_profile_content(raw_solution, coefficients):
        return "nontrivial"
    return "constant" if verified else "trivial"


def _has_profile_content(raw_solution: dict[Expr, Expr], coefficients: tuple[Symbol, ...]) -> bool:
    for coefficient in coefficients[1:]:
        value = simplify(raw_solution.get(coefficient, coefficient))
        if value != 0:
            return True
    return False


def _build_parameter_payload(
    unknowns: list[Symbol],
    raw_solution: dict[Expr, Expr],
    base_constraints: tuple[str, ...],
) -> tuple[dict[str, str], tuple[str, ...], tuple[str, ...]]:
    parameter_values: dict[str, str] = {}
    parameter_math_lines: list[str] = []
    constraints = list(base_constraints)
    unresolved: list[str] = []
    for item in unknowns:
        value = simplify(raw_solution.get(item, item))
        parameter_values[str(item)] = str(value)
        parameter_math_lines.append(latex(Eq(item, value, evaluate=False)))
        if value == item:
            unresolved.append(str(item))
    if unresolved:
        constraints.append(f"free parameters remain: {', '.join(unresolved)}")
    return parameter_values, tuple(parameter_math_lines), tuple(dict.fromkeys(constraints))


def _build_branch_notes(
    problem: EquationProblem,
    canonical_field: Expr,
    branch_type: str,
    parameter_constraints: tuple[str, ...],
    verified: bool,
) -> tuple[str, ...]:
    notes: list[str] = []
    if branch_type == "constant":
        notes.append("constant exact branch")
    elif branch_type == "trivial":
        notes.append("degenerate constant branch")
    if not verified:
        notes.append("failed original-PDE verification")
    if canonical_field.free_symbols & {Symbol("x"), Symbol("t")} and _sample_value_is_negative(problem, canonical_field):
        notes.append("sign-changing / negative-value branch")
    if parameter_constraints:
        notes.extend(parameter_constraints)
    return tuple(dict.fromkeys(notes))


def _sample_value_is_negative(problem: EquationProblem, expression: Expr) -> bool:
    sample = simplify(expression.subs({problem.x: 0, problem.t: 0}))
    return bool(sample.is_real and sample.is_negative)


def _verify_reduced_solution(
    reduction: ReductionResult,
    wave_profile: Expr,
    parameter_solution: dict[Expr, Expr],
) -> Expr:
    substitutions = {reduction.reduced_field: wave_profile}
    z_symbol = reduction.z_symbol
    max_order = _max_derivative_order(reduction.reduced_equation, reduction.reduced_field, z_symbol)
    for order in range(1, max_order + 1):
        substitutions[Derivative(reduction.reduced_field, (z_symbol, order))] = diff(wave_profile, z_symbol, order)
    reduced_equation = reduction.reduced_equation.subs(parameter_solution)
    return simplify(expand(reduced_equation.xreplace(substitutions)))


def _verify_original_solution(problem: EquationProblem, field_expression: Expr) -> Expr:
    substituted = problem.equation.replace(
        lambda item: isinstance(item, Derivative) and item.expr == problem.field,
        lambda item: diff(field_expression, *item.variables),
    ).subs({problem.field: field_expression})
    return simplify(expand(substituted))


def _canonicalize_display_expression(expression: Expr) -> Expr:
    normalized = expression
    for transform in (together, cancel, factor):
        try:
            normalized = transform(normalized)
        except Exception:
            continue
    return normalized


def _build_solution_id(method_id: str, degree: int, field_expression: Expr, profile_expression: Expr) -> str:
    payload = "|".join((method_id, str(degree), srepr(field_expression), srepr(profile_expression)))
    return f"sol_{sha1(payload.encode('utf-8')).hexdigest()[:12]}"
