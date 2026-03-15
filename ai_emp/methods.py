from __future__ import annotations

from dataclasses import dataclass

from sympy import Derivative, Eq, Expr, Function, I, Poly, Symbol, diff, expand, exp, latex, simplify, solve, symbols, tanh
from sympy.core.function import AppliedUndef
from sympy.polys.polyerrors import PolynomialError

from ai_emp.types import ExactSolution, EquationProblem, ReductionResult, StepRecord


@dataclass(slots=True, frozen=True)
class SimplestProfile:
    method_id: str
    title: str
    symbol_name: str
    derivative_label: str

    def derivative_rhs(self, profile_symbol: Symbol, alpha: Symbol) -> Expr:
        raise NotImplementedError

    def closed_form(self, profile_symbol: Symbol, alpha: Symbol, z_expression: Expr) -> Expr:
        raise NotImplementedError


@dataclass(slots=True, frozen=True)
class LogisticProfile(SimplestProfile):
    def derivative_rhs(self, profile_symbol: Symbol, alpha: Symbol) -> Expr:
        return alpha * profile_symbol * (1 - profile_symbol)

    def closed_form(self, profile_symbol: Symbol, alpha: Symbol, z_expression: Expr) -> Expr:
        del profile_symbol
        return 1 / (1 + exp(-alpha * z_expression))


@dataclass(slots=True, frozen=True)
class TanhProfile(SimplestProfile):
    def derivative_rhs(self, profile_symbol: Symbol, alpha: Symbol) -> Expr:
        return alpha * (1 - profile_symbol**2)

    def closed_form(self, profile_symbol: Symbol, alpha: Symbol, z_expression: Expr) -> Expr:
        del profile_symbol
        return tanh(alpha * z_expression)


LOGISTIC_PROFILE = LogisticProfile(
    method_id="logistic_function",
    title="Logistic-Function Method",
    symbol_name="Q",
    derivative_label=r"Q_z = \alpha Q(1-Q)",
)

TANH_PROFILE = TanhProfile(
    method_id="tanh_simplest_equation",
    title="Tanh Simplest-Equation Method",
    symbol_name="Y",
    derivative_label=r"Y_z = \alpha (1-Y^2)",
)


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


def solve_with_profile(
    problem: EquationProblem,
    reduction: ReductionResult,
    profile: SimplestProfile,
    *,
    max_degree: int = 2,
) -> list[ExactSolution]:
    results: list[ExactSolution] = []
    seen_signatures: set[str] = set()
    profile_symbol = symbols(profile.symbol_name)
    alpha = symbols("alpha")
    z = reduction.z_symbol

    max_order = _max_derivative_order(reduction.reduced_equation, reduction.reduced_field, z)
    for degree in range(1, max_degree + 1):
        coefficients = symbols(f"A0:{degree + 1}")
        ansatz = sum(coefficients[index] * profile_symbol**index for index in range(degree + 1))
        substitutions = {reduction.reduced_field: ansatz}
        current = ansatz
        for order in range(1, max_order + 1):
            current = _differentiate_with_profile(current, profile_symbol, alpha, profile)
            substitutions[Derivative(reduction.reduced_field, (z, order))] = simplify(expand(current))

        substituted = simplify(expand(reduction.reduced_equation.xreplace(substitutions)))
        try:
            polynomial = Poly(substituted, profile_symbol)
        except PolynomialError:
            continue

        equations = [simplify(coefficient) for coefficient in polynomial.all_coeffs()]
        unknowns = [*coefficients, alpha, reduction.speed_symbol]
        raw_solutions = solve(equations, unknowns, dict=True)
        for raw_solution in raw_solutions:
            if _is_trivial_solution(raw_solution, coefficients):
                continue
            if any(value.has(I) for value in raw_solution.values()):
                continue

            alpha_value = raw_solution.get(alpha, alpha)
            speed_value = raw_solution.get(reduction.speed_symbol, reduction.speed_symbol)
            profile_in_z = profile.closed_form(profile_symbol, alpha_value, z)
            wave_profile = simplify(expand(ansatz.subs(raw_solution).subs(profile_symbol, profile_in_z)))
            field_expression = simplify(expand(wave_profile.subs(z, reduction.wave_expression.subs(reduction.speed_symbol, speed_value))))
            signature = str(field_expression)
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)

            residual = _verify_reduced_solution(reduction, wave_profile, raw_solution)
            verified = residual == 0 or bool(residual.equals(0))
            parameter_values = {str(key): str(value) for key, value in raw_solution.items()}
            parameter_math_lines = tuple(latex(Eq(key, value, evaluate=False)) for key, value in raw_solution.items())
            result_steps = (
                StepRecord(
                    title="Simplest equation",
                    narrative="Use the auxiliary profile law shown below.",
                    extra_lines=(f"Polynomial degree search window: 1..{max_degree}.",),
                    math_lines=(profile.derivative_label,),
                ),
                StepRecord(
                    title="Polynomial ansatz",
                    narrative=f"Assume a degree-{degree} polynomial in the auxiliary profile.",
                    expression=ansatz,
                ),
                StepRecord(
                    title="Substitution result",
                    narrative="Substitute the ansatz and express the ODE as a polynomial in the auxiliary profile.",
                    expression=substituted,
                ),
                StepRecord(
                    title="Algebraic system",
                    narrative="Set every polynomial coefficient to zero.",
                    math_lines=tuple(latex(Eq(item, 0, evaluate=False)) for item in equations),
                ),
                StepRecord(
                    title="Recovered exact solution",
                    narrative="Insert the solved parameters back into the finite ansatz.",
                    expression=field_expression,
                    math_lines=parameter_math_lines,
                ),
            )
            results.append(
                ExactSolution(
                    method_id=profile.method_id,
                    method_title=profile.title,
                    degree=degree,
                    field_expression=field_expression,
                    profile_expression=wave_profile,
                    parameter_values=parameter_values,
                    parameter_math_lines=parameter_math_lines,
                    residual=residual,
                    verified=verified,
                    steps=result_steps,
                )
            )

    return results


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
    alpha: Symbol,
    profile: SimplestProfile,
) -> Expr:
    return simplify(expand(diff(expression, profile_symbol) * profile.derivative_rhs(profile_symbol, alpha)))


def _is_trivial_solution(raw_solution: dict[Expr, Expr], coefficients: tuple[Symbol, ...]) -> bool:
    for coefficient in coefficients[1:]:
        value = simplify(raw_solution.get(coefficient, coefficient))
        if value != 0:
            return False
    return True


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
