from __future__ import annotations

from sympy import Function, Symbol, diff, symbols

from ai_emp.types import EquationProblem


def example_names() -> tuple[str, ...]:
    return ("fisher", "kdv")


def load_example(name: str) -> EquationProblem:
    normalized = name.strip().lower()
    x, t = symbols("x t")
    u = Function("u")
    field = u(x, t)

    if normalized == "fisher":
        equation = diff(field, t) - diff(field, x, 2) - field + field**2
        return EquationProblem(
            name="Fisher/KPP Equation",
            equation=equation,
            x=x,
            t=t,
            field=field,
            description="Reaction-diffusion PDE in zero form: u_t - u_xx - u + u^2 = 0.",
        )

    if normalized == "kdv":
        equation = diff(field, t) + 6 * field * diff(field, x) + diff(field, x, 3)
        return EquationProblem(
            name="Korteweg-de Vries Equation",
            equation=equation,
            x=x,
            t=t,
            field=field,
            description="Dispersive nonlinear PDE in zero form: u_t + 6 u u_x + u_xxx = 0.",
        )

    raise KeyError(f"Unknown example: {name}")


def build_problem(name: str, equation, x: Symbol, t: Symbol, field) -> EquationProblem:
    return EquationProblem(name=name, equation=equation, x=x, t=t, field=field)
