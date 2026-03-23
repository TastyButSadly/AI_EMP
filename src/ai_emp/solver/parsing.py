from __future__ import annotations

from sympy import Eq, Function, diff, sympify, symbols
from sympy.core.relational import Equality

from ai_emp.solver.types import EquationProblem


def parse_equation_text(text: str, *, name: str = "Custom Equation") -> EquationProblem:
    x, t = symbols("x t")
    u = Function("u")
    local_dict = {
        "Eq": Eq,
        "Derivative": diff,
        "diff": diff,
        "u": u,
        "x": x,
        "t": t,
    }
    parsed = sympify(text, locals=local_dict)
    if isinstance(parsed, Equality):
        equation = parsed.lhs - parsed.rhs
    else:
        equation = parsed
    return EquationProblem(
        name=name,
        equation=equation,
        x=x,
        t=t,
        field=u(x, t),
        description="Equation loaded from CLI text input.",
    )
