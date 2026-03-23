from __future__ import annotations

from dataclasses import dataclass

from sympy import Expr, Symbol, exp, sqrt, symbols, tanh


@dataclass(slots=True, frozen=True)
class SimplestProfile:
    method_id: str
    title: str
    symbol_name: str
    derivative_label: str
    preferred_equation_classes: tuple[str, ...]
    parameter_constraints: tuple[str, ...]

    def auxiliary_symbols(self) -> tuple[Symbol, ...]:
        raise NotImplementedError

    def derivative_rhs(self, profile_symbol: Symbol, parameters: dict[str, Symbol | Expr]) -> Expr:
        raise NotImplementedError

    def closed_form(self, profile_symbol: Symbol, parameters: dict[str, Symbol | Expr], z_expression: Expr) -> Expr:
        raise NotImplementedError


@dataclass(slots=True, frozen=True)
class ModifiedKudryashovLogisticProfile(SimplestProfile):
    def auxiliary_symbols(self) -> tuple[Symbol, ...]:
        return (symbols("alpha"),)

    def derivative_rhs(self, profile_symbol: Symbol, parameters: dict[str, Symbol | Expr]) -> Expr:
        alpha = parameters["alpha"]
        return alpha * profile_symbol * (1 - profile_symbol)

    def closed_form(self, profile_symbol: Symbol, parameters: dict[str, Symbol | Expr], z_expression: Expr) -> Expr:
        del profile_symbol
        alpha = parameters["alpha"]
        return 1 / (1 + exp(-alpha * z_expression))


@dataclass(slots=True, frozen=True)
class GeneralRiccatiProfile(SimplestProfile):
    def auxiliary_symbols(self) -> tuple[Symbol, ...]:
        return symbols("r0 r1 r2")

    def derivative_rhs(self, profile_symbol: Symbol, parameters: dict[str, Symbol | Expr]) -> Expr:
        return parameters["r0"] + parameters["r1"] * profile_symbol + parameters["r2"] * profile_symbol**2

    def closed_form(self, profile_symbol: Symbol, parameters: dict[str, Symbol | Expr], z_expression: Expr) -> Expr:
        del profile_symbol
        r0 = parameters["r0"]
        r1 = parameters["r1"]
        r2 = parameters["r2"]
        delta = sqrt(r1**2 - 4 * r0 * r2)
        return -r1 / (2 * r2) + delta * tanh(delta * z_expression / 2) / (2 * r2)


@dataclass(slots=True, frozen=True)
class TanhSech2Profile(SimplestProfile):
    def auxiliary_symbols(self) -> tuple[Symbol, ...]:
        return (symbols("alpha"),)

    def derivative_rhs(self, profile_symbol: Symbol, parameters: dict[str, Symbol | Expr]) -> Expr:
        alpha = parameters["alpha"]
        return alpha * (1 - profile_symbol**2)

    def closed_form(self, profile_symbol: Symbol, parameters: dict[str, Symbol | Expr], z_expression: Expr) -> Expr:
        del profile_symbol
        alpha = parameters["alpha"]
        return tanh(alpha * z_expression)


MODIFIED_KUDRYASHOV_LOGISTIC = ModifiedKudryashovLogisticProfile(
    method_id="modified_kudryashov_logistic",
    title="Modified Kudryashov Logistic Method",
    symbol_name="Q",
    derivative_label=r"Q_z = \alpha Q(1-Q)",
    preferred_equation_classes=("reaction-diffusion", "fisher-like", "newell-whitehead"),
    parameter_constraints=("alpha != 0",),
)

GENERAL_RICCATI = GeneralRiccatiProfile(
    method_id="general_riccati",
    title="General Riccati Simplest-Equation Method",
    symbol_name="R",
    derivative_label=r"R_z = r_0 + r_1 R + r_2 R^2",
    preferred_equation_classes=("burgers-like", "reaction-diffusion", "mixed-convective"),
    parameter_constraints=("r_2 != 0", r"r_1^2 - 4 r_0 r_2 \ge 0 for the canonical tanh branch"),
)

TANH_SECH2 = TanhSech2Profile(
    method_id="tanh_sech2",
    title="Tanh / Sech^2 Simplest-Equation Method",
    symbol_name="Y",
    derivative_label=r"Y_z = \alpha (1-Y^2)",
    preferred_equation_classes=("kdv-like", "mkdv-like", "burgers-like"),
    parameter_constraints=("alpha != 0",),
)

PROFILE_ALIASES = {
    "logistic_function": MODIFIED_KUDRYASHOV_LOGISTIC.method_id,
    "modified_kudryashov_logistic": MODIFIED_KUDRYASHOV_LOGISTIC.method_id,
    "general_riccati": GENERAL_RICCATI.method_id,
    "tanh_simplest_equation": TANH_SECH2.method_id,
    "tanh_sech2": TANH_SECH2.method_id,
}

PROFILES = {
    MODIFIED_KUDRYASHOV_LOGISTIC.method_id: MODIFIED_KUDRYASHOV_LOGISTIC,
    GENERAL_RICCATI.method_id: GENERAL_RICCATI,
    TANH_SECH2.method_id: TANH_SECH2,
}


def resolve_profile(profile_id: str) -> SimplestProfile:
    canonical_id = PROFILE_ALIASES.get(profile_id, profile_id)
    return PROFILES[canonical_id]
