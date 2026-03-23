from __future__ import annotations

from hashlib import sha1

from sympy import Expr, Symbol, cancel, expand, factor, latex, limit, nan, oo, srepr, simplify, together, zoo

from ai_emp.solver.profiles import MODIFIED_KUDRYASHOV_LOGISTIC, TANH_SECH2
from ai_emp.solver.types import EquationProblem, ExactSolution, SolutionFamily


def build_solution_families(problem: EquationProblem, solutions: list[ExactSolution]) -> list[SolutionFamily]:
    verified = sorted(
        (
            solution
            for solution in solutions
            if solution.verified and solution.branch_type == "nontrivial"
        ),
        key=lambda item: item.solution_id,
    )
    clusters: list[list[ExactSolution]] = []

    for solution in verified:
        for cluster in clusters:
            if _solutions_are_equivalent(solution, cluster[0]):
                cluster.append(solution)
                break
        else:
            clusters.append([solution])

    families: list[SolutionFamily] = []
    for cluster in clusters:
        representative = min(cluster, key=_family_member_sort_key)
        is_stationary = not representative.canonical_field_solution.has(Symbol("t"))
        is_traveling_wave = True
        front_like_status = _front_like_status(representative.canonical_reduced_solution, is_stationary, is_traveling_wave)
        family_notes = list(_intrinsic_family_notes(problem, representative, len(cluster), is_stationary))
        family_id = _build_family_id(cluster, representative)
        families.append(
            SolutionFamily(
                family_id=family_id,
                representative_solution_id=representative.solution_id,
                member_solution_ids=tuple(sorted(solution.solution_id for solution in cluster)),
                raw_verified_count=len(cluster),
                canonical_reduced_form=representative.canonical_reduced_solution,
                canonical_field_form=representative.canonical_field_solution,
                auxiliary_profile_kind=representative.method_id,
                auxiliary_profile_closed_form=representative.auxiliary_profile_closed_form,
                ansatz_degree=representative.degree,
                is_stationary=is_stationary,
                is_traveling_wave=is_traveling_wave,
                front_like_status=front_like_status,
                family_notes=tuple(family_notes),
                representative_residual=representative.original_residual,
            )
        )

    families.sort(key=lambda family: _family_priority_key(family, _representative_by_id(family, verified)))
    return families


def normalize_equivalence_expression(expression: Expr) -> Expr:
    normalized = expression
    for transform in (together, cancel, factor, expand):
        try:
            normalized = transform(normalized)
        except Exception:
            continue
    return simplify(normalized)


def render_solution_family_detail(family: SolutionFamily, representative: ExactSolution) -> str:
    notes = f" notes={family.family_notes}" if family.family_notes else ""
    return (
        f"{family.family_id}: raw_verified={family.raw_verified_count}, "
        f"stationary={str(family.is_stationary).lower()}, "
        f"front_like={family.front_like_status}, "
        f"representative={representative.canonical_field_solution}.{notes}"
    )


def _solutions_are_equivalent(left: ExactSolution, right: ExactSolution) -> bool:
    left_reduced = normalize_equivalence_expression(left.canonical_reduced_solution)
    right_reduced = normalize_equivalence_expression(right.canonical_reduced_solution)
    if left_reduced == right_reduced:
        return True
    if _sampled_difference_is_nonzero(
        left_reduced,
        right_reduced,
        (((Symbol("z"), 0),), ((Symbol("z"), 1),), ((Symbol("z"), -1),)),
    ):
        return False

    reduced_difference = simplify(left_reduced - right_reduced)
    if reduced_difference == 0:
        return True
    reduced_equals = reduced_difference.equals(0)
    if reduced_equals is True:
        return True

    left_field = normalize_equivalence_expression(left.canonical_field_solution)
    right_field = normalize_equivalence_expression(right.canonical_field_solution)
    if left_field == right_field:
        return True
    if _sampled_difference_is_nonzero(
        left_field,
        right_field,
        (
            ((Symbol("x"), 0), (Symbol("t"), 0)),
            ((Symbol("x"), 1), (Symbol("t"), 0)),
            ((Symbol("x"), 0), (Symbol("t"), 1)),
        ),
    ):
        return False

    field_difference = simplify(left_field - right_field)
    if field_difference == 0:
        return True
    field_equals = field_difference.equals(0)
    return field_equals is True


def _sampled_difference_is_nonzero(
    left: Expr,
    right: Expr,
    substitutions: tuple[tuple[tuple[Symbol, int], ...], ...],
) -> bool:
    difference = left - right
    for sample_point in substitutions:
        candidate = simplify(difference.subs(dict(sample_point)))
        if candidate.is_number and candidate != 0:
            return True
    return False


def _family_member_sort_key(solution: ExactSolution) -> tuple[int, int, int, str]:
    return (
        len(latex(solution.canonical_reduced_solution)),
        len(latex(solution.canonical_field_solution)),
        solution.degree,
        solution.solution_id,
    )


def _family_priority_key(family: SolutionFamily, representative: ExactSolution) -> tuple[int, int, int, int, int, str]:
    front_like_rank = {"proven": 0, "unresolved": 1, "disproven": 2}[family.front_like_status]
    return (
        0 if not family.is_stationary else 1,
        0 if family.is_traveling_wave else 1,
        front_like_rank,
        len(latex(representative.canonical_field_solution)),
        family.ansatz_degree,
        family.family_id,
    )


def _intrinsic_family_notes(
    problem: EquationProblem,
    representative: ExactSolution,
    raw_verified_count: int,
    is_stationary: bool,
) -> tuple[str, ...]:
    notes: list[str] = list(representative.branch_notes)
    if raw_verified_count > 1:
        notes.append(f"collapsed from {raw_verified_count} equivalent raw branches")
    if is_stationary:
        notes.append("stationary exact branch")
    if representative.method_id == TANH_SECH2.method_id and not is_stationary:
        notes.append("solitary-wave exact branch")
    if representative.method_id == MODIFIED_KUDRYASHOV_LOGISTIC.method_id and not is_stationary:
        notes.append("front-like exact branch")
    if _sample_value_is_negative(problem, representative.canonical_field_solution):
        notes.append("sign-changing / negative-value branch")
    return tuple(dict.fromkeys(notes))


def _sample_value_is_negative(problem: EquationProblem, expression: Expr) -> bool:
    sample = simplify(expression.subs({problem.x: 0, problem.t: 0}))
    return bool(sample.is_real and sample.is_negative)


def _front_like_status(expression: Expr, is_stationary: bool, is_traveling_wave: bool) -> str:
    if is_stationary:
        return "disproven"
    if not is_traveling_wave:
        return "unresolved"

    z_symbol = Symbol("z")
    left_limit = _safe_limit(expression, z_symbol, -oo)
    right_limit = _safe_limit(expression, z_symbol, oo)
    if left_limit is None or right_limit is None:
        return "unresolved"
    left_status = _finite_limit_status(left_limit)
    right_status = _finite_limit_status(right_limit)
    if "unknown" in {left_status, right_status}:
        return "unresolved"
    if "nonfinite" in {left_status, right_status}:
        return "disproven"

    limit_difference = simplify(left_limit - right_limit)
    if limit_difference == 0:
        return "disproven"
    difference_equals = limit_difference.equals(0)
    if difference_equals is True:
        return "disproven"
    if difference_equals is None:
        return "unresolved"
    return "proven"


def _safe_limit(expression: Expr, symbol: Symbol, direction) -> Expr | None:
    try:
        return simplify(limit(expression, symbol, direction))
    except Exception:
        return None


def _finite_limit_status(value: Expr) -> str:
    if value.has(oo, -oo, zoo, nan):
        return "nonfinite"
    if value.is_finite is True:
        return "finite"
    if value.is_finite is False:
        return "nonfinite"
    return "unknown"


def _build_family_id(cluster: list[ExactSolution], representative: ExactSolution) -> str:
    normalized = normalize_equivalence_expression(representative.canonical_reduced_solution)
    min_degree = min(solution.degree for solution in cluster)
    payload = "|".join((representative.method_id, str(min_degree), srepr(normalized)))
    return f"fam_{sha1(payload.encode('utf-8')).hexdigest()[:12]}"


def _representative_by_id(family: SolutionFamily, solutions: list[ExactSolution]) -> ExactSolution:
    for solution in solutions:
        if solution.solution_id == family.representative_solution_id:
            return solution
    raise KeyError(f"Representative solution {family.representative_solution_id} not found.")
