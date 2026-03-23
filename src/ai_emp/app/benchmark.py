from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ai_emp.agent.service import SolverAgent
from ai_emp.infra.llm.openai_provider import OpenAIProvider
from ai_emp.infra.runtime_logging import configure_runtime_logging
from ai_emp.infra.settings import Settings
from ai_emp.knowledge.corpus import load_runtime_records
from ai_emp.knowledge.types import BenchmarkCase
from ai_emp.solver.examples import example_names, load_example
from ai_emp.solver.parsing import parse_equation_text


@dataclass(slots=True, frozen=True)
class LiteratureBenchmarkCase:
    index: int
    case_id: str
    title: str
    summary: str
    expected_method: str
    expected_auxiliary_family: str
    expected_degree_window: tuple[int, int]
    source_title: str


@dataclass(slots=True, frozen=True)
class LiteratureBenchmarkResult:
    case: LiteratureBenchmarkCase
    actual_method: str | None
    actual_auxiliary_family: str | None
    matched_expected_method: bool
    matched_expected_family: bool
    verified_family_count: int
    raw_verified_nonconstant_count: int
    accepted: bool


@dataclass(slots=True, frozen=True)
class LiteratureBenchmarkRun:
    selected_cases: tuple[LiteratureBenchmarkCase, ...]
    results: tuple[LiteratureBenchmarkResult, ...]

    @property
    def matched_cases(self) -> int:
        return sum(1 for result in self.results if result.matched_expected_method and result.accepted)


def available_literature_benchmark_cases() -> tuple[LiteratureBenchmarkCase, ...]:
    benchmark_records = [
        record
        for record in load_runtime_records()
        if isinstance(record, BenchmarkCase)
    ]
    return tuple(
        LiteratureBenchmarkCase(
            index=index,
            case_id=record.case_id,
            title=record.meta.title,
            summary=record.summary,
            expected_method=record.expected_method,
            expected_auxiliary_family=record.expected_auxiliary_family,
            expected_degree_window=record.expected_degree_window,
            source_title=record.meta.citation,
        )
        for index, record in enumerate(benchmark_records, start=1)
    )


def select_literature_benchmark_cases(selection: str | None = None) -> tuple[LiteratureBenchmarkCase, ...]:
    cases = available_literature_benchmark_cases()
    if selection is None or selection.strip().lower() in {"", "all"}:
        return cases

    by_id = {case.case_id: case for case in cases}
    by_index = {str(case.index): case for case in cases}
    selected: list[LiteratureBenchmarkCase] = []
    seen: set[str] = set()

    for token in (part.strip() for part in selection.split(",")):
        if not token:
            continue
        resolved = by_index.get(token) or by_id.get(token.lower())
        if resolved is None:
            raise KeyError(f"Unknown benchmark selection token: {token}")
        if resolved.case_id not in seen:
            selected.append(resolved)
            seen.add(resolved.case_id)
    return tuple(selected)


def run_literature_benchmark(
    *,
    selection: str | None = None,
    provider=None,
    env_file: str | Path | None = ".env",
) -> LiteratureBenchmarkRun:
    configure_runtime_logging()
    selected_cases = select_literature_benchmark_cases(selection)
    if provider is None:
        settings = Settings.load(env_file)
        provider = OpenAIProvider(settings)
    agent = SolverAgent(provider=provider)

    results: list[LiteratureBenchmarkResult] = []
    for case in selected_cases:
        problem = _problem_for_case(case.case_id)
        report = agent.run(problem)
        primary_family = report.state.solution_families[0] if report.state.solution_families else None
        actual_method = primary_family.auxiliary_profile_kind if primary_family is not None else None
        actual_auxiliary_family = _auxiliary_family_name(actual_method)
        raw_verified_nonconstant_count = sum(
            1
            for solution in report.state.candidate_solutions
            if solution.verified and solution.branch_type == "nontrivial"
        )
        results.append(
            LiteratureBenchmarkResult(
                case=case,
                actual_method=actual_method,
                actual_auxiliary_family=actual_auxiliary_family,
                matched_expected_method=actual_method == case.expected_method,
                matched_expected_family=actual_auxiliary_family == case.expected_auxiliary_family,
                verified_family_count=len(report.state.solution_families),
                raw_verified_nonconstant_count=raw_verified_nonconstant_count,
                accepted=bool(report.state.solution_families),
            )
        )
    return LiteratureBenchmarkRun(selected_cases=selected_cases, results=tuple(results))


def _problem_for_case(case_id: str):
    normalized = case_id.strip().lower()
    if normalized in example_names():
        return load_example(normalized)
    record = next(
        (
            item
            for item in load_runtime_records()
            if isinstance(item, BenchmarkCase) and item.case_id == normalized
        ),
        None,
    )
    if record is None:
        raise KeyError(f"Unknown benchmark case: {case_id}")
    return parse_equation_text(record.equation_text, name=record.meta.title)


def _auxiliary_family_name(method_id: str | None) -> str | None:
    if method_id == "modified_kudryashov_logistic":
        return "logistic"
    if method_id == "general_riccati":
        return "riccati"
    if method_id == "tanh_sech2":
        return "tanh"
    return None


__all__ = (
    "LiteratureBenchmarkCase",
    "LiteratureBenchmarkResult",
    "LiteratureBenchmarkRun",
    "available_literature_benchmark_cases",
    "select_literature_benchmark_cases",
    "run_literature_benchmark",
)
