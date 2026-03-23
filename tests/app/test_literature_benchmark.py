from __future__ import annotations

from ai_emp.app.benchmark import (
    available_literature_benchmark_cases,
    run_literature_benchmark,
    select_literature_benchmark_cases,
)
from tests.fakes.fake_provider import ScriptedProvider


def test_available_literature_benchmark_cases_follow_manifest_scope() -> None:
    cases = available_literature_benchmark_cases()

    assert tuple(case.case_id for case in cases) == (
        "fisher",
        "scaled_fisher",
        "newell_whitehead",
        "burgers",
        "kdv",
        "mkdv",
        "generalized_fisher",
        "generalized_newell_whitehead",
        "generalized_burgers",
        "kdv_burgers",
        "generalized_mkdv",
    )
    assert cases[0].index == 1
    assert cases[-1].index == 11
    assert all(case.expected_method for case in cases)


def test_select_literature_benchmark_cases_supports_indices_and_ids() -> None:
    selected = select_literature_benchmark_cases("1,4,mkdv")

    assert [case.case_id for case in selected] == [
        "fisher",
        "burgers",
        "mkdv",
    ]


def test_run_literature_benchmark_matches_current_supported_suite() -> None:
    run = run_literature_benchmark(selection="all", provider=ScriptedProvider())

    assert len(run.results) == 11
    assert run.matched_cases == 11
    assert all(result.accepted for result in run.results)
    assert all(result.matched_expected_method for result in run.results)
    assert all(result.matched_expected_family for result in run.results)
