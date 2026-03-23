from __future__ import annotations

from ai_emp.agent.state import FAILURE_TAXONOMY
from ai_emp.agent.service import SolverAgent
from ai_emp.output.artifacts import build_audit_artifact, build_solution_artifact, build_user_report
from ai_emp.solver.examples import load_example
from tests.fakes.fake_provider import ScriptedProvider


def test_report_artifacts_capture_solution_and_audit_state() -> None:
    report = SolverAgent(provider=ScriptedProvider()).run(load_example("fisher"))

    solution = build_solution_artifact(report.state)
    audit = build_audit_artifact(report.state)
    user_report = build_user_report(report.state, report.llm_summary)

    assert solution.raw_verified_count == 3
    assert solution.primary_family is not None
    assert solution.primary_family.auxiliary_profile_kind == "modified_kudryashov_logistic"
    assert "logistic" in solution.applied_skills
    assert solution.verification_result is not None
    assert solution.verification_result.machine_judgement == "exact_family_verified"

    assert audit.problem_profile is not None
    assert audit.skill_history
    assert audit.attempt_history
    assert audit.verification_result is not None
    assert audit.review_result is not None
    assert set(audit.failed_checks).issubset(FAILURE_TAXONOMY)

    assert user_report.title.endswith("Solution Report")
    assert user_report.llm_summary == report.llm_summary
    assert "verified exact family(ies)" in user_report.summary
