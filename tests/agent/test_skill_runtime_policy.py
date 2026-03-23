from __future__ import annotations

from ai_emp.agent.state import (
    AttemptRecord,
    PivotDecision,
    ReviewResult,
    SkillCandidate,
    VerificationResult,
)
from ai_emp.agent.state import FAILURE_TAXONOMY
from ai_emp.agent.service import SolverAgent
from ai_emp.solver.examples import load_example
from tests.fakes.fake_provider import ScriptedProvider


def test_skill_priority_tracks_equation_regime() -> None:
    expected_first_skill = {
        "fisher": "logistic",
        "burgers": "riccati",
        "kdv": "dispersive_solitary",
        "mkdv": "dispersive_solitary",
        "newell_whitehead": "tanh",
    }

    agent = SolverAgent(provider=ScriptedProvider())
    for example_name, expected_skill in expected_first_skill.items():
        report = agent.run(load_example(example_name))
        assert report.state.attempt_state.skill_priority, example_name
        assert report.state.attempt_state.skill_priority[0] == expected_skill, example_name


def test_runtime_keeps_single_solving_skill_and_accepts_without_stage_skills() -> None:
    report = SolverAgent(provider=ScriptedProvider()).run(load_example("fisher"))

    assert report.state.active_solving_skill is None
    assert report.state.pivot_decision is not None
    assert report.state.pivot_decision.decision_type == "accept"
    assert report.state.pivot_decision.reason_code is None
    assert set(report.state.verification_result.failed_checks).issubset(FAILURE_TAXONOMY)
    solving_events = [
        (entry.action, entry.skill_id)
        for entry in report.state.skill_history
        if entry.skill_id in {"logistic", "tanh", "riccati", "dispersive_solitary"}
    ]
    assert solving_events == [
        ("activate", "logistic"),
        ("deactivate", "logistic"),
    ]


def test_replace_skill_path_uses_next_ranked_skill_when_available() -> None:
    agent = SolverAgent(provider=ScriptedProvider(), max_skill_replacements=3)
    state = agent.run(load_example("fisher")).state

    state.skill_candidates = [
        SkillCandidate("logistic", "logistic", 20, preferred_method_id="modified_kudryashov_logistic"),
        SkillCandidate("tanh", "tanh", 10, preferred_method_id="tanh_sech2"),
    ]
    state.selected_skill_id = "logistic"
    state.verification_result = VerificationResult(
        accepted=False,
        raw_result=("no family",),
        normalized_result=("no family",),
        status="rejected",
        machine_judgement="no_family_match",
        failed_checks=("no_family_match",),
    )
    state.review_result = ReviewResult(
        accepted=False,
        critique="No unique verified family was produced.",
        issues=("No unique verified families were produced.",),
        next_step_hints=(),
        machine_judgement="review_retry",
    )

    pivot = agent._build_pivot_decision(state, 1, agent.max_attempts_per_skill, agent.max_skill_replacements)
    assert pivot.decision_type == "replace_skill"

    state.attempt_history.append(
        AttemptRecord(
            attempt=1,
            selected_skill_id="logistic",
            selected_method_id="modified_kudryashov_logistic",
            summary="logistic failed",
            skill_priority=("logistic", "tanh"),
            verification_result=state.verification_result,
            pivot_decision=PivotDecision("replace_skill", "no_family_match"),
        )
    )

    next_skill = agent._select_skill_id(state, tuple(state.skill_candidates))
    assert next_skill == "tanh"
