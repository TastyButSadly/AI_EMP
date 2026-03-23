from __future__ import annotations

from ai_emp.agent.state import AgentState
from ai_emp.agent.tools.handlers import build_method_candidates
from ai_emp.agent.service import SolverAgent
from ai_emp.knowledge.corpus import retrieve_knowledge
from ai_emp.solver.examples import load_example
from ai_emp.solver.features import extract_equation_features
from ai_emp.solver.parsing import parse_equation_text
from tests.fakes.fake_provider import ScriptedProvider


def test_benchmark_suite_selects_expected_method_families() -> None:
    expected = {
        "fisher": "modified_kudryashov_logistic",
        "scaled_fisher": "modified_kudryashov_logistic",
        "newell_whitehead": "tanh_sech2",
        "burgers": "general_riccati",
        "kdv": "tanh_sech2",
        "mkdv": "tanh_sech2",
    }

    agent = SolverAgent(provider=ScriptedProvider())
    for name, expected_family in expected.items():
        report = agent.run(load_example(name))
        assert report.state.solution_families, name
        assert report.state.solution_families[0].auxiliary_profile_kind == expected_family
        assert report.state.solution_families[0].representative_residual == 0


def test_feature_based_corpus_search_prefers_relevant_notes() -> None:
    fisher_features = extract_equation_features(load_example("fisher"))
    fisher_packet = retrieve_knowledge(features=fisher_features)
    assert fisher_packet.method_playbooks
    assert fisher_packet.method_playbooks[0].method_id == "modified_kudryashov_logistic"
    assert any(note.equation_family_id == "fisher_like_fronts" for note in fisher_packet.equation_family_notes)
    assert any(case.case_id == "fisher" for case in fisher_packet.benchmark_cases)

    kdv_features = extract_equation_features(load_example("kdv"))
    kdv_packet = retrieve_knowledge(features=kdv_features)
    assert kdv_packet.method_playbooks
    assert kdv_packet.method_playbooks[0].method_id == "tanh_sech2"
    assert any(note.equation_family_id == "kdv_solitary_waves" for note in kdv_packet.equation_family_notes)
    assert any(case.case_id == "kdv" for case in kdv_packet.benchmark_cases)


def test_knowledge_driven_candidate_ranking_penalizes_mismatched_families() -> None:
    state = AgentState(problem=load_example("kdv"))
    state.equation_features = extract_equation_features(state.problem)

    candidates = build_method_candidates(state)

    assert candidates
    assert candidates[0].method_id == "tanh_sech2"
    assert "modified_kudryashov_logistic" not in {candidate.method_id for candidate in candidates}
    assert any(record_id in {"kdv_solitary_waves", "kdv"} for record_id in candidates[0].support_record_ids)


def test_held_out_custom_equations_generate_exact_families() -> None:
    agent = SolverAgent(provider=ScriptedProvider())

    scaled_fisher = parse_equation_text(
        "Eq(diff(u(x,t), t), 3*diff(u(x,t), x, 2) + 2*u(x,t) - 2*u(x,t)**2)",
        name="Custom Equation",
    )
    burgers_like = parse_equation_text(
        "Eq(diff(u(x,t), t), diff(u(x,t), x, 2) - u(x,t)*diff(u(x,t), x))",
        name="Custom Equation",
    )

    fisher_report = agent.run(scaled_fisher)
    burgers_report = agent.run(burgers_like)

    assert fisher_report.state.solution_families
    assert fisher_report.state.solution_families[0].auxiliary_profile_kind == "modified_kudryashov_logistic"
    assert burgers_report.state.solution_families
    assert burgers_report.state.solution_families[0].auxiliary_profile_kind == "general_riccati"
