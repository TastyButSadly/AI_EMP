from __future__ import annotations

from dataclasses import replace

from ai_emp.agent.runtime.policy_context import load_node_policy
from ai_emp.agent.service import SolverAgent
from ai_emp.agent.state import AgentState
from ai_emp.agent.tools.registry import ToolContext, ToolRegistry
from ai_emp.knowledge.corpus import retrieve_knowledge
from ai_emp.solver.examples import load_example
from ai_emp.solver.features import extract_equation_features
from tests.fakes.fake_provider import ScriptedProvider


def test_staged_retrieval_separates_routing_and_active_packets() -> None:
    features = extract_equation_features(load_example("fisher"))

    routing = retrieve_knowledge(
        features=features,
        stage="routing",
        node_stage="select_and_activate_skill",
        skill_id=None,
        skill_ids=("logistic", "tanh"),
    )
    active = retrieve_knowledge(
        features=features,
        stage="active",
        node_stage="run_attempt",
        skill_id="logistic",
        skill_ids=("logistic", "tanh"),
    )

    assert routing.node_stage == "select_and_activate_skill"
    assert active.node_stage == "run_attempt"
    assert routing.descriptors
    assert routing.routing_hints
    assert not routing.method_playbooks
    assert not routing.review_rules
    assert not routing.benchmark_cases

    assert active.method_playbooks
    assert active.review_rules
    assert active.benchmark_cases
    assert active.method_playbooks[0].method_id == "modified_kudryashov_logistic"


def test_branch_and_verification_budgets_are_enforced() -> None:
    state = AgentState(problem=load_example("fisher"))
    state.current_attempt.max_branch_candidates = 1
    state.current_attempt.max_verification_passes = 1
    context = ToolContext(state=state)
    registry = ToolRegistry()

    registry.execute("inspect_equation", context, {})
    registry.execute("reduce_traveling_wave", context, {})
    registry.execute("balance_profile_method", context, {"profile_id": "modified_kudryashov_logistic"})

    branch_execution = registry.execute("run_profile_method", context, {"profile_id": "modified_kudryashov_logistic"})
    assert branch_execution.normalized_result is not None
    assert branch_execution.normalized_result["kept_count"] == 1
    assert "raw branch candidate cap applied" in branch_execution.warnings

    first_verify = registry.execute("verify_solutions", context, {})
    second_verify = registry.execute("verify_solutions", context, {})

    assert first_verify.status in {"accepted", "rejected"}
    assert second_verify.status == "budget_exhausted"
    assert second_verify.machine_judgement == "verification_budget_exhausted"
    assert second_verify.normalized_result is not None
    assert second_verify.normalized_result["verification_decision"]["warnings"] == ("verification pass cap reached",)
    assert state.current_attempt.verification_pass_count == 1


def test_verify_solutions_separates_consolidation_subphases() -> None:
    state = AgentState(problem=load_example("fisher"))
    context = ToolContext(state=state)
    registry = ToolRegistry()

    registry.execute("inspect_equation", context, {})
    registry.execute("reduce_traveling_wave", context, {})
    registry.execute("balance_profile_method", context, {"profile_id": "modified_kudryashov_logistic"})
    registry.execute("run_profile_method", context, {"profile_id": "modified_kudryashov_logistic"})

    duplicate = next(
        solution for solution in state.candidate_solutions if solution.verified and solution.branch_type == "nontrivial"
    )
    state.candidate_solutions.append(replace(duplicate, solution_id=f"{duplicate.solution_id}_duplicate"))

    verify_execution = registry.execute("verify_solutions", context, {})

    assert verify_execution.normalized_result is not None
    assert "canonicalization" in verify_execution.normalized_result
    assert "equivalence_collapse" in verify_execution.normalized_result
    assert "verification_decision" in verify_execution.normalized_result
    assert (
        "equivalent raw branches collapsed during consolidation"
        in verify_execution.normalized_result["equivalence_collapse"]["warnings"]
    )
    assert verify_execution.normalized_result["verification_decision"]["warnings"] == ()

    verification = SolverAgent(provider=ScriptedProvider())._build_verification_result(state, 1)
    assert "equivalent raw branches collapsed during consolidation" not in verification.warnings


def test_select_and_activate_skill_prepares_configuration_without_solving_activation() -> None:
    state = AgentState(problem=load_example("fisher"))
    context = ToolContext(state=state)
    registry = ToolRegistry()
    agent = SolverAgent(provider=ScriptedProvider())

    used_llm = agent._select_and_activate_skill(context, registry, 1)

    assert used_llm is False
    assert state.active_solving_skill is None
    assert state.selected_skill_id is not None
    assert state.selected_method_id is not None
    assert "strategy-preparation stage" in load_node_policy("select_and_activate_skill.md")
    assert "do not activate the solving skill in this node" in load_node_policy("select_and_activate_skill.md")


def test_verify_solutions_tracks_constant_exact_branches_without_promoting_them_to_families() -> None:
    state = AgentState(problem=load_example("fisher"))
    context = ToolContext(state=state)
    registry = ToolRegistry()

    registry.execute("inspect_equation", context, {})
    registry.execute("reduce_traveling_wave", context, {})
    registry.execute("balance_profile_method", context, {"profile_id": "modified_kudryashov_logistic"})
    registry.execute("run_profile_method", context, {"profile_id": "modified_kudryashov_logistic"})

    state.candidate_solutions = [
        solution for solution in state.candidate_solutions if solution.branch_type == "constant"
    ]

    verify_execution = registry.execute("verify_solutions", context, {})

    assert verify_execution.status == "rejected"
    assert verify_execution.machine_judgement == "only_constant_exact_branches"
    assert verify_execution.normalized_result is not None
    assert verify_execution.normalized_result["canonicalization"]["verified_constant_solution_ids"]
    assert verify_execution.normalized_result["verification_decision"]["constant_exact_count"] == 2
    assert verify_execution.normalized_result["verification_decision"]["raw_verified_count"] == 0
