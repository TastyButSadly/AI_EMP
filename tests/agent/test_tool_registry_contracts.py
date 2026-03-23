from __future__ import annotations

from ai_emp.agent.state import AgentState
from ai_emp.agent.tools.registry import ToolContext, ToolRegistry
from ai_emp.solver.examples import load_example


def _context(example: str = "fisher") -> tuple[AgentState, ToolContext, ToolRegistry]:
    state = AgentState(problem=load_example(example))
    return state, ToolContext(state=state), ToolRegistry()


def test_inspect_equation_tool_populates_structural_profile() -> None:
    state, context, registry = _context("fisher")

    execution = registry.execute("inspect_equation", context, {})

    assert execution.tool_name == "inspect_equation"
    assert execution.machine_judgement == "profile_complete"
    assert execution.normalized_result is not None
    assert execution.normalized_result["max_x_order"] == 2
    assert "reaction-diffusion" in execution.normalized_result["equation_classes"]
    assert state.equation_features is not None
    assert state.method_cards


def test_search_method_guidance_tool_returns_routing_contract() -> None:
    state, context, registry = _context("fisher")
    registry.execute("inspect_equation", context, {})

    execution = registry.execute(
        "search_method_guidance",
        context,
        {
            "query": "Fisher routing",
            "stage": "routing",
            "node_stage": "select_and_activate_skill",
            "skill_id": None,
            "skill_ids": ["logistic", "tanh"],
        },
    )

    assert execution.machine_judgement == "routing_packet_ready"
    assert execution.normalized_result is not None
    assert execution.normalized_result["stage"] == "routing"
    assert execution.normalized_result["descriptors"]
    assert execution.normalized_result["routing_hints"]
    assert state.knowledge_packet.stage == "routing"
    assert state.knowledge_packet.node_stage == "select_and_activate_skill"


def test_search_method_guidance_tool_returns_active_contract() -> None:
    state, context, registry = _context("kdv")
    registry.execute("inspect_equation", context, {})

    execution = registry.execute(
        "search_method_guidance",
        context,
        {
            "query": "KdV active solving guidance",
            "stage": "active",
            "node_stage": "run_attempt",
            "skill_id": "dispersive_solitary",
            "skill_ids": ["tanh", "dispersive_solitary"],
        },
    )

    assert execution.machine_judgement == "active_packet_ready"
    assert execution.normalized_result is not None
    assert execution.normalized_result["stage"] == "active"
    assert execution.normalized_result["record_counts"]["method_playbooks"] >= 1
    assert execution.normalized_result["method_playbook_ids"]
    assert execution.normalized_result["evidence_lines"]
    assert state.knowledge_packet.stage == "active"
    assert state.knowledge_packet.skill_id == "dispersive_solitary"


def test_list_method_profiles_tool_lists_executable_registry() -> None:
    _state, context, registry = _context()

    execution = registry.execute("list_method_profiles", context, {})

    assert execution.machine_judgement == "registry_listed"
    assert execution.raw_result is not None
    assert execution.raw_result["method_ids"] == (
        "modified_kudryashov_logistic",
        "general_riccati",
        "tanh_sech2",
    )
    assert execution.normalized_result == {"count": 3}


def test_propose_method_candidates_tool_ranks_methods_from_local_state() -> None:
    state, context, registry = _context("kdv")

    execution = registry.execute("propose_method_candidates", context, {})

    assert execution.machine_judgement == "method_candidates_ranked"
    assert execution.normalized_result is not None
    assert execution.normalized_result["top_method_id"] == "tanh_sech2"
    assert state.method_candidates
    assert state.method_candidates[0].method_id == "tanh_sech2"


def test_reduce_traveling_wave_tool_records_reduction_payload() -> None:
    state, context, registry = _context("burgers")

    execution = registry.execute("reduce_traveling_wave", context, {})

    assert execution.machine_judgement == "reduction_ready"
    assert execution.normalized_result is not None
    assert execution.normalized_result["z_symbol"] == "z"
    assert execution.normalized_result["speed_symbol"] == "c"
    assert state.reduction is not None
    assert str(state.reduction.z_symbol) == "z"
    assert str(state.reduction.speed_symbol) == "c"


def test_balance_profile_method_tool_records_balance_window() -> None:
    state, context, registry = _context("fisher")
    registry.execute("reduce_traveling_wave", context, {})

    execution = registry.execute("balance_profile_method", context, {"profile_id": "modified_kudryashov_logistic"})

    assert execution.machine_judgement == "balance_ready"
    assert execution.normalized_result is not None
    assert execution.normalized_result["profile_id"] == "modified_kudryashov_logistic"
    assert execution.normalized_result["degree_window"] == (1, 2)
    assert "modified_kudryashov_logistic" in state.balance_recommendations


def test_run_profile_method_tool_generates_branch_candidates() -> None:
    state, context, registry = _context("fisher")
    registry.execute("reduce_traveling_wave", context, {})
    registry.execute("balance_profile_method", context, {"profile_id": "modified_kudryashov_logistic"})

    execution = registry.execute("run_profile_method", context, {"profile_id": "modified_kudryashov_logistic"})

    assert execution.machine_judgement == "branches_generated"
    assert execution.normalized_result is not None
    assert execution.normalized_result["profile_id"] == "modified_kudryashov_logistic"
    assert execution.normalized_result["produced_count"] >= 1
    assert state.candidate_solutions
    assert any(solution.verified for solution in state.candidate_solutions)


def test_verify_solutions_tool_builds_normalized_verifier_payload() -> None:
    state, context, registry = _context("fisher")
    registry.execute("reduce_traveling_wave", context, {})
    registry.execute("balance_profile_method", context, {"profile_id": "modified_kudryashov_logistic"})
    registry.execute("run_profile_method", context, {"profile_id": "modified_kudryashov_logistic"})

    execution = registry.execute("verify_solutions", context, {})

    assert execution.tool_name == "verify_solutions"
    assert execution.normalized_result is not None
    assert set(execution.normalized_result) == {
        "canonicalization",
        "equivalence_collapse",
        "verification_decision",
    }
    assert execution.normalized_result["canonicalization"]["candidate_solution_ids"]
    assert execution.normalized_result["verification_decision"]["status"] in {"accepted", "rejected"}
    assert execution.normalized_result["verification_decision"]["unique_family_count"] == len(state.solution_families)


def test_finish_tool_records_loop_summary() -> None:
    state, context, registry = _context()

    execution = registry.execute("finish", context, {"summary": "Attempt complete."})

    assert execution.tool_name == "finish"
    assert execution.machine_judgement == "attempt_finished"
    assert execution.raw_result == {"summary": "Attempt complete."}
    assert execution.normalized_result == {"summary": "Attempt complete."}
    assert state.executions[-1] == execution


def test_tool_registry_schema_uses_strict_function_contracts() -> None:
    registry = ToolRegistry()

    schema = {item["function"]["name"]: item["function"] for item in registry.schema()}

    assert schema["inspect_equation"]["strict"] is True
    assert schema["inspect_equation"]["parameters"]["required"] == []
    assert schema["search_method_guidance"]["parameters"]["required"] == [
        "query",
        "stage",
        "node_stage",
        "skill_id",
        "skill_ids",
    ]
    assert schema["run_profile_method"]["parameters"]["properties"]["max_degree"]["type"] == ["integer", "null"]
    assert schema["run_profile_method"]["parameters"]["required"] == ["profile_id", "max_degree"]
