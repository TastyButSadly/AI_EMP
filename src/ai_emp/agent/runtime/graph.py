from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from ai_emp.agent.runtime.checkpoint import (
    SolverGraphState,
    build_sqlite_checkpointer,
    default_checkpoint_path,
    make_initial_graph_state,
)
from ai_emp.agent.runtime.session_store import SessionStore
from ai_emp.agent.tools.registry import ToolContext, ToolRegistry
from ai_emp.solver.types import EquationProblem

if TYPE_CHECKING:
    from ai_emp.agent.service import SolverAgent


@dataclass(slots=True, frozen=True)
class SolverGraphContext:
    registry: ToolRegistry
    session_store: SessionStore


def build_solver_graph(agent: SolverAgent, *, checkpointer=None):
    def profile_problem_node(
        graph_state: SolverGraphState,
        runtime: Runtime[SolverGraphContext],
    ) -> dict[str, object]:
        session = runtime.context.session_store.load(graph_state["run_id"])
        used_llm = agent._profile_problem(
            ToolContext(state=session.solver_state),
            runtime.context.registry,
        )
        runtime.context.session_store.save(graph_state["run_id"], session)
        return {"used_llm": graph_state["used_llm"] or used_llm}

    def select_and_activate_skill_node(
        graph_state: SolverGraphState,
        runtime: Runtime[SolverGraphContext],
    ) -> dict[str, object]:
        session = runtime.context.session_store.load(graph_state["run_id"])
        if session.solver_state.current_attempt.attempt_id != graph_state["attempt"]:
            session.reset_attempt(
                graph_state["attempt"],
                max_branch_candidates=graph_state["max_branch_candidates"],
                max_verification_passes=graph_state["max_verification_passes"],
            )
        else:
            session.configure_attempt_budgets(
                max_branch_candidates=graph_state["max_branch_candidates"],
                max_verification_passes=graph_state["max_verification_passes"],
            )
        used_llm = agent._select_and_activate_skill(
            ToolContext(state=session.solver_state),
            runtime.context.registry,
            graph_state["attempt"],
        )
        runtime.context.session_store.save(graph_state["run_id"], session)
        return {
            "used_llm": graph_state["used_llm"] or used_llm,
            "decision_type": None,
        }

    def run_attempt_node(
        graph_state: SolverGraphState,
        runtime: Runtime[SolverGraphContext],
    ) -> dict[str, object]:
        session = runtime.context.session_store.load(graph_state["run_id"])
        if session.solver_state.current_attempt.attempt_id != graph_state["attempt"]:
            session.reset_attempt(
                graph_state["attempt"],
                max_branch_candidates=graph_state["max_branch_candidates"],
                max_verification_passes=graph_state["max_verification_passes"],
            )
        else:
            session.configure_attempt_budgets(
                max_branch_candidates=graph_state["max_branch_candidates"],
                max_verification_passes=graph_state["max_verification_passes"],
            )
        used_llm = agent._run_attempt(
            ToolContext(state=session.solver_state),
            runtime.context.registry,
            graph_state["attempt"],
            graph_state["max_tool_turns"],
        )
        runtime.context.session_store.save(graph_state["run_id"], session)
        return {"used_llm": graph_state["used_llm"] or used_llm}

    def evaluate_and_decide_node(
        graph_state: SolverGraphState,
        runtime: Runtime[SolverGraphContext],
    ) -> dict[str, object]:
        session = runtime.context.session_store.load(graph_state["run_id"])
        used_llm = agent._evaluate_and_decide(
            ToolContext(state=session.solver_state),
            runtime.context.registry,
            graph_state["attempt"],
            graph_state["max_attempts_per_skill"],
            graph_state["max_skill_replacements"],
        )
        decision_type = (
            session.solver_state.pivot_decision.decision_type
            if session.solver_state.pivot_decision is not None
            else "terminate"
        )
        attempt = graph_state["attempt"]
        skill_replacements = graph_state["skill_replacements"]
        if decision_type == "replace_skill" and skill_replacements >= graph_state["max_skill_replacements"]:
            decision_type = "terminate"
        if decision_type in {"retry_same_skill", "retry_within_skill_strategy", "replace_skill"}:
            attempt += 1
        if decision_type == "replace_skill":
            skill_replacements += 1
        if decision_type in {"accept", "terminate"}:
            final_summary, summary_used_llm = agent._build_report_summary(session.solver_state)
            session.solver_state.final_summary = final_summary
            used_llm = used_llm or summary_used_llm
        runtime.context.session_store.save(graph_state["run_id"], session)
        return {
            "used_llm": graph_state["used_llm"] or used_llm,
            "decision_type": decision_type,
            "attempt": attempt,
            "skill_replacements": skill_replacements,
        }

    def route_after_evaluation(graph_state: SolverGraphState) -> str:
        decision_type = graph_state["decision_type"] or "terminate"
        if decision_type in {"retry_same_skill", "retry_within_skill_strategy"}:
            return "run_attempt"
        if decision_type == "replace_skill":
            return "select_and_activate_skill"
        return END

    graph = StateGraph(SolverGraphState, context_schema=SolverGraphContext)
    graph.add_node("profile_problem", profile_problem_node)
    graph.add_node("select_and_activate_skill", select_and_activate_skill_node)
    graph.add_node("run_attempt", run_attempt_node)
    graph.add_node("evaluate_and_decide", evaluate_and_decide_node)
    graph.add_edge(START, "profile_problem")
    graph.add_edge("profile_problem", "select_and_activate_skill")
    graph.add_edge("select_and_activate_skill", "run_attempt")
    graph.add_edge("run_attempt", "evaluate_and_decide")
    graph.add_conditional_edges(
        "evaluate_and_decide",
        route_after_evaluation,
        {
            "run_attempt": "run_attempt",
            "select_and_activate_skill": "select_and_activate_skill",
            END: END,
        },
    )
    return graph.compile(
        checkpointer=checkpointer or build_sqlite_checkpointer(),
        name="ai_emp_solver",
    )


def run_solver_graph(agent: SolverAgent, problem: EquationProblem):
    session_store = SessionStore()
    run_id = session_store.create(problem)
    checkpointer = build_sqlite_checkpointer(default_checkpoint_path())
    try:
        graph = build_solver_graph(agent, checkpointer=checkpointer)
        initial_state = make_initial_graph_state(
            run_id,
            agent.max_attempts_per_skill,
            max_tool_turns=agent.max_tool_turns,
            max_branch_candidates=agent.max_branch_candidates,
            max_verification_passes=agent.max_verification_passes,
            max_skill_replacements=agent.max_skill_replacements,
        )
        final_graph_state = graph.invoke(
            initial_state,
            context=SolverGraphContext(registry=ToolRegistry(), session_store=session_store),
            config={"configurable": {"thread_id": run_id}},
        )
        session = session_store.load(run_id)
        return {
            **final_graph_state,
            "solver_state": session.solver_state,
        }
    finally:
        checkpointer.conn.close()
