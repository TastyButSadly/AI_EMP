from __future__ import annotations

from ai_emp.agent.runtime.checkpoint import build_sqlite_checkpointer, make_initial_graph_state
from ai_emp.agent.runtime.graph import SolverGraphContext, build_solver_graph
from ai_emp.agent.runtime.session_store import SessionStore
from ai_emp.agent.service import SolverAgent
from ai_emp.agent.tools.registry import ToolRegistry
from ai_emp.solver.examples import load_example
from tests.fakes.fake_provider import ScriptedProvider


def test_langgraph_checkpoint_uses_lightweight_state_and_runtime_session(tmp_path) -> None:
    problem = load_example("fisher")
    agent = SolverAgent(provider=ScriptedProvider())
    checkpoint_path = tmp_path / "langgraph" / "checkpoints.sqlite"
    checkpointer = build_sqlite_checkpointer(checkpoint_path)
    session_store = SessionStore(root=tmp_path / "runtime_sessions")
    run_id = session_store.create(problem)
    config = {"configurable": {"thread_id": run_id}}

    try:
        graph = build_solver_graph(agent, checkpointer=checkpointer)
        result = graph.invoke(
            make_initial_graph_state(
                run_id,
                agent.max_attempts_per_skill,
                max_tool_turns=agent.max_tool_turns,
                max_skill_replacements=agent.max_skill_replacements,
            ),
            context=SolverGraphContext(registry=ToolRegistry(), session_store=session_store),
            config=config,
        )
        snapshot = graph.get_state(config)
        runtime_session = session_store.load(run_id)

        assert checkpoint_path.exists()
        assert snapshot.values["run_id"] == run_id
        assert snapshot.values["used_llm"] is True
        assert snapshot.values["decision_type"] == "accept"
        assert snapshot.values["attempt"] == 1
        assert snapshot.values["skill_replacements"] == 0
        assert "solver_state" not in snapshot.values
        assert result["run_id"] == run_id
        assert runtime_session.solver_state.solution_families
        assert runtime_session.solver_state.active_solving_skill is None
        assert runtime_session.solver_state.selected_skill_id is not None
        assert runtime_session.solver_state.final_summary
    finally:
        checkpointer.conn.close()
