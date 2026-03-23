from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver

from ai_emp.infra.paths import results_root


class SolverGraphState(TypedDict):
    run_id: str
    used_llm: bool
    attempt: int
    max_attempts_per_skill: int
    max_tool_turns: int
    max_branch_candidates: int
    max_verification_passes: int
    max_skill_replacements: int
    skill_replacements: int
    decision_type: str | None


def make_initial_graph_state(
    run_id: str,
    max_attempts_per_skill: int,
    *,
    max_tool_turns: int = 8,
    max_branch_candidates: int = 12,
    max_verification_passes: int = 1,
    max_skill_replacements: int = 0,
) -> SolverGraphState:
    return {
        "run_id": run_id,
        "used_llm": False,
        "attempt": 1,
        "max_attempts_per_skill": max_attempts_per_skill,
        "max_tool_turns": max_tool_turns,
        "max_branch_candidates": max_branch_candidates,
        "max_verification_passes": max_verification_passes,
        "max_skill_replacements": max_skill_replacements,
        "skill_replacements": 0,
        "decision_type": None,
    }


def build_sqlite_checkpointer(path: Path | None = None) -> SqliteSaver:
    conn_string = str(path) if path is not None else ":memory:"
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
    checkpointer = SqliteSaver(sqlite3.connect(conn_string, check_same_thread=False))
    checkpointer.setup()
    return checkpointer


def default_checkpoint_path() -> Path:
    return results_root() / "langgraph" / "checkpoints.sqlite"
