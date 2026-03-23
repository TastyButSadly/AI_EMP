from __future__ import annotations

from dataclasses import dataclass
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from ai_emp.agent.state import AgentState, AttemptState
from ai_emp.infra.paths import results_root
from ai_emp.knowledge.corpus import METHOD_CARDS
from ai_emp.solver.types import EquationProblem


@dataclass(slots=True)
class RuntimeSession:
    solver_state: AgentState

    def configure_attempt_budgets(
        self,
        *,
        max_branch_candidates: int | None = None,
        max_verification_passes: int | None = None,
    ) -> None:
        current = self.solver_state.current_attempt
        if max_branch_candidates is not None:
            current.max_branch_candidates = max_branch_candidates
        if max_verification_passes is not None:
            current.max_verification_passes = max_verification_passes

    def reset_attempt(
        self,
        attempt: int,
        *,
        max_branch_candidates: int | None = None,
        max_verification_passes: int | None = None,
    ) -> None:
        current = self.solver_state.current_attempt
        self.solver_state.current_attempt = AttemptState(
            attempt_id=attempt,
            active_skill=current.active_skill,
            selected_skill_id=current.selected_skill_id,
            selected_method_id=current.selected_method_id,
            skill_priority=current.skill_priority,
            max_branch_candidates=max_branch_candidates if max_branch_candidates is not None else current.max_branch_candidates,
            max_verification_passes=(
                max_verification_passes if max_verification_passes is not None else current.max_verification_passes
            ),
        )
        self.solver_state.verification_result = None
        self.solver_state.review_result = None
        self.solver_state.pivot_decision = None


class SessionStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or (results_root() / "runtime_sessions")
        self.root.mkdir(parents=True, exist_ok=True)

    def create(self, problem: EquationProblem) -> str:
        run_id = uuid4().hex
        session = RuntimeSession(
            solver_state=AgentState(
                problem=problem,
                method_cards=list(METHOD_CARDS),
                attempt_state=AttemptState(attempt_id=1),
            )
        )
        self.save(run_id, session)
        return run_id

    def load(self, run_id: str) -> RuntimeSession:
        path = self._path(run_id)
        if not path.exists():
            raise FileNotFoundError(f"Runtime session does not exist: {run_id}")
        with path.open("rb") as handle:
            return pickle.load(handle)

    def save(self, run_id: str, session: RuntimeSession) -> None:
        path = self._path(run_id)
        with NamedTemporaryFile("wb", delete=False, dir=path.parent) as handle:
            pickle.dump(session, handle, protocol=pickle.HIGHEST_PROTOCOL)
            temp_path = Path(handle.name)
        temp_path.replace(path)

    def _path(self, run_id: str) -> Path:
        return self.root / f"{run_id}.pkl"
