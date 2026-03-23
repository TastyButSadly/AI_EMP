from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
from typing import Any

from ai_emp.agent.state import AgentState, ToolExecution, ToolSpec

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ToolContext:
    state: AgentState


ToolHandler = Callable[[ToolContext, dict[str, Any]], ToolExecution]


class ToolRegistry:
    def __init__(self) -> None:
        from ai_emp.agent.tools import handlers

        self._handlers: dict[str, ToolHandler] = {
            "inspect_equation": handlers.inspect_equation_tool,
            "search_method_guidance": handlers.search_method_guidance_tool,
            "list_method_profiles": handlers.list_method_profiles_tool,
            "propose_method_candidates": handlers.propose_method_candidates_tool,
            "reduce_traveling_wave": handlers.reduce_traveling_wave_tool,
            "balance_profile_method": handlers.balance_profile_method_tool,
            "run_profile_method": handlers.run_profile_method_tool,
            "verify_solutions": handlers.verify_solutions_tool,
            "finish": handlers.finish_tool,
        }
        self._specs: dict[str, ToolSpec] = {
            "inspect_equation": ToolSpec(
                name="inspect_equation",
                description="Extract structural features of the PDE before choosing an exact-solution method.",
                parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            ),
            "search_method_guidance": ToolSpec(
                name="search_method_guidance",
                description="Search the typed local knowledge pack for exact-solution guidance relevant to the current equation features.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "stage": {"type": "string", "enum": ["routing", "active"]},
                        "node_stage": {"type": ["string", "null"]},
                        "skill_id": {"type": ["string", "null"]},
                        "skill_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "required": ["query", "stage", "node_stage", "skill_id", "skill_ids"],
                    "additionalProperties": False,
                },
            ),
            "list_method_profiles": ToolSpec(
                name="list_method_profiles",
                description="List the currently implemented executable method families and their applicability.",
                parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            ),
            "propose_method_candidates": ToolSpec(
                name="propose_method_candidates",
                description="Rank executable method families using equation features and retrieved typed knowledge records.",
                parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            ),
            "reduce_traveling_wave": ToolSpec(
                name="reduce_traveling_wave",
                description="Apply the traveling-wave reduction u(x,t)=U(x-ct).",
                parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            ),
            "balance_profile_method": ToolSpec(
                name="balance_profile_method",
                description="Estimate the admissible polynomial degree window for a chosen auxiliary-profile family.",
                parameters={
                    "type": "object",
                    "properties": {"profile_id": {"type": "string"}},
                    "required": ["profile_id"],
                    "additionalProperties": False,
                },
            ),
            "run_profile_method": ToolSpec(
                name="run_profile_method",
                description="Run a generic finite-profile exact-solution tool by profile id.",
                parameters={
                    "type": "object",
                    "properties": {
                        "profile_id": {"type": "string"},
                        "max_degree": {"type": ["integer", "null"]},
                    },
                    "required": ["profile_id", "max_degree"],
                    "additionalProperties": False,
                },
            ),
            "verify_solutions": ToolSpec(
                name="verify_solutions",
                description="Check all candidate solutions by direct substitution into the reduced ODE and the original PDE.",
                parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            ),
            "finish": ToolSpec(
                name="finish",
                description="Finish the tool-selection loop once enough evidence has been gathered.",
                parameters={
                    "type": "object",
                    "properties": {"summary": {"type": "string"}},
                    "required": ["summary"],
                    "additionalProperties": False,
                },
            ),
        }

    def schema(
        self,
        *,
        allowed_tools: tuple[str, ...] | None = None,
        include_finish: bool = True,
    ) -> list[dict[str, Any]]:
        selected = self._select_tool_names(allowed_tools=allowed_tools, include_finish=include_finish)
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                    "strict": True,
                },
            }
            for name, spec in self._specs.items()
            if name in selected
        ]

    def execute(self, name: str, context: ToolContext, arguments: dict[str, Any] | None = None) -> ToolExecution:
        handler = self._handlers[name]
        payload = arguments or {}
        logger.info("Executing tool=%s arguments=%s", name, payload)
        execution = handler(context, payload)
        logger.info(
            "Completed tool=%s status=%s machine_judgement=%s",
            name,
            execution.status,
            execution.machine_judgement,
        )
        return execution

    def available_tool_names(
        self,
        *,
        allowed_tools: tuple[str, ...] | None = None,
        include_finish: bool = True,
    ) -> tuple[str, ...]:
        return self._select_tool_names(allowed_tools=allowed_tools, include_finish=include_finish)

    def _select_tool_names(
        self,
        *,
        allowed_tools: tuple[str, ...] | None = None,
        include_finish: bool,
    ) -> tuple[str, ...]:
        names = list(self._handlers)
        if allowed_tools is not None:
            allowed = set(allowed_tools)
            names = [name for name in names if name in allowed]
        if include_finish and "finish" not in names:
            names.append("finish")
        if not include_finish:
            names = [name for name in names if name != "finish"]
        return tuple(names)
