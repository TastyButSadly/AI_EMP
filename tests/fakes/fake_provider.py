from __future__ import annotations

from dataclasses import dataclass
import re

from ai_emp.infra.llm.openai_provider import ToolCall, ToolMessage


@dataclass(slots=True)
class ScriptedProvider:
    enabled: bool = True

    def complete_text(self, *, messages: list[dict[str, object]]) -> str | None:
        del messages
        return (
            "**Workflow Summary**\n\n"
            "- The LangGraph tool loop completed with deterministic algebra.\n"
            "- The accepted branch passed $R_{PDE}=0$."
        )

    def parse_json(self, *, messages: list[dict[str, object]]) -> dict[str, object] | None:
        user_content = str(messages[-1]["content"])
        accepted = "status=accepted" in user_content and "unique_family_count=0" not in user_content
        if accepted:
            return {
                "accepted": True,
                "critique": "The attempt produced at least one unique verified exact family.",
                "issues": [],
                "next_step_hints": [],
            }
        return {
            "accepted": False,
            "critique": "The attempt did not produce a unique verified exact family.",
            "issues": ["No unique verified families were produced."],
            "next_step_hints": ["Continue the tool search."],
        }

    def parse_structured_json(
        self,
        *,
        messages: list[dict[str, object]],
        schema_name: str,
        schema: dict[str, object],
    ) -> dict[str, object] | None:
        del schema
        if schema_name == "report_summary":
            return {
                "literature_context": "Consulted method notes align the equation with the implemented traveling-wave exact-solution corpus.",
                "initial_hypothesis": "The workflow started from the top-ranked method family and treated it as an initial hypothesis only.",
                "raw_vs_unique_verification": "Raw verified branches were consolidated into unique exact families after deterministic equivalence collapse.",
                "original_pde_verification": "Accepted branches satisfy the original-PDE verification gate with zero residual.",
                "limitations": "The report covers special exact solutions within the implemented ansatz families rather than a general PDE solution.",
            }
        return self.parse_json(messages=messages)

    def call_with_tools(
        self,
        *,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]],
        tool_choice: str | dict[str, object] = "auto",
    ) -> ToolMessage | None:
        del tools
        del tool_choice
        user_content = str(messages[-1]["content"])
        profile_id = self._infer_profile_id(user_content)
        last_tool = self._last_tool(user_content)

        if last_tool == "verify_solutions":
            return ToolMessage(
                content="Verification has already been requested; stop the attempt.",
                tool_calls=(ToolCall(call_id="call-finish", name="finish", arguments={"summary": "Attempt complete."}),),
            )
        if last_tool == "run_profile_method":
            return ToolMessage(
                content="The profile branch has been generated; hand off to deterministic verification.",
                tool_calls=(ToolCall(call_id="call-finish", name="finish", arguments={"summary": "Search stage complete."}),),
            )
        if last_tool == "balance_profile_method":
            return ToolMessage(
                content="Balance guidance is available; run the selected profile family.",
                tool_calls=(
                    ToolCall(
                        call_id="call-run",
                        name="run_profile_method",
                        arguments={"profile_id": profile_id},
                    ),
                ),
            )
        if last_tool == "reduce_traveling_wave":
            return ToolMessage(
                content="The reduction is ready; estimate the ansatz degree before solving.",
                tool_calls=(
                    ToolCall(
                        call_id="call-balance",
                        name="balance_profile_method",
                        arguments={"profile_id": profile_id},
                    ),
                ),
            )
        return ToolMessage(
            content="The solving skill is selected; start with the traveling-wave reduction.",
            tool_calls=(ToolCall(call_id="call-reduce", name="reduce_traveling_wave", arguments={}),),
        )

    @staticmethod
    def _infer_profile_id(content: str) -> str:
        match = re.search(r"Equation classes:\s*([^\n]+)", content)
        if match is None:
            match = re.search(r"classes=\(([^)]*)\)", content)
        equation_classes = match.group(1) if match is not None else content
        if any(tag in equation_classes for tag in ("mkdv-like", "kdv-like", "newell-whitehead")):
            return "tanh_sech2"
        if any(tag in equation_classes for tag in ("burgers-like", "mixed-convective")):
            return "general_riccati"
        return "modified_kudryashov_logistic"

    @staticmethod
    def _last_tool(content: str) -> str | None:
        matches = re.findall(r"tool=([a-z_]+)", content)
        return matches[-1] if matches else None
