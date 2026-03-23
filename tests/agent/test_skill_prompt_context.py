from __future__ import annotations

from dataclasses import dataclass

from ai_emp.agent.service import SolverAgent
from ai_emp.solver.examples import load_example
from tests.fakes.fake_provider import ScriptedProvider


@dataclass(slots=True)
class SkillAwareProvider(ScriptedProvider):
    tool_prompt: str | None = None
    review_prompt: str | None = None
    report_prompt: str | None = None

    def call_with_tools(
        self,
        *,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]],
        tool_choice: str | dict[str, object] = "auto",
    ):
        user_content = str(messages[-1]["content"])
        if "Node policy:" in user_content and "Skill guidance:" in user_content:
            self.tool_prompt = user_content
        return ScriptedProvider.call_with_tools(
            self,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
        )

    def parse_structured_json(
        self,
        *,
        messages: list[dict[str, object]],
        schema_name: str,
        schema: dict[str, object],
    ) -> dict[str, object] | None:
        user_content = str(messages[-1]["content"])
        if schema_name == "report_summary":
            self.report_prompt = user_content
        else:
            self.review_prompt = user_content
        return ScriptedProvider.parse_structured_json(self, messages=messages, schema_name=schema_name, schema=schema)


def test_skill_activation_uses_selected_solving_skill_context() -> None:
    provider = SkillAwareProvider()
    report = SolverAgent(provider=provider).run(load_example("fisher"))

    assert provider.tool_prompt is not None
    assert "Node policy:" in provider.tool_prompt
    assert "Skill guidance:" in provider.tool_prompt
    assert "Active solving skill metadata:" in provider.tool_prompt
    assert "Initial method hypothesis:" in provider.tool_prompt
    assert "Selected method family:" not in provider.tool_prompt
    assert "logistic" in provider.tool_prompt
    assert report.state.active_solving_skill is None
    assert report.state.selected_skill_id == "logistic"
    assert report.state.attempt_history[-1].selected_skill_id == "logistic"
    assert report.state.attempt_state.skill_priority[0] == "logistic"

    assert provider.review_prompt is not None
    assert "Review context:" in provider.review_prompt
    assert "Verification result:" in provider.review_prompt
    assert "Review skill guidance:" not in provider.review_prompt
    assert "Review skill metadata:" not in provider.review_prompt
    assert "Selected method family:" not in provider.review_prompt
    assert "original-PDE verification" in provider.review_prompt or "status=accepted" in provider.review_prompt

    assert provider.report_prompt is not None
    assert "Exact zero-form PDE" in provider.report_prompt
    assert "Derivative(u(x, t), t)" in provider.report_prompt
