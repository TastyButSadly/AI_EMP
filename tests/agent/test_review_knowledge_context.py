from __future__ import annotations

from dataclasses import dataclass

from ai_emp.agent.service import SolverAgent
from ai_emp.solver.examples import load_example
from tests.fakes.fake_provider import ScriptedProvider


@dataclass(slots=True)
class ReviewAwareProvider(ScriptedProvider):
    review_prompt: str | None = None

    def parse_json(self, *, messages: list[dict[str, object]]) -> dict[str, object] | None:
        user_content = str(messages[-1]["content"])
        if "accepted (bool)" in user_content and "Verification result:" in user_content:
            self.review_prompt = user_content
            if "original_pde_verification" not in user_content:
                raise AssertionError("Review prompt did not include the typed review rule context.")
            return {
                "accepted": True,
                "critique": "original_pde_verification remains the acceptance gate for the final branch.",
                "issues": [],
                "next_step_hints": [],
            }
        return ScriptedProvider.parse_json(self, messages=messages)


def test_review_prompt_includes_typed_review_rules() -> None:
    provider = ReviewAwareProvider()
    report = SolverAgent(provider=provider).run(load_example("fisher"))

    assert provider.review_prompt is not None
    assert "Review constraints" in provider.review_prompt
    assert "original_pde_verification" in provider.review_prompt
    assert report.state.reviews
    assert "acceptance gate" in report.state.reviews[-1].critique
