from __future__ import annotations

import httpx

from ai_emp.infra.llm.openai_provider import OpenAIProvider
from ai_emp.infra.settings import Settings


class StubProvider(OpenAIProvider):
    def __init__(self, content: str) -> None:
        super().__init__(Settings(llm_api_key="test", llm_model="test-model", llm_base_url="https://example.invalid"))
        self._content = content

    def complete_text(self, *, messages: list[dict[str, object]]) -> str | None:
        del messages
        return self._content


def test_parse_json_accepts_fenced_json() -> None:
    provider = StubProvider(
        """```json
{"accepted": true, "critique": "ok", "issues": [], "next_step_hints": []}
```"""
    )

    payload = provider.parse_json(messages=[{"role": "user", "content": "test"}])

    assert payload == {
        "accepted": True,
        "critique": "ok",
        "issues": [],
        "next_step_hints": [],
    }


def test_parse_json_accepts_python_like_dict() -> None:
    provider = StubProvider(
        "{'accepted': True, 'critique': 'ok', 'issues': [], 'next_step_hints': ['retry']}"
    )

    payload = provider.parse_json(messages=[{"role": "user", "content": "test"}])

    assert payload == {
        "accepted": True,
        "critique": "ok",
        "issues": [],
        "next_step_hints": ["retry"],
    }


def test_parse_json_ignores_think_block_and_extracts_embedded_json() -> None:
    provider = StubProvider(
        """<think>Reason through the verification evidence first.</think>

```json
{"accepted": true, "critique": "verified family exists", "issues": [], "next_step_hints": []}
```"""
    )

    payload = provider.parse_json(messages=[{"role": "user", "content": "test"}])

    assert payload == {
        "accepted": True,
        "critique": "verified family exists",
        "issues": [],
        "next_step_hints": [],
    }


class StructuredStubProvider(OpenAIProvider):
    def __init__(self, *, responses: list[object], model: str = "test-model") -> None:
        super().__init__(Settings(llm_api_key="test", llm_model=model, llm_base_url="https://example.invalid"))
        self._responses = list(responses)
        self.response_formats: list[dict[str, object] | None] = []
        self.tools_payloads: list[list[dict[str, object]] | None] = []

    def _chat(self, payload: dict[str, object], *, return_raw: bool = False):  # type: ignore[override]
        del return_raw
        self.response_formats.append(payload.get("response_format"))
        self.tools_payloads.append(payload.get("tools"))
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def complete_text(self, *, messages: list[dict[str, object]]) -> str | None:
        del messages
        return '{"accepted": true, "critique": "legacy", "issues": [], "next_step_hints": []}'


def test_parse_structured_json_uses_json_schema_response_format() -> None:
    provider = StructuredStubProvider(
        responses=[
            {
                "choices": [
                    {
                        "message": {
                            "content": '{"accepted": true, "critique": "ok", "issues": [], "next_step_hints": []}'
                        }
                    }
                ]
            }
        ]
    )

    payload = provider.parse_structured_json(
        messages=[{"role": "user", "content": "test"}],
        schema_name="review_feedback",
        schema={
            "type": "object",
            "properties": {
                "accepted": {"type": "boolean"},
                "critique": {"type": "string"},
                "issues": {"type": "array", "items": {"type": "string"}},
                "next_step_hints": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["accepted", "critique", "issues", "next_step_hints"],
            "additionalProperties": False,
        },
    )

    assert payload == {
        "accepted": True,
        "critique": "ok",
        "issues": [],
        "next_step_hints": [],
    }
    assert provider.response_formats[0] == {
        "type": "json_schema",
        "json_schema": {
            "name": "review_feedback",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "accepted": {"type": "boolean"},
                    "critique": {"type": "string"},
                    "issues": {"type": "array", "items": {"type": "string"}},
                    "next_step_hints": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["accepted", "critique", "issues", "next_step_hints"],
                "additionalProperties": False,
            },
        },
    }


def test_parse_structured_json_skips_native_response_format_for_minimax_reasoning_models() -> None:
    provider = StructuredStubProvider(
        responses=[
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                "<think>Review the evidence briefly.</think>"
                                '{"accepted": true, "critique": "ok", "issues": [], "next_step_hints": []}'
                            )
                        }
                    }
                ]
            }
        ],
        model="MiniMaxAI/MiniMax-M2.5",
    )

    payload = provider.parse_structured_json(
        messages=[{"role": "user", "content": "test"}],
        schema_name="review_feedback",
        schema={
            "type": "object",
            "properties": {
                "accepted": {"type": "boolean"},
                "critique": {"type": "string"},
                "issues": {"type": "array", "items": {"type": "string"}},
                "next_step_hints": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["accepted", "critique", "issues", "next_step_hints"],
            "additionalProperties": False,
        },
    )

    assert payload == {
        "accepted": True,
        "critique": "ok",
        "issues": [],
        "next_step_hints": [],
    }
    assert provider.response_formats == [None]


def test_parse_structured_json_falls_back_to_json_mode_on_client_error() -> None:
    request = httpx.Request("POST", "https://example.invalid/chat/completions")
    response = httpx.Response(400, request=request)
    provider = StructuredStubProvider(
        responses=[
            httpx.HTTPStatusError("unsupported", request=request, response=response),
            {
                "choices": [
                    {
                        "message": {
                            "content": '{"accepted": true, "critique": "fallback", "issues": [], "next_step_hints": []}'
                        }
                    }
                ]
            },
        ]
    )

    payload = provider.parse_structured_json(
        messages=[{"role": "user", "content": "test"}],
        schema_name="review_feedback",
        schema={
            "type": "object",
            "properties": {
                "accepted": {"type": "boolean"},
                "critique": {"type": "string"},
                "issues": {"type": "array", "items": {"type": "string"}},
                "next_step_hints": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["accepted", "critique", "issues", "next_step_hints"],
            "additionalProperties": False,
        },
    )

    assert payload == {
        "accepted": True,
        "critique": "fallback",
        "issues": [],
        "next_step_hints": [],
    }
    assert provider.response_formats[0] == {
        "type": "json_schema",
        "json_schema": {
            "name": "review_feedback",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "accepted": {"type": "boolean"},
                    "critique": {"type": "string"},
                    "issues": {"type": "array", "items": {"type": "string"}},
                    "next_step_hints": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["accepted", "critique", "issues", "next_step_hints"],
                "additionalProperties": False,
            },
        },
    }
    assert provider.response_formats[1] == {"type": "json_object"}


def test_parse_structured_json_retries_when_structured_payload_fails_schema_validation() -> None:
    provider = StructuredStubProvider(
        responses=[
            {
                "choices": [
                    {
                        "message": {
                            "content": '{"accepted": "yes", "critique": "ok", "issues": [], "next_step_hints": []}'
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "content": '{"accepted": true, "critique": "fallback", "issues": [], "next_step_hints": []}'
                        }
                    }
                ]
            },
        ]
    )

    payload = provider.parse_structured_json(
        messages=[{"role": "user", "content": "test"}],
        schema_name="review_feedback",
        schema={
            "type": "object",
            "properties": {
                "accepted": {"type": "boolean"},
                "critique": {"type": "string"},
                "issues": {"type": "array", "items": {"type": "string"}},
                "next_step_hints": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["accepted", "critique", "issues", "next_step_hints"],
            "additionalProperties": False,
        },
    )

    assert payload == {
        "accepted": True,
        "critique": "fallback",
        "issues": [],
        "next_step_hints": [],
    }
    assert provider.response_formats[0] == {
        "type": "json_schema",
        "json_schema": {
            "name": "review_feedback",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "accepted": {"type": "boolean"},
                    "critique": {"type": "string"},
                    "issues": {"type": "array", "items": {"type": "string"}},
                    "next_step_hints": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["accepted", "critique", "issues", "next_step_hints"],
                "additionalProperties": False,
            },
        },
    }
    assert provider.response_formats[1] == {"type": "json_object"}


def test_call_with_tools_falls_back_when_strict_tools_are_rejected() -> None:
    request = httpx.Request("POST", "https://example.invalid/chat/completions")
    response = httpx.Response(400, request=request)
    provider = StructuredStubProvider(
        responses=[
            httpx.HTTPStatusError("unsupported strict tools", request=request, response=response),
            {
                "choices": [
                    {
                        "message": {
                            "content": "ok",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "function": {
                                        "name": "finish",
                                        "arguments": '{"summary": "done"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        ]
    )

    payload = provider.call_with_tools(
        messages=[{"role": "user", "content": "test"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "finish",
                    "description": "finish",
                    "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
                    "strict": True,
                },
            }
        ],
    )

    assert payload is not None
    assert payload.tool_calls[0].name == "finish"
    assert provider.response_formats == [None, None]
    assert provider.tools_payloads[0][0]["function"]["strict"] is True
    assert "strict" not in provider.tools_payloads[1][0]["function"]
