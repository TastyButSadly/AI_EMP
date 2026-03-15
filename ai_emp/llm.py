from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from typing import Any

import httpx

from ai_emp.settings import Settings

logger = logging.getLogger(__name__)


@dataclass(slots=True, frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True, frozen=True)
class ToolMessage:
    content: str | None
    tool_calls: tuple[ToolCall, ...]


class OpenAIProvider:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._base_url = settings.llm_base_url.rstrip("/")

    @property
    def enabled(self) -> bool:
        return bool(self.settings.llm_api_key and self.settings.llm_model and self.settings.llm_base_url)

    def complete_text(self, *, messages: list[dict[str, Any]]) -> str | None:
        if not self.enabled:
            return None
        payload = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": 0,
        }
        attempts = self.settings.llm_max_retries + 1
        for attempt in range(attempts):
            try:
                return self._chat(payload)
            except httpx.HTTPError as error:
                logger.warning("Text completion attempt %s failed: %s", attempt + 1, error)
        return None

    def parse_json(self, *, messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        content = self.complete_text(messages=messages)
        if not content:
            return None
        stripped = content.strip()
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            start = stripped.find("{")
            end = stripped.rfind("}")
            if start == -1 or end == -1 or end <= start:
                return None
            try:
                return json.loads(stripped[start : end + 1])
            except json.JSONDecodeError:
                return None

    def call_with_tools(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: str | dict[str, Any] = "auto",
    ) -> ToolMessage | None:
        if not self.enabled:
            return None

        payload = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": 0,
            "tools": tools,
            "tool_choice": tool_choice,
        }
        attempts = self.settings.llm_max_retries + 1
        for attempt in range(attempts):
            try:
                response_payload = self._chat(payload, return_raw=True)
                return self._parse_tool_message(response_payload)
            except httpx.HTTPError as error:
                logger.warning("Tool call attempt %s failed: %s", attempt + 1, error)
        return None

    def _chat(self, payload: dict[str, Any], *, return_raw: bool = False) -> Any:
        headers = {
            "Authorization": f"Bearer {self.settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.settings.llm_timeout_s) as client:
            response = client.post(f"{self._base_url}/chat/completions", headers=headers, json=payload)
            response.raise_for_status()
            response_payload = response.json()
        if return_raw:
            return response_payload
        choice = response_payload["choices"][0]["message"]
        content = choice.get("content")
        if isinstance(content, list):
            rendered = []
            for item in content:
                if item.get("type") == "text" and item.get("text"):
                    rendered.append(item["text"])
            return "\n".join(rendered)
        return content or ""

    @staticmethod
    def _parse_tool_message(payload: dict[str, Any]) -> ToolMessage:
        choice = payload["choices"][0]["message"]
        content = choice.get("content")
        if isinstance(content, list):
            rendered = []
            for item in content:
                if item.get("type") == "text" and item.get("text"):
                    rendered.append(item["text"])
            content = "\n".join(rendered) or None

        tool_calls: list[ToolCall] = []
        for tool_call in choice.get("tool_calls", []) or []:
            function_payload = tool_call.get("function", {})
            arguments = function_payload.get("arguments") or "{}"
            try:
                parsed_arguments = json.loads(arguments)
            except json.JSONDecodeError:
                parsed_arguments = {}
            tool_calls.append(
                ToolCall(
                    call_id=str(tool_call.get("id") or ""),
                    name=str(function_payload.get("name") or ""),
                    arguments=parsed_arguments,
                )
            )
        return ToolMessage(content=content, tool_calls=tuple(tool_calls))
