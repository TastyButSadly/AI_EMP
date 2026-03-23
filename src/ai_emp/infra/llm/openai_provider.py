from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import logging
import re
from typing import Any

import httpx

from ai_emp.infra.settings import Settings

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
        logger.info(
            "Requesting text completion from model=%s message_count=%s",
            self.settings.llm_model,
            len(messages),
        )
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
            logger.warning("JSON parse requested but the model returned empty content.")
            return None
        parsed = self._parse_json_like_object(content)
        if parsed is None:
            logger.warning(
                "JSON parse failed for model=%s; response preview=%r",
                self.settings.llm_model,
                content.strip()[:600],
            )
        return parsed

    def parse_structured_json(
        self,
        *,
        messages: list[dict[str, Any]],
        schema_name: str,
        schema: dict[str, Any],
    ) -> dict[str, Any] | None:
        if not self.enabled:
            return None

        if not self._supports_native_response_format():
            logger.info(
                "Skipping native structured output for model=%s; falling back to prompt-only JSON guidance.",
                self.settings.llm_model,
            )
            prompt_only_payload = self._request_prompt_only_json_payload(
                messages=messages,
                schema_name=schema_name,
                schema=schema,
            )
            if prompt_only_payload is not None:
                return prompt_only_payload

            logger.info("Falling back to best-effort JSON parsing after prompt-only JSON attempts failed.")
            return self.parse_json(messages=self._json_contract_messages(messages=messages, schema=schema))

        structured_payload = self._request_json_payload(
            messages=messages,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            },
            mode_label="structured-output",
            schema=schema,
        )
        if structured_payload is not None:
            return structured_payload

        json_mode_payload = self._request_json_payload(
            messages=messages,
            response_format={"type": "json_object"},
            mode_label="json-mode fallback",
            schema=schema,
        )
        if json_mode_payload is not None:
            return json_mode_payload

        prompt_only_payload = self._request_prompt_only_json_payload(
            messages=messages,
            schema_name=schema_name,
            schema=schema,
        )
        if prompt_only_payload is not None:
            return prompt_only_payload

        logger.info("Falling back to best-effort JSON parsing after structured-output attempts failed.")
        return self.parse_json(messages=self._json_contract_messages(messages=messages, schema=schema))

    def call_with_tools(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: str | dict[str, Any] = "auto",
    ) -> ToolMessage | None:
        if not self.enabled:
            return None

        logger.info(
            "Requesting tool call from model=%s message_count=%s tool_count=%s",
            self.settings.llm_model,
            len(messages),
            len(tools),
        )
        payload = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": 0,
            "tools": tools,
            "tool_choice": tool_choice,
        }
        attempts = self.settings.llm_max_retries + 1
        relaxed_tools_attempted = False
        for attempt in range(attempts):
            try:
                response_payload = self._chat(payload, return_raw=True)
                return self._parse_tool_message(response_payload)
            except httpx.HTTPStatusError as error:
                logger.warning("Tool call attempt %s failed: %s", attempt + 1, error)
                if (
                    error.response is not None
                    and 400 <= error.response.status_code < 500
                    and not relaxed_tools_attempted
                    and self._tools_include_strict(payload["tools"])
                ):
                    logger.info("Retrying tool call without strict function schemas for provider compatibility.")
                    payload["tools"] = self._strip_tool_strict(payload["tools"])
                    relaxed_tools_attempted = True
                    continue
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
        return self._message_text(response_payload["choices"][0]["message"])

    def _request_json_payload(
        self,
        *,
        messages: list[dict[str, Any]],
        response_format: dict[str, Any] | None,
        mode_label: str,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        logger.info(
            "Requesting %s from model=%s message_count=%s",
            mode_label,
            self.settings.llm_model,
            len(messages),
        )
        payload = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": 0,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        attempts = self.settings.llm_max_retries + 1
        for attempt in range(attempts):
            try:
                response_payload = self._chat(payload, return_raw=True)
            except httpx.HTTPStatusError as error:
                logger.warning("%s attempt %s failed: %s", mode_label, attempt + 1, error)
                if error.response is not None and 400 <= error.response.status_code < 500:
                    break
                continue
            except httpx.HTTPError as error:
                logger.warning("%s attempt %s failed: %s", mode_label, attempt + 1, error)
                continue

            message = response_payload["choices"][0]["message"]
            refusal = message.get("refusal")
            if refusal:
                logger.warning("%s returned refusal: %s", mode_label, refusal)
                return None

            content = self._message_text(message)
            if not content:
                logger.warning("%s returned empty content.", mode_label)
                return None

            parsed = self._parse_json_like_object(content)
            if parsed is not None:
                if schema is not None:
                    validation_error = self._schema_validation_error(parsed, schema)
                    if validation_error is not None:
                        logger.warning("%s returned JSON that failed schema validation: %s", mode_label, validation_error)
                        return None
                return parsed

            logger.warning("%s returned non-JSON content; preview=%r", mode_label, content.strip()[:600])
            return None
        return None

    def _request_prompt_only_json_payload(
        self,
        *,
        messages: list[dict[str, Any]],
        schema_name: str,
        schema: dict[str, Any],
    ) -> dict[str, Any] | None:
        del schema_name
        return self._request_json_payload(
            messages=self._json_contract_messages(messages=messages, schema=schema),
            response_format=None,
            mode_label="prompt-only JSON",
            schema=schema,
        )

    @staticmethod
    def _parse_json_like_object(content: str) -> dict[str, Any] | None:
        stripped = content.strip()
        without_think = re.sub(r"<think>.*?</think>\s*", "", stripped, flags=re.IGNORECASE | re.DOTALL).strip()
        candidates: list[str] = [stripped]
        if without_think and without_think != stripped:
            candidates.append(without_think)

        for source in tuple(candidates):
            for block in re.findall(r"```(?:json)?\s*(.*?)```", source, flags=re.IGNORECASE | re.DOTALL):
                cleaned_block = block.strip()
                if cleaned_block:
                    candidates.append(cleaned_block)
            start = source.find("{")
            end = source.rfind("}")
            if start != -1 and end != -1 and end > start:
                candidates.append(source[start : end + 1])

        seen: set[str] = set()
        for candidate in candidates:
            normalized = candidate.strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            try:
                parsed_json = json.loads(normalized)
            except json.JSONDecodeError:
                pass
            else:
                if isinstance(parsed_json, dict):
                    return parsed_json
            try:
                parsed_python = ast.literal_eval(normalized)
            except (SyntaxError, ValueError):
                continue
            if isinstance(parsed_python, dict):
                return parsed_python
        return None

    @staticmethod
    def _message_text(message: dict[str, Any]) -> str:
        content = message.get("content")
        if isinstance(content, list):
            rendered = []
            for item in content:
                if item.get("type") == "text" and item.get("text"):
                    rendered.append(item["text"])
            return "\n".join(rendered)
        return content or ""

    @staticmethod
    def _tools_include_strict(tools: list[dict[str, Any]]) -> bool:
        for item in tools:
            function_payload = item.get("function")
            if isinstance(function_payload, dict) and function_payload.get("strict") is True:
                return True
        return False

    @staticmethod
    def _strip_tool_strict(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        stripped_tools: list[dict[str, Any]] = []
        for item in tools:
            cloned_item = dict(item)
            function_payload = cloned_item.get("function")
            if isinstance(function_payload, dict):
                cloned_function = dict(function_payload)
                cloned_function.pop("strict", None)
                cloned_item["function"] = cloned_function
            stripped_tools.append(cloned_item)
        return stripped_tools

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

    def _supports_native_response_format(self) -> bool:
        model_name = self.settings.llm_model.lower()
        if "minimax" not in model_name:
            return True
        return "text-01" in model_name

    @classmethod
    def _json_contract_messages(
        cls,
        *,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
    ) -> list[dict[str, Any]]:
        contract = cls._render_schema_contract(schema)
        guidance = (
            "Return exactly one valid JSON object and nothing else. "
            "No markdown, no prose, no code fences. "
            "Keep string fields concise and keep arrays short. "
            "Match the required keys and value types exactly.\n"
            f"Output contract:\n{contract}"
        )
        return [{"role": "system", "content": guidance}, *messages]

    @classmethod
    def _render_schema_contract(cls, schema: dict[str, Any]) -> str:
        if schema.get("type") != "object":
            return json.dumps(schema, ensure_ascii=False, sort_keys=True)

        properties = schema.get("properties", {})
        required = set(schema.get("required", ()))
        lines: list[str] = []
        for key, value in properties.items():
            marker = "required" if key in required else "optional"
            lines.append(f'- "{key}": {cls._describe_schema_type(value)} ({marker})')
        if schema.get("additionalProperties") is False:
            lines.append("- no additional keys")
        return "\n".join(lines)

    @classmethod
    def _describe_schema_type(cls, schema: dict[str, Any]) -> str:
        schema_type = schema.get("type")
        if isinstance(schema_type, list):
            return " or ".join(str(item) for item in schema_type)
        if schema_type == "array":
            item_schema = schema.get("items", {})
            return f"array[{cls._describe_schema_type(item_schema)}]"
        if schema_type == "object":
            return "object"
        return str(schema_type or "value")

    @classmethod
    def _schema_validation_error(
        cls,
        payload: Any,
        schema: dict[str, Any],
        *,
        path: str = "$",
    ) -> str | None:
        expected_type = schema.get("type")
        if isinstance(expected_type, list):
            errors = [
                cls._schema_validation_error(payload, {**schema, "type": option}, path=path)
                for option in expected_type
            ]
            if any(error is None for error in errors):
                return None
            expected = ", ".join(str(option) for option in expected_type)
            return f"{path} expected one of ({expected})"

        if expected_type == "object":
            if not isinstance(payload, dict):
                return f"{path} expected object"
            properties = schema.get("properties", {})
            required = schema.get("required", ())
            for key in required:
                if key not in payload:
                    return f"{path}.{key} is required"
            if schema.get("additionalProperties") is False:
                unexpected = sorted(key for key in payload if key not in properties)
                if unexpected:
                    return f"{path} has unexpected keys: {', '.join(unexpected)}"
            for key, value in payload.items():
                property_schema = properties.get(key)
                if property_schema is None:
                    continue
                nested_error = cls._schema_validation_error(value, property_schema, path=f"{path}.{key}")
                if nested_error is not None:
                    return nested_error
            return None

        if expected_type == "array":
            if not isinstance(payload, list):
                return f"{path} expected array"
            item_schema = schema.get("items")
            if not isinstance(item_schema, dict):
                return None
            for index, item in enumerate(payload):
                nested_error = cls._schema_validation_error(item, item_schema, path=f"{path}[{index}]")
                if nested_error is not None:
                    return nested_error
            return None

        if expected_type == "string":
            if not isinstance(payload, str):
                return f"{path} expected string"
        elif expected_type == "boolean":
            if not isinstance(payload, bool):
                return f"{path} expected boolean"
        elif expected_type == "integer":
            if not isinstance(payload, int) or isinstance(payload, bool):
                return f"{path} expected integer"
        elif expected_type == "number":
            if not isinstance(payload, (int, float)) or isinstance(payload, bool):
                return f"{path} expected number"
        elif expected_type == "null":
            if payload is not None:
                return f"{path} expected null"

        enum_values = schema.get("enum")
        if isinstance(enum_values, list) and payload not in enum_values:
            return f"{path} expected one of {enum_values}"
        return None
