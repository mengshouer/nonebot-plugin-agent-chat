from __future__ import annotations

from typing import Any

from nonebot import logger
from openai import AsyncOpenAI

from ..errors import ProviderError
from ..models import (
    AgentMessage,
    MessageRole,
    ModelTurn,
    ReasoningEffort,
    ToolCall,
    Usage,
)
from ..tools import ToolSpec
from .base import ProtocolAdapter, classify_provider_exception, model_stream, read_value

# Reasoning travels in one of these delta fields depending on the provider:
# DashScope/DeepSeek use reasoning_content, OpenRouter uses reasoning, and a few
# servers use reasoning_text. The first non-empty field wins for each delta
# because some gateways repeat the same text in more than one field.
REASONING_FIELDS = ("reasoning_content", "reasoning", "reasoning_text")
_KNOWN_DELTA_FIELDS = frozenset(
    {
        "role",
        "content",
        "tool_calls",
        "function_call",
        "refusal",
        "audio",
        "annotations",
        "reasoning_details",
        *REASONING_FIELDS,
    }
)
_DETAIL_TYPES = frozenset(
    {"reasoning.summary", "reasoning.encrypted", "reasoning.text"}
)


def _delta_field_names(delta: Any) -> set[str]:
    if isinstance(delta, dict):
        return {str(key) for key in delta}
    fields = getattr(delta, "model_fields_set", None)
    return {str(name) for name in fields} if fields is not None else set()


def _reasoning_detail(raw: Any) -> dict[str, Any] | None:
    """Validate one OpenRouter-style reasoning detail, mirroring pi's rules."""

    if not isinstance(raw, dict):
        return None
    kind = raw.get("type")
    # A JSON detail may carry a list/dict here; membership would raise TypeError
    # and abort the whole turn instead of ignoring one malformed entry.
    if not isinstance(kind, str) or kind not in _DETAIL_TYPES:
        return None
    for key in ("id", "format"):
        if raw.get(key) is not None and not isinstance(raw[key], str):
            return None
    index = raw.get("index")
    if index is not None and (isinstance(index, bool) or not isinstance(index, int)):
        return None
    if kind == "reasoning.summary" and not isinstance(raw.get("summary"), str):
        return None
    if kind == "reasoning.encrypted" and not isinstance(raw.get("data"), str):
        return None
    if kind == "reasoning.text":
        if not isinstance(raw.get("text"), str):
            return None
        if raw.get("signature") is not None and not isinstance(raw["signature"], str):
            return None
    return dict(raw)


def _fill_missing_detail_fields(target: dict[str, Any], source: dict[str, Any]) -> None:
    for key in ("id", "format", "index"):
        if target.get(key) is None and source.get(key) is not None:
            target[key] = source[key]


def append_reasoning_detail(details: list[dict[str, Any]], raw: Any) -> bool:
    """Merge chunks only when their detail identity remains compatible."""

    detail = _reasoning_detail(raw)
    if detail is None:
        return False
    last = details[-1] if details else None
    kind = str(detail["type"])
    same_detail = last is not None and all(
        last.get(field) is None
        or detail.get(field) is None
        or last[field] == detail[field]
        for field in ("id", "format", "index")
    )
    if (
        same_detail
        and last is not None
        and last.get("type") == kind == "reasoning.text"
    ):
        last["text"] = str(last.get("text") or "") + str(detail["text"])
        if not last.get("signature") and detail.get("signature"):
            last["signature"] = detail["signature"]
        _fill_missing_detail_fields(last, detail)
        return True
    if (
        same_detail
        and last is not None
        and last.get("type") == kind == "reasoning.summary"
    ):
        last["summary"] = str(last.get("summary") or "") + str(detail["summary"])
        _fill_missing_detail_fields(last, detail)
        return True
    details.append(detail)
    return True


class ReasoningStream:
    """Collect hidden reasoning so it can be replayed, never displayed.

    Uses pi's strategy: the first non-empty field of each delta is the one that
    counts, and the field name becomes the replay signature; structured
    ``reasoning_details`` take precedence over a plain reasoning field.
    """

    def __init__(self) -> None:
        self.field: str | None = None
        self.parts: list[str] = []
        self.details: list[dict[str, Any]] = []

    def feed(self, delta: Any) -> bool:
        """Return True when this delta carried real reasoning."""

        produced = False
        for field in REASONING_FIELDS:
            value = read_value(delta, field)
            if isinstance(value, str) and value:
                if self.field is None:
                    self.field = field
                self.parts.append(value)
                produced = True
                break
        details = read_value(delta, "reasoning_details")
        if isinstance(details, list):
            for raw in details:
                if append_reasoning_detail(self.details, raw):
                    produced = True
        if self.details:
            # Structured details win on replay, so drop the plain copy instead
            # of buffering reasoning twice.
            self.parts.clear()
        return produced

    def native_items(self) -> list[dict[str, Any]]:
        if self.details:
            return [{"reasoning_details": self.details}]
        if self.field is not None and self.parts:
            return [{self.field: "".join(self.parts)}]
        return []


class ThinkTagFilter:
    def __init__(self) -> None:
        self.inside = False
        self.pending = ""

    @staticmethod
    def _partial_suffix_length(value: str, marker: str) -> int:
        maximum = min(len(value), len(marker) - 1)
        for size in range(maximum, 0, -1):
            if value.endswith(marker[:size]):
                return size
        return 0

    def feed(self, value: str) -> str:
        self.pending += value
        visible: list[str] = []
        while self.pending:
            marker = "</think>" if self.inside else "<think>"
            index = self.pending.find(marker)
            if index >= 0:
                if not self.inside:
                    visible.append(self.pending[:index])
                self.pending = self.pending[index + len(marker) :]
                self.inside = not self.inside
                continue
            keep = self._partial_suffix_length(self.pending, marker)
            safe = self.pending[:-keep] if keep else self.pending
            if not self.inside:
                visible.append(safe)
            self.pending = self.pending[-keep:] if keep else ""
            break
        return "".join(visible)

    def finish(self) -> str:
        value = self.pending if not self.inside else ""
        self.pending = ""
        return value


class OpenAIChatAdapter(ProtocolAdapter):
    def __init__(self, profile: Any, api_key: str) -> None:
        super().__init__(profile, api_key)
        kwargs: dict[str, Any] = {"api_key": api_key, "max_retries": 0}
        if profile.base_url:
            kwargs["base_url"] = profile.base_url
        self.client = AsyncOpenAI(**kwargs)

    @staticmethod
    def _messages(
        messages: list[AgentMessage], system_prompt: str
    ) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        if system_prompt:
            output.append({"role": "system", "content": system_prompt})

        for message in messages:
            if message.role is MessageRole.USER:
                if message.images:
                    content: list[dict[str, Any]] = []
                    if message.text:
                        content.append({"type": "text", "text": message.text})
                    for image in message.images:
                        content.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": image.data_url()},
                            }
                        )
                    output.append({"role": "user", "content": content})
                else:
                    output.append({"role": "user", "content": message.text})
            elif message.role is MessageRole.ASSISTANT:
                if not message.text and not message.tool_calls:
                    # Reasoning-only turns have no replayable content and some
                    # providers reject an assistant message without content or
                    # tool calls, so drop them (pi does the same).
                    continue
                item: dict[str, Any] = {
                    "role": "assistant",
                    "content": message.text or None,
                }
                for native in message.native_items:
                    details = native.get("reasoning_details")
                    if isinstance(details, list) and details:
                        item["reasoning_details"] = details
                        break
                    replay_field = next(
                        (
                            field
                            for field in REASONING_FIELDS
                            if isinstance(native.get(field), str) and native[field]
                        ),
                        None,
                    )
                    if replay_field is not None:
                        item[replay_field] = native[replay_field]
                        break
                if message.tool_calls:
                    item["tool_calls"] = [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": call.arguments,
                            },
                        }
                        for call in message.tool_calls
                    ]
                output.append(item)
            elif message.role is MessageRole.TOOL:
                output.append(
                    {
                        "role": "tool",
                        "tool_call_id": message.tool_call_id,
                        "content": message.text,
                    }
                )
        return output

    @staticmethod
    def _tool_definitions(tools: list[ToolSpec]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters_schema(),
                },
            }
            for tool in tools
        ]

    def _reasoning_effort(self) -> str | None:
        effort = self.profile.reasoning_effort
        if effort == ReasoningEffort.PROVIDER_DEFAULT:
            return None
        if effort == ReasoningEffort.OFF:
            return "none" if self.profile.capabilities.reasoning else None
        return effort.value

    @model_stream
    async def stream_turn(
        self,
        messages: list[AgentMessage],
        tools: list[ToolSpec],
        system_prompt: str,
    ) -> ModelTurn:
        request: dict[str, Any] = {
            "model": self.profile.model,
            "messages": self._messages(messages, system_prompt),
            "stream": True,
            (
                "max_completion_tokens"
                if self.profile.capabilities.reasoning
                else "max_tokens"
            ): self.profile.max_output_tokens,
            "extra_headers": self.profile.extra_headers or None,
            "extra_query": self.profile.extra_query or None,
            "extra_body": self.profile.extra_body or None,
            "timeout": self.profile.request_timeout_seconds,
        }
        if not self.profile.base_url or "api.openai.com" in self.profile.base_url:
            request["stream_options"] = {"include_usage": True}
        if self.profile.temperature is not None:
            request["temperature"] = self.profile.temperature
        effort = self._reasoning_effort()
        if effort is not None:
            request["reasoning_effort"] = effort
        if tools:
            request["tools"] = self._tool_definitions(tools)
            request["tool_choice"] = "auto"
            request["parallel_tool_calls"] = False

        text_parts: list[str] = []
        reasoning = ReasoningStream()
        seen_delta_fields: set[str] = set()
        calls: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        usage = Usage()
        think_filter = ThinkTagFilter()
        stream: Any = None
        try:
            stream = await self.client.chat.completions.create(**request)
            async for chunk in stream:
                chunk_usage = read_value(chunk, "usage")
                if chunk_usage is not None:
                    completion_details = read_value(
                        chunk_usage, "completion_tokens_details"
                    )
                    usage = Usage(
                        input_tokens=int(
                            read_value(chunk_usage, "prompt_tokens", 0) or 0
                        ),
                        output_tokens=int(
                            read_value(chunk_usage, "completion_tokens", 0) or 0
                        ),
                        total_tokens=int(
                            read_value(chunk_usage, "total_tokens", 0) or 0
                        ),
                        reasoning_tokens=int(
                            read_value(completion_details, "reasoning_tokens", 0) or 0
                        ),
                    )
                    self.partial_turn.usage = usage

                choices = read_value(chunk, "choices", []) or []
                if not choices:
                    continue
                choice = choices[0]
                finish_reason = read_value(choice, "finish_reason") or finish_reason
                delta = read_value(choice, "delta")
                unknown = _delta_field_names(delta) - _KNOWN_DELTA_FIELDS
                fresh = unknown - seen_delta_fields
                if fresh:
                    # Field names only: if a gateway leaks thinking into an
                    # unexpected place, this is how the operator finds it.
                    logger.debug(
                        "Unknown chat delta fields: {}", ", ".join(sorted(fresh))
                    )
                    seen_delta_fields |= fresh
                if reasoning.feed(delta):
                    self.progress.advance()
                content = read_value(delta, "content")
                if isinstance(content, str) and content:
                    self.progress.advance()
                    visible = think_filter.feed(content)
                    if visible:
                        text_parts.append(visible)
                        self.partial_turn.text = "".join(text_parts)

                for call_delta in read_value(delta, "tool_calls", []) or []:
                    index = int(read_value(call_delta, "index", 0) or 0)
                    current = calls.setdefault(
                        index, {"id": "", "name": "", "arguments": ""}
                    )
                    call_id = read_value(call_delta, "id")
                    if call_id:
                        current["id"] = str(call_id)
                    function = read_value(call_delta, "function")
                    name = read_value(function, "name")
                    arguments = read_value(function, "arguments")
                    if name:
                        self.progress.advance()
                        current["name"] += str(name)
                    if arguments:
                        self.progress.advance()
                        current["arguments"] += str(arguments)
        except ProviderError:
            raise
        except Exception as exc:
            raise classify_provider_exception(
                exc, emitted_text=bool(text_parts)
            ) from exc
        finally:
            if stream is not None:
                close = getattr(stream, "close", None)
                if close is not None:
                    await close()

        tail = think_filter.finish()
        if tail:
            text_parts.append(tail)

        tool_calls = [
            ToolCall(
                id=value["id"] or f"call_{index}",
                name=value["name"],
                arguments=value["arguments"] or "{}",
            )
            for index, value in sorted(calls.items())
            if value["name"]
        ]

        native_items = reasoning.native_items()
        return ModelTurn(
            text="".join(text_parts),
            tool_calls=tool_calls,
            native_items=native_items,
            usage=usage,
            finish_reason=finish_reason,
        )

    async def close(self) -> None:
        await self.client.close()
