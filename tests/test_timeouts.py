import asyncio
import json
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel

from nonebot_plugin_agent_chat.adapters.anthropic import AnthropicMessagesAdapter
from nonebot_plugin_agent_chat.adapters.base import ProtocolAdapter
from nonebot_plugin_agent_chat.adapters.openai_chat import OpenAIChatAdapter
from nonebot_plugin_agent_chat.adapters.openai_responses import OpenAIResponsesAdapter
from nonebot_plugin_agent_chat.errors import ProviderTimeoutError
from nonebot_plugin_agent_chat.execution import ModelProgress, run_with_timeout
from nonebot_plugin_agent_chat.models import (
    ModelTurn,
    ProviderProfile,
    Source,
    ToolCall,
    Usage,
)
from nonebot_plugin_agent_chat.runner import AgentRunner, RunnerLimits
from nonebot_plugin_agent_chat.tools import (
    ToolContext,
    ToolRegistry,
    ToolSpec,
)


class DelayedStream:
    def __init__(self, events: list[tuple[float, Any]], *, hang: bool = True):
        self.events = events
        self.hang = hang
        self.closed = False
        self.started = asyncio.Event()

    async def __aiter__(self):
        for delay, event in self.events:
            await asyncio.sleep(delay)
            self.started.set()
            if isinstance(event, BaseException):
                raise event
            yield event
        if self.hang:
            await asyncio.Event().wait()

    async def close(self):
        self.closed = True


class BytesStream(httpx.AsyncByteStream):
    """Raw SSE bytes for a real SDK client over a mock transport."""

    def __init__(
        self, chunks: list[bytes], *, hang: bool = False, delay: float = 0.0
    ) -> None:
        self.chunks = chunks
        self.hang = hang
        self.delay = delay
        self.closed = False
        self.consumed = 0
        self.exited = False

    async def __aiter__(self):
        try:
            for chunk in self.chunks:
                if self.delay:
                    await asyncio.sleep(self.delay)
                self.consumed += 1
                yield chunk
            if self.hang:
                await asyncio.Event().wait()
        finally:
            self.exited = True

    async def aclose(self) -> None:
        self.closed = True


def sse(event: dict[str, Any] | None = None, raw: bytes = b"") -> bytes:
    if event is None:
        return raw
    return (f"event: {event['type']}\ndata: {json.dumps(event)}\n\n").encode()


class TimeoutTests(unittest.IsolatedAsyncioTestCase):
    async def wait_closed(self, stream: Any, *, timeout: float = 2.0) -> bool:
        """SDK closing is scheduled, so poll instead of asserting immediately."""

        deadline = asyncio.get_running_loop().time() + timeout
        while not stream.closed:
            if asyncio.get_running_loop().time() >= deadline:
                return False
            await asyncio.sleep(0.01)
        return True

    async def sdk_adapter(self, seconds: float) -> tuple[Any, dict[str, Any]]:
        """An OpenAI Responses adapter whose transport serves a swappable stream.

        The SDK's first request pays about 0.4s of synchronous setup, which would
        expire a sub-second idle window before the request is even sent (and so
        before any stream exists to close). Warm the client up first.
        """

        holder: dict[str, Any] = {}

        async def handler(request):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=holder["stream"],
            )

        profile = ProviderProfile(
            protocol="openai-responses", model="test", request_timeout_seconds=seconds
        )
        adapter = OpenAIResponsesAdapter(profile, "test")
        await adapter.client.close()
        adapter.client = AsyncOpenAI(
            api_key="test",
            base_url="https://fixture.invalid/v1",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        holder["stream"] = BytesStream(
            [sse({"type": "response.completed", "response": {"output": []}})],
            hang=False,
        )
        warm = await adapter.client.responses.create(
            model="test", input="warm", stream=True
        )
        async for _event in warm:
            pass
        await warm.close()
        return adapter, holder

    async def adapter(self, protocol, stream, *, seconds=0.06):
        profile = ProviderProfile(
            protocol=protocol, model="test", request_timeout_seconds=seconds
        )
        if protocol == "openai-completions":
            adapter = OpenAIChatAdapter(profile, "test")
            create_path = "chat"
        elif protocol == "openai-responses":
            adapter = OpenAIResponsesAdapter(profile, "test")
            create_path = "responses"
        else:
            adapter = AnthropicMessagesAdapter(profile, "test")
            create_path = "messages"
        await adapter.client.close()
        create = AsyncMock(return_value=stream)
        api = SimpleNamespace(create=create)
        adapter.client = cast(
            Any,
            SimpleNamespace(
                **{
                    create_path: SimpleNamespace(completions=api)
                    if create_path == "chat"
                    else api
                },
                close=AsyncMock(),
            ),
        )
        return adapter

    def runner(self, adapter):
        return AgentRunner(
            adapter,
            ToolRegistry(),
            [],
            ToolContext("test", adapter.profile),
            RunnerLimits(),
        )

    async def test_heartbeat_only_times_out_and_closes_stream(self):
        stream = DelayedStream([(0.005, {"type": "ping"})] * 100)
        adapter = await self.adapter("anthropic-messages", stream)
        with self.assertRaises(ProviderTimeoutError) as raised:
            await asyncio.wait_for(adapter.stream_turn([], [], ""), 0.5)
        self.assertEqual(raised.exception.error_type, "request_timeout")
        self.assertFalse(raised.exception.emitted_text)
        self.assertTrue(stream.closed)

    async def test_continuous_reasoning_outlives_idle_budget(self):
        events = [
            (0.02, {"type": "response.reasoning_summary_text.delta", "delta": "hidden"})
        ] * 7
        events += [
            (0, {"type": "response.output_text.delta", "delta": "answer"}),
            (0, {"type": "response.completed", "response": {"output": []}}),
        ]
        stream = DelayedStream(events, hang=False)
        adapter = await self.adapter("openai-responses", stream)
        result = await self.runner(adapter).run([])
        self.assertEqual(result.text, "answer")
        self.assertFalse(result.partial)
        self.assertTrue(stream.closed)

    async def test_repeated_search_status_does_not_keep_request_alive(self):
        event = {"type": "response.web_search_call.searching", "item_id": "s1"}
        stream = DelayedStream([(0.005, event)] * 100)
        adapter = await self.adapter("openai-responses", stream)
        with self.assertRaises(ProviderTimeoutError):
            await asyncio.wait_for(adapter.stream_turn([], [], ""), 0.5)
        self.assertTrue(stream.closed)

    async def test_changing_search_phases_are_real_progress(self):
        events = [
            (0.025, {"type": "response.web_search_call." + status, "item_id": "s1"})
            for status in ("in_progress", "searching", "completed")
        ]
        events += [(0.025, {"type": "response.output_text.delta", "delta": "ok"})]
        stream = DelayedStream(events, hang=False)
        adapter = await self.adapter("openai-responses", stream)
        turn = await adapter.stream_turn([], [], "")
        self.assertEqual(turn.text, "ok")

    async def test_silent_initial_request_is_bounded(self):
        stream = DelayedStream([])
        adapter = await self.adapter("openai-responses", stream)

        async def create(**kwargs):
            await asyncio.Event().wait()

        adapter.client.responses.create = create
        with self.assertRaises(ProviderTimeoutError):
            await asyncio.wait_for(adapter.stream_turn([], [], ""), 0.5)

    async def test_real_sdk_sse_heartbeats_do_not_keep_stream_alive(self):
        stream = BytesStream([b": keepalive\n\n"] * 200, delay=0.005, hang=False)
        adapter, holder = await self.sdk_adapter(0.05)
        holder["stream"] = stream
        try:
            with self.assertRaises(ProviderTimeoutError):
                await asyncio.wait_for(adapter.stream_turn([], [], ""), 5)
            # Reading stopped: keepalives are not progress, so the parser must
            # not keep draining them after the idle window expires.
            consumed = stream.consumed
            self.assertGreater(consumed, 0)
            await asyncio.sleep(0.2)
            self.assertEqual(stream.consumed, consumed)
            self.assertTrue(await self.wait_closed(stream))
        finally:
            await adapter.close()

    async def test_real_sdk_text_then_sse_heartbeats_returns_partial(self):
        stream = BytesStream(
            [sse({"type": "response.output_text.delta", "delta": "half"})]
            + [b": ping\n\n"] * 200,
            delay=0.005,
            hang=False,
        )
        adapter, holder = await self.sdk_adapter(0.05)
        holder["stream"] = stream
        try:
            result = await asyncio.wait_for(self.runner(adapter).run([]), 5)
            self.assertTrue(result.partial)
            self.assertEqual(result.text, "half\n\n[回答因执行超时未完成]")
            self.assertTrue(await self.wait_closed(stream))
        finally:
            await adapter.close()

    async def test_responses_completed_event_ends_the_stream(self):
        """A gateway that keeps the socket open must not turn a done turn slow."""

        stream = DelayedStream(
            [(0, {"type": "response.completed", "response": {"output": []}})]
        )
        adapter = await self.adapter("openai-responses", stream)
        turn = await asyncio.wait_for(adapter.stream_turn([], [], ""), 2)
        self.assertEqual(turn.finish_reason, "completed")
        self.assertTrue(stream.closed)

    async def test_anthropic_message_stop_ends_the_stream(self):
        stream = DelayedStream(
            [
                (
                    0,
                    {
                        "type": "message_start",
                        "message": {"usage": {"input_tokens": 1}},
                    },
                ),
                (
                    0,
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "answer"},
                    },
                ),
                (0, {"type": "message_stop"}),
            ]
        )
        adapter = await self.adapter("anthropic-messages", stream)
        turn = await asyncio.wait_for(adapter.stream_turn([], [], ""), 2)
        self.assertEqual(turn.text, "answer")
        self.assertTrue(stream.closed)

    async def test_stalled_chat_returns_safe_partial_without_thinking(self):
        stream = DelayedStream(
            [
                (0, {"choices": [{"delta": {"reasoning_content": "private"}}]}),
                (
                    0,
                    {"choices": [{"delta": {"content": "<think>secret</think>hello"}}]},
                ),
            ]
        )
        adapter = await self.adapter("openai-completions", stream)
        result = await self.runner(adapter).run([])
        self.assertTrue(result.partial)
        self.assertEqual(result.text, "hello\n\n[回答因执行超时未完成]")
        self.assertNotIn("secret", result.text)
        self.assertNotIn("private", result.text)
        self.assertTrue(stream.closed)

    async def test_sdk_read_timeout_delivers_partial(self):
        stream = DelayedStream(
            [
                (0, {"type": "response.output_text.delta", "delta": "half"}),
                (0, httpx.ReadTimeout("fixture timeout")),
            ]
        )
        adapter = await self.adapter("openai-responses", stream)
        result = await self.runner(adapter).run([])
        self.assertTrue(result.partial)
        self.assertTrue(result.text.startswith("half\n\n"))
        self.assertTrue(stream.closed)

    async def test_anthropic_partial_keeps_only_known_usage_and_sources(self):
        stream = DelayedStream(
            [
                (
                    0,
                    {
                        "type": "message_start",
                        "message": {"usage": {"input_tokens": 7}},
                    },
                ),
                (
                    0,
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "thinking_delta", "thinking": "private"},
                    },
                ),
                (
                    0,
                    {
                        "type": "content_block_delta",
                        "index": 1,
                        "delta": {"type": "text_delta", "text": "half"},
                    },
                ),
                (
                    0,
                    {
                        "type": "content_block_delta",
                        "index": 1,
                        "delta": {
                            "type": "citations_delta",
                            "citation": {
                                "type": "web_search_result_location",
                                "url": "https://example.com",
                            },
                        },
                    },
                ),
            ]
        )
        adapter = await self.adapter("anthropic-messages", stream)
        result = await self.runner(adapter).run([])
        self.assertTrue(result.partial)
        self.assertEqual(result.usage.input_tokens, 7)
        self.assertEqual(result.usage.output_tokens, 0)
        self.assertEqual(result.sources[0].url, "https://example.com")
        self.assertNotIn("private", result.text)

    async def test_explicit_run_deadline_returns_partial(self):
        stream = DelayedStream(
            [
                (0, {"type": "response.output_text.delta", "delta": "half"}),
            ]
        )
        adapter = await self.adapter("openai-responses", stream, seconds=1)
        result = await run_with_timeout(lambda: self.runner(adapter).run([]), 0.04)
        self.assertTrue(result.partial)
        self.assertTrue(stream.closed)

    async def test_manual_cancel_never_returns_partial(self):
        stream = DelayedStream(
            [
                (0, {"type": "response.output_text.delta", "delta": "half"}),
            ]
        )
        adapter = await self.adapter("openai-responses", stream, seconds=1)
        task = asyncio.create_task(
            run_with_timeout(lambda: self.runner(adapter).run([]), 0)
        )
        await stream.started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(stream.closed)

    async def test_manual_cancel_wins_race_with_hard_deadline_partial(self):
        unwinding = asyncio.Event()
        release = asyncio.Event()

        async def operation():
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                unwinding.set()
                await release.wait()
                return "partial"

        task = asyncio.create_task(run_with_timeout(operation, 0.01))
        await unwinding.wait()
        task.cancel()
        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await task

    async def test_hard_deadline_between_turns_returns_partial(self) -> None:
        """A deadline that lands outside a model stream still keeps the text.

        Every adapter-decorated timeout converts to ``ProviderTimeoutError``
        first, so this branch (runner catches the raw cancellation) needs an
        adapter that has no ``@model_stream``.
        """

        class SlowToolAdapter(ProtocolAdapter):
            async def stream_turn(self, *args):
                return ModelTurn(
                    text="progress so far",
                    tool_calls=[ToolCall("call-1", "slow", "{}")],
                )

        class SlowInput(BaseModel):
            pass

        async def hang(arguments, context):
            await asyncio.Event().wait()

        spec = ToolSpec("slow", "Never returns", SlowInput, hang)
        tools = ToolRegistry()
        tools.register(spec)
        profile = ProviderProfile(protocol="openai-responses", model="test")
        runner = AgentRunner(
            SlowToolAdapter(profile, "test"),
            tools,
            [spec],
            ToolContext("test", profile),
            RunnerLimits(),
        )

        result = await run_with_timeout(lambda: runner.run([]), 0.05)

        self.assertTrue(result.partial)
        self.assertEqual(result.text, "progress so far\n\n[回答因执行超时未完成]")
        # The tool attempt is counted even though it never finished: it did start,
        # and any side effects it had must stay visible to the budget.
        self.assertEqual(result.local_tool_calls, 1)

    async def test_manual_cancel_between_turns_stays_a_cancellation(self) -> None:
        """The same branch must not turn an operator cancel into an answer."""

        class SlowToolAdapter(ProtocolAdapter):
            started = asyncio.Event()

            async def stream_turn(self, *args):
                return ModelTurn(
                    text="progress so far",
                    tool_calls=[ToolCall("call-1", "slow", "{}")],
                )

        class SlowInput(BaseModel):
            pass

        async def hang(arguments, context):
            SlowToolAdapter.started.set()
            await asyncio.Event().wait()

        spec = ToolSpec("slow", "Never returns", SlowInput, hang)
        tools = ToolRegistry()
        tools.register(spec)
        profile = ProviderProfile(protocol="openai-responses", model="test")
        runner = AgentRunner(
            SlowToolAdapter(profile, "test"),
            tools,
            [spec],
            ToolContext("test", profile),
            RunnerLimits(),
        )

        task = asyncio.create_task(run_with_timeout(lambda: runner.run([]), 0))
        await asyncio.wait_for(SlowToolAdapter.started.wait(), 5)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    async def test_empty_hard_timeout_is_not_retried(self):
        with self.assertRaises(ProviderTimeoutError) as raised:
            await run_with_timeout(lambda: asyncio.Event().wait(), 0.01)
        self.assertEqual(raised.exception.error_type, "run_timeout")

    async def test_completed_turn_text_survives_next_turn_timeout(self):
        class Adapter(ProtocolAdapter):
            count = 0

            async def stream_turn(self, *args):
                self.count += 1
                if self.count == 1:
                    return ModelTurn(
                        text="first",
                        native_items=[{"type": "reasoning"}],
                        finish_reason="pause_turn",
                        sources=[Source(url="https://example.com")],
                        usage=Usage(input_tokens=3, output_tokens=2, total_tokens=5),
                    )
                raise ProviderTimeoutError("fixture timeout")

        profile = ProviderProfile(protocol="openai-responses", model="test")
        result = await self.runner(Adapter(profile, "test")).run([])
        self.assertTrue(result.partial)
        self.assertEqual(result.model_turns, 2)
        self.assertEqual(result.usage.total_tokens, 5)
        self.assertTrue(result.text.startswith("first\n\n"))
        self.assertEqual(len(result.sources), 1)

    async def test_partial_tool_json_is_never_executed(self):
        stream = DelayedStream(
            [
                (0, {"type": "response.output_text.delta", "delta": "looking"}),
                (
                    0,
                    {
                        "type": "response.function_call_arguments.delta",
                        "delta": '{"q":',
                    },
                ),
            ]
        )
        adapter = await self.adapter("openai-responses", stream)
        result = await self.runner(adapter).run([])
        self.assertTrue(result.partial)
        self.assertEqual(result.local_tool_calls, 0)

    async def test_repeated_phase_and_empty_events_do_not_advance(self):
        progress = ModelProgress(1)
        progress.phase("search", "searching")
        before = progress.last_progress
        await asyncio.sleep(0.001)
        progress.phase("search", "searching")
        self.assertEqual(progress.last_progress, before)
        progress.phase("search", "completed")
        self.assertGreater(progress.last_progress, before)
