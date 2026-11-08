import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from nonebot_plugin_agent_chat.adapters.base import ProtocolAdapter, model_stream
from nonebot_plugin_agent_chat.config import Config
from nonebot_plugin_agent_chat.errors import ProviderTimeoutError
from nonebot_plugin_agent_chat.input import CollectedInput
from nonebot_plugin_agent_chat.models import (
    ModelTurn,
    ProviderProfile,
    RunResult,
    Usage,
)
from nonebot_plugin_agent_chat.paths import StoragePaths
from nonebot_plugin_agent_chat.service import AgentChatService


class TimeoutAdapter(ProtocolAdapter):
    def __init__(self, profile, key, *, entered, text="half", hang=True):
        super().__init__(profile, key)
        self.entered = entered
        self.text = text
        self.hang = hang
        self.closed = False

    @model_stream
    async def stream_turn(self, *args):
        self.partial_turn.text = self.text
        self.partial_turn.usage = Usage(input_tokens=4)
        self.entered.set()
        if self.hang:
            await asyncio.Event().wait()
        return ModelTurn(text=self.text)

    async def close(self):
        self.closed = True


class TimeoutServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        profiles = self.root / "profiles"
        profiles.mkdir()
        (profiles / "primary.json").write_text(
            json.dumps(
                {
                    "protocol": "openai-responses",
                    "model": "test",
                    "api_key": "test-key",
                    "request_timeout_seconds": 0.04,
                }
            )
        )
        with patch.dict(os.environ, {}, clear=True):
            config = Config(
                agent_chat_default_profile="primary",
                agent_chat_room_enabled=True,
                agent_chat_cleanup_interval_seconds=0,
                agent_chat_user_cooldown_seconds=0,
            )
        self.service = AgentChatService(
            config,
            paths=StoragePaths(self.root / "data", profiles),
            env_file=self.root / ".env.agent_chat",
        )
        await self.service.initialize()
        self.entered = asyncio.Event()
        self.adapters = []

    async def asyncTearDown(self):
        await self.service.close()
        self.temp.cleanup()

    def factory(self, profile, key):
        adapter = TimeoutAdapter(profile, key, entered=self.entered)
        self.adapters.append(adapter)
        return adapter

    async def ask(self, *, room=False):
        if room:
            return await self.service.ask_room(
                CollectedInput("question"), subject_key="user", context_key="ctx"
            )
        return await self.service.ask(
            CollectedInput("question"),
            subject_key="user",
            context_key="ctx",
            enforce_cooldown=False,
        )

    async def test_partial_is_recorded_as_completed_with_error_marker(self):
        with patch("nonebot_plugin_agent_chat.service.create_adapter", self.factory):
            result = await self.ask()
        self.assertTrue(result.partial)
        self.assertEqual(len(self.adapters), 1)
        self.assertTrue(self.adapters[0].closed)
        row = (await self.service.store.recent_runs())[0]
        self.assertEqual(row["status"], "completed")
        self.assertEqual(row["error_type"], "run_timeout_partial")
        self.assertEqual(row["actual_profile"], "primary")

    async def test_partial_room_history_matches_sent_answer(self):
        room = await self.service.create_room("ctx", "work")
        with patch("nonebot_plugin_agent_chat.service.create_adapter", self.factory):
            result = await self.ask(room=True)
        history = await self.service.store.room_history(room.id)
        self.assertEqual([item.text for item in history], ["question", result.text])
        self.assertTrue(result.partial)
        self.assertEqual(len(self.adapters), 1)

    async def test_hard_deadline_partial_room_is_persisted(self):
        self.service.config.agent_chat_run_timeout_seconds = 0.015
        room = await self.service.create_room("ctx", "work")
        with patch("nonebot_plugin_agent_chat.service.create_adapter", self.factory):
            result = await self.ask(room=True)
        self.assertTrue(result.partial)
        history = await self.service.store.room_history(room.id)
        self.assertEqual(history[-1].text, result.text)
        self.assertTrue(self.adapters[0].closed)
        self.assertFalse(self.service.guard.active_runs)

    async def test_manual_cancel_does_not_write_partial_room_history(self):
        room = await self.service.create_room("ctx", "work")
        with patch("nonebot_plugin_agent_chat.service.create_adapter", self.factory):
            task = asyncio.create_task(self.ask(room=True))
            await self.entered.wait()
            await self.service.cancel_runs("all")
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(await self.service.store.room_history(room.id), [])
        row = (await self.service.store.recent_runs())[0]
        self.assertEqual(row["status"], "cancelled")
        self.assertTrue(self.adapters[0].closed)

    async def test_shutdown_does_not_write_partial_room_history(self):
        room = await self.service.create_room("ctx", "work")
        with patch("nonebot_plugin_agent_chat.service.create_adapter", self.factory):
            task = asyncio.create_task(self.ask(room=True))
            await self.entered.wait()
            await self.service.guard.cancel_and_wait()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(await self.service.store.room_history(room.id), [])

    async def test_room_queue_gets_separate_execution_budget(self):
        self.service.config.agent_chat_run_timeout_seconds = 0.1
        await self.service.create_room("ctx", "work")
        lock = self.service.rooms.context_lock("ctx")

        async def run(*args, **kwargs):
            await asyncio.sleep(0.06)
            return RunResult("ok", [], Usage(), 1, 0, 0, "primary")

        with patch.object(self.service, "_run_profile", run):
            await lock.acquire()
            task = asyncio.create_task(self.ask(room=True))
            try:
                await asyncio.sleep(0.06)
            finally:
                lock.release()
            result = await task
        self.assertEqual(result.text, "ok")
        self.assertFalse(self.service.guard.active_runs)

    async def test_semaphore_queue_gets_separate_execution_budget(self):
        self.service.config.agent_chat_run_timeout_seconds = 0.1
        semaphore = self.service.guard._semaphore
        permits = self.service.guard._concurrency
        # Take every permit: otherwise the run never queues and the test would
        # pass even if the queue budget were spent on execution.
        for _ in range(permits):
            await semaphore.acquire()
        self.assertEqual(semaphore._value, 0)

        async def operation():
            await asyncio.sleep(0.06)
            return RunResult("ok", [], Usage(), 1, 0, 0, "primary")

        task = asyncio.create_task(
            self.service._guarded_run(
                subject_key="user",
                context_key="ctx",
                requested_profile="primary",
                operation=operation,
                enforce_cooldown=False,
                exclusive_context=False,
            )
        )
        try:
            await asyncio.sleep(0.06)
        finally:
            for _ in range(permits):
                semaphore.release()
        self.assertEqual((await task).text, "ok")
        # Queued time is not execution time, and the permits came back.
        self.assertEqual(semaphore._value, permits)

    async def test_queue_timeout_returns_its_permits(self):
        self.service.config.agent_chat_run_timeout_seconds = 0.03
        semaphore = self.service.guard._semaphore
        permits = self.service.guard._concurrency
        for _ in range(permits):
            await semaphore.acquire()

        async def operation():
            raise AssertionError("must not run while the queue is full")

        try:
            with self.assertRaises(ProviderTimeoutError) as raised:
                await self.service._guarded_run(
                    subject_key="user",
                    context_key="ctx",
                    requested_profile="primary",
                    operation=operation,
                    enforce_cooldown=False,
                    exclusive_context=False,
                )
        finally:
            for _ in range(permits):
                semaphore.release()
        self.assertEqual(raised.exception.error_type, "run_queue_timeout")
        self.assertFalse(self.service.guard.active_runs)
        self.assertEqual(semaphore._value, permits)

    async def test_empty_timeout_keeps_room_history_empty(self):
        room = await self.service.create_room("ctx", "work")

        async def empty(*args, **kwargs):
            raise ProviderTimeoutError("timeout")

        with (
            patch.object(self.service, "_run_profile", empty),
            patch("nonebot_plugin_agent_chat.service.RETRY_BACKOFF_SECONDS", 0),
            self.assertRaises(ProviderTimeoutError),
        ):
            await self.ask(room=True)
        self.assertEqual(await self.service.store.room_history(room.id), [])
        self.assertEqual(
            (await self.service.store.recent_runs())[0]["status"], "failed"
        )

    async def test_post_turn_compaction_deadline_does_not_lose_answer(self):
        self.service.config.agent_chat_run_timeout_seconds = 0.04
        room = await self.service.create_room("ctx", "work")

        async def answer(*args, **kwargs):
            return RunResult("complete", [], Usage(), 1, 0, 0, "primary")

        async def compact(*args, **kwargs):
            await asyncio.Event().wait()

        with (
            patch.object(self.service, "_run_profile", answer),
            patch.object(self.service, "_compact_room_locked", compact),
        ):
            result = await self.ask(room=True)
        self.assertEqual(result.text, "complete")
        self.assertEqual(
            (await self.service.store.room_history(room.id))[-1].text, "complete"
        )

    async def test_deadline_during_room_persistence_does_not_lose_answer(self):
        self.service.config.agent_chat_run_timeout_seconds = 0.03
        room = await self.service.create_room("ctx", "work")
        original = self.service.rooms.append_turn
        count = 0

        async def answer(*args, **kwargs):
            return RunResult("complete", [], Usage(), 1, 0, 0, "primary")

        async def save(*args, **kwargs):
            nonlocal count
            count += 1
            await asyncio.sleep(0.06)
            return await original(*args, **kwargs)

        with (
            patch.object(self.service, "_run_profile", answer),
            patch.object(self.service.rooms, "append_turn", save),
        ):
            result = await self.ask(room=True)
        self.assertEqual(result.text, "complete")
        history = await self.service.store.room_history(room.id)
        self.assertEqual([item.text for item in history], ["question", "complete"])
        self.assertEqual(count, 1)

    def test_timeout_defaults_and_validation(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(Config().agent_chat_run_timeout_seconds, 0)
            with self.assertRaises(ValidationError):
                Config(agent_chat_run_timeout_seconds=-1)
        self.assertEqual(
            ProviderProfile(
                protocol="openai-responses", model="test"
            ).request_timeout_seconds,
            300,
        )
