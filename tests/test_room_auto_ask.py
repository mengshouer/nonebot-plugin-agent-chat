import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import nonebot
from nonebot.adapters import Bot, Event


class RoomCommandProcessTests(unittest.TestCase):
    def test_room_commands_in_a_fresh_process(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "-v"],
                cwd=directory,
                env={"PATH": os.defpath, "PYTHONDONTWRITEBYTECODE": "1"},
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(list(Path(directory).iterdir()), [])


class FakeUniMessage:
    """Enough of UniMessage for the handler and for collect_message_input."""

    plain = "/llm hello"

    @classmethod
    def of(cls, *args, **kwargs):
        return cls()

    async def attach_reply(self, **kwargs):
        return self

    def extract_plain_text(self) -> str:
        return self.plain

    def __iter__(self):
        return iter(())


class RoomCommandTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        nonebot.init(driver="~none")
        if nonebot.load_plugin("nonebot_plugin_agent_chat") is None:
            raise AssertionError("agent-chat failed to load")
        from nonebot_plugin_agent_chat import matchers

        cls.matchers = matchers

    def setUp(self) -> None:
        from nonebot_plugin_alconna.uniseg import SupportScope, Target

        from nonebot_plugin_agent_chat.errors import BusyError, InputError
        from nonebot_plugin_agent_chat.models import RunResult, Usage

        self.InputError = InputError
        self.BusyError = BusyError

        self.config = nonebot.get_driver().config
        self.config.superusers = set()
        self.bot = Mock(spec=Bot)
        self.bot.config = self.config
        self.bot.self_id = "99"
        self.bot.adapter = SimpleNamespace(get_name=lambda: "Telegram")
        self.event = Mock(spec=Event)
        self.event.get_type.return_value = "message"
        self.event.get_user_id.return_value = "12345"
        self.event.get_plaintext.return_value = "/llm hello"
        target = patch(
            "nonebot_plugin_alconna.get_target",
            return_value=Target("12345", private=True, scope=SupportScope.telegram),
        )
        self.target = target.start()
        self.addCleanup(target.stop)
        send = patch.object(self.matchers, "_send_plain_text", new_callable=AsyncMock)
        self.sent = send.start()
        self.addCleanup(send.stop)
        uni = patch.object(self.matchers, "UniMessage", FakeUniMessage)
        uni.start()
        self.addCleanup(uni.stop)
        self.result = RunResult("answer", [], Usage(), 1, 0, 0, "primary")

    def identity(self):
        identity = self.matchers.resolve_chat_identity(self.bot, self.event)
        assert identity is not None
        return identity

    async def test_whitelisted_user_may_ask_and_read_status(self) -> None:
        with (
            patch.object(
                self.matchers.plugin_config,
                "agent_chat_allowed_users",
                {"Telegram:12345"},
            ),
            patch.object(
                self.matchers.service,
                "describe_room_status",
                new_callable=AsyncMock,
                return_value="Room: work",
            ),
            patch.object(
                self.matchers.service, "ask_room_deferred", new_callable=AsyncMock
            ) as ask,
            patch.object(self.matchers, "_deliver_result", new_callable=AsyncMock),
        ):
            ask.return_value = self.result
            await self.matchers._execute_agent_room(
                self.bot,
                self.event,
                FakeUniMessage(),
                "status",
                "",
                self.identity(),
            )
            self.assertIn("Room: work", self.sent.await_args.args[2])
            await self.matchers._execute_agent_room(
                self.bot,
                self.event,
                FakeUniMessage(),
                "ask",
                "hello",
                self.identity(),
            )
            ask.assert_awaited_once()

    async def test_whitelisted_user_cannot_manage(self) -> None:
        with (
            patch.object(
                self.matchers.plugin_config,
                "agent_chat_allowed_users",
                {"Telegram:12345"},
            ),
            patch.object(
                self.matchers.service, "clear_room", new_callable=AsyncMock
            ) as clear,
            self.assertRaises(self.InputError),
        ):
            await self.matchers._execute_agent_room(
                self.bot,
                self.event,
                FakeUniMessage(),
                "clear",
                "",
                self.identity(),
            )
        clear.assert_not_awaited()

    async def test_unlisted_user_cannot_ask_or_read_status(self) -> None:
        with patch.object(
            self.matchers.plugin_config, "agent_chat_allowed_users", set()
        ):
            for command in ("ask", "status"):
                with (
                    self.subTest(command=command),
                    self.assertRaises(self.InputError),
                ):
                    await self.matchers._execute_agent_room(
                        self.bot,
                        self.event,
                        FakeUniMessage(),
                        command,
                        "hello",
                        self.identity(),
                    )

    async def test_superuser_may_manage(self) -> None:
        self.config.superusers = {"telegram:12345"}
        with patch.object(
            self.matchers.service, "clear_room", new_callable=AsyncMock
        ) as clear:
            await self.matchers._execute_agent_room(
                self.bot,
                self.event,
                FakeUniMessage(),
                "clear",
                "",
                self.identity(),
            )
        clear.assert_awaited_once()
        self.assertIn("已清空", self.sent.await_args.args[2])

    async def test_auto_ask_routes_a_trigger_into_the_room(self) -> None:
        with (
            patch.object(self.matchers.plugin_config, "agent_chat_room_enabled", True),
            patch.object(self.matchers.plugin_config, "agent_chat_room_auto_ask", True),
            patch.object(
                self.matchers.service.rooms,
                "status",
                new_callable=AsyncMock,
                return_value=object(),
            ),
            patch.object(
                self.matchers.service, "ask_room_deferred", new_callable=AsyncMock
            ) as room_ask,
            patch.object(
                self.matchers.service, "ask_deferred", new_callable=AsyncMock
            ) as stateless,
            patch.object(self.matchers, "_deliver_result", new_callable=AsyncMock),
        ):
            room_ask.return_value = self.result
            stateless.return_value = self.result
            await self.matchers.handle_llm(self.bot, self.event)
            room_ask.assert_awaited_once()
            stateless.assert_not_awaited()

    async def test_auto_ask_strips_the_trigger_from_the_question(self) -> None:
        with (
            patch.object(self.matchers.plugin_config, "agent_chat_room_enabled", True),
            patch.object(self.matchers.plugin_config, "agent_chat_room_auto_ask", True),
            patch.object(self.matchers.plugin_config, "agent_chat_triggers", ["/llm"]),
            patch.object(
                self.matchers.service.rooms,
                "status",
                new_callable=AsyncMock,
                return_value=object(),
            ),
            patch.object(
                self.matchers.service, "ask_room_deferred", new_callable=AsyncMock
            ) as room_ask,
            patch.object(self.matchers, "_deliver_result", new_callable=AsyncMock),
        ):
            room_ask.return_value = self.result
            await self.matchers.handle_llm(self.bot, self.event)
            collect = room_ask.await_args.args[0]
            collected = await collect()
            self.assertEqual(collected.text, "hello")

    async def test_auto_ask_without_a_room_falls_back_silently(self) -> None:
        with (
            patch.object(self.matchers.plugin_config, "agent_chat_room_enabled", True),
            patch.object(self.matchers.plugin_config, "agent_chat_room_auto_ask", True),
            patch.object(
                self.matchers.service.rooms,
                "status",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch.object(
                self.matchers.service, "ask_room_deferred", new_callable=AsyncMock
            ) as room_ask,
            patch.object(
                self.matchers.service, "ask_deferred", new_callable=AsyncMock
            ) as stateless,
            patch.object(self.matchers, "_deliver_result", new_callable=AsyncMock),
        ):
            stateless.return_value = self.result
            await self.matchers.handle_llm(self.bot, self.event)
            stateless.assert_awaited_once()
            room_ask.assert_not_awaited()
            # Nothing extra is sent to the chat for a missing Room.
            self.sent.assert_not_awaited()

    async def test_auto_ask_switch_off_keeps_the_stateless_path(self) -> None:
        with (
            patch.object(self.matchers.plugin_config, "agent_chat_room_enabled", True),
            patch.object(
                self.matchers.plugin_config, "agent_chat_room_auto_ask", False
            ),
            patch.object(
                self.matchers.service.rooms, "status", new_callable=AsyncMock
            ) as status,
            patch.object(
                self.matchers.service, "ask_deferred", new_callable=AsyncMock
            ) as stateless,
            patch.object(self.matchers, "_deliver_result", new_callable=AsyncMock),
        ):
            stateless.return_value = self.result
            await self.matchers.handle_llm(self.bot, self.event)
            stateless.assert_awaited_once()
            status.assert_not_awaited()

    async def test_busy_room_is_reported_not_downgraded(self) -> None:
        with (
            patch.object(self.matchers.plugin_config, "agent_chat_room_enabled", True),
            patch.object(self.matchers.plugin_config, "agent_chat_room_auto_ask", True),
            patch.object(
                self.matchers.service.rooms,
                "status",
                new_callable=AsyncMock,
                return_value=object(),
            ),
            patch.object(
                self.matchers.service,
                "ask_room_deferred",
                new_callable=AsyncMock,
                side_effect=self.BusyError("当前 Agent Room 正在处理中"),
            ),
            patch.object(
                self.matchers.service, "ask_deferred", new_callable=AsyncMock
            ) as stateless,
            patch.object(self.matchers, "_deliver_result", new_callable=AsyncMock),
        ):
            await self.matchers.handle_llm(self.bot, self.event)
            stateless.assert_not_awaited()
            self.assertIn("正在处理中", self.sent.await_args.args[2])

    async def test_auto_ask_uses_the_group_context(self) -> None:
        from nonebot_plugin_alconna.uniseg import SupportScope, Target

        self.target.return_value = Target(
            "625355153", private=False, scope=SupportScope.qq_client
        )
        with (
            patch.object(self.matchers.plugin_config, "agent_chat_room_enabled", True),
            patch.object(self.matchers.plugin_config, "agent_chat_room_auto_ask", True),
            patch.object(
                self.matchers.service.rooms,
                "status",
                new_callable=AsyncMock,
                return_value=object(),
            ) as status,
            patch.object(
                self.matchers.service, "ask_room_deferred", new_callable=AsyncMock
            ) as room_ask,
            patch.object(self.matchers, "_deliver_result", new_callable=AsyncMock),
        ):
            room_ask.return_value = self.result
            await self.matchers.handle_llm(self.bot, self.event)
            status.assert_awaited_once()
            kwargs = room_ask.await_args.kwargs
            identity = self.identity()
            self.assertTrue(identity.private is False)
            self.assertEqual(kwargs["context_key"], identity.context_key)
            self.assertEqual(kwargs["subject_key"], identity.subject_key)

    async def test_unlisted_bare_or_free_text_is_ignored_silently(self) -> None:
        with (
            patch.object(
                self.matchers.plugin_config, "agent_chat_allowed_users", set()
            ),
            patch.object(
                self.matchers.service, "describe_room_status", new_callable=AsyncMock
            ) as describe,
            patch.object(
                self.matchers.service, "ask_room_deferred", new_callable=AsyncMock
            ) as ask,
        ):
            for text in ("/ar", "/agent_room", "/ar 你好", "/agent_room 你好"):
                with self.subTest(text=text):
                    self.sent.reset_mock()
                    is_alias = text.startswith("/ar")
                    parsed = (
                        self.matchers._agent_room_alias_command
                        if is_alias
                        else self.matchers._agent_room_command
                    ).parse(text)
                    self.assertTrue(parsed.matched)
                    handler = (
                        self.matchers.handle_agent_room_alias
                        if is_alias
                        else self.matchers.handle_agent_room
                    )
                    await handler(self.bot, self.event, parsed)
                    self.sent.assert_not_awaited()
        describe.assert_not_awaited()
        ask.assert_not_awaited()

    async def test_pending_reload_applies_before_room_access_gate(self) -> None:
        async def grant_on_reload() -> None:
            self.matchers.plugin_config.agent_chat_allowed_users = {"Telegram:12345"}

        with (
            patch.object(
                self.matchers.plugin_config, "agent_chat_allowed_users", set()
            ),
            patch.object(
                self.matchers, "_adopt_pending_reload", side_effect=grant_on_reload
            ) as reload_hook,
            patch.object(
                self.matchers.service,
                "describe_room_status",
                new_callable=AsyncMock,
                return_value="Room: work",
            ),
        ):
            parsed = self.matchers._agent_room_alias_command.parse("/ar")
            self.assertTrue(parsed.matched)
            await self.matchers.handle_agent_room_alias(self.bot, self.event, parsed)
            reload_hook.assert_awaited()
            self.assertIn("Room: work", self.sent.await_args.args[2])

    async def test_whitelisted_image_or_reply_only_routes_to_ask(self) -> None:
        from nonebot_plugin_alconna import Image
        from nonebot_plugin_alconna.uniseg import Reply

        class ReplyUniMessage(FakeUniMessage):
            def __iter__(self):
                return iter((Reply(id="1", msg="quoted"),))

        with (
            patch.object(
                self.matchers.plugin_config,
                "agent_chat_allowed_users",
                {"Telegram:12345"},
            ),
            patch.object(
                self.matchers.service, "ask_room_deferred", new_callable=AsyncMock
            ) as ask,
            patch.object(self.matchers, "_deliver_result", new_callable=AsyncMock),
        ):
            ask.return_value = self.result
            parsed = self.matchers._agent_room_alias_command.parse(
                ["/ar", Image(raw=b"png")]
            )
            self.assertTrue(parsed.matched)
            await self.matchers.handle_agent_room_alias(self.bot, self.event, parsed)
            self.assertEqual(ask.await_count, 1)

            with patch.object(self.matchers, "UniMessage", ReplyUniMessage):
                parsed_bare = self.matchers._agent_room_command.parse("/agent_room")
                self.assertTrue(parsed_bare.matched)
                await self.matchers.handle_agent_room(self.bot, self.event, parsed_bare)
            self.assertEqual(ask.await_count, 2)

    async def test_unlisted_explicit_subcommand_reports_the_permission(self) -> None:
        with (
            patch.object(
                self.matchers.plugin_config, "agent_chat_allowed_users", set()
            ),
            patch.object(
                self.matchers.service, "ask_room_deferred", new_callable=AsyncMock
            ) as ask,
        ):
            parsed = self.matchers._agent_room_alias_command.parse("/ar ask hello")
            self.assertTrue(parsed.matched)
            await self.matchers.handle_agent_room_alias(self.bot, self.event, parsed)
            self.assertIn(
                "没有使用 Agent Room 提问的权限", self.sent.await_args.args[2]
            )
            ask.assert_not_awaited()

    async def test_unlisted_management_subcommand_reports_the_permission(self) -> None:
        with patch.object(
            self.matchers.plugin_config, "agent_chat_allowed_users", set()
        ):
            parsed = self.matchers._agent_room_alias_command.parse("/ar new room")
            self.assertTrue(parsed.matched)
            await self.matchers.handle_agent_room_alias(self.bot, self.event, parsed)
            self.assertIn("仅超级用户", self.sent.await_args.args[2])

    async def test_superuser_lists_and_deletes_rooms(self) -> None:
        from types import SimpleNamespace

        self.config.superusers = {"telegram:12345"}
        active = SimpleNamespace(
            id="abcdef123456", name="work", profile="primary", status="active"
        )
        legacy = SimpleNamespace(
            id="123456abcdef", name="old", profile="primary", status="active"
        )
        with (
            patch.object(
                self.matchers.service,
                "list_rooms",
                new_callable=AsyncMock,
                return_value=[(active, False), (legacy, True)],
            ),
            patch.object(
                self.matchers.service,
                "delete_room",
                new_callable=AsyncMock,
                return_value=legacy,
            ) as delete,
        ):
            await self.matchers._execute_agent_room(
                self.bot,
                self.event,
                FakeUniMessage(),
                "list",
                "",
                self.identity(),
            )
            listing = self.sent.await_args.args[2]
            self.assertIn("[active] work", listing)
            self.assertIn("[legacy] old", listing)
            self.assertIn("id=abcdef12", listing)

            await self.matchers._execute_agent_room(
                self.bot,
                self.event,
                FakeUniMessage(),
                "delete",
                "123456ab",
                self.identity(),
            )
            delete.assert_awaited_once_with(self.identity().context_key, "123456ab")
            self.assertIn("已删除", self.sent.await_args.args[2])

    async def test_unlisted_list_or_delete_reports_the_permission(self) -> None:
        with patch.object(
            self.matchers.plugin_config, "agent_chat_allowed_users", set()
        ):
            for text in ("/ar list", "/ar delete abcdef12"):
                with self.subTest(text=text):
                    self.sent.reset_mock()
                    parsed = self.matchers._agent_room_alias_command.parse(text)
                    self.assertTrue(parsed.matched)
                    await self.matchers.handle_agent_room_alias(
                        self.bot, self.event, parsed
                    )
                    self.assertIn("仅超级用户", self.sent.await_args.args[2])

    async def test_whitelisted_bare_alias_still_shows_status(self) -> None:
        with (
            patch.object(
                self.matchers.plugin_config,
                "agent_chat_allowed_users",
                {"Telegram:12345"},
            ),
            patch.object(
                self.matchers.service,
                "describe_room_status",
                new_callable=AsyncMock,
                return_value="Room: work",
            ),
        ):
            parsed = self.matchers._agent_room_alias_command.parse("/ar")
            self.assertTrue(parsed.matched)
            await self.matchers.handle_agent_room_alias(self.bot, self.event, parsed)
            self.assertIn("Room: work", self.sent.await_args.args[2])

    async def test_alias_matches_like_the_long_command(self) -> None:
        for text in ("/ar status", "/agent_room status"):
            with self.subTest(text=text):
                parsed = (
                    self.matchers._agent_room_alias_command
                    if text.startswith("/ar")
                    else self.matchers._agent_room_command
                ).parse(text)
                self.assertTrue(parsed.matched)


def load_tests(loader, tests, pattern):
    case = RoomCommandTests if __name__ == "__main__" else RoomCommandProcessTests
    return loader.loadTestsFromTestCase(case)


if __name__ == "__main__":
    unittest.main()
