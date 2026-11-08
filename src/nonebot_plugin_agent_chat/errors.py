from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .models import ModelTurn


class AgentChatError(Exception):
    """Base error safe for the service layer to classify."""


class ConfigurationError(AgentChatError):
    pass


class ProfileNotFoundError(ConfigurationError):
    pass


class ProfileCredentialError(ConfigurationError):
    pass


class BusyError(AgentChatError):
    pass


class InputError(AgentChatError):
    pass


class RoomError(AgentChatError):
    pass


class ProfileRuleError(AgentChatError):
    """A profile rule points at a profile that no longer exists."""


class ToolExecutionError(AgentChatError):
    pass


class RenderError(AgentChatError):
    """Rendering an answer as an image failed; callers fall back to text."""


class ProviderError(AgentChatError):
    def __init__(
        self,
        message: str,
        *,
        retriable: bool = False,
        emitted_text: bool = False,
        status_code: int | None = None,
        error_type: str = "provider_error",
        context_overflow: bool = False,
    ) -> None:
        super().__init__(message)
        self.retriable = retriable
        self.emitted_text = emitted_text
        self.status_code = status_code
        self.error_type = error_type
        self.context_overflow = context_overflow
        self.profile_name: str | None = None


class ProviderTimeoutError(ProviderError):
    """A system timeout, optionally carrying display-safe streamed output."""

    def __init__(
        self,
        message: str,
        *,
        error_type: str = "request_timeout",
        emitted_text: bool = False,
        partial_turn: ModelTurn | None = None,
    ) -> None:
        super().__init__(
            message,
            retriable=error_type == "request_timeout" and not emitted_text,
            emitted_text=emitted_text,
            error_type=error_type,
        )
        self.partial_turn = partial_turn


class ProviderIncompleteError(ProviderError):
    def __init__(
        self,
        message: str,
        *,
        emitted_text: bool = False,
        error_type: str = "provider_incomplete",
    ) -> None:
        super().__init__(
            message,
            retriable=False,
            emitted_text=emitted_text,
            error_type=error_type,
        )
