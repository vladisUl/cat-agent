"""Independent Conversation lifecycle, separate from src/litert_agent's Session code."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import wraps
from pathlib import Path
import logging
import time
from typing import Any

from .clone import clone_conversation
from .native_json_trace import attach_native_json_trace
from .vision_input import native_picture_message
from .tool_guard import ResultStore, ToolGuard, typed_signature


LOGGER = logging.getLogger(__name__)


class InvalidUserTextError(ValueError):
    """Reject terminal-corrupted Unicode before entering the native runtime."""


def _validate_user_text(text: str) -> None:
    """Prevent lone UTF-16 surrogate escapes from reaching LiteRT's JSON parser."""
    try:
        text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        codepoint = ord(text[exc.start])
        LOGGER.warning(
            "native-conversation REJECT-INPUT invalid_unicode=U+%04X offset=%d; "
            "resident KV was not touched",
            codepoint, exc.start,
        )
        raise InvalidUserTextError(
            f"Invalid Unicode U+{codepoint:04X} at character {exc.start}; "
            "re-enter the request (terminal UTF-8 input was corrupted)."
        ) from exc


def _kv_tokens(conversation: Any) -> int | None:
    """Native Conversation.token_count is the actual resident KV length."""
    value = getattr(conversation, "token_count", None)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _last_prefill_tokens(conversation: Any) -> int | None:
    """Last native prefill only (not the entire tool-call loop)."""
    reader = getattr(conversation, "get_benchmark_info", None)
    if not callable(reader):
        return None
    try:
        info = reader()
    except Exception:
        LOGGER.debug("Native benchmark info is unavailable", exc_info=True)
        return None
    value = getattr(info, "last_prefill_token_count", None)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _last_decode_tokens(conversation: Any) -> int | None:
    """Last native decode length, to distinguish immediate EOS from tool loss."""
    reader = getattr(conversation, "get_benchmark_info", None)
    if not callable(reader):
        return None
    try:
        info = reader()
    except Exception:
        LOGGER.debug("Native decode benchmark info is unavailable", exc_info=True)
        return None
    value = getattr(info, "last_decode_token_count", None)
    return value if type(value) is int and value >= 0 else None


def response_text(response: Any) -> str:
    """Extract the final assistant text from LiteRT's Message object."""
    content = response.get("content") if isinstance(response, Mapping) else getattr(response, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item if isinstance(item, str)
            else item["text"] if isinstance(item, Mapping)
                 and item.get("type") == "text"
                 and isinstance(item.get("text"), str)
            else ""
            for item in content
        )
    if content is None:
        return ""
    raise TypeError(f"Unsupported LiteRT response content: {type(content).__name__}")


class ToolExecutionLedger:
    """Track native tool outcomes separately from model-generated text."""

    def __init__(self):
        self.active = False
        self.calls = 0
        self.status_code = 0

    def _measure(self, function, *args, **kwargs):
        try:
            result = function(*args, **kwargs)
        except BaseException:
            if self.active:
                self.calls += 1
                self.status_code = 1
            raise
        if self.active:
            self.calls += 1
            if isinstance(result, Mapping):
                code = result.get("exit_code")
                if (result.get("ok") is False or
                        (type(code) is int and code != 0)):
                    self.status_code = 1
        return result

    def wrap(self, function):
        if not callable(function):
            return function

        @wraps(function)
        def measured(*args, **kwargs):
            return self._measure(function, *args, **kwargs)
        measured.__signature__ = typed_signature(function)
        return measured


class NativeConversationChat:
    """One template/base Conversation and one disposable working clone.

    One-time warm turn fills native KV using the stock Conversation API.
    Then the immutable BASE is cloned for real dialogues and /new resets.
    The BASE contains the single service exchange warm -> model reply.
    """

    def __init__(
        self,
        engine: Any,
        system_prompt: str,
        tools: list,
        *,
        sampler_config: Any = None,
        max_output_tokens: int | None = None,
        thinking_config: Any = None,
        warm_message: str = "warm",
        trace_native_json: bool = False,
        picture_root: Path | None = None,
        max_context_tokens: int = 4096,
        max_tool_calls: int = 12,
        tool_timeout: float = 180.0,
        max_tool_result_bytes: int = 2048,
        result_dir: Path | None = None,
    ):
        if not system_prompt.strip():
            raise ValueError("The temporary system prompt must not be empty")
        if not warm_message.strip():
            raise ValueError("The warm message must not be empty")
        self._engine = engine
        self._base = None
        self._working = None
        self._closed = False
        self._base_kv_tokens: int | None = None
        self._base_prefilled = False
        self._trace_native_json = trace_native_json
        self._picture_root = Path(picture_root) if picture_root is not None else None
        self._tool_ledger = ToolExecutionLedger()
        self._result_store = ResultStore(result_dir) if result_dir is not None else None
        if self._result_store is not None:
            tools = [*tools, self._result_store.tool()]
        self._guard_options = dict(
            max_calls=max_tool_calls, timeout=tool_timeout,
            max_context_tokens=max_context_tokens,
            max_output_tokens=max_output_tokens or 512,
            max_result_bytes=max_tool_result_bytes, store=self._result_store,
        )
        # Validate configuration before creating native resources.
        ToolGuard(self._tool_ledger, **self._guard_options)
        self._base_warm_reply: str | None = None
        kwargs: dict[str, Any] = {
            "messages": [{"role": "system", "content": system_prompt}],
            "tools": [self._tool_ledger.wrap(tool) for tool in tools],
            "automatic_tool_calling": True,
        }
        if sampler_config is not None:
            kwargs["sampler_config"] = sampler_config
        if max_output_tokens is not None:
            kwargs["max_output_tokens"] = max_output_tokens
        if thinking_config is not None:
            kwargs["thinking_config"] = thinking_config

        try:
            started = time.monotonic()
            self._base = engine.create_conversation(**kwargs)
            self._attach_guard(self._base)
            initial_kv = _kv_tokens(self._base)

            # First real inference populates the system + tools preface KV.
            # Unlike a manually rendered prefill, the stock Python API
            # necessarily retains this user/assistant exchange in BASE.
            response = self._base.send_message(warm_message)
            self._base_warm_reply = response_text(response)
            if not self._base_warm_reply.strip():
                raise RuntimeError("BASE warm message returned an empty assistant reply")

            self._base_kv_tokens = _kv_tokens(self._base)
            if self._base_kv_tokens is None or self._base_kv_tokens <= 0:
                raise RuntimeError(
                    "BASE warm response completed but native KV token_count "
                    "is missing or empty; refusing to clone a cold BASE"
                )
            if initial_kv is not None and self._base_kv_tokens <= initial_kv:
                raise RuntimeError(
                    "BASE warm response did not increase native KV token_count"
                )
            self._base_prefilled = True
            LOGGER.info(
                "native-conversation BASE-WARM message=%r response=%r "
                "kv_before=%s kv_after=%d elapsed=%.3fs",
                warm_message, self._base_warm_reply, initial_kv,
                self._base_kv_tokens, time.monotonic() - started,
            )

            # The BASE is immutable from this point forward.
            self._working = self._clone_base()
        except BaseException:
            self.close()
            raise

    @property
    def execution_status_code(self) -> int:
        return self._tool_ledger.status_code

    @property
    def execution_tool_calls(self) -> int:
        return self._tool_ledger.calls

    @property
    def base_prefilled(self) -> bool:
        return self._base_prefilled

    @property
    def base_kv_tokens(self) -> int | None:
        return self._base_kv_tokens

    @property
    def base_warm_reply(self) -> str | None:
        return self._base_warm_reply

    @property
    def base_resident_kv_tokens(self) -> int | None:
        """Read the current immutable BASE KV length for diagnostics."""
        return _kv_tokens(self._base) if self._base is not None else None

    @property
    def working_kv_tokens(self) -> int | None:
        return _kv_tokens(self._working) if self._working is not None else None

    def _clone_base(self):
        assert self._base is not None
        fresh = clone_conversation(self._base)
        self._attach_guard(fresh)
        if self._trace_native_json:
            fresh = attach_native_json_trace(fresh)
        kv = _kv_tokens(fresh)
        LOGGER.info("native-conversation BASE-CLONE kv_tokens=%s expected=%s", kv, self._base_kv_tokens)
        if kv != self._base_kv_tokens:
            fresh.close()
            raise RuntimeError(
                f"Cloned KV length {kv} does not match warmed BASE {self._base_kv_tokens}"
            )
        return fresh

    def _attach_guard(self, conversation):
        guard = ToolGuard(self._tool_ledger, **self._guard_options)
        guard.conversation = conversation
        conversation.tool_event_handler = guard

    def ask(
        self, question: str, *, conversation=None,
        on_chunk: Callable[[str], None] | None = None,
    ) -> str:
        # The same guard, ledger and native tool loop apply to a separate VOICE
        # BASE clone. CORE serializes every use of these shared resources.
        working = self._working if conversation is None else conversation
        if self._closed or working is None:
            raise RuntimeError("Conversation is closed")
        if not question.strip():
            raise ValueError("Question must not be empty")
        _validate_user_text(question)
        before = _kv_tokens(working)
        started = time.monotonic()
        ledger = self._tool_ledger
        ledger.calls = 0
        ledger.status_code = 0
        ledger.active = True
        working.tool_event_handler.reset()
        try:
            message = (
                native_picture_message(question, self._picture_root)
                if self._picture_root is not None else question
            )
            if on_chunk is None:
                result = working.send_message(message)
            else:
                # The public streaming API performs automatic native tool
                # calls on the consuming thread. Never repeat a request with
                # send_message() if streaming fails: tools may have run.
                parts = []
                for chunk in working.send_message_async(message):
                    if isinstance(chunk, Mapping):
                        if chunk.get("role", "assistant") != "assistant" or chunk.get("tool_calls"):
                            continue
                    fragment = response_text(chunk)
                    if fragment:
                        parts.append(fragment)
                        on_chunk(fragment)
                result = {"role": "assistant", "content": "".join(parts)}
        finally:
            ledger.active = False
        after = _kv_tokens(working)
        last_prefill = _last_prefill_tokens(working)
        last_decode = _last_decode_tokens(working)
        LOGGER.info(
            "native-conversation TURN kv_before=%s kv_after=%s "
            "last_prefill_tokens=%s last_decode_tokens=%s "
            "elapsed=%.3fs tools=%d status_code=%d",
            before, after, last_prefill, last_decode,
            time.monotonic() - started, ledger.calls, ledger.status_code,
        )
        text = response_text(result)
        if not text.strip():
            LOGGER.info(
                "native-conversation SILENT-REPLY response_type=%s response=%r",
                type(result).__name__, repr(result)[:2048],
            )
            if ledger.calls == 0:
                # Inspect Python-side tool registration in both BASE and
                # cloned Conversation. No retry, reset, or extra inference.
                def names(conv):
                    return tuple(getattr(tool, "__name__", type(tool).__name__)
                                 for tool in (getattr(conv, "tools", None) or ()))
                LOGGER.warning(
                    "native-conversation EMPTY-NO-TOOL "
                    "last_decode_tokens=%s working_tools=%s base_tools=%s "
                    "automatic_tool_calling=%s",
                    last_decode, names(working), names(self._base),
                    getattr(working, "automatic_tool_calling", None),
                )
        return text

    def fork_dialogue(self):
        """Create an independent live Conversation cloned from the immutable BASE.

        Ownership transfers to the caller: it must close this Conversation
        before closing the parent NativeConversationChat / Engine.
        This does not replace or alter the existing working dialogue.
        """
        if self._closed or self._base is None:
            raise RuntimeError("Conversation is closed")
        return self._clone_base()

    def new_dialogue(self) -> None:
        """Drop user dialogue; preserve the already-prefilled warm exchange."""
        if self._closed or self._base is None:
            raise RuntimeError("Conversation is closed")
        fresh = self._clone_base()  # Do not destroy the current session on failure.
        old, self._working = self._working, fresh
        if old is not None:
            old.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._working is not None:
                self._working.close()
        finally:
            self._working = None
            if self._base is not None:
                self._base.close()
                self._base = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
