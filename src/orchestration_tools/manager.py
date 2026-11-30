"""Native Conversation manager: one active dialogue, no legacy protocol.

CORE guarantees serialized calls. This object owns only the model resources and
returns structured turns; transport concerns stay in agent_core_tools.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable

from .contracts import ManagerTurn
from .agents import AgentOutcome, AgentPool, AgentState
from .delegation import DelegationBroker
from litert_agent_tools.tool_guard import TURN_ACTIVE, TURN_BUDGET

LOGGER = logging.getLogger(__name__)


class NativeManager:
    def __init__(
        self, chat, engine, *, model_name: str, backend_name: str = "cpu",
        agents: AgentPool | None = None, delegations: DelegationBroker | None = None,
        task_controller=None, shared_tool_names: tuple[str, ...] = (), tool_resources=(),
    ):
        self.chat = chat
        self.engine = engine
        self.model_name = model_name
        self.backend_name = backend_name.upper()
        self._closed = False
        self._voice_conversation = None
        self._voice_chat_open = False
        self.agents = agents if agents is not None else AgentPool([])
        self.delegations = delegations
        self.task_controller = task_controller
        self.shared_tool_names = shared_tool_names
        self.tool_resources = tuple(tool_resources)
        # Read LiteRT's native token count only on the serialized model
        # worker; socket snapshot requests use this cached scalar.
        self._working_kv_tokens = getattr(chat, "working_kv_tokens", chat.base_kv_tokens)

    @property
    def working_kv_tokens(self):
        return self._working_kv_tokens

    @property
    def base_kv_tokens(self):
        return self.chat.base_kv_tokens

    def respond(self, session_id: str, text: str) -> ManagerTurn:
        return self.respond_guarded(session_id, text, lambda: True)

    def respond_guarded(
        self, session_id: str, text: str, is_session_active: Callable[[], bool],
    ) -> ManagerTurn:
        token = TURN_ACTIVE.set(is_session_active)
        budget_token = TURN_BUDGET.set({})
        try:
            return self._respond_turn(session_id, text, is_session_active)
        finally:
            TURN_ACTIVE.reset(token)
            TURN_BUDGET.reset(budget_token)
            # A full turn may contain several model calls / AGENT handoffs.
            self._working_kv_tokens = getattr(
                self.chat, "working_kv_tokens", self.base_kv_tokens,
            )

    def reset_voice(self) -> None:
        conversation, self._voice_conversation = self._voice_conversation, None
        self._voice_chat_open = False
        if conversation is not None:
            conversation.close()

    def respond_voice(
        self, text: str, is_session_active: Callable[[], bool],
        on_chunk: Callable[[str], None],
    ) -> tuple[ManagerTurn, bool]:
        """Run VOICE on its own BASE clone, never on a TUI/WEB dialogue.

        A voice socket is per utterance. Explicit chat mode keeps the clone
        between successful utterances; otherwise each turn starts at BASE.
        The scheduler owns all native model operations, including cleanup.
        """
        if self._closed:
            raise RuntimeError("Manager is closed")
        if not is_session_active():
            self.reset_voice()
            return ManagerTurn("silent"), False
        command = text.strip().casefold().rstrip(".!?…").strip()
        if command in {"чат", "начало чата"}:
            self._voice_chat_open = True
            return ManagerTurn("reply", "Чат открыт."), True
        if command == "/voice-timeout":
            self.reset_voice()
            return ManagerTurn("silent"), False
        if command == "конец чата":
            self.reset_voice()
            return ManagerTurn("reply", "Чат закрыт."), False
        if command == "/new":
            was_open = self._voice_chat_open
            self.reset_voice()
            self._voice_chat_open = was_open
            return ManagerTurn("reply", "Контекст голосового чата сброшен."), was_open

        active_token = TURN_ACTIVE.set(is_session_active)
        budget_token = TURN_BUDGET.set({})
        try:
            if self._voice_conversation is None:
                self._voice_conversation = self.chat.fork_dialogue()

            # An agent handoff may produce multiple manager decodes. Keep
            # their human-facing text in order, never speak tool JSON.
            emitted = []
            def ask(message: str) -> str:
                first = True
                def chunk(fragment: str) -> None:
                    nonlocal first
                    if not is_session_active():
                        return
                    if first and emitted:
                        emitted.append("\n")
                        on_chunk("\n")
                    first = False
                    emitted.append(fragment)
                    on_chunk(fragment)
                return self.chat.ask(
                    message, conversation=self._voice_conversation, on_chunk=chunk,
                )

            turn = self._respond_turn("voice", text, is_session_active, ask=ask)
            if not is_session_active() or turn.kind == "error":
                self.reset_voice()
                return turn, False
            if turn.kind == "reply" and emitted:
                turn = ManagerTurn("reply", "".join(emitted))
            if not self._voice_chat_open:
                self.reset_voice()
            return turn, self._voice_chat_open
        except BaseException:
            self.reset_voice()
            raise
        finally:
            TURN_ACTIVE.reset(active_token)
            TURN_BUDGET.reset(budget_token)

    def _respond_turn(
        self, session_id: str, text: str, is_session_active: Callable[[], bool],
        *, ask: Callable[[str], str] | None = None,
    ) -> ManagerTurn:
        """Run manager -> agent -> manager sequentially on the CORE model worker.

        No nested inference: native delegate_task() only enqueues requests.
        A dropped session prevents pending agents from starting.
        """
        if self._closed:
            raise RuntimeError("Manager is closed")
        if text.strip() == "/new":
            # A local CORE command, not a model instruction: serialized on
            # the same model worker as inference, with no AGENT/TASK mutation.
            self.chat.new_dialogue()
            LOGGER.info("Native manager /new; working conversation reset to BASE")
            return ManagerTurn("reply", "Контекст MANAGER сброшен до BASE.")
        ask = self.chat.ask if ask is None else ask
        broker = self.delegations
        task_controller = self.task_controller
        if broker is None and task_controller is None:
            answer = ask(text)
            return ManagerTurn("reply", answer) if answer.strip() else ManagerTurn("silent")
        if broker is not None:
            broker.begin_turn()
        if task_controller is not None:
            task_controller.begin_turn()
        try:
            answer = ask(text)
            while broker is not None and (pending := broker.take_pending()):
                if not is_session_active():
                    LOGGER.info("Native delegation skipped after client release")
                    return ManagerTurn("silent")
                results: list[dict] = []
                for item in pending:
                    if not is_session_active():
                        LOGGER.info("Native delegation stopped after client release")
                        return ManagerTurn("silent")
                    LOGGER.info("native-delegation START id=%s agent=%s",
                                item.call_id, item.agent_id)
                    LOGGER.info("MANAGER -> %s %r", item.agent_id.upper(), item.task)
                    try:
                        outcome = self.agents.run(item.task, item.agent_id)
                        status_code = (outcome.status_code
                                       if outcome.state is AgentState.FREE
                                       else outcome.status_code or 1)
                        ok = status_code == 0
                        result_text = outcome.text
                    except Exception as exc:
                        LOGGER.exception("Native agent delegation failed: %s", item.agent_id)
                        ok, result_text, status_code = False, str(exc), 1
                    LOGGER.info("%s -> MANAGER ok=%s text=%r",
                                item.agent_id.upper(), ok, result_text)
                    LOGGER.info("native-delegation FINISH id=%s agent=%s ok=%s",
                                item.call_id, item.agent_id, ok)
                    if ok and not result_text.strip():
                        # A successful silent completion needs no user reply.
                        continue
                    results.append({
                        "call_id": item.call_id,
                        "agent_id": item.agent_id,
                        "ok": ok, "status_code": status_code,
                        "result": result_text[:4096],
                    })
                if not is_session_active() or not results:
                    return ManagerTurn("silent")
                # Separate user-role control message: the prior manager
                # tool response only said QUEUED, never claimed success.
                payload = json.dumps(
                    {"kind": "agent_results", "results": results},
                    ensure_ascii=False, separators=(",", ":"),
                )
                LOGGER.info("native-delegation REPORT to manager count=%d", len(results))
                LOGGER.info("SYSTEM -> MANAGER %r", payload)
                answer = ask(payload)
            return ManagerTurn("reply", answer) if answer.strip() else ManagerTurn("silent")
        finally:
            if task_controller is not None:
                task_controller.finish_turn()
            if broker is not None:
                broker.finish_turn()

    def agent_status(self) -> list[dict[str, object]]:
        return self.agents.status()

    def run_agent(self, agent_id: str, task: str) -> AgentOutcome:
        if self._closed:
            raise RuntimeError("Manager is closed")
        return self.agents.run(task, agent_id)

    def run_agent_slice(self, agent_id: str, text: str, *, final: bool) -> AgentOutcome:
        if self._closed:
            raise RuntimeError("Manager is closed")
        return self.agents.run_slice(agent_id, text, final=final)

    def abort_agent_slices(self, agent_id: str) -> None:
        if not self._closed:
            self.agents.abort_slices(agent_id)

    def release_session(self, session_id: str) -> None:
        if not self._closed:
            # Do not reuse the last owner's dialogue in a new session.
            self.chat.new_dialogue()
            self._working_kv_tokens = getattr(
                self.chat, "working_kv_tokens", self.base_kv_tokens,
            )
            LOGGER.info("Native manager session released; BASE clone restored")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.agents.close()
        finally:
            try:
                try:
                    self.reset_voice()
                finally:
                    self.chat.close()
            finally:
                try:
                    self.engine.close()
                finally:
                    for resource in self.tool_resources:
                        resource.close()
