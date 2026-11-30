"""Isolated tests: no LiteRT native library, running MQTT broker or model needed."""

from __future__ import annotations

import inspect
import json
import subprocess
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from litert_agent_tools.clone import ConversationCloneError, clone_conversation
from litert_agent_tools.conversation import (
    InvalidUserTextError, NativeConversationChat, ToolExecutionLedger,
    _last_decode_tokens, response_text,
)
from litert_agent_tools.mqtt_tools import create_mqtt_tools
from litert_agent_tools.native_patch.enable_prefill import CHANGES, change_source


class MqttToolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.config_dir = Path(self.temp.name)
        reference = Path(__file__).resolve().parents[1] / "config"
        for filename in ("mqtt.json", "mqtt_tools.json"):
            (self.config_dir / filename).write_text(
                (reference / filename).read_text(encoding="utf-8"), encoding="utf-8")
        config_path = self.config_dir / "mqtt.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["servers"]["old_server"] = "localhost"
        config["port"] = 1884
        config["timeout"] = 3
        config_path.write_text(json.dumps(config), encoding="utf-8")
        self.tools = create_mqtt_tools(self.config_dir)
        self.tools_by_name = {tool.__name__: tool for tool in self.tools}

    def test_tools_are_zero_arg_and_named_for_model(self):
        definitions = json.loads(
            (self.config_dir / "mqtt_tools.json").read_text(encoding="utf-8")
        )["tools"]
        self.assertEqual([tool.__name__ for tool in self.tools],
                         [entry["name"] for entry in definitions])
        self.assertEqual([tool.__doc__ for tool in self.tools],
                         [entry["description"] for entry in definitions])
        self.assertTrue(all(not inspect.signature(tool).parameters
                            for tool in self.tools))

    def test_reads_exact_topic_and_normalizes_payload(self):
        names = (
            "get_outdoor_weather", "get_home_climate",
            "get_aquarium_temperature", "get_freezer_temperature",
        )
        payloads = [
            {"temperature": 16.75, "humidity": 60.2},
            {"temperature": 23, "humidity": 41},
            {"temperature": 27.1},
            {"temperature": -18.5},
        ]
        definitions = {
            entry["name"]: entry
            for entry in json.loads(
                (self.config_dir / "mqtt_tools.json").read_text(encoding="utf-8")
            )["tools"]
        }
        with patch(
            "litert_agent_tools.mqtt_tools.subprocess.run",
            side_effect=[
                subprocess.CompletedProcess([], 0, json.dumps(p), "")
                for p in payloads
            ],
        ) as run:
            results = [self.tools_by_name[name]() for name in names]
        self.assertTrue(all(r["ok"] for r in results))
        self.assertEqual(results[0]["humidity_percent"], 60.2)
        self.assertEqual(results[2]["temperature_c"], 27.1)
        self.assertEqual(results[3]["temperature_c"], -18.5)
        self.assertEqual(run.call_count, len(names))
        for name, call in zip(names, run.call_args_list):
            cmd = call.args[0]
            self.assertEqual(cmd[cmd.index("-t") + 1], definitions[name]["topic"])
            self.assertEqual(cmd[cmd.index("-h") + 1], "localhost")
            self.assertEqual(cmd[cmd.index("-W") + 1], "3")
            self.assertNotIn("shell", call.kwargs)

    def test_empty_bad_missing_and_invalid_measurements(self):
        for payload in ("", "[]", "{}", '{"temperature":true,"humidity":60}',
                        '{"temperature":20,"humidity":105}', "not json"):
            with self.subTest(payload=payload), patch(
                "litert_agent_tools.mqtt_tools.subprocess.run",
                return_value=subprocess.CompletedProcess([], 0, payload, ""),
            ):
                self.assertFalse(self.tools_by_name["get_outdoor_weather"]()["ok"])

    def test_logs_real_tool_call_and_mqtt_result(self):
        with patch(
            "litert_agent_tools.mqtt_tools.subprocess.run",
            return_value=subprocess.CompletedProcess([], 0, '{"temperature":24.66,"humidity":26.24}', ""),
        ), self.assertLogs("litert_agent_tools.mqtt_tools", level="INFO") as captured:
            result = self.tools_by_name["get_home_climate"]()
        self.assertTrue(result["ok"])
        self.assertIn("native-tool CALL name=get_home_climate args={}", captured.output[0])
        self.assertNotIn("topic=", captured.output[0])
        self.assertIn("native-tool RESULT name=get_home_climate", captured.output[1])
        self.assertIn("24.66", captured.output[1])
        self.assertIn("26.24", captured.output[1])

    def test_missing_mqtt_binary_and_timeout(self):
        for error in (FileNotFoundError(), subprocess.TimeoutExpired(["mosquitto_sub"], 3)):
            with patch("litert_agent_tools.mqtt_tools.subprocess.run", side_effect=error):
                self.assertFalse(self.tools_by_name["get_outdoor_weather"]()["ok"])

    def test_nonzero_exit_is_reported(self):
        with patch(
            "litert_agent_tools.mqtt_tools.subprocess.run",
            return_value=subprocess.CompletedProcess([], 27, "", "Timed out"),
        ):
            result = self.tools_by_name["get_outdoor_weather"]()
        self.assertFalse(result["ok"])
        self.assertIn("27", result["error"])

    def test_config_validation(self):
        path = self.config_dir / "mqtt.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        for key, value in (("port", 0), ("timeout", 0), ("servers", {})):
            with self.subTest(key=key):
                invalid = dict(original)
                invalid[key] = value
                path.write_text(json.dumps(invalid), encoding="utf-8")
                with self.assertRaises(ValueError):
                    create_mqtt_tools(self.config_dir)

    def test_new_tool_and_new_server_need_no_python_changes(self):
        path = self.config_dir / "mqtt_tools.json"
        spec = json.loads(path.read_text(encoding="utf-8"))
        spec["tools"].append({
            "name": "test_added_motion_sensor", "description": "Read motion",
            "server": "new_server", "topic": "zigbee2mqtt/motion",
            "fields": {"occupancy": "motion"},
            "validation": {"occupancy": {"type": "boolean"}},
        })
        path.write_text(json.dumps(spec), encoding="utf-8")
        functions = create_mqtt_tools(self.config_dir)
        self.assertEqual(len(functions), len(self.tools) + 1)
        self.assertEqual(functions[-1].__name__, "test_added_motion_sensor")
        self.assertEqual(functions[-1].__doc__, "Read motion")
        with patch("litert_agent_tools.mqtt_tools.subprocess.run",
                   return_value=subprocess.CompletedProcess([], 0, '{"occupancy":true}', "")) as run:
            self.assertEqual(functions[-1](), {"ok": True, "motion": True})
        self.assertEqual(run.call_args.args[0][2], "192.168.0.140")

    def test_malformed_tool_config_rejected(self):
        path = self.config_dir / "mqtt_tools.json"
        spec = json.loads(path.read_text(encoding="utf-8"))
        original = spec["tools"][0]
        for change in (
            {"name": "bad-name"},
            {"server": "missing"},
            {"fields": {"x": "same", "y": "same"}},
            {"validation": {"unknown": {"type": "number"}}},
        ):
            with self.subTest(change=change):
                path.write_text(json.dumps({"tools": [dict(original, **change)]}),
                                encoding="utf-8")
                with self.assertRaises(ValueError):
                    create_mqtt_tools(self.config_dir)


class StubConversation:
    def __init__(self, messages, tools):
        self.messages = list(messages)
        self.tools = tools
        self.closed = False
        self.calls = []
        self.token_count = 0

    def clone(self):
        clone = StubConversation(self.messages, self.tools)
        clone.calls = list(self.calls)
        clone.token_count = self.token_count
        return clone

    def send_message(self, question):
        self.calls.append(question)
        self.token_count += len(question) + 8
        self.messages.append({"role": "user", "content": question})
        text = f"answer: {question}"
        self.messages.append({"role": "assistant", "content": text})
        return {"role": "assistant", "content": [{"type": "text", "text": text}]}

    def close(self):
        self.closed = True


class StubEngine:
    def __init__(self):
        self.base = None
        self.options = None

    def create_conversation(self, **kwargs):
        self.options = kwargs
        self.base = StubConversation(kwargs["messages"], kwargs["tools"])
        return self.base


class WarmStubConversation(StubConversation):
    def __init__(self, messages, tools, *, tokens=275):
        super().__init__(messages, tools)
        self.token_count = tokens

    def clone(self):
        result = WarmStubConversation(self.messages, self.tools, tokens=self.token_count)
        result.calls = list(self.calls)
        return result

    def get_benchmark_info(self):
        return SimpleNamespace(last_prefill_token_count=7)


class WarmStubEngine:
    def __init__(self, tokens=275):
        self.tokens = tokens
        self.base = None
        self.prefill_requested = False

    def create_conversation(self, *, messages, tools, automatic_tool_calling,
                            prefill_preface_on_init=False, **kwargs):
        self.prefill_requested = prefill_preface_on_init
        self.base = WarmStubConversation(messages, tools, tokens=self.tokens)
        return self.base


class DecodeDiagnosticsTests(unittest.TestCase):
    def test_decode_token_counter_is_read_only_and_optional(self):
        class Stub:
            def get_benchmark_info(self):
                return SimpleNamespace(last_decode_token_count=1)
        class NoInfo:
            pass
        self.assertEqual(_last_decode_tokens(Stub()), 1)
        self.assertIsNone(_last_decode_tokens(NoInfo()))


class ConversationTests(unittest.TestCase):
    def test_agent_1_prompt_covers_service_warm_without_tools(self):
        prompt = (Path(__file__).resolve().parents[1] / "tests/fixtures/prompts_tools/agent_1.md").read_text(encoding="utf-8")
        self.assertIn("служебный вход warm", prompt)
        self.assertIn("без обращения к инструментам", prompt)

    def test_voice_stream_uses_independent_clone_and_only_assistant_text(self):
        engine = StubEngine()
        with NativeConversationChat(engine, "TEMP PROMPT", []) as chat:
            voice = chat.fork_dialogue()
            try:
                chunks = [
                    {"role": "assistant", "content": [{"type": "text", "text": "Первая. "}]},
                    {"role": "tool", "content": [{"type": "text", "text": "secret"}]},
                    {"role": "assistant", "tool_calls": [{"function": {"name": "tool"}}]},
                    {"role": "assistant", "channels": {"analysis": "hidden"},
                     "content": [{"type": "text", "text": "Вторая."}]},
                ]
                fragments = []
                with patch.object(voice, "send_message_async", create=True, return_value=iter(chunks)) as send:
                    self.assertEqual(chat.ask("voice", conversation=voice, on_chunk=fragments.append),
                                     "Первая. Вторая.")
                    send.assert_called_once_with("voice")
                self.assertEqual(fragments, ["Первая. ", "Вторая."])
                self.assertEqual(chat._working.calls, ["warm"])
                self.assertFalse(chat._tool_ledger.active)
            finally:
                voice.close()

    def test_base_clone_reset_history_and_cleanup(self):
        engine = StubEngine()
        with NativeConversationChat(engine, "TEMP PROMPT", ["tool"]) as chat:
            self.assertTrue(engine.options["automatic_tool_calling"])
            self.assertEqual(engine.base.messages[0]["content"], "TEMP PROMPT")
            self.assertTrue(chat.base_prefilled)
            self.assertEqual(engine.base.calls, ["warm"])
            self.assertEqual(chat.base_warm_reply, "answer: warm")
            self.assertGreater(chat.base_kv_tokens, 0)
            self.assertEqual(chat._working.token_count, chat.base_kv_tokens)
            self.assertEqual(chat.ask("first"), "answer: first")
            first = chat._working
            self.assertEqual(chat.ask("second"), "answer: second")
            chat.new_dialogue()
            self.assertTrue(first.closed)
            self.assertEqual(chat._working.calls, ["warm"])
            self.assertEqual(chat._working.token_count, chat.base_kv_tokens)
            self.assertEqual(chat.ask("third"), "answer: third")
            self.assertEqual(engine.base.calls, ["warm"])
        self.assertTrue(engine.base.closed)

    def test_fork_two_working_dialogues_without_changing_base(self):
        engine = StubEngine()
        with NativeConversationChat(engine, "TEMP PROMPT", ["tool"]) as chat:
            base_length = chat.base_kv_tokens
            a = chat._working
            b = chat.fork_dialogue()
            try:
                self.assertIsNot(a, b)
                self.assertEqual(chat.working_kv_tokens, base_length)
                self.assertEqual(b.token_count, base_length)
                self.assertEqual(chat.base_resident_kv_tokens, base_length)
                chat.ask("A only")
                a_after = chat.working_kv_tokens
                self.assertEqual(b.token_count, base_length)
                self.assertEqual(response_text(b.send_message("B only")), "answer: B only")
                b_after = b.token_count
                self.assertEqual(chat.working_kv_tokens, a_after)
                chat.ask("A again")
                self.assertEqual(b.token_count, b_after)
                self.assertEqual(chat.base_resident_kv_tokens, base_length)
                self.assertEqual(a.calls, ["warm", "A only", "A again"])
                self.assertEqual(b.calls, ["warm", "B only"])
                self.assertEqual(engine.base.calls, ["warm"])
            finally:
                b.close()
            self.assertTrue(b.closed)
            self.assertFalse(a.closed)
        self.assertTrue(a.closed)

    def test_fork_closed_dialogue_rejected(self):
        engine = StubEngine()
        chat = NativeConversationChat(engine, "TEMP PROMPT", [])
        chat.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            chat.fork_dialogue()

    def test_stock_litert_warm_turn_and_kv_inheritance(self):
        engine = WarmStubEngine(tokens=0)
        with self.assertLogs("litert_agent_tools.conversation", level="INFO") as events:
            with NativeConversationChat(engine, "TEMP PROMPT", ["tool"], warm_message="warm") as chat:
                self.assertFalse(engine.prefill_requested)
                self.assertTrue(chat.base_prefilled)
                self.assertEqual(engine.base.calls, ["warm"])
                self.assertEqual(chat.base_warm_reply, "answer: warm")
                warm_tokens = chat.base_kv_tokens
                self.assertEqual(warm_tokens, 12)
                self.assertEqual(chat._working.token_count, warm_tokens)
                self.assertEqual(chat.ask("test"), "answer: test")
                chat.new_dialogue()
                self.assertEqual(chat._working.token_count, warm_tokens)
                self.assertEqual(engine.base.calls, ["warm"])
        logs = "\n".join(events.output)
        self.assertIn("BASE-WARM message='warm' response='answer: warm'", logs)
        self.assertIn("kv_before=0 kv_after=12", logs)
        self.assertIn("BASE-CLONE kv_tokens=12 expected=12", logs)
        self.assertIn("last_prefill_tokens=7", logs)

    def test_warm_rejects_missing_native_kv(self):
        engine = WarmStubEngine(tokens=0)
        with patch.object(WarmStubConversation, "send_message",
                          return_value={"role": "assistant", "content": "OK"}):
            with self.assertRaisesRegex(RuntimeError, "missing or empty"):
                NativeConversationChat(engine, "TEMP PROMPT", [])
        self.assertTrue(engine.base.closed)

    def test_warm_rejects_kv_that_does_not_increase(self):
        engine = WarmStubEngine(tokens=275)
        with patch.object(WarmStubConversation, "send_message",
                          return_value={"role": "assistant", "content": "OK"}):
            with self.assertRaisesRegex(RuntimeError, "did not increase"):
                NativeConversationChat(engine, "TEMP PROMPT", [])
        self.assertTrue(engine.base.closed)

    def test_warm_rejects_empty_reply(self):
        engine = WarmStubEngine(tokens=0)
        with patch.object(WarmStubConversation, "send_message",
                          return_value={"role": "assistant", "content": " "}):
            with self.assertRaisesRegex(RuntimeError, "empty assistant reply"):
                NativeConversationChat(engine, "TEMP PROMPT", [])
        self.assertTrue(engine.base.closed)

    def test_warm_exception_does_not_clone_and_closes_base(self):
        engine = WarmStubEngine(tokens=0)
        with patch.object(WarmStubConversation, "send_message",
                          side_effect=RuntimeError("native failure")):
            with patch("litert_agent_tools.conversation.clone_conversation") as cloned:
                with self.assertRaisesRegex(RuntimeError, "native failure"):
                    NativeConversationChat(engine, "TEMP PROMPT", [])
        cloned.assert_not_called()
        self.assertTrue(engine.base.closed)

    def test_warm_rejects_clone_with_missing_kv(self):
        engine = WarmStubEngine(tokens=275)
        with patch("litert_agent_tools.conversation.clone_conversation",
                   return_value=WarmStubConversation([], [], tokens=0)) as cloned:
            with self.assertRaisesRegex(RuntimeError, "does not match warmed BASE"):
                NativeConversationChat(engine, "TEMP PROMPT", [])
        self.assertEqual(cloned.call_count, 1)
        self.assertTrue(engine.base.closed)

    def test_warm_message_can_be_custom_without_an_ok_reply_requirement(self):
        engine = StubEngine()
        with NativeConversationChat(engine, "TEMP PROMPT", [], warm_message="startup") as chat:
            self.assertEqual(engine.base.calls, ["startup"])
            self.assertEqual(chat.base_warm_reply, "answer: startup")
            self.assertTrue(chat.base_prefilled)

    def test_reset_clone_error_does_not_destroy_active_dialogue(self):
        engine = StubEngine()
        with NativeConversationChat(engine, "temporary", []) as chat:
            current = chat._working
            with patch("litert_agent_tools.conversation.clone_conversation", side_effect=RuntimeError("clone failed")):
                with self.assertRaisesRegex(RuntimeError, "clone failed"):
                    chat.new_dialogue()
            self.assertIs(chat._working, current)
            self.assertFalse(current.closed)

    def test_invalid_unicode_is_rejected_before_native_call_without_reset(self):
        engine = StubEngine()
        with NativeConversationChat(engine, "TEMP PROMPT", []) as chat:
            resident = chat._working
            tokens = resident.token_count
            calls = list(resident.calls)
            for question in (
                "выполни " + chr(0xDCD1) + "shell ls",
                "bad" + chr(0xD800),
                "bad" + chr(0xDFFF),
            ):
                with self.subTest(question=repr(question)), self.assertRaisesRegex(
                    InvalidUserTextError, "Invalid Unicode U+"
                ):
                    chat.ask(question)
                self.assertIs(chat._working, resident)
                self.assertFalse(resident.closed)
                self.assertEqual(resident.calls, calls)
                self.assertEqual(resident.token_count, tokens)
            self.assertEqual(chat.ask("выполни shell ls"), "answer: выполни shell ls")

    def test_invalid_input_and_response_shapes(self):
        engine = StubEngine()
        with self.assertRaises(ValueError):
            NativeConversationChat(engine, " ", [])
        with self.assertRaises(ValueError):
            NativeConversationChat(engine, "temp", [], warm_message=" ")
        with NativeConversationChat(engine, "temp", []) as chat:
            with self.assertRaises(ValueError):
                chat.ask(" ")
        self.assertEqual(response_text({"content": "hello"}), "hello")
        self.assertEqual(response_text({"content": ["a", {"type": "text", "text": "b"}]}), "ab")
        self.assertEqual(response_text({"content": [{"type": "text", "text": "A"},
                                                     {"type": "other", "text": "B"}]}), "A")


class CloneAdapterTests(unittest.TestCase):
    def test_uses_python_clone_method(self):
        source = SimpleNamespace(clone=Mock(return_value="python-clone"))
        self.assertEqual(clone_conversation(source), "python-clone")
        source.clone.assert_called_once_with()

    def test_does_not_use_legacy_native_pointer(self):
        native_clone = Mock(return_value=8675)
        source = SimpleNamespace(
            _ptr=123, _lib=SimpleNamespace(litert_lm_conversation_clone=native_clone)
        )
        with self.assertRaisesRegex(ConversationCloneError, "0.19.0"):
            clone_conversation(source)
        native_clone.assert_not_called()

    def test_missing_or_noncallable_python_method_is_rejected(self):
        for source in (SimpleNamespace(), SimpleNamespace(clone=None)):
            with self.subTest(source=source):
                with self.assertRaisesRegex(ConversationCloneError, "Conversation.clone"):
                    clone_conversation(source)

    def test_python_clone_failure_is_propagated(self):
        source = SimpleNamespace(clone=Mock(side_effect=RuntimeError("clone failed")))
        with self.assertRaisesRegex(RuntimeError, "clone failed"):
            clone_conversation(source)
        source.clone.assert_called_once_with()

    def test_python_clone_must_return_a_conversation(self):
        with self.assertRaisesRegex(ConversationCloneError, "returned None"):
            clone_conversation(SimpleNamespace(clone=lambda: None))


class NativeSourcePatchTests(unittest.TestCase):
    def test_patch_is_checked_and_idempotent(self):
        with tempfile.TemporaryDirectory() as dirname:
            root = Path(dirname)
            for relative, changes in CHANGES.items():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("\n".join(before for before, _ in changes), encoding="utf-8")
            before = (root / "c/conversation.cc").read_text(encoding="utf-8")
            status = change_source(root, check=True)
            self.assertTrue(all(line.startswith("PATCH") for line in status))
            self.assertEqual((root / "c/conversation.cc").read_text(encoding="utf-8"), before)
            change_source(root, check=False)
            self.assertTrue(all(line.startswith("OK") for line in change_source(root, check=False)))
            self.assertIn("SetPrefillPrefaceOnInit", (root / "c/conversation.cc").read_text(encoding="utf-8"))
            self.assertIn("prefill_preface_on_init: bool = False",
                          (root / "python/litert_lm/engine.py").read_text(encoding="utf-8"))


class NativeExecutionStatusTests(unittest.TestCase):
    def test_tool_status_is_independent_from_model_text(self):
        import inspect
        ledger = ToolExecutionLedger()

        def test_tool(command: str) -> dict:
            """Test native tool with one typed argument."""
            return {"ok": command != "fail", "exit_code": 1 if command == "fail" else 0}

        wrapped = ledger.wrap(test_tool)
        self.assertEqual(wrapped.__name__, "test_tool")
        self.assertEqual(inspect.signature(wrapped), inspect.signature(test_tool, eval_str=True))
        self.assertEqual(ledger.wrap("test-sentinel"), "test-sentinel")
        wrapped("fail")  # Warmup, not a task execution.
        self.assertEqual(ledger.calls, 0)
        ledger.active = True
        wrapped("success")
        self.assertEqual(ledger.calls, 1)
        self.assertEqual(ledger.status_code, 0)
        wrapped("fail")
        self.assertEqual(ledger.calls, 2)
        self.assertEqual(ledger.status_code, 1)
        ledger.active = False

    def test_chat_tracks_real_tool_calls_with_empty_model_output(self):
        class CallingConversation(StubConversation):
            def clone(self):
                fresh = CallingConversation(self.messages, self.tools)
                fresh.calls = list(self.calls)
                fresh.token_count = self.token_count
                return fresh

            def send_message(self, question):
                if question == "warm":
                    return super().send_message(question)
                self.calls.append(question)
                self.token_count += 10
                self.tools[0](question)
                return {"role": "assistant", "content": ""}

        class CallingEngine:
            def create_conversation(self, **kwargs):
                return CallingConversation(kwargs["messages"], kwargs["tools"])

        def write_file(command: str) -> dict:
            """Mock side effect that returns a result without model text."""
            return {"ok": command == "good"}

        with NativeConversationChat(CallingEngine(), "Test", [write_file]) as chat:
            self.assertEqual(chat.ask("good"), "")
            self.assertEqual(chat.execution_status_code, 0)
            self.assertEqual(chat.execution_tool_calls, 1)
            chat.new_dialogue()
            self.assertEqual(chat.ask("bad"), "")
            self.assertEqual(chat.execution_status_code, 1)
            self.assertEqual(chat.execution_tool_calls, 1)

    def test_native_agent_accepts_empty_reply_and_reports_status(self):
        from orchestration_tools.agents import AgentState, NativeAgent

        class FakeChat:
            base_kv_tokens = 100
            working_kv_tokens = 150
            execution_status_code = 0
            resets = 0

            def ask(self, task):
                self.working_kv_tokens += 10
                return ""

            def new_dialogue(self):
                self.resets += 1

        chat = FakeChat()
        agent = NativeAgent("agent_1", chat)
        result = agent.run("Запиши результат и ничего не сообщай")
        self.assertEqual(result.status_code, 0)
        self.assertEqual(result.state, AgentState.FREE)
        self.assertEqual(result.text, "")
        self.assertEqual(chat.resets, 1)
        chat.execution_status_code = 1
        failure = agent.run("Вызови инструмент с ошибкой")
        self.assertEqual(failure.status_code, 1)
        self.assertEqual(failure.state, AgentState.FAILED)
        self.assertEqual(chat.resets, 2)


if __name__ == "__main__":
    unittest.main()
