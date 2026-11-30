"""Native VOICE protocol, independent chat lifetime and serialized IPC."""
from __future__ import annotations

import json
from pathlib import Path
import socket
import tempfile
import threading
import unittest

from agent_core_tools.server import CoreServer
from orchestration_tools.manager import NativeManager


class FakeConversation:
    def __init__(self):
        self.history = []
        self.closed = False

    def close(self):
        self.closed = True


class FakeChat:
    base_kv_tokens = 123
    working_kv_tokens = 123

    def __init__(self):
        self.human = FakeConversation()
        self.clones = []

    def fork_dialogue(self):
        clone = FakeConversation()
        self.clones.append(clone)
        return clone

    def ask(self, text, *, conversation=None, on_chunk=None):
        target = self.human if conversation is None else conversation
        target.history.append(text)
        result = "/".join(target.history)
        if on_chunk is not None:
            on_chunk(result[:1])
            on_chunk(result[1:])
        return result

    def new_dialogue(self):
        self.human.history.clear()

    def close(self):
        self.human.close()


class FakeEngine:
    def close(self):
        pass


class NativeVoiceManagerTests(unittest.TestCase):
    def setUp(self):
        self.chat = FakeChat()
        self.manager = NativeManager(self.chat, FakeEngine(), model_name="fake")
        self.addCleanup(self.manager.close)

    def voice(self, text):
        chunks = []
        turn, opened = self.manager.respond_voice(text, lambda: True, chunks.append)
        return turn.text, opened, chunks

    def test_one_shot_voice_does_not_change_human_history(self):
        self.manager.respond("human", "secret")
        self.assertEqual(self.voice("one"), ("one", False, ["o", "ne"]))
        self.assertTrue(self.chat.clones[0].closed)
        self.assertEqual(self.voice("two"), ("two", False, ["t", "wo"]))
        self.assertEqual(self.chat.human.history, ["secret"])
        self.assertEqual(self.manager.respond("human", "next").text, "secret/next")

    def test_explicit_chat_mode_preserves_only_voice_context(self):
        self.assertTrue(self.voice("Чат")[1])
        self.assertEqual(self.voice("one")[:2], ("one", True))
        self.manager.release_session("human")
        self.assertEqual(self.voice("two")[:2], ("one/two", True))
        self.assertFalse(self.voice("Конец чата")[1])
        self.assertTrue(self.chat.clones[0].closed)
        self.assertEqual(self.voice("three")[:2], ("three", False))

    def test_long_voice_chat_command(self):
        self.assertTrue(self.voice("Начало чата.")[1])
        self.assertEqual(self.voice("one")[:2], ("one", True))
        self.assertEqual(self.voice("two")[:2], ("one/two", True))
        self.assertFalse(self.voice("Конец чата")[1])

    def test_voice_timeout_is_silent_and_does_not_change_tui_context(self):
        self.manager.respond("human", "secret")
        self.voice("начало чата")
        self.voice("one")
        self.assertEqual(self.voice("/voice-timeout"), ("", False, []))
        self.assertEqual(self.chat.clones[0].history, ["one"])
        self.assertTrue(self.chat.clones[0].closed)
        self.assertEqual(self.voice("new")[:2], ("new", False))
        self.assertEqual(self.chat.human.history, ["secret"])

    def test_inactive_voice_discards_chat(self):
        self.voice("чат")
        self.voice("one")
        turn, opened = self.manager.respond_voice("two", lambda: False, lambda _: None)
        self.assertEqual(turn.kind, "silent")
        self.assertFalse(opened)
        self.assertTrue(self.chat.clones[0].closed)


class NativeVoiceIpcTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.chat = FakeChat()
        self.manager = NativeManager(self.chat, FakeEngine(), model_name="fake")
        self.server = CoreServer(Path(tmp.name) / "native.sock", manager=self.manager,
                                 outbox_path=Path(tmp.name) / "outbox.sqlite3")
        self.server.start()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.shutdown)

    def shutdown(self):
        self.server.close()
        self.thread.join(2)
        self.assertFalse(self.thread.is_alive())

    def connect(self):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(3)
        sock.connect(str(self.server.path))
        self.addCleanup(sock.close)
        reader = sock.makefile("r", encoding="utf-8")
        self.addCleanup(reader.close)
        return sock, reader

    @staticmethod
    def send(sock, message):
        sock.sendall((json.dumps(message, ensure_ascii=False) + "\n").encode())

    @staticmethod
    def read(reader):
        return json.loads(reader.readline())

    def test_voice_without_acquire_and_concurrent_tui_owner(self):
        tui, tr = self.connect()
        self.send(tui, {"type": "acquire", "client": "tui"})
        self.assertEqual(self.read(tr)["type"], "acquired")
        self.send(tui, {"type": "user", "text": "tui history"})
        self.assertEqual([self.read(tr)["type"] for _ in range(3)],
                         ["accepted", "reply", "completed"])

        sock, reader = self.connect()
        self.send(sock, {"type": "voice", "client": "voice", "text": "hello"})
        accepted = self.read(reader)
        self.assertEqual(accepted["type"], "voice_accepted")
        chunks = [self.read(reader), self.read(reader)]
        self.assertEqual([item["type"] for item in chunks], ["voice_chunk", "voice_chunk"])
        self.assertEqual("".join(item["text"] for item in chunks), "hello")
        completed = self.read(reader)
        self.assertEqual(completed["type"], "completed")
        self.assertEqual(completed["request_id"], accepted["request_id"])
        self.assertEqual(completed["text"], "hello")
        self.assertFalse(completed["chat_open"])
        self.send(tui, {"type": "who"})
        self.assertEqual(self.read(tr)["owner"], "tui")
        self.assertEqual(self.chat.human.history, ["tui history"])


if __name__ == "__main__":
    unittest.main()
