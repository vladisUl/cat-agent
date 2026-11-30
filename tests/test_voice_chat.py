import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch
from litert_agent import voice


class VoiceChatTest(unittest.TestCase):
    def test_three_turn_chat_requires_only_one_wake_word(self):
        wake = Mock()
        wake.AcceptWaveform.return_value = True
        wake.Result.return_value = json.dumps({"text": "гена"})
        command = Mock()
        command.AcceptWaveform.return_value = True
        command.Result.return_value = json.dumps({"text": "речь"})
        pcm = Mock()
        pcm.read.side_effect = [(800, b"\0" * 1600)] * 4 + [KeyboardInterrupt()]
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(voice, "COMMAND_WAV_PATH", Path(temp) / "command.wav"), \
             patch.object(voice, "_open_microphone", return_value=pcm), \
             patch.object(voice, "_make_wake_recognizer", return_value=wake), \
             patch.object(voice, "_make_command_recognizer", return_value=command), \
             patch.object(voice, "play_wake_beep") as beep, \
             patch.object(voice, "_transcribe_command", side_effect=["Чат", "температура", "Конец чата"]), \
             patch.object(voice, "_run_core_voice_turn", side_effect=[
                 voice.VoiceTurnResult("Чат создан", True),
                 voice.VoiceTurnResult("20 градусов", True),
                 voice.VoiceTurnResult("Чат закрыт", False),
             ]) as run:
            with self.assertRaises(KeyboardInterrupt):
                voice._run_loop(SimpleNamespace(ALSAAudioError=RuntimeError), None, None, None, None)
            self.assertEqual(wake.AcceptWaveform.call_count, 1)
            self.assertEqual(beep.call_count, 1)
            self.assertEqual([call.args[0] for call in run.call_args_list], ["Чат", "температура", "Конец чата"])

    def test_idle_chat_times_out_at_60_seconds_and_returns_to_wake(self):
        wake = Mock()
        wake.AcceptWaveform.return_value = True
        wake.Result.return_value = json.dumps({"text": "гена"})
        command = Mock()
        command.AcceptWaveform.side_effect = [True, False, False, False]
        command.Result.return_value = json.dumps({"text": "начало чата"})
        command.PartialResult.return_value = json.dumps({"partial": ""})
        pcm = Mock()
        clock = [0.0]
        timestamps = iter([0.0, 1.0, 8.0, 22.0, 61.0, 62.0])

        def read():
            try:
                clock[0] = next(timestamps)
            except StopIteration:
                raise KeyboardInterrupt
            return 800, b"\0" * 1600

        pcm.read.side_effect = read
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(voice, "COMMAND_WAV_PATH", Path(temp) / "command.wav"), \
             patch.object(voice.time, "monotonic", side_effect=lambda: clock[0]), \
             patch.object(voice, "_open_microphone", return_value=pcm), \
             patch.object(voice, "_make_wake_recognizer", return_value=wake), \
             patch.object(voice, "_make_command_recognizer", return_value=command), \
             patch.object(voice, "play_wake_beep") as beep, \
             patch.object(voice, "play_chat_timeout_beep") as timeout_beep, \
             patch.object(voice, "_transcribe_command", return_value="Начало чата") as stt, \
             patch.object(voice, "_run_core_voice_turn", side_effect=[
                 voice.VoiceTurnResult("Чат открыт", True),
                 voice.VoiceTurnResult("", False),
             ]) as run:
            with self.assertRaises(KeyboardInterrupt):
                voice._run_loop(SimpleNamespace(ALSAAudioError=RuntimeError), None, None, None, None)
        self.assertEqual([call.args[0] for call in run.call_args_list],
                         ["Начало чата", "/voice-timeout"])
        stt.assert_called_once()
        timeout_beep.assert_called_once()
        self.assertEqual(beep.call_count, 2)

    def test_chat_speech_near_idle_deadline_has_its_own_command_timer(self):
        wake = Mock()
        wake.AcceptWaveform.return_value = True
        wake.Result.return_value = json.dumps({"text": "гена"})
        command = Mock()
        command.AcceptWaveform.side_effect = [True, False, False, False, True]
        command.Result.side_effect = [
            json.dumps({"text": "начало чата"}), json.dumps({"text": "вопрос"}),
        ]
        command.PartialResult.side_effect = [
            json.dumps({"partial": ""}), json.dumps({"partial": "вопрос"}),
            json.dumps({"partial": "вопрос продолжается"}),
        ]
        pcm = Mock()
        clock = [0.0]
        timestamps = iter([0.0, 1.0, 30.0, 60.0, 62.0, 64.0])

        def read():
            try:
                clock[0] = next(timestamps)
            except StopIteration:
                raise KeyboardInterrupt
            return 800, b"\0" * 1600

        pcm.read.side_effect = read
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(voice, "COMMAND_WAV_PATH", Path(temp) / "command.wav"), \
             patch.object(voice.time, "monotonic", side_effect=lambda: clock[0]), \
             patch.object(voice, "_open_microphone", return_value=pcm), \
             patch.object(voice, "_make_wake_recognizer", return_value=wake), \
             patch.object(voice, "_make_command_recognizer", return_value=command), \
             patch.object(voice, "play_wake_beep"), \
             patch.object(voice, "play_chat_timeout_beep") as timeout_beep, \
             patch.object(voice, "_transcribe_command", side_effect=["Начало чата", "вопрос"]), \
             patch.object(voice, "_run_core_voice_turn", side_effect=[
                 voice.VoiceTurnResult("Чат открыт", True),
                 voice.VoiceTurnResult("ответ", True),
             ]) as run:
            with self.assertRaises(KeyboardInterrupt):
                voice._run_loop(SimpleNamespace(ALSAAudioError=RuntimeError), None, None, None, None)
        self.assertEqual([call.args[0] for call in run.call_args_list],
                         ["Начало чата", "вопрос"])
        timeout_beep.assert_not_called()

    def test_wake_reopens_capture_before_beep(self):
        events = []
        wake = Mock()
        wake.AcceptWaveform.return_value = True
        wake.Result.return_value = json.dumps({"text": "гена"})
        command = Mock()

        first_pcm = Mock()
        first_pcm.read.return_value = (800, b"\0" * 1600)
        first_pcm.close.side_effect = lambda: events.append("close")

        second_pcm = Mock()
        second_pcm.read.side_effect = KeyboardInterrupt()
        second_pcm.close.side_effect = lambda: events.append("final-close")

        captures = iter([first_pcm, second_pcm])

        def open_microphone(_alsa):
            events.append("open")
            return next(captures)

        def beep():
            events.append("beep")

        with tempfile.TemporaryDirectory() as temp, \
             patch.object(voice, "COMMAND_WAV_PATH", Path(temp) / "command.wav"), \
             patch.object(voice, "_open_microphone", side_effect=open_microphone), \
             patch.object(voice, "_make_wake_recognizer", return_value=wake), \
             patch.object(voice, "_make_command_recognizer", return_value=command), \
             patch.object(voice, "play_wake_beep", side_effect=beep):
            with self.assertRaises(KeyboardInterrupt):
                voice._run_loop(SimpleNamespace(ALSAAudioError=RuntimeError), None, None, None, None)

        self.assertEqual(events[:4], ["open", "close", "open", "beep"])
