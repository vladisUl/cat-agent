from __future__ import annotations

import time
import unittest
from unittest.mock import patch

from litert_agent.voice_tts import (
    StreamingTTSPlayer,
    normalize_tts_text,
    WAKE_BEEP_FREQUENCY_HZ,
    WAKE_BEEP_SAMPLE_RATE,
    WAKE_BEEP_SECONDS,
    _wake_beep_pcm,
    play_wake_beep,
)


class NormalizeTtsTest(unittest.TestCase):
    def test_markdown_and_plain_text(self) -> None:
        cases = [
            ("**Температура**", "Температура"),
            ("*Важно*", "Важно"),
            ("## Прогноз погоды", "Прогноз погоды"),
            ("- Первый пункт", "Первый пункт"),
            ("`temperature`", "temperature"),
            ("~~Старый текст~~", "Старый текст"),
            ("[Источник](https://example.org/a(b))", "Источник"),
            ("**Начало", "Начало"),
            ("конец**", "конец"),
            ("sample_rate и __важно__", "sample_rate и важно"),
            ("```python\nprint(1)\n```", "print(1)"),
            (" -15 °C\n1. Пункт", "-15 °C 1. Пункт"),
            ("***", ""),
            ("> Цитата\n+ Пункт", "Цитата Пункт"),
            ("  один\n два  ", "один два"),
            ("a_b_c", "a_b_c"),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(normalize_tts_text(source), expected)

    def test_submit_cleans_each_fragment_before_queueing(self) -> None:
        player = StreamingTTSPlayer(None, time.monotonic())
        player.submit("**Первая часть")
        player.submit("вторая часть**")
        player.submit("***")
        self.assertEqual(player._queue.get_nowait(), "Первая часть")
        self.assertEqual(player._queue.get_nowait(), "вторая часть")
        self.assertTrue(player._queue.empty())


class WakeBeepTest(unittest.TestCase):
    def test_pcm_has_expected_duration_and_audio(self) -> None:
        pcm = _wake_beep_pcm()
        expected_frames = round(WAKE_BEEP_SAMPLE_RATE * WAKE_BEEP_SECONDS)

        self.assertEqual(len(pcm), expected_frames * 2)
        self.assertNotEqual(pcm, b"\x00" * len(pcm))
        self.assertEqual(WAKE_BEEP_FREQUENCY_HZ, 784.0)
        self.assertEqual(WAKE_BEEP_SECONDS, 0.10)

    @patch("litert_agent.voice_tts.subprocess.run")
    def test_playback_uses_one_aplay_call(self, run_mock) -> None:
        play_wake_beep()

        run_mock.assert_called_once()
        pcm = run_mock.call_args.kwargs["input"]
        self.assertEqual(pcm, _wake_beep_pcm())


if __name__ == "__main__":
    unittest.main()
