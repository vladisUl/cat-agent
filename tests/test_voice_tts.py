from __future__ import annotations

import importlib.util
import time
import unittest
from unittest.mock import MagicMock, Mock, patch

from litert_agent.voice_numbers import normalize_silero_numbers
from litert_agent.voice_tts import (
    StreamingTTSPlayer,
    SileroVoice,
    PCMChunk,
    normalize_tts_text,
    WAKE_BEEP_FREQUENCY_HZ,
    WAKE_BEEP_SAMPLE_RATE,
    WAKE_BEEP_SECONDS,
    _wake_beep_pcm,
    _chat_timeout_beep_pcm,
    CHAT_TIMEOUT_BEEP_GAP_SECONDS,
    play_chat_timeout_beep,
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


@unittest.skipUnless(importlib.util.find_spec("num2words"), "Silero num2words dependency missing")
class SileroNumberNormalizationTest(unittest.TestCase):
    def test_sensor_values(self):
        cases = {
            "−5 °C": "минус пять градусов Цельсия",
            "+1°C": "плюс один градус Цельсия",
            "24,5 °C": "двадцать четыре целых пять десятых градуса Цельсия",
            "-0.05 °C": "минус ноль целых пять сотых градуса Цельсия",
            "21.1°C": "двадцать одна целая одна десятая градуса Цельсия",
            "51%": "пятьдесят один процент",
            "22 %": "двадцать два процента",
            "11%": "одиннадцать процентов",
            "100%": "сто процентов",
            "0%": "ноль процентов",
            "760 мм рт. ст.": "семьсот шестьдесят миллиметров ртутного столба.",
            "1013 hPa": "одна тысяча тринадцать гектопаскалей",
            "2 м/с": "два метра в секунду",
            "400 ppm": "четыреста частей на миллион",
            "Температура 2°, влажность 60%.": "Температура два градуса, влажность шестьдесят процентов.",
            "24.5": "двадцать четыре целых пять десятых",
            "Привет!": "Привет!",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(normalize_silero_numbers(source), expected)

    def test_silero_receives_words_not_digits(self):
        torch = Mock()
        torch.get_num_threads.return_value = 2
        model = Mock()
        model.apply_tts.side_effect = RuntimeError("stop after observing input")
        voice = SileroVoice(model, torch, speaker="baya", sample_rate=24000, threads=2)
        with self.assertRaisesRegex(RuntimeError, "stop after observing input"):
            list(voice.synthesize("51%"))
        model.apply_tts.assert_called_once_with(
            text="пятьдесят один процент", speaker="baya", sample_rate=24000,
        )


class SileroVoiceTest(unittest.TestCase):
    def make_voice(self):
        torch = Mock()
        torch.get_num_threads.return_value = 8
        model = Mock()
        voice = SileroVoice(model, torch, speaker="baya", sample_rate=24000, threads=2)
        return voice, model, torch

    def test_synthesis_converts_pcm_and_restores_threads(self):
        voice, model, torch = self.make_voice()
        audio = MagicMock()
        model.apply_tts.return_value = audio
        array = (audio.detach().clamp(-1, 1) * 32767).short().cpu().contiguous().numpy()
        array.astype.return_value.tobytes.return_value = b"\x00\x80\xff\x7f"
        chunks = list(voice.synthesize("Привет!"))
        self.assertEqual(chunks, [PCMChunk(b"\x00\x80\xff\x7f", 24000)])
        model.apply_tts.assert_called_once_with(text="Привет!", speaker="baya", sample_rate=24000)
        array.astype.assert_called_once_with("<i2", copy=False)
        self.assertEqual([call.args for call in torch.set_num_threads.call_args_list],
                         [(2,), (8,)])

    def test_synthesis_error_restores_threads(self):
        voice, model, torch = self.make_voice()
        model.apply_tts.side_effect = RuntimeError("failed")
        with self.assertRaisesRegex(RuntimeError, "failed"):
            list(voice.synthesize("Привет!"))
        self.assertEqual([call.args for call in torch.set_num_threads.call_args_list],
                         [(2,), (8,)])


class WakeBeepTest(unittest.TestCase):
    def test_pcm_has_expected_duration_and_audio(self) -> None:
        pcm = _wake_beep_pcm()
        expected_frames = round(WAKE_BEEP_SAMPLE_RATE * WAKE_BEEP_SECONDS)

        self.assertEqual(len(pcm), expected_frames * 2)
        self.assertNotEqual(pcm, b"\x00" * len(pcm))
        self.assertEqual(WAKE_BEEP_FREQUENCY_HZ, 784.0)
        self.assertEqual(WAKE_BEEP_SECONDS, 0.10)

    @patch("litert_agent.voice_tts.subprocess.run")
    def test_chat_timeout_plays_three_identical_beeps_with_silent_gaps(self, run_mock):
        beep = _wake_beep_pcm()
        gap = b"\x00" * (2 * round(WAKE_BEEP_SAMPLE_RATE * CHAT_TIMEOUT_BEEP_GAP_SECONDS))
        expected = beep + gap + beep + gap + beep
        self.assertEqual(_chat_timeout_beep_pcm(), expected)
        play_chat_timeout_beep()
        run_mock.assert_called_once()
        self.assertEqual(run_mock.call_args.kwargs["input"], expected)

    @patch("litert_agent.voice_tts.subprocess.run")
    def test_playback_uses_one_aplay_call(self, run_mock) -> None:
        play_wake_beep()

        run_mock.assert_called_once()
        pcm = run_mock.call_args.kwargs["input"]
        self.assertEqual(pcm, _wake_beep_pcm())


if __name__ == "__main__":
    unittest.main()
