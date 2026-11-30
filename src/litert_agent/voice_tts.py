from __future__ import annotations

from array import array
from dataclasses import dataclass
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
from typing import Any

from .voice_numbers import normalize_silero_numbers


_TTS_STOP = object()
TTS_TAIL_SILENCE_SECONDS = 0.50
POST_TTS_GUARD_SECONDS = 0.10
APLAY_DEVICE = os.environ.get("VLAD_APLAY_DEVICE", "").strip()

WAKE_BEEP_FREQUENCY_HZ = 784.0
WAKE_BEEP_SECONDS = 0.10
WAKE_BEEP_SAMPLE_RATE = 24_000
WAKE_BEEP_AMPLITUDE = 0.12
CHAT_TIMEOUT_BEEP_GAP_SECONDS = 0.10


def _wake_beep_pcm() -> bytes:
    frame_count = round(WAKE_BEEP_SAMPLE_RATE * WAKE_BEEP_SECONDS)
    peak = int(32767 * WAKE_BEEP_AMPLITUDE)
    samples = array("h")

    for frame in range(frame_count):
        phase = 2.0 * math.pi * WAKE_BEEP_FREQUENCY_HZ * frame / WAKE_BEEP_SAMPLE_RATE
        samples.append(round(peak * math.sin(phase)))

    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def _wake_aplay_command() -> list[str]:
    command = ["aplay", "-q"]
    if APLAY_DEVICE:
        command.extend(["-D", APLAY_DEVICE])
    command.extend(
        [
            "-t",
            "raw",
            "-f",
            "S16_LE",
            "-r",
            str(WAKE_BEEP_SAMPLE_RATE),
            "-c",
            "1",
        ]
    )
    return command


def play_wake_beep() -> None:
    subprocess.run(
        _wake_aplay_command(),
        input=_wake_beep_pcm(),
        check=True,
    )


def _chat_timeout_beep_pcm() -> bytes:
    beep = _wake_beep_pcm()
    gap = b"\x00" * (2 * round(WAKE_BEEP_SAMPLE_RATE * CHAT_TIMEOUT_BEEP_GAP_SECONDS))
    return gap.join((beep, beep, beep))


def play_chat_timeout_beep() -> None:
    subprocess.run(
        _wake_aplay_command(),
        input=_chat_timeout_beep_pcm(),
        check=True,
    )


def normalize_tts_text(text: str) -> str:
    """Remove common Markdown from a speech fragment, not the model reply."""
    # Keep the spoken label, not the URL or image syntax.
    text = re.sub(r"!?\[([^\]\n]+)\]\((?:[^()\n]|\([^()\n]*\))*\)", r"\1", text)
    # Remove code-fence lines (including their optional language identifier).
    text = re.sub(r"(?m)^[ \t]*(?:`{3,}|~{3,})[ \t]*[\w.+#-]*[ \t]*$", "", text)
    text = re.sub(r"(?m)^[ \t]*(?:#{1,6}[ \t]+|>[ \t]*|[-+][ \t]+)", "", text)
    text = re.sub(r"(?m)^[ \t]*(?:-{3,}|_{3,})[ \t]*$", "", text)
    # Preserve underscores inside identifiers such as sample_rate.
    text = re.sub(r"(?<!\w)_{1,2}(?=\S)|(?<=\S)_{1,2}(?!\w)", "", text)
    # Paired markers can straddle independently queued speech fragments.
    text = re.sub(r"\*+|`+|~{2,}", "", text)
    return " ".join(text.split())


@dataclass(frozen=True, slots=True)
class PCMChunk:
    audio_int16_bytes: bytes
    sample_rate: int
    sample_width: int = 2
    sample_channels: int = 1


class SileroVoice:
    """Adapt Silero to the audio chunk interface shared with Piper."""

    def __init__(self, model: Any, torch_module: Any, *, speaker: str,
                 sample_rate: int, threads: int) -> None:
        if sample_rate not in {8000, 24000, 48000}:
            raise ValueError("Unsupported Silero sample rate")
        if threads < 1:
            raise ValueError("Silero threads must be positive")
        self._model = model
        self._torch = torch_module
        self.speaker = speaker
        self.sample_rate = sample_rate
        self.threads = threads

    @classmethod
    def load(cls, path, *, speaker: str, sample_rate: int, threads: int):
        # Only the Silero backend needs this dependency. Load the local,
        # trusted model package once, and discard one silent warmup result.
        import torch
        # Fail at startup rather than silently dropping digits during speech.
        import num2words  # noqa: F401

        model = torch.package.PackageImporter(str(path)).load_pickle("tts_models", "model")
        model.to(torch.device("cpu"))
        voice = cls(model, torch, speaker=speaker, sample_rate=sample_rate, threads=threads)
        list(voice.synthesize("Готова к работе."))
        return voice

    def synthesize(self, text: str):
        # GigaAM uses PyTorch in this same process, but STT and TTS never
        # overlap. Restore its intra-op thread setting after each fragment.
        torch = self._torch
        previous = torch.get_num_threads()
        if previous != self.threads:
            torch.set_num_threads(self.threads)
        try:
            audio = self._model.apply_tts(
                text=normalize_silero_numbers(text), speaker=self.speaker,
                sample_rate=self.sample_rate,
            )
            pcm = (audio.detach().clamp(-1, 1) * 32767).short().cpu().contiguous().numpy()
            raw = pcm.astype("<i2", copy=False).tobytes()
        finally:
            if previous != self.threads:
                torch.set_num_threads(previous)
        if raw:
            yield PCMChunk(raw, self.sample_rate)


class StreamingTTSPlayer:
    """Stream TTS fragments through one persistent aplay process."""

    def __init__(self, tts_voice: Any, response_started_at: float) -> None:
        self._voice = tts_voice
        self._response_started_at = response_started_at
        self._queue: queue.Queue[object] = queue.Queue()
        self._thread = threading.Thread(
            target=self._worker,
            name="tts-stream",
            daemon=True,
        )
        self._error: BaseException | None = None
        self._first_audio_at: float | None = None
        self._playback_finished_at: float | None = None
        self._fragment_count = 0
        self._fragment_chars: list[int] = []

    def start(self) -> None:
        self._thread.start()

    def submit(self, text: str) -> None:
        fragment = normalize_tts_text(text)
        if fragment:
            self._queue.put(fragment)

    def finish(self) -> None:
        self._queue.put(_TTS_STOP)
        self._thread.join()

        if self._error is not None:
            raise RuntimeError(f"Ошибка потокового TTS: {self._error}") from self._error

        if self._first_audio_at is None:
            print("SKIP_TTS: пустой ответ")
            return

        print(f"TTS_FRAGMENTS: {self._fragment_count}")
        print("TTS_FRAGMENT_CHARS: " + ", ".join(map(str, self._fragment_chars)))
        print(f"VOICE_FIRST: {self._first_audio_at - self._response_started_at:.3f} с")
        if self._playback_finished_at is not None:
            print(
                "VOICE_TOTAL: "
                f"{self._playback_finished_at - self._response_started_at:.3f} с"
            )

    def _open_aplay(self, sample_rate: int, channels: int) -> subprocess.Popen[bytes]:
        command = ["aplay", "-q"]
        if APLAY_DEVICE:
            command.extend(["-D", APLAY_DEVICE])

        command.extend(
            [
                "-t",
                "raw",
                "-f",
                "S16_LE",
                "-r",
                str(sample_rate),
                "-c",
                str(channels),
            ]
        )

        process = subprocess.Popen(command, stdin=subprocess.PIPE, bufsize=0)
        if process.stdin is None:
            raise RuntimeError("Не удалось открыть stdin процесса aplay")
        return process

    def _worker(self) -> None:
        process: subprocess.Popen[bytes] | None = None
        audio_format: tuple[int, int, int] | None = None

        try:
            while True:
                item = self._queue.get()
                if item is _TTS_STOP:
                    break

                assert isinstance(item, str)
                self._fragment_count += 1
                self._fragment_chars.append(len(item))

                for audio_chunk in self._voice.synthesize(item):
                    audio = audio_chunk.audio_int16_bytes
                    if not audio:
                        continue

                    current_format = (
                        int(audio_chunk.sample_rate),
                        int(audio_chunk.sample_width),
                        int(audio_chunk.sample_channels),
                    )
                    sample_rate, sample_width, channels = current_format

                    if sample_width != 2:
                        raise RuntimeError(
                            f"TTS вернул sample_width={sample_width}, ожидалось 2"
                        )

                    if process is None:
                        process = self._open_aplay(sample_rate, channels)
                        audio_format = current_format
                    elif current_format != audio_format:
                        raise RuntimeError(
                            "TTS изменил формат PCM внутри одного ответа: "
                            f"{audio_format} -> {current_format}"
                        )

                    if self._first_audio_at is None:
                        self._first_audio_at = time.monotonic()

                    assert process.stdin is not None
                    process.stdin.write(audio)

            if process is not None:
                assert process.stdin is not None
                assert audio_format is not None
                sample_rate, sample_width, channels = audio_format

                tail_frames = round(sample_rate * TTS_TAIL_SILENCE_SECONDS)
                tail_bytes = tail_frames * sample_width * channels
                process.stdin.write(b"\x00" * tail_bytes)
                process.stdin.close()

                return_code = process.wait()
                if return_code != 0:
                    raise subprocess.CalledProcessError(return_code, process.args)

                self._playback_finished_at = time.monotonic()
                time.sleep(POST_TTS_GUARD_SECONDS)

        except BaseException as exc:
            self._error = exc
            if process is not None and process.poll() is None:
                try:
                    if process.stdin is not None:
                        process.stdin.close()
                except Exception:
                    pass

                process.terminate()
                try:
                    process.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
