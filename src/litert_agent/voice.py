from __future__ import annotations

from collections import deque
import errno
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import socket
import time
from typing import Any
import wave

from .core_server import DEFAULT_CORE_SOCKET
from .voice_stream import ManagerVoiceStream, TextFragmenter
from .voice_tts import SileroVoice, StreamingTTSPlayer, play_chat_timeout_beep, play_wake_beep


VOSK_MODEL_PATH = Path(
    os.environ.get("CAT_AGENT_VOSK_MODEL", "/opt/vosk/vosk-model")
)
PIPER_MODEL_PATH = Path(
    os.environ.get(
        "CAT_AGENT_PIPER_MODEL",
        "/opt/piper/voices/ru_RU-irina-medium.onnx",
    )
)
CORE_SOCKET = Path(
    os.environ.get("CAT_AGENT_CORE_SOCKET", str(DEFAULT_CORE_SOCKET))
)
COMMAND_WAV_PATH = Path(
    os.environ.get("CAT_AGENT_COMMAND_WAV", "/tmp/cat_agent_voice_command.wav")
)

GIGAAM_MODEL_NAME = os.environ.get("CAT_AGENT_GIGAAM_MODEL", "e2e_ctc")
AUDIO_DEVICE = os.environ.get("CAT_AGENT_AUDIO_DEVICE", "plughw:0,2")
WAKE_WORDS = {"гена"}

SAMPLE_RATE = 16_000
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2
PERIOD_FRAMES = 800
ALSA_PERIODS = 8
NO_COMMAND_TIMEOUT_SECONDS = 7.0
MAX_COMMAND_SECONDS = 20.0
CHAT_IDLE_TIMEOUT_SECONDS = 60.0
CHAT_PREROLL_SECONDS = 2.0


def _require_path(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{description} не найден: {path}")


def _json_text(raw_json: str, field: str) -> str:
    try:
        value = json.loads(raw_json).get(field, "")
    except (json.JSONDecodeError, AttributeError):
        return ""
    if not isinstance(value, str):
        return ""
    return value.strip().lower()


def _make_wake_recognizer(vosk_module: Any, model: Any) -> Any:
    grammar = json.dumps([*sorted(WAKE_WORDS), "[unk]"], ensure_ascii=False)
    return vosk_module.KaldiRecognizer(model, SAMPLE_RATE, grammar)


def _make_command_recognizer(vosk_module: Any, model: Any) -> Any:
    return vosk_module.KaldiRecognizer(model, SAMPLE_RATE)


def _open_microphone(alsaaudio_module: Any) -> Any:
    return alsaaudio_module.PCM(
        type=alsaaudio_module.PCM_CAPTURE,
        mode=alsaaudio_module.PCM_NORMAL,
        device=AUDIO_DEVICE,
        channels=CHANNELS,
        rate=SAMPLE_RATE,
        format=alsaaudio_module.PCM_FORMAT_S16_LE,
        periodsize=PERIOD_FRAMES,
        periods=ALSA_PERIODS,
    )


def _open_command_wav(path: Path) -> wave.Wave_write:
    wav = wave.open(str(path), "wb")
    wav.setnchannels(CHANNELS)
    wav.setsampwidth(SAMPLE_WIDTH_BYTES)
    wav.setframerate(SAMPLE_RATE)
    return wav


def _gigaam_text(result: Any) -> str:
    if isinstance(result, str):
        return result.strip()
    text = getattr(result, "text", None)
    if isinstance(text, str):
        return text.strip()
    return str(result).strip()


def _transcribe_command(gigaam_model: Any, wav_path: Path) -> str:
    started = time.monotonic()
    result = gigaam_model.transcribe(str(wav_path))
    text = _gigaam_text(result)
    elapsed = time.monotonic() - started
    print(f"GIGAAM_TIME: {elapsed:.3f} с")
    return text


def _send_json(sock: socket.socket, payload: dict[str, object]) -> None:
    data = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )
    sock.sendall(data)


@dataclass(frozen=True)
class VoiceTurnResult:
    text: str = ""
    chat_open: bool = False


def _run_core_voice_turn(user_text: str, tts_voice: Any) -> VoiceTurnResult:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    reader = None
    started = time.monotonic()
    stream = ManagerVoiceStream()
    fragmenter = TextFragmenter()
    speaker = StreamingTTSPlayer(tts_voice, started)
    speaker_started = False
    streamed_visible = False

    def submit_speech(text: str) -> None:
        nonlocal speaker_started
        if not text:
            return
        for fragment in fragmenter.feed(text):
            if not speaker_started:
                speaker.start()
                speaker_started = True
            speaker.submit(fragment)

    try:
        sock.settimeout(float(os.getenv("CAT_AGENT_VOICE_RESPONSE_TIMEOUT", "300")))
        sock.connect(str(CORE_SOCKET))
        reader = sock.makefile("r", encoding="utf-8", newline="\n")
        _send_json(
            sock,
            {
                "type": "voice",
                "client": "voice",
                "text": user_text,
            },
        )

        for raw in reader:
            line = raw.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                print(f"CORE_BAD_JSON: {line!r}")
                continue
            if not isinstance(item, dict):
                continue

            kind = str(item.get("type", ""))

            if kind == "voice_accepted":
                continue

            if kind == "busy":
                print(f"CORE_BUSY: {item.get('owner', '')}")
                return VoiceTurnResult()

            if kind == "voice_chunk":
                # Native Conversation emits assistant text directly, without
                # the legacy ASK/REPLY or /work protocol.
                visible = item.get("text", "")
                if isinstance(visible, str) and visible:
                    streamed_visible = True
                    submit_speech(visible)
                continue

            if kind == "model_event" and item.get("label") == "manager":
                event = str(item.get("event", ""))
                payload = str(item.get("payload", ""))
                if event == "decode_start":
                    stream.decode_start()
                    continue
                if event != "chunk":
                    continue

                visible = stream.feed_chunk(payload)
                if not visible:
                    continue

                streamed_visible = True
                submit_speech(visible)
                continue

            if kind == "completed":
                final_text = str(item.get("text", "")).strip()

                if final_text and not streamed_visible:
                    submit_speech(final_text)

                for fragment in fragmenter.finish():
                    if not speaker_started:
                        speaker.start()
                        speaker_started = True
                    speaker.submit(fragment)

                return VoiceTurnResult(final_text, bool(item.get("chat_open", False)))

            if kind == "error":
                raise RuntimeError(str(item.get("error", "CORE error")))

        raise RuntimeError("CORE закрыл voice-соединение до ответа")

    finally:
        playback_error = None
        if speaker_started:
            try:
                speaker.finish()
            except Exception as exc:
                playback_error = exc
        if reader is not None:
            try:
                reader.close()
            except OSError:
                pass
        try:
            sock.close()
        except OSError:
            pass
        if playback_error is not None:
            raise playback_error


def _run_loop(
    alsaaudio_module: Any,
    vosk_module: Any,
    vosk_model: Any,
    gigaam_model: Any,
    tts_voice: Any,
) -> None:
    wake_recognizer = _make_wake_recognizer(vosk_module, vosk_model)
    command_recognizer: Any | None = None

    pcm = _open_microphone(alsaaudio_module)
    print(f"ALSA_READY: {AUDIO_DEVICE}, {SAMPLE_RATE} Гц, mono S16_LE")

    chat_open = False
    state = "wait_wake"
    command_wav: wave.Wave_write | None = None
    command_started_at = 0.0
    speech_started = False
    speech_started_at = 0.0
    command_bytes = 0
    chat_preroll: deque[bytes] = deque(maxlen=max(1, round(
        CHAT_PREROLL_SECONDS * SAMPLE_RATE / PERIOD_FRAMES
    )))

    try:
        while True:
            try:
                frames, data = pcm.read()
            except alsaaudio_module.ALSAAudioError as exc:
                print(f"ALSA_ERROR: {exc}")
                pcm.close()
                time.sleep(0.2)
                pcm = _open_microphone(alsaaudio_module)
                print("ALSA_REOPENED")
                continue

            if frames == -errno.EPIPE:
                print("ALSA_OVERRUN")
                continue
            if frames < 0:
                print(f"ALSA_READ_ERROR: frames={frames}")
                continue
            if frames == 0 or not data:
                continue

            if state == "wait_wake":
                endpoint = wake_recognizer.AcceptWaveform(data)
                if not endpoint:
                    continue

                wake_text = _json_text(wake_recognizer.Result(), "text")
                if wake_text not in WAKE_WORDS:
                    continue

                # The acknowledgement tone is the user's cue to start speaking.
                # Reopen capture first so ALSA is already available when the cue
                # is heard; never reopen it after the beep.
                pcm.close()
                pcm = _open_microphone(alsaaudio_module)
                try:
                    play_wake_beep()
                except Exception as exc:
                    print(f"WAKE_BEEP_ERROR: {type(exc).__name__}: {exc}")

                command_recognizer = _make_command_recognizer(vosk_module, vosk_model)
                command_wav = _open_command_wav(COMMAND_WAV_PATH)
                command_started_at = time.monotonic()
                speech_started = False
                speech_started_at = 0.0
                command_bytes = 0
                chat_preroll.clear()
                state = "wait_command"
                continue

            assert command_recognizer is not None
            assert command_wav is not None

            # Do not send up to 60 seconds of leading silence to GigaAM.
            # Retain a short pre-roll so Vosk's speech onset detection does
            # not cut off the beginning of a chat utterance.
            waiting_for_chat_speech = chat_open and not speech_started
            if waiting_for_chat_speech:
                chat_preroll.append(data)
            else:
                command_wav.writeframesraw(data)
                command_bytes += len(data)

            endpoint = command_recognizer.AcceptWaveform(data)
            command_ready = False
            cancelled = False
            chat_timed_out = False
            was_speaking = speech_started

            if endpoint:
                full_text = _json_text(command_recognizer.Result(), "text")
                if full_text:
                    speech_started = True
                    command_ready = True
                else:
                    print("SILENCE_ENDPOINT")
            else:
                partial = _json_text(command_recognizer.PartialResult(), "partial")
                if partial:
                    speech_started = True

            now = time.monotonic()
            if speech_started and not was_speaking:
                speech_started_at = now
                if waiting_for_chat_speech:
                    for block in chat_preroll:
                        command_wav.writeframesraw(block)
                        command_bytes += len(block)
                    chat_preroll.clear()

            elapsed = now - command_started_at
            idle_limit = CHAT_IDLE_TIMEOUT_SECONDS if chat_open else NO_COMMAND_TIMEOUT_SECONDS
            if not speech_started and elapsed >= idle_limit:
                if chat_open:
                    chat_timed_out = True
                    print(f"CHAT_TIMEOUT: {elapsed:.3f} с")
                else:
                    print(f"NO_COMMAND: {elapsed:.3f} с")
                cancelled = True
            elif (speech_started or not chat_open) and (
                now - speech_started_at if chat_open else elapsed
            ) >= MAX_COMMAND_SECONDS:
                print(f"COMMAND_TIMEOUT: {now - speech_started_at if chat_open else elapsed:.3f} с")
                cancelled = True

            if not command_ready and not cancelled:
                continue

            command_wav.close()
            command_wav = None
            duration = command_bytes / (SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH_BYTES)

            if chat_timed_out:
                # The local mode closes immediately. The cue is played before
                # any scheduler wait, with capture stopped to avoid self-trigger.
                chat_open = False
                COMMAND_WAV_PATH.unlink(missing_ok=True)
                chat_preroll.clear()
                pcm.close()
                try:
                    play_chat_timeout_beep()
                except Exception as exc:
                    print(f"CHAT_TIMEOUT_BEEP_ERROR: {type(exc).__name__}: {exc}")
                try:
                    turn = _run_core_voice_turn("/voice-timeout", tts_voice)
                    if turn.chat_open:
                        raise RuntimeError("CORE did not close the voice chat")
                except Exception as exc:
                    print(f"CHAT_RESET_ERROR: {type(exc).__name__}: {exc}")
                pcm = _open_microphone(alsaaudio_module)
                print("CHAT_CLOSED: idle timeout")
            elif cancelled:
                COMMAND_WAV_PATH.unlink(missing_ok=True)
                print("CANCELLED")
            else:
                print(f"AUDIO_READY: {COMMAND_WAV_PATH} duration={duration:.3f} с")

                # Keep the proven behaviour: close capture during heavy STT/agent/TTS
                # processing and reopen ALSA with an empty buffer afterwards.
                pcm.close()
                try:
                    user_text = _transcribe_command(gigaam_model, COMMAND_WAV_PATH)
                    if user_text:
                        turn = _run_core_voice_turn(user_text, tts_voice)
                        chat_open = turn.chat_open
                    else:
                        print("SKIP_CORE: GigaAM вернула пустой текст")
                except Exception as exc:
                    chat_open = False
                    print(f"PROCESSING_ERROR: {type(exc).__name__}: {exc}")

                pcm = _open_microphone(alsaaudio_module)
                print("ALSA_RESUMED")

            wake_recognizer = _make_wake_recognizer(vosk_module, vosk_model)
            if chat_open:
                command_recognizer = _make_command_recognizer(vosk_module, vosk_model)
                command_wav = _open_command_wav(COMMAND_WAV_PATH)
                command_started_at = time.monotonic()
                speech_started = False
                speech_started_at = 0.0
                command_bytes = 0
                chat_preroll.clear()
                state = "wait_command"
                print("CHAT_LISTENING")
            else:
                command_recognizer = None
                state = "wait_wake"

    finally:
        if command_wav is not None:
            command_wav.close()
        pcm.close()


def _load_tts_voice() -> Any:
    backend = os.environ.get("CAT_AGENT_TTS_BACKEND", "piper")
    if backend == "piper":
        from piper import PiperVoice

        _require_path(PIPER_MODEL_PATH, "Модель Piper")
        started = time.monotonic()
        print(f"INIT_PIPER: {PIPER_MODEL_PATH}...")
        voice = PiperVoice.load(str(PIPER_MODEL_PATH))
        print(f"PIPER_READY: {time.monotonic() - started:.3f} с")
        return voice
    if backend == "silero":
        model_path = Path(os.environ.get("CAT_AGENT_SILERO_MODEL", "/opt/silero/v5_6_ru.pt"))
        speaker = os.environ.get("CAT_AGENT_SILERO_SPEAKER", "baya")
        sample_rate = int(os.environ.get("CAT_AGENT_SILERO_SAMPLE_RATE", "24000"))
        threads = int(os.environ.get("CAT_AGENT_SILERO_THREADS", "2"))
        _require_path(model_path, "Модель Silero")
        started = time.monotonic()
        print(f"INIT_SILERO: {model_path}, {speaker}, {sample_rate} Hz, threads={threads}")
        voice = SileroVoice.load(model_path, speaker=speaker, sample_rate=sample_rate, threads=threads)
        print(f"SILERO_READY: {time.monotonic() - started:.3f} с (including warmup)")
        return voice
    raise ValueError(f"Unknown TTS backend: {backend!r}")


def main() -> None:
    import alsaaudio
    import gigaam
    import vosk

    _require_path(VOSK_MODEL_PATH, "Модель Vosk")
    if shutil.which("aplay") is None:
        raise FileNotFoundError("Команда aplay не найдена")

    vosk.SetLogLevel(-1)

    started = time.monotonic()
    print("INIT_VOSK...")
    vosk_model = vosk.Model(str(VOSK_MODEL_PATH))
    print(f"VOSK_READY: {time.monotonic() - started:.3f} с")

    started = time.monotonic()
    print(f"INIT_GIGAAM: {GIGAAM_MODEL_NAME}...")
    gigaam_model = gigaam.load_model(GIGAAM_MODEL_NAME)
    print(f"GIGAAM_READY: {time.monotonic() - started:.3f} с")

    tts_voice = _load_tts_voice()

    print(f"CORE_SOCKET: {CORE_SOCKET}")
    _run_loop(
        alsaaudio,
        vosk,
        vosk_model,
        gigaam_model,
        tts_voice,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nSTOP")
    except Exception as exc:
        print(f"FATAL: {type(exc).__name__}: {exc}")
        raise
