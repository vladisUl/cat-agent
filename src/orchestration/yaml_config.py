from __future__ import annotations

from dataclasses import dataclass
import math
import re
import os
from pathlib import Path
from typing import Any

import yaml

from .mcp_config import McpServerConfig, parse_mcp_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "cat-agent.yaml"


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return value


def _check_keys(section: dict[str, Any], name: str, allowed: set[str]) -> None:
    unknown = set(section) - allowed
    if unknown:
        raise ValueError(f"Unknown {name} option(s): {', '.join(sorted(unknown))}")


def _string(section: dict[str, Any], key: str, name: str) -> str:
    value = section.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}.{key} must be a non-empty string")
    return value.strip()


def _bool(section: dict[str, Any], key: str, name: str) -> bool:
    value = section.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"{name}.{key} must be a boolean")
    return value


def _int(
    section: dict[str, Any],
    key: str,
    name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name}.{key} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name}.{key} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name}.{key} must be <= {maximum}")
    return value


def _number(
    section: dict[str, Any],
    key: str,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}.{key} must be a number")
    result = float(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name}.{key} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name}.{key} must be <= {maximum}")
    return result


@dataclass(frozen=True, slots=True)
class LiteRTProfile:
    model: str
    backend: str
    vision_backend: str
    activation_dtype: str | None
    cpu_threads: int | None
    speculative: bool
    ynnpack: bool
    vulkan_icd_dir: str | None
    d3d12_adapter: str | None


@dataclass(frozen=True, slots=True)
class LiteRTConfig:
    active_profile: str
    profiles: dict[str, LiteRTProfile]
    command_dir: str
    native: dict[str, int | float]

    @property
    def active(self) -> LiteRTProfile:
        return self.profiles[self.active_profile]


@dataclass(frozen=True, slots=True)
class OpenAIRequestConfig:
    extra_body: dict[str, Any]
    omit_fields: tuple[str, ...]
    headers: dict[str, str]


@dataclass(frozen=True, slots=True)
class OpenAIProfile:
    base_url: str
    model: str
    reasoning_effort: str
    readiness: str
    api_key_env: str | None = None
    request: OpenAIRequestConfig | None = None


@dataclass(frozen=True, slots=True)
class OpenAIConfig:
    active_profile: str
    profiles: dict[str, OpenAIProfile]

    @property
    def active(self) -> OpenAIProfile:
        return self.profiles[self.active_profile]


@dataclass(frozen=True, slots=True)
class AgentConfig:
    count: int
    manager_max_steps: int
    agent_max_steps: int
    manager_max_output_tokens: int
    agent_max_output_tokens: int
    temperature: float
    top_p: float


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    workspace: str
    prompt_root: str
    command_timeout: int
    http_timeout: int
    request_retries: int
    retry_delay: float
    max_file_bytes: int

    @property
    def prompt_dir(self) -> str:
        return str(Path(self.prompt_root) / "prompts")

    @property
    def prompts_tools_dir(self) -> str:
        return str(Path(self.prompt_root) / "prompts_tools")


@dataclass(frozen=True, slots=True)
class WebConfig:
    host: str
    http_port: int
    ws_port: int


@dataclass(frozen=True, slots=True)
class VoiceTtsConfig:
    backend: str = "piper"
    silero_model: str = "/opt/silero/v5_6_ru.pt"
    silero_speaker: str = "baya"
    silero_sample_rate: int = 24000
    silero_threads: int = 2


@dataclass(frozen=True, slots=True)
class VoiceConfig:
    wake_words: tuple[str, ...]
    no_command_timeout: float
    max_command_seconds: float
    tts: VoiceTtsConfig = VoiceTtsConfig()


@dataclass(frozen=True, slots=True)
class LoggingConfig:
    level: str


@dataclass(frozen=True, slots=True)
class NotificationsConfig:
    firebase_credentials: str
    firebase_tokens: str
    firebase_title: str
    firebase_channel_id: str
    ttl: int


@dataclass(frozen=True, slots=True)
class AppConfig:
    litert: LiteRTConfig
    openai: OpenAIConfig
    agent: AgentConfig
    runtime: RuntimeConfig
    web: WebConfig
    voice: VoiceConfig
    logging: LoggingConfig
    notifications: NotificationsConfig
    mcp: tuple[McpServerConfig, ...] = ()


def _parse_litert(data: Any) -> LiteRTConfig:
    section = _mapping(data, "litert")
    _check_keys(section, "litert", {"active_profile", "profiles", "command_dir", "native"})
    native = dict(max_context_tokens=4096, max_output_tokens=512,
                  max_tool_calls=12, tool_timeout=180.0,
                  max_tool_result_bytes=2048, temperature=0.0, top_p=1.0)
    supplied = _mapping(section.get('native', {}), 'litert.native')
    _check_keys(supplied, 'litert.native', set(native))
    native.update(supplied)
    for key in ('max_context_tokens', 'max_output_tokens', 'max_tool_calls'):
        _int(native, key, 'litert.native', minimum=1)
    _int(native, 'max_tool_result_bytes', 'litert.native', minimum=256, maximum=65536)
    for key in ('tool_timeout', 'temperature', 'top_p'):
        value = _number(native, key, 'litert.native', minimum=0)
        if not math.isfinite(value):
            raise ValueError(f'litert.native.{key} must be finite')
    if native['tool_timeout'] <= 0 or not 0 < native['top_p'] <= 1:
        raise ValueError('litert.native requires positive timeout and top_p in (0, 1]')
    if native['max_context_tokens'] <= native['max_output_tokens'] + 256:
        raise ValueError('litert.native context must exceed output reserve + 256')
    active_profile = _string(section, "active_profile", "litert")
    command_dir = section.get("command_dir", "/opt/model/bin")
    if (not isinstance(command_dir, str) or not command_dir.strip()
            or not Path(command_dir).is_absolute()):
        raise ValueError("litert.command_dir must be an absolute directory path")
    raw_profiles = _mapping(section.get("profiles"), "litert.profiles")
    if not raw_profiles:
        raise ValueError("litert.profiles must not be empty")

    profiles: dict[str, LiteRTProfile] = {}
    allowed = {
        "model",
        "backend",
        "vision_backend",
        "activation_dtype",
        "cpu_threads",
        "speculative",
        "ynnpack",
        "vulkan_icd_dir",
        "d3d12_adapter",
    }
    for profile_name, raw in raw_profiles.items():
        if not isinstance(profile_name, str) or not profile_name.strip():
            raise ValueError("litert.profiles keys must be non-empty strings")
        name = f"litert.profiles.{profile_name}"
        item = _mapping(raw, name)
        _check_keys(item, name, allowed)
        backend = _string(item, "backend", name).lower()
        if backend not in {"cpu", "gpu"}:
            raise ValueError(f"{name}.backend must be cpu or gpu")
        vision_backend = item.get("vision_backend", "cpu")
        if not isinstance(vision_backend, str) or vision_backend.lower() not in {"none", "cpu", "gpu"}:
            raise ValueError(f"{name}.vision_backend must be none, cpu or gpu")
        vision_backend = vision_backend.lower()

        activation_dtype = item.get("activation_dtype")
        if activation_dtype is not None:
            if not isinstance(activation_dtype, str):
                raise ValueError(f"{name}.activation_dtype must be a string")
            activation_dtype = activation_dtype.strip().lower()
            if activation_dtype not in {"fp32", "fp16", "int16", "int8"}:
                raise ValueError(
                    f"{name}.activation_dtype must be one of fp32, fp16, int16, int8"
                )

        cpu_threads = item.get("cpu_threads")
        if cpu_threads is not None:
            if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or cpu_threads <= 0:
                raise ValueError(f"{name}.cpu_threads must be a positive integer")

        vulkan_icd_dir = item.get("vulkan_icd_dir")
        d3d12_adapter = item.get("d3d12_adapter")
        for key, value in (("vulkan_icd_dir", vulkan_icd_dir),
                           ("d3d12_adapter", d3d12_adapter)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name}.{key} must be a non-empty string")
        if backend != "gpu" and (vulkan_icd_dir is not None or d3d12_adapter is not None):
            raise ValueError(f"{name}: Vulkan/Dozen settings require backend=gpu")
        if vulkan_icd_dir is not None and not Path(vulkan_icd_dir).is_absolute():
            raise ValueError(f"{name}.vulkan_icd_dir must be an absolute path")

        profiles[profile_name] = LiteRTProfile(
            model=_string(item, "model", name),
            backend=backend,
            vision_backend=vision_backend,
            activation_dtype=activation_dtype,
            cpu_threads=cpu_threads,
            speculative=_bool(item, "speculative", name),
            ynnpack=_bool(item, "ynnpack", name),
            vulkan_icd_dir=vulkan_icd_dir.strip() if vulkan_icd_dir else None,
            d3d12_adapter=d3d12_adapter.strip() if d3d12_adapter else None,
        )

    if active_profile not in profiles:
        raise ValueError(f"litert.active_profile references unknown profile {active_profile!r}")
    return LiteRTConfig(active_profile=active_profile, profiles=profiles,
                        command_dir=command_dir, native=native)


def _valid_json_value(value: Any) -> bool:
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_valid_json_value(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _valid_json_value(item)
                   for key, item in value.items())
    return False


def _parse_openai_request(raw: Any, name: str) -> OpenAIRequestConfig:
    item = _mapping(raw, name)
    _check_keys(item, name, {"extra_body", "omit_fields", "headers"})
    extra = _mapping(item.get("extra_body", {}), f"{name}.extra_body")
    protected = {"model", "messages", "stream"}
    if protected.intersection(extra):
        raise ValueError(f"{name}.extra_body cannot replace model, messages or stream")
    if not _valid_json_value(extra):
        raise ValueError(f"{name}.extra_body must contain valid JSON values")

    omitted = item.get("omit_fields", [])
    if not isinstance(omitted, list) or any(
        not isinstance(field, str) or not field.strip() for field in omitted
    ):
        raise ValueError(f"{name}.omit_fields must be a list of strings")
    if protected.intersection(omitted):
        raise ValueError(f"{name}.omit_fields cannot omit model, messages or stream")

    headers = _mapping(item.get("headers", {}), f"{name}.headers")
    for key, value in headers.items():
        if (not isinstance(key, str) or not key.strip()
            or not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{name}.headers must map nonempty names to strings")
        if key.lower() in {"authorization", "content-type", "host"}:
            raise ValueError(f"{name}.headers cannot override {key}")
        if "\r" in key or "\n" in key or "\r" in value or "\n" in value:
            raise ValueError(f"{name}.headers must not contain newlines")
    return OpenAIRequestConfig(dict(extra), tuple(omitted), dict(headers))


def _parse_openai(data: Any) -> OpenAIConfig:
    section = _mapping(data, "openai")
    _check_keys(section, "openai", {"active_profile", "profiles"})
    active_profile = _string(section, "active_profile", "openai")
    raw_profiles = _mapping(section.get("profiles"), "openai.profiles")
    if not raw_profiles:
        raise ValueError("openai.profiles must not be empty")

    profiles: dict[str, OpenAIProfile] = {}
    allowed_keys = {"base_url", "model", "reasoning_effort", "readiness", "api_key_env", "request"}
    allowed_reasoning = {"none", "minimal", "low", "medium", "high", "xhigh"}
    allowed_readiness = {"ollama", "openai", "openai_api"}

    for profile_name, raw in raw_profiles.items():
        if not isinstance(profile_name, str) or not profile_name.strip():
            raise ValueError("openai.profiles keys must be non-empty strings")
        name = f"openai.profiles.{profile_name}"
        item = _mapping(raw, name)
        _check_keys(item, name, allowed_keys)

        reasoning = item.get("reasoning_effort", "none")
        if not isinstance(reasoning, str):
            raise ValueError(f"{name}.reasoning_effort must be a string")
        reasoning = reasoning.strip().lower()
        if reasoning not in allowed_reasoning:
            raise ValueError(
                f"{name}.reasoning_effort must be one of {sorted(allowed_reasoning)}"
            )
        readiness = _string(item, "readiness", name).lower()
        if readiness not in allowed_readiness:
            raise ValueError(
                f"{name}.readiness must be one of {sorted(allowed_readiness)}"
            )

        key_env = item.get("api_key_env")
        if key_env is not None:
            if (not isinstance(key_env, str)
                or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key_env)):
                raise ValueError(f"{name}.api_key_env must be an environment variable name")
        request_config = _parse_openai_request(item.get("request", {}), f"{name}.request")
        profiles[profile_name] = OpenAIProfile(
            base_url=_string(item, "base_url", name).rstrip("/"),
            model=_string(item, "model", name),
            reasoning_effort=reasoning,
            readiness=readiness,
            api_key_env=key_env,
            request=request_config,
        )

    if active_profile not in profiles:
        raise ValueError(f"openai.active_profile references unknown profile {active_profile!r}")
    return OpenAIConfig(active_profile=active_profile, profiles=profiles)


def _parse_agent(data: Any) -> AgentConfig:
    section = _mapping(data, "agent")
    _check_keys(
        section,
        "agent",
        {
            "count",
            "manager_max_steps",
            "agent_max_steps",
            "manager_max_output_tokens",
            "agent_max_output_tokens",
            "temperature",
            "top_p",
        },
    )
    return AgentConfig(
        count=_int(section, "count", "agent", minimum=1),
        manager_max_steps=_int(section, "manager_max_steps", "agent", minimum=1),
        agent_max_steps=_int(section, "agent_max_steps", "agent", minimum=1),
        manager_max_output_tokens=_int(
            section, "manager_max_output_tokens", "agent", minimum=16
        ),
        agent_max_output_tokens=_int(
            section, "agent_max_output_tokens", "agent", minimum=16
        ),
        temperature=_number(section, "temperature", "agent", minimum=0.0, maximum=2.0),
        top_p=_number(section, "top_p", "agent", minimum=0.0, maximum=1.0),
    )


def _parse_runtime(data: Any) -> RuntimeConfig:
    section = _mapping(data, "runtime")
    _check_keys(
        section,
        "runtime",
        {
            "workspace",
            "prompt_root",
            "command_timeout",
            "http_timeout",
            "request_retries",
            "retry_delay",
            "max_file_bytes",
        },
    )
    prompt_root = _string(section, "prompt_root", "runtime")
    if not Path(prompt_root).is_absolute():
        raise ValueError("runtime.prompt_root must be an absolute path")
    return RuntimeConfig(
        workspace=_string(section, "workspace", "runtime"),
        prompt_root=prompt_root,
        command_timeout=_int(section, "command_timeout", "runtime", minimum=1),
        http_timeout=_int(section, "http_timeout", "runtime", minimum=1),
        request_retries=_int(section, "request_retries", "runtime", minimum=0),
        retry_delay=_number(section, "retry_delay", "runtime", minimum=0.0),
        max_file_bytes=_int(section, "max_file_bytes", "runtime", minimum=1),
    )


def _parse_web(data: Any) -> WebConfig:
    section = _mapping(data, "web")
    _check_keys(section, "web", {"host", "http_port", "ws_port"})
    return WebConfig(
        host=_string(section, "host", "web"),
        http_port=_int(section, "http_port", "web", minimum=1, maximum=65535),
        ws_port=_int(section, "ws_port", "web", minimum=1, maximum=65535),
    )


def _parse_voice_tts(data: Any) -> VoiceTtsConfig:
    name = "voice.tts"
    section = _mapping(data, name)
    defaults = VoiceTtsConfig()
    _check_keys(section, name, {
        "backend", "silero_model", "silero_speaker",
        "silero_sample_rate", "silero_threads",
    })
    settings = {
        "backend": defaults.backend,
        "silero_model": defaults.silero_model,
        "silero_speaker": defaults.silero_speaker,
        "silero_sample_rate": defaults.silero_sample_rate,
        "silero_threads": defaults.silero_threads,
        **section,
    }
    backend = _string(settings, "backend", name)
    if backend not in {"piper", "silero"}:
        raise ValueError("voice.tts.backend must be piper or silero")
    sample_rate = _int(settings, "silero_sample_rate", name)
    if sample_rate not in {8000, 24000, 48000}:
        raise ValueError("voice.tts.silero_sample_rate must be 8000, 24000 or 48000")
    return VoiceTtsConfig(
        backend=backend,
        silero_model=_string(settings, "silero_model", name),
        silero_speaker=_string(settings, "silero_speaker", name),
        silero_sample_rate=sample_rate,
        silero_threads=_int(settings, "silero_threads", name, minimum=1),
    )


def _parse_voice(data: Any) -> VoiceConfig:
    section = _mapping(data, "voice")
    _check_keys(section, "voice", {"wake_words", "no_command_timeout", "max_command_seconds", "tts"})
    raw_words = section.get("wake_words")
    if not isinstance(raw_words, list) or not raw_words:
        raise ValueError("voice.wake_words must be a non-empty list")
    words: list[str] = []
    for raw in raw_words:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("voice.wake_words entries must be non-empty strings")
        word = raw.strip().lower()
        if word in words:
            raise ValueError(f"voice.wake_words contains duplicate {word!r}")
        words.append(word)
    return VoiceConfig(
        wake_words=tuple(words),
        no_command_timeout=_number(section, "no_command_timeout", "voice", minimum=0.1),
        max_command_seconds=_number(section, "max_command_seconds", "voice", minimum=0.1),
        tts=_parse_voice_tts(section.get("tts", {})),
    )


def _parse_logging(data: Any) -> LoggingConfig:
    section = _mapping(data, "logging")
    _check_keys(section, "logging", {"level"})
    level = _string(section, "level", "logging").upper()
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ValueError("logging.level must be DEBUG, INFO, WARNING, ERROR or CRITICAL")
    return LoggingConfig(level=level)


def _parse_notifications(data: Any) -> NotificationsConfig:
    section = _mapping(data, "notifications")
    _check_keys(
        section,
        "notifications",
        {
            "firebase_credentials",
            "firebase_tokens",
            "firebase_title",
            "firebase_channel_id",
            "ttl",
        },
    )
    return NotificationsConfig(
        firebase_credentials=_string(section, "firebase_credentials", "notifications"),
        firebase_tokens=_string(section, "firebase_tokens", "notifications"),
        firebase_title=_string(section, "firebase_title", "notifications"),
        firebase_channel_id=_string(section, "firebase_channel_id", "notifications"),
        ttl=_int(section, "ttl", "notifications", minimum=0),
    )


def load_app_config(path: str | Path | None = None) -> AppConfig:
    if path is None:
        path = os.getenv("CAT_AGENT_CONFIG", "").strip() or DEFAULT_CONFIG_PATH
    config_path = Path(path)
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"cat-agent config not found: {config_path}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {config_path}: {exc}") from exc

    root = _mapping(raw, "cat-agent config")
    allowed = {"litert", "openai", "agent", "runtime", "web", "voice", "logging", "notifications"}
    _check_keys(root, "top-level", allowed | {"mcp"})
    missing = allowed - set(root)
    if missing:
        raise ValueError(f"Missing cat-agent config section(s): {', '.join(sorted(missing))}")

    return AppConfig(
        litert=_parse_litert(root["litert"]),
        openai=_parse_openai(root["openai"]),
        agent=_parse_agent(root["agent"]),
        runtime=_parse_runtime(root["runtime"]),
        web=_parse_web(root["web"]),
        voice=_parse_voice(root["voice"]),
        logging=_parse_logging(root["logging"]),
        notifications=_parse_notifications(root["notifications"]),
        mcp=parse_mcp_config(root.get("mcp", {})),
    )
