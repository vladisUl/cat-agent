from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import yaml

from orchestration.config_env import main as config_env_main
from orchestration.config import Settings
from orchestration.yaml_config import load_app_config

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "cat-agent.yaml"


class YamlConfigTest(unittest.TestCase):
    def test_native_settings_exported_separately_from_legacy_agent(self):
        source = yaml.safe_load(self.config_path.read_text())
        source['litert']['native'] = {'temperature': 0.1, 'max_output_tokens': 768,
                                      'max_context_tokens': 8192, 'max_tool_calls': 7}
        self.config_path.write_text(yaml.safe_dump(source))
        output = self._capture('litert')
        for setting in ('TEMPERATURE=0.1', 'MAX_OUTPUT_TOKENS=768',
                        'MAX_CONTEXT_TOKENS=8192', 'MAX_TOOL_CALLS=7'):
            self.assertIn('export CAT_AGENT_NATIVE_' + setting, output)

    def test_invalid_native_budget_rejected(self):
        source = yaml.safe_load(self.config_path.read_text())
        for settings in ({'max_context_tokens': 512}, {'max_tool_calls': 0},
                         {'temperature': float('nan')}, {'tool_timeout': float('inf')},
                         {'max_tool_result_bytes': 12}):
            with self.subTest(settings=settings):
                source['litert']['native'] = settings
                self.config_path.write_text(yaml.safe_dump(source))
                with self.assertRaises(ValueError):
                    load_app_config(self.config_path)

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.config_path = Path(temp.name) / "cat-agent.yaml"
        self.config_path.write_bytes(FIXTURE_PATH.read_bytes())

    def _capture(self, target: str, *, config_path: Path | None = None) -> str:
        output = io.StringIO()
        patch = {"CAT_AGENT_CONFIG": str(config_path or self.config_path)}
        with mock.patch.dict(os.environ, patch, clear=False):
            with contextlib.redirect_stdout(output):
                self.assertEqual(config_env_main([target]), 0)
        return output.getvalue()

    def test_fixture_config_uses_selected_profiles(self) -> None:
        config = load_app_config(self.config_path)
        self.assertEqual(config.litert.active_profile, "e4b")
        self.assertEqual(config.litert.command_dir, "/opt/model/bin")
        self.assertEqual(
            config.litert.active.model,
            "/storage/models/litertlm/gemma-4-E4B-it.litertlm",
        )
        self.assertEqual(config.litert.active.backend, "cpu")
        self.assertEqual(config.litert.active.vision_backend, "cpu")
        self.assertEqual(config.litert.active.cpu_threads, 8)
        self.assertEqual(config.runtime.http_timeout, 180)
        self.assertEqual(config.voice.wake_words, ("гена",))
        self.assertEqual(config.openai.active_profile, "laptop-12b")
        self.assertEqual(config.openai.active.base_url, "http://192.168.0.129:5001/v1")
        self.assertEqual(config.openai.active.model, "koboldcpp/gemma-4-12B-it-Q4_K_M")
        self.assertEqual(config.openai.active.readiness, "openai")
        self.assertEqual(config.notifications.firebase_channel_id, "101")

    def test_prompt_root_controls_both_prompt_directories(self) -> None:
        source = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        source["runtime"]["prompt_root"] = "/tmp/independent-prompt-root"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cat-agent.yaml"
            path.write_text(yaml.safe_dump(source, allow_unicode=True), encoding="utf-8")
            config = load_app_config(path)
            self.assertEqual(config.runtime.prompt_root, "/tmp/independent-prompt-root")
            self.assertEqual(config.runtime.prompt_dir, "/tmp/independent-prompt-root/prompts")
            self.assertEqual(config.runtime.prompts_tools_dir,
                             "/tmp/independent-prompt-root/prompts_tools")
            for target in ("litert", "openai"):
                with self.subTest(target=target):
                    exported = self._capture(target, config_path=path)
                    self.assertIn("export CAT_AGENT_PROMPT_DIR=/tmp/independent-prompt-root/prompts",
                                  exported)
                    self.assertIn("export CAT_AGENT_PROMPTS_TOOLS_DIR=/tmp/independent-prompt-root/prompts_tools",
                                  exported)

    def test_external_prompts_never_move_tools_or_mcp(self) -> None:
        with mock.patch.dict(os.environ, {
            "CAT_AGENT_PROMPT_DIR": "/tmp/independent-prompt-root/prompts",
            "CAT_AGENT_CONFIG": str(self.config_path),
        }):
            settings = Settings.from_env(require_model=False)
        self.assertEqual(settings.prompt_dir,
                         Path("/tmp/independent-prompt-root/prompts"))
        project_root = Path(__file__).resolve().parents[1]
        self.assertEqual(settings.tool_dir, project_root / "tools")
        self.assertEqual(settings.mcp_dir, project_root / "mcp")

    def test_prompt_root_must_be_absolute(self) -> None:
        source = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        source["runtime"]["prompt_root"] = "relative/prompts"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cat-agent.yaml"
            path.write_text(yaml.safe_dump(source), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "runtime.prompt_root must be an absolute path"):
                load_app_config(path)

    def test_litert_command_directory_is_exported_only_to_native(self) -> None:
        source = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        source["litert"]["command_dir"] = "/opt/custom commands"
        self.config_path.write_text(yaml.safe_dump(source), encoding="utf-8")
        config = load_app_config(self.config_path)
        self.assertEqual(config.litert.command_dir, "/opt/custom commands")
        self.assertIn("export CAT_AGENT_NATIVE_COMMAND_DIR='/opt/custom commands'",
                      self._capture("litert"))
        self.assertNotIn("CAT_AGENT_NATIVE_COMMAND_DIR", self._capture("openai"))
        source["litert"]["command_dir"] = "relative/path"
        self.config_path.write_text(yaml.safe_dump(source), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "litert.command_dir"):
            load_app_config(self.config_path)

    def test_active_profile_controls_litert_export(self) -> None:
        source = yaml.safe_load((self.config_path).read_text(encoding="utf-8"))
        source["litert"]["active_profile"] = "e2b"

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cat-agent.yaml"
            path.write_text(
                yaml.safe_dump(source, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            exported = self._capture("litert", config_path=path)

        self.assertIn(
            "export LITERT_AGENT_MODEL_PATH=/storage/models/litertlm/gemma-4-E2B-it-gpu.litertlm",
            exported,
        )
        self.assertIn("export LITERT_AGENT_BACKEND=gpu", exported)
        self.assertIn("export LITERT_AGENT_ACTIVATION_DATA_TYPE=fp32", exported)
        self.assertIn("unset LITERT_AGENT_CPU_THREADS", exported)
        self.assertIn("export LITERT_AGENT_SPECULATIVE=1", exported)
        self.assertIn("export LITERT_AGENT_YNNPACK=0", exported)

    def test_explicit_text_only_gpu_profile_exports_vision_none(self) -> None:
        source = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        source["litert"]["active_profile"] = "e2b"
        source["litert"]["profiles"]["e2b"]["vision_backend"] = "none"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "vision-none.yaml"
            path.write_text(yaml.safe_dump(source, allow_unicode=True),
                            encoding="utf-8")
            config = load_app_config(path)
            exported = self._capture("litert", config_path=path)
        self.assertEqual(config.litert.active.vision_backend, "none")
        self.assertIn("export LITERT_AGENT_VISION_BACKEND=none", exported)

    def test_wsl_dozen_gpu_profile_exports_driver_selection(self) -> None:
        source = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        source["litert"]["active_profile"] = "e2b"
        profile = source["litert"]["profiles"]["e2b"]
        profile["vulkan_icd_dir"] = "/opt/mesa-dozen-dawn-test/share/vulkan/icd.d"
        profile["d3d12_adapter"] = "NVIDIA"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "gpu.yaml"
            path.write_text(yaml.safe_dump(source, allow_unicode=True), encoding="utf-8")
            config = load_app_config(path)
            exported = self._capture("litert", config_path=path)
        self.assertEqual(config.litert.active.vulkan_icd_dir,
                         "/opt/mesa-dozen-dawn-test/share/vulkan/icd.d")
        self.assertEqual(config.litert.active.d3d12_adapter, "NVIDIA")
        self.assertIn("export LITERT_AGENT_VULKAN_ICD_DIR=/opt/mesa-dozen-dawn-test/share/vulkan/icd.d", exported)
        self.assertIn("export LITERT_AGENT_D3D12_ADAPTER=NVIDIA", exported)

        cpu_export = self._capture("litert")
        self.assertIn("unset LITERT_AGENT_VULKAN_ICD_DIR", cpu_export)
        self.assertIn("unset LITERT_AGENT_D3D12_ADAPTER", cpu_export)

    def test_cpu_rejects_vulkan_driver_configuration(self) -> None:
        source = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        source["litert"]["profiles"]["e4b"]["vulkan_icd_dir"] = "/tmp/driver"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad-gpu-settings.yaml"
            path.write_text(yaml.safe_dump(source), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "require backend=gpu"):
                load_app_config(path)

    def test_dozen_icd_directory_must_be_absolute(self) -> None:
        source = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        source["litert"]["profiles"]["e2b"]["vulkan_icd_dir"] = "relative/dir"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad-icd-path.yaml"
            path.write_text(yaml.safe_dump(source), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must be an absolute path"):
                load_app_config(path)

    def test_invalid_vision_backend_rejected(self) -> None:
        source = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        source["litert"]["profiles"]["e2b"]["vision_backend"] = "unexpected"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "invalid-vision.yaml"
            path.write_text(yaml.safe_dump(source), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "vision_backend"):
                load_app_config(path)

    def test_active_profile_controls_openai_export(self) -> None:
        source = yaml.safe_load((self.config_path).read_text(encoding="utf-8"))
        source["openai"]["active_profile"] = "cloud"

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cat-agent.yaml"
            path.write_text(
                yaml.safe_dump(source, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            exported = self._capture("openai", config_path=path)

        self.assertIn("export CAT_AGENT_API_BASE_URL=http://127.0.0.1:11434/v1", exported)
        self.assertIn("export CAT_AGENT_MODEL=gemma4:31b-cloud", exported)
        self.assertIn("export CAT_AGENT_OPENAI_READINESS=ollama", exported)

    def test_openai_api_readiness_profile_is_exported(self) -> None:
        source = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        source["openai"]["profiles"]["laptop-12b"]["readiness"] = "openai_api"
        self.config_path.write_text(yaml.safe_dump(source), encoding="utf-8")
        exported = self._capture("openai")
        self.assertIn("export CAT_AGENT_OPENAI_READINESS=openai_api", exported)

    def test_openai_and_common_settings_are_exported(self) -> None:
        exported = self._capture("openai")
        expected = (
            "export CAT_AGENT_API_BASE_URL=http://192.168.0.129:5001/v1",
            "export CAT_AGENT_MODEL=koboldcpp/gemma-4-12B-it-Q4_K_M",
            "export CAT_AGENT_OPENAI_READINESS=openai",
            "export CAT_AGENT_REASONING_EFFORT=none",
            "export CAT_AGENT_AGENT_COUNT=3",
            "export CAT_AGENT_MAX_MANAGER_STEPS=12",
            "export CAT_AGENT_MAX_AGENT_STEPS=12",
            "export CAT_AGENT_MANAGER_MAX_OUTPUT_TOKENS=256",
            "export CAT_AGENT_AGENT_MAX_OUTPUT_TOKENS=128",
            "export CAT_AGENT_TEMPERATURE=0.0",
            "export CAT_AGENT_TOP_P=1.0",
            "export CAT_AGENT_WORKSPACE=/opt/model",
            "export CAT_AGENT_PROMPT_DIR=/opt/prompt/prompts",
            "export CAT_AGENT_PROMPTS_TOOLS_DIR=/opt/prompt/prompts_tools",
            "export CAT_AGENT_COMMAND_TIMEOUT_SECONDS=20",
            "export CAT_AGENT_HTTP_TIMEOUT_SECONDS=180",
            "export CAT_AGENT_REQUEST_RETRIES=0",
            "export CAT_AGENT_RETRY_DELAY_SECONDS=2.0",
            "export CAT_AGENT_MAX_FILE_BYTES=65536",
            "export CAT_AGENT_LOG_LEVEL=INFO",
            "export CAT_AGENT_FIREBASE_CREDENTIALS=/opt/firebase/zigbee.json",
            "export CAT_AGENT_FIREBASE_TOKENS=/opt/firebase/tokens.txt",
            "export CAT_AGENT_FIREBASE_TITLE='Гена'",
            "export CAT_AGENT_FIREBASE_CHANNEL_ID=101",
            "export CAT_AGENT_FIREBASE_TTL=3600",
        )
        for line in expected:
            self.assertIn(line, exported)

    def test_exports_ignore_ambient_config_path(self) -> None:
        with mock.patch.dict(os.environ, {"CAT_AGENT_CONFIG": "/missing/user-config.yaml"}):
            exported = self._capture("openai")
        self.assertIn("export CAT_AGENT_API_BASE_URL=http://192.168.0.129:5001/v1", exported)

    def test_web_settings_are_exported(self) -> None:
        exported = self._capture("web")
        self.assertIn("export CAT_AGENT_WEB_HOST=0.0.0.0", exported)
        self.assertIn("export CAT_AGENT_HTTP_PORT=8080", exported)
        self.assertIn("export CAT_AGENT_WS_PORT=8765", exported)

    def test_voice_settings_are_exported(self) -> None:
        exported = self._capture("voice")
        self.assertIn("CAT_AGENT_WAKE_WORDS_JSON", exported)
        self.assertIn("гена", exported)
        self.assertIn("export CAT_AGENT_NO_COMMAND_TIMEOUT_SECONDS=7.0", exported)
        self.assertIn("export CAT_AGENT_MAX_COMMAND_SECONDS=20.0", exported)

    def test_tts_config_defaults_to_piper_for_legacy_yaml(self) -> None:
        config = load_app_config(self.config_path)
        self.assertEqual(config.voice.tts.backend, "piper")
        self.assertIn("export CAT_AGENT_TTS_BACKEND=piper", self._capture("voice"))

    def test_silero_voice_settings_are_exported(self) -> None:
        source = yaml.safe_load(self.config_path.read_text())
        source["voice"]["tts"] = {
            "backend": "silero",
            "silero_model": "/opt/silero/v5_6_ru.pt",
            "silero_speaker": "baya",
            "silero_sample_rate": 24000,
            "silero_threads": 2,
        }
        self.config_path.write_text(yaml.safe_dump(source))
        output = self._capture("voice")
        for setting in (
            "TTS_BACKEND=silero", "SILERO_MODEL=/opt/silero/v5_6_ru.pt",
            "SILERO_SPEAKER=baya", "SILERO_SAMPLE_RATE=24000", "SILERO_THREADS=2",
        ):
            self.assertIn("export CAT_AGENT_" + setting, output)

    def test_invalid_tts_config_is_rejected(self) -> None:
        source = yaml.safe_load(self.config_path.read_text())
        for options in ({"backend": "unknown"}, {"silero_sample_rate": 16000},
                        {"silero_threads": 0}, {"silero_speaker": ""},
                        {"unknown": True}):
            with self.subTest(options=options):
                source["voice"]["tts"] = options
                self.config_path.write_text(yaml.safe_dump(source))
                with self.assertRaises(ValueError):
                    load_app_config(self.config_path)

    def test_unknown_option_is_rejected(self) -> None:
        source = yaml.safe_load((self.config_path).read_text(encoding="utf-8"))
        source["agent"]["manager_max_step"] = 99

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.yaml"
            path.write_text(
                yaml.safe_dump(source, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Unknown agent option"):
                load_app_config(path)


if __name__ == "__main__":
    unittest.main()
