#!/usr/bin/env bash
# One shared TASK SYSTEM, two independently started COREs (OpenAI + native LiteRT).
# The sole Native CORE launcher; low-level CLI remains available via python -m agent_core_tools.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
export CAT_AGENT_CONFIG="${CAT_AGENT_CONFIG:-${ROOT}/cat-agent.yaml}"

# System Python by default; optional explicit interpreter overrides remain.
NATIVE_PYTHON="${CAT_AGENT_TOOLS_PYTHON:-/usr/bin/python3}"
CONFIG_PYTHON="${CAT_AGENT_NATIVE_CONFIG_PYTHON:-$NATIVE_PYTHON}"
# Do not accept a stale prompt directory inherited from another deployment.
unset CAT_AGENT_PROMPTS_TOOLS_DIR
if ! CONFIG_ENV="$(PYTHONPATH="${ROOT}/src" "$CONFIG_PYTHON" -m orchestration.config_env litert)"; then
    echo "Cannot load active LiteRT profile from cat-agent.yaml" >&2
    exit 2
fi
eval "$CONFIG_ENV"
unset CONFIG_ENV
if [[ -z "${CAT_AGENT_PROMPTS_TOOLS_DIR:-}" && -z "${CAT_AGENT_NATIVE_MANAGER_PROMPT:-}" ]]; then
    echo "Native CORE: config exporter did not set CAT_AGENT_PROMPTS_TOOLS_DIR." >&2
    echo "Check $CAT_AGENT_CONFIG and $ROOT/src/orchestration/config_env.py using $CONFIG_PYTHON." >&2
    exit 2
fi

# Honor the active CPU/GPU model profile. Unsupported backends fail explicitly.
BACKEND="${LITERT_AGENT_BACKEND:-cpu}"
case "$BACKEND" in
    cpu|gpu) ;;
    *) echo "Unsupported Native LiteRT backend: $BACKEND (expected cpu or gpu)" >&2; exit 2 ;;
esac
# YNNPACK remains disabled in native LiteRT (0.18.x CPU UNIMPLEMENTED).

# The selected YAML profile owns Vulkan driver selection. Never silently
# inherit a previously exported WSL/Dozen adapter when switching profiles.
unset VK_DRIVER_FILES MESA_D3D12_DEFAULT_ADAPTER_NAME
if [[ -n "${LITERT_AGENT_VULKAN_ICD_DIR:-}" ]]; then
    ICD_DIR="$LITERT_AGENT_VULKAN_ICD_DIR"
    if [[ ! -d "$ICD_DIR" ]]; then
        echo "Native CORE Vulkan ICD directory missing: $ICD_DIR" >&2
        exit 2
    fi
    shopt -s nullglob
    icd_files=("$ICD_DIR"/*.json)
    shopt -u nullglob
    if (( ${#icd_files[@]} != 1 )); then
        echo "Native CORE expected exactly one Vulkan ICD JSON in $ICD_DIR; found ${#icd_files[@]}" >&2
        exit 2
    fi
    export VK_DRIVER_FILES="${icd_files[0]}"
    unset icd_files
fi
if [[ -n "${LITERT_AGENT_D3D12_ADAPTER:-}" ]]; then
    export MESA_D3D12_DEFAULT_ADAPTER_NAME="$LITERT_AGENT_D3D12_ADAPTER"
fi
if [[ "$BACKEND" == "gpu" && -n "${VK_DRIVER_FILES:-}" ]]; then
    echo "Native CORE Vulkan ICD: $VK_DRIVER_FILES; D3D12 adapter: ${MESA_D3D12_DEFAULT_ADAPTER_NAME:-default}" >&2
fi

MODEL="${CAT_AGENT_NATIVE_MODEL_PATH:-${LITERT_AGENT_MODEL_PATH:-}}"
PROMPT="${CAT_AGENT_NATIVE_MANAGER_PROMPT:-${CAT_AGENT_PROMPTS_TOOLS_DIR:-}/manager.md}"
AGENTS="${CAT_AGENT_NATIVE_AGENT_CONFIG:-${ROOT}/config/native_agents.example.json}"
WORKSPACE="${CAT_AGENT_NATIVE_SHELL_CWD:-${CAT_AGENT_WORKSPACE:-/opt/model}}"
CORE_SOCKET="${CAT_AGENT_NATIVE_CORE_SOCKET:-/run/cat-agent/litert-tools.sock}"
TASK_SOCKET="${CAT_AGENT_TASK_SOCKET:-/run/cat-agent/tasks.sock}"

for entry in "model:$MODEL" "prompt:$PROMPT" "agents:$AGENTS"; do
    label="${entry%%:*}"
    path="${entry#*:}"
    if [[ ! -f "$path" ]]; then
        echo "Native CORE $label file missing: $path" >&2
        case "$label" in
            model) echo "Use CAT_AGENT_NATIVE_MODEL_PATH or update litert.active_profile in $CAT_AGENT_CONFIG." >&2 ;;
            prompt) echo "Check runtime.prompt_root in $CAT_AGENT_CONFIG or CAT_AGENT_NATIVE_MANAGER_PROMPT." >&2 ;;
            agents) echo "Check CAT_AGENT_NATIVE_AGENT_CONFIG." >&2 ;;
        esac
        exit 2
    fi
done
if [[ "$CORE_SOCKET" != /* || "$TASK_SOCKET" != /* ]]; then
    echo "Native CORE and TASK SYSTEM sockets must be absolute paths" >&2
    exit 2
fi
if [[ "$CORE_SOCKET" == "$TASK_SOCKET" ||
      "$CORE_SOCKET" == "/run/cat-agent/openai.sock" ||
      "$CORE_SOCKET" == "/run/cat-agent/litert.sock" ]]; then
    echo "Native CORE socket must be distinct from TASK SYSTEM and legacy CORE sockets" >&2
    exit 2
fi

args=(
    --socket "$CORE_SOCKET"
    --task-socket "$TASK_SOCKET"
    --model "$MODEL"
    --backend "$BACKEND"
    --vision-backend "${LITERT_AGENT_VISION_BACKEND:-cpu}"
    --system-file "$PROMPT"
    --agent-config "$AGENTS"
    --command-dir "${CAT_AGENT_NATIVE_COMMAND_DIR:-/opt/model/bin}"
    --shell-cwd "$WORKSPACE"
    --max-context-tokens "$CAT_AGENT_NATIVE_MAX_CONTEXT_TOKENS"
    --max-output-tokens "$CAT_AGENT_NATIVE_MAX_OUTPUT_TOKENS"
    --max-tool-calls "$CAT_AGENT_NATIVE_MAX_TOOL_CALLS"
    --tool-timeout "$CAT_AGENT_NATIVE_TOOL_TIMEOUT"
    --max-tool-result-bytes "$CAT_AGENT_NATIVE_MAX_TOOL_RESULT_BYTES"
    --temperature "$CAT_AGENT_NATIVE_TEMPERATURE"
    --top-p "$CAT_AGENT_NATIVE_TOP_P"
    --enable-task-worker
    --enable-shell
)
if [[ "$BACKEND" == "cpu" && -n "${LITERT_AGENT_CPU_THREADS:-}" ]]; then
    args+=(--cpu-threads "$LITERT_AGENT_CPU_THREADS")
fi
if [[ -n "${LITERT_AGENT_ACTIVATION_DATA_TYPE:-}" ]]; then
    args+=(--activation-dtype "$LITERT_AGENT_ACTIVATION_DATA_TYPE")
fi
if [[ "${LITERT_AGENT_SPECULATIVE:-0}" == "1" ]]; then
    args+=(--speculative)
fi
if [[ "${CAT_AGENT_NATIVE_TRACE_JSON:-0}" == "1" ]]; then
    args+=(--trace-native-json)
fi

# No second TASK SYSTEM; native worker registers as executor=litert on the
# existing service. Old OpenAI CORE keeps executor=openai and its own socket.
exec "$NATIVE_PYTHON" -m agent_core_tools "${args[@]}"
