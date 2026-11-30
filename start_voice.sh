#!/bin/bash

set -euo pipefail

# Voice supports both protocols. Keep the shared legacy selector untouched
# for TUI/WEB; the public litert executor now runs Native CORE.
_voice_override="${CAT_AGENT_CORE_SOCKET:-}"
if [[ $# -eq 1 && "$1" == litert-tools ]]; then
    set -- litert
fi
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/select_core.sh" "$@"
if [[ -z "$_voice_override" && "$CAT_AGENT_CORE_SOCKET" == /run/cat-agent/litert.sock ]]; then
    export CAT_AGENT_CORE_SOCKET="${CAT_AGENT_NATIVE_CORE_SOCKET:-/run/cat-agent/litert-tools.sock}"
fi
unset _voice_override

cd /opt/cat-agent
export PYTHONPATH=/opt/cat-agent/src

CONFIG_ENV="$(/usr/bin/python3 -m orchestration.config_env voice)"
eval "$CONFIG_ENV"
unset CONFIG_ENV

exec "${CAT_AGENT_VOICE_PYTHON:-/usr/bin/python3}" -m litert_agent.voice_entry
