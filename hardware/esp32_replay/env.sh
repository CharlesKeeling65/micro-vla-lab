# Source this file from the repository root. All toolchains are project-local.
root_pio="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PATH="$root_pio/.local/pio-env/bin:$PATH"
export PLATFORMIO_CORE_DIR="$root_pio/.local/platformio"
export PLATFORMIO_SETTING_ENABLE_TELEMETRY=no
export PLATFORMIO_SETTING_CHECK_PLATFORMIO_INTERVAL=0
export PLATFORMIO_SETTING_CHECK_PLATFORMS_INTERVAL=0
export PLATFORMIO_SETTING_CHECK_LIBRARIES_INTERVAL=0
unset root_pio
