#!/usr/bin/env bash
# start.sh — build (if needed) and launch the sdrsc WebUI.
#
# Usage:
#   ./start.sh [--listen] [--host ADDR] [--port PORT] [--backend NAME] [-- ...extra args]
#
#   --listen        bind 0.0.0.0 (all interfaces)
#   --host ADDR     bind ADDR (default: 127.0.0.1)
#   --port PORT     bind PORT (default: 7860)
#   --backend NAME  pin a backend (auto | l0 | vulkan | cuda | hip | cpu).
#                   Default is `auto`: on the first run every available backend is
#                   benchmarked (speed + numerical stability) and the winner is
#                   persisted to ~/.config/stable-diffusion.rs/config.yml; later
#                   runs use it directly. An SDRSC_BACKEND environment variable
#                   always wins over everything.
set -euo pipefail
cd "$(dirname "$0")"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-7860}"
# SDRSC_BACKEND (env) forces a backend and is never persisted; otherwise honor
# an explicit --backend, else `auto` (probe + benchmark, winner persisted in the config).
BACKEND="${SDRSC_BACKEND:-auto}"
BUILD=0
PASS_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --listen)       HOST="0.0.0.0"; shift ;;
        --host)         HOST="$2"; shift 2 ;;
        --host=*)       HOST="${1#--host=}"; shift ;;
        --port)         PORT="$2"; shift 2 ;;
        --port=*)       PORT="${1#--port=}"; shift ;;
        --backend)      BACKEND="$2"; shift 2 ;;
        --backend=*)    BACKEND="${1#--backend=}"; shift ;;
        --build)        BUILD=1; shift ;;
        --)             shift; PASS_ARGS+=("$@"); break ;;
        *)              PASS_ARGS+=("$1"); shift ;;
    esac
done

# Build the release binary of the backend when missing or older than a source file.
BIN="target/release/sdrsc"
if [[ $BUILD -eq 1 || ! -x "$BIN" || -n "$(find src Cargo.toml webui -newer "$BIN" -type f -print -quit 2>/dev/null)" ]]; then
    echo "start.sh: building sdrsc (release)..."
    cargo build --release --bin sdrsc
fi

BIN="target/release/sdrsc-web"
if [[ $BUILD -eq 1 || ! -x "$BIN" || -n "$(find src Cargo.toml webui -newer "$BIN" -type f -print -quit 2>/dev/null)" ]]; then
    echo "start.sh: building sdrsc-web (release)..."
    cargo build --release --bin sdrsc-web
fi

echo "start.sh: starting WebUI on http://${HOST}:${PORT}/ (backend=${BACKEND})"
# SDRSC_BACKEND is only injected when the user set it externally (or asked for a pinned
# backend); an explicit export must survive unchanged.
if [[ "$BACKEND" != "auto" ]]; then
    export SDRSC_BACKEND="$BACKEND"
fi
exec "$BIN" --host "$HOST" --port "$PORT" "${PASS_ARGS[@]}"
