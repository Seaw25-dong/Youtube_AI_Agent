#!/usr/bin/env bash
# ==============================================================================
# setup_termux.sh - Bootstrap YouTube Video Automation Agent (Mobile-Lite v1.1)
# Target: Android Termux (native pkg) & Termux PRoot-Distro (Debian/Ubuntu)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TMP_SCRATCH_DIR="/sdcard/YT_Agent/tmp"

echo "============================================================"
echo " YouTube Video Automation Agent (Mobile-Lite v1.1) Setup"
echo " Project Root: ${PROJECT_ROOT}"
echo "============================================================"

# 1. Install system packages (Native Termux vs PRoot-Distro)
if [ -f "/etc/debian_version" ] && command -v apt-get >/dev/null 2>&1; then
    echo "[1/4] Detected Termux PRoot-Distro (Debian/Ubuntu). Installing system packages..."
    echo "      (Tip: In your host Termux shell, ensure termux-api is installed via:"
    echo "       pkg install -y python ffmpeg libjpeg-turbo zlib rust binutils termux-api)"
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -y
    apt-get install -y --no-install-recommends \
        python3 \
        python3-venv \
        python3-dev \
        ffmpeg \
        libjpeg-turbo8-dev \
        zlib1g-dev \
        rustc \
        cargo \
        binutils
elif command -v pkg >/dev/null 2>&1; then
    echo "[1/4] Installing Termux system packages via pkg..."
    pkg update -y
    pkg install -y \
        python \
        ffmpeg \
        libjpeg-turbo \
        zlib \
        rust \
        binutils \
        termux-api
else
    echo "[WARN] Neither Termux 'pkg' nor 'apt-get' was detected. Skipping system package installation."
fi

# 2. Prepare shared Android storage scratch directory (/sdcard/YT_Agent/tmp)
echo "[2/4] Preparing local scratch directory: ${TMP_SCRATCH_DIR}"
if [ ! -d "/sdcard" ] || [ ! -w "/sdcard" ]; then
    echo "[WARN] /sdcard is not accessible or writable!"
    echo "       Please run 'termux-setup-storage' in Termux and grant Storage permission,"
    echo "       then re-run this script."
else
    mkdir -p "${TMP_SCRATCH_DIR}"
    echo "      Created/verified ${TMP_SCRATCH_DIR}"
fi

mkdir -p "${PROJECT_ROOT}/data"

# 3. Create Python virtual environment (.venv)
cd "${PROJECT_ROOT}"
echo "[3/4] Creating Python virtual environment (.venv)..."
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

# 4. Upgrade pip & install requirements.txt
echo "[4/4] Installing Python packages from requirements.txt..."
python -m pip install --upgrade pip wheel
python -m pip install -r requirements.txt

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
    cp .env.example .env
    echo "[INFO] Created .env from .env.example (remember to fill in your API keys)."
fi

echo ""
echo "============================================================"
echo " Setup Complete!"
echo " Next steps:"
echo "   1. source .venv/bin/activate"
echo "   2. Edit .env and place Google OAuth JSON at ./data/client_secret.json"
echo "   3. python scripts/test_connections.py"
echo "   4. python run.py"
echo "============================================================"
