#!/usr/bin/env bash
# Install the simulator and model code on a Linux machine with an NVIDIA GPU. Safe to run again.
# Installs into $VLA_HOME (default: .vla next to this file).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VLA_HOME="${VLA_HOME:-$HERE/.vla}"
LEROBOT=9f4476652dc4371618fcbe1607620e2e3b9e46a2

[ "$(uname -s)" = Linux ] || { echo "setup.sh needs Linux with an NVIDIA GPU. On a Mac, use ./vla without --here."; exit 1; }
if [ -f "$VLA_HOME/.vla_ready" ]; then echo SETUP_OK; exit 0; fi
command -v nvidia-smi > /dev/null || { echo "No NVIDIA GPU driver found."; exit 1; }
command -v uv > /dev/null || { echo "uv is missing, see https://docs.astral.sh/uv/"; exit 1; }
nvidia-smi -L
mkdir -p "$VLA_HOME"

if command -v apt-get > /dev/null; then
  SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
  $SUDO apt-get update -qq
  $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git libegl1-mesa-dev libgles2-mesa-dev libosmesa6-dev cmake build-essential > /dev/null
else
  echo "Not Debian/Ubuntu: install EGL, OSMesa, cmake and a C++ compiler yourself."
fi

[ -d "$VLA_HOME/lerobot/.git" ] || git clone -q https://github.com/huggingface/lerobot.git "$VLA_HOME/lerobot"
git -C "$VLA_HOME/lerobot" checkout -q "$LEROBOT"
PY="$VLA_HOME/venv/bin/python"
[ -x "$PY" ] || uv venv -q --python 3.12 "$VLA_HOME/venv"
# --python matters: on Colab, uv otherwise installs into the system Python
uv pip install -q --python "$PY" --no-deps -r "$HERE/requirements.lock.txt"
uv pip install -q --python "$PY" --no-deps --index-url https://download.pytorch.org/whl/cpu 'torchcodec==0.17.0+cpu'
uv pip install -q --python "$PY" --no-deps -e "$VLA_HOME/lerobot"
"$PY" -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'"
touch "$VLA_HOME/.vla_ready"
echo SETUP_OK
