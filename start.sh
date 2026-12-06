#!/usr/bin/env bash
# RunPod start command for the AVSPro face server (RunPod PyTorch image, CUDA 12.8). Installs, downloads the models into
# /workspace on first start, then serves on port 8000. Pod environment: FACE_SERVER_SECRET (required), optional FACE_*.
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore PYTHONUNBUFFERED=1
mkdir -p /workspace && cd /workspace
export FACE_MODEL_DIR=/workspace/face-models

if [ -d avspro-face-server/.git ]; then
  git -C avspro-face-server pull --ff-only || true
else
  git clone https://github.com/ricggg/avspro-face-server.git avspro-face-server
fi

if [ ! -f /workspace/.face-deps-ok ]; then
  pip install --no-cache-dir -r avspro-face-server/requirements.txt
  python -c "import onnxruntime as o; print('[start] onnxruntime', o.__version__, o.get_available_providers())"
  touch /workspace/.face-deps-ok
fi

cd avspro-face-server
exec python -m uvicorn server:app --host 0.0.0.0 --port 8000 --ws-ping-interval 20 --ws-ping-timeout 20 --ws-max-size 16777216 --no-access-log --log-level warning
