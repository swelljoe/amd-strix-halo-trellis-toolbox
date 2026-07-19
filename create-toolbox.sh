#!/usr/bin/env bash
# Build the TRELLIS.2 gfx1151 image and (re)create the toolbox container.
set -euo pipefail

NAME="${NAME:-trellis2}"
IMAGE="${IMAGE:-localhost/trellis2-rocm:gfx1151}"
TRELLIS_SRC="${TRELLIS_SRC:-$HOME/src/TRELLIS.2_rocm}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"

cd "$(dirname "$0")"

if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  echo "==> Building $IMAGE"
  podman build -t "$IMAGE" .
fi

if [[ ! -d "$TRELLIS_SRC" ]]; then
  echo "TRELLIS source not found at $TRELLIS_SRC (override with TRELLIS_SRC=...)" >&2
  exit 1
fi
mkdir -p "$HF_CACHE"

echo "==> Recreating toolbox $NAME"
toolbox rm -f "$NAME" 2>/dev/null || true

# --device /dev/kfd + /dev/dri and the video/render groups expose the GPU.
# seccomp=unconfined is required for ROCm's userspace queues.
#
# label=disable is REQUIRED on an SELinux-enforcing host. Without it, torch
# imports and enumerates the GPU fine but the first device allocation dies with
# SIGSEGV rather than a clean permission error -- a genuinely confusing failure.
# `toolbox` already passes this by default; it is repeated here so that running
# the equivalent raw `podman run` (e.g. when debugging) does not hit it.
#
# Weights persist in the host HF cache, so an image rebuild does not re-download.
toolbox create "$NAME" \
  --image "$IMAGE" \
  -- --device /dev/dri --device /dev/kfd \
     --group-add keep-groups \
     --security-opt seccomp=unconfined \
     --security-opt label=disable \
     --ipc=host \
     -v "$TRELLIS_SRC:$TRELLIS_SRC:rslave" \
     -v "$HF_CACHE:$HF_CACHE:rslave"

cat <<EOF

Done. Enter it with:

    toolbox enter $NAME

Then run the demo (gradio prints a http://127.0.0.1:7860 URL):

    cd $TRELLIS_SRC && python app.py

Or the headless example:

    cd $TRELLIS_SRC && python example.py
EOF
