#!/bin/bash
# Worker start for Flux+PuLID+Chroma stack.
# Model download runs in background; handler starts immediately and waits via HTTP probe.
set -eo pipefail

if [ "${SKIP_COMFY:-0}" = "1" ]; then
  echo "[start] SKIP_COMFY=1 — handler only"
  exec python -u /app/src/handler.py
fi

mkdir -p "$MODELS_DIR"/{unet,vae,clip,clip_vision,loras,pulid,ipadapter,insightface,upscale_models,controlnet,facerestore_models,checkpoints}

# ComfyUI model-dir symlinks to shared volume
for d in unet vae clip clip_vision loras pulid ipadapter insightface upscale_models controlnet facerestore_models checkpoints; do
  if [ ! -L "$COMFY_HOME/models/$d" ]; then
    rm -rf "$COMFY_HOME/models/$d"
    ln -s "$MODELS_DIR/$d" "$COMFY_HOME/models/$d"
  fi
done

export PYTHONUNBUFFERED=1
export HF_HUB_ENABLE_HF_TRANSFER=1

touch /tmp/download.log /tmp/comfyui.log

if [ "${SKIP_MODEL_DOWNLOAD:-0}" != "1" ]; then
  (
    echo "[dl-bg] starting Flux model download"
    python -u /app/scripts/download_models.py 2>&1 | tee /tmp/download.log
    echo "[dl-bg] exit=${PIPESTATUS[0]}"
  ) &
  DL_PID=$!
  echo "[start] download pid=$DL_PID"
fi

(
  python -u "$COMFY_HOME/main.py" \
    --listen 127.0.0.1 --port "${COMFY_PORT:-8188}" \
    --disable-auto-launch --disable-metadata \
    2>&1 | tee /tmp/comfyui.log
  echo "[comfy-bg] exit=${PIPESTATUS[0]}"
) &
COMFY_PID=$!
echo "[start] ComfyUI pid=$COMFY_PID on :${COMFY_PORT:-8188}"

echo "[start] handler up"
exec python -u /app/src/handler.py
