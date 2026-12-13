# syntax=docker/dockerfile:1

# Base: RunPod pytorch — amd64, Python 3.11, torch 2.8 + CUDA 12.8 + cuDNN devel
FROM --platform=linux/amd64 runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    COMFY_HOME=/comfyui \
    MODELS_DIR=/runpod-volume/models

RUN apt-get update && apt-get install -y --no-install-recommends \
      git-lfs wget curl ca-certificates libgl1 libglib2.0-0 ffmpeg aria2 \
    && rm -rf /var/lib/apt/lists/*

# ComfyUI — version that supports Flux + Chroma natively
ARG COMFY_REF=v0.3.46
RUN git clone --depth 1 --branch "${COMFY_REF}" https://github.com/comfyanonymous/ComfyUI.git ${COMFY_HOME} \
 && pip install --ignore-installed --no-deps -r ${COMFY_HOME}/requirements.txt || true \
 && pip install -r ${COMFY_HOME}/requirements.txt

# Custom nodes: PuLID-Flux Enhanced (face identity for Flux)
WORKDIR ${COMFY_HOME}/custom_nodes
RUN git clone --depth 1 https://github.com/ltdrdata/ComfyUI-Manager ComfyUI-Manager \
 && git clone --depth 1 https://github.com/lldacing/ComfyUI_PuLID_Flux_ll ComfyUI_PuLID_Flux_ll \
 && git clone --depth 1 https://github.com/rgthree/rgthree-comfy rgthree-comfy \
 && git clone --depth 1 https://github.com/Gourieff/comfyui-reactor-node comfyui-reactor-node \
 && for d in */; do \
      if [ -f "$d/requirements.txt" ]; then \
        pip install -r "$d/requirements.txt" || true; \
      fi; \
    done

# Runpod SDK
RUN pip install runpod==1.7.7

# InsightFace for PuLID face analysis
RUN pip install --no-cache-dir --no-deps onnxruntime-gpu==1.19.2 insightface==0.7.3 || true

# PuLID deps (albumentations is pulled by insightface.app.mask_renderer;
# facenet_pytorch is imported by lldacing's pulidflux.py)
RUN pip install --no-cache-dir \
      facexlib \
      scikit-image \
      hf_transfer \
      albumentations \
      facenet_pytorch \
      timm

# huggingface_hub version pin (compat with transformers 5.x)
RUN pip install --no-cache-dir --upgrade 'huggingface_hub>=2.4,<3'

# Restore torch 2.8 + cu128 — ComfyUI / PuLID requirements may have downgraded it to 2.2
RUN pip install --no-cache-dir --force-reinstall --index-url https://download.pytorch.org/whl/cu128 \
      torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0

# numpy 2.x matches torch 2.8 ABI (torch compiled against NumPy 2.0 C-API)
RUN pip install --no-cache-dir --upgrade 'numpy>=2.0,<2.3'

# Sanity check — transformers imports cleanly AND torch is 2.8
RUN python -c "import torch; assert torch.__version__.startswith('2.8'), torch.__version__; print('torch', torch.__version__)"
RUN python -c "from transformers import CLIPTokenizer; print('transformers OK')"

WORKDIR /app
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY workflows/ ./workflows/
RUN chmod +x scripts/start.sh

ENV COMFY_PORT=8188 \
    PYTHONPATH=/comfyui

CMD ["/app/scripts/start.sh"]
