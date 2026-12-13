"""
Download Flux-dev + PuLID + LoRAs to /runpod-volume at first boot.
Skips files that already exist. Uses hf_transfer for multi-stream download.

Total: ~21 GB.

  - unet/flux1-dev-fp8.safetensors             ~11.9 GB (Flux-dev fp8, Kijai repack)
  - clip/t5xxl_fp8_e4m3fn.safetensors          ~4.9 GB (Flux T5 text encoder, fp8)
  - clip/clip_l.safetensors                    ~250 MB (Flux CLIP-L)
  - vae/ae.safetensors                         ~335 MB (Flux VAE)
  - pulid/pulid_flux_v0.9.1.safetensors        ~1.1 GB (PuLID for Flux weights)
  - clip_vision/EVA02_CLIP_L_336_psz14_s6B.pt  ~1.4 GB (EVA-CLIP for PuLID)
  - insightface/models/antelopev2/*            ~360 MB (face recog for PuLID+ReActor)
  - loras/flux_uncensored.safetensors          ~700 MB (NSFW general, kenerateai)
  - loras/flux_realism.safetensors             ~650 MB (photorealism, XLabs-AI)
  - insightface/inswapper_128.onnx             ~554 MB (ReActor face-swap model)
"""
from __future__ import annotations

import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "300")

from huggingface_hub import hf_hub_download

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/runpod-volume/models"))
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip() or None

# (subdir, filename_local, repo_id, repo_file, expected_min_size)
HF_FILES: list[tuple[str, str, str, str, int]] = [
    # Flux-dev fp8 — Kijai repack, not gated, works with PuLID-Flux
    (
        "unet",
        "flux1-dev-fp8.safetensors",
        "Kijai/flux-fp8",
        "flux1-dev-fp8.safetensors",
        10_000_000_000,
    ),
    # Flux text encoders (shared with Chroma)
    (
        "clip",
        "t5xxl_fp8_e4m3fn.safetensors",
        "comfyanonymous/flux_text_encoders",
        "t5xxl_fp8_e4m3fn.safetensors",
        4_500_000_000,
    ),
    (
        "clip",
        "clip_l.safetensors",
        "comfyanonymous/flux_text_encoders",
        "clip_l.safetensors",
        200_000_000,
    ),
    # Flux VAE
    (
        "vae",
        "ae.safetensors",
        "Comfy-Org/Lumina_Image_2.0_Repackaged",
        "split_files/vae/ae.safetensors",
        300_000_000,
    ),
    # PuLID for Flux weights
    (
        "pulid",
        "pulid_flux_v0.9.1.safetensors",
        "guozinan/PuLID",
        "pulid_flux_v0.9.1.safetensors",
        1_000_000_000,
    ),
    # EVA-CLIP for PuLID
    (
        "clip_vision",
        "EVA02_CLIP_L_336_psz14_s6B.pt",
        "QuanSun/EVA-CLIP",
        "EVA02_CLIP_L_336_psz14_s6B.pt",
        1_300_000_000,
    ),
    # NSFW uncensored Flux LoRA (general concept unlock)
    (
        "loras",
        "flux_uncensored.safetensors",
        "kenerateai/Flux-uncensored",
        "lora.safetensors",
        200_000_000,
    ),
    # Photorealism Flux LoRA (XLabs-AI, pushes amateur photo look)
    (
        "loras",
        "flux_realism.safetensors",
        "XLabs-AI/flux-RealismLora",
        "lora.safetensors",
        200_000_000,
    ),
    # ReActor face-swap model: swaps the reference face onto the generated
    # face after sampling, pushing identity similarity to near-1:1.
    # Mirror of InsightFace's inswapper_128; original repo was pulled.
    (
        "insightface",
        "inswapper_128.onnx",
        "ezioruan/inswapper_128.onnx",
        "inswapper_128.onnx",
        400_000_000,
    ),
]


def _hf(sub: str, fname: str, repo: str, repo_file: str, min_size: int) -> bool:
    d = MODELS_DIR / sub
    d.mkdir(parents=True, exist_ok=True)
    dst = d / fname
    if dst.exists() and dst.stat().st_size >= min_size:
        print(f"[skip] {dst} already present ({dst.stat().st_size / 1e9:.2f} GB)", flush=True)
        return True
    print(f"[hf] downloading {repo}/{repo_file} -> {dst}", flush=True)
    try:
        path = hf_hub_download(
            repo_id=repo,
            filename=repo_file,
            local_dir=str(d),
            local_dir_use_symlinks=False,
            token=HF_TOKEN,
            resume_download=True,
        )
        p = Path(path)
        if p.resolve() != dst.resolve():
            if dst.exists():
                dst.unlink()
            p.rename(dst)
        print(f"[hf] OK {dst.stat().st_size / 1e9:.2f} GB", flush=True)
        return True
    except Exception as e:
        print(f"[hf] FAILED: {e}", flush=True)
        return False


ANTELOPE_URL = "https://huggingface.co/MonsterMMORPG/tools/resolve/main/antelopev2.zip"
ANTELOPE_MIN = 300_000_000


def _urldl(url: str, dst: Path, min_size: int) -> bool:
    print(f"[dl] {url} -> {dst}", flush=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as r, tmp.open("wb") as f:
            shutil.copyfileobj(r, f, length=4 * 1024 * 1024)
    except Exception as e:
        print(f"[dl] FAILED: {e}", flush=True)
        tmp.unlink(missing_ok=True)
        return False
    if min_size and tmp.stat().st_size < min_size:
        print(f"[dl] too small ({tmp.stat().st_size} < {min_size})", flush=True)
        tmp.unlink(missing_ok=True)
        return False
    tmp.rename(dst)
    print(f"[dl] OK {dst.stat().st_size / 1e9:.2f} GB", flush=True)
    return True


def _ensure_antelope() -> bool:
    """antelopev2 — face recog model for PuLID + ReActor."""
    d = MODELS_DIR / "insightface" / "models" / "antelopev2"
    marker = d / "glintr100.onnx"
    if marker.exists() and marker.stat().st_size > 200_000_000:
        print(f"[skip] antelopev2 already present", flush=True)
        return True
    d.parent.mkdir(parents=True, exist_ok=True)
    zip_path = MODELS_DIR / "insightface" / "antelopev2.zip"
    if not _urldl(ANTELOPE_URL, zip_path, ANTELOPE_MIN):
        return False
    try:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(MODELS_DIR / "insightface" / "models")
    except Exception as e:
        print(f"[antelope] extract failed: {e}", flush=True)
        return False
    zip_path.unlink(missing_ok=True)
    print(f"[antelope] extracted to {d}", flush=True)
    return True


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ok = True
    for sub, fname, repo, repo_file, min_size in HF_FILES:
        if not _hf(sub, fname, repo, repo_file, min_size):
            ok = False
    if not _ensure_antelope():
        ok = False
    print(f"[done] all models {'ready' if ok else 'INCOMPLETE'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
