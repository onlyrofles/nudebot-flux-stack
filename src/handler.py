"""
Runpod Serverless handler for Flux + PuLID + Chroma pilot stack.

Same input/output contract as SDXL stack (nudebot-photo-stack):
  input:  {"workflow": <ComfyUI API JSON>, "face_b64": "<base64>", "face2_b64": "<base64>"}
  output: {"images": [{"filename": "...", "data": "<base64>", "type": "base64"}]}
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import runpod

COMFY_HOST = os.environ.get("COMFY_HOST", "127.0.0.1")
COMFY_PORT = int(os.environ.get("COMFY_PORT", "8188"))
COMFY_URL = f"http://{COMFY_HOST}:{COMFY_PORT}"
POLL_INTERVAL = 0.4
MAX_WAIT = 900  # Flux generation slower, give 15 min
COMFY_BOOT_WAIT = 2400  # 40 min — Chroma+PuLID+T5 first-boot downloads can be ~20GB


def _http(method: str, path: str, body: dict | None = None, timeout: int = 30):
    url = COMFY_URL + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={"Content-Type": "application/json"} if data else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode() or "{}")


def _upload_image(name: str, b64: str) -> None:
    raw = base64.b64decode(b64.split(",", 1)[-1])
    boundary = "----nudebot" + uuid.uuid4().hex
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{name}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + raw + (
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
        f"--{boundary}--\r\n"
    ).encode()
    req = urllib.request.Request(
        COMFY_URL + "/upload/image",
        data=body, method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        r.read()


def _queue(workflow: dict) -> str:
    resp = _http("POST", "/prompt", {"prompt": workflow, "client_id": uuid.uuid4().hex})
    pid = resp.get("prompt_id")
    if not pid:
        raise RuntimeError(f"ComfyUI /prompt returned no id: {resp}")
    return pid


def _wait(prompt_id: str) -> dict:
    deadline = time.monotonic() + MAX_WAIT
    while time.monotonic() < deadline:
        h = _http("GET", f"/history/{prompt_id}")
        entry = h.get(prompt_id)
        if entry and entry.get("status", {}).get("completed"):
            return entry
        if entry and entry.get("status", {}).get("status_str") == "error":
            msgs = entry.get("status", {}).get("messages", [])
            raise RuntimeError(f"ComfyUI error: {msgs}")
        time.sleep(POLL_INTERVAL)
    raise RuntimeError("ComfyUI job timeout")


def _collect_images(entry: dict) -> list[dict]:
    out: list[dict] = []
    for node_id, node_out in (entry.get("outputs") or {}).items():
        for im in node_out.get("images") or []:
            fn = im.get("filename")
            sub = im.get("subfolder") or ""
            typ = im.get("type") or "output"
            qs = urllib.parse.urlencode({"filename": fn, "subfolder": sub, "type": typ})
            with urllib.request.urlopen(COMFY_URL + "/view?" + qs, timeout=60) as r:
                data = r.read()
            out.append({
                "filename": fn,
                "type": "base64",
                "data": base64.b64encode(data).decode("ascii"),
            })
    return out


def _wait_comfy_up(timeout: int = COMFY_BOOT_WAIT) -> bool:
    """Wait for ComfyUI to boot and models to be ready on first cold start."""
    deadline = time.monotonic() + timeout
    started = time.monotonic()
    models_dir = os.environ.get("MODELS_DIR", "/runpod-volume/models")
    chroma = os.path.join(models_dir, "unet", "chroma-unlocked-v50.safetensors")
    t5 = os.path.join(models_dir, "clip", "t5xxl_fp8_e4m3fn.safetensors")
    pulid = os.path.join(models_dir, "pulid", "pulid_flux_v0.9.1.safetensors")
    last_print = 0.0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(COMFY_URL + "/system_stats", timeout=5) as r:
                if r.status == 200:
                    print(f"[handler] ComfyUI up after {int(time.monotonic() - started)}s", flush=True)
                    return True
        except Exception:
            pass
        now = time.monotonic()
        if now - last_print >= 15:
            last_print = now
            sizes = []
            for label, p in (("chroma", chroma), ("t5", t5), ("pulid", pulid)):
                try:
                    sz = os.path.getsize(p) if os.path.exists(p) else 0
                    sizes.append(f"{label}={sz/1e6:.0f}MB")
                except Exception:
                    sizes.append(f"{label}=?")
            print(f"[handler] waiting ComfyUI; {' '.join(sizes)}", flush=True)
        time.sleep(2)
    return False


def handler(event: dict) -> dict:
    inp = event.get("input") or {}

    if inp.get("test") is True:
        return {"ok": True, "handler": "alive", "stack": "flux"}

    wf = inp.get("workflow")
    if not isinstance(wf, dict) or not wf:
        return {"error": "input.workflow is required and must be a JSON object"}

    if not _wait_comfy_up():
        return {"error": f"ComfyUI did not come up within {COMFY_BOOT_WAIT}s"}

    for name_key, upload_name in (("face_b64", "face.png"), ("face2_b64", "face2.png")):
        b64 = inp.get(name_key)
        if b64:
            try:
                _upload_image(upload_name, b64)
            except Exception as e:
                return {"error": f"face upload failed ({name_key}): {e}"}

    try:
        pid = _queue(wf)
        entry = _wait(pid)
        images = _collect_images(entry)
    except Exception as e:
        return {"error": str(e)}

    if not images:
        return {"error": "no images in ComfyUI output"}
    return {"images": images}


runpod.serverless.start({"handler": handler})
