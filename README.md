# nudebot-flux-stack — Flux + PuLID + Chroma pilot

Separate pilot stack to evaluate Flux-based image generation against current
SDXL + IPAdapter pipeline (`nudebot-photo-stack`).

## Stack

- **Chroma v50** — community NSFW-trained Flux variant (Apache 2.0),
  `lodestones/Chroma` on HF. Self-contained UNET, uses Flux VAE/CLIP/T5.
- **PuLID for Flux** — identity transfer, `balazik/ComfyUI-PuLID-Flux-Enhanced`
  node + `guozinan/PuLID` weights. Better identity preservation than
  IPAdapter FaceID without expression lock-in.
- **ComfyUI** — same backbone as SDXL stack.

## Models downloaded on first boot (~20 GB)

| File | Size | Source |
|---|---|---|
| `unet/chroma-unlocked-v50.safetensors` | ~8.9 GB | `lodestones/Chroma` |
| `clip/t5xxl_fp8_e4m3fn.safetensors` | ~4.9 GB | `comfyanonymous/flux_text_encoders` |
| `clip/clip_l.safetensors` | ~250 MB | `comfyanonymous/flux_text_encoders` |
| `vae/ae.safetensors` | ~335 MB | `Comfy-Org/Lumina_Image_2.0_Repackaged` |
| `pulid/pulid_flux_v0.9.1.safetensors` | ~1.1 GB | `guozinan/PuLID` |
| `clip_vision/EVA02_CLIP_L_336_psz14_s6B.pt` | ~1.4 GB | `QuanSun/EVA-CLIP` |
| `insightface/models/antelopev2/*` | ~360 MB | `MonsterMMORPG/tools` |

Shares `/runpod-volume/models` with SDXL stack where possible (insightface,
pulid dirs) — only Flux-specific files added.

## Handler contract

Same as `nudebot-photo-stack`:

```json
{
  "input": {
    "workflow": { "...ComfyUI API JSON...": "..." },
    "face_b64": "<optional base64>",
    "face2_b64": "<optional>"
  }
}
```

Returns `{"images": [{"filename": "...", "data": "<base64>", "type": "base64"}]}`.

## Build and push

```bash
docker build -t onlyrofles/nudebot-flux-stack:test1 .
docker push onlyrofles/nudebot-flux-stack:test1
```

## Deploy to RunPod

Separate serverless endpoint from SDXL one. Points to shared network volume
so models cache once and persist. Suggested GPU: RTX 4090 (24 GB) —
sufficient for Chroma fp8 + PuLID.

## Test workflow

`workflows/photo_flux_pulid.json` — reference workflow with placeholders:
`{PROMPT}`, `{NEGATIVE_PROMPT}`, `{SEED}`, `{STEPS}`, `{CFG}`, `{WIDTH}`,
`{HEIGHT}`.

Default sampler: `euler` + `beta` scheduler (recommended for Chroma).
Default CFG for Chroma: 4.0–6.0 (works with CFG unlike pure Flux dev).
Default steps: 30–40.
