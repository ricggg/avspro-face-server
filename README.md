# AVSPro face server

Real-time **Face Only** swap for AVSPro.tech (Lite and Ultra), self-hosted on one RunPod GPU. The AVSPro site starts
and stops these pods on its own (`lib/selfFace.ts` in the site); a pod switches itself off after 2 idle minutes.

| Mode  | Pipeline                                         | Default stream     |
|-------|--------------------------------------------------|--------------------|
| Lite  | SCRFD detection + inswapper_128                  | 640 px, 25 fps     |
| Ultra | Lite + GFPGAN 1.4 face restoration (512 px)      | 960 px, 25 fps     |

Models (downloaded to `/workspace/face-models` on first start):
- `det_10g.onnx`, `w600k_r50.onnx`: InsightFace buffalo_l. **Commercial use needs a licence from InsightFace.**
- `inswapper_128_fp16.onnx`: InsightFace inswapper. **Commercial use needs a licence from InsightFace.**
- `gfpgan_1.4.onnx`: GFPGAN (Apache-2.0), ONNX export from FaceFusion's model assets.

## Pod

- Image: `runpod/pytorch:2.2.0-cu1281-torch280-ubuntu2404`, GPU RTX 5090 (or 4090), HTTP port 8000, 30 GB disk.
- Environment: `FACE_SERVER_SECRET` (set by the site), optional `FACE_*` settings (see `server.py` / `engine.py`).
- Start command: `bash -c "curl -fsSL https://raw.githubusercontent.com/ricggg/avspro-face-server/main/start.sh | bash"`

## Protocol

See the header of `server.py`. In short: WebSocket `/ws?session_token=…`, a `reference` JSON message with the face
photo, then `[4-byte frame id][JPEG]` camera frames in and `[4-byte frame id][flag][JPEG]` swapped frames out. A frame
is never sent back with an unswapped face: when no face is found the last swapped frame is repeated briefly, then the
frame is pixelated.
