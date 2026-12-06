# AVSPro face server: real-time Face Only swap (Lite and Ultra) for the AVSPro studio, on one RunPod GPU.
#
# Wire protocol (browser side: lib/selfFaceClient.ts in the site):
#   1. connect   wss://<host>/ws?session_token=<token minted by the AVSPro site>
#   2. client -> {"type": "reference", "image": "<base64 JPEG/PNG of the face to become>"}     (again at any time)
#      server -> {"type": "ready", "mode": "lite"|"ultra", "width": <px>, "quality": <0..1>, "fps": <n>}
#             or {"type": "error", "code": "no_face_in_reference", "message": "..."}  (socket stays open)
#   3. client -> binary [4-byte big-endian frame id][JPEG camera frame]
#      server -> binary [4-byte frame id][1 flag byte][JPEG output]   for every frame it received, in order:
#                flag 1 = face swapped, 2 = last swapped frame repeated (face lost for a moment),
#                     4 = pixelated (no face found), 8 = skipped (no JPEG; the client sent faster than the GPU)
#      The client keeps a few frames in flight and counts these answers, so a slow link lowers the frame rate instead of
#      building a delay.
#
# Privacy: a frame is never returned with an unswapped face (see engine.py). The site's raw-camera shield relies on it.
#
# Tokens are HMAC-SHA256 signed by the site (lib/selfFace.ts) with FACE_SERVER_SECRET:
#   base64url(json {"u": user, "s": session, "d": block_seconds, "m": "lite"|"ultra", "exp": unix_s, "n": nonce})
#   + "." + base64url(hmac). Single use; the stream closes after "d" (+ grace) and the browser opens the next block.
#
# Capacity is measured, not configured: the server times its own GPU work per mode and only admits a stream when the GPU
# can still serve every open stream at its frame rate (see free_slots()).

import asyncio
import base64
import hashlib
import hmac
import json
import os
import struct
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from engine import MODEL_DIR, Engine
from lipsync import LipsyncWorker

SECRET = os.environ.get("FACE_SERVER_SECRET", "").encode()
MAX_STREAMS = max(1, int(os.environ.get("FACE_MAX_STREAMS", "6")))
FPS = {"lite": int(os.environ.get("FACE_LITE_FPS", "25")), "ultra": int(os.environ.get("FACE_ULTRA_FPS", "25"))}
WIDTH = {"lite": int(os.environ.get("FACE_LITE_WIDTH", "640")), "ultra": int(os.environ.get("FACE_ULTRA_WIDTH", "960"))}
QUALITY = {"lite": float(os.environ.get("FACE_LITE_QUALITY", "0.72")), "ultra": float(os.environ.get("FACE_ULTRA_QUALITY", "0.82"))}
GPU_BUDGET = 0.8  # share of each GPU-second live streams may use; the rest is headroom for jitter
JOB_LOAD = 0.45  # GPU share kept free for a running lip-sync job (live streams still come first)
HANDSHAKE_TIMEOUT_S = 30
IDLE_TIMEOUT_S = 30
BLOCK_GRACE_S = 15
DEFAULT_BLOCK_S = 600
MAX_REFERENCE_BYTES = 12 * 1024 * 1024
MAX_FRAME_BYTES = 3 * 1024 * 1024
HOLD_S = 1.0  # repeat the last swapped frame this long when the face is lost, then pixelate
IDLE_STOP_S = int(os.environ.get("FACE_IDLE_STOP_S", "120"))

FLAG_SWAPPED, FLAG_HELD, FLAG_PIXELATED, FLAG_SKIPPED = 1, 2, 4, 8

app = FastAPI(title="AVSPro face server", docs_url=None, redoc_url=None)
engine: Engine | None = None
lipsync: LipsyncWorker | None = None
pool = ThreadPoolExecutor(max_workers=max(4, MAX_STREAMS + 2), thread_name_prefix="face")
streams: dict[int, dict] = {}  # id -> {"mode", "user", "frames", "started"}
user_streams: dict[str, int] = {}
# nonce -> {"until": block end (epoch s), "conn": id of the connection using it, "ws": that socket, "closed_at": epoch s}
# A block token works for ONE connection at a time until the block ends: a dropped browser may re-attach with it (the
# newer connection takes over), like VectorClone's 30-second re-attach. A different block always needs a new token.
blocks: dict[str, dict] = {}
REATTACH_S = 45
est_ms: dict[str, float] = {"lite": 12.0, "ultra": 30.0}  # GPU ms per frame (one face); measured at warm-up, then EMA
stats = {"started_at": time.time(), "streams_total": 0, "frames": 0, "skipped": 0, "no_face": 0}
last_activity = time.time()
_next_id = 0


# ---------------------------------------------------------------- capacity

MIN_FPS = int(os.environ.get("FACE_MIN_FPS", "10"))  # below this a stream is not worth serving on this GPU
CPU_TEST = os.environ.get("FACE_ALLOW_CPU") == "1"  # local test run without a GPU: admit one (very slow) stream


def stream_fps(mode: str) -> int:
    """Frame rate a new stream of `mode` gets: the configured rate, lowered when this GPU is too slow to serve it there
    (a slower GPU, or a first warm-up that measured high) instead of refusing every stream."""
    fit = int(GPU_BUDGET * 1000.0 / max(1.0, est_ms[mode]))
    return max(MIN_FPS, min(FPS[mode], fit))


def stream_load(mode: str) -> float:
    return est_ms[mode] * stream_fps(mode) / 1000.0


def used_load() -> float:
    jobs = JOB_LOAD if (lipsync is not None and lipsync.running()) else 0.0
    return sum(est_ms[s["mode"]] * s.get("target_fps", FPS[s["mode"]]) / 1000.0 for s in streams.values()) + jobs


def free_slots(mode: str) -> int:
    if engine is None:
        return 0
    room = MAX_STREAMS - len(streams)
    if room <= 0:
        return 0
    if not streams:
        return 1 if CPU_TEST or stream_fps(mode) * est_ms[mode] <= 1000.0 else 0  # an idle pod takes one stream it can serve
    n = int((GPU_BUDGET - used_load()) // stream_load(mode))
    return max(0, min(room, n))


# ---------------------------------------------------------------- tokens

def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def verify_token(token: str) -> dict | None:
    if not SECRET or not token or token.count(".") != 1:
        return None
    body, sig = token.split(".")
    want = hmac.new(SECRET, body.encode(), hashlib.sha256).digest()
    try:
        if not hmac.compare_digest(want, _b64d(sig)):
            return None
        claims = json.loads(_b64d(body))
    except Exception:
        return None
    now = time.time()
    if not isinstance(claims, dict):
        return None
    if claims.get("m") not in FPS:
        return None
    nonce = str(claims.get("n", ""))
    if not nonce:
        return None
    for k, b in list(blocks.items()):
        if b["until"] < now:
            blocks.pop(k, None)
    entry = blocks.get(nonce)
    if entry is None:
        if float(claims.get("exp", 0)) < now:
            return None
        try:
            block_s = max(60.0, float(claims.get("d", DEFAULT_BLOCK_S)))
        except (TypeError, ValueError):
            block_s = float(DEFAULT_BLOCK_S)
        entry = {"until": now + block_s + BLOCK_GRACE_S, "conn": 0, "ws": None, "closed_at": now}
        blocks[nonce] = entry
    elif entry["ws"] is None and now - entry["closed_at"] > REATTACH_S:
        return None
    claims["_nonce"] = nonce
    return claims


# ---------------------------------------------------------------- lifecycle

@app.on_event("startup")
async def _load():
    global engine, lipsync
    if not SECRET:
        raise RuntimeError("FACE_SERVER_SECRET is not set")
    lipsync = LipsyncWorker(MODEL_DIR)
    loop = asyncio.get_running_loop()
    engine = await loop.run_in_executor(pool, Engine)
    est_ms["lite"] = engine.warm_ms["lite_ms"] + 2.0
    est_ms["ultra"] = engine.warm_ms["ultra_ms"] + 3.0
    asyncio.create_task(_idle_watch())
    print(
        f"[server] ready: est_ms={est_ms} fps lite={stream_fps('lite')} ultra={stream_fps('ultra')} "
        f"free_lite={free_slots('lite')} free_ultra={free_slots('ultra')}",
        flush=True,
    )


def _touch():
    global last_activity
    last_activity = time.time()


def _stop_this_pod() -> bool:
    """Stop this RunPod pod with its own pod-scoped key (RunPod sets RUNPOD_API_KEY / RUNPOD_POD_ID in every pod)."""
    pod, key = os.environ.get("RUNPOD_POD_ID"), os.environ.get("RUNPOD_API_KEY")
    if not pod:
        return False
    if key:
        try:
            req = urllib.request.Request(
                f"https://api.runpod.io/v2/pods/{pod}/action",
                data=json.dumps({"action": "stop"}).encode(),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as res:
                if 200 <= res.status < 300:
                    return True
        except Exception as exc:
            print(f"[server] idle stop via API failed: {exc!r}", flush=True)
    try:
        return subprocess.run(["runpodctl", "pod", "stop", pod], timeout=30).returncode == 0
    except Exception as exc:
        print(f"[server] idle stop via runpodctl failed: {exc!r}", flush=True)
        return False


def busy() -> bool:
    return bool(streams) or (lipsync is not None and lipsync.running())


async def _idle_watch():
    if IDLE_STOP_S <= 0 or not os.environ.get("RUNPOD_POD_ID"):
        return
    while True:
        await asyncio.sleep(30)
        if not busy() and time.time() - last_activity >= IDLE_STOP_S:
            print(f"[server] idle for {IDLE_STOP_S}s: stopping this pod", flush=True)
            if await asyncio.get_running_loop().run_in_executor(None, _stop_this_pod):
                return
            _touch()


@app.get("/health")
async def health():
    ready = engine is not None
    return JSONResponse(
        {
            "ok": ready,
            "kind": "face",
            "active": len(streams),
            "active_lite": sum(1 for s in streams.values() if s["mode"] == "lite"),
            "active_ultra": sum(1 for s in streams.values() if s["mode"] == "ultra"),
            "free_lite": free_slots("lite"),
            "free_ultra": free_slots("ultra"),
            "load": round(used_load(), 3),
            "est_ms": {k: round(v, 1) for k, v in est_ms.items()},
            "stream_fps": {m: stream_fps(m) for m in FPS},
            "warm_ms": {k: round(v, 1) for k, v in (engine.warm_ms.items() if ready else [])},
            "fps": {str(i): round(s["fps"], 1) for i, s in streams.items()},
            "frames": stats["frames"],
            "skipped": stats["skipped"],
            "no_face": stats["no_face"],
            "users": [hashlib.sha256(u.encode()).hexdigest()[:16] for u in user_streams],
            "jobs": lipsync.info() if lipsync is not None else None,
            "idle_s": 0 if busy() else int(time.time() - last_activity),
            "idle_stop_s": IDLE_STOP_S,
            "uptime_s": int(time.time() - stats["started_at"]),
        },
        headers={"Cache-Control": "no-store"},
    )


# ---------------------------------------------------------------- lip-sync jobs (lipsync.py)

def job_auth_ok(request: Request, job_id: str) -> bool:
    """X-Job-Auth = hex HMAC-SHA256(secret, "job:<id>:<X-Job-Exp>"), signed by the site (lib/selfLipsync.ts)."""
    sig = request.headers.get("x-job-auth", "")
    exp = request.headers.get("x-job-exp", "")
    if not SECRET or not sig or not exp.isdigit() or int(exp) < time.time():
        return False
    want = hmac.new(SECRET, f"job:{job_id}:{exp}".encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(want, sig)


def _job_id_ok(job_id) -> bool:
    return isinstance(job_id, str) and 8 <= len(job_id) <= 64 and all(c.isalnum() or c == "-" for c in job_id)


@app.post("/jobs/lipsync")
async def submit_lipsync(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "bad json"}, status_code=400)
    job_id = body.get("job_id")
    if not _job_id_ok(job_id) or not job_auth_ok(request, job_id):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    urls = [body.get(k) for k in ("video_url", "audio_url", "upload_url")]
    if not all(isinstance(u, str) and u.startswith("https://") for u in urls):
        return JSONResponse({"error": "video_url, audio_url and upload_url must be https URLs"}, status_code=400)
    if lipsync is None:
        return JSONResponse({"error": "starting"}, status_code=503)
    _touch()
    return JSONResponse(lipsync.submit(job_id, *urls))


@app.get("/jobs/{job_id}")
async def job_status(job_id: str, request: Request):
    if not _job_id_ok(job_id) or not job_auth_ok(request, job_id):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    st = lipsync.status(job_id) if lipsync is not None else None
    if st is None:
        return JSONResponse({"error": "unknown job"}, status_code=404)
    _touch()
    return JSONResponse(st, headers={"Cache-Control": "no-store"})


# ---------------------------------------------------------------- frame work (runs in the thread pool)

def _decode(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _encode(frame: np.ndarray, quality: float) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality * 100)])
    return buf.tobytes() if ok else b""


def _pixelate(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (max(1, w // 32), max(1, h // 32)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def _smooth(faces, prev):
    """Light temporal smoothing of the landmarks of faces that barely moved (less jitter, no lag on real motion)."""
    if not prev:
        return faces
    for f in faces:
        cx, cy = (f.bbox[0] + f.bbox[2]) / 2, (f.bbox[1] + f.bbox[3]) / 2
        w = max(1.0, f.bbox[2] - f.bbox[0])
        best, bd = None, 1e9
        for p in prev:
            d = np.hypot(cx - p[0], cy - p[1])
            if d < bd:
                best, bd = p, d
        if best is not None and bd < 0.08 * w:
            f.kps = 0.6 * f.kps + 0.4 * best[2]
    return faces


def process_frame(data: bytes, latent: np.ndarray, mode: str, prev_faces: list):
    """-> (flag, jpeg, gpu_ms, faces_for_smoothing). Never returns an unswapped face."""
    frame = _decode(data)
    if frame is None:
        return FLAG_SKIPPED, b"", 0.0, prev_faces
    engine.timer.reset()
    faces = engine.detect(frame)
    if not faces:
        return FLAG_PIXELATED, b"", engine.timer.ms, []  # caller decides: repeat last swapped frame or pixelate
    faces = _smooth(faces, prev_faces)
    engine.swap_faces(frame, faces, latent, ultra=(mode == "ultra"))
    jpeg = _encode(frame, QUALITY[mode])
    new_prev = [((f.bbox[0] + f.bbox[2]) / 2, (f.bbox[1] + f.bbox[3]) / 2, f.kps) for f in faces]
    return FLAG_SWAPPED, jpeg, engine.timer.ms / max(1, len(faces)), new_prev


def pixelated_jpeg(data: bytes, mode: str) -> bytes:
    frame = _decode(data)
    return _encode(_pixelate(frame), QUALITY[mode]) if frame is not None else b""


def reference_latent(b64: str):
    raw = base64.b64decode(b64.split(",", 1)[-1], validate=False)
    if len(raw) > MAX_REFERENCE_BYTES:
        return None
    img = _decode(raw)
    if img is None:
        return None
    return engine.reference_latent(img)


# ---------------------------------------------------------------- the stream

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    global _next_id
    claims = verify_token(ws.query_params.get("session_token", ""))
    await ws.accept()
    if claims is None:
        await ws.close(code=4401, reason="invalid or expired session token")
        return
    if engine is None:
        await ws.close(code=1013, reason="face model is loading")
        return
    mode = claims["m"]
    user = str(claims.get("u", ""))
    entry = blocks[claims["_nonce"]]
    old_ws = entry["ws"]
    if old_ws is not None:  # re-attach: this connection takes over the block from the one that dropped
        try:
            await old_ws.close(code=4409, reason="re-attached elsewhere")
        except Exception:
            pass
    renewing = bool(user) and user_streams.get(user, 0) == 1  # the next block connects before the old one closes
    if free_slots(mode) < 1 and not renewing:
        await ws.close(code=1013, reason="face server is full")
        return
    _next_id += 1
    sid = _next_id
    entry["conn"], entry["ws"] = sid, ws
    fps = stream_fps(mode)
    streams[sid] = {"mode": mode, "user": user, "fps": 0.0, "target_fps": fps}
    if user:
        user_streams[user] = user_streams.get(user, 0) + 1
    stats["streams_total"] += 1
    _touch()
    loop = asyncio.get_running_loop()

    deadline = time.monotonic() + (entry["until"] - time.time())

    state = {"latent": None, "prev": [], "last_jpeg": b"", "last_swap_at": 0.0}
    slot: list = []  # newest frame waiting for the GPU: [(frame_id, bytes)]
    wake = asyncio.Event()
    send_lock = asyncio.Lock()
    fps_window: list[float] = []

    async def send_frame(fid: int, flag: int, jpeg: bytes):
        async with send_lock:
            await ws.send_bytes(struct.pack(">IB", fid, flag) + jpeg)

    async def worker():
        while True:
            await wake.wait()
            wake.clear()
            while slot:
                fid, data = slot.pop()
                latent = state["latent"]
                if latent is None:
                    await send_frame(fid, FLAG_SKIPPED, b"")
                    continue
                flag, jpeg, gpu_ms, prev = await loop.run_in_executor(pool, process_frame, data, latent, mode, state["prev"])
                state["prev"] = prev
                stats["frames"] += 1
                now = time.monotonic()
                if flag == FLAG_SWAPPED:
                    est_ms[mode] = 0.95 * est_ms[mode] + 0.05 * gpu_ms
                    state["last_jpeg"], state["last_swap_at"] = jpeg, now
                elif flag == FLAG_PIXELATED:
                    stats["no_face"] += 1
                    if state["last_jpeg"] and now - state["last_swap_at"] < HOLD_S:
                        flag, jpeg = FLAG_HELD, state["last_jpeg"]
                    else:
                        jpeg = await loop.run_in_executor(pool, pixelated_jpeg, data, mode)
                fps_window.append(now)
                while fps_window and now - fps_window[0] > 2.0:
                    fps_window.pop(0)
                streams[sid]["fps"] = len(fps_window) / 2.0
                await send_frame(fid, flag, jpeg)
                _touch()

    task = asyncio.create_task(worker())
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                await ws.close(code=1000, reason="face block ended")
                break
            msg = await asyncio.wait_for(ws.receive(), timeout=min(IDLE_TIMEOUT_S, left))
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text") is not None:
                try:
                    obj = json.loads(msg["text"])
                except Exception:
                    continue
                if isinstance(obj, dict) and obj.get("type") == "reference" and isinstance(obj.get("image"), str):
                    lat = await loop.run_in_executor(pool, reference_latent, obj["image"])
                    if lat is None:
                        await ws.send_text(json.dumps({
                            "type": "error", "code": "no_face_in_reference",
                            "message": "No clear face was found in the reference photo. Use a well-lit, front-facing photo.",
                        }))
                    else:
                        state["latent"] = lat
                        await ws.send_text(json.dumps({
                            "type": "ready", "mode": mode, "width": WIDTH[mode], "quality": QUALITY[mode], "fps": fps,
                        }))
                continue
            data = msg.get("bytes")
            if not data or len(data) < 5 or len(data) > MAX_FRAME_BYTES:
                continue
            (fid,) = struct.unpack(">I", data[:4])
            if slot:  # the GPU is behind: answer the waiting frame as skipped, keep the newest
                old_fid, _ = slot.pop()
                stats["skipped"] += 1
                await send_frame(old_fid, FLAG_SKIPPED, b"")
            slot.append((fid, data[4:]))
            wake.set()
    except (WebSocketDisconnect, asyncio.TimeoutError):
        pass
    except Exception as exc:
        print(f"[server] stream error: {exc!r}", flush=True)
        try:
            await ws.close(code=1011, reason="face server error")
        except Exception:
            pass
    finally:
        task.cancel()
        if entry["conn"] == sid:
            entry["ws"], entry["closed_at"] = None, time.time()
        streams.pop(sid, None)
        if user:
            n = user_streams.get(user, 1) - 1
            if n > 0:
                user_streams[user] = n
            else:
                user_streams.pop(user, None)
        _touch()
