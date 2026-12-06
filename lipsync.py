# AVSPro face server: TalkSync (video lip sync) jobs with LatentSync 1.6 (ByteDance, Apache-2.0), on the same pod as the
# live Face Only streams.
#
# The site (lib/selfLipsync.ts) submits {job_id, video_url, audio_url, upload_url}; this module downloads both files,
# runs LatentSync in its own process (its Python packages live in a separate virtualenv, /workspace/ls-venv, so they
# cannot break the live face server), and PUTs the finished MP4 to the signed Supabase upload URL the site created.
# The site polls GET /jobs/<id> and reads the result from its own storage, so a pod that stops afterwards loses nothing.
#
# The first job on a fresh pod installs LatentSync and downloads its checkpoints (several GB) before it starts. One job
# runs at a time; while one runs the pod counts as busy (no idle stop) and offers fewer live streams.

import os
import shutil
import subprocess
import threading
import time
import urllib.request
import uuid

LS_COMMIT = "a229c3948406bc2cf6eaf4873e662e70c6a04746"
LS_DIR = os.environ.get("LATENTSYNC_DIR", "/workspace/LatentSync")
LS_VENV = os.environ.get("LATENTSYNC_VENV", "/workspace/ls-venv")
JOB_DIR = "/workspace/lipsync-jobs"
STEPS = int(os.environ.get("LIPSYNC_STEPS", "20"))
GUIDANCE = os.environ.get("LIPSYNC_GUIDANCE", "1.5")
MAX_INPUT_BYTES = 500 * 1024 * 1024
JOB_TIMEOUT_S = 40 * 60
KEEP_DONE_S = 6 * 3600

# Packages LatentSync's inference imports (its requirements.txt also pins torch 2.5 and training/demo tools; torch,
# torchvision and onnxruntime come from the pod image / the face server, shared through --system-site-packages).
LS_PACKAGES = [
    "diffusers==0.32.2", "transformers==4.48.0", "accelerate==0.26.1", "einops==0.7.0", "omegaconf==2.3.0",
    "python_speech_features==0.6", "librosa==0.10.1", "scenedetect==0.6.1", "ffmpeg-python==0.2.0",
    "imageio==2.31.1", "imageio-ffmpeg==0.5.1", "kornia==0.8.0", "DeepCache==0.1.1", "huggingface-hub==0.30.2",
    "matplotlib", "soundfile", "cython", "insightface==0.7.3",
]

# decord (video/audio reader) has no wheel for this Python; LatentSync only uses its AudioReader at inference time.
DECORD_SHIM = '''
import subprocess
import numpy as np


class _Samples:
    def __init__(self, arr):
        self._arr = arr

    def asnumpy(self):
        return self._arr


class AudioReader:
    def __init__(self, path, sample_rate=16000, mono=True):
        out = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(int(sample_rate)), "-"],
            check=True, capture_output=True,
        ).stdout
        self._arr = np.frombuffer(out, dtype=np.float32).reshape(1, -1).copy()

    def __getitem__(self, idx):
        return _Samples(self._arr[:, idx] if isinstance(idx, slice) else self._arr[:, idx:idx + 1])

    def __len__(self):
        return self._arr.shape[1]


class VideoReader:
    def __init__(self, *a, **k):
        raise NotImplementedError("decord VideoReader is not available on this server")
'''


class LipsyncWorker:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.jobs: dict[str, dict] = {}
        self.queue: list[str] = []
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.setup_state = "not_started"  # not_started | installing | ready | failed
        self.setup_error = ""
        os.makedirs(JOB_DIR, exist_ok=True)
        threading.Thread(target=self._loop, name="lipsync", daemon=True).start()

    # ------------------------------------------------------------ public
    def running(self) -> bool:
        with self.lock:
            return any(j["status"] in ("queued", "preparing", "processing", "uploading") for j in self.jobs.values())

    def submit(self, job_id: str, video_url: str, audio_url: str, upload_url: str) -> dict:
        with self.lock:
            existing = self.jobs.get(job_id)
            if existing:  # the site retried the submit: same job, nothing runs twice
                return self._public(existing)
            job = {
                "id": job_id, "video_url": video_url, "audio_url": audio_url, "upload_url": upload_url,
                "status": "queued", "error": "", "created": time.time(), "finished": 0.0,
            }
            self.jobs[job_id] = job
            self.queue.append(job_id)
        self.wake.set()
        return self._public(job)

    def status(self, job_id: str) -> dict | None:
        with self.lock:
            job = self.jobs.get(job_id)
            return self._public(job) if job else None

    def info(self) -> dict:
        with self.lock:
            return {
                "setup": self.setup_state,
                "queued": len(self.queue),
                "running": sum(1 for j in self.jobs.values() if j["status"] in ("preparing", "processing", "uploading")),
            }

    @staticmethod
    def _public(job: dict) -> dict:
        return {"id": job["id"], "status": job["status"], "error": job["error"] or None}

    # ------------------------------------------------------------ setup
    def _sh(self, cmd: list[str], **kw):
        print(f"[lipsync] $ {' '.join(cmd)[:200]}", flush=True)
        subprocess.run(cmd, check=True, **kw)

    def _setup(self):
        if self.setup_state == "ready":
            return
        self.setup_state = "installing"
        try:
            if not shutil.which("ffmpeg"):
                self._sh(["bash", "-c", "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg"])
            if not os.path.isdir(os.path.join(LS_DIR, ".git")):
                self._sh(["git", "clone", "-q", "https://github.com/bytedance/LatentSync.git", LS_DIR])
                self._sh(["git", "-C", LS_DIR, "checkout", "-q", LS_COMMIT])
            py = os.path.join(LS_VENV, "bin", "python")
            if not os.path.exists(os.path.join(LS_VENV, ".deps-ok")):
                self._sh(["python", "-m", "venv", "--system-site-packages", LS_VENV])
                self._sh([py, "-m", "pip", "install", "-q", "--no-cache-dir", *LS_PACKAGES])
                try:
                    self._sh([py, "-m", "pip", "install", "-q", "--no-cache-dir", "decord==0.6.0"])
                except subprocess.CalledProcessError:
                    site = subprocess.run(
                        [py, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                        check=True, capture_output=True, text=True,
                    ).stdout.strip()
                    with open(os.path.join(site, "decord.py"), "w") as f:
                        f.write(DECORD_SHIM)
                open(os.path.join(LS_VENV, ".deps-ok"), "w").close()
            ck = os.path.join(LS_DIR, "checkpoints")
            if not os.path.exists(os.path.join(ck, "latentsync_unet.pt")):
                self._sh([
                    py, "-c",
                    "from huggingface_hub import hf_hub_download as d; "
                    f"d('ByteDance/LatentSync-1.6', 'latentsync_unet.pt', local_dir='{ck}'); "
                    f"d('ByteDance/LatentSync-1.6', 'whisper/tiny.pt', local_dir='{ck}')",
                ])
            # The face detector LatentSync uses (InsightFace buffalo_l): reuse the copy the face server downloaded.
            aux = os.path.join(ck, "auxiliary", "models", "buffalo_l")
            if not os.path.isdir(aux):
                zpath = os.path.join(self.model_dir, "buffalo_l.zip")
                os.makedirs(aux, exist_ok=True)
                if os.path.exists(zpath):
                    self._sh(["bash", "-c", f"cd '{aux}' && python -c \"import zipfile;zipfile.ZipFile('{zpath}').extractall('.')\" && "
                              "for f in */*.onnx; do [ -e \"$f\" ] && mv \"$f\" . ; done; true"])
            self.setup_state = "ready"
            print("[lipsync] LatentSync ready", flush=True)
        except Exception as exc:
            self.setup_state = "failed"
            self.setup_error = str(exc)[:300]
            print(f"[lipsync] setup failed: {exc!r}", flush=True)
            raise

    # ------------------------------------------------------------ jobs
    def _download(self, url: str, dest: str):
        req = urllib.request.Request(url, headers={"User-Agent": "avspro-face-server"})
        with urllib.request.urlopen(req, timeout=120) as res, open(dest, "wb") as f:
            total = 0
            while True:
                chunk = res.read(1 << 20)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_INPUT_BYTES:
                    raise RuntimeError("input file is too large")
                f.write(chunk)

    def _upload(self, path: str, url: str):
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            req = urllib.request.Request(url, data=f, method="PUT", headers={
                "Content-Type": "video/mp4", "Content-Length": str(size), "x-upsert": "true",
            })
            with urllib.request.urlopen(req, timeout=600) as res:
                if res.status >= 300:
                    raise RuntimeError(f"upload failed: {res.status}")

    def _run(self, job: dict):
        work = os.path.join(JOB_DIR, uuid.uuid4().hex)
        os.makedirs(work, exist_ok=True)
        try:
            job["status"] = "preparing"
            self._setup()
            video, audio, out = (os.path.join(work, n) for n in ("in.mp4", "in.audio", "out.mp4"))
            self._download(job["video_url"], video)
            self._download(job["audio_url"], audio)
            wav = os.path.join(work, "in.wav")
            self._sh(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", audio, "-ac", "1", "-ar", "16000", wav])
            job["status"] = "processing"
            env = dict(os.environ, PYTHONPATH=LS_DIR, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            self._sh([
                os.path.join(LS_VENV, "bin", "python"), "-m", "scripts.inference",
                "--unet_config_path", "configs/unet/stage2_512.yaml",
                "--inference_ckpt_path", "checkpoints/latentsync_unet.pt",
                "--inference_steps", str(STEPS), "--guidance_scale", GUIDANCE, "--enable_deepcache",
                "--video_path", video, "--audio_path", wav, "--video_out_path", out,
                "--temp_dir", os.path.join(work, "tmp"),
            ], cwd=LS_DIR, env=env, timeout=JOB_TIMEOUT_S)
            if not os.path.exists(out) or os.path.getsize(out) < 1000:
                raise RuntimeError("no video was produced")
            job["status"] = "uploading"
            self._upload(out, job["upload_url"])
            job["status"] = "completed"
        except subprocess.TimeoutExpired:
            job["status"], job["error"] = "failed", "Lip sync took too long."
        except subprocess.CalledProcessError:
            job["status"], job["error"] = "failed", "Lip sync failed (no clear face in the video, or the files could not be read)."
        except Exception as exc:
            job["status"], job["error"] = "failed", str(exc)[:300] or "Lip sync failed."
        finally:
            job["finished"] = time.time()
            job["upload_url"] = ""  # the signed URL is not kept once used
            shutil.rmtree(work, ignore_errors=True)
            print(f"[lipsync] job {job['id']}: {job['status']} {job['error']}", flush=True)

    def _loop(self):
        while True:
            self.wake.wait(timeout=60)
            self.wake.clear()
            while True:
                with self.lock:
                    now = time.time()
                    for k, j in list(self.jobs.items()):
                        if j["finished"] and now - j["finished"] > KEEP_DONE_S:
                            self.jobs.pop(k, None)
                    job_id = self.queue.pop(0) if self.queue else None
                    job = self.jobs.get(job_id) if job_id else None
                if not job:
                    break
                self._run(job)
