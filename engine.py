# AVSPro face server: the face-swap pipeline (ONNX Runtime on the GPU).
#
#   detection   SCRFD det_10g        (InsightFace buffalo_l)
#   identity    ArcFace w600k_r50    (InsightFace buffalo_l)
#   swap        inswapper_128 fp16   (InsightFace; commercial use needs InsightFace's licence)
#   enhance     GFPGAN 1.4, 512 px   (Ultra only)
#
# Lite  = swap only (fast, several streams per GPU).
# Ultra = swap + GFPGAN face restoration on every frame (sharper face, about half the streams).
#
# Privacy rule (the site's shield relies on it): a frame is NEVER returned with a real face in it. When no face is found,
# the stream code (server.py) sends the last swapped frame for a moment, then a pixelated frame. Every detected face is
# swapped, not only the largest.

import os
import threading
import time
import urllib.request
import zipfile

import cv2
import numpy as np

MODEL_DIR = os.environ.get("FACE_MODEL_DIR", "/workspace/face-models")

MODELS = {
    "det_10g.onnx": ("https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip", "buffalo_l"),
    "w600k_r50.onnx": ("https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip", "buffalo_l"),
    "inswapper_128_fp16.onnx": (
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/inswapper_128_fp16.onnx",
        None,
    ),
    "gfpgan_1.4.onnx": (
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gfpgan_1.4.onnx",
        None,
    ),
}

# Five-point templates (left eye, right eye, nose, left mouth, right mouth), normalised to the crop size.
ARCFACE_112 = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
) / 112.0
ARCFACE_128 = (ARCFACE_112 * 112.0 + np.array([8.0, 0.0], dtype=np.float32)) / 128.0
FFHQ_512 = np.array(
    [[0.37691676, 0.46864664], [0.62285697, 0.46912813], [0.50123859, 0.61331904], [0.39308822, 0.72541100],
     [0.61150205, 0.72490465]],
    dtype=np.float32,
)


# Gamma 0.5: lifts shadows strongly, keeps highlights. For finding faces in dark / backlit frames (Detector.detect_any).
_BRIGHTEN_LUT = np.array([((i / 255.0) ** 0.5) * 255.0 for i in range(256)], dtype=np.uint8)


def _download(url: str, dest: str, tries: int = 5):
    """Download to dest. A connection that ends early is not a finished file: the size is checked against
    Content-Length and the download retried, so a cut-off model never ends up on disk (it would crash every start)."""
    tmp = dest + ".part"
    last: Exception | None = None
    for attempt in range(1, tries + 1):
        print(f"[engine] downloading {url} (try {attempt})", flush=True)
        try:
            with urllib.request.urlopen(url, timeout=120) as res, open(tmp, "wb") as f:
                want = int(res.headers.get("Content-Length") or 0)
                got = 0
                while True:
                    chunk = res.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
            if want and got != want:
                raise IOError(f"incomplete download: {got} of {want} bytes")
            os.replace(tmp, dest)
            return
        except Exception as exc:
            last = exc
            print(f"[engine] download failed: {exc!r}", flush=True)
            time.sleep(min(30, 3 * attempt))
    raise RuntimeError(f"could not download {url}: {last!r}")


def _valid_model(path: str) -> bool:
    """A model file that ONNX can parse (catches a cut-off file left by an older server version)."""
    try:
        import onnx

        onnx.load(path, load_external_data=False)
        return True
    except Exception as exc:
        print(f"[engine] {os.path.basename(path)} is damaged ({exc!r}); downloading it again", flush=True)
        return False


def ensure_models():
    os.makedirs(MODEL_DIR, exist_ok=True)
    for name, (url, zipdir) in MODELS.items():
        path = os.path.join(MODEL_DIR, name)
        if os.path.exists(path):
            if _valid_model(path):
                continue
            os.remove(path)
        if zipdir:
            zpath = os.path.join(MODEL_DIR, os.path.basename(url))
            if os.path.exists(zpath) and not zipfile.is_zipfile(zpath):
                os.remove(zpath)
            if not os.path.exists(zpath):
                _download(url, zpath)
            with zipfile.ZipFile(zpath) as z:
                for member in z.namelist():
                    base = os.path.basename(member)
                    if base in MODELS and not os.path.exists(os.path.join(MODEL_DIR, base)):
                        with z.open(member) as src, open(os.path.join(MODEL_DIR, base), "wb") as dst:
                            dst.write(src.read())
        else:
            _download(url, path)
        if not os.path.exists(path):
            raise RuntimeError(f"model {name} is missing after download")


def _session(path: str):
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()  # CUDA / cuDNN from the pip packages torch installed
        except Exception as exc:  # pragma: no cover
            print(f"[engine] preload_dlls: {exc!r}", flush=True)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    providers = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT"}), "CPUExecutionProvider"]
    sess = ort.InferenceSession(path, sess_options=so, providers=providers)
    if "CUDAExecutionProvider" not in sess.get_providers() and os.environ.get("FACE_ALLOW_CPU") != "1":
        raise RuntimeError(f"CUDA is not available to ONNX Runtime for {os.path.basename(path)}")
    return sess


def umeyama(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """2x3 similarity transform (rotation, uniform scale, translation) mapping src points onto dst points."""
    src = src.astype(np.float64)
    dst = dst.astype(np.float64)
    num = src.shape[0]
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    src_d, dst_d = src - src_mean, dst - dst_mean
    a = dst_d.T @ src_d / num
    d = np.ones(2)
    if np.linalg.det(a) < 0:
        d[1] = -1
    u, s, vt = np.linalg.svd(a)
    r = u @ np.diag(d) @ vt
    var = src_d.var(0).sum()
    scale = (s @ d) / var if var > 0 else 1.0
    t = dst_mean - scale * (r @ src_mean)
    m = np.zeros((2, 3), dtype=np.float32)
    m[:, :2] = scale * r
    m[:, 2] = t
    return m


def box_mask(size: int, blur: float = 0.3, padding: float = 0.0) -> np.ndarray:
    """Soft rectangular blend mask in crop space (feathered edges, like FaceFusion's 'box' mask)."""
    blur_amount = int(size * 0.5 * blur)
    blur_area = max(blur_amount // 2, 1)
    pad = max(blur_area, int(size * padding))
    m = np.ones((size, size), np.float32)
    m[:pad, :] = 0
    m[-pad:, :] = 0
    m[:, :pad] = 0
    m[:, -pad:] = 0
    if blur_amount > 0:
        m = cv2.GaussianBlur(m, (0, 0), blur_amount * 0.25)
    return m


def paste_back(frame: np.ndarray, crop: np.ndarray, mask: np.ndarray, m: np.ndarray):
    """Blend `crop` (the face in crop space, transform `m` frame->crop) back into `frame`, in place, touching only the ROI."""
    im = cv2.invertAffineTransform(m)
    h, w = crop.shape[:2]
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], np.float32)
    pts = corners @ im[:, :2].T + im[:, 2]
    fh, fw = frame.shape[:2]
    x0 = max(int(np.floor(pts[:, 0].min())) - 2, 0)
    y0 = max(int(np.floor(pts[:, 1].min())) - 2, 0)
    x1 = min(int(np.ceil(pts[:, 0].max())) + 2, fw)
    y1 = min(int(np.ceil(pts[:, 1].max())) + 2, fh)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    im_roi = im.copy()
    im_roi[0, 2] -= x0
    im_roi[1, 2] -= y0
    size = (x1 - x0, y1 - y0)
    warped = cv2.warpAffine(crop, im_roi, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wmask = cv2.warpAffine(mask, im_roi, size, flags=cv2.INTER_LINEAR, borderValue=0.0)[..., None]
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = np.clip(warped.astype(np.float32) * wmask + roi * (1.0 - wmask), 0, 255).astype(np.uint8)


class Face:
    __slots__ = ("bbox", "score", "kps")

    def __init__(self, bbox, score, kps):
        self.bbox = bbox
        self.score = score
        self.kps = kps

    @property
    def area(self) -> float:
        return float(max(0.0, self.bbox[2] - self.bbox[0]) * max(0.0, self.bbox[3] - self.bbox[1]))


class Detector:
    """SCRFD (det_10g) with letterboxing, anchor decoding and NMS."""

    def __init__(self, path: str):
        self.sess = _session(path)
        self.input_name = self.sess.get_inputs()[0].name
        self.output_names = [o.name for o in self.sess.get_outputs()]
        n = len(self.output_names)
        if n == 9:
            self.fmc, self.strides, self.num_anchors = 3, [8, 16, 32], 2
        elif n == 15:
            self.fmc, self.strides, self.num_anchors = 5, [8, 16, 32, 64, 128], 1
        else:
            raise RuntimeError(f"unexpected detector outputs: {n}")
        self._centers: dict = {}

    def _anchor_centers(self, h: int, w: int, stride: int) -> np.ndarray:
        key = (h, w, stride)
        c = self._centers.get(key)
        if c is None:
            c = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32)
            c = (c * stride).reshape(-1, 2)
            if self.num_anchors > 1:
                c = np.stack([c] * self.num_anchors, axis=1).reshape(-1, 2)
            self._centers[key] = c
        return c

    def detect(self, img: np.ndarray, size: int = 320, threshold: float = 0.5, max_faces: int = 4) -> list[Face]:
        ih, iw = img.shape[:2]
        if ih / iw > 1.0:
            nh, nw = size, max(1, int(size * iw / ih))
        else:
            nw, nh = size, max(1, int(size * ih / iw))
        scale = nh / ih
        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(img, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128.0, (size, size), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.sess.run(self.output_names, {self.input_name: blob})
        scores_l, boxes_l, kps_l = [], [], []
        for i, stride in enumerate(self.strides):
            sc, bb, kp = outs[i], outs[i + self.fmc], outs[i + 2 * self.fmc]
            if sc.ndim == 3:
                sc, bb, kp = sc[0], bb[0], kp[0]
            sc = sc.reshape(-1)
            bb = bb * stride
            kp = kp * stride
            centers = self._anchor_centers(size // stride, size // stride, stride)
            pos = np.where(sc >= threshold)[0]
            if pos.size == 0:
                continue
            c = centers[pos]
            b = bb[pos]
            boxes = np.stack([c[:, 0] - b[:, 0], c[:, 1] - b[:, 1], c[:, 0] + b[:, 2], c[:, 1] + b[:, 3]], axis=-1)
            k = kp[pos].reshape(-1, 5, 2) + c[:, None, :]
            scores_l.append(sc[pos])
            boxes_l.append(boxes)
            kps_l.append(k)
        if not scores_l:
            return []
        scores = np.concatenate(scores_l)
        boxes = np.concatenate(boxes_l) / scale
        kpss = np.concatenate(kps_l) / scale
        order = scores.argsort()[::-1]
        keep = self._nms(boxes[order], scores[order], 0.4)
        faces = [Face(boxes[order][j], float(scores[order][j]), kpss[order][j]) for j in keep]
        faces.sort(key=lambda f: f.area, reverse=True)
        return faces[:max_faces]

    def detect_any(self, img: np.ndarray, size: int = 320, threshold: float = 0.5, max_faces: int = 4) -> list[Face]:
        """detect(), and when it finds nothing, once more on the picture padded to twice its size: SCRFD misses a face
        that fills most of the picture (a close-up portrait or a face right at the webcam scores ~0.2 instead of ~0.9)."""
        faces = self.detect(img, size, threshold, max_faces)
        if faces:
            return faces
        # A dark or backlit face (a window behind the user) is missed: look again on a brightened copy. Only the search
        # uses it; the swap still runs on the real frame (same coordinates).
        bright = cv2.LUT(img, _BRIGHTEN_LUT)
        faces = self.detect(bright, size, threshold, max_faces)
        if faces:
            return faces
        h, w = img.shape[:2]
        py, px = h // 2, w // 2
        padded = cv2.copyMakeBorder(bright, py, py, px, px, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        faces = self.detect(padded, size, threshold, max_faces)
        off = np.array([px, py], dtype=np.float32)
        for f in faces:
            f.bbox = f.bbox - np.concatenate([off, off])
            f.kps = f.kps - off
        return faces

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, thresh: float) -> list[int]:
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = np.arange(len(scores))
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(int(i))
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            order = order[1:][ovr <= thresh]
        return keep


class Recognizer:
    """ArcFace identity embedding (112x112 aligned crop)."""

    def __init__(self, path: str):
        self.sess = _session(path)
        self.input_name = self.sess.get_inputs()[0].name

    def embed(self, img: np.ndarray, face: Face) -> np.ndarray:
        m = umeyama(face.kps, ARCFACE_112 * 112)
        crop = cv2.warpAffine(img, m, (112, 112), borderValue=0.0)
        blob = cv2.dnn.blobFromImage(crop, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        emb = self.sess.run(None, {self.input_name: blob})[0].reshape(-1).astype(np.float32)
        return emb / (np.linalg.norm(emb) + 1e-8)


class Swapper:
    """inswapper_128: target face crop + source identity latent -> swapped face crop."""

    def __init__(self, path: str):
        import onnx
        from onnx import numpy_helper

        model = onnx.load(path)
        emap = None
        for init in reversed(model.graph.initializer):
            arr = numpy_helper.to_array(init)
            if arr.shape == (512, 512):
                emap = arr.astype(np.float32)
                break
        if emap is None:
            raise RuntimeError("inswapper emap not found")
        self.emap = emap
        del model
        self.sess = _session(path)
        inputs = {i.name: i for i in self.sess.get_inputs()}
        self.target_name = "target" if "target" in inputs else self.sess.get_inputs()[0].name
        self.source_name = "source" if "source" in inputs else self.sess.get_inputs()[1].name
        self.half = "float16" in inputs[self.target_name].type
        self.output_name = self.sess.get_outputs()[0].name

    def latent(self, normed_embedding: np.ndarray) -> np.ndarray:
        lat = normed_embedding.reshape(1, -1) @ self.emap
        return (lat / (np.linalg.norm(lat) + 1e-8)).astype(np.float32)

    def swap(self, crop128: np.ndarray, latent: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(crop128, 1.0 / 255.0, (128, 128), (0.0, 0.0, 0.0), swapRB=True)
        lat = latent
        if self.half:
            blob = blob.astype(np.float16)
            lat = lat.astype(np.float16)
        out = self.sess.run([self.output_name], {self.target_name: blob, self.source_name: lat})[0]
        out = out[0].astype(np.float32).transpose(1, 2, 0)
        return np.clip(out * 255.0, 0, 255).astype(np.uint8)[:, :, ::-1].copy()


class Enhancer:
    """GFPGAN 1.4 face restoration on a 512x512 FFHQ-aligned crop."""

    def __init__(self, path: str):
        self.sess = _session(path)
        ins = self.sess.get_inputs()
        if len(ins) != 1:
            raise RuntimeError("unexpected enhancer inputs")
        self.input_name = ins[0].name
        self.half = "float16" in ins[0].type

    def enhance(self, crop512: np.ndarray) -> np.ndarray:
        x = crop512[:, :, ::-1].astype(np.float32) / 255.0
        x = ((x - 0.5) / 0.5).transpose(2, 0, 1)[None]
        if self.half:
            x = x.astype(np.float16)
        out = self.sess.run(None, {self.input_name: np.ascontiguousarray(x)})[0][0].astype(np.float32)
        out = (np.clip(out, -1, 1) + 1) / 2
        return (out.transpose(1, 2, 0) * 255.0).round().clip(0, 255).astype(np.uint8)[:, :, ::-1].copy()


class GpuTimer:
    """Per-thread accumulator of time spent inside model runs (the GPU share of a frame)."""

    def __init__(self):
        self.local = threading.local()

    def reset(self):
        self.local.ms = 0.0

    def add(self, ms: float):
        self.local.ms = getattr(self.local, "ms", 0.0) + ms

    @property
    def ms(self) -> float:
        return getattr(self.local, "ms", 0.0)


class Engine:
    def __init__(self):
        ensure_models()
        p = lambda n: os.path.join(MODEL_DIR, n)  # noqa: E731
        self.detector = Detector(p("det_10g.onnx"))
        self.recognizer = Recognizer(p("w600k_r50.onnx"))
        self.swapper = Swapper(p("inswapper_128_fp16.onnx"))
        self.enhancer = Enhancer(p("gfpgan_1.4.onnx"))
        self.mask128 = box_mask(128, blur=0.3, padding=0.0)
        self.mask512 = box_mask(512, blur=0.3, padding=0.0)
        self.det_size = int(os.environ.get("FACE_DET_SIZE", "320"))
        self.enhance_blend = float(os.environ.get("FACE_ENHANCE_BLEND", "0.8"))
        self.timer = GpuTimer()
        self.warm_ms = self._warm_up()

    # ----- reference -----
    def reference_latent(self, img: np.ndarray) -> np.ndarray | None:
        """Identity latent of the largest face in a reference photo, or None when it has no usable face."""
        h, w = img.shape[:2]
        s = 1024 / max(h, w)
        if s < 1:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        faces = self.detector.detect_any(img, size=640, threshold=0.5, max_faces=1)
        if not faces:
            return None
        return self.swapper.latent(self.recognizer.embed(img, faces[0]))

    # ----- per frame -----
    def _timed(self, fn, *args):
        t0 = time.perf_counter()
        out = fn(*args)
        self.timer.add((time.perf_counter() - t0) * 1000)
        return out

    def detect(self, frame: np.ndarray) -> list[Face]:
        return self._timed(self.detector.detect_any, frame, self.det_size, 0.5, 4)

    def swap_faces(self, frame: np.ndarray, faces: list[Face], latent: np.ndarray, ultra: bool) -> np.ndarray:
        """Swap every face in `faces` into `frame` (in place) and return it."""
        for f in faces:
            m = umeyama(f.kps, ARCFACE_128 * 128)
            crop = cv2.warpAffine(frame, m, (128, 128), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            fake = self._timed(self.swapper.swap, crop, latent)
            paste_back(frame, fake, self.mask128, m)
            if ultra:
                m2 = umeyama(f.kps, FFHQ_512 * 512)
                crop2 = cv2.warpAffine(frame, m2, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                enh = self._timed(self.enhancer.enhance, crop2)
                if self.enhance_blend < 1.0:
                    enh = cv2.addWeighted(crop2, 1.0 - self.enhance_blend, enh, self.enhance_blend, 0)
                paste_back(frame, enh, self.mask512, m2)
        return frame

    def _warm_up(self) -> dict:
        """Run every model a few times (first runs build CUDA kernels) and time a Lite and an Ultra face."""
        frame = np.random.randint(0, 255, (360, 640, 3), dtype=np.uint8)
        crop128 = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
        crop512 = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        lat = np.random.randn(1, 512).astype(np.float32)
        lat /= np.linalg.norm(lat)
        det, sw, en = [], [], []
        for i in range(8):
            t = time.perf_counter(); self.detector.detect(frame, self.det_size); d = (time.perf_counter() - t) * 1000
            t = time.perf_counter(); self.swapper.swap(crop128, lat); s = (time.perf_counter() - t) * 1000
            t = time.perf_counter(); self.enhancer.enhance(crop512); e = (time.perf_counter() - t) * 1000
            if i >= 3:
                det.append(d); sw.append(s); en.append(e)
        med = lambda xs: float(np.median(xs))  # noqa: E731
        res = {"det_ms": med(det), "swap_ms": med(sw), "enhance_ms": med(en)}
        res["lite_ms"] = res["det_ms"] + res["swap_ms"]
        res["ultra_ms"] = res["lite_ms"] + res["enhance_ms"]
        print(f"[engine] warm-up: {res}", flush=True)
        return res
