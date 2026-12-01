"""One-click text detection for the "Auto clean page" button (one page at a time).

The detector is the ComicTextDetector model that BallonsTranslator uses. It is run with OpenCV,
so no extra Python packages are needed. This file is our own code; the model is downloaded on
first use and kept in a cache folder in your user profile.
"""

import hashlib
import os
import threading
import urllib.request
from typing import Callable, List

import cv2
import numpy as np

import clean

MODEL_URL = "https://huggingface.co/dreMaz/mit_models/resolve/main/comictextdetector.pt.onnx"
MODEL_SHA256 = "1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f"
MODEL_NAME = "comictextdetector.pt.onnx"
DETECT_SIZE = 1024

_net = None
_lock = threading.Lock()


def model_dir() -> str:
    """Where the model is kept. Set TYPESETTER_MODELS to use another folder."""
    return os.environ.get("TYPESETTER_MODELS") or os.path.join(
        os.path.expanduser("~"), ".cache", "manga-typesetter"
    )


def model_path() -> str:
    return os.path.join(model_dir(), MODEL_NAME)


def download(url: str, dest: str, sha256: str = "", progress: Callable[[str], None] = print) -> None:
    """Download a file, check its checksum, and only then move it into place."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    digest = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": "manga-typesetter"})
    with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done, last_step = 0, -1
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            if total and done * 10 // total != last_step:
                last_step = done * 10 // total
                progress(f"  downloading the text detection model... {done * 100 // total}%")
    if sha256 and digest.hexdigest() != sha256:
        os.remove(part)
        raise RuntimeError("The downloaded model did not match its checksum, so it was discarded. Try again.")
    os.replace(part, dest)


def ensure_model() -> str:
    path = model_path()
    if os.path.exists(path):
        return path
    print("Downloading the text detection model (first use only)...")
    try:
        download(MODEL_URL, path, MODEL_SHA256)
    except Exception as exc:
        raise RuntimeError(
            f"Could not download the text detection model ({exc}). "
            f"You can download it yourself from {MODEL_URL} and save it as {path}"
        )
    return path


def _load_net():
    global _net
    with _lock:
        if _net is None:
            _net = cv2.dnn.readNetFromONNX(ensure_model())
    return _net


def detect_probability(img: np.ndarray) -> np.ndarray:
    """Per-pixel chance (0 to 1) that a pixel belongs to lettering, at the page's own size."""
    h, w = img.shape[:2]
    scale = min(DETECT_SIZE / h, DETECT_SIZE / w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized, 0, DETECT_SIZE - new_h, 0, DETECT_SIZE - new_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    blob = cv2.dnn.blobFromImage(padded, scalefactor=1 / 255.0, size=(DETECT_SIZE, DETECT_SIZE))

    net = _load_net()
    with _lock:  # the network object is not safe to share between threads
        net.setInput(blob)
        outputs = net.forward(net.getUnconnectedOutLayersNames())
    if isinstance(outputs, np.ndarray):
        outputs = [outputs]

    # Pick the text-mask output by its shape (one channel) instead of by position
    masks = [o for o in outputs if o.ndim == 4 and o.shape[1] == 1]
    if not masks:
        raise RuntimeError("The detection model returned an unexpected result.")
    prob = masks[0][0, 0][:new_h, :new_w]
    return cv2.resize(prob.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def _clusters(binary: np.ndarray, gap: int) -> List[tuple]:
    """Bounding boxes of groups of nearby detections."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1))
    count, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(binary, k), connectivity=8)
    return [tuple(int(v) for v in stats[i][:4]) for i in range(1, count)]


def _strong_side(dev: np.ndarray, raw: np.ndarray, body_area: np.ndarray, sign: int):
    """Pixels that are clearly lighter (sign=+1) or darker (sign=-1) than the background."""
    d = sign * dev
    vals = d[raw & (d > 0)]
    if vals.size < 15:
        return None
    t, _ = cv2.threshold(np.clip(vals, 0, 255).astype(np.uint8).reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    strong = (d > max(int(t), 25)) & body_area
    return strong if int(strong.sum()) >= max(15, 0.03 * int(raw.sum())) else None


def _refine(img: np.ndarray, binary: np.ndarray) -> np.ndarray:
    """The detector marks whole text areas; keep the lettering (and its outline) inside them.

    Lettering is whatever stands out strongly from the background around the detected area, in
    either direction, so thick bold letters, thin letters, light-on-dark and dark-on-light all
    work. Letters with an outline of the opposite tone are erased together with the outline.
    """
    h, w = binary.shape
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    refined = np.zeros_like(binary)
    for x, y, bw, bh in _clusters(binary, gap=12):
        x0, y0, x1, y1 = max(0, x - 20), max(0, y - 20), min(w, x + bw + 20), min(h, y + bh + 20)
        g = np.ascontiguousarray(gray[y0:y1, x0:x1]).astype(np.int16)
        raw = binary[y0:y1, x0:x1] > 0
        if int(raw.sum()) < 20:
            refined[y0:y1, x0:x1][raw] = 255
            continue

        # the background is what surrounds the detected area
        raw8 = raw.astype(np.uint8)
        ring = (cv2.dilate(raw8, np.ones((31, 31), np.uint8)) > 0) & ~(cv2.dilate(raw8, np.ones((9, 9), np.uint8)) > 0)
        dev = g - (int(np.median(g[ring])) if ring.any() else int(np.median(g)))
        body_area = cv2.dilate(raw8, np.ones((7, 7), np.uint8)) > 0

        lighter = _strong_side(dev, raw, body_area, +1)
        darker = _strong_side(dev, raw, body_area, -1)
        if lighter is None and darker is None:
            found = raw
        elif lighter is None or darker is None:
            found = lighter if darker is None else darker
        else:
            # the side with more "weight" is the letters; the other side is kept only where it
            # touches them (an outline), so background texture is left alone
            if int(dev[lighter].sum()) >= int(-dev[darker].sum()):
                main, other = lighter, darker
            else:
                main, other = darker, lighter
            _, labels = cv2.connectedComponents(other.astype(np.uint8), connectivity=8)
            touching = cv2.dilate(main.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            wanted = np.unique(labels[touching & other])
            found = main | np.isin(labels, wanted[wanted > 0])

        # the narrow band right beside the letters that the detector also marked is their outline or
        # edge glow, even when it is too close to the background tone to tell apart: erase it too
        if found.any():
            found = found | (raw & (cv2.dilate(found.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0))

        # if the lettering could not be separated, fall back to the whole detected area
        if int(found.sum()) < 0.25 * int(raw.sum()):
            found = raw
        refined[y0:y1, x0:x1] = cv2.bitwise_or(refined[y0:y1, x0:x1], found.astype(np.uint8) * 255)
    return refined


def detect_text_mask(img: np.ndarray, thresh: float = 0.3, grow: int = 1, refine: bool = True) -> np.ndarray:
    """Return a page-sized mask (255 = text to erase) for one page."""
    h, w = img.shape[:2]
    binary = (detect_probability(img) > thresh).astype(np.uint8) * 255

    # drop specks that are far too small to be lettering
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= max(40, h * w // 40000)
    keep[0] = False
    binary = keep[labels].astype(np.uint8) * 255
    if not binary.any():
        return binary

    if refine:
        binary = _refine(img, binary)
    if grow > 0:
        binary = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    return binary
