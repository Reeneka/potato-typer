"""Manga OCR module for Japanese text extraction.

Integrates manga-ocr (Vision Transformer based OCR for manga text,
supporting both vertical and horizontal Japanese text).
"""

import importlib.util
import threading
from typing import List, Optional, Sequence, Tuple, Union
import cv2
import numpy as np
from PIL import Image

_mocr = None
_lock = threading.Lock()


def manga_ocr_available() -> bool:
    """Check if manga-ocr is installed and importable."""
    try:
        # find_spec checks the install without importing PyTorch (which is slow)
        return importlib.util.find_spec("manga_ocr") is not None
    except Exception:
        return False


def _get_mocr():
    """Lazy-load the MangaOcr instance to avoid startup delay."""
    global _mocr
    with _lock:
        if _mocr is None:
            from manga_ocr import MangaOcr
            _mocr = MangaOcr()
    return _mocr


def extract_box_crop(
    img_bgr: np.ndarray,
    poly: Sequence[Sequence[Union[int, float]]],
) -> Optional[np.ndarray]:
    """Warp the polygon region upright based on its 4 corners.

    The poly is ordered: [top-left, top-right, bottom-right, bottom-left].
    """
    pts = np.array(poly, dtype=np.float32)
    if pts.shape[0] != 4:
        return None

    # Calculate width and height of the box
    width_top = np.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
    width_bottom = np.hypot(pts[2][0] - pts[3][0], pts[2][1] - pts[3][1])
    w = max(1, int(round(max(width_top, width_bottom))))

    height_left = np.hypot(pts[3][0] - pts[0][0], pts[3][1] - pts[0][1])
    height_right = np.hypot(pts[2][0] - pts[1][0], pts[2][1] - pts[1][1])
    h = max(1, int(round(max(height_left, height_right))))

    dst_pts = np.array(
        [
            [0, 0],
            [w - 1, 0],
            [w - 1, h - 1],
            [0, h - 1],
        ],
        dtype=np.float32,
    )

    transform_matrix = cv2.getPerspectiveTransform(pts, dst_pts)
    warped = cv2.warpPerspective(img_bgr, transform_matrix, (w, h), flags=cv2.INTER_LINEAR)
    return warped


def run_ocr(crop_bgr: np.ndarray) -> str:
    """Run manga-ocr on a BGR image crop and return recognized Japanese text."""
    if crop_bgr is None or crop_bgr.size == 0:
        return ""

    mocr = _get_mocr()
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    with _lock:  # one read at a time; the model is not built for parallel calls
        text = mocr(pil_img)
    return text.strip() if text else ""

