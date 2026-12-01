"""Final page export for Manga Typesetter.

Builds the finished page from the ORIGINAL file (plus the cleaned pixels, any pictures placed on
the page, and a transparent layer of typeset text) and saves it in the original format, keeping
the same pixel size, DPI and color profile. The browser is never used to re-encode the page.

Pictures you place on a page are matched to the page: they get the page's softness and grain, and
JPEG pages are saved with the page's own compression tables, so a placed picture never looks
sharper or cleaner than the scan it sits on.
"""

import io
import math
import os
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps


def _has_color(rgb: Image.Image) -> bool:
    a = np.asarray(rgb)
    return not ((a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all())


def _scale_to_8bit(img: Image.Image) -> Image.Image:
    """Scale 16-bit (or 32-bit) grayscale to 8-bit. Pillow's own convert() would clip it to white."""
    a = np.asarray(img).astype(np.float64)
    scale = 255.0 / 65535.0 if a.max() > 255 else 1.0
    return Image.fromarray(np.clip(np.rint(a * scale), 0, 255).astype(np.uint8), "L")


# ---------------------------------------------------------------- page look (softness and grain)

def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _sigma_from_edge_ratio(ratio: float) -> float:
    """For an edge blurred with a Gaussian of size sigma, (steepest slope)/(contrast) per pixel
    equals cdf(1/sigma) - 0.5. Invert that to get sigma."""
    ratio = min(max(ratio, 0.02), 0.495)
    lo, hi = 0.05, 50.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if _normal_cdf(1.0 / mid) - 0.5 > ratio:
            lo = mid  # this sigma would give a steeper edge than measured, so the real sigma is larger
        else:
            hi = mid
    return (lo + hi) / 2


def _windows(gray: np.ndarray, size: int = 700, count: int = 6):
    h, w = gray.shape
    if h <= size and w <= size:
        return [gray]
    rng = np.random.default_rng(7)
    picks = []
    for _ in range(count * 4):
        y = int(rng.integers(0, max(1, h - size + 1)))
        x = int(rng.integers(0, max(1, w - size + 1)))
        win = gray[y:y + size, x:x + size]
        picks.append((float(win.std()), win))
    picks.sort(key=lambda p: -p[0])
    return [p[1] for p in picks[:count]]


def estimate_page_look(gray_u8: np.ndarray) -> Tuple[float, float]:
    """Estimate how soft (blur sigma, in pixels) and how grainy (noise sigma, in gray levels) a page is."""
    ratios, resid_std = [], []
    for win in _windows(gray_u8):
        g = win.astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8.0)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8.0)
        slope = np.hypot(gx, gy)
        k = np.ones((7, 7), np.uint8)
        contrast = cv2.dilate(g, k) - cv2.erode(g, k)
        strong = (slope >= max(float(np.percentile(slope, 99.5)), 6.0)) & (contrast >= 100)
        if strong.any():
            ratios.extend((slope[strong] / contrast[strong]).tolist())

        local_mean = cv2.boxFilter(g, -1, (9, 9))
        local_sq = cv2.boxFilter(g * g, -1, (9, 9))
        flat = (np.sqrt(np.maximum(local_sq - local_mean ** 2, 0)) < 12) & (cv2.dilate(slope, k) < 8)
        if int(flat.sum()) > 500:
            resid = g - cv2.GaussianBlur(g, (0, 0), 1.2)
            r = resid[flat]
            resid_std.append(1.4826 * float(np.median(np.abs(r - np.median(r)))))

    blur = _sigma_from_edge_ratio(float(np.median(ratios))) if len(ratios) >= 30 else 0.6
    noise = float(np.median(resid_std)) / 0.914 if resid_std else 0.0
    return min(max(blur, 0.3), 4.0), min(noise, 12.0)


def _apply_image_layer(base: Image.Image, layer: Image.Image, match: bool, gray_page: bool) -> Image.Image:
    """Put the pictures layer on the page, giving the pictures the page's softness and grain."""
    if layer.size != base.size:
        layer = layer.resize(base.size, Image.LANCZOS)
    alpha_u8 = np.asarray(layer)[..., 3]
    ys, xs = np.nonzero(alpha_u8)
    if ys.size == 0:
        return base

    blur_add = noise = 0.0
    if match:
        blur_page, noise = estimate_page_look(np.asarray(base.convert("L")))
        blur_add = math.sqrt(max(0.0, blur_page ** 2 - 0.5 ** 2))  # the picture was resized once already
        blur_add = min(blur_add, 3.0) if blur_add > 0.3 else 0.0
        noise = noise if noise >= 1.0 else 0.0

    margin = int(math.ceil(blur_add * 4)) + 2
    y0, y1 = max(0, int(ys.min()) - margin), min(base.height, int(ys.max()) + margin + 1)
    x0, x1 = max(0, int(xs.min()) - margin), min(base.width, int(xs.max()) + margin + 1)

    page = np.asarray(base.convert("RGB"))[y0:y1, x0:x1].astype(np.float32)
    rgba = np.asarray(layer)[y0:y1, x0:x1].astype(np.float32)
    alpha = rgba[..., 3:4] / 255.0
    premult = rgba[..., :3] * alpha  # blur in premultiplied form so edges do not get dark halos
    if blur_add > 0:
        premult = cv2.GaussianBlur(premult, (0, 0), blur_add)
        alpha = cv2.GaussianBlur(alpha[..., 0], (0, 0), blur_add)[..., None]
    if noise > 0:
        rng = np.random.default_rng(11)
        grain = rng.normal(0.0, noise, alpha.shape[:2] + ((1,) if gray_page else (3,))).astype(np.float32)
        premult = premult + grain * alpha
    merged = np.clip(premult + page * (1.0 - alpha), 0, 255).astype(np.uint8)

    out = np.asarray(base.convert("RGBA")).copy()
    out[y0:y1, x0:x1, :3] = merged
    return Image.fromarray(out, "RGBA")


# ---------------------------------------------------------------- export

def export_page(
    original: bytes,
    name: str,
    cleaned: Optional[bytes] = None,
    overlay: Optional[bytes] = None,
    images: Optional[bytes] = None,
    match: bool = True,
) -> Tuple[bytes, str]:
    """Return (file bytes, output file name).

    original: the untouched page file. cleaned: PNG of the cleaned page (or None to use the
    original pixels). images: transparent PNG of the pictures placed on the page. overlay:
    transparent PNG with the typeset text and covers, drawn on top of everything.
    """
    src = Image.open(io.BytesIO(original))
    fmt = (src.format or "PNG").upper()
    src_mode = src.mode
    has_alpha = src_mode in ("RGBA", "LA") or "transparency" in src.info
    dpi = src.info.get("dpi")
    icc = src.info.get("icc_profile")

    if cleaned:
        base = Image.open(io.BytesIO(cleaned))
        base.load()
    else:
        base = ImageOps.exif_transpose(src)  # same orientation the editor showed
        base.load()
        if base.mode.startswith("I;16") or base.mode == "I":
            base = _scale_to_8bit(base)
    src_is_gray = src_mode in ("L", "LA", "1", "I;16", "I") or (
        src_mode == "P" and not _has_color(src.convert("RGB"))
    )
    base = base.convert("RGBA")

    if images:
        base = _apply_image_layer(base, Image.open(io.BytesIO(images)).convert("RGBA"), match, src_is_gray)

    if overlay:
        layer = Image.open(io.BytesIO(overlay)).convert("RGBA")
        if layer.size != base.size:
            layer = layer.resize(base.size, Image.NEAREST)
        base = Image.alpha_composite(base, layer)

    stem, ext = os.path.splitext(name)
    keep_alpha = has_alpha and fmt in ("PNG", "WEBP")
    out = base if keep_alpha else base.convert("RGB")
    if not keep_alpha and src_is_gray and not _has_color(out):
        out = out.convert("L")  # a grayscale page stays grayscale unless color was added

    extra = {}
    if dpi:
        extra["dpi"] = dpi
    if icc:
        extra["icc_profile"] = icc

    buf = io.BytesIO()
    if fmt == "JPEG":
        # reuse the page's own compression tables so the result is compressed like the original
        jpeg_args = {"quality": 95, "subsampling": 0}
        try:
            from PIL import JpegImagePlugin

            tables = getattr(src, "quantization", None)
            sampling = JpegImagePlugin.get_sampling(src)
            if tables:
                jpeg_args = {"qtables": tables, "subsampling": sampling if sampling in (0, 1, 2) else 0}
        except Exception:
            pass
        try:
            out.save(buf, "JPEG", optimize=True, **jpeg_args, **extra)
        except Exception:
            buf = io.BytesIO()
            out.save(buf, "JPEG", quality=95, subsampling=0, optimize=True, **extra)
        if ext.lower() not in (".jpg", ".jpeg"):
            ext = ".jpg"
    elif fmt == "WEBP":
        out.save(buf, "WEBP", lossless=True, quality=100, **({"icc_profile": icc} if icc else {}))
        ext = ".webp"
    else:
        out.save(buf, "PNG", compress_level=6, **extra)
        ext = ".png"
    return buf.getvalue(), stem + ext
