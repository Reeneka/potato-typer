"""Text cleaning and inpainting module for Manga Typesetter.

Supports fast morphological + Telea inpainting (OpenCV), deep learning inpainting
(LaMa via simple-lama-inpainting), and a LaMa finetuned on manga (manga_lama.py).
"""

import importlib.util
import threading
from typing import List, Sequence, Tuple, Union
import cv2
import numpy as np

# Cached LaMa model instance
_lama = None
_lama_lock = threading.Lock()


def lama_available() -> bool:
    """Check if simple-lama-inpainting is installed and accessible."""
    try:
        # find_spec checks the install without importing PyTorch (which is slow)
        return importlib.util.find_spec("simple_lama_inpainting") is not None
    except Exception:
        return False


def _lama_inpaint(crop_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Inpaint masked text region using the LaMa deep learning model."""
    global _lama
    from PIL import Image
    from simple_lama_inpainting import SimpleLama

    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    pil_mask = Image.fromarray(mask)

    with _lama_lock:
        if _lama is None:
            _lama = SimpleLama()
        out = np.array(_lama(pil_img, pil_mask).convert("RGB"))

    # Ensure output dimension matches the input crop
    if out.shape[:2] != crop_bgr.shape[:2]:
        out = cv2.resize(out, (crop_bgr.shape[1], crop_bgr.shape[0]))

    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def _text_mask(
    gray: np.ndarray,
    inside: np.ndarray,
    mode: str,
    pts: np.ndarray,
) -> np.ndarray:
    """Find lettering by comparing each pixel to its local background.

    Works on white, dark, colored, and gradient bubbles.
    Modes:
        - 'auto': detect whichever (dark or light) is more prominent.
        - 'dark': detect dark text on lighter background.
        - 'light': detect light text on darker background.
    """
    # Determine adaptive kernel size based on region dimensions
    ref = min(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))
    k = int(min(41, max(11, ref * 0.1))) | 1  # ensure odd kernel dimension
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    # Morphological background subtraction
    dark = cv2.subtract(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kern), gray)
    light = cv2.subtract(gray, cv2.morphologyEx(gray, cv2.MORPH_OPEN, kern))

    if mode not in ("dark", "light"):
        mode = "dark" if dark[inside].sum() >= light[inside].sum() else "light"
    diff = dark if mode == "dark" else light

    # Otsu thresholding constrained inside bounds
    threshold_val, _ = cv2.threshold(
        diff[inside].reshape(-1, 1),
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    threshold_val = min(max(threshold_val, 25), 120)

    mask = ((diff > threshold_val) & inside).astype(np.uint8) * 255
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), mode


def _texture_fill(crop: np.ndarray, mask: np.ndarray, tile: int = 32, margin: int = 8,
                  search: int = 100, max_diff: float = 28.0, min_agree: float = 0.9, log: list = None) -> np.ndarray:
    """Fill holes by copying matching clean pieces from nearby (keeps screentone and hatching).

    Copies real pixels only, never blends them, so screentone dots stay sharp. Three steps:
      1. If one clean spot nearby can cover the whole hole, copy it in one piece: no seams inside,
         and the dot grid lines up because the piece was matched on the pixels all around the hole.
      2. Otherwise fill tile by tile, starting where most of the surroundings are clean. A tile first
         tries the source its filled neighbors used (so neighbors copy one continuous piece and the
         grid stays aligned with no seam between them); it only jumps elsewhere if that is clearly better.
      3. Tiles that found no match are retried smaller (16px, then 8px), which matches pieces of a
         line from further along the same line.
    Whatever still has no match (unique art) is left for the caller. Returns the mask still unfilled.
    """
    h, w = mask.shape
    holes = mask > 0
    remaining = holes.copy()
    if not remaining.any():
        return remaining.astype(np.uint8) * 255
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    integral = cv2.integral(holes.astype(np.uint8)).astype(np.int64)  # to ask "does this window touch a hole?"
    BIG = np.float32(3.4e38)

    def touches(y0: int, y1: int, x0: int, x1: int) -> bool:
        return integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0] > 0

    def best_source(y0: int, y1: int, x0: int, x1: int, known: np.ndarray, reach: int):
        """Best clean spot for window [y0:y1, x0:x1], matched on its known pixels. -> (sy, sx, ssd) or None"""
        th, tw = y1 - y0, x1 - x0
        sy0, sy1, sx0, sx1 = max(0, y0 - reach), min(h, y1 + reach), max(0, x0 - reach), min(w, x1 + reach)
        if sy1 - sy0 < th or sx1 - sx0 < tw:
            return None
        score = cv2.matchTemplate(gray[sy0:sy1, sx0:sx1], gray[y0:y1, x0:x1], cv2.TM_SQDIFF,
                                  mask=known.astype(np.float32))
        sub = integral[sy0:sy1 + 1, sx0:sx1 + 1]
        touching = (sub[th:, tw:] - sub[:-th, tw:] - sub[th:, :-tw] + sub[:-th, :-tw]) > 0
        score = np.where(touching, BIG, score)
        _, _, loc, _ = cv2.minMaxLoc(score)
        value = float(score[loc[1], loc[0]])
        if value >= 3.0e38:
            return None
        return sy0 + loc[1], sx0 + loc[0], value

    def agreement(sy: int, sx: int, y0: int, y1: int, x0: int, x1: int, known: np.ndarray, ink_need: float) -> float:
        """Share of known pixels that match, or 0 if the ink does not line up.

        Lines and dots are only a small share of the pixels, so a source that gets the paper right
        but shifts a line would still score high overall. The dark pixels (in either picture) are
        therefore checked on their own, and must match at least ink_need of the time.
        """
        window = gray[sy:sy + (y1 - y0), sx:sx + (x1 - x0)]
        target = gray[y0:y1, x0:x1]
        close = (np.abs(window - target) < max_diff) & known
        ink = known & ((window < 128) | (target < 128))
        if ink.sum() >= 6 and (close & ink).sum() / ink.sum() < ink_need:
            return 0.0
        return float(close.sum() / max(1, known.sum()))

    def ssd_at(sy: int, sx: int, y0: int, y1: int, x0: int, x1: int, known: np.ndarray) -> float:
        d = gray[sy:sy + (y1 - y0), sx:sx + (x1 - x0)] - gray[y0:y1, x0:x1]
        return float((d * d)[known].sum())

    def copy_in(sy: int, sx: int, y0: int, y1: int, x0: int, x1: int, fill: np.ndarray) -> None:
        piece = crop[sy:sy + (y1 - y0), sx:sx + (x1 - x0)]
        crop[y0:y1, x0:x1][fill] = piece[fill]
        gray[y0:y1, x0:x1][fill] = cv2.cvtColor(np.ascontiguousarray(piece), cv2.COLOR_BGR2GRAY)[fill].astype(np.float32)
        remaining[y0:y1, x0:x1][fill] = False

    # --- 1. the whole hole in one piece ---
    ys, xs = np.nonzero(remaining)
    pad = margin * 2
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad)
    if (y1 - y0) * (x1 - x0) <= 320 * 320:
        known = ~remaining[y0:y1, x0:x1]
        found = best_source(y0, y1, x0, x1, known, max(search, y1 - y0, x1 - x0))
        if found:
            sy, sx, _ = found
            agree = agreement(sy, sx, y0, y1, x0, x1, known, 0.9)
            if log is not None:
                log.append(("whole", agree))
            if agree >= max(min_agree, 0.95):  # one big copy has to be right everywhere
                copy_in(sy, sx, y0, y1, x0, x1, remaining[y0:y1, x0:x1].copy())
                return remaining.astype(np.uint8) * 255

    # --- 2 and 3. tiles, coarse to fine ---
    used = []  # (center y, center x, dy, dx) of every tile filled so far: the source offsets to continue

    for size in (tile, tile // 2, tile // 4):
        if size < 6 or not remaining.any():
            break
        mg = max(6, min(margin, size // 2 + 4))
        ys, xs = np.nonzero(remaining)
        tiles = [
            (ty, tx)
            for ty in range(int(ys.min()) // size * size, int(ys.max()) + 1, size)
            for tx in range(int(xs.min()) // size * size, int(xs.max()) + 1, size)
            if remaining[ty:ty + size, tx:tx + size].any()
        ]

        def window(ty: int, tx: int):
            return max(0, ty - mg), min(h, ty + size + mg), max(0, tx - mg), min(w, tx + size + mg)

        def known_share(ty: int, tx: int) -> float:
            wy0, wy1, wx0, wx1 = window(ty, tx)
            return float((~remaining[wy0:wy1, wx0:wx1]).mean())

        # Share of clean pixels around each tile still to do. Filling a tile only changes this for
        # its neighbors, so only those are recomputed instead of every tile on every round.
        priority = {t: known_share(*t) for t in tiles}
        reach_tiles = -(-mg // size)

        while priority:
            # work on the tile that has the most clean pixels around it first
            ty, tx = max(priority, key=priority.get)
            del priority[(ty, tx)]  # it is either filled now or given up on
            wy0, wy1, wx0, wx1 = window(ty, tx)
            th, tw = wy1 - wy0, wx1 - wx0
            known = ~remaining[wy0:wy1, wx0:wx1]
            if known.sum() < 0.25 * th * tw:
                continue

            found = best_source(wy0, wy1, wx0, wx1, known, search)
            choice = None
            if found and agreement(found[0], found[1], wy0, wy1, wx0, wx1, known, 0.8) >= min_agree:
                choice = found
            # Prefer continuing a nearby tile's source: one continuous copy, no seam, grid aligned
            cy, cx = ty + size / 2, tx + size / 2
            near = {(dy, dx) for (uy, ux, dy, dx) in used if abs(uy - cy) <= 2.5 * size and abs(ux - cx) <= 2.5 * size}
            for dy, dx in near:
                sy, sx = wy0 + dy, wx0 + dx
                if sy < 0 or sx < 0 or sy + th > h or sx + tw > w or touches(sy, sy + th, sx, sx + tw):
                    continue
                if agreement(sy, sx, wy0, wy1, wx0, wx1, known, 0.8) < min_agree:
                    continue
                v = ssd_at(sy, sx, wy0, wy1, wx0, wx1, known)
                limit = (found[2] * 1.3 + 4.0 * known.sum()) if found else float("inf")
                if v <= limit and (choice is None or choice is found or v < choice[2]):
                    choice = (sy, sx, v)
            if log is not None:
                log.append((size, choice is not None))
            if choice is None:
                continue

            sy, sx, _ = choice
            own = np.zeros((th, tw), bool)
            own[ty - wy0:ty - wy0 + size, tx - wx0:tx - wx0 + size] = True
            copy_in(sy, sx, wy0, wy1, wx0, wx1, remaining[wy0:wy1, wx0:wx1] & own)
            used.append((cy, cx, sy - wy0, sx - wx0))
            for dy in range(-reach_tiles, reach_tiles + 1):
                for dx in range(-reach_tiles, reach_tiles + 1):
                    nb = (ty + dy * size, tx + dx * size)
                    if nb in priority:
                        priority[nb] = known_share(*nb)
    return remaining.astype(np.uint8) * 255


def _erase(crop: np.ndarray, mask: np.ndarray, engine: str, flat_ok: bool = True, texture_first: bool = True) -> None:
    """Erase the white pixels of mask from crop, in place.

    Plain-color surroundings are filled with that color (fast and exact). Otherwise the area
    is redrawn from its surroundings: LaMa (a model trained to invent the missing picture) or
    OpenCV (which only smears nearby pixels in).
    """
    m = mask > 0
    if flat_ok:
        ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        ring = (cv2.dilate(mask, ring_k) > 0) & ~m
        samples = crop[ring]
        if len(samples) > 20:
            med = np.median(samples, axis=0)
            dist = np.abs(samples.astype(int) - med).max(axis=1)
            # truly plain surroundings only: sparse screentone dots must NOT count as plain
            if (dist < 8).mean() > 0.985:
                crop[m] = med.astype(np.uint8)
                return
    # Copy matching screentone/hatching from nearby first. Whatever has no match (unique art) is
    # redrawn by LaMa, or smoothed over by OpenCV.
    left = _texture_fill(crop, mask) if texture_first else mask
    if not left.any():
        return
    if engine in ("lama", "manga"):
        # run the model only around what is still missing, with plenty of picture around it
        ys, xs = np.nonzero(left)
        y0, y1 = max(0, int(ys.min()) - 128), min(crop.shape[0], int(ys.max()) + 129)
        x0, x1 = max(0, int(xs.min()) - 128), min(crop.shape[1], int(xs.max()) + 129)
        piece = np.ascontiguousarray(crop[y0:y1, x0:x1])
        piece_mask = np.ascontiguousarray(left[y0:y1, x0:x1])
        if engine == "manga":
            import manga_lama

            res = manga_lama.inpaint(piece, piece_mask)
        else:
            res = _lama_inpaint(piece, piece_mask)
        wanted = piece_mask > 0
        crop[y0:y1, x0:x1][wanted] = res[wanted]
    else:
        res = cv2.inpaint(crop, left, 3, cv2.INPAINT_TELEA)
        crop[left > 0] = res[left > 0]


def inpaint_mask(img: np.ndarray, mask: np.ndarray, engine: str = "opencv", grow: int = 2, texture: bool = True) -> int:
    """Erase exactly the painted pixels (white in mask) from img, in place.

    Nearby strokes are grouped so each group is redrawn from its own surroundings, and with
    LaMa the model always runs (no plain-color shortcut) so it really redraws the missing part.
    Returns the number of groups that were cleaned.
    """
    m = (mask > 127).astype(np.uint8) * 255
    if grow > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    if not m.any():
        return 0

    h, w = m.shape
    pad = 160 if engine in ("lama", "manga") else 240
    half = pad // 2
    link = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * half + 1, 2 * half + 1)))
    count, _, stats, _ = cv2.connectedComponentsWithStats(link, connectivity=8)

    done = 0
    for i in range(1, count):
        x, y, bw, bh = (int(v) for v in stats[i][:4])
        x0, y0 = max(0, x - half), max(0, y - half)
        x1, y1 = min(w, x + bw + half), min(h, y + bh + half)
        mk = np.ascontiguousarray(m[y0:y1, x0:x1])
        if not mk.any():
            continue  # already cleaned as part of a neighboring group
        crop = img[y0:y1, x0:x1].copy()
        _erase(crop, mk, engine, flat_ok=(engine not in ("lama", "manga")), texture_first=texture)
        img[y0:y1, x0:x1] = crop
        m[y0:y1, x0:x1] = 0
        done += 1
    return done


def clean_region(
    img: np.ndarray,
    poly: Sequence[Sequence[Union[int, float]]],
    mode: str = "auto",
    grow: int = 2,
    engine: str = "opencv",
    pad: int = 48,
) -> str:
    """Erase old text inside poly (4 corner points) of img, in-place.

    Args:
        img: Target BGR image array (modified in-place).
        poly: Sequence of (x, y) coordinates defining the bounding polygon.
        mode: Text detection mode ('auto', 'dark', 'light', 'all').
        grow: Pixels to dilate the text mask.
        engine: Inpainting engine ('opencv' or 'lama').
        pad: Context padding in pixels around the polygon for background reference.

    Returns the kind of text that was erased: "dark", "light", "all", or "" if nothing was.
    """
    h, w = img.shape[:2]
    pts = np.array(poly, dtype=np.int32)
    pad = max(pad, 160) if engine in ("lama", "manga") else max(pad, 200)  # more surroundings to redraw from

    x0 = max(0, int(pts[:, 0].min()) - pad)
    y0 = max(0, int(pts[:, 1].min()) - pad)
    x1 = min(w, int(pts[:, 0].max()) + pad + 1)
    y1 = min(h, int(pts[:, 1].max()) + pad + 1)

    if x1 <= x0 or y1 <= y0:
        return ""

    crop = img[y0:y1, x0:x1].copy()
    poly_mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(poly_mask, [pts - [x0, y0]], 255)

    inside = poly_mask > 0
    if not inside.any():
        return ""

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    if mode == "all":
        mask = poly_mask.copy()
    else:
        mask, mode = _text_mask(gray, inside, mode, pts)
        if grow > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
            mask = cv2.bitwise_and(cv2.dilate(mask, k), poly_mask)

    m = mask > 0
    if not m.any():
        return ""

    _erase(crop, mask, engine)

    img[y0:y1, x0:x1] = crop
    return mode
