"""Saved image library for Manga Typesetter.

Images you add (png, jpg, gif, webp, bmp, svg) are stored on disk, so they are still there
after the server is closed and opened again. Files are named by their content, so adding the
same picture twice keeps one copy.
"""

import hashlib
import io
import json
import os
import re
import threading
import time
from typing import Dict, List, Optional

from PIL import Image

EXTENSIONS = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".gif": "gif", ".webp": "webp", ".bmp": "bmp", ".svg": "svg"}
FORMAT_TO_EXT = {"PNG": ".png", "JPEG": ".jpg", "GIF": ".gif", "WEBP": ".webp", "BMP": ".bmp"}
MAX_BYTES = 60 * 1024 * 1024
THUMB_SIZE = 220
_lock = threading.Lock()


def library_dir() -> str:
    """Where the images are kept. Set TYPESETTER_LIBRARY to use another folder."""
    return os.environ.get("TYPESETTER_LIBRARY") or os.path.join(
        os.path.expanduser("~"), ".cache", "manga-typesetter", "library"
    )


def safe_path(relative: str) -> Optional[str]:
    """Full path of a file inside the library, or None if the request tries to leave it."""
    base = os.path.realpath(library_dir())
    full = os.path.realpath(os.path.join(base, relative.lstrip("/\\")))
    return full if full == base or full.startswith(base + os.sep) else None


def _index_file() -> str:
    return os.path.join(library_dir(), "index.json")


def _load() -> List[Dict]:
    try:
        with open(_index_file(), encoding="utf-8") as f:
            items = json.load(f)
        return items if isinstance(items, list) else []
    except (OSError, ValueError):
        return []


def _save(items: List[Dict]) -> None:
    os.makedirs(library_dir(), exist_ok=True)
    tmp = _index_file() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    os.replace(tmp, _index_file())  # a crash while saving cannot leave a half-written index


def _public(item: Dict) -> Dict:
    thumb = "thumbs/" + item["id"] + ".png"
    has_thumb = os.path.exists(os.path.join(library_dir(), "thumbs", item["id"] + ".png"))
    return {**item, "url": "/library/" + item["file"], "thumb": "/library/" + (thumb if has_thumb else item["file"])}


def list_items() -> List[Dict]:
    with _lock:
        items = [i for i in _load() if os.path.exists(os.path.join(library_dir(), i["file"]))]
    return [_public(i) for i in sorted(items, key=lambda i: i.get("added", 0), reverse=True)]


def _svg_size(data: bytes) -> tuple:
    text = data[:4096].decode("utf-8", "ignore")
    w = re.search(r'\bwidth\s*=\s*["\']?\s*([\d.]+)', text)
    h = re.search(r'\bheight\s*=\s*["\']?\s*([\d.]+)', text)
    if w and h:
        return int(float(w.group(1))), int(float(h.group(1)))
    box = re.search(r'viewBox\s*=\s*["\']\s*[-\d.]+[ ,]+[-\d.]+[ ,]+([\d.]+)[ ,]+([\d.]+)', text)
    return (int(float(box.group(1))), int(float(box.group(2)))) if box else (0, 0)


def add_item(name: str, data: bytes) -> Dict:
    """Store one image and return its entry. Raises ValueError if it is not a usable image."""
    if not data:
        raise ValueError("That file is empty.")
    if len(data) > MAX_BYTES:
        raise ValueError("That image is larger than 60 MB.")

    clean_name = os.path.basename(name or "image").strip() or "image"
    ext = os.path.splitext(clean_name)[1].lower()
    is_svg = ext == ".svg" or b"<svg" in data[:2048].lower()
    width = height = 0
    thumb_bytes = None
    if is_svg:
        ext, kind = ".svg", "svg"
        width, height = _svg_size(data)
    else:
        try:
            probe = Image.open(io.BytesIO(data))
            fmt = (probe.format or "").upper()
            probe.verify()
            image = Image.open(io.BytesIO(data))
            width, height = image.size
            preview = image.convert("RGBA")
        except Exception:
            raise ValueError("That file is not a picture this tool can use (png, jpg, gif, webp, bmp, svg).")
        if fmt not in FORMAT_TO_EXT:
            raise ValueError("That picture type is not supported (png, jpg, gif, webp, bmp, svg).")
        if EXTENSIONS.get(ext) != fmt.lower():
            ext = FORMAT_TO_EXT[fmt]  # the real type wins over a wrong file extension
        kind = EXTENSIONS[ext]
        preview.thumbnail((THUMB_SIZE, THUMB_SIZE))
        buf = io.BytesIO()
        preview.save(buf, "PNG")
        thumb_bytes = buf.getvalue()

    item_id = hashlib.sha1(data).hexdigest()[:12]
    filename = item_id + ext
    with _lock:
        os.makedirs(os.path.join(library_dir(), "thumbs"), exist_ok=True)
        path = os.path.join(library_dir(), filename)
        if not os.path.exists(path):
            with open(path, "wb") as f:
                f.write(data)
        if thumb_bytes:
            with open(os.path.join(library_dir(), "thumbs", item_id + ".png"), "wb") as f:
                f.write(thumb_bytes)
        items = _load()
        entry = next((i for i in items if i["id"] == item_id), None)
        if entry is None:
            entry = {"id": item_id, "file": filename, "type": kind, "width": width, "height": height,
                     "bytes": len(data), "added": time.time()}
            items.append(entry)
        entry["name"] = clean_name
        _save(items)
    return _public(entry)


def delete_item(item_id: str) -> bool:
    with _lock:
        items = _load()
        entry = next((i for i in items if i["id"] == item_id), None)
        if entry is None:
            return False
        for relative in (entry["file"], "thumbs/" + item_id + ".png"):
            path = safe_path(relative)
            if path and os.path.exists(path):
                os.remove(path)
        _save([i for i in items if i["id"] != item_id])
    return True
