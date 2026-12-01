"""Local HTTP server backend for Manga Typesetter.

Provides API endpoints for text cleaning / inpainting, manga-ocr Japanese extraction,
font listing, engine status, and serves the web editor interface.
"""

import base64
import http.server
import json
import os
import socketserver
import mimetypes
import sys
import urllib.parse
import webbrowser
from typing import Any, Dict, Optional

# Ensure repository root is on Python path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

FONT_DIR = os.path.join(ROOT_DIR, "fonts")
PORT = 8765


def pick_engine(wanted: str) -> str:
    """The cleaning engine to use: the one asked for, or the best installed one below it."""
    import clean

    if wanted == "manga":
        try:
            import manga_lama

            if manga_lama.available():
                return "manga"
        except Exception:
            pass
        wanted = "lama"
    if wanted == "lama" and clean.lama_available():
        return "lama"
    return "opencv"


class TypesetterHandler(http.server.SimpleHTTPRequestHandler):
    """HTTP request handler for the typesetter frontend and API."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=ROOT_DIR, **kwargs)

    def end_headers(self) -> None:
        # Make the browser check for a newer copy every time, so an updated editor shows up on a
        # normal refresh. Saved library pictures keep their own long cache (they never change).
        if not self.path.startswith("/library/"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def reply(
        self,
        code: int,
        body: bytes,
        content_type: str = "text/plain",
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        """Send a formatted HTTP response with standard headers."""
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for header_key, header_val in extra_headers.items():
                self.send_header(header_key, header_val)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        """Handle POST requests for inpainting text cleaning or Japanese OCR."""
        if self.path == "/api/clean":
            return self._handle_clean()
        elif self.path == "/api/ocr":
            return self._handle_ocr()
        elif self.path == "/api/clean_mask":
            return self._handle_clean_mask()
        elif self.path == "/api/export_page":
            return self._handle_export_page()
        elif self.path == "/api/detect_text":
            return self._handle_detect_text()
        elif self.path == "/api/library":
            return self._handle_library_add()
        elif self.path == "/api/library/delete":
            return self._handle_library_delete()
        else:
            return self.reply(404, b"Not found")

    def _handle_clean(self) -> None:
        """Inpaint and clean original text inside dialogue boxes."""
        try:
            import cv2
            import numpy as np
            import clean
        except ImportError:
            msg = (
                "Missing packages. "
                "Run: py -m pip install opencv-python-headless numpy"
            )
            return self.reply(500, msg.encode("utf-8"))

        try:
            content_length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(content_length))

            # Decode base64 image data URL
            _, b64_data = payload["image"].split(",", 1)
            raw_bytes = base64.b64decode(b64_data)
            img = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)

            engine = pick_engine(payload.get("engine", "opencv"))

            # which kind of text was erased in each box ("dark"/"light"/"all"), so the editor can
            # pick a matching default text color (Auto mode reports what it actually found)
            modes = [
                clean.clean_region(
                    img,
                    poly=region["poly"],
                    mode=region.get("mode", "auto"),
                    grow=int(region.get("grow", 2)),
                    engine=engine,
                )
                for region in payload.get("regions", [])
            ]

            success, encoded_buf = cv2.imencode(".png", img)
            if not success:
                return self.reply(500, b"Failed to encode cleaned image.")

            self.reply(
                code=200,
                body=encoded_buf.tobytes(),
                content_type="image/png",
                extra_headers={"X-Engine": engine, "X-Modes": ",".join(m or "" for m in modes)},
            )
        except Exception as exc:
            self.reply(500, str(exc).encode("utf-8", "replace"))

    def _handle_clean_mask(self) -> None:
        """Erase exactly the area the user painted (white pixels of the mask image)."""
        try:
            import cv2
            import numpy as np
            import clean
        except ImportError:
            msg = "Missing packages. Run: py -m pip install opencv-python-headless numpy"
            return self.reply(500, msg.encode("utf-8"))

        try:
            content_length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(content_length))

            raw_img = base64.b64decode(payload["image"].split(",", 1)[1])
            img = cv2.imdecode(np.frombuffer(raw_img, np.uint8), cv2.IMREAD_COLOR)

            raw_mask = base64.b64decode(payload["mask"].split(",", 1)[1])
            mask = cv2.imdecode(np.frombuffer(raw_mask, np.uint8), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                return self.reply(400, b"Could not read the painted mask.")
            if mask.shape != img.shape[:2]:
                mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

            engine = pick_engine(payload.get("engine", "opencv"))

            areas = clean.inpaint_mask(
                img, mask, engine=engine, grow=int(payload.get("grow", 2)), texture=bool(payload.get("texture", True))
            )

            success, encoded_buf = cv2.imencode(".png", img)
            if not success:
                return self.reply(500, b"Failed to encode cleaned image.")
            self.reply(
                code=200,
                body=encoded_buf.tobytes(),
                content_type="image/png",
                extra_headers={"X-Engine": engine, "X-Regions": str(areas)},
            )
        except Exception as exc:
            self.reply(500, str(exc).encode("utf-8", "replace"))

    def _handle_library_add(self) -> None:
        """Save one picture in the image library (it stays after the server is closed)."""
        try:
            import library
        except ImportError:
            return self.reply(500, b"Missing packages. Run: py -m pip install pillow")
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(content_length))
            data = base64.b64decode(payload["data"].split(",", 1)[-1])
            item = library.add_item(payload.get("name", "image"), data)
            self.reply(200, json.dumps(item).encode("utf-8"), "application/json")
        except ValueError as exc:
            self.reply(400, str(exc).encode("utf-8", "replace"))
        except Exception as exc:
            self.reply(500, str(exc).encode("utf-8", "replace"))

    def _handle_library_delete(self) -> None:
        try:
            import library

            content_length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(content_length))
            ok = library.delete_item(str(payload.get("id", "")))
            self.reply(200 if ok else 404, json.dumps({"deleted": ok}).encode("utf-8"), "application/json")
        except Exception as exc:
            self.reply(500, str(exc).encode("utf-8", "replace"))

    def _serve_library_file(self, request_path: str) -> None:
        """Serve a saved picture. Only files inside the library folder can be reached."""
        try:
            import library
        except ImportError:
            return self.reply(500, b"Missing packages. Run: py -m pip install pillow")
        relative = urllib.parse.unquote(request_path[len("/library/"):])
        full = library.safe_path(relative)
        if not full or not os.path.isfile(full):
            return self.reply(404, b"Not found")
        with open(full, "rb") as f:
            body = f.read()
        extra = {"Cache-Control": "max-age=31536000, immutable"}  # files are named by their content
        if full.lower().endswith(".svg"):
            extra["Content-Security-Policy"] = "sandbox"  # a picture must never run scripts
        self.reply(200, body, mimetypes.guess_type(full)[0] or "application/octet-stream", extra)

    def _handle_detect_text(self) -> None:
        """Find the lettering on ONE page and return it as a mask image (white = text)."""
        try:
            import cv2
            import numpy as np
            import autoclean
        except ImportError:
            msg = "Missing packages. Run: py -m pip install opencv-python-headless numpy"
            return self.reply(500, msg.encode("utf-8"))

        try:
            content_length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(content_length))
            raw = base64.b64decode(payload["image"].split(",", 1)[1])
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)

            mask = autoclean.detect_text_mask(img, thresh=float(payload.get("thresh", 0.3)))
            areas = max(0, cv2.connectedComponents(cv2.dilate(mask, np.ones((25, 25), np.uint8)))[0] - 1)

            success, encoded_buf = cv2.imencode(".png", mask)
            if not success:
                return self.reply(500, b"Failed to encode the text mask.")
            self.reply(
                code=200,
                body=encoded_buf.tobytes(),
                content_type="image/png",
                extra_headers={"X-Regions": str(areas)},
            )
        except Exception as exc:
            self.reply(500, str(exc).encode("utf-8", "replace"))

    def _handle_export_page(self) -> None:
        """Build one finished page from the original file, keeping its format and size."""
        try:
            import exporter
        except ImportError:
            msg = "Missing packages. Run: py -m pip install pillow numpy"
            return self.reply(500, msg.encode("utf-8"))

        try:
            content_length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(content_length))

            def decode(data_url):
                return base64.b64decode(data_url.split(",", 1)[-1]) if data_url else None

            data, out_name = exporter.export_page(
                decode(payload["original"]),
                payload.get("name", "page.png"),
                decode(payload.get("cleaned")),
                decode(payload.get("overlay")),
                decode(payload.get("images")),
                bool(payload.get("match", True)),
            )
            self.reply(
                code=200,
                body=data,
                content_type="application/octet-stream",
                extra_headers={"X-Name": urllib.parse.quote(out_name)},
            )
        except Exception as exc:
            self.reply(500, str(exc).encode("utf-8", "replace"))

    def _handle_ocr(self) -> None:
        """Extract Japanese text from bounding box crops using manga-ocr."""
        try:
            import cv2
            import numpy as np
            import ocr
        except ImportError:
            msg = "Missing packages. Run: py -m pip install manga-ocr"
            return self.reply(500, msg.encode("utf-8"))

        if not getattr(ocr, "manga_ocr_available", lambda: False)():
            msg = "manga-ocr is not installed. Run: py -m pip install manga-ocr"
            return self.reply(500, msg.encode("utf-8"))

        try:
            content_length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(content_length))

            _, b64_data = payload["image"].split(",", 1)
            raw_bytes = base64.b64decode(b64_data)
            img = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)

            results = []
            for region in payload.get("regions", []):
                reg_id = region.get("id")
                crop = ocr.extract_box_crop(img, region["poly"])
                text = ocr.run_ocr(crop) if crop is not None else ""
                results.append({"id": reg_id, "text": text})

            body = json.dumps({"results": results}).encode("utf-8")
            self.reply(200, body, "application/json")
        except Exception as exc:
            self.reply(500, str(exc).encode("utf-8", "replace"))

    def do_GET(self) -> None:
        """Handle GET requests for API status, font catalog, or static files."""
        path_without_query = self.path.split("?")[0]

        if path_without_query == "/api/library":
            try:
                import library

                return self.reply(200, json.dumps(library.list_items()).encode("utf-8"), "application/json")
            except ImportError:
                return self.reply(500, b"Missing packages. Run: py -m pip install pillow")

        if path_without_query.startswith("/library/"):
            return self._serve_library_file(path_without_query)

        if path_without_query == "/api/engines":
            try:
                import clean
                clean_info = {"opencv": True, "lama": clean.lama_available()}
            except Exception:
                clean_info = {"opencv": False, "lama": False}
            try:
                import manga_lama

                clean_info["manga"] = manga_lama.available()
                clean_info["mangaDownloaded"] = manga_lama.downloaded()
            except Exception:
                clean_info["manga"] = False

            try:
                import ocr
                ocr_available = getattr(ocr, "manga_ocr_available", lambda: False)()
            except Exception:
                ocr_available = False

            info = {**clean_info, "ocr": ocr_available}
            body = json.dumps(info).encode("utf-8")
            return self.reply(200, body, "application/json")

        if path_without_query == "/api/fonts":
            os.makedirs(FONT_DIR, exist_ok=True)
            valid_extensions = (".ttf", ".otf", ".woff", ".woff2")
            font_names = sorted(
                filename
                for filename in os.listdir(FONT_DIR)
                if filename.lower().endswith(valid_extensions)
            )
            body = json.dumps(font_names).encode("utf-8")
            return self.reply(200, body, "application/json")

        # Fallback to standard static file serving (index.html, etc.)
        super().do_GET()

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress standard HTTP access log messages to keep console clean."""
        pass


def main() -> None:
    """Start the typesetter local server and open the web browser."""
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    server_address = ("127.0.0.1", PORT)

    with socketserver.ThreadingTCPServer(server_address, TypesetterHandler) as server:
        editor_url = f"http://127.0.0.1:{PORT}/index.html"
        print(f"Typesetter running at {editor_url}\nPress Ctrl+C to stop.")
        webbrowser.open(editor_url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server.")


if __name__ == "__main__":
    main()

