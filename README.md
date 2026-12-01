# Potato Typer

Yet another manga typesetter, but CPU powered. Clean and typeset manga pages on any laptop, no GPU and no Adobe Photoshop needed. A browser-based editor backed by a small local Python server.

## Features

- **Text detection**: finds text regions automatically (ComicTextDetector)
- **Cleaning**: removes original text with OpenCV or a manga-finetuned LaMa inpainting model, with screentone-aware filling
- **OCR**: reads Japanese text with manga-ocr
- **Typesetting**: canvas editor with word wrapping, CJK support and your own fonts
- **Export** of finished pages

Everything runs on CPU: built and tested on a 2-core laptop with integrated graphics.

## Getting started

Requires Python 3.

```
start.bat
```

This installs the dependencies (`opencv-python-headless`, `numpy`, `pillow`, `manga-ocr`) and starts the editor at http://127.0.0.1:8765. The first run downloads PyTorch and model weights, so it can take a few minutes.

Or manually:

```
pip install opencv-python-headless numpy pillow manga-ocr
python server.py
```

## Fonts

Fonts are not included. Copy your `.ttf` / `.otf` files into `fonts/`, then click **Refresh fonts** in the editor.
