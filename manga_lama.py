"""Manga LaMa: a big LaMa inpainting model finetuned on manga and anime pages.

Weights: dreMaz/AnimeMangaInpainting (lama_large_512px.ckpt) on Hugging Face, downloaded on first
use into the same cache folder as the text detection model and checked against its SHA-256.

The network is rebuilt here in plain PyTorch (the standard "big LaMa" layout: Fast Fourier
Convolution ResNet, 18 blocks), and the checkpoint is opened with torch.load(weights_only=True),
so loading it never runs code from the file. Runs on the CPU; no graphics card needed.
"""

import os
import threading

import numpy as np

MODEL_URL = "https://huggingface.co/dreMaz/AnimeMangaInpainting/resolve/main/lama_large_512px.ckpt"
MODEL_SHA256 = "11d30fbb3000fb2eceae318b75d9ced9229d99ae990a7f8b3ac35c8d31f2c935"
MODEL_NAME = "lama_large_512px.ckpt"

# The model was trained on 512px crops. Bigger areas are shrunk to this size for the model and
# the result is scaled back up, which keeps it fast on a laptop CPU.
MAX_SIDE = 1024

_model = None
_lock = threading.Lock()


def available() -> bool:
    """PyTorch is the only requirement (the weights are downloaded when first used)."""
    try:
        import importlib.util

        return importlib.util.find_spec("torch") is not None
    except Exception:
        return False


def model_path() -> str:
    import autoclean  # shares the cache folder and the checked downloader

    return os.path.join(autoclean.model_dir(), MODEL_NAME)


def downloaded() -> bool:
    return os.path.exists(model_path())


def ensure_model() -> str:
    path = model_path()
    if os.path.exists(path):
        return path
    import autoclean

    print("Downloading the manga LaMa model (about 200 MB, first use only)...")
    try:
        autoclean.download(MODEL_URL, path, MODEL_SHA256)
    except Exception as exc:
        raise RuntimeError(
            f"Could not download the manga LaMa model ({exc}). "
            f"You can download it yourself from {MODEL_URL} and save it as {path}"
        )
    return path


def _build():
    """The big LaMa generator, laid out exactly like the checkpoint's keys."""
    import torch
    from torch import nn

    class FourierUnit(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.conv_layer = nn.Conv2d(cin * 2, cout * 2, 1, bias=False)
            self.bn = nn.BatchNorm2d(cout * 2)
            self.relu = nn.ReLU(True)

        def forward(self, x):
            b = x.shape[0]
            f = torch.fft.rfftn(x.float(), dim=(-2, -1), norm="ortho")
            f = torch.stack((f.real, f.imag), dim=-1).permute(0, 1, 4, 2, 3).contiguous()
            f = f.view((b, -1) + f.size()[3:])
            f = self.relu(self.bn(self.conv_layer(f)))
            f = f.view((b, -1, 2) + f.size()[2:]).permute(0, 1, 3, 4, 2).contiguous()
            f = torch.complex(f[..., 0], f[..., 1])
            return torch.fft.irfftn(f, s=x.shape[-2:], dim=(-2, -1), norm="ortho")

    class SpectralTransform(nn.Module):
        def __init__(self, cin, cout, stride=1):
            super().__init__()
            self.downsample = nn.AvgPool2d(2, 2) if stride == 2 else nn.Identity()
            self.conv1 = nn.Sequential(nn.Conv2d(cin, cout // 2, 1, bias=False), nn.BatchNorm2d(cout // 2), nn.ReLU(True))
            self.fu = FourierUnit(cout // 2, cout // 2)
            self.conv2 = nn.Conv2d(cout // 2, cout, 1, bias=False)

        def forward(self, x):
            x = self.conv1(self.downsample(x))
            return self.conv2(x + self.fu(x))

    class FFC(nn.Module):
        def __init__(self, cin, cout, k, gin, gout, stride=1, padding=0, dilation=1):
            super().__init__()
            in_g = int(cin * gin)
            in_l = cin - in_g
            out_g = int(cout * gout)
            out_l = cout - out_g
            self.gout = gout

            def conv(a, b):
                if a == 0 or b == 0:
                    return nn.Identity()
                return nn.Conv2d(a, b, k, stride, padding, dilation, bias=False, padding_mode="reflect")

            self.convl2l = conv(in_l, out_l)
            self.convl2g = conv(in_l, out_g)
            self.convg2l = conv(in_g, out_l)
            self.convg2g = SpectralTransform(in_g, out_g, stride) if in_g and out_g else nn.Identity()

        def forward(self, x):
            x_l, x_g = x if isinstance(x, tuple) else (x, 0)
            out_l, out_g = 0, 0
            if self.gout != 1:
                out_l = self.convl2l(x_l) + self.convg2l(x_g)
            if self.gout != 0:
                out_g = self.convl2g(x_l) + self.convg2g(x_g)
            return out_l, out_g

    class FFC_BN_ACT(nn.Module):
        def __init__(self, cin, cout, k, gin, gout, stride=1, padding=0, dilation=1, act=True):
            super().__init__()
            self.ffc = FFC(cin, cout, k, gin, gout, stride, padding, dilation)
            out_g = int(cout * gout)
            self.bn_l = nn.Identity() if gout == 1 else nn.BatchNorm2d(cout - out_g)
            self.bn_g = nn.Identity() if gout == 0 else nn.BatchNorm2d(out_g)
            self.act_l = nn.ReLU(True) if act and gout != 1 else nn.Identity()
            self.act_g = nn.ReLU(True) if act and gout != 0 else nn.Identity()

        def forward(self, x):
            x_l, x_g = self.ffc(x)
            return self.act_l(self.bn_l(x_l)), self.act_g(self.bn_g(x_g))

    class ResBlock(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.conv1 = FFC_BN_ACT(dim, dim, 3, 0.75, 0.75, padding=1)
            self.conv2 = FFC_BN_ACT(dim, dim, 3, 0.75, 0.75, padding=1)

        def forward(self, x):
            x_l, x_g = x if isinstance(x, tuple) else (x, 0)
            y_l, y_g = self.conv2(self.conv1((x_l, x_g)))
            return x_l + y_l, x_g + y_g

    class Concat(nn.Module):
        def forward(self, x):
            x_l, x_g = x
            return torch.cat([x_l, x_g], dim=1) if torch.is_tensor(x_g) else x_l

    class Generator(nn.Module):
        def __init__(self):
            super().__init__()
            layers = [nn.ReflectionPad2d(3), FFC_BN_ACT(4, 64, 7, 0, 0)]
            layers += [FFC_BN_ACT(64, 128, 3, 0, 0, stride=2, padding=1)]
            layers += [FFC_BN_ACT(128, 256, 3, 0, 0, stride=2, padding=1)]
            layers += [FFC_BN_ACT(256, 512, 3, 0, 0.75, stride=2, padding=1)]
            layers += [ResBlock(512) for _ in range(18)]
            layers += [Concat()]
            for cin, cout in ((512, 256), (256, 128), (128, 64)):
                layers += [nn.ConvTranspose2d(cin, cout, 3, stride=2, padding=1, output_padding=1), nn.BatchNorm2d(cout), nn.ReLU(True)]
            layers += [nn.ReflectionPad2d(3), nn.Conv2d(64, 3, 7), nn.Sigmoid()]
            self.model = nn.Sequential(*layers)

        def forward(self, x):
            return self.model(x)

    return Generator()


def _load():
    global _model
    if _model is None:
        import torch

        state = torch.load(ensure_model(), map_location="cpu", weights_only=True)
        state = state.get("gen_state_dict", state)
        net = _build()
        net.load_state_dict(state, strict=True)
        net.eval()
        _model = net
    return _model


def inpaint(crop_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Redraw the white pixels of mask in crop (BGR uint8). Returns a new BGR image."""
    import cv2
    import torch

    h, w = crop_bgr.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w))
    img = crop_bgr
    m = mask
    if scale < 1.0:
        size = (max(8, round(w * scale)), max(8, round(h * scale)))
        img = cv2.resize(crop_bgr, size, interpolation=cv2.INTER_AREA)
        m = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)

    # The network needs sides that are multiples of 8; pad by mirroring the edges
    ih, iw = img.shape[:2]
    ph, pw = (-ih) % 8, (-iw) % 8
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="symmetric")
    m = np.pad((m > 0).astype(np.float32), ((0, ph), (0, pw)), mode="symmetric")

    with _lock:
        net = _load()
        with torch.inference_mode():
            t_img = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0
            t_mask = torch.from_numpy(m)[None, None]
            out = net(torch.cat([t_img * (1 - t_mask), t_mask], dim=1))
    out = (out[0].permute(1, 2, 0).numpy()[:ih, :iw] * 255.0).clip(0, 255).astype(np.uint8)
    out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    if scale < 1.0:
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
    return out
