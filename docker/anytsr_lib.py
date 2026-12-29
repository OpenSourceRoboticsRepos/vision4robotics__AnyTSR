"""Helpers around the released AnyTSR model: loading, degradation, inference, PSNR."""
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.environ.get("ANYTSR_ROOT", "/opt/AnyTSR")
sys.path.insert(0, ROOT)
USE_GPU = torch.cuda.is_available()
if not USE_GPU:
    # The compiled kernel needs CUDA, and models/AnyTSR.py calls .cuda() on a new tensor.
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "shim"))
    torch.Tensor.cuda = lambda self, *a, **k: self
DEV = torch.device("cuda" if USE_GPU else "cpu")

import models  # noqa: E402
from utils import calc_psnr, make_coord  # noqa: E402

PIL_KERNELS = {"bicubic": Image.BICUBIC, "bilinear": Image.BILINEAR,
               "area": Image.BOX, "nearest": Image.NEAREST}


def load_model():
    spec = torch.load(os.path.join(ROOT, "weights/checkpoints.pth"),
                      map_location="cpu", weights_only=True)
    return models.make(spec, load_sd=True).to(DEV).eval()


def read_gray(path):
    """One-channel float image in [0, 1], as in demo.py."""
    return torch.from_numpy(np.array(Image.open(path).convert("L"))).float()[None] / 255


def to_pil(x):
    return Image.fromarray((x[0].clamp(0, 1) * 255).round().byte().cpu().numpy())


def pil_resize(x, size, kernel="bicubic", eight_bit=True):
    """PIL resampling (antialiased when it reduces), through 8 bit as demo.py, or in float."""
    im = to_pil(x) if eight_bit else Image.fromarray(x[0].cpu().numpy(), mode="F")
    y = torch.from_numpy(np.array(im.resize((size[1], size[0]), PIL_KERNELS[kernel]))).float()[None]
    return y / 255 if eight_bit else y


def crop_sizes(img, scale):
    h, w = (math.floor(n / scale + 1e-9) for n in img.shape[-2:])
    return (h, w), (round(h * scale), round(w * scale))


def make_pair(img, scale, kernel="bicubic", eight_bit=True):
    lr, hr = crop_sizes(img, scale)
    gt = img[:, :hr[0], :hr[1]]
    return pil_resize(gt, lr, kernel, eight_bit), gt


@torch.no_grad()
def super_resolve(model, low, size):
    """Same tensors as demo.py; the whole image in one query."""
    inp = ((low - 0.5) / 0.5).unsqueeze(0).to(DEV)
    coord = make_coord(list(size), flatten=False).unsqueeze(0).to(DEV)
    cell = torch.tensor([[2 / size[0], 2 / size[1]]], dtype=torch.float32, device=DEV)
    scale = torch.tensor([[size[0] / low.shape[-2]]], device=DEV)
    pred = model(inp, coord, cell, scale)[0]
    return (pred * 0.5 + 0.5).clamp(0, 1).cpu()


def torch_up(low, size, mode, **kw):
    return F.interpolate(low[None], size=tuple(size), mode=mode, **kw)[0].clamp(0, 1)


def psnr(a, b, shave=True):
    return float(calc_psnr(a, b, dataset="UAV-TSR" if shave else None))


def psnr8(a, b):
    q = [(x.clamp(0, 1) * 255).round() / 255 for x in (a, b)]
    return float(calc_psnr(*q))
