"""PSNR/LPIPS of AnyTSR and bicubic at the scales of Table I, plus behaviour tests.

  python docker/evaluate.py --out DIR [--part table variants steps tests kernel perf]
  python docker/evaluate.py --out DIR --images DIR2 --tag hit --part table --scales 1.45 2 3 4 5 6
Writes DIR/<part>_<tag>.csv (raw values per image). LPIPS: lpips 0.1.4, AlexNet, whole image.
"""
import argparse
import csv
import glob
import os
import sys
import time

import lpips
import torch
import torch.nn.functional as F

import anytsr_lib as al

TABLE1 = [1.45, 1.55, 1.7, 1.8, 2, 2.2, 2.3, 2.45, 2.65, 2.8, 3, 3.1, 3.3, 3.55, 3.7, 3.9, 4,
          4.25, 4.4, 4.5, 4.6, 4.85, 5, 5.2, 5.3, 5.5, 5.8, 5.9, 6]
MAIN = [1.45, 2, 3, 4, 5, 6]


def gaussian_noise_down(img, scale):
    """Gaussian blur (sigma 0.4 x scale), bilinear sampling, noise of 2 grey levels."""
    low, high = al.crop_sizes(img, scale)
    gt = img[:, :high[0], :high[1]]
    sigma = 0.4 * scale
    r = int(3 * sigma + 1)
    g = torch.exp(-torch.arange(-r, r + 1).float() ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    x = F.pad(gt[None], (r, r, r, r), mode="reflect")
    x = F.conv2d(F.conv2d(x, g.view(1, 1, 1, -1)), g.view(1, 1, -1, 1))
    x = F.interpolate(x, size=low, mode="bilinear", align_corners=False)[0]
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(0)) * 2 / 255
    return (x + noise).clamp(0, 1), gt


class Evaluator:
    def __init__(self, args):
        self.args = args
        self.model = al.load_model()
        self.lp = lpips.LPIPS(net="alex", verbose=False).to(al.DEV).eval()
        self.images = []
        for p in sorted(glob.glob(os.path.join(args.images, "*.*"))):
            self.images.append((os.path.splitext(os.path.basename(p))[0], al.read_gray(p)))

    @torch.no_grad()
    def scores(self, pred, gt):
        a, b = ((x * 2 - 1).expand(3, -1, -1)[None].to(al.DEV) for x in (pred, gt))
        return [round(al.psnr(pred, gt), 4), round(al.psnr(pred, gt, False), 4),
                round(al.psnr8(pred, gt), 4), round(float(self.lp(a, b)), 5)]

    def sr(self, low, size):
        start = time.time()
        out = al.super_resolve(self.model, low, size)
        return out, round(time.time() - start, 3)

    def write(self, part, rows, head=("image", "scale", "method", "psnr_shave6", "psnr_full",
                                      "psnr_8bit_full", "lpips_alex", "seconds")):
        path = os.path.join(self.args.out, f"{part}_{self.args.tag}.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(rows)
        print("[eval] wrote", path, len(rows), "rows", flush=True)

    def table(self):
        rows = []
        for name, img in self.images:
            for s in self.args.scales:
                low, gt = al.make_pair(img, s)
                size = gt.shape[-2:]
                pred, sec = self.sr(low, size)
                bic = al.pil_resize(low, size)
                rows.append([name, s, "AnyTSR", *self.scores(pred, gt), sec])
                rows.append([name, s, "bicubic", *self.scores(bic, gt), ""])
                if s in (4, 6) and self.args.tag == "six":
                    for m, x in (("AnyTSR", pred), ("bicubic", bic)):
                        al.to_pil(x).save(os.path.join(self.args.out, f"{name}_x{s:g}_{m}.png"))
        self.write("table", rows)

    def variants(self):
        """Which interpolation could be the 'Bicubic' column of the paper?"""
        rows = []
        for name, img in self.images:
            for s in MAIN:
                low, gt = al.make_pair(img, s)
                size = gt.shape[-2:]
                ups = {"pil_bicubic": al.pil_resize(low, size),
                       "torch_bicubic": al.torch_up(low, size, "bicubic", align_corners=False),
                       "torch_bicubic_align_corners": al.torch_up(low, size, "bicubic", align_corners=True),
                       "bilinear": al.torch_up(low, size, "bilinear", align_corners=False),
                       "nearest": al.torch_up(low, size, "nearest")}
                rows += [[name, s, k, *self.scores(v, gt), ""] for k, v in ups.items()]
        self.write("variants", rows)

    def steps(self):
        rows = []
        for name, img in self.images:
            low, gt = al.make_pair(img, 6)
            h, w = low.shape[-2:]
            for label, chain in (("6", [6]), ("2-6", [2, 6]), ("2-4-6", [2, 4, 6])):
                for quant in (False, True):
                    x = low
                    for k in chain:
                        x = al.super_resolve(self.model, x, (h * k, w * k))
                        x = (x * 255).round() / 255 if quant else x
                    rows.append([name, 6, label + ("_8bit" if quant else ""), *self.scores(x, gt), ""])
        self.write("steps", rows)

    def tests(self):
        rows = []

        def both(name, s, label, low, gt):
            pred, sec = self.sr(low, gt.shape[-2:])
            bic = al.pil_resize(low, gt.shape[-2:], eight_bit=False).clamp(0, 1)
            rows.append([name, s, label + "/AnyTSR", *self.scores(pred, gt), sec])
            rows.append([name, s, label + "/bicubic", *self.scores(bic, gt), ""])
            return pred

        for name, img in self.images:
            for s in (2, 4):
                both(name, s, "8bit", *al.make_pair(img, s))
                both(name, s, "float", *al.make_pair(img, s, eight_bit=False))
            for s in (2.7183, 3.1416, 7.3, 8, 12):
                both(name, s, "any-scale", *al.make_pair(img, s))
            for s in (2, 4):
                for k in ("bilinear", "area", "nearest"):
                    both(name, s, "down-" + k, *al.make_pair(img, s, k))
                low, gt = al.make_pair(img, s)
                raw = F.interpolate(gt[None], size=low.shape[-2:], mode="bicubic", align_corners=False)
                both(name, s, "down-bicubic-no-antialias", raw[0].clamp(0, 1), gt)
                both(name, s, "down-gauss-noise", *gaussian_noise_down(img, s))
            low, gt = al.make_pair(img, 4)
            size = gt.shape[-2:]
            base = al.super_resolve(self.model, low, size)
            for label, fwd, inv in (("hflip", lambda x: x.flip(-1), lambda x: x.flip(-1)),
                                    ("vflip", lambda x: x.flip(-2), lambda x: x.flip(-2)),
                                    ("rot90", lambda x: x.rot90(1, (-2, -1)), lambda x: x.rot90(-1, (-2, -1)))):
                turned = fwd(low)
                back = inv(al.super_resolve(self.model, turned, size[::-1] if label == "rot90" else size))
                rows.append([name, 4, label + "/against GT", *self.scores(back, gt), ""])
                rows.append([name, 4, label + "/against unturned output", *self.scores(back, base), ""])
        self.write("tests", rows)

    def kernel(self):
        """Compiled scan against the pure-PyTorch ones (same weights, same input)."""
        if not al.USE_GPU:
            print("[eval] kernel: needs the GPU, skipped")
            return
        import importlib.util
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "shim/mamba_ssm/ops/selective_scan_interface.py")
        spec = importlib.util.spec_from_file_location("scan_shim", path)
        shim = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(shim)
        blocks = [m for m in self.model.modules() if hasattr(m, "selective_scan")]
        rows = []
        for name, img in self.images[:2]:
            for s in (4, 6):
                low, gt = al.make_pair(img, s)
                outs = {}
                for label, fn in (("compiled", selective_scan_fn), ("mamba_ref", selective_scan_ref),
                                  ("shim", shim.selective_scan_ref)):
                    for b in blocks:
                        b.selective_scan = fn
                    outs[label], sec = self.sr(low, gt.shape[-2:])
                    diff = float((outs[label] - outs["compiled"]).abs().max())
                    rows.append([name, s, label, diff, sec])
                    print("[eval] kernel", *rows[-1], flush=True)
        for b in blocks:
            b.selective_scan = selective_scan_fn
        self.write("kernel", rows, ("image", "scale", "scan", "max_abs_diff_to_compiled", "seconds"))

    def perf(self):
        rows = [["parameters", sum(p.numel() for p in self.model.parameters()), "", ""],
                ["parameters with gradient", sum(p.numel() for p in self.model.parameters() if p.requires_grad), "", ""]]
        img = self.images[0][1]
        cases = [(f"x{s:g} to 640x512", al.make_pair(img, s)) for s in MAIN]
        cases += [(f"native 640x512 input, x{s:g}", (img, img.new_zeros(1, int(512 * s), int(640 * s))))
                  for s in (1.5, 2)]
        for label, (low, gt) in cases:
            if not al.USE_GPU and label.startswith("native"):
                continue
            try:
                self.sr(low, gt.shape[-2:])
                if al.USE_GPU:
                    torch.cuda.reset_peak_memory_stats()
                secs = sorted(self.sr(low, gt.shape[-2:])[1] for _ in range(3))
                mem = torch.cuda.max_memory_allocated() / 2 ** 20 if al.USE_GPU else 0
                rows.append([label, f"{low.shape[-1]}x{low.shape[-2]}", secs[1], round(mem)])
            except RuntimeError as err:
                if "out of memory" not in str(err):
                    raise
                torch.cuda.empty_cache()
                rows.append([label, f"{low.shape[-1]}x{low.shape[-2]}", "out of memory", ""])
        self.write("perf", rows, ("case", "input", "median_seconds", "peak_MiB"))


def main():
    parts = ["table", "variants", "steps", "tests", "kernel", "perf"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=os.path.join(al.ROOT, "data/GT"))
    ap.add_argument("--tag", default="six")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scales", type=float, nargs="+", default=TABLE1)
    ap.add_argument("--part", nargs="+", default=parts, choices=parts)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ev = Evaluator(args)
    for part in args.part:
        start = time.time()
        getattr(ev, part)()
        print(f"[eval] {part}: {time.time() - start:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
