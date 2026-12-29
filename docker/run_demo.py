"""Headless demo: AnyTSR against bicubic on the six bundled images. Prints PASS or FAIL."""
import argparse
import glob
import os
import sys
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

import anytsr_lib as al  # noqa: E402

LAND = ("0102", "0169", "0215", "0426")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", type=float, nargs="+", default=[4.0, 6.0] if al.USE_GPU else [6.0],
                    help="default: 4 and 6 on the GPU, 6 on the CPU (about 30 s per image)")
    ap.add_argument("--out", default=os.environ.get("DEMO_OUT") or tempfile.mkdtemp(prefix="anytsr_"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("DEMO_THREADS", "2")))
    model = al.load_model()
    scan = "compiled CUDA kernel" if al.USE_GPU else "pure-PyTorch scan (docker/shim)"
    print(f"[demo] device={al.DEV} scan={scan} parameters={sum(p.numel() for p in model.parameters())}")
    print(f"[demo] {'image':6s} {'scene':5s} {'scale':>5s} {'bicubic':>8s} {'AnyTSR':>8s} {'gain dB':>8s} {'s':>6s}")
    wins, gains, panels = 0, [], []
    for path in sorted(glob.glob(os.path.join(al.ROOT, "data/GT/*.png"))):
        name = os.path.splitext(os.path.basename(path))[0]
        img = al.read_gray(path)
        for scale in args.scales:
            low, gt = al.make_pair(img, scale)
            start = time.time()
            pred = al.super_resolve(model, low, gt.shape[-2:])
            took = time.time() - start
            bic = al.pil_resize(low, gt.shape[-2:])
            a, b = al.psnr(bic, gt), al.psnr(pred, gt)
            wins += b > a
            gains.append(b - a)
            print(f"[demo] {name:6s} {'land' if name in LAND else 'water':5s} {scale:5g} "
                  f"{a:8.2f} {b:8.2f} {b - a:8.2f} {took:6.1f}", flush=True)
            al.to_pil(pred).save(os.path.join(args.out, f"{name}_x{scale:g}.png"))
        panels.append((name, scale, a, b, bic, pred, gt))
    fig, axes = plt.subplots(3, len(panels), figsize=(2.6 * len(panels), 7.2))
    for col, (name, scale, a, b, bic, pred, gt) in enumerate(panels):
        titles = (f"{name} x{scale:g} bicubic {a:.2f} dB", f"AnyTSR {b:.2f} dB", "ground truth")
        for row, (im, title) in enumerate(zip((bic, pred, gt), titles)):
            axes[row, col].imshow(im[0, 150:310, 200:400], cmap="gray", vmin=0, vmax=1)
            axes[row, col].set_title(title, fontsize=8)
            axes[row, col].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "demo.png"), dpi=110)
    good = wins == len(gains) and sum(gains) / len(gains) > 1.0
    print(f"[demo] AnyTSR better in {wins}/{len(gains)} cases, mean gain {sum(gains) / len(gains):.2f} dB; "
          f"figure {args.out}/demo.png")
    print(f"[demo] RESULT: {'PASS' if good else 'FAIL'}")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
