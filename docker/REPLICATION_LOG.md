---
venue: IROS
year: 2025
repo: vision4robotics__AnyTSR
url: https://github.com/vision4robotics/AnyTSR
commit: 26e5bd5
paper: "AnyTSR: Any-Scale Thermal Super-Resolution for UAV"
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/ (anytsr_lib.py, run_demo.py, evaluate.py, shim/)
base_image: ubuntu:22.04 (builder nvidia/cuda:11.7.1-devel-ubuntu22.04)
gpu_required: optional
data: "bundled (six 640x512 images, weights); second sample: 50 images of HIT-UAV (Zenodo, CC0, 815 MB)"
demo: AnyTSR against bicubic on the six bundled images, with table, PASS/FAIL and figure (CPU x6; GPU x4 and x6)
run_command: docker build -t osrr/vision4robotics__anytsr:demo . && docker run --rm --init --network none osrr/vision4robotics__anytsr:demo
result: partial
result_detail: "Released weights beat bicubic on 6/6 bundled images at all 29 scales of Table I; mean gain x2/x4/x6 land 6.90/4.32/2.89 dB (paper, 300 other images: 6.08/3.45/2.35), water 3.51/2.77/1.47 (2.11/1.79/1.37); the 1 dB criterion on the gain failed in 2 of 10 cells; Table I not recomputable, test sets not public without a code"
fixes: "mamba-ssm and causal-conv1d built from GitHub tags (PyPI source packages lack the C++/CUDA files); sm_61 added for Pascal; only the needed packages installed; pure-PyTorch scan for CPU; own runner because demo.py --scale crashes"
image_size: 4.43 GB
build_minutes: 25
work_minutes: 65
date: "2026-12-29"
---

## Summary
Inference with the released weights works on GPU (compiled Mamba kernel) and on CPU (our PyTorch scan). The large gain over bicubic, its fall with the scale and the PSNR loss of multi-step synthesis (Table III) all appear on the six bundled images. This is **not** a reproduction of Table I: six images chosen by the authors, against 300 land and 200 water images. LIIF, LTE and SRNO were not run. The advantage depends strongly on the bicubic, antialiased reduction used in training.

## Repository
`demo.py`, model, weights (1,866,105 parameters), six images: four land (0102, 0169, 0215, 0426), two water (0142, 0162), judged by eye. No metric or training script. **No licence file: the image must not be published.** UAV-TSR is not included; the follow-up repository gives it only through Baidu with a code (not used).

## Steps
1. PyPI sources of `causal-conv1d` 1.0.0 failed (`causal_conv1d.cpp ... missing`), and `mamba-ssm` 1.0.1 too; the GitHub tags build, with sm_70 replaced by sm_61. PyTorch 1.13.0, CUDA 11.7, Python 3.10 as in the README. `mamba_ssm/__init__.py` emptied (it imports a language model stack).
2. `demo.py` as released runs at x6; its images equal ours within 1 grey level (0102 and 0142 checked). `--scale 4` ends in `TypeError: unsupported operand type(s) for /: 'int' and 'str'`. The checkpoint loads with `weights_only=True`.
3. Metrics are ours: PSNR in float, one channel, 6 border pixels removed (`utils.calc_psnr`, case `UAV-TSR`; without the border the gains change by at most 0.11 dB); LPIPS with AlexNet (assumed; the paper does not say).
4. Criterion written before the first run. The first evaluation stopped on a file permission of the LPIPS weights; the CPU demo was cut from two scales (7 min) to x6 (under 3 min). The criterion was not changed.

## Result
Mean PSNR in dB, bicubic > AnyTSR (gain); paper gain from 300 / 200 other images:

| Scale | land (4) | paper set 1 | water (2) | paper set 2 | HIT-UAV (50) |
|---|---|---|---|---|---|
| 1.45 | 38.24 > 46.52 (8.27) | 7.61 | 35.28 > 38.18 (2.90) | 2.26 | 46.70 > 46.79 (0.08) |
| 2 | 35.34 > 42.24 (6.90) | 6.08 | 31.74 > 35.25 (3.51) | 2.11 | 42.77 > 43.45 (0.68) |
| 3 | 32.42 > 37.81 (5.39) | 4.36 | 29.20 > 32.14 (2.94) | 1.98 | 38.16 > 39.95 (1.80) |
| 4 | 30.58 > 34.90 (4.32) | 3.45 | 27.77 > 30.54 (2.77) | 1.79 | 35.08 > 37.43 (2.35) |
| 5 | 29.25 > 32.58 (3.33) | 2.80 | 26.94 > 29.09 (2.15) | 1.56 | 33.08 > 35.43 (2.35) |
| 6 | 28.33 > 31.22 (2.89) | 2.35 | 26.49 > 27.96 (1.47) | 1.37 | 31.66 > 33.83 (2.17) |

Per image, AnyTSR (gain) at x2 / x4 / x6: 0102 40.07 (7.68) / 32.46 (4.69) / 28.87 (2.98); 0142 35.06 (3.00) / 30.73 (2.45) / 28.25 (1.26); 0162 35.43 (4.02) / 30.34 (3.09) / 27.67 (1.69); 0169 43.93 (5.26) / 37.28 (3.75) / 33.50 (2.71); 0215 44.16 (7.00) / 37.58 (5.26) / 33.75 (3.84); 0426 40.77 (7.65) / 32.26 (3.58) / 28.79 (2.05).

- **Criterion:** met: C1 (6/6 images, 29 scales), C3 (LPIPS), C4 (trend), C5 (steps), C6 (scans agree within 4e-6). **Not met: C2**, gain within 1.0 dB of the paper: 8 of 10 cells; land x3 differs by 1.03 dB, water x2 by 1.40 dB.
- **Bicubic column:** the paper's values (37.49 at x1.45, 27.77 at x6) are 0.75 and 0.56 dB below our land mean with PIL bicubic, and a 7.6 dB gap at x1.45 is plausible for such images. On land, PIL and PyTorch bicubic differ by 0.1 to 0.3 dB and bilinear is 0.6 to 1.1 dB lower; nothing suggests a wrong kernel, but six images cannot identify it.
- **Table III, x6:** one step / x2 then x6 / x2, x4, x6: land 31.22 / 29.85 / 28.83 (paper 30.12 / 28.83 / 28.01), water 27.96 / 27.73 / 27.28 (28.92 / 28.52 / 28.03). LPIPS says the opposite: one step is the worst on average (0.263 against 0.216 and 0.228); two steps are better than one on 6/6 images. The paper reports only PSNR here.
- **HIT-UAV:** another camera, JPEG images; every 11th or 12th image of its test split. AnyTSR wins on PSNR in 32/50 images at x1.45, 49/50 at x2 and 50/50 from x3; LPIPS better in all cases. The large gains at small scales do not carry over.
- **Other reductions, x4, mean gain:** bicubic 3.79 dB; bilinear 2.98; Gaussian blur with noise (2 grey levels) 2.06; area 1.49; **bicubic without antialias -3.30; nearest -3.10** (worse than bicubic up-sampling on 6/6 images, also at x2).
- **Any scale:** x2.718 +4.86 dB, x3.142 +4.34, x7.3 +1.66, x8 +1.46 (6/6 each); x12 -3.20 (0/6), so the useful range ends between x8 and x12.
- **8-bit input:** float input adds 0.14 dB at x2 and 0.07 dB at x4. **Flips and rotation:** PSNR against ground truth changes by at most 0.06 dB in the group means; outputs agree at 46 to 47 dB.
- **Cost (Quadro P3000, load about 2):** 0.82 s (x6) to 2.8 s (x1.45) per 640x512 output, peak 4.4 GB; CPU (2 cores) about 27 s at x6 and 44 s at x4. A native 640x512 input at x1.5 or x2 runs out of memory on 6 GB.
- **Arithmetic of the paper:** AnyTSR is best in PSNR and LPIPS in all 58 rows; the quoted differences (0.30, 7.61, 0.09/0.0154, 0.20 to 0.46 dB, 0.0029 to 0.0066, 0.12/0.0107) follow from Table I; Tables II and III agree with it.

## How to reproduce
The image is not published (no licence); build it from the public fork.
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/vision4robotics__AnyTSR.git
cd vision4robotics__AnyTSR
docker build -t osrr/vision4robotics__anytsr:demo .
docker run --rm --init --network none osrr/vision4robotics__anytsr:demo              # CPU, 3 min
docker run --rm --init --network none --gpus all osrr/vision4robotics__anytsr:demo   # GPU
docker run --rm --init --network none --gpus all -v <out>:/out osrr/vision4robotics__anytsr:demo python docker/evaluate.py --out /out
```
`<out>` must be writable by uid 1001. For HIT-UAV add `-v <images>:/hit:ro` and `--images /hit --tag hit --part table`.

## Limitations / notes
- Six images are a tiny, non-random sample, and they may have been chosen because they look good; land and water means rest on four and two images. GPU results use the compiled kernel; the CPU path uses our scan, not the authors' dependency.
- Review (main session): PSNR recomputed with separate code from the saved x4 and x6 output images and own bicubic images: equal to the table to 0.01 dB for 6/6 images; the gains, the 174/174 wins and the HIT-UAV means recomputed from the raw values. The land and water labels were confirmed by looking at the images. LPIPS, the reduction tests and the timings were not recomputed.
