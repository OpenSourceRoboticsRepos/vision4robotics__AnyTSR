# CLAUDE.md

AnyTSR (IROS 2025): any-scale super-resolution of one-channel thermal UAV images. Inference code, released weights
(`weights/checkpoints.pth`, 1.87 M parameters) and six 640x512 ground-truth images. No training script, no metric script, no licence file.

## Architecture
- `models/Encoder.py`: scale-specific encoder, 12 state-space blocks (`SS2D`, four scan directions, needs `mamba_ssm` selective scan) + Sobel/Laplace branch.
- `models/AnyTSR.py`: upsampler; offsets by attention, RBF-weighted local ensemble of 4 neighbours, two Galerkin attention layers, bilinear residual.
- `demo.py`: crops, reduces with 8-bit PIL bicubic, restores, writes PNG. Works only with the default scale 6 (`--scale` stays a string).
- `utils.py`: `calc_psnr` (`UAV-TSR` removes 6 border pixels), `make_coord`.

## Docker (added by the replication)
- `Dockerfile`: two stages; mamba-ssm 1.0.1 and causal-conv1d 1.0.0 built for sm_61, sm_80 and sm_90 with CUDA 11.7, PyTorch 1.13.0.
- `docker/anytsr_lib.py` model loading, degradation, inference, PSNR; `docker/run_demo.py` demo (CPU x6; GPU x4 and x6).
- `docker/evaluate.py` Table I scales, bicubic variants, Table III, robustness, kernel agreement, memory.
- `docker/shim/`: pure-PyTorch selective scan, used only when there is no GPU.

    docker build -t osrr/vision4robotics__anytsr:demo .
    docker run --rm --init --network none osrr/vision4robotics__anytsr:demo             # CPU, about 3 min
    docker run --rm --init --network none --gpus all osrr/vision4robotics__anytsr:demo  # GPU, about 20 s
    docker run --rm --init --network none --gpus all -v "$PWD/out:/out" osrr/vision4robotics__anytsr:demo python docker/evaluate.py --out /out
