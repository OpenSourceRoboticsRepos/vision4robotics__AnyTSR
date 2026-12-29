# AnyTSR (IROS 2025): any-scale thermal super-resolution, inference with the released weights.
# Upstream has no licence file: build locally, do not publish the image.
#
#   docker build -t osrr/vision4robotics__anytsr:demo .
#   docker run --rm --init --network none -v "$PWD/out:/out" osrr/vision4robotics__anytsr:demo            # CPU
#   docker run --rm --init --network none --gpus all -v "$PWD/out:/out" osrr/vision4robotics__anytsr:demo # GPU
#
# mamba-ssm 1.0.1 compiles its kernel for sm_70 and newer only; sm_61 (Pascal) is added here.
FROM nvidia/cuda:11.7.1-devel-ubuntu22.04 AS builder
RUN apt-get update && apt-get install -y --no-install-recommends python3-pip python3-dev python3-venv ninja-build \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /venv \
    && /venv/bin/pip install --no-cache-dir "setuptools==69.5.1" "wheel==0.43.0" "packaging==24.1" "numpy==1.23.5" \
    && /venv/bin/pip install --no-cache-dir torch==1.13.0+cu117 torchvision==0.14.0+cu117 \
       --extra-index-url https://download.pytorch.org/whl/cu117
RUN /venv/bin/pip install --no-cache-dir einops==0.8.0 timm==1.0.11 pillow==11.0.0 opencv-python-headless==4.10.0.84 \
       matplotlib==3.9.2 tensorboardX==2.6.2.2 scipy==1.14.1 lpips==0.1.4 huggingface-hub==0.26.2 safetensors==0.4.5
ENV CAUSAL_CONV1D_FORCE_BUILD=TRUE MAMBA_FORCE_BUILD=TRUE MAX_JOBS=2 CUDA_HOME=/usr/local/cuda
# The PyPI source packages of both lack the C++/CUDA files, so the tagged GitHub archives are used.
ADD https://github.com/Dao-AILab/causal-conv1d/archive/refs/tags/v1.0.0.tar.gz /src/conv.tar.gz
ADD https://github.com/state-spaces/mamba/archive/refs/tags/v1.0.1.tar.gz /src/mamba.tar.gz
RUN cd /src && for f in *.tar.gz; do tar xzf "$f"; done \
    && sed -i 's/arch=compute_70,code=sm_70/arch=compute_61,code=sm_61/' ./*/setup.py \
    && /venv/bin/pip install --no-deps --no-build-isolation ./causal-conv1d-1.0.0 ./mamba-1.0.1 \
    && : > "$(ls -d /venv/lib/python3.10/site-packages/mamba_ssm)/__init__.py"
RUN TORCH_HOME=/venv/torch_home /venv/bin/python -c "import lpips; lpips.LPIPS(net='alex')" && chmod -R a+rX /venv/torch_home

FROM ubuntu:22.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /venv /venv
COPY . /opt/AnyTSR
ENV PATH=/venv/bin:$PATH TORCH_HOME=/venv/torch_home PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    MPLCONFIGDIR=/tmp/mpl DEMO_OUT=/out
RUN mkdir -p /out && chmod 777 /out
WORKDIR /opt/AnyTSR
USER 1001
CMD ["python", "docker/run_demo.py"]
