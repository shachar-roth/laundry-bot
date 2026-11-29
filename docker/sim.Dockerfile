# syntax=docker/dockerfile:1
# Image for laundry-bot GPU runs on Runpod (or any NVIDIA machine).
# It holds software only - no code, no secrets. Each run downloads the code
# from GitHub at the exact commit the launcher asks for (see bootstrap.sh).
#
# Built for fast rebuilds:
#   * plain Ubuntu base: Warp ships the CUDA pieces it needs, and the GPU
#     driver itself is mounted in by the NVIDIA container runtime at start
#   * layers ordered by how often they change: system libs -> stable Python
#     packages (requirements.txt) -> fast-moving GPU packages
#     (requirements-cloud.txt), so a Newton/Warp bump only rebuilds the last one
#   * `uv` instead of pip (several times faster installs)
ARG BASE=ubuntu:24.04
FROM ${BASE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    UV_LINK_MODE=copy

# System libraries: Python, git, and OpenGL/EGL for rendering camera images.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv git ca-certificates curl \
        libegl1 libgl1 libgles2 libglvnd0 libosmesa6 \
    && rm -rf /var/lib/apt/lists/*

# Let the GL loader find NVIDIA's EGL driver (mounted in at start) for GPU rendering.
RUN mkdir -p /usr/share/glvnd/egl_vendor.d && \
    printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}\n' \
        > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir -q uv==0.8.4

# `extra_ca` is only used for local test builds behind a TLS-inspecting proxy;
# a build secret is never stored in the image, and GitHub's builds don't set it.
COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -s /run/secrets/extra_ca ]; then export SSL_CERT_FILE=/run/secrets/extra_ca UV_NATIVE_TLS=1; fi; \
    uv pip install --no-cache -r /tmp/requirements.txt

COPY requirements-cloud.txt /tmp/requirements-cloud.txt
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -s /run/secrets/extra_ca ]; then export SSL_CERT_FILE=/run/secrets/extra_ca UV_NATIVE_TLS=1; fi; \
    uv pip install --no-cache -r /tmp/requirements-cloud.txt

# Pre-compile Newton's GPU code for the GPU generations in the launcher's lists
# (86 = RTX 30 / A-series, 89 = RTX 40 / Ada / L40S, 120 = RTX 50), so machines
# skip ~70 s of compiling. No GPU needed: Warp compiles for a named generation.
# Machines still compile the few kernels Newton generates from scene data (~5 s).
ENV WARP_CACHE_PATH=/opt/warp-cache
COPY docker/warp_modules.txt scripts/cloud/newton_cloth_bench.py scripts/cloud/warp_precompile.py /opt/laundry/precompile/
RUN CUDA_VISIBLE_DEVICES="" python3 /opt/laundry/precompile/warp_precompile.py \
        --arch 86 89 120 --modules-from /opt/laundry/precompile/warp_modules.txt \
    && du -sh /opt/warp-cache

COPY docker/bootstrap.sh /opt/laundry/bootstrap.sh
WORKDIR /workspace
CMD ["bash", "/opt/laundry/bootstrap.sh"]
