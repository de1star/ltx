# syntax=docker/dockerfile:1.7
FROM nvidia/cuda:12.9.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_LINK_MODE=copy \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HOME=/workspace/.cache/huggingface \
    XDG_CACHE_HOME=/workspace/.cache

WORKDIR /workspace

# Native packages cover Python, build tooling, ffmpeg/PyAV, and common
# runtime libraries used by the LTX-2 inference stack.
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    build-essential \
    ca-certificates \
    curl \
    ffmpeg \
    git \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    pkg-config \
    python-is-python3 \
    python3 \
    python3-dev \
    python3-pip \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

COPY . /workspace

# Sync the uv workspace from the repository root so the editable packages used
# for inference (notably ltx-core and ltx-pipelines) are available inside the
# image without pulling in repo-level dev tooling.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev && \
    uv pip install --python /workspace/.venv/bin/python pip && \
    uv pip install --python /workspace/.venv/bin/python -r /workspace/dockers/req.txt

ENV VIRTUAL_ENV=/workspace/.venv
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

RUN mkdir -p /models /outputs "${HF_HOME}"

# Runtime contract:
# - mount model assets under /models
# - mount outputs under /outputs
# - invoke your own service layer on top of this image, or call the existing
#   CLI directly, for example: python -m ltx_pipelines.distilled --help
# Hopper follow-up:
# - keep the default image on the stable path first
# - add the fp8-trtllm extra in a derived image once TensorRT-LLM is validated
VOLUME ["/models", "/outputs"]

CMD ["bash"]
