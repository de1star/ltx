#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

IMAGE_NAME="${IMAGE_NAME:-ltx2-inference:v0.1}"
CONTAINER_NAME="${CONTAINER_NAME:-ltx2-inference}"
MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/ltx_models}"
OUTPUTS_DIR="${OUTPUTS_DIR:-${REPO_ROOT}/outputs}"

mkdir -p "${MODELS_DIR}" "${OUTPUTS_DIR}"

if sudo docker ps -a --format '{{.Names}}' | grep -Fxq "${CONTAINER_NAME}"; then
    echo "Container ${CONTAINER_NAME} already exists. Remove it first or set CONTAINER_NAME."
    exit 1
fi

sudo docker run -d \
    --name "${CONTAINER_NAME}" \
    --gpus all \
    --shm-size=16g \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -p 8081:8081 \
    -p 8083:8083 \
    -p 8085:8085 \
    -p 8087:8087 \
    -e PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}" \
    -e HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}" \
    -e NVIDIA_VISIBLE_DEVICES=all \
    -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    -v "/home:/home" \
    -v "/nfs:/nfs" \
    -v "${MODELS_DIR}:/ltx_models" \
    -v "${OUTPUTS_DIR}:/outputs" \
    -w "${REPO_ROOT}" \
    "${IMAGE_NAME}" \
    tail -f /dev/null

echo "Started container ${CONTAINER_NAME}"
