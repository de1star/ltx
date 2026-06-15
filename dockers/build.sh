#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DOCKER_BUILDKIT=1 docker build \
    -t ltx2-inference:latest \
    -t ltx2-inference:v0.2 \
    -f "${SCRIPT_DIR}/Dockerfile" \
    "${REPO_ROOT}"
