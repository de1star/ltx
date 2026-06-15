#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-ltx2-inference}"

if ! sudo docker ps -a --format '{{.Names}}' | grep -Fxq "${CONTAINER_NAME}"; then
    echo "Container ${CONTAINER_NAME} does not exist."
    exit 0
fi

sudo docker rm -f "${CONTAINER_NAME}"

echo "Removed container ${CONTAINER_NAME}"
