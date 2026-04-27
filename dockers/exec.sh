#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-ltx2-inference}"

if ! sudo docker ps --format '{{.Names}}' | grep -Fxq "${CONTAINER_NAME}"; then
    echo "Container ${CONTAINER_NAME} is not running."
    exit 1
fi

sudo docker exec -it "${CONTAINER_NAME}" bash
