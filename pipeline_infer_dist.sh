#!/usr/bin/env bash
set -euo pipefail

# File: distributed launcher for the one-stage LTX inference pipeline.
# Inputs: optional --nproc-per-node plus any extra pipeline CLI arguments.
# Outputs: starts torchrun and writes the generated media to OUTPUT_PATH on rank 0.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}" && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

export PYTHONPATH=/nfs/xinchi/LTX-2/packages/ltx-core/src:/nfs/xinchi/LTX-2/packages/ltx-pipelines/src:${PYTHONPATH:-}
export LTX_SEQUENCE_PARALLEL="${LTX_SEQUENCE_PARALLEL:-1}"

PYTHON_BIN="${PYTHON:-python3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MODULE="ltx_pipelines.ti2vid_one_stage_dist"
OUTPUT_PATH="outputs/output_dist_${TIMESTAMP}.mp4"
PROMPT="An artist sits in a room, gazing out the window while painting."
EXTRA_ARGS=()

# Function: print the command-line usage for this distributed launcher.
# Inputs: none; the accepted flags are described in the printed text.
# Outputs: writes usage text to stdout and returns success to the caller.
usage() {
    echo "Usage: $0 [--nproc-per-node N] [extra pipeline args...]"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --nproc-per-node)
            if [[ $# -lt 2 ]]; then
                echo "Error: --nproc-per-node requires a value" >&2
                usage >&2
                exit 1
            fi
            NPROC_PER_NODE="$2"
            shift 2
            ;;
        --nproc-per-node=*)
            NPROC_PER_NODE="${1#*=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

PIPELINE_ARGS=(
    --checkpoint-path /nfs/xinchi/LTX-2/ltx_deps/ltx_models/ltx-2.3-22b-dev.safetensors
    --gemma-root /nfs/xinchi/LTX-2/ltx_deps/gemma
    --prompt "${PROMPT}"
    --output-path "${OUTPUT_PATH}"
)

"${PYTHON_BIN}" -c "import importlib; m = importlib.import_module('${MODULE}'); print(m.__file__)"

echo "Running distributed one_stage pipeline in ${REPO_ROOT}"

torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" \
    -m "${MODULE}" \
    "${PIPELINE_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"

echo "Saving output to ${OUTPUT_PATH}"