#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}" && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

export PYTHONPATH="${REPO_ROOT}/packages/ltx-core/src:${REPO_ROOT}/packages/ltx-pipelines/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0

PIPELINE="one_stage" # one_stage, two_stages, two_stages_hq
OUTPUT_DIR="${REPO_ROOT}/outputs"
mkdir -p "${OUTPUT_DIR}"
OUTPUT_PATH="${OUTPUT_DIR}/output_${TIMESTAMP}.mp4"
PROMPT="An artist sits in a room, gazing out the window while painting."
DISTILLED_LORA="/mnt/data04/144632/infer_admin@videorebirth.com/model_serving_ckpts/ltx_deps/ltx_models/ltx-2.3-22b-distilled-lora-384.safetensors"
SPATIAL_UPSAMPLER_PATH="/mnt/data04/144632/infer_admin@videorebirth.com/model_serving_ckpts/ltx_deps/ltx_models/ltx-2.3-spatial-upscaler-x2-1.1.safetensors"
RUNS=1
EXTRA_ARGS=()

usage() {
    echo "Usage: $0 [--pipeline one_stage|two_stages|two_stages_hq] [--runs N] [extra pipeline args...]"
}

parse_positive_int() {
    local value="$1"
    local name="$2"
    if [[ ! "${value}" =~ ^[1-9][0-9]*$ ]]; then
        echo "Error: ${name} must be a positive integer, got '${value}'" >&2
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --pipeline)
            if [[ $# -lt 2 ]]; then
                echo "Error: --pipeline requires one of: one_stage, two_stages, two_stages_hq" >&2
                usage >&2
                exit 1
            fi
            PIPELINE="$2"
            shift 2
            ;;
        --pipeline=*)
            PIPELINE="${1#*=}"
            shift
            ;;
        --runs)
            if [[ $# -lt 2 ]]; then
                echo "Error: --runs requires a positive integer" >&2
                usage >&2
                exit 1
            fi
            parse_positive_int "$2" "--runs"
            RUNS="$2"
            shift 2
            ;;
        --runs=*)
            RUNS="${1#*=}"
            parse_positive_int "${RUNS}" "--runs"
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

COMMON_ARGS=(
    --checkpoint-path /mnt/data04/144632/infer_admin@videorebirth.com/model_serving_ckpts/ltx_deps/ltx_models/ltx-2.3-22b-dev.safetensors
    --gemma-root /mnt/data04/144632/infer_admin@videorebirth.com/model_serving_ckpts/ltx_deps/gemma-3-12b-it-qat-q4_0-unquantized
    --prompt "${PROMPT}"
    --output-path "${OUTPUT_PATH}"
    --profile-timing
)

case "${PIPELINE}" in
    one_stage)
        MODULE="ltx_pipelines.ti2vid_one_stage"
        PIPELINE_ARGS=("${COMMON_ARGS[@]}")
        ;;
    two_stages)
        MODULE="ltx_pipelines.ti2vid_two_stages"
        PIPELINE_ARGS=(
            "${COMMON_ARGS[@]}"
            --distilled-lora "${DISTILLED_LORA}" 0.8
            --spatial-upsampler-path "${SPATIAL_UPSAMPLER_PATH}"
        )
        ;;
    two_stages_hq)
        MODULE="ltx_pipelines.ti2vid_two_stages_hq"
        PIPELINE_ARGS=(
            "${COMMON_ARGS[@]}"
            --distilled-lora "${DISTILLED_LORA}" 0.8
            --spatial-upsampler-path "${SPATIAL_UPSAMPLER_PATH}"
        )
        ;;
    *)
        echo "Error: unknown pipeline '${PIPELINE}'" >&2
        usage >&2
        exit 1
        ;;
esac

python -c "import importlib; m = importlib.import_module('${MODULE}'); print(m.__file__)"

echo "Running ${PIPELINE} pipeline in ${REPO_ROOT}"
echo "Running ${RUNS} in-process run(s)"

python -m "${MODULE}" "${PIPELINE_ARGS[@]}" --runs "${RUNS}" "${EXTRA_ARGS[@]}"

echo "Saving output to ${OUTPUT_PATH}"