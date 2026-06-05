#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}" && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

export PYTHONPATH="${REPO_ROOT}/packages/ltx-core/src:${REPO_ROOT}/packages/ltx-pipelines/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=1

PIPELINE="one_stage" # one_stage, two_stages, two_stages_hq
OUTPUT_DIR="${REPO_ROOT}/outputs"
mkdir -p "${OUTPUT_DIR}"
OUTPUT_PATH="${OUTPUT_DIR}/output_fp8_${TIMESTAMP}.mp4"
PROMPT="An artist sits in a room, gazing out the window while painting."
FP8_CHECKPOINT="${FP8_CHECKPOINT:-${REPO_ROOT}/ltx_deps/ltx_fp8_models/ltx-2.3-22b-dev-fp8.safetensors}"
GEMMA_ROOT="${GEMMA_ROOT:-/mnt/data04/144632/infer_admin@videorebirth.com/model_serving_ckpts/ltx_deps/gemma-3-12b-it-qat-q4_0-unquantized}"
DISTILLED_LORA="/mnt/data04/144632/infer_admin@videorebirth.com/model_serving_ckpts/ltx_deps/ltx_models/ltx-2.3-22b-distilled-lora-384.safetensors"
SPATIAL_UPSAMPLER_PATH="/mnt/data04/144632/infer_admin@videorebirth.com/model_serving_ckpts/ltx_deps/ltx_models/ltx-2.3-spatial-upscaler-x2-1.1.safetensors"
QUANTIZATION_POLICY="${QUANTIZATION_POLICY:-fp8-scaled-mm}"
RUNS=1
EXTRA_ARGS=()

usage() {
    echo "Usage: $0 [--pipeline one_stage|two_stages|two_stages_hq] [--runs N] [extra pipeline args...]"
    echo "Environment overrides:"
    echo "  FP8_CHECKPOINT=/path/to/ltx-2.3-22b-dev-fp8.safetensors"
    echo "  GEMMA_ROOT=/path/to/gemma-root"
    echo "  QUANTIZATION_POLICY=fp8-scaled-mm|fp8-cast"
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

if [[ ! -f "${FP8_CHECKPOINT}" ]]; then
    echo "Error: FP8 checkpoint not found: ${FP8_CHECKPOINT}" >&2
    echo "Run from ${REPO_ROOT}: bash ltx_model_download.sh" >&2
    exit 1
fi

COMMON_ARGS=(
    --checkpoint-path "${FP8_CHECKPOINT}"
    --gemma-root "${GEMMA_ROOT}"
    --prompt "${PROMPT}"
    --output-path "${OUTPUT_PATH}"
    --quantization "${QUANTIZATION_POLICY}"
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

echo "Running ${PIPELINE} FP8 pipeline in ${REPO_ROOT}"
echo "Using FP8 checkpoint: ${FP8_CHECKPOINT}"
echo "Using quantization policy: ${QUANTIZATION_POLICY}"
echo "Running ${RUNS} in-process run(s)"

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m "${MODULE}" "${PIPELINE_ARGS[@]}" --runs "${RUNS}" "${EXTRA_ARGS[@]}"

echo "Saving output to ${OUTPUT_PATH}"
