SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}" && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

export PYTHONPATH=/nfs/xinchi/LTX-2/packages/ltx-core/src:/nfs/xinchi/LTX-2/packages/ltx-pipelines/src:${PYTHONPATH}

python -c "import ltx_pipelines.ti2vid_two_stages as m; print(m.__file__)"

echo "Running pipeline in ${REPO_ROOT}"

# Run a pipeline (example: two-stage text-to-video)
python -m ltx_pipelines.ti2vid_two_stages \
    --checkpoint-path /nfs/xinchi/LTX-2/ltx_deps/ltx_models/ltx-2.3-22b-dev.safetensors \
    --distilled-lora /nfs/xinchi/LTX-2/ltx_deps/ltx_models/ltx-2.3-22b-distilled-lora-384.safetensors 0.8 \
    --spatial-upsampler-path /nfs/xinchi/LTX-2/ltx_deps/ltx_models/ltx-2.3-spatial-upscaler-x2-1.1.safetensors \
    --gemma-root /nfs/xinchi/LTX-2/ltx_deps/gemma \
    --prompt "An artist sits in a room, gazing out the window while painting." \
    --output-path outputs/output_${TIMESTAMP}.mp4