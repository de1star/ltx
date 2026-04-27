#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"

export OMP_NUM_THREADS=16
export PYTHONPATH="${REPO_ROOT}/packages/ltx-core/src:${REPO_ROOT}/packages/ltx-pipelines/src:${PYTHONPATH}"
export LTX_REPO_ROOT="${REPO_ROOT}"

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# Diagnostic switches, all optional:
#   LTX_VAE_BENCH_SPATIAL_TILING=0 disables spatial tiling.
#   LTX_VAE_BENCH_SPATIAL_TILE_SIZE=1024 changes the spatial tile size.
#   LTX_VAE_BENCH_SPATIAL_TILE_OVERLAP=64 changes the spatial tile overlap.
#   LTX_VAE_BENCH_SKIP_FINAL_GATHER=1 times untiled local forward without final all_gather.
#   LTX_VAE_DOMAIN_PARALLEL_TRACE_TILES=1 prints each forward's domain-parallel decision on rank 0.

torchrun \
    --nproc_per_node=8 \
    --master_addr=127.0.0.1 \
    --master_port=12357 \
    -m ltx_core.tests.test_video_decoder_domain_parallel
