from __future__ import annotations

import os
from typing import Optional

import torch.distributed as dist

from ltx_core.model.video_vae.spatial_domain_parallel import SpatialDomainParallel

runtime_domain_parallel = None
runtime_domain_parallel_global_h = None
runtime_domain_parallel_global_w = None
runtime_domain_parallel_h_splits = None
runtime_domain_parallel_w_splits = None


def _parse_grid_env() -> Optional[tuple[int, int]]:
    grid_env = os.environ.get("LTX_VAE_DOMAIN_PARALLEL_GRID", "").strip()
    if not grid_env:
        grid_env = os.environ.get("VAE_DOMAIN_PARALLEL_GRID", "").strip()
    if not grid_env:
        return None

    if "," in grid_env:
        ph_str, pw_str = grid_env.split(",", maxsplit=1)
    elif "x" in grid_env:
        ph_str, pw_str = grid_env.split("x", maxsplit=1)
    else:
        raise ValueError(
            "LTX_VAE_DOMAIN_PARALLEL_GRID/VAE_DOMAIN_PARALLEL_GRID must look like 'ph,pw' or 'phxpw', "
            f"got {grid_env!r}."
        )
    return int(ph_str), int(pw_str)


def init_runtime_domain_parallel() -> None:
    global runtime_domain_parallel
    if runtime_domain_parallel is not None:
        return
    grid = _parse_grid_env()
    runtime_domain_parallel = SpatialDomainParallel(grid=grid) if grid is not None else SpatialDomainParallel()


def get_runtime_domain_parallel() -> Optional[SpatialDomainParallel]:
    global runtime_domain_parallel
    if runtime_domain_parallel is None and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        init_runtime_domain_parallel()
    return runtime_domain_parallel


def set_runtime_params(
    global_h: int | None,
    global_w: int | None,
    h_splits: list[tuple[int, int]] | None,
    w_splits: list[tuple[int, int]] | None,
) -> None:
    global runtime_domain_parallel_global_h
    global runtime_domain_parallel_global_w
    global runtime_domain_parallel_h_splits
    global runtime_domain_parallel_w_splits
    runtime_domain_parallel_global_h = global_h
    runtime_domain_parallel_global_w = global_w
    runtime_domain_parallel_h_splits = h_splits
    runtime_domain_parallel_w_splits = w_splits


def get_runtime_params() -> tuple[
    int | None,
    int | None,
    list[tuple[int, int]] | None,
    list[tuple[int, int]] | None,
]:
    global runtime_domain_parallel_global_h
    global runtime_domain_parallel_global_w
    global runtime_domain_parallel_h_splits
    global runtime_domain_parallel_w_splits
    return (
        runtime_domain_parallel_global_h,
        runtime_domain_parallel_global_w,
        runtime_domain_parallel_h_splits,
        runtime_domain_parallel_w_splits,
    )
