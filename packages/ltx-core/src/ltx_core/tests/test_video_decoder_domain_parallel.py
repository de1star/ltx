from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist

from ltx_core.loader.registry import DummyRegistry
from ltx_core.loader.single_gpu_model_builder import SingleGPUModelBuilder as Builder
from ltx_core.model.video_vae import (
    SpatialTilingConfig,
    TilingConfig,
    VAE_DECODER_COMFY_KEYS_FILTER,
    VideoDecoderConfigurator,
)
from ltx_core.model.video_vae.runtime_domain_parallel import get_runtime_domain_parallel, init_runtime_domain_parallel
from ltx_pipelines.utils.blocks import AudioDecoder as PipelineAudioDecoder
from ltx_pipelines.utils.blocks import VideoDecoder as PipelineVideoDecoder
from ltx_pipelines.utils.helpers import get_device

WARMUP_RUNS = 2
MEASURE_RUNS = 2
TRUE_ENV_VALUES = {"1", "true", "yes", "on"}
FALSE_ENV_VALUES = {"0", "false", "no", "off"}


@dataclass(frozen=True)
class VideoDecodeSummary:
    chunk_count: int
    frame_count: int
    sha256: str


@dataclass(frozen=True)
class VideoDecodeResult:
    summary: VideoDecodeSummary
    chunks: tuple[torch.Tensor, ...] | None = None


def _find_repo_root() -> Path:
    env_root = os.environ.get("LTX_REPO_ROOT")
    if env_root:
        return Path(env_root).resolve()

    current_file = Path(__file__).resolve()
    for parent in current_file.parents:
        if (parent / "ltx_deps" / "ltx_models").exists() and (parent / "packages").exists():
            return parent

    msg = f"Could not locate repo root from {current_file}"
    raise RuntimeError(msg)


def _synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cuda_device_id(device: torch.device) -> int:
    if device.type != "cuda":
        raise ValueError(f"Expected CUDA device, got {device}")
    return torch.cuda.current_device() if device.index is None else int(device.index)


def _barrier(device: torch.device) -> None:
    _synchronize_device(device)
    if dist.is_available() and dist.is_initialized():
        if device.type == "cuda" and dist.get_backend() == "nccl":
            dist.barrier(device_ids=[_cuda_device_id(device)])
        else:
            dist.barrier()
        _synchronize_device(device)


def _is_primary_rank() -> bool:
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def _env_bool(name: str, *, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in TRUE_ENV_VALUES:
        return True
    if normalized in FALSE_ENV_VALUES:
        return False
    raise ValueError(f"{name} must be one of {sorted(TRUE_ENV_VALUES | FALSE_ENV_VALUES)}, got {value!r}")


def _env_int(name: str, *, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return int(value)


def _skip_final_gather_benchmark() -> bool:
    return _env_bool("LTX_VAE_BENCH_SKIP_FINAL_GATHER", default=False)


def _build_tiling_config() -> TilingConfig:
    default_config = TilingConfig.default()
    spatial_config = default_config.spatial_config
    temporal_config = default_config.temporal_config

    if not _env_bool("LTX_VAE_BENCH_SPATIAL_TILING", default=True):
        spatial_config = None
    elif spatial_config is not None:
        tile_size = _env_int(
            "LTX_VAE_BENCH_SPATIAL_TILE_SIZE",
            default=spatial_config.tile_size_in_pixels,
        )
        overlap = _env_int(
            "LTX_VAE_BENCH_SPATIAL_TILE_OVERLAP",
            default=spatial_config.tile_overlap_in_pixels,
        )
        spatial_config = SpatialTilingConfig(
            tile_size_in_pixels=tile_size,
            tile_overlap_in_pixels=overlap,
        )

    return TilingConfig(spatial_config=spatial_config, temporal_config=temporal_config)


def _describe_tiling_config(tiling_config: TilingConfig | None) -> str:
    if tiling_config is None:
        return "tiling=off"

    if tiling_config.spatial_config is None:
        spatial_desc = "spatial=off"
    else:
        spatial_desc = (
            f"spatial={tiling_config.spatial_config.tile_size_in_pixels}px/"
            f"overlap{tiling_config.spatial_config.tile_overlap_in_pixels}px"
        )

    if tiling_config.temporal_config is None:
        temporal_desc = "temporal=off"
    else:
        temporal_desc = (
            f"temporal={tiling_config.temporal_config.tile_size_in_frames}f/"
            f"overlap{tiling_config.temporal_config.tile_overlap_in_frames}f"
        )
    return f"{spatial_desc}, {temporal_desc}"


def _consume_video_chunks(video_chunks: Iterator[torch.Tensor]) -> tuple[int, int]:
    chunk_count = 0
    frame_count = 0
    for chunk in video_chunks:
        chunk_count += 1
        frame_count += int(chunk.shape[0])
    return chunk_count, frame_count


def _summarize_video_chunks(video_chunks: Iterator[torch.Tensor]) -> VideoDecodeSummary:
    return _collect_video_chunks(video_chunks, keep_chunks=False).summary


def _collect_video_chunks(video_chunks: Iterator[torch.Tensor], *, keep_chunks: bool) -> VideoDecodeResult:
    chunk_count = 0
    frame_count = 0
    digest = hashlib.sha256()
    chunks: list[torch.Tensor] = []
    for chunk in video_chunks:
        chunk_count += 1
        frame_count += int(chunk.shape[0])
        chunk_cpu = chunk.detach().to("cpu").contiguous()
        digest.update(str(tuple(chunk_cpu.shape)).encode("ascii"))
        digest.update(chunk_cpu.numpy().tobytes())
        if keep_chunks:
            chunks.append(chunk_cpu)
    summary = VideoDecodeSummary(chunk_count=chunk_count, frame_count=frame_count, sha256=digest.hexdigest())
    return VideoDecodeResult(summary=summary, chunks=tuple(chunks) if keep_chunks else None)


def _print_video_result_diff(
    multi_card_result: VideoDecodeResult,
    single_card_result: VideoDecodeResult,
) -> None:
    multi_chunks = multi_card_result.chunks
    single_chunks = single_card_result.chunks
    if multi_chunks is None or single_chunks is None:
        raise RuntimeError("Both video results must keep chunks to print tensor diffs.")
    if len(multi_chunks) != len(single_chunks):
        print(f"Video chunk count differs: multi={len(multi_chunks)}, single={len(single_chunks)}")

    print(f"Multi-card summary:  {multi_card_result.summary}")
    print(f"Single-card summary: {single_card_result.summary}")

    total_elements = 0
    total_nonzero = 0
    max_abs_diff = 0
    total_abs_sum = 0
    compared_chunks = min(len(multi_chunks), len(single_chunks))

    for chunk_idx in range(compared_chunks):
        multi = multi_chunks[chunk_idx]
        single = single_chunks[chunk_idx]
        if multi.shape != single.shape:
            print(f"chunk{chunk_idx} shape differs: multi={tuple(multi.shape)}, single={tuple(single.shape)}")
            continue

        diff = multi.to(torch.int16) - single.to(torch.int16)
        abs_diff = diff.abs()
        nonzero = int(torch.count_nonzero(diff).item())
        total_elements += diff.numel()
        total_nonzero += nonzero
        chunk_abs_sum = int(abs_diff.sum().item())
        total_abs_sum += chunk_abs_sum
        chunk_max_abs = int(abs_diff.max().item()) if diff.numel() > 0 else 0
        max_abs_diff = max(max_abs_diff, chunk_max_abs)
        print(
            f"chunk{chunk_idx}: shape={tuple(diff.shape)}, nonzero={nonzero}/{diff.numel()}, "
            f"max_abs={chunk_max_abs}, mean_abs={abs_diff.float().mean().item():.6f}, "
            f"abs_sum={chunk_abs_sum}"
        )
        print(f"chunk{chunk_idx} diff tensor:")
        print(diff)

    ratio = (float(total_nonzero) / float(total_elements)) if total_elements else 0.0
    print(
        f"Video tensor diff summary: compared_chunks={compared_chunks}, "
        f"nonzero={total_nonzero}/{total_elements} ({ratio:.8%}), max_abs={max_abs_diff}, "
        f"abs_sum={total_abs_sum}"
    )


def _report_elapsed(label: str, elapsed: float, *, extra: str | None = None) -> None:
    suffix = f" ({extra})" if extra else ""
    if dist.is_available() and dist.is_initialized():
        timings = [0.0] * dist.get_world_size()
        dist.all_gather_object(timings, elapsed)
        if dist.get_rank() == 0:
            per_rank = ", ".join(f"rank{idx}={value:.3f}s" for idx, value in enumerate(timings))
            print(f"{label}: max={max(timings):.3f}s, min={min(timings):.3f}s [{per_rank}]{suffix}")
        return
    print(f"{label}: {elapsed:.3f}s{suffix}")


def _report_elapsed_runs(label: str, elapsed_runs: list[float], *, extra: str | None = None) -> None:
    if not elapsed_runs:
        raise ValueError("elapsed_runs must not be empty")

    suffix = f" ({extra})" if extra else ""
    local_avg = sum(elapsed_runs) / len(elapsed_runs)
    local_min = min(elapsed_runs)
    local_max = max(elapsed_runs)
    if dist.is_available() and dist.is_initialized():
        timings_by_rank: list[list[float] | None] = [None] * dist.get_world_size()
        dist.all_gather_object(timings_by_rank, elapsed_runs)
        if dist.get_rank() == 0:
            avg_parts: list[str] = []
            avg_values: list[float] = []
            for rank, rank_timings in enumerate(timings_by_rank):
                if rank_timings is None or not rank_timings:
                    raise RuntimeError(f"Missing timing data for rank {rank}")
                rank_avg = sum(rank_timings) / len(rank_timings)
                rank_min = min(rank_timings)
                rank_max = max(rank_timings)
                avg_values.append(rank_avg)
                avg_parts.append(f"rank{rank}=avg{rank_avg:.3f}s[min{rank_min:.3f},max{rank_max:.3f}]")
            joined = ", ".join(avg_parts)
            print(f"{label}: avg_max={max(avg_values):.3f}s, avg_min={min(avg_values):.3f}s [{joined}]{suffix}")
        return

    print(f"{label}: avg={local_avg:.3f}s, min={local_min:.3f}s, max={local_max:.3f}s{suffix}")


def _run_single_card(
    checkpoint_path: Path,
    dtype: torch.dtype,
    device: torch.device,
    video_latent: torch.Tensor,
    audio_latent: torch.Tensor,
    tiling_config: TilingConfig,
    keep_validation_chunks: bool = False,
) -> VideoDecodeResult:
    video_decoder = PipelineVideoDecoder(str(checkpoint_path), dtype, device, registry=None)
    audio_decoder = PipelineAudioDecoder(str(checkpoint_path), dtype, device, registry=None)
    video_chunk_count: int | None = None
    video_frame_count: int | None = None
    audio_sample_count: int | None = None
    audio_sampling_rate: int | None = None

    def run_once(*, measure: bool) -> tuple[float | None, float | None]:
        nonlocal video_chunk_count, video_frame_count, audio_sample_count, audio_sampling_rate

        video_generator = torch.Generator(device=device).manual_seed(42)
        decoded_video = video_decoder(video_latent, tiling_config, video_generator)

        _synchronize_device(device)
        audio_decode_start = time.perf_counter() if measure else None
        decoded_audio = audio_decoder(audio_latent)
        _synchronize_device(device)
        audio_decode_elapsed = None if audio_decode_start is None else time.perf_counter() - audio_decode_start

        run_audio_sample_count = int(decoded_audio.waveform.shape[-1])
        run_audio_sampling_rate = int(decoded_audio.sampling_rate)
        if audio_sample_count is None:
            audio_sample_count = run_audio_sample_count
            audio_sampling_rate = run_audio_sampling_rate
        elif (run_audio_sample_count, run_audio_sampling_rate) != (audio_sample_count, audio_sampling_rate):
            raise RuntimeError(
                "Inconsistent audio decode output across benchmark runs: "
                f"expected {(audio_sample_count, audio_sampling_rate)}, "
                f"got {(run_audio_sample_count, run_audio_sampling_rate)}"
            )

        _synchronize_device(device)
        video_consume_start = time.perf_counter() if measure else None
        run_video_chunk_count, run_video_frame_count = _consume_video_chunks(decoded_video)
        _synchronize_device(device)
        video_consume_elapsed = None if video_consume_start is None else time.perf_counter() - video_consume_start

        if video_chunk_count is None:
            video_chunk_count = run_video_chunk_count
            video_frame_count = run_video_frame_count
        elif (run_video_chunk_count, run_video_frame_count) != (video_chunk_count, video_frame_count):
            raise RuntimeError(
                "Inconsistent single-card video decode output across benchmark runs: "
                f"expected {(video_chunk_count, video_frame_count)}, got {(run_video_chunk_count, run_video_frame_count)}"
            )

        return audio_decode_elapsed, video_consume_elapsed

    for _ in range(WARMUP_RUNS):
        run_once(measure=False)

    audio_elapsed_runs: list[float] = []
    video_elapsed_runs: list[float] = []
    for _ in range(MEASURE_RUNS):
        audio_decode_elapsed, video_consume_elapsed = run_once(measure=True)
        assert audio_decode_elapsed is not None
        assert video_consume_elapsed is not None
        audio_elapsed_runs.append(audio_decode_elapsed)
        video_elapsed_runs.append(video_consume_elapsed)

    decode_desc = f"{WARMUP_RUNS} warmup + {MEASURE_RUNS} measured"
    audio_desc = f"{decode_desc}, {audio_sample_count} samples @ {audio_sampling_rate} Hz"
    video_desc = f"{decode_desc}, {video_chunk_count} chunks, {video_frame_count} frames"
    _report_elapsed_runs("Single-card audio decoder elapsed", audio_elapsed_runs, extra=audio_desc)
    _report_elapsed_runs("Single-card video decoder consume elapsed", video_elapsed_runs, extra=video_desc)

    validation_generator = torch.Generator(device=device).manual_seed(42)
    validation_video = video_decoder(video_latent, tiling_config, validation_generator)
    validation_result = _collect_video_chunks(validation_video, keep_chunks=keep_validation_chunks)
    return validation_result


def _run_multi_card(
    checkpoint_path: Path,
    dtype: torch.dtype,
    device: torch.device,
    video_latent: torch.Tensor,
    tiling_config: TilingConfig,
    keep_validation_chunks: bool = False,
) -> VideoDecodeResult:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        print("Skipping domain-parallel video decoder benchmark: WORLD_SIZE <= 1")
        raise RuntimeError("_run_multi_card called with WORLD_SIZE <= 1")

    rank = int(os.environ.get("RANK", "0"))
    initialized_here = False
    try:
        init_start = time.perf_counter()
        if not dist.is_initialized():
            backend = "nccl" if device.type == "cuda" else "gloo"
            init_kwargs = {
                "backend": backend,
                "init_method": "env://",
                "rank": rank,
                "world_size": world_size,
            }
            if device.type == "cuda" and backend == "nccl":
                init_kwargs["device_id"] = _cuda_device_id(device)
            dist.init_process_group(**init_kwargs)
            initialized_here = True
        init_runtime_domain_parallel()

        parallel_video_decoder = Builder(
            model_path=str(checkpoint_path),
            model_class_configurator=VideoDecoderConfigurator,
            model_sd_ops=VAE_DECODER_COMFY_KEYS_FILTER,
            registry=DummyRegistry(),
        ).build(device=device, dtype=dtype)
        parallel_video_decoder = parallel_video_decoder.to(device).eval()
        parallel_video_decoder.configure_domain_parallel(enabled=True, min_hw=1)

        runtime_domain_parallel = get_runtime_domain_parallel()
        grid_desc = None
        if runtime_domain_parallel is not None:
            grid_desc = f"grid={runtime_domain_parallel.p_h}x{runtime_domain_parallel.p_w}"
        _barrier(device)
        init_elapsed = time.perf_counter() - init_start
        _report_elapsed("Domain-parallel video decoder init elapsed", init_elapsed, extra=grid_desc)

        if _skip_final_gather_benchmark():
            local_output_shape: tuple[int, ...] | None = None

            def run_local_forward_once(*, measure: bool) -> float | None:
                nonlocal local_output_shape
                decode_generator = torch.Generator(device=device).manual_seed(42)
                _barrier(device)
                start = time.perf_counter() if measure else None
                decoded = parallel_video_decoder(video_latent, generator=decode_generator)
                _barrier(device)
                shape = tuple(int(dim) for dim in decoded.shape)
                if local_output_shape is None:
                    local_output_shape = shape
                elif shape != local_output_shape:
                    raise RuntimeError(
                        "Inconsistent local forward output shape across benchmark runs: "
                        f"expected {local_output_shape}, got {shape}"
                    )
                return None if start is None else time.perf_counter() - start

            for _ in range(WARMUP_RUNS):
                run_local_forward_once(measure=False)

            elapsed_runs: list[float] = []
            for _ in range(MEASURE_RUNS):
                elapsed = run_local_forward_once(measure=True)
                assert elapsed is not None
                elapsed_runs.append(elapsed)

            shapes_by_rank: list[tuple[int, ...] | None] = [None] * world_size
            dist.all_gather_object(shapes_by_rank, local_output_shape)
            if rank == 0:
                shape_desc = ", ".join(f"rank{idx}={shape}" for idx, shape in enumerate(shapes_by_rank))
                print(f"Domain-parallel local forward output shapes: {shape_desc}")

            decode_desc = f"{WARMUP_RUNS} warmup + {MEASURE_RUNS} measured"
            output_desc = f"skip_final_gather=1, untiled local forward, local_shape={local_output_shape}"
            extra = ", ".join(part for part in (grid_desc, decode_desc, output_desc) if part)
            _report_elapsed_runs("Domain-parallel video decoder local forward elapsed", elapsed_runs, extra=extra)
            if _is_primary_rank():
                print("Skipping validation and single-card diff: final all_gather is disabled for local compute timing.")
            return VideoDecodeResult(
                summary=VideoDecodeSummary(
                    chunk_count=1,
                    frame_count=0 if local_output_shape is None else int(local_output_shape[2]),
                    sha256="skip-final-gather-local-forward",
                ),
                chunks=None,
            )

        video_chunk_count: int | None = None
        video_frame_count: int | None = None

        for _ in range(WARMUP_RUNS):
            decode_generator = torch.Generator(device=device).manual_seed(42)
            decoded_video = parallel_video_decoder.decode_video(video_latent, tiling_config, generator=decode_generator)
            _barrier(device)
            warmup_chunk_count, warmup_frame_count = _consume_video_chunks(decoded_video)
            _barrier(device)
            if video_chunk_count is None:
                video_chunk_count = warmup_chunk_count
                video_frame_count = warmup_frame_count

        elapsed_runs: list[float] = []
        for _ in range(MEASURE_RUNS):
            decode_generator = torch.Generator(device=device).manual_seed(42)
            decoded_video = parallel_video_decoder.decode_video(video_latent, tiling_config, generator=decode_generator)
            _barrier(device)
            video_consume_start = time.perf_counter()
            run_chunk_count, run_frame_count = _consume_video_chunks(decoded_video)
            _barrier(device)
            elapsed_runs.append(time.perf_counter() - video_consume_start)

            if video_chunk_count is None:
                video_chunk_count = run_chunk_count
                video_frame_count = run_frame_count
            elif (run_chunk_count, run_frame_count) != (video_chunk_count, video_frame_count):
                raise RuntimeError(
                    "Inconsistent decode output across benchmark runs: "
                    f"expected {(video_chunk_count, video_frame_count)}, got {(run_chunk_count, run_frame_count)}"
                )

        decode_desc = f"{WARMUP_RUNS} warmup + {MEASURE_RUNS} measured"
        output_desc = f"{video_chunk_count} chunks, {video_frame_count} frames per rank"
        extra = ", ".join(part for part in (grid_desc, decode_desc, output_desc) if part)
        _report_elapsed_runs("Domain-parallel video decoder consume elapsed", elapsed_runs, extra=extra)

        validation_generator = torch.Generator(device=device).manual_seed(42)
        validation_video = parallel_video_decoder.decode_video(video_latent, tiling_config, generator=validation_generator)
        _barrier(device)
        validation_result = _collect_video_chunks(
            validation_video,
            keep_chunks=keep_validation_chunks and _is_primary_rank(),
        )
        _barrier(device)

        if _is_primary_rank():
            print("Domain-parallel audio decoder skipped: no audio VAE parallel path exists in the repository.")
        return validation_result
    finally:
        if dist.is_available() and dist.is_initialized():
            _barrier(device)
            if initialized_here:
                dist.destroy_process_group()

@torch.inference_mode()
def main() -> None:
    repo_root = _find_repo_root()
    checkpoint_path = repo_root / "ltx_deps" / "ltx_models" / "ltx-2.3-22b-dev.safetensors"

    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)

    dtype = torch.bfloat16
    device = get_device()
    tiling_config = _build_tiling_config()
    latent_generator = torch.Generator(device=device).manual_seed(1234)
    video_latent = torch.randn(1, 128, 16, 32, 48, generator=latent_generator, dtype=dtype, device=device)
    audio_latent = torch.randn(1, 8, 126, 16, generator=latent_generator, dtype=dtype, device=device)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    global_rank = int(os.environ.get("RANK", "0"))
    if global_rank == 0:
        print(f"Video decoder benchmark tiling config: {_describe_tiling_config(tiling_config)}")
        print(
            "Video decoder benchmark switches: "
            f"skip_final_gather={_skip_final_gather_benchmark()}, "
            f"trace_tiles={_env_bool('LTX_VAE_DOMAIN_PARALLEL_TRACE_TILES', default=False)}"
        )
    if world_size > 1:
        multi_card_result = _run_multi_card(
            checkpoint_path,
            dtype,
            device,
            video_latent,
            tiling_config,
            keep_validation_chunks=not _skip_final_gather_benchmark(),
        )
        if global_rank == 0:
            if _skip_final_gather_benchmark():
                return
            if device.type == "cuda":
                _synchronize_device(device)
                torch.cuda.empty_cache()
            single_card_result = _run_single_card(
                checkpoint_path,
                dtype,
                device,
                video_latent,
                audio_latent,
                tiling_config,
                keep_validation_chunks=True,
            )
            # import pdb; pdb.set_trace()
            # _print_video_result_diff(multi_card_result, single_card_result)
        return

    _run_single_card(checkpoint_path, dtype, device, video_latent, audio_latent, tiling_config)

if __name__ == "__main__":
    main()
