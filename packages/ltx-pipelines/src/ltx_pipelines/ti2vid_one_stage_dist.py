"""Distributed one-stage text/image-to-video inference entry point.

Sequence parallel execution model:
- Single-process runs keep the normal one-stage behavior. ``torch.distributed``
  is initialized only when ``WORLD_SIZE > 1``.
- Multi-process runs set ``LTX_SEQUENCE_PARALLEL=1`` so transformer helpers
  shard video token sequences at the ``LTXModel`` block-loop boundary. Audio
  tokens stay replicated to avoid all-to-all overhead on the short audio stream.
- Inside each transformer block, activations stay shaped as local token shards.
  AdaLN, residuals, MLPs and output projections operate on those local shards.
- Attention uses a Ulysses-style layout transform only when both Q and K/V are
  sequence-sharded: all-to-all converts local sequence/full heads to full
  sequence/local heads, and a reverse all-to-all restores local sequence/full
  heads after attention.
- ``context_sequence_parallel`` marks whether the K/V ``context`` is also a
  sequence shard. It is True only for video self-attention. It is False for
  text and audio-video cross-attention, because those contexts are replicated in
  full on every rank and can be attended from local query tokens without
  communication.
- After transformer blocks, local token outputs are all-gathered so the
  surrounding denoising loop and rank-0 decoder see the same full-sequence
  tensors as the single-card path.
- Video VAE decode also runs on every rank when distributed is active. The VAE
  decoder's spatial domain-parallel path splits latent H/W across ranks and
  gathers final pixels internally. Rank 0 writes the gathered video; non-primary
  ranks only consume the decode iterator so VAE collectives can complete.
"""

import logging
import os
import time
from collections.abc import Iterator

import torch
import torch.distributed as dist

from ltx_core.components.guiders import (
    MultiModalGuiderFactory,
    MultiModalGuiderParams,
    create_multimodal_guider_factory,
)
from ltx_core.components.noisers import GaussianNoiser
from ltx_core.components.schedulers import LTX2Scheduler
from ltx_core.loader import LoraPathStrengthAndSDOps
from ltx_core.loader.registry import Registry
from ltx_core.model.video_vae import get_video_chunks_number
from ltx_core.model.video_vae.runtime_domain_parallel import init_runtime_domain_parallel
from ltx_core.model.video_vae.tiling import TilingConfig
from ltx_core.quantization import QuantizationPolicy
from ltx_core.types import Audio
from ltx_pipelines.utils import (
    assert_resolution,
    combined_image_conditionings,
    get_device,
)
from ltx_pipelines.utils.args import ImageConditioningInput, default_1_stage_arg_parser, detect_checkpoint_path
from ltx_pipelines.utils.blocks import (
    AudioDecoder,
    DiffusionStage,
    ImageConditioner,
    PromptEncoder,
    VideoDecoder,
    _cleanup_iter,
)
from ltx_pipelines.utils.constants import detect_params
from ltx_pipelines.utils.denoisers import FactoryGuidedDenoiser
from ltx_pipelines.utils.media_io import encode_video
from ltx_pipelines.utils.types import ModalitySpec


def _distributed_world_size() -> int:
    """Read the distributed world size from the launch environment.

    Args:
        None.

    Returns:
        Number of processes requested by ``torchrun``; defaults to ``1`` for
        normal single-process launches.
    """

    return int(os.environ.get("WORLD_SIZE", "1"))


def _distributed_rank() -> int:
    """Read the current distributed rank.

    Args:
        None.

    Returns:
        Rank from the initialized process group when available, otherwise the
        ``RANK`` environment variable with a default of ``0``.
    """

    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", "0"))


def _is_primary_rank() -> bool:
    """Check whether the current process owns user-visible output.

    Args:
        None.

    Returns:
        True for rank 0, otherwise False.
    """

    return _distributed_rank() == 0


def _cuda_device_id(device: torch.device) -> int:
    """Resolve a concrete CUDA device id for distributed barriers.

    Args:
        device: CUDA device used by this process.

    Returns:
        Integer CUDA device id.
    """

    if device.type != "cuda":
        raise ValueError(f"Expected CUDA device, got {device}")
    return torch.cuda.current_device() if device.index is None else int(device.index)


def _barrier(device: torch.device) -> None:
    """Synchronize all distributed ranks when a process group exists.

    Args:
        device: Device used by this process. CUDA/NCCL barriers receive this
            device id explicitly.

    Returns:
        None.
    """

    if not dist.is_available() or not dist.is_initialized():
        return
    if device.type == "cuda" and dist.get_backend() == "nccl":
        dist.barrier(device_ids=[_cuda_device_id(device)])
    else:
        dist.barrier()


def _synchronize_device(device: torch.device) -> None:
    """Synchronize CUDA work queued on this rank.

    Args:
        device: Device used by this process.

    Returns:
        None.
    """

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_distributed_section(label: str, device: torch.device, fn):
    """Measure a section with device synchronization and rank barriers.

    Args:
        label: Human-readable section name printed by rank 0.
        device: Device used by this process.
        fn: Callable section to execute on every rank.

    Returns:
        Return value from ``fn``.
    """

    _barrier(device)
    _synchronize_device(device)
    start = time.perf_counter()
    result = fn()
    _synchronize_device(device)
    _barrier(device)
    elapsed = time.perf_counter() - start
    if _is_primary_rank():
        print(f"{label} elapsed: {elapsed:.3f}s")
    return result


def init_distributed_if_needed() -> bool:
    """Initialize torch.distributed for multi-process launches.

    Args:
        None. The function reads ``WORLD_SIZE``, ``RANK`` and ``LOCAL_RANK``
        from the environment populated by ``torchrun``.

    Returns:
        True when this function created the process group and should later
        destroy it. Single-process launches intentionally remain no-op.
    """

    world_size = _distributed_world_size()
    if world_size <= 1:
        return False

    os.environ.setdefault("LTX_SEQUENCE_PARALLEL", "1")

    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))

    if dist.is_available() and dist.is_initialized():
        init_runtime_domain_parallel()
        return False

    backend = "nccl" if torch.cuda.is_available() else "gloo"
    init_kwargs = {
        "backend": backend,
        "init_method": "env://",
        "rank": int(os.environ.get("RANK", "0")),
        "world_size": world_size,
    }
    if backend == "nccl":
        init_kwargs["device_id"] = torch.cuda.current_device()
    dist.init_process_group(**init_kwargs)
    init_runtime_domain_parallel()
    return True


def _tiling_without_spatial() -> TilingConfig | None:
    """Create the VAE tiling config used by the distributed one-stage path.

    Args:
        None.

    Returns:
        ``None`` to match the single-card one-stage entry, which disables VAE
        tiling entirely. VAE spatial domain parallelism is enabled on the
        decoder itself and does not require the tiled decode path.
    """

    return None


def _consume_iterator(iterator: Iterator[torch.Tensor]) -> None:
    """Consume a tensor iterator for side-effect-only distributed work.

    Args:
        iterator: Iterator whose items must be produced on this rank to
            participate in distributed collectives.

    Returns:
        None. Items are intentionally discarded.
    """

    for _ in iterator:
        pass


class DistributedVideoDecoder(VideoDecoder):
    """Video decoder wrapper that enables VAE spatial domain parallelism.

    Args:
        checkpoint_path: Path to the LTX model checkpoint.
        dtype: Model dtype used by the decoder.
        device: Device assigned to this rank.
        registry: Optional loader registry.

    Returns:
        Decoder wrapper. Calling it returns a video chunk iterator; all ranks
        must consume the iterator when VAE domain parallelism is active.
    """

    def __call__(
        self,
        latent: torch.Tensor,
        tiling_config: TilingConfig | None = None,
        generator: torch.Generator | None = None,
    ) -> Iterator[torch.Tensor]:
        """Decode video with VAE spatial domain parallelism enabled.

        Args:
            latent: Video latent tensor to decode.
            tiling_config: VAE tiling configuration. Spatial tiling should be
                disabled for this distributed path.
            generator: Optional random generator for VAE decode noise.

        Returns:
            Iterator of decoded uint8 video chunks. Every rank must iterate it
            to drive domain-parallel VAE communication.
        """

        decoder = self._decoder_builder.build(device=self._device, dtype=self._dtype).to(self._device).eval()
        decoder.configure_domain_parallel(enabled=True, min_hw=1)
        return _cleanup_iter(decoder.decode_video(latent, tiling_config, generator), decoder)


class TI2VidOneStageDistributedPipeline:
    """Single-stage pipeline that participates in distributed transformer inference.

    Args:
        checkpoint_path: Path to the LTX model checkpoint.
        gemma_root: Path to the Gemma text encoder assets.
        loras: Optional LoRA paths and strengths to apply to the transformer.
        device: Optional target device. When omitted, the current CUDA device is used.
        quantization: Optional quantization policy for model construction.
        registry: Optional model registry override.
        torch_compile: Whether to build the transformer with compile-time module ops.

    Returns:
        Pipeline object. Calling it runs distributed denoising on all ranks and
        decodes media only on rank 0.
    """

    def __init__(
        self,
        checkpoint_path: str,
        gemma_root: str,
        loras: list[LoraPathStrengthAndSDOps],
        device: torch.device | None = None,
        quantization: QuantizationPolicy | None = None,
        registry: Registry | None = None,
        torch_compile: bool = False,
    ):
        """Build distributed one-stage pipeline components.

        Args:
            checkpoint_path: Path to the LTX model checkpoint.
            gemma_root: Path to Gemma model files.
            loras: LoRA path/strength descriptors for transformer loading.
            device: Optional torch device for this rank.
            quantization: Optional quantization policy.
            registry: Optional loader registry.
            torch_compile: Whether to compile transformer layers.

        Returns:
            None.
        """

        self.dtype = torch.bfloat16
        self.device = device or get_device()
        self.prompt_encoder = PromptEncoder(
            checkpoint_path=checkpoint_path,
            gemma_root=gemma_root,
            dtype=self.dtype,
            device=self.device,
            registry=registry,
        )
        self.image_conditioner = ImageConditioner(
            checkpoint_path=checkpoint_path,
            dtype=self.dtype,
            device=self.device,
            registry=registry,
        )
        self.stage = DiffusionStage(
            checkpoint_path=checkpoint_path,
            dtype=self.dtype,
            device=self.device,
            loras=tuple(loras),
            quantization=quantization,
            registry=registry,
            torch_compile=torch_compile,
        )
        self.video_decoder = DistributedVideoDecoder(
            checkpoint_path=checkpoint_path,
            dtype=self.dtype,
            device=self.device,
            registry=registry,
        )
        self.audio_decoder = AudioDecoder(
            checkpoint_path=checkpoint_path,
            dtype=self.dtype,
            device=self.device,
            registry=registry,
        )

    def __call__(  # noqa: PLR0913
        self,
        prompt: str,
        negative_prompt: str,
        seed: int,
        height: int,
        width: int,
        num_frames: int,
        frame_rate: float,
        num_inference_steps: int,
        video_guider_params: MultiModalGuiderParams | MultiModalGuiderFactory,
        audio_guider_params: MultiModalGuiderParams | MultiModalGuiderFactory,
        images: list[ImageConditioningInput],
        enhance_prompt: bool = False,
        streaming_prefetch_count: int | None = None,
        tiling_config: TilingConfig | None = None,
        max_batch_size: int = 1,
    ) -> tuple[Iterator[torch.Tensor] | None, Audio | None]:
        """Run distributed one-stage inference for a single prompt.

        Args:
            prompt: Positive text prompt.
            negative_prompt: Negative text prompt for classifier-free guidance.
            seed: Random seed for noise and decoding.
            height: Output video height in pixels.
            width: Output video width in pixels.
            num_frames: Output video frame count.
            frame_rate: Output video frame rate.
            num_inference_steps: Number of diffusion denoising steps.
            video_guider_params: Video guidance parameters or factory.
            audio_guider_params: Audio guidance parameters or factory.
            images: Optional image conditioning inputs.
            enhance_prompt: Whether to run prompt enhancement.
            streaming_prefetch_count: Optional layer streaming prefetch count.
            tiling_config: Optional video VAE tiling configuration. The
                distributed entry passes a config with spatial tiling disabled.
            max_batch_size: Maximum transformer batch size per internal forward pass.

        Returns:
            ``(video_iterator, audio)`` on rank 0. Non-primary ranks return
            ``(None, None)`` after participating in distributed denoising.
        """

        assert_resolution(height=height, width=width, is_two_stage=False)

        dtype = torch.bfloat16

        ctx_p, ctx_n = self.prompt_encoder(
            [prompt, negative_prompt],
            enhance_first_prompt=enhance_prompt,
            enhance_prompt_image=images[0][0] if len(images) > 0 else None,
            enhance_prompt_seed=seed,
            streaming_prefetch_count=streaming_prefetch_count,
        )
        v_context_p, a_context_p = ctx_p.video_encoding, ctx_p.audio_encoding
        v_context_n, a_context_n = ctx_n.video_encoding, ctx_n.audio_encoding

        stage_1_conditionings = self.image_conditioner(
            lambda enc: combined_image_conditionings(
                images=images,
                height=height,
                width=width,
                video_encoder=enc,
                dtype=dtype,
                device=self.device,
            )
        )

        sigmas = LTX2Scheduler().execute(steps=num_inference_steps).to(dtype=torch.float32, device=self.device)

        video_guider_factory = create_multimodal_guider_factory(
            params=video_guider_params,
            negative_context=v_context_n,
        )
        audio_guider_factory = create_multimodal_guider_factory(
            params=audio_guider_params,
            negative_context=a_context_n,
        )

        def run_t2v_stage(stage_generator: torch.Generator):
            """Run the diffusion stage with the provided random generator.

            Args:
                stage_generator: Generator used by the noiser. The formal run
                    reuses this same generator for VAE decode afterward to match
                    the single-card RNG state progression.

            Returns:
                ``(video_state, audio_state)`` produced by the diffusion stage.
            """

            return self.stage(
                denoiser=FactoryGuidedDenoiser(
                    v_context=v_context_p,
                    a_context=a_context_p,
                    video_guider_factory=video_guider_factory,
                    audio_guider_factory=audio_guider_factory,
                ),
                sigmas=sigmas,
                noiser=GaussianNoiser(generator=stage_generator),
                width=width,
                height=height,
                frames=num_frames,
                fps=frame_rate,
                video=ModalitySpec(
                    context=v_context_p,
                    conditionings=stage_1_conditionings,
                ),
                audio=ModalitySpec(
                    context=a_context_p,
                ),
                streaming_prefetch_count=streaming_prefetch_count,
                max_batch_size=max_batch_size,
            )

        generator = torch.Generator(device=self.device).manual_seed(seed)
        video_state, audio_state = _time_distributed_section(
            "T2V diffusion stage",
            self.device,
            lambda: run_t2v_stage(generator),
        )

        def decode_video_chunks(decode_generator: torch.Generator) -> tuple[torch.Tensor, ...] | None:
            """Decode and consume video VAE chunks on every rank.

            Args:
                decode_generator: Generator used by VAE decode.

            Returns:
                Tuple of decoded chunks on rank 0. Non-primary ranks return
                ``None`` after consuming the iterator for distributed collectives.
            """

            decoded = self.video_decoder(video_state.latent, tiling_config, generator=decode_generator)
            if not _is_primary_rank():
                _consume_iterator(decoded)
                return None
            return tuple(decoded)

        decoded_video_chunks = _time_distributed_section(
            "Video VAE decode",
            self.device,
            lambda: decode_video_chunks(generator),
        )
        if not _is_primary_rank():
            return None, None

        assert decoded_video_chunks is not None
        decoded_audio = self.audio_decoder(audio_state.latent)
        return iter(decoded_video_chunks), decoded_audio


@torch.inference_mode()
def main() -> None:
    """Parse CLI arguments and run distributed one-stage inference.

    Args:
        None. Arguments are parsed from ``sys.argv`` using the one-stage parser.

    Returns:
        None. Rank 0 writes the output media file; all ranks synchronize and exit.
    """

    logging.getLogger().setLevel(logging.INFO)
    initialized_here = init_distributed_if_needed()
    device = get_device()
    try:
        checkpoint_path = detect_checkpoint_path()
        params = detect_params(checkpoint_path)
        parser = default_1_stage_arg_parser(params=params)
        args = parser.parse_args()
        pipeline = TI2VidOneStageDistributedPipeline(
            checkpoint_path=args.checkpoint_path,
            gemma_root=args.gemma_root,
            loras=tuple(args.lora) if args.lora else (),
            quantization=args.quantization,
            torch_compile=args.compile,
        )
        tiling_config = _tiling_without_spatial()
        video_chunks_number = get_video_chunks_number(args.num_frames, tiling_config)
        video, audio = pipeline(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            seed=args.seed,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            frame_rate=args.frame_rate,
            num_inference_steps=args.num_inference_steps,
            video_guider_params=MultiModalGuiderParams(
                cfg_scale=args.video_cfg_guidance_scale,
                stg_scale=args.video_stg_guidance_scale,
                rescale_scale=args.video_rescale_scale,
                modality_scale=args.a2v_guidance_scale,
                skip_step=args.video_skip_step,
                stg_blocks=args.video_stg_blocks,
            ),
            audio_guider_params=MultiModalGuiderParams(
                cfg_scale=args.audio_cfg_guidance_scale,
                stg_scale=args.audio_stg_guidance_scale,
                rescale_scale=args.audio_rescale_scale,
                modality_scale=args.v2a_guidance_scale,
                skip_step=args.audio_skip_step,
                stg_blocks=args.audio_stg_blocks,
            ),
            images=args.images,
            streaming_prefetch_count=args.streaming_prefetch_count,
            tiling_config=tiling_config,
            max_batch_size=args.max_batch_size,
        )

        if _is_primary_rank():
            encode_video(
                video=video,
                fps=args.frame_rate,
                audio=audio,
                output_path=args.output_path,
                video_chunks_number=video_chunks_number,
            )
        _barrier(device)
    finally:
        if initialized_here and dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
