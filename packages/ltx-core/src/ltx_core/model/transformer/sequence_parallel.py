"""Runtime helpers for transformer sequence parallel inference."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class SequenceParallelContext:
    """Distributed process metadata for sequence parallel collectives.

    Args:
        group: Process group used for all sequence parallel communication.
        rank: Rank of the current process within ``group``.
        world_size: Number of processes participating in sequence parallelism.

    Returns:
        Immutable context object passed implicitly through helper lookups.
    """

    group: dist.ProcessGroup
    rank: int
    world_size: int

    @property
    def enabled(self) -> bool:
        """Report whether sequence parallelism spans more than one process.

        Args:
            None.

        Returns:
            True when ``world_size`` is greater than one, otherwise False.
        """

        return self.world_size > 1


@dataclass(frozen=True)
class SequenceParallelLayout:
    """Shape metadata for one Ulysses sequence/head layout conversion.

    Args:
        local_sequence: Number of real tokens owned by this rank before padding.
        local_lengths: Real token counts for all ranks in rank order.
        max_sequence: Padded per-rank token count used by all-to-all.

    Returns:
        Immutable layout metadata used to undo padding after reverse all-to-all.
    """

    local_sequence: int
    local_lengths: tuple[int, ...]
    max_sequence: int

    @property
    def padded_global_sequence(self) -> int:
        """Return the padded global sequence length.

        Args:
            None.

        Returns:
            ``max_sequence * world_size`` as represented after Ulysses all-to-all.
        """

        return self.max_sequence * len(self.local_lengths)

    @property
    def real_global_sequence(self) -> int:
        """Return the unpadded global sequence length.

        Args:
            None.

        Returns:
            Sum of all real per-rank sequence lengths.
        """

        return sum(self.local_lengths)


def get_sequence_parallel_context() -> SequenceParallelContext | None:
    """Return the active sequence parallel context when enabled.

    Args:
        None.

    Returns:
        ``SequenceParallelContext`` when ``LTX_SEQUENCE_PARALLEL`` is enabled
        and ``torch.distributed`` is initialized with more than one process;
        otherwise ``None`` so single-card execution remains unchanged.
    """

    if os.environ.get("LTX_SEQUENCE_PARALLEL", "").strip().lower() not in {"1", "true", "yes", "on"}:
        return None
    if not dist.is_available() or not dist.is_initialized():
        return None
    world_size = dist.get_world_size()
    if world_size <= 1:
        return None
    return SequenceParallelContext(group=dist.group.WORLD, rank=dist.get_rank(), world_size=world_size)


def is_sequence_parallel_enabled() -> bool:
    """Check whether transformer sequence parallelism is currently active.

    Args:
        None.

    Returns:
        True when a sequence parallel context is available, otherwise False.
    """

    return get_sequence_parallel_context() is not None


def _require_divisible(value: int, divisor: int, name: str) -> None:
    """Validate that a dimension can be evenly partitioned.

    Args:
        value: Dimension size to partition.
        divisor: Number of partitions required.
        name: Human-readable dimension name for error messages.

    Returns:
        None. Raises ``ValueError`` when ``value`` is not divisible by
        ``divisor``.
    """

    if value % divisor != 0:
        raise ValueError(f"{name}={value} must be divisible by sequence parallel world size {divisor}.")


def _split_range(length: int, ctx: SequenceParallelContext) -> tuple[int, int]:
    """Compute the local sequence slice for the current rank.

    Args:
        length: Global sequence length.
        ctx: Sequence parallel process context.

    Returns:
        ``(start, end)`` token offsets for this rank. Remainder tokens are
        assigned to lower ranks, so sequence length need not be divisible by
        world size.
    """

    base, remainder = divmod(length, ctx.world_size)
    local_length = base + (1 if ctx.rank < remainder else 0)
    start = ctx.rank * base + min(ctx.rank, remainder)
    return start, start + local_length


def _gather_local_lengths(local_sequence: int, ctx: SequenceParallelContext, device: torch.device) -> tuple[int, ...]:
    """Collect real local sequence lengths from every rank.

    Args:
        local_sequence: Real sequence length on the current rank.
        ctx: Sequence parallel process context.
        device: Device used for the collective length tensor.

    Returns:
        Tuple of per-rank sequence lengths in rank order.
    """

    local = torch.tensor([local_sequence], dtype=torch.long, device=device)
    gathered = [torch.empty_like(local) for _ in range(ctx.world_size)]
    dist.all_gather(gathered, local, group=ctx.group)
    return tuple(int(item.item()) for item in gathered)


def _pad_tensor_sequence(tensor: torch.Tensor, *, sequence_dim: int, target_length: int) -> torch.Tensor:
    """Pad a tensor with zeros along a sequence dimension.

    Args:
        tensor: Tensor to pad.
        sequence_dim: Dimension containing sequence tokens.
        target_length: Desired length along ``sequence_dim``.

    Returns:
        Tensor padded to ``target_length``. The original tensor is returned when
        no padding is required.
    """

    current_length = tensor.shape[sequence_dim]
    if current_length == target_length:
        return tensor.contiguous()
    if current_length > target_length:
        raise ValueError(f"Cannot pad sequence length {current_length} down to {target_length}.")

    pad_shape = list(tensor.shape)
    pad_shape[sequence_dim] = target_length - current_length
    padding = torch.zeros(*pad_shape, dtype=tensor.dtype, device=tensor.device)
    return torch.cat([tensor, padding], dim=sequence_dim).contiguous()


def _padded_token_positions(layout: SequenceParallelLayout, *, device: torch.device) -> torch.Tensor:
    """Map unpadded token indices into padded Ulysses sequence positions.

    Args:
        layout: Sequence parallel layout with per-rank real lengths.
        device: Device for the returned index tensor.

    Returns:
        1D tensor where position ``i`` gives the padded sequence index for real
        global token ``i``.
    """

    positions: list[int] = []
    for rank, length in enumerate(layout.local_lengths):
        positions.extend(rank * layout.max_sequence + offset for offset in range(length))
    return torch.tensor(positions, dtype=torch.long, device=device)


def shard_tensor_sequence(tensor: torch.Tensor | None, *, sequence_dim: int, length: int) -> torch.Tensor | None:
    """Slice a tensor along its sequence dimension for the current rank.

    Args:
        tensor: Tensor to shard, or ``None``.
        sequence_dim: Dimension containing sequence tokens.
        length: Global sequence length used to compute rank offsets.

    Returns:
        Local sequence shard when sequence parallelism is active; otherwise the
        original tensor.
    """

    ctx = get_sequence_parallel_context()
    if ctx is None or tensor is None:
        return tensor
    start, end = _split_range(length, ctx)
    return tensor.narrow(sequence_dim, start, end - start).contiguous()


def shard_rope(
    pe: tuple[torch.Tensor, torch.Tensor] | None,
    *,
    sequence_length: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Shard RoPE cosine/sine tensors along their token dimension.

    Args:
        pe: Tuple of ``(cos, sin)`` rotary embeddings, or ``None``.
        sequence_length: Global token length matched by the RoPE tensors.

    Returns:
        Sharded ``(cos, sin)`` tuple when sequence parallelism is active;
        otherwise the original tuple.
    """

    ctx = get_sequence_parallel_context()
    if ctx is None or pe is None:
        return pe

    cos, sin = pe
    if cos.ndim >= 3 and cos.shape[1] == sequence_length:
        sequence_dim = 1
    elif cos.ndim >= 4 and cos.shape[2] == sequence_length:
        sequence_dim = 2
    else:
        raise ValueError(f"Could not find sequence dimension in RoPE tensor with shape {tuple(cos.shape)}.")

    return (
        shard_tensor_sequence(cos, sequence_dim=sequence_dim, length=sequence_length),
        shard_tensor_sequence(sin, sequence_dim=sequence_dim, length=sequence_length),
    )


def maybe_shard_token_tensor(tensor: torch.Tensor | None, *, sequence_length: int) -> torch.Tensor | None:
    """Shard a tensor only when its second dimension matches token length.

    Args:
        tensor: Candidate tensor to shard, or ``None``.
        sequence_length: Global token length expected on dimension 1.

    Returns:
        Local token shard for token-wise tensors; unchanged tensor for
        broadcast-style tensors or when sequence parallelism is inactive.
    """

    if tensor is None or tensor.ndim < 2 or tensor.shape[1] != sequence_length:
        return tensor
    return shard_tensor_sequence(tensor, sequence_dim=1, length=sequence_length)


def gather_tensor_sequence(tensor: torch.Tensor | None, *, sequence_dim: int) -> torch.Tensor | None:
    """Gather local sequence shards back into a full sequence tensor.

    Args:
        tensor: Local tensor shard, or ``None``.
        sequence_dim: Dimension along which rank shards should be concatenated.

    Returns:
        Full sequence tensor on every rank when sequence parallelism is active;
        otherwise the original tensor.
    """

    ctx = get_sequence_parallel_context()
    if ctx is None or tensor is None:
        return tensor

    tensor = tensor.contiguous()
    local_length = tensor.shape[sequence_dim]
    local_lengths = _gather_local_lengths(local_length, ctx, tensor.device)
    max_length = max(local_lengths)
    padded = _pad_tensor_sequence(tensor, sequence_dim=sequence_dim, target_length=max_length)
    gathered = [torch.empty_like(padded) for _ in range(ctx.world_size)]
    dist.all_gather(gathered, padded, group=ctx.group)

    chunks = [chunk.narrow(sequence_dim, 0, length) for chunk, length in zip(gathered, local_lengths, strict=True)]
    return torch.cat(chunks, dim=sequence_dim)


def sequence_to_head_parallel(
    tensor: torch.Tensor, *, heads: int, dim_head: int
) -> tuple[torch.Tensor, SequenceParallelLayout]:
    """Convert local sequence/full heads to full sequence/local heads.

    Args:
        tensor: Projected Q/K/V tensor shaped ``(B, T_local, heads * dim_head)``.
        heads: Total number of attention heads before sharding.
        dim_head: Per-head channel dimension.

    Returns:
        Tuple of converted tensor and layout metadata. The tensor is shaped
        ``(B, T_padded_global, heads_per_rank, dim_head)`` when sequence
        parallelism is active; otherwise ``(B, T, heads, dim_head)``.
    """

    ctx = get_sequence_parallel_context()
    if ctx is None:
        layout = SequenceParallelLayout(
            local_sequence=tensor.shape[1],
            local_lengths=(tensor.shape[1],),
            max_sequence=tensor.shape[1],
        )
        return tensor.view(tensor.shape[0], tensor.shape[1], heads, dim_head), layout

    _require_divisible(heads, ctx.world_size, "attention heads")
    batch, local_sequence, inner_dim = tensor.shape
    if inner_dim != heads * dim_head:
        raise ValueError(f"Expected inner dim {heads * dim_head}, got {inner_dim}.")

    local_lengths = _gather_local_lengths(local_sequence, ctx, tensor.device)
    max_sequence = max(local_lengths)
    tensor = _pad_tensor_sequence(tensor, sequence_dim=1, target_length=max_sequence)
    layout = SequenceParallelLayout(
        local_sequence=local_sequence,
        local_lengths=local_lengths,
        max_sequence=max_sequence,
    )

    heads_per_rank = heads // ctx.world_size
    send = tensor.view(batch, max_sequence, ctx.world_size, heads_per_rank, dim_head)
    send = send.permute(2, 0, 1, 3, 4).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=ctx.group)
    return (
        recv.permute(1, 0, 2, 3, 4).reshape(batch, layout.padded_global_sequence, heads_per_rank, dim_head),
        layout,
    )


def head_to_sequence_parallel(
    tensor: torch.Tensor, *, heads: int, dim_head: int, layout: SequenceParallelLayout
) -> torch.Tensor:
    """Convert full sequence/local heads back to local sequence/full heads.

    Args:
        tensor: Attention output shaped ``(B, T_padded_global, heads_per_rank, dim_head)``.
        heads: Total number of attention heads after restoring local sequence.
        dim_head: Per-head channel dimension.
        layout: Layout metadata returned by ``sequence_to_head_parallel`` for
            the query tensor.

    Returns:
        Tensor shaped ``(B, T_local, heads * dim_head)`` when sequence
        parallelism is active; otherwise flattened full-head output.
    """

    ctx = get_sequence_parallel_context()
    if ctx is None:
        return tensor.reshape(tensor.shape[0], tensor.shape[1], heads * dim_head)

    _require_divisible(heads, ctx.world_size, "attention heads")
    batch, global_sequence, heads_per_rank, actual_dim_head = tensor.shape
    if actual_dim_head != dim_head:
        raise ValueError(f"Expected dim_head {dim_head}, got {actual_dim_head}.")
    if heads_per_rank != heads // ctx.world_size:
        raise ValueError(f"Expected {heads // ctx.world_size} heads per rank, got {heads_per_rank}.")
    if global_sequence != layout.padded_global_sequence:
        raise ValueError(f"Expected padded global sequence {layout.padded_global_sequence}, got {global_sequence}.")

    send = tensor.view(batch, ctx.world_size, layout.max_sequence, heads_per_rank, dim_head)
    send = send.permute(1, 0, 2, 3, 4).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=ctx.group)
    restored = recv.permute(1, 2, 0, 3, 4).reshape(batch, layout.max_sequence, heads * dim_head)
    return restored[:, : layout.local_sequence, :].contiguous()


def sequence_parallel_attention_mask(
    mask: torch.Tensor | None,
    *,
    q_layout: SequenceParallelLayout,
    k_layout: SequenceParallelLayout,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor | None:
    """Pad/remap an attention mask for Ulysses padded sequence order.

    Args:
        mask: Optional existing additive attention mask in real token order.
        q_layout: Query layout returned by ``sequence_to_head_parallel``.
        k_layout: Key layout returned by ``sequence_to_head_parallel``.
        dtype: Dtype for newly-created additive masks.
        device: Device for mask tensors.

    Returns:
        Attention mask matching padded Ulysses query/key sequence lengths, or
        ``None`` when no mask is needed.
    """

    has_q_padding = q_layout.padded_global_sequence != q_layout.real_global_sequence
    has_k_padding = k_layout.padded_global_sequence != k_layout.real_global_sequence
    if mask is None and not has_k_padding:
        return None

    finfo_min = torch.finfo(dtype).min
    q_padded = q_layout.padded_global_sequence
    k_padded = k_layout.padded_global_sequence

    if mask is None:
        padded_mask = torch.zeros((1, 1, q_padded, k_padded), dtype=dtype, device=device)
    else:
        q_real = q_layout.real_global_sequence
        k_real = k_layout.real_global_sequence
        if mask.shape[-2] != q_real or mask.shape[-1] != k_real:
            raise ValueError(
                "Sequence-parallel mask shape does not match real query/key lengths: "
                f"mask={tuple(mask.shape)}, q={q_real}, k={k_real}."
            )
        padded_mask = torch.full((*mask.shape[:-2], q_padded, k_padded), finfo_min, dtype=mask.dtype, device=device)
        q_positions = _padded_token_positions(q_layout, device=device)
        k_positions = _padded_token_positions(k_layout, device=device)
        padded_mask[..., q_positions[:, None], k_positions[None, :]] = mask.to(device=device)

    if has_k_padding:
        k_valid = torch.zeros(k_padded, dtype=torch.bool, device=device)
        k_valid[_padded_token_positions(k_layout, device=device)] = True
        padded_mask[..., ~k_valid] = finfo_min

    return padded_mask


def select_local_heads(tensor: torch.Tensor, *, heads: int, dim_head: int) -> torch.Tensor:
    """Select this rank's head shard from a replicated sequence tensor.

    Args:
        tensor: Replicated projected K/V tensor shaped ``(B, T, heads * dim_head)``.
        heads: Total number of attention heads before sharding.
        dim_head: Per-head channel dimension.

    Returns:
        Tensor shaped ``(B, T, heads_per_rank, dim_head)`` for the current rank,
        or ``(B, T, heads, dim_head)`` when sequence parallelism is inactive.
    """

    ctx = get_sequence_parallel_context()
    batch, sequence, inner_dim = tensor.shape
    if inner_dim != heads * dim_head:
        raise ValueError(f"Expected inner dim {heads * dim_head}, got {inner_dim}.")
    tensor = tensor.view(batch, sequence, heads, dim_head)
    if ctx is None:
        return tensor

    _require_divisible(heads, ctx.world_size, "attention heads")
    heads_per_rank = heads // ctx.world_size
    start = ctx.rank * heads_per_rank
    return tensor[:, :, start : start + heads_per_rank, :].contiguous()
