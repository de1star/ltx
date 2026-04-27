from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class SpatialSlice:
    h_start: int
    h_end: int
    w_start: int
    w_end: int

    @property
    def h_size(self) -> int:
        return self.h_end - self.h_start

    @property
    def w_size(self) -> int:
        return self.w_end - self.w_start


def _split_1d(length: int, parts: int) -> list[tuple[int, int]]:
    if parts <= 0:
        raise ValueError(f"parts must be > 0, got {parts}")
    base, remainder = divmod(length, parts)
    splits: list[tuple[int, int]] = []
    start = 0
    for index in range(parts):
        size = base + (1 if index < remainder else 0)
        end = start + size
        splits.append((start, end))
        start = end
    return splits


def choose_grid(world_size: int) -> tuple[int, int]:
    root = int(math.sqrt(world_size))
    best = (1, world_size)
    best_gap = world_size - 1
    for p_h in range(1, root + 1):
        if world_size % p_h != 0:
            continue
        p_w = world_size // p_h
        gap = abs(p_w - p_h)
        if gap < best_gap:
            best = (p_h, p_w)
            best_gap = gap
    return best


class SpatialDomainParallel:
    def __init__(self, group: dist.ProcessGroup | None = None, grid: tuple[int, int] | None = None):
        if not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before using SpatialDomainParallel.")

        self.group = group if group is not None else dist.group.WORLD
        self.rank = dist.get_rank(group=self.group)
        self.world_size = dist.get_world_size(group=self.group)

        if grid is None:
            grid = choose_grid(self.world_size)
        self.p_h, self.p_w = grid
        if self.p_h * self.p_w != self.world_size:
            raise ValueError(f"grid {grid} does not match world size {self.world_size}")

        self.coord_h = self.rank // self.p_w
        self.coord_w = self.rank % self.p_w

    def get_slice(self, global_h: int, global_w: int) -> SpatialSlice:
        h_splits = _split_1d(global_h, self.p_h)
        w_splits = _split_1d(global_w, self.p_w)
        hs, he = h_splits[self.coord_h]
        ws, we = w_splits[self.coord_w]
        return SpatialSlice(h_start=hs, h_end=he, w_start=ws, w_end=we)

    def get_max_local_hw(self, global_h: int, global_w: int) -> tuple[int, int]:
        h_splits = _split_1d(global_h, self.p_h)
        w_splits = _split_1d(global_w, self.p_w)
        return (
            max(he - hs for hs, he in h_splits),
            max(we - ws for ws, we in w_splits),
        )

    def neighbors(self) -> tuple[int | None, int | None, int | None, int | None]:
        left = self.rank - 1 if self.coord_w > 0 else None
        right = self.rank + 1 if self.coord_w < self.p_w - 1 else None
        top = self.rank - self.p_w if self.coord_h > 0 else None
        bottom = self.rank + self.p_w if self.coord_h < self.p_h - 1 else None
        return left, right, top, bottom

    @torch.no_grad()
    def halo_exchange_hw(self, x: torch.Tensor, pad_h: int, pad_w: int, pad_mode: str = "replicate") -> torch.Tensor:
        if pad_h == 0 and pad_w == 0:
            return x
        if x.ndim != 5:
            raise ValueError(f"Expected 5D tensor, got {x.ndim}D")

        mode = _canonical_pad_mode(pad_mode)
        left, right, top, bottom = self.neighbors()

        x_lr = x
        if pad_w > 0:
            send_left = x_lr[:, :, :, :, :pad_w].contiguous()
            send_right = x_lr[:, :, :, :, -pad_w:].contiguous()
            recv_left = torch.empty_like(send_left) if left is not None else None
            recv_right = torch.empty_like(send_right) if right is not None else None

            ops: list[dist.P2POp] = []
            if left is not None:
                ops.append(dist.P2POp(dist.isend, send_left, left, group=self.group))
                ops.append(dist.P2POp(dist.irecv, recv_left, left, group=self.group))
            if right is not None:
                ops.append(dist.P2POp(dist.isend, send_right, right, group=self.group))
                ops.append(dist.P2POp(dist.irecv, recv_right, right, group=self.group))
            if ops:
                for req in dist.batch_isend_irecv(ops):
                    req.wait()

            if left is None:
                recv_left = _local_pad_width(x_lr, pad_w, left_side=True, mode=mode)
            if right is None:
                recv_right = _local_pad_width(x_lr, pad_w, left_side=False, mode=mode)

            x_lr = torch.cat([recv_left, x_lr, recv_right], dim=-1)

        x_halo = x_lr
        if pad_h > 0:
            send_top = x_halo[:, :, :, :pad_h, :].contiguous()
            send_bottom = x_halo[:, :, :, -pad_h:, :].contiguous()
            recv_top = torch.empty_like(send_top) if top is not None else None
            recv_bottom = torch.empty_like(send_bottom) if bottom is not None else None

            ops2: list[dist.P2POp] = []
            if top is not None:
                ops2.append(dist.P2POp(dist.isend, send_top, top, group=self.group))
                ops2.append(dist.P2POp(dist.irecv, recv_top, top, group=self.group))
            if bottom is not None:
                ops2.append(dist.P2POp(dist.isend, send_bottom, bottom, group=self.group))
                ops2.append(dist.P2POp(dist.irecv, recv_bottom, bottom, group=self.group))
            if ops2:
                for req in dist.batch_isend_irecv(ops2):
                    req.wait()

            if top is None:
                recv_top = _local_pad_height(x_halo, pad_h, top_side=True, mode=mode)
            if bottom is None:
                recv_bottom = _local_pad_height(x_halo, pad_h, top_side=False, mode=mode)

            x_halo = torch.cat([recv_top, x_halo, recv_bottom], dim=-2)

        return x_halo

    @torch.no_grad()
    def all_gather_hw(
        self,
        x_local: torch.Tensor,
        global_h: int,
        global_w: int,
        h_splits: list[tuple[int, int]] | None = None,
        w_splits: list[tuple[int, int]] | None = None,
    ) -> torch.Tensor:
        if x_local.ndim != 5:
            raise ValueError(f"Expected 5D tensor, got {x_local.ndim}D")

        if h_splits is None:
            h_splits = _split_1d(global_h, self.p_h)
        if w_splits is None:
            w_splits = _split_1d(global_w, self.p_w)

        if len(h_splits) != self.p_h:
            raise ValueError(f"Expected {self.p_h} height splits, got {len(h_splits)}")
        if len(w_splits) != self.p_w:
            raise ValueError(f"Expected {self.p_w} width splits, got {len(w_splits)}")

        max_h = max(he - hs for hs, he in h_splits)
        max_w = max(we - ws for ws, we in w_splits)
        b, c, t, _, _ = x_local.shape
        padded = torch.zeros((b, c, t, max_h, max_w), device=x_local.device, dtype=x_local.dtype)
        hs, he = h_splits[self.coord_h]
        ws, we = w_splits[self.coord_w]
        padded[:, :, :, : he - hs, : we - ws] = x_local

        gather_list = [torch.empty_like(padded) for _ in range(self.world_size)]
        dist.all_gather(gather_list, padded, group=self.group)

        output = torch.empty((b, c, t, global_h, global_w), device=x_local.device, dtype=x_local.dtype)
        for rank in range(self.world_size):
            rank_h = rank // self.p_w
            rank_w = rank % self.p_w
            hs, he = h_splits[rank_h]
            ws, we = w_splits[rank_w]
            chunk = gather_list[rank][:, :, :, : he - hs, : we - ws]
            output[:, :, :, hs:he, ws:we] = chunk
        return output


def distributed_group_norm_hw(
    x_local: torch.Tensor,
    gn: torch.nn.GroupNorm,
    dp: SpatialDomainParallel,
    *,
    global_t: int,
    global_h: int,
    global_w: int,
) -> torch.Tensor:
    if x_local.ndim != 5:
        raise ValueError(f"Expected 5D tensor, got {x_local.ndim}D")

    b, c, t, _, _ = x_local.shape
    if t != global_t:
        raise ValueError(f"Expected local T {global_t}, got {t}")
    groups = gn.num_groups
    x_float = x_local.float().view(b, groups, c // groups, t, x_local.shape[-2], x_local.shape[-1])
    local_sum = x_float.sum(dim=(2, 3, 4, 5))
    local_sumsq = (x_float * x_float).sum(dim=(2, 3, 4, 5))
    dist.all_reduce(local_sum, op=dist.ReduceOp.SUM, group=dp.group)
    dist.all_reduce(local_sumsq, op=dist.ReduceOp.SUM, group=dp.group)
    count = (c // groups) * global_t * global_h * global_w
    mean = local_sum / count
    var = local_sumsq / count - mean * mean
    x_norm = (x_float - mean.view(b, groups, 1, 1, 1, 1)) * torch.rsqrt(var.view(b, groups, 1, 1, 1, 1) + gn.eps)
    x_norm = x_norm.view_as(x_local.float()).to(x_local.dtype)
    if gn.affine:
        x_norm = x_norm * gn.weight.view(1, -1, 1, 1, 1) + gn.bias.view(1, -1, 1, 1, 1)
    return x_norm


def distributed_causal_conv3d_hw(
    x_local: torch.Tensor,
    causal_conv: torch.nn.Module,
    dp: SpatialDomainParallel,
    *,
    causal: bool,
) -> torch.Tensor:
    pad_h = int(getattr(causal_conv, "spatial_pad_h"))
    pad_w = int(getattr(causal_conv, "spatial_pad_w"))
    pad_mode = str(getattr(causal_conv, "pad_mode"))
    x_halo = dp.halo_exchange_hw(x_local, pad_h=pad_h, pad_w=pad_w, pad_mode=pad_mode)
    x_halo = causal_conv._apply_temporal_padding(x_halo, causal=causal)
    return causal_conv.conv(x_halo)


def _canonical_pad_mode(pad_mode: str) -> str:
    lowered = pad_mode.lower()
    if lowered == "zeros":
        return "constant"
    if lowered == "zero":
        return "constant"
    return lowered


def _local_pad_width(x: torch.Tensor, pad_w: int, *, left_side: bool, mode: str) -> torch.Tensor:
    if mode == "constant":
        shape = list(x.shape)
        shape[-1] = pad_w
        return torch.zeros(shape, device=x.device, dtype=x.dtype)
    if mode == "replicate":
        edge = x[:, :, :, :, :1] if left_side else x[:, :, :, :, -1:]
        return edge.expand(*edge.shape[:-1], pad_w).contiguous()
    if mode == "reflect":
        if x.shape[-1] <= 1:
            edge = x[:, :, :, :, :1] if left_side else x[:, :, :, :, -1:]
            return edge.expand(*edge.shape[:-1], pad_w).contiguous()
        if left_side:
            return x[:, :, :, :, 1 : pad_w + 1].flip(-1).contiguous()
        return x[:, :, :, :, -(pad_w + 1) : -1].flip(-1).contiguous()
    if mode == "circular":
        return x[:, :, :, :, -pad_w:].contiguous() if left_side else x[:, :, :, :, :pad_w].contiguous()
    raise NotImplementedError(f"Unsupported pad mode: {mode}")


def _local_pad_height(x: torch.Tensor, pad_h: int, *, top_side: bool, mode: str) -> torch.Tensor:
    if mode == "constant":
        shape = list(x.shape)
        shape[-2] = pad_h
        return torch.zeros(shape, device=x.device, dtype=x.dtype)
    if mode == "replicate":
        edge = x[:, :, :, :1, :] if top_side else x[:, :, :, -1:, :]
        return edge.expand(*edge.shape[:-2], pad_h, edge.shape[-1]).contiguous()
    if mode == "reflect":
        if x.shape[-2] <= 1:
            edge = x[:, :, :, :1, :] if top_side else x[:, :, :, -1:, :]
            return edge.expand(*edge.shape[:-2], pad_h, edge.shape[-1]).contiguous()
        if top_side:
            return x[:, :, :, 1 : pad_h + 1, :].flip(-2).contiguous()
        return x[:, :, :, -(pad_h + 1) : -1, :].flip(-2).contiguous()
    if mode == "circular":
        return x[:, :, :, -pad_h:, :].contiguous() if top_side else x[:, :, :, :pad_h, :].contiguous()
    raise NotImplementedError(f"Unsupported pad mode: {mode}")
