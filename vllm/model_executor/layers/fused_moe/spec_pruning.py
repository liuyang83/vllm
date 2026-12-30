# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental post-dispatch pruning for linear Qwen3 verification on EP8."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch

from vllm.forward_context import get_forward_context
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import BatchReqState

# The controller handles one complete EP group in a single CTA. Larger forwards
# (typically chunked prefill) use native routing on every rank.
MAX_ROWS = 2048


@dataclass(frozen=True)
class PruningPolicy:
    usage: list[float]
    mode: Literal["shadow", "prune"] = "shadow"
    capacity_percent: int = 110
    drop_percent: int = 5
    max_weight: float = 0.10

    def __post_init__(self):
        if self.mode not in ("shadow", "prune"):
            raise ValueError("mode must be shadow or prune")
        if (
            len(self.usage) < 2
            or self.usage[0] != 1
            or any(not 0 <= b <= a for a, b in zip(self.usage, self.usage[1:]))
        ):
            raise ValueError(
                "usage must be [1, u1, ...] with nonincreasing probabilities"
            )
        if (
            not isinstance(self.capacity_percent, int)
            or not 100 <= self.capacity_percent <= 800
        ):
            raise ValueError("capacity_percent must be an integer in [100, 800]")
        if not isinstance(self.drop_percent, int) or not 0 <= self.drop_percent <= 25:
            raise ValueError("drop_percent must be an integer in [0, 25]")
        if not 0 <= self.max_weight <= 1:
            raise ValueError("max_weight must be a fraction in [0, 1]")


def verification_usage(
    policy: PruningPolicy,
    rows: int,
    lengths: np.ndarray,
    drafts: np.ndarray | None,
    prefilling: np.ndarray,
) -> np.ndarray:
    """Map scheduled rows to u_j. -1 protects a token, -2 excludes padding."""
    usage = np.full(rows, -2, dtype=np.float32)
    ends = np.cumsum(lengths)
    if not len(ends):
        return usage
    if ends[-1] > rows:
        raise ValueError("Scheduled rows exceed local dispatch input")
    usage[: ends[-1]] = -1
    if drafts is None:
        return usage
    verify = ~prefilling & (lengths == drafts + 1)
    starts = ends - lengths
    for j in range(2, len(policy.usage)):
        usage[starts[verify & (drafts >= j)] + j] = policy.usage[j]
    return usage


@triton.jit
def _lowest_scores(scores, eligible, quota):
    # Nonnegative fp32 values have the same order as their integer bits.
    # Refine only the cutoff bin. Resolve exact ties by row, then candidate.
    keys = scores.to(tl.int32, bitcast=True)
    bins = tl.arange(0, 256)
    tied = eligible
    selected = tl.full(scores.shape, False, tl.int1)
    for shift in tl.static_range(24, -1, -8):
        digit = (keys >> shift) & 255
        hist = tl.histogram(digit, 256, mask=tied)
        cutoff = tl.min(tl.where(tl.cumsum(hist, 0) >= quota, bins, 255))
        selected = selected | (tied & (digit < cutoff))
        quota -= tl.sum(tl.where(bins < cutoff, hist, 0))
        tied = tied & (digit == cutoff)
    return selected | (tied & (tl.cumsum(tied.to(tl.int32), 0) <= quota))


@triton.jit
def _prune_kernel(
    Ids,
    Weights,
    Usage,
    OutIds,
    OutWeights,
    Stats,
    rows,
    rank,
    capacity_percent,
    drop_percent,
    max_weight,
    BLOCK: tl.constexpr,
):
    row = tl.arange(0, BLOCK)
    slot = tl.arange(0, 8)
    offsets = row[:, None] * 8 + slot[None, :]
    active = row < rows
    ids = tl.load(Ids + offsets, active[:, None], -1)
    weights = tl.load(Weights + offsets, active[:, None], 0.0)
    usage = tl.load(Usage + row, active, -2.0)
    flat = tl.reshape(tl.where(usage[:, None] == -2, -1, ids), (BLOCK * 8,))
    counts = tl.histogram(flat, 128, mask=(flat >= 0) & (flat < 128))
    loads = tl.sum(tl.reshape(counts, (8, 16)), 1)
    total = tl.sum(loads, 0)
    local = tl.sum(tl.where(tl.arange(0, 8) == rank, loads, 0))
    capacity = (total * capacity_percent + 799) // 800
    excess = tl.sum(tl.maximum(loads - capacity, 0))
    budget = tl.minimum(total * drop_percent // 100, excess)
    quota = tl.maximum(local - capacity, 0) * budget // tl.maximum(excess, 1)

    if quota > 0:
        # Select on the entire original top-8 before checking ownership. Even
        # candidates on different ranks must share the same per-token budget.
        first, i = tl.min(weights, 1, return_indices=True)
        second, j = tl.min(
            tl.where(slot[None, :] == i[:, None], float("inf"), weights),
            1,
            return_indices=True,
        )
        limit = max_weight * tl.sum(weights, 1)
        valid = (usage >= 0) & (tl.min(ids, 1) >= 0) & (tl.max(ids, 1) < 128)
        local_i = tl.load(Ids + row * 8 + i, active, -1) // 16 == rank
        local_j = tl.load(Ids + row * 8 + j, active, -1) // 16 == rank
        ok_i = valid & local_i & (first <= limit)
        ok_j = valid & local_j & (first + second <= limit)
        eligible = tl.reshape(tl.join(ok_i, ok_j), (2 * BLOCK,))
        scores = tl.reshape(tl.join(first * usage, second * usage), (2 * BLOCK,))
        num_candidates = tl.sum(eligible.to(tl.int32))
        if num_candidates > quota:
            drop = _lowest_scores(scores, eligible, quota)
        else:
            drop = eligible
        drop_i, drop_j = tl.split(tl.reshape(drop, (BLOCK, 2)))
        mask = ((slot[None, :] == i[:, None]) & drop_i[:, None]) | (
            (slot[None, :] == j[:, None]) & drop_j[:, None]
        )
        ids = tl.where(mask, -1, ids)
        weights = tl.where(mask, 0.0, weights)
        deleted = tl.minimum(num_candidates, quota)
    else:
        deleted = 0
    tl.store(OutIds + offsets, ids, active[:, None])
    tl.store(OutWeights + offsets, weights, active[:, None])
    # A single CTA updates rank-local totals on the model stream.
    tl.store(Stats, tl.load(Stats) + local)
    tl.store(Stats + 1, tl.load(Stats + 1) + quota)
    tl.store(Stats + 2, tl.load(Stats + 2) + deleted)


def _replay(
    ids: torch.Tensor,
    weights: torch.Tensor,
    usage: torch.Tensor,
    rank: int,
    policy: PruningPolicy,
    stats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU trace replay and independent exact-sort reference for the GPU kernel."""
    valid = (ids >= 0) & (ids < 128) & (usage[:, None] != -2)
    loads = torch.bincount(ids[valid].long() // 16, minlength=8)
    total = int(loads.sum())
    excess = (loads - (total * policy.capacity_percent + 799) // 800).clamp_min(0)
    demand = int(excess.sum())
    budget = min(total * policy.drop_percent // 100, demand)
    quota = int(excess[rank]) * budget // max(demand, 1)

    slots = weights.argsort(dim=1, stable=True)[:, :2]
    smallest = weights.gather(1, slots)
    allowed = smallest.cumsum(1) <= policy.max_weight * weights.sum(1, keepdim=True)
    allowed &= (usage[:, None] >= 0) & valid.all(1, keepdim=True)
    allowed &= ids.gather(1, slots) // 16 == rank
    rows, choices = allowed.nonzero(as_tuple=True)
    scores = usage[rows] * smallest[rows, choices]
    chosen = scores.argsort(stable=True)[:quota]
    positions = rows[chosen], slots[rows[chosen], choices[chosen]]
    stats += stats.new_tensor([int(loads[rank]), quota, len(chosen)])
    out_ids, out_weights = ids.clone(), weights.clone()
    out_ids[positions] = -1
    out_weights[positions] = 0
    return out_ids, out_weights


def prune_routes(
    ids: torch.Tensor,
    weights: torch.Tensor,
    usage: torch.Tensor,
    rank: int,
    policy: PruningPolicy,
    stats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the local rank's post-AG routing copy. Keep surviving scales."""
    rows = ids.shape[0]
    if (
        ids.shape != (rows, 8)
        or weights.shape != ids.shape
        or usage.shape != (rows,)
        or ids.dtype != torch.int32
        or weights.dtype != torch.float32
        or usage.dtype != torch.float32
        or stats.shape != (3,)
        or stats.dtype != torch.int64
        or not 0 <= rank < 8
        or not all(
            t.is_contiguous() and t.device == ids.device
            for t in (ids, weights, usage, stats)
        )
    ):
        raise ValueError("Expected aligned contiguous Qwen3 EP8 routing tensors")
    if not 0 < rows <= MAX_ROWS:
        return ids, weights
    if ids.device.type == "cpu":
        out_ids, out_weights = _replay(ids, weights, usage, rank, policy, stats)
    else:
        out_ids = torch.empty_like(ids)
        out_weights = torch.empty_like(weights)
        _prune_kernel[(1,)](
            ids,
            weights,
            usage,
            out_ids,
            out_weights,
            stats,
            rows,
            rank,
            policy.capacity_percent,
            policy.drop_percent,
            policy.max_weight,
            BLOCK=max(32, triton.next_power_of_2(rows)),
            num_warps=16,
        )
    if policy.mode == "shadow":
        return ids, weights
    return out_ids, out_weights


class SpecPruner:
    """One instance shared by all target MoE layers of an eager EP worker."""

    def __init__(self, policy: PruningPolicy, rank: int, device: torch.device):
        self.policy = policy
        self.rank = rank
        self.stats = torch.zeros(3, dtype=torch.int64, device=device)
        self.oversized_forwards = 0
        self.global_usage: torch.Tensor | None = None
        self._batch: BatchReqState | None = None
        self._active = False

    def begin_step(self, batch: "BatchReqState | None") -> None:
        # A dummy rank must still gather metadata and serve remote assignments.
        self._batch = batch
        self.global_usage = None
        self._active = True

    def end_step(self) -> None:
        self._active = False
        self._batch = None
        self.global_usage = None

    def local_usage(self, hidden: torch.Tensor) -> torch.Tensor | None:
        if not self._active or self.global_usage is not None:
            return None
        metadata = get_forward_context().dp_metadata
        assert metadata is not None
        sizes = metadata.get_chunk_sizes_across_dp_rank()
        assert sizes is not None and sizes[self.rank] == len(hidden)
        # Branch on the same CPU dispatch sizes on every rank, never local roles.
        if sum(sizes) > MAX_ROWS:
            self.oversized_forwards += 1
            self._active = False
            return None
        batch = self._batch
        if batch is None:
            return hidden.new_full((len(hidden),), -2, dtype=torch.float32)
        usage = verification_usage(
            self.policy,
            len(hidden),
            batch.num_scheduled_tokens,
            batch.num_draft_tokens_np,
            batch.is_prefilling_np,
        )
        return async_tensor_h2d(usage, device=hidden.device)

    def apply(
        self, ids: torch.Tensor, weights: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._active:
            return ids, weights
        assert self.global_usage is not None
        return prune_routes(
            ids, weights, self.global_usage, self.rank, self.policy, self.stats
        )
