# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace

import numpy as np
import pytest
import torch

from vllm.forward_context import DPMetadata, ForwardContext, override_forward_context
from vllm.model_executor.layers.fused_moe.spec_pruning import (
    MAX_ROWS,
    PruningPolicy,
    SpecPruner,
    prune_routes,
    verification_usage,
)

POLICY = PruningPolicy(usage=[1, 0.875, 0.75, 0.25], mode="prune")


def test_depth_uses_real_drafts_and_protects_prefill_ar_and_padding():
    usage = verification_usage(
        POLICY,
        15,
        np.array([4, 3, 1, 4, 2]),
        np.array([3, 2, 0, 3, 1]),
        np.array([False, False, False, True, False]),
    )
    assert usage.tolist() == [
        -1,
        -1,
        0.75,
        0.25,
        -1,
        -1,
        0.75,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -2,
    ]


def test_prune_lowest_usage_times_weight_and_respect_global_budget():
    # Five rows give two deletions. Row 3 has a higher weight but lower use.
    ids = torch.arange(8, dtype=torch.int32).repeat(6, 1)
    weights = torch.tensor([0.01, 0.14, 0.14, 0.15, 0.14, 0.14, 0.14, 0.14]).repeat(
        6, 1
    )
    weights[3, 0] = 0.02
    usage = torch.tensor([-1, -1, 0.75, 0.25, 0.75, -2.0])
    stats = torch.zeros(3, dtype=torch.long)
    out, scales = prune_routes(ids, weights, usage, 0, POLICY, stats)
    assert stats.tolist() == [40, 2, 2]
    assert (out == -1).nonzero().tolist() == [[2, 0], [3, 0]]
    assert torch.equal(scales, weights.masked_fill(out == -1, 0))
    assert torch.equal(ids, torch.arange(8, dtype=torch.int32).repeat(6, 1))
    assert weights[3, 0] == 0.02
    baseline, original = prune_routes(
        ids, weights, usage, 0, replace(POLICY, mode="shadow"), stats
    )
    assert baseline is ids and original is weights
    assert stats.tolist() == [80, 4, 4]


@pytest.mark.parametrize("max_weight,expected", [(0.05, 1), (0.1, 2)])
def test_token_budget_is_shared_across_overloaded_ranks(max_weight, expected):
    ids = torch.tensor([[0, 16, 1, 17, 2, 18, 3, 19]], dtype=torch.int32).repeat(8, 1)
    weights = torch.tensor([[0.04, 0.04, 0.12, 0.12, 0.14, 0.16, 0.18, 0.2]]).repeat(
        8, 1
    )
    policy = replace(POLICY, max_weight=max_weight, drop_percent=25)
    removed = torch.zeros_like(ids, dtype=torch.bool)
    for rank in range(8):
        stats = torch.zeros(3, dtype=torch.long)
        out, _ = prune_routes(ids, weights, torch.ones(8), rank, policy, stats)
        drop = out == -1
        assert (ids[drop] // 16 == rank).all()
        removed |= drop
    assert (removed.sum(1) == expected).all()
    assert (weights.masked_fill(~removed, 0).sum(1) <= max_weight).all()


def test_dummy_rank_participates_once_and_recomputes_layer_load():
    pruner = SpecPruner(POLICY, 0, torch.device("cpu"))
    metadata = DPMetadata(torch.tensor([1, 4, 1, 1, 1, 1, 1, 1]))
    context = ForwardContext({}, {}, {}, dp_metadata=metadata)
    hidden = torch.empty(1, 16)
    with override_forward_context(context), metadata.sp_local_sizes(1):
        pruner.begin_step(None)
        local = pruner.local_usage(hidden)
        assert local is not None and local.tolist() == [-2]
        pruner.global_usage = torch.tensor([-2, -1, -1, 0.75, 0.25] + [-2.0] * 6)
        assert pruner.local_usage(hidden) is None
        ids = torch.arange(8, dtype=torch.int32).repeat(11, 1)
        weights = torch.tensor([0.01] + [0.14] * 7).repeat(11, 1)
        first, _ = pruner.apply(ids, weights)
        assert (first == -1).nonzero().tolist() == [[4, 0]]
        # The next layer moves all assignments to rank 1.
        second, _ = pruner.apply(ids + 16, weights)
        assert torch.equal(second, ids + 16)
        pruner.end_step()
        assert pruner.local_usage(hidden) is None
        pruner.begin_step(None)
        assert pruner.local_usage(hidden) is not None


def test_large_remote_prefill_bypasses_on_all_ranks():
    metadata = DPMetadata(torch.tensor([MAX_ROWS] + [1] * 7))
    context = ForwardContext({}, {}, {}, dp_metadata=metadata)
    with override_forward_context(context), metadata.sp_local_sizes(1):
        for rank, rows in enumerate(metadata.num_tokens_across_dp_cpu.tolist()):
            pruner = SpecPruner(POLICY, rank, torch.device("cpu"))
            pruner.begin_step(None)
            assert pruner.local_usage(torch.empty(rows, 16)) is None
            assert pruner.oversized_forwards == 1


@pytest.mark.parametrize("usage", [[1], [1, 1.01], [1, 0.2, 0.3], [1, float("nan")]])
def test_reject_invalid_usage(usage):
    with pytest.raises(ValueError, match="usage"):
        PruningPolicy(usage=usage)
