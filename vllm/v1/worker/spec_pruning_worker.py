# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in eager Qwen3 EP8 worker for speculative verification experiments."""

import torch

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import MoERunner
from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm90_moe import (
    FlashInferCuteDSLSm90Experts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
)
from vllm.model_executor.layers.fused_moe.spec_pruning import PruningPolicy, SpecPruner
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)


def _policy(config: VllmConfig) -> PruningPolicy:
    parallel = config.parallel_config
    model = config.model_config
    spec = config.speculative_config
    if (
        parallel.data_parallel_size != 8
        or not parallel.enable_expert_parallel
        or parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.all2all_backend != "allgather_reducescatter"
        or parallel.expert_placement_strategy != "linear"
        or parallel.enable_eplb
        or parallel.enable_elastic_ep
        or parallel.use_ubatching
    ):
        raise ValueError(
            "Pruning requires static TP1/PP1/DP8/EP8, linear AG/RS, no DBO"
        )
    if (
        model.hf_text_config.model_type != "qwen3_moe"
        or model.get_num_experts() != 128
        or model.get_num_experts_per_tok() != 8
        or model.dtype != torch.bfloat16
        or model.quantization is not None
        or not model.enforce_eager
        or config.scheduler_config.async_scheduling
        or config.lora_config is not None
    ):
        raise ValueError("Use synchronous eager Qwen3 BF16 top-8/128 without LoRA")
    if (
        spec is None
        or spec.method != "eagle3"
        or spec.enable_adaptive_verification
        or spec.parallel_drafting
    ):
        raise ValueError("Pruning requires linear EAGLE-3 verification")
    extra = config.additional_config
    if not isinstance(extra, dict) or "spec_pruning" not in extra:
        raise ValueError("Set spec_pruning in --additional-config, including usage")
    policy = PruningPolicy(**extra["spec_pruning"])
    if len(policy.usage) != spec.num_speculative_tokens + 1:
        raise ValueError("Supply one usage probability per position, including root")
    return policy


class SpecPruningRunner(GPUModelRunner):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        policy = _policy(vllm_config)
        super().__init__(vllm_config, device)
        self.pruner = SpecPruner(policy, self.dp_rank, device)

    def load_model(self, *args, **kwargs):
        super().load_model(*args, **kwargs)
        layers = set()
        for module in self.get_model().modules():
            if not isinstance(module, MoERunner):
                continue
            kernel = module.routed_experts.quant_method.moe_kernel
            if (
                kernel is None
                or not isinstance(
                    kernel.prepare_finalize, MoEPrepareAndFinalizeNaiveDPEPModular
                )
                or not isinstance(
                    kernel.fused_experts, (FlashInferCuteDSLSm90Experts, TritonExperts)
                )
                or module.moe_config.num_local_experts != 16
                or module.moe_config.ep_rank != self.dp_rank
            ):
                raise ValueError(
                    "Expected AG/RS with SM90 CuTe-DSL or Triton and 16 local experts"
                )
            kernel.prepare_finalize.spec_pruner = self.pruner
            layers.add(module.layer_id)
        expected = self.model_config.get_num_layers(self.parallel_config)
        if layers != set(range(expected)):
            raise ValueError("Incomplete target MoE layer coverage")
        logger.info(
            "Qwen3 EP8 pruning on %d target layers: %s", expected, self.pruner.policy
        )

    def gather_batch_req_state(self, scheduler_output, dummy_run):
        batch, uniform = super().gather_batch_req_state(scheduler_output, dummy_run)
        self.pruner.begin_step(batch)
        return batch, uniform

    def execute_model(self, *args, **kwargs):
        try:
            return super().execute_model(*args, **kwargs)
        finally:
            self.pruner.end_step()


class SpecPruningWorker(Worker):  # unref: ignore[unused-class]
    """Loaded by qualified name via --worker-cls."""

    def _make_model_runner(self) -> SpecPruningRunner:
        return SpecPruningRunner(self.vllm_config, self.device)

    @torch.inference_mode()
    def pruning_stats(  # unref: ignore[unused-method]
        self, reset: bool = False
    ) -> dict:
        """Read rank-local counters via collective_rpc outside timed windows."""
        runner = self.model_runner
        assert isinstance(runner, SpecPruningRunner)
        pruner = runner.pruner
        load, quota, selected = pruner.stats.tolist()
        result = dict(
            rank=pruner.rank,
            mode=pruner.policy.mode,
            assignments=load,
            quota=quota,
            selected=selected,
            dropped=selected if pruner.policy.mode == "prune" else 0,
            oversized_forwards=pruner.oversized_forwards,
        )
        if reset:
            pruner.stats.zero_()
            pruner.oversized_forwards = 0
        return result
