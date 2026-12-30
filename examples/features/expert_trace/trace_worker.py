# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import torch
from trace_store import Shards

from vllm.distributed.parallel_state import get_dp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fused_moe.layer import MoERunner
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsCapturer,
)
from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.gpu.model_runner import BatchReqState, GPUModelRunner
from vllm.v1.worker.gpu_worker import Worker


def standard_decode(state: BatchReqState | None, local_batch: int, q: int) -> bool:
    """Use actual input roles and per-request draft lengths, including AR."""
    if state is None or state.has_prefill or len(state.req_ids) != local_batch:
        return False
    if (
        state.num_tokens != local_batch * q
        or not (state.num_scheduled_tokens == q).all()
    ):
        return False
    drafts = state.num_draft_tokens_np
    return q == 1 if drafts is None else bool((drafts == q - 1).all())


class TraceRunner(GPUModelRunner):
    on_batch = None

    def gather_batch_req_state(self, scheduler_output, dummy_run):
        state, uniform = super().gather_batch_req_state(scheduler_output, dummy_run)
        # This point runs once on every participating rank, including dummy runs.
        if self.on_batch is not None:
            self.on_batch(state)
        return state, uniform


class TraceOutput(AsyncModelRunnerOutput):
    """Use the executor's normal completion point, including wrapped GPU outputs."""

    def __init__(self, output, on_ready):
        self.output = output
        self.on_ready = on_ready

    def get_output(self):
        result = self.output.get_output()
        self.on_ready(result)
        return result

    def get_kv_connector_output(self):
        return self.output.get_kv_connector_output()


class Slot:
    def __init__(self, ids, precision):
        self.device = (
            ids,
            torch.empty_like(ids, dtype=getattr(torch, precision)),
            torch.empty((len(ids), 2), dtype=torch.long, device=ids.device),
        )
        self.host = tuple(
            torch.empty_like(x, device="cpu", pin_memory=True) for x in self.device
        )
        self.done = torch.cuda.Event()
        self.pending = None

    def transfer(self, batch, stream):
        n = batch.num_tokens
        tokens = self.device[2]
        tokens[:n, 0].copy_(batch.positions[:n])
        tokens[:n, 1].copy_(batch.input_ids[:n])
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for dst, src in zip(self.host, self.device):
                dst[:n].copy_(src[:n], non_blocking=True)
            self.done.record(stream)

    def write(self, store, spans, n):
        self.done.synchronize()
        ids, weights, tokens = (x[:n].numpy() for x in self.host)
        store.append(ids, weights, tokens, spans)


class TraceWorker(Worker):
    active = False
    tracing = False

    def _make_model_runner(self):
        return TraceRunner(self.vllm_config, self.device)

    @torch.inference_mode()
    def start_trace(self, directory, precision, layers, rank, dp, batch, depth):
        config = self.vllm_config
        parallel = config.parallel_config
        if (
            parallel.enable_eplb
            or parallel.tensor_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.expert_placement_strategy != "linear"
            or not config.model_config.enforce_eager
            or parallel.data_parallel_rank != rank
            or parallel.data_parallel_size != dp
            or (dp > 1 and not parallel.enable_expert_parallel)
            or config.scheduler_config.async_scheduling
        ):
            raise ValueError("Trace worker configuration or DP rank mismatch")
        self.local_batch = batch // dp
        self.q = depth + 1
        self.local_count = self.local_batch * self.q
        self.dp = dp
        with torch.inference_mode(False):
            self.vote = torch.empty(1, dtype=torch.int32, device="cpu")
        self.layout = RoutedExpertsCapturer(self.local_count, config)
        if (
            self.layout.shape_per_token != (layers, 8)
            or config.model_config.get_num_experts() != 128
        ):
            raise ValueError("Expected Qwen3 30B or 235B top-8/128")
        self.layers = layers
        ids = self.layout.device_buffer
        self.slots = [Slot(ids, precision), Slot(torch.empty_like(ids), precision)]
        self.copy_stream = torch.cuda.Stream()
        self.store = Shards(
            Path(directory), layers, precision, max(8192, self.local_count)
        )
        self.writer = ThreadPoolExecutor(max_workers=1)
        self.step = -1
        self.wait_seconds = 0.0
        self.copied_rows = 0
        self.spans = []
        self.routers = {}
        for module in self.model_runner.get_model().modules():
            if isinstance(module, MoERunner):
                if module._quant_method.is_monolithic or not isinstance(
                    module.router, BaseRouter
                ):
                    raise RuntimeError("Trace requires the modular Triton MoE backend")
                if module.layer_id in self.routers:
                    raise RuntimeError(f"Duplicate MoE layer {module.layer_id}")
                if not hasattr(module.router, "trace_fn"):
                    raise RuntimeError("Install vLLM from the expert trace branch")
                self.routers[module.layer_id] = module.router
        if sorted(self.routers) != list(range(layers)):
            raise RuntimeError("Incomplete Qwen3 MoE router coverage")
        for layer, router in self.routers.items():
            router.trace_fn = partial(self.capture_routes, layer)
        self.step_log = (Path(directory) / "steps.jsonl").open("x")
        self.model_runner.on_batch = self.begin_step
        self.tracing = True
        return torch.cuda.get_device_name()

    def begin_step(self, state):
        self.step += 1
        valid = standard_decode(state, self.local_batch, self.q)
        if self.dp > 1:
            # A remote prefill can have the same row count as a decode batch.
            self.vote.fill_(int(valid))
            get_dp_group().cpu_all_reduce_(self.vote)
            valid = int(self.vote[0]) == self.dp
        self.active = valid
        if not valid:
            print("null", file=self.step_log)
            return
        self.slot = self.slots[(self.copied_rows // self.local_count) % 2]
        if self.slot.pending is not None:
            start = perf_counter()
            self.slot.pending.result()
            self.wait_seconds += perf_counter() - start
        self.seen = set()

    def capture_routes(self, layer, ids, weights):
        if not self.active:
            return
        if layer in self.seen or ids.shape != weights.shape or ids.shape[1:] != (8,):
            raise RuntimeError("Repeated layer or misaligned top-k")
        # Modular TP1 routes local rows. Only a pre-router gather needs slicing.
        if len(ids) != self.local_count:
            ctx = get_forward_context()
            ids = self.layout.restore_rows(ids, ctx)
            weights = self.layout.restore_rows(weights, ctx)
        if len(ids) != self.local_count or ids.shape != weights.shape:
            raise RuntimeError("Unexpected local routing layout")
        self.seen.add(layer)
        self.slot.device[0][: self.local_count, layer].copy_(ids)
        self.slot.device[1][: self.local_count, layer].copy_(weights)

    @torch.inference_mode()
    def execute_model(self, scheduler_output):
        if not self.tracing or not scheduler_output.total_num_scheduled_tokens:
            return super().execute_model(scheduler_output)
        if self.spans:
            raise RuntimeError("Previous batch was not sampled")
        try:
            result = super().execute_model(scheduler_output)
            if not self.active:
                return result
        finally:
            self.active = False
        state = self.model_runner.execute_model_state
        batch = state.input_batch
        if len(self.seen) != self.layers or batch.num_tokens != self.local_count:
            raise RuntimeError("Incomplete MoE capture")
        offsets = batch.query_start_loc_np[: batch.num_reqs + 1].tolist()
        if batch.has_prefill or offsets != list(range(0, self.local_count + 1, self.q)):
            raise RuntimeError("Decode layout changed after batch selection")
        self.spans = [
            dict(
                request=req,
                step=self.step,
                source_row=offsets[i],
                count=offsets[i + 1] - offsets[i],
                prefill=False,
            )
            for i, req in enumerate(batch.req_ids)
        ]
        # The existing DP synchronization already produced these lengths on CPU.
        dp_tokens = (
            state.dp_sync_state.num_tokens_across_dp.tolist()
            if state.dp_sync_state is not None
            else [batch.num_tokens]
        )
        print(json.dumps(dict(dp_tokens=dp_tokens, prefill=0)), file=self.step_log)
        self.slot.transfer(batch, self.copy_stream)
        self.copied_rows += batch.num_tokens
        return result

    def sample_tokens(self, grammar_output):
        output = super().sample_tokens(grammar_output)
        if not self.tracing or not self.spans:
            return output
        if isinstance(output, AsyncModelRunnerOutput):
            return TraceOutput(output, self.save_sampled)
        self.save_sampled(output)
        return output

    def save_sampled(self, output: ModelRunnerOutput):
        if [s["request"] for s in self.spans] != output.req_ids:
            raise RuntimeError("Sampler reordered requests")
        for event, sampled in zip(self.spans, output.sampled_token_ids, strict=True):
            if not 1 <= len(sampled) <= self.q:
                raise RuntimeError("Invalid decode sample length")
            # The scheduler may truncate its list at EOS after get_output returns.
            event["sampled"] = list(sampled)
            event["accepted"] = len(sampled) - 1
        self.slot.pending = self.writer.submit(
            self.slot.write, self.store, self.spans, self.local_count
        )
        self.spans = []

    def finish_trace(self):
        self.tracing = False
        self.model_runner.on_batch = None
        if self.spans:
            raise RuntimeError("Last batch was not sampled")
        for router in self.routers.values():
            router.trace_fn = None
        self.step_log.close()
        self.writer.shutdown()
        for slot in self.slots:
            if slot.pending is not None:
                slot.pending.result()
        self.store.close()
        return dict(
            steps=self.step + 1,
            captured_steps=self.copied_rows // self.local_count,
            copied_rows=self.copied_rows,
            buffer_wait_seconds=self.wait_seconds,
        )
