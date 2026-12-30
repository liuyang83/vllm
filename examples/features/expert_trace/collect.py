# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Collect Qwen3 BF16 MoE traces from JSONL chat prompts on one GPU node."""

import argparse
import json
import multiprocessing as mp
import os
from itertools import islice
from pathlib import Path
from time import perf_counter

from trace_store import check_run, records


def run(rank, args, port, barrier):
    os.environ.update(
        VLLM_DP_RANK=str(rank),
        VLLM_DP_RANK_LOCAL=str(rank),
        VLLM_DP_SIZE=str(args.dp),
        VLLM_DP_MASTER_IP="127.0.0.1",
        VLLM_DP_MASTER_PORT=str(port),
        VLLM_ROCM_USE_AITER_MOE="0",
    )
    import torch

    import vllm
    from vllm import LLM, SamplingParams

    root = args.output / f"rank-{rank}"
    root.mkdir()
    with args.input.open() as f:
        data = [json.loads(line) for line in islice(f, rank, args.count, args.dp)]
    local_batch = args.batch // args.dp
    spec = None
    if args.depth:
        spec = dict(
            method="eagle3", model=args.draft, num_speculative_tokens=args.depth
        )
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        enforce_eager=True,
        tensor_parallel_size=1,
        enable_expert_parallel=args.dp > 1,
        all2all_backend="allgather_reducescatter",
        moe_backend="triton",
        enable_prefix_caching=False,
        async_scheduling=False,
        worker_cls="trace_worker.TraceWorker",
        speculative_config=spec,
        max_model_len=args.max_length,
        max_num_seqs=local_batch,
        max_num_batched_tokens=args.capacity,
        seed=0,
    )
    params = SamplingParams(
        temperature=0,
        max_tokens=args.tokens,
        ignore_eos=args.ignore_eos,
        detokenize=False,
    )
    (device,) = llm.collective_rpc(
        "start_trace",
        args=(
            str(root),
            args.precision,
            args.layers,
            rank,
            args.dp,
            args.batch,
            args.depth,
        ),
    )
    barrier.wait()
    started = perf_counter()
    with (root / "requests.jsonl").open("w") as f:
        for start in range(0, len(data), local_batch):
            group = data[start : start + local_batch]
            messages = [
                r["messages"]
                if "messages" in r
                else [{"role": "user", "content": r["prompt"]}]
                for r in group
            ]
            # Worker batches carry internal IDs, while RequestOutput uses public IDs.
            request_ids = llm.enqueue_chat(messages, params, use_tqdm=False)
            outputs = llm.wait_for_completion(use_tqdm=False)
            for j, (record, request, out) in enumerate(
                zip(group, request_ids, outputs, strict=True)
            ):
                result = out.outputs[0]
                if len(result.token_ids) == 0 or result.finish_reason not in (
                    "stop",
                    "length",
                ):
                    raise RuntimeError(
                        f"Failed request {request}: {result.finish_reason}"
                    )
                print(
                    json.dumps(
                        dict(
                            request=request,
                            external_id=out.request_id,
                            source_index=(start + j) * args.dp + rank,
                            prompt_id=record.get("id"),
                            workload=record.get("workload"),
                            prompt=out.prompt_token_ids,
                            output=list(result.token_ids),
                            finish_reason=result.finish_reason,
                        )
                    ),
                    file=f,
                )
            f.flush()
            barrier.wait()
    (counters,) = llm.collective_rpc("finish_trace")
    barrier.wait()
    info = dict(
        device=device,
        torch=torch.__version__,
        vllm=vllm.__version__,
        hip=torch.version.hip,
        cuda=torch.version.cuda,
        **counters,
        elapsed_seconds=perf_counter() - started,
        requests=len(data),
    )
    (root / "stats.json").write_text(json.dumps(info))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", choices=["30b", "235b"], default="235b")
    parser.add_argument("--model")
    parser.add_argument("--draft")
    parser.add_argument("--dp", type=int, choices=[1, 2, 4, 8], default=8)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=384)
    parser.add_argument("--capacity", type=int, default=4096)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument(
        "--precision", choices=["float16", "float32"], default="float16"
    )
    parser.add_argument(
        "--ignore-eos", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--decode-only",
        action="store_true",
        default=True,
        help="Retained for compatibility. Only full decode batches are recorded.",
    )
    parser.add_argument("--defer-validation", action="store_true")
    args = parser.parse_args()
    if args.batch <= 0 or args.batch % args.dp or args.depth < 0 or args.tokens < 1:
        parser.error("Require positive batch divisible by DP, depth>=0, tokens>=1")
    if args.tokens + args.depth >= args.max_length:
        parser.error("Leave room for the prompt in --max-length")
    if args.capacity < (args.batch // args.dp) * (args.depth + 1):
        parser.error("Increase --capacity to fit one local verify batch")
    args.layers = 48 if args.size == "30b" else 94
    name = (
        "Qwen3-" + ("30B-A3B" if args.size == "30b" else "235B-A22B") + "-Instruct-2507"
    )
    args.model = args.model or "Qwen/" + name
    args.draft = args.draft or "RedHatAI/" + name + "-speculator.eagle3"
    count = 0
    for record in records(args.input):
        if not isinstance(record, dict):
            parser.error(f"Expected a JSON object on line {count + 1}")
        if "messages" in record:
            messages = record["messages"]
            if (
                not isinstance(messages, list)
                or not messages
                or not all(
                    isinstance(m, dict) and "role" in m and "content" in m
                    for m in messages
                )
            ):
                parser.error(f"Invalid messages on line {count + 1}")
        elif not isinstance(record.get("prompt"), str) or not record["prompt"].strip():
            parser.error(f"Expected a nonempty prompt on line {count + 1}")
        count += 1
    if count < args.batch:
        parser.error("Need at least one full --batch of input records")
    args.skipped_tail = count % args.batch
    args.count = count - args.skipped_tail
    if args.skipped_tail:
        print(f"Skipping {args.skipped_tail} trailing requests outside full batches")
    args.schema_version = 3
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2)
    )
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH", "")]
    )
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from torch.multiprocessing import spawn

    from vllm.utils.network_utils import get_open_port

    barrier = mp.get_context("spawn").Barrier(args.dp, timeout=3600)
    spawn(run, args=(args, get_open_port(), barrier), nprocs=args.dp)
    check_run(args.output, validate_routes=not args.defer_validation)


if __name__ == "__main__":
    main()
