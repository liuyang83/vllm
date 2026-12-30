# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Emit --additional-config JSON for SpecPruningWorker from a calibration split.

Use the same target, draft and depth as the run. After trace_store.py validates
the calibration split, this reads the events without loading the routing arrays.
Use --weight-only for the depth ablation. Compare three otherwise identical
TP1/DP8/EP8 Qwen3 BF16 EAGLE-3 runs with linear placement and the following flags:

    --enforce-eager --no-async-scheduling --all2all-backend allgather_reducescatter
    --moe-backend flashinfer_cutedsl

Use the standard worker for baseline. For shadow (measure overhead) and prune
(apply decisions), additionally pass:

    --worker-cls vllm.v1.worker.spec_pruning_worker.SpecPruningWorker
    --additional-config '<JSON emitted by this script for the selected mode>'

The defaults are capacity_percent=110 (of mean rank load), drop_percent=5
(upper bound across ranks), max_weight=0.10 (per token). For offline LLM runs,
read llm.collective_rpc("pruning_stats", kwargs={"reset": True}) between windows.
"""

import argparse
import json
from pathlib import Path

from trace_store import records


def survival(root: Path) -> list[float]:
    config = json.loads((root / "config.json").read_text())
    depth = config["depth"]
    if (
        config.get("schema_version") != 3
        or depth < 1
        or not (root / "VERIFIED").is_file()
    ):
        raise ValueError("Expected a verified, full-decode v3 speculative trace")
    counts = [0] * (depth + 1)
    for rank in range(config["dp"]):
        directory = root / f"rank-{rank}"
        stats = json.loads((directory / "stats.json").read_text())
        before = sum(counts)
        for shard in sorted(directory.glob("[0-9]*/events.jsonl")):
            for event in records(shard):
                accepted = event["accepted"]
                if (
                    event["prefill"]
                    or event["count"] != depth + 1
                    or not 0 <= accepted <= depth
                ):
                    raise ValueError(f"Unexpected verification event in {shard}")
                counts[accepted] += 1
        if (
            sum(counts) == before
            or (sum(counts) - before) * (depth + 1) != stats["copied_rows"]
        ):
            raise ValueError(f"Incomplete calibration events in {directory}")
    total = sum(counts)
    return [sum(counts[j:]) / total for j in range(depth + 1)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mode", choices=["shadow", "prune"], default="shadow")
    parser.add_argument("--weight-only", action="store_true")
    args = parser.parse_args()
    usage = survival(args.directory)
    if args.weight_only:
        usage = [1.0] * len(usage)
    print(json.dumps({"spec_pruning": {"mode": args.mode, "usage": usage}}))
