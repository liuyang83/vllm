# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-writer shards. Each request visit owns a consecutive range of rows."""

import json
import zlib
from pathlib import Path

import numpy as np


def records(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


class Shards:
    def __init__(self, root: Path, layers: int, precision: str, limit=8192):
        self.root = root
        self.limit = limit
        self.layers = layers
        self.rows = 0
        self.part = 0
        self.events = []
        self.ranges = {}
        self.ids = np.empty((limit, layers, 8), dtype=np.uint8)
        self.weights = np.empty(self.ids.shape, dtype=precision)
        self.tokens = np.empty((limit, 2), dtype=np.int64)

    def append(self, ids, weights, tokens, events):
        n = len(ids)
        if ids.shape != (n, self.layers, 8) or weights.shape != ids.shape:
            raise ValueError("Incomplete route data")
        if tokens.shape != (n, 2) or sum(e["count"] for e in events) != n:
            raise ValueError("Token offsets disagree with router rows")
        if n > self.limit or ids.min() < 0 or ids.max() >= 128:
            raise ValueError("Invalid chunk size or expert ID")
        if self.rows + n > self.limit:
            self.flush()
        dest = slice(self.rows, self.rows + n)
        self.ids[dest] = ids
        self.weights[dest] = weights
        self.tokens[dest] = tokens
        for event in events:
            bounds = self.ranges.setdefault(event["request"], [self.part, self.part])
            bounds[1] = self.part
            self.events.append(dict(event, start=self.rows))
            self.rows += event["count"]
        if self.rows == self.limit:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        path = self.root / f"{self.part:06}.tmp"
        path.mkdir()
        checksums = {}
        for name, data in (
            ("ids", self.ids),
            ("weights", self.weights),
            ("tokens", self.tokens),
        ):
            rows = data[: self.rows]
            checksums[name] = zlib.crc32(rows)
            np.save(path / name, rows, allow_pickle=False)
        (path / "crc32.json").write_text(json.dumps(checksums))
        with (path / "events.jsonl").open("w") as f:
            for event in self.events:
                print(json.dumps(event, separators=(",", ":")), file=f)
        path.rename(path.with_suffix(""))
        self.part += 1
        self.rows = 0
        self.events.clear()

    def close(self):
        self.flush()
        (self.root / "index.json").write_text(json.dumps(self.ranges))


def visits(root, request=None, validate=False, *, precision=None, require_crc=False):
    """Yield events and memory-mapped views of [position, token], IDs and weights."""
    if request is None:
        paths = sorted(root.glob("[0-9]*"))
    else:
        index = json.loads((root / "index.json").read_text())
        first, last = index.get(request, (0, -1))
        paths = [root / f"{part:06}" for part in range(first, last + 1)]
    for path in paths:
        if path.suffix:
            raise ValueError(f"Unfinished shard {path}")
        tokens, ids, weights = [
            np.load(path / (key + ".npy"), mmap_mode="r")
            for key in ("tokens", "ids", "weights")
        ]
        if validate:
            if (
                ids.shape != weights.shape
                or tokens.shape != (len(ids), 2)
                or ids.dtype != np.uint8
                or tokens.dtype != np.int64
                or (precision is not None and weights.dtype != np.dtype(precision))
            ):
                raise ValueError(f"Invalid array dimensions or dtype in {path}")
            checksum_file = path / "crc32.json"
            if require_crc or checksum_file.exists():
                checksums = json.loads(checksum_file.read_text())
                for name, data in (
                    ("tokens", tokens),
                    ("ids", ids),
                    ("weights", weights),
                ):
                    if zlib.crc32(data) != checksums[name]:
                        raise ValueError(f"Checksum mismatch for {name} in {path}")
            if (
                ids.max() >= 128
                or (np.diff(np.sort(ids, axis=-1), axis=-1) == 0).any()
                or weights.min() < 0
                or not np.allclose(weights.sum(-1, dtype=np.float32), 1, atol=0.005)
            ):
                raise ValueError(f"Corrupt top-k in {path}")
        offset = 0
        for event in records(path / "events.jsonl"):
            start = event["start"]
            if start != offset or not 0 < event["count"] <= len(tokens) - offset:
                raise ValueError(f"Invalid event offsets in {path}")
            offset += event["count"]
            if request is None or request == event["request"]:
                event["shard"] = path.name
                yield (
                    event,
                    tokens[start:offset],
                    ids[start:offset],
                    weights[start:offset],
                )
        if offset != len(tokens):
            raise ValueError(f"Missing event rows in {path}")


def verify(
    root,
    layers,
    decode_only,
    *,
    expected=None,
    precision=None,
    depth=None,
    batch=None,
    cohorts=None,
):
    outputs = {}
    cursor = {}
    for r in records(root / "requests.jsonl"):
        key = r["request"]
        if key in outputs or not r["output"]:
            raise ValueError(f"Duplicate or empty request {key}")
        outputs[key] = r
        cursor[key] = len(r["prompt"]) if decode_only else 0
    previous = {}
    ranges = {}
    last_step = -1
    source_end = 0
    if expected is not None:
        observed = np.zeros_like(expected)
    rows = 0
    for event, tokens, ids, _ in visits(
        root, validate=True, precision=precision, require_crc=expected is not None
    ):
        key = event["request"]
        step = event["step"]
        if step < 0 or step < last_step:
            raise ValueError(f"Invalid step order {event}")
        if step != last_step:
            source_end = 0
            last_step = step
        source = event["source_row"]
        if source < source_end or (
            (batch is not None or not decode_only) and source != source_end
        ):
            raise ValueError(f"Invalid source offset {event}")
        source_end = source + len(tokens)
        if expected is not None:
            if step >= len(expected) or source_end > expected[step, 0]:
                raise ValueError(f"Rows outside the scheduled batch {event}")
            observed[step, int(event["prefill"])] += len(tokens)
        part = int(event["shard"])
        ranges.setdefault(key, [part, part])[1] = part
        request = outputs[key]
        pos = int(tokens[0, 0])
        if batch is not None:
            if event["prefill"] or len(tokens) != depth + 1:
                raise ValueError(f"Nonstandard decode row {event}")
            cohort = request["source_index"] // batch
            if cohorts[step] not in (-1, cohort):
                raise ValueError(f"Different input batches at step {step}")
            cohorts[step] = cohort
            # A skipped forward can advance a request before its next recorded root.
            if key not in previous or step > previous[key] + 1:
                if pos < cursor[key]:
                    raise ValueError(f"Overlapping accepted prefixes for {key}")
                cursor[key] = pos
        if (
            ids.shape[1:] != (layers, 8)
            or pos != cursor[key]
            or not np.array_equal(tokens[:, 0], np.arange(pos, pos + len(tokens)))
            or step == previous.get(key)
        ):
            raise ValueError(f"Invalid row order or layer count {event}")
        previous[key] = step
        prompt, output = request["prompt"], request["output"]
        sampled = event["sampled"]
        if event["prefill"]:
            cursor[key] += len(tokens)
            if (
                decode_only
                or event["accepted"] != 0
                or tokens[:, 1].tolist() != prompt[pos : cursor[key]]
                or len(sampled) != int(cursor[key] == len(prompt))
            ):
                raise ValueError(f"Prompt mismatch {event}")
            start = 0
        else:
            accepted = event["accepted"]
            index = pos - len(prompt)
            if (
                not 0 <= accepted < len(tokens)
                or (depth is not None and len(tokens) > depth + 1)
                or len(sampled) != accepted + 1
                or not 0 <= index < len(output) - 1
                or tokens[0, 1] != output[index]
                or tokens[1 : accepted + 1, 1].tolist() != sampled[:accepted]
            ):
                raise ValueError(f"Root or accepted prefix mismatch {event}")
            start = index + 1
            cursor[key] += len(sampled)
        committed = output[start : start + len(sampled)]
        if committed != sampled[: len(committed)]:
            raise ValueError(f"Committed output mismatch {event}")
        rows += len(tokens)
    if expected is not None:
        decode = expected[:, 0] - expected[:, 1]
        prefill = 0 if decode_only else expected[:, 1]
        if (observed[:, 0] != decode).any() or (observed[:, 1] != prefill).any():
            raise ValueError(f"Missing or duplicate forward rows in {root}")
    for key, r in outputs.items():
        end = len(r["prompt"]) + len(r["output"]) - 1
        if batch is None and cursor[key] < end:
            raise ValueError(f"Incomplete trace for {key}")
    if json.loads((root / "index.json").read_text()) != ranges:
        raise ValueError("Request index disagrees with stored events")
    return rows


def step_counts(directories, steps):
    """Check the per-forward DP agreement and distinguish dummy participation."""
    dp = len(directories)
    counts = np.zeros((dp, steps, 2), dtype=np.int64)
    streams = [records(path / "steps.jsonl") for path in directories]
    seen = 0
    for i, group in enumerate(zip(*streams, strict=True)):
        if i >= steps:
            raise ValueError(f"Unexpected extra step {i}")
        agreed = None
        for rank, entry in enumerate(group):
            if entry is None:
                continue
            sizes = entry["dp_tokens"]
            if len(sizes) != dp or (agreed is not None and sizes != agreed):
                raise ValueError(f"DP token counts disagree at step {i}")
            agreed = sizes
            if not 0 <= entry["prefill"] <= sizes[rank] or sizes[rank] == 0:
                raise ValueError(f"Invalid lengths at step {i}, rank {rank}")
            counts[rank, i] = sizes[rank], entry["prefill"]
        seen += 1
    if seen != steps:
        raise ValueError("Incomplete forward metadata")
    return counts


def decode_windows(cohorts, config, warmup, length):
    """Select the first uninterrupted fixed-membership window per complete batch."""
    batch = config["batch"]
    q = config["depth"] + 1

    windows = {}
    streak = 0
    longest = 0
    for step, group in enumerate(cohorts.tolist()):
        if group < 0:
            streak = 0
            continue
        if step and group != cohorts[step - 1]:
            streak = 0
        streak += 1
        longest = max(longest, streak)
        if streak == warmup + length:
            windows.setdefault(group, [step + 1 - length, step + 1])
    missing = sorted(set(range(config["count"] // batch)) - windows.keys())
    if missing or not windows:
        raise ValueError(
            f"No complete decode window for batches {missing}. "
            f"longest eligible run: {longest}, required: {warmup + length}"
        )
    return dict(batch=batch, q=q, warmup=warmup, steps=length, windows=windows)


def check_run(root, validate_routes=True, *, window_steps=0, warmup=8):
    (root / "VERIFIED").unlink(missing_ok=True)
    (root / "decode_windows.json").unlink(missing_ok=True)
    config = json.loads((root / "config.json").read_text())
    directories = [root / f"rank-{i}" for i in range(config["dp"])]
    schema = config.get("schema_version", 1)
    if schema not in (1, 2, 3):
        raise ValueError(f"Unsupported trace schema {schema}")
    steps = set()
    recorded = set()
    for rank, directory in enumerate(directories):
        stats = json.loads((directory / "stats.json").read_text())
        steps.add(stats["steps"])
        if schema == 3:
            recorded.add((stats["captured_steps"], stats["copied_rows"]))
        indices = [r["source_index"] for r in records(directory / "requests.jsonl")]
        if len(indices) != stats["requests"] or indices != list(
            range(rank, config["count"], config["dp"])
        ):
            raise ValueError(f"Incomplete requests on rank {rank}")
    if len(steps) != 1 or config["count"] < len(directories):
        raise ValueError("Rank totals disagree")
    counts = None
    batch = None
    cohorts = None
    if schema >= 2:
        counts = step_counts(directories, steps.pop())
    if schema == 3:
        batch = config["batch"]
        if (
            not config["decode_only"]
            or batch <= 0
            or batch % len(directories)
            or config["count"] % batch
        ):
            raise ValueError("Invalid fixed decode configuration")
        local_rows = batch // len(directories) * (config["depth"] + 1)
        selected = counts[:, :, 0] != 0
        if (
            counts[:, :, 1].any()
            or (selected != selected[0]).any()
            or (counts[:, :, 0][selected] != local_rows).any()
        ):
            raise ValueError("Nonstandard batch or inconsistent rank selection")
        if not selected.any():
            raise ValueError(
                "No full decode steps captured. Check batch and draft depth."
            )
        captured = int(selected[0].sum())
        if recorded != {(captured, captured * local_rows)}:
            raise ValueError("Worker counters disagree with captured steps")
        cohorts = np.full(counts.shape[1], -1, dtype=np.int64)
        print(f"Captured {captured} of {counts.shape[1]} synchronized steps")
    if not validate_routes:
        (root / "COLLECTED").touch()
        return
    for rank, directory in enumerate(directories):
        rows = verify(
            directory,
            config["layers"],
            config["decode_only"],
            expected=None if counts is None else counts[rank],
            precision=config["precision"],
            depth=config["depth"],
            batch=batch,
            cohorts=cohorts,
        )
        print(f"Rank {rank}: {rows} verified rows")
    (root / "VERIFIED").touch()
    if window_steps:
        if cohorts is None:
            raise ValueError("Fixed windows require a standard decode trace")
        result = decode_windows(cohorts, config, warmup, window_steps)
        (root / "decode_windows.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Verify a completed trace")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--window-steps", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=8)
    args = parser.parse_args()
    if args.window_steps < 0 or args.warmup < 0:
        parser.error("Window and warmup lengths must be nonnegative")
    check_run(args.directory, window_steps=args.window_steps, warmup=args.warmup)
