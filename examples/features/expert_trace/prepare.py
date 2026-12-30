# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build a frozen Qwen3 chat JSONL for one workload. Run before renting GPUs."""

import argparse
import json
import random
from pathlib import Path

SOURCES = {
    "gsm8k": ("openai/gsm8k", "main"),
    "code": ("deepmind/code_contests", None),
    "cnn": ("abisee/cnn_dailymail", "3.0.0"),
}


def messages_for(workload, row):
    if workload == "sharegpt":
        result = []
        roles = {"human": "user", "gpt": "assistant", "system": "system"}
        for turn in row["conversations"]:
            role = roles.get(turn["from"])
            if not role or not turn["value"].strip():
                break
            result.append(dict(role=role, content=turn["value"]))
        while result and result[-1]["role"] != "user":
            result.pop()
        return result
    if workload == "gsm8k":
        prompt = row["question"] + "\nShow your reasoning and give the final answer."
    elif workload == "code":
        prompt = "Solve this problem in Python 3.\n" + row["description"]
    else:
        prompt = (
            "Summarize the following article in three sentences.\n" + row["article"]
        )
    return [dict(role="user", content=prompt)]


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=[*SOURCES, "sharegpt"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--sharegpt", type=Path)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-235B-A22B-Instruct-2507")
    parser.add_argument("--count", type=int, default=384)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-input", type=int, default=1)
    parser.add_argument("--max-input", type=int, default=3704)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("Expected a positive sample count")
    if args.workload == "sharegpt":
        if not args.sharegpt:
            parser.error("Supply --sharegpt PATH to the cleaned split JSON")
        rows = json.loads(args.sharegpt.read_text())
    else:
        from datasets import load_dataset

        rows = load_dataset(*SOURCES[args.workload], split="train")
        if args.workload == "code":
            rows = rows.select_columns(["description"])
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    order = list(range(len(rows)))
    random.Random(args.seed).shuffle(order)
    chosen = []
    seen = set()
    for i in order:
        messages = messages_for(args.workload, rows[i])
        if not messages:
            continue
        tokens = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        if not args.min_input <= len(tokens) <= args.max_input or tuple(tokens) in seen:
            continue
        seen.add(tuple(tokens))
        chosen.append(
            dict(id=f"{args.workload}-{i}", workload=args.workload, messages=messages)
        )
        if len(chosen) == args.count:
            break
    if len(chosen) != args.count:
        parser.error(f"Only {len(chosen)} distinct prompts fit the length filter")
    with args.output.open("x") as f:
        for record in chosen:
            print(json.dumps(record, ensure_ascii=False), file=f)


if __name__ == "__main__":
    main()
