# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the offline example scripts, one test per script invocation.

Each test runs one example in its own process from the examples directory,
with the arguments the Examples CI step has always used. As one test per
example, CI can time each one and spread them over several jobs.
"""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

# The examples run in their own processes; this process starts no engine.
pytestmark = pytest.mark.skip_global_cleanup

EXAMPLES_DIR = Path(__file__).parents[2] / "examples"

TENSORIZER_DIR = "/tmp/"
TENSORIZER_TENSORS = "/tmp/vllm/facebook/opt-125m/v1/model.tensors"

# Each case is the list of commands one test runs, in order.
EXAMPLES = [
    pytest.param(["basic/offline_inference/chat.py"], id="basic-chat"),
    pytest.param(
        ["basic/offline_inference/generate.py --model facebook/opt-125m"],
        id="basic-generate-opt-125m",
    ),
    pytest.param(
        [
            (
                "basic/offline_inference/generate.py"
                " --model meta-llama/Llama-2-13b-chat-hf --cpu-offload-gb 10"
            )
        ],
        id="basic-generate-llama2-13b-cpu-offload",
    ),
    pytest.param(["basic/offline_inference/classify.py"], id="basic-classify"),
    pytest.param(["basic/offline_inference/embed.py"], id="basic-embed"),
    pytest.param(["basic/offline_inference/score.py"], id="basic-score"),
    # Multi-modal models.
    pytest.param(
        ["generate/multimodal/audio_language_offline.py --seed 0"],
        id="multimodal-audio-language",
    ),
    pytest.param(
        ["generate/multimodal/vision_language_offline.py --seed 0"],
        id="multimodal-vision-language",
    ),
    pytest.param(
        ["generate/multimodal/vision_language_multi_image_offline.py --seed 0"],
        id="multimodal-vision-language-multi-image",
    ),
    pytest.param(
        [
            (
                "generate/multimodal/encoder_decoder_multimodal_offline.py"
                " --model-type whisper --seed 0"
            )
        ],
        id="multimodal-encoder-decoder-whisper",
    ),
    # Pooling models.
    pytest.param(
        ["pooling/embed/vision_embedding_offline.py --seed 0"],
        id="pooling-vision-embedding",
    ),
    # Feature demos.
    pytest.param(
        ["features/automatic_prefix_caching/prefix_caching_offline.py"],
        id="features-prefix-caching",
    ),
    pytest.param(["deployment/llm_engine_example.py"], id="deployment-llm-engine"),
    # Serialize then deserialize, so both commands stay in one test.
    pytest.param(
        [
            (
                "features/tensorize_vllm_model.py --model facebook/opt-125m serialize"
                f" --serialized-directory {TENSORIZER_DIR} --suffix v1"
            ),
            (
                "features/tensorize_vllm_model.py --model facebook/opt-125m"
                f" deserialize --path-to-tensors {TENSORIZER_TENSORS}"
            ),
        ],
        id="features-tensorize-opt-125m",
    ),
    pytest.param(
        [
            (
                "features/speculative_decoding/spec_decode_offline.py --test"
                " --method eagle --num_spec_tokens 3 --dataset-name hf"
                " --dataset-path philschmid/mt-bench --num-prompts 80 --temp 0"
                " --top-p 1.0 --top-k -1 --tp 1 --enable-chunked-prefill"
                " --max-model-len 2048"
            )
        ],
        id="features-spec-decode-eagle",
    ),
    # vllm#26682 uses slightly more memory in PyTorch 2.9+, which made this
    # test OOM on a 1xL4 GPU.
    pytest.param(
        [
            (
                "features/speculative_decoding/spec_decode_offline.py --test"
                " --method eagle3 --num_spec_tokens 3 --dataset-name hf"
                " --dataset-path philschmid/mt-bench --num-prompts 80 --temp 0"
                " --top-p 1.0 --top-k -1 --tp 1 --enable-chunked-prefill"
                " --max-model-len 1536"
            )
        ],
        id="features-spec-decode-eagle3",
    ),
]


@pytest.mark.parametrize("commands", EXAMPLES)
def test_offline_example(commands: list[str]):
    """Run one example's commands from the examples directory.

    Args:
        commands: Each one is an example script path, relative to the
            examples directory, followed by its arguments.

    """
    # Multi-modal examples download large images (e.g. 21 MB lion.jpg) from S3,
    # which can exceed the default 5 s image fetch timeout (10 s total deadline).
    env = {"VLLM_IMAGE_FETCH_TIMEOUT": "60", **os.environ}
    for command in commands:
        subprocess.run(
            [sys.executable, *shlex.split(command)],
            cwd=EXAMPLES_DIR,
            env=env,
            check=True,
        )


@pytest.mark.parametrize("layers,precision", [(48, "float32"), (94, "float16")])
def test_expert_trace_replay(tmp_path, layers, precision):
    """Decode can start after a mixed step and resume after a skipped step."""
    import numpy as np

    from examples.features.expert_trace.trace_store import Shards, visits

    config = dict(
        schema_version=3,
        dp=2,
        count=2,
        batch=2,
        layers=layers,
        depth=2,
        precision=precision,
        decode_only=True,
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    for rank in range(2):
        root = tmp_path / f"rank-{rank}"
        root.mkdir()
        request = dict(
            request="0-internal",
            source_index=rank,
            prompt=[8, 9],
            output=[0, 1, 2, 3, 4, 5, 6, 7],
        )
        (root / "requests.jsonl").write_text(json.dumps(request))
        (root / "stats.json").write_text(
            '{"steps":5,"requests":1,"captured_steps":3,"copied_rows":9}'
        )
        selected = '{"dp_tokens":[3,3],"prefill":0}'
        (root / "steps.jsonl").write_text(
            "\n".join(["null", selected, selected, "null", selected])
        )
        store = Shards(root, layers, precision, limit=3)
        for step, pos, inputs, sampled in [
            (1, 3, [1, 2, 99], [2, 3]),
            (2, 5, [3, 98, 97], [4]),
            (4, 8, [6, 7, 8], [7, 8, 9]),
        ]:
            event = dict(
                request=request["request"],
                step=step,
                source_row=0,
                count=3,
                prefill=False,
                sampled=sampled,
                accepted=len(sampled) - 1,
            )
            ids = np.broadcast_to(np.arange(8) + step, (3, layers, 8))
            store.append(
                ids,
                np.full(ids.shape, 0.125),
                np.column_stack((np.arange(3) + pos, inputs)),
                [event],
            )
        store.close()

    cmd = [
        sys.executable,
        "features/expert_trace/trace_store.py",
        str(tmp_path),
        "--warmup",
        "1",
        "--window-steps",
        "1",
    ]
    subprocess.run(cmd, cwd=EXAMPLES_DIR, check=True)
    assert (tmp_path / "VERIFIED").exists()
    windows = json.loads((tmp_path / "decode_windows.json").read_text())
    assert windows["windows"] == {"0": [2, 3]}
    history = list(visits(root, request="0-internal"))
    assert history[0][1][-1].tolist() == [5, 99]
    assert history[1][1][0].tolist() == [5, 3]
    assert history[1][2][0, -1].tolist() == list(range(2, 10))
    assert history[-1][3].dtype == np.dtype(precision)

    if layers == 94:
        path = root / "steps.jsonl"
        path.write_text(path.read_text().replace(selected, "null", 1))
        expected_error = "inconsistent rank selection"
    else:
        # Range and uniqueness checks alone would allow a row from another step.
        path = root / history[-1][0]["shard"] / "ids.npy"
        ids = np.load(path)
        ids[0] = history[-2][2][0]
        np.save(path, ids)
        expected_error = "Checksum mismatch"
    result = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True)
    assert result.returncode and expected_error in result.stderr
    assert not (tmp_path / "VERIFIED").exists()


def test_expert_trace_decode_window_resets_on_skips():
    import numpy as np

    from examples.features.expert_trace.trace_store import decode_windows

    config = dict(batch=4, count=4, depth=2)
    cohorts = np.array([0, -1, 0, 0, 0])
    result = decode_windows(cohorts, config, warmup=1, length=2)
    assert result["windows"] == {0: [3, 5]}
    with pytest.raises(ValueError, match="No complete decode window"):
        decode_windows(cohorts, config, warmup=1, length=3)


def test_expert_trace_requires_real_full_decode(monkeypatch):
    import numpy as np

    monkeypatch.syspath_prepend(str(EXAMPLES_DIR / "features/expert_trace"))
    from trace_worker import BatchReqState, standard_decode

    def batch(sizes, drafts, prefill):
        n = len(sizes)
        return BatchReqState(
            req_ids=[str(i) for i in range(n)],
            num_scheduled_tokens=np.array(sizes),
            num_tokens=sum(sizes),
            num_draft_tokens_np=None if drafts is None else np.array(drafts),
            idx_mapping_np=np.arange(n),
            prefill_len_np=np.full(n, 128),
            num_computed_prefill_tokens_np=np.where(prefill, 127, 128),
            is_prefilling_np=np.array(prefill),
            max_seq_len_np=None,
            has_prefill=any(prefill),
            prefill_runs_as_decode_np=None,
            decode_graph_eligible=True,
        )

    assert standard_decode(batch([1, 1], None, [False, False]), 2, 1)
    assert standard_decode(batch([3, 3], [2, 2], [False, False]), 2, 3)
    assert not standard_decode(batch([1, 1], None, [False, True]), 2, 1)
    assert not standard_decode(batch([3, 3], [2, 0], [False, True]), 2, 3)
    assert not standard_decode(batch([3, 3], [1, 2], [False, False]), 2, 3)
    assert not standard_decode(batch([2, 4], [1, 3], [False, False]), 2, 3)
    assert not standard_decode(batch([3], [2], [False]), 2, 3)
    assert not standard_decode(None, 2, 3)
