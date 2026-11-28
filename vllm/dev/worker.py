# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side entry point for replacing start-up parameters.

Rebuilding buffers is the only way a new value can be legal: the per-token and
per-request buffers are sized when the worker starts. Captured CUDA graphs point
into those buffers, so they are released before the rebuild and captured again
afterwards.
"""

import json
import time
from typing import Any

from vllm.dev.params import dev_config_enabled


def _require_enabled() -> None:
    if not dev_config_enabled():
        raise RuntimeError("VLLM_DEV_CONFIG is not enabled in this worker")


def set_params(worker: Any, payload_json: str) -> dict[str, Any]:
    """Rebuild this worker's buffers for new parameter values.

    Args:
        worker: The `GPUWorker` holding the model runner.
        payload_json: JSON object with `max_num_batched_tokens` and
            `max_model_len`.

    Returns:
        The previous and current sizes, the number of re-captured graphs, and
        how long the rebuild took.
    """
    _require_enabled()
    payload = json.loads(payload_json)
    runner = worker.model_runner
    max_tokens = int(payload["max_num_batched_tokens"])
    max_model_len = int(payload["max_model_len"])

    previous = {
        "max_num_batched_tokens": runner.max_num_tokens,
        "max_model_len": runner.max_model_len,
    }
    manager = runner.cudagraph_manager
    start = time.perf_counter()

    if manager is not None:
        manager.release_graphs()
    try:
        result = runner.dev_rebuild(max_tokens, max_model_len)
    except BaseException:
        runner.dev_rebuild(
            previous["max_num_batched_tokens"], previous["max_model_len"]
        )
        if manager is not None:
            with worker._get_cudagraph_capture_context():
                runner.capture_model()
        raise

    graphs = 0
    if manager is not None:
        with worker._get_cudagraph_capture_context():
            runner.capture_model()
        graphs = len(manager.graphs)

    return {
        **result,
        "graphs": graphs,
        "seconds": round(time.perf_counter() - start, 3),
    }
