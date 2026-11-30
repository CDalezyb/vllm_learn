# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side entry point for rebuilding device state.

The worker executes the groups the planner selected, in order. Captured CUDA
graphs come last: they bake in the addresses of every buffer rebuilt before
them, so they are released first and captured again at the end.
"""

import json
import time
from typing import Any

from vllm.dev.params import dev_config_enabled
from vllm.dev.rebuild import plan as rebuild_plan


def _require_enabled() -> None:
    if not dev_config_enabled():
        raise RuntimeError("VLLM_DEV_CONFIG is not enabled in this worker")


def set_params(worker: Any, payload_json: str) -> dict[str, Any]:
    """Rebuild this worker for the given parameter values.

    Args:
        worker: The `GPUWorker` holding the model runner.
        payload_json: JSON object with `params` (name to value) and an optional
            `plan` (group names, dependencies first). The plan is computed here
            when the caller does not supply one.

    Returns:
        Per-group timing, the sizes before and after, and how many graphs were
        captured again.

    Raises:
        RuntimeError: Dev parameter replacement is not enabled.
    """
    _require_enabled()
    payload = json.loads(payload_json)
    params: dict[str, int] = payload["params"]
    order: list[str] = payload.get("plan") or rebuild_plan(params)

    runner = worker.model_runner
    manager = runner.cudagraph_manager
    before = {
        "max_num_batched_tokens": runner.max_num_tokens,
        "max_model_len": runner.max_model_len,
    }
    timings: dict[str, float] = {}
    previous: dict[str, int] = {}
    current: dict[str, int] = {}

    if "cuda_graphs" in order and manager is not None:
        manager.release_graphs()

    try:
        for group in order:
            if group == "cuda_graphs":
                continue
            start = time.perf_counter()
            if group == "token_buffers":
                result = runner.dev_rebuild_token_buffers(
                    int(params.get("max_num_batched_tokens", runner.max_num_tokens))
                )
            elif group == "request_buffers":
                result = runner.dev_rebuild_request_buffers(
                    int(params.get("max_model_len", runner.max_model_len))
                )
            elif group == "kv_meta":
                continue
            else:
                raise KeyError(f"unknown rebuild group {group!r}")
            timings[group] = round(time.perf_counter() - start, 3)
            previous.update({group: result["previous"]})
            current.update({group: result["current"]})
    except BaseException:
        restore(runner, before)
        if manager is not None:
            with worker._get_cudagraph_capture_context():
                runner.capture_model()
        raise

    graphs = 0
    if "cuda_graphs" in order and manager is not None:
        start = time.perf_counter()
        with worker._get_cudagraph_capture_context():
            runner.capture_model()
        timings["cuda_graphs"] = round(time.perf_counter() - start, 3)
        graphs = len(manager.graphs)

    return {
        "plan": order,
        "timings": timings,
        "previous": previous,
        "current": current,
        "graphs": graphs,
    }


def restore(runner: Any, sizes: dict[str, int]) -> None:
    """Put the buffers back at the sizes they had before a failed rebuild."""
    runner.dev_rebuild_token_buffers(sizes["max_num_batched_tokens"])
    runner.dev_rebuild_request_buffers(sizes["max_model_len"])
