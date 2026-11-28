# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which parameters may change at run time, and what changing one costs.

Each parameter records the smallest action that makes a new value legal:

- `scheduler`: the scheduler holds the value; nothing else has to change.
- `worker`: the worker allocated buffers sized by the value, so it rebuilds
  them. Rebuilding the per-token buffers also invalidates the captured CUDA
  graphs, which re-capture afterwards.
- `worker_request`: the worker sized per-request state by the value.
"""

from dataclasses import dataclass
from typing import Any

import vllm.envs as envs


def dev_config_enabled() -> bool:
    """Whether dev parameter replacement is enabled for this process."""
    import os

    return os.getenv("VLLM_DEV_CONFIG", "0").lower() not in ("", "0", "false", "no")


@dataclass(frozen=True)
class Param:
    """One parameter that can be replaced while the engine runs."""

    name: str
    scope: str
    rebuild: str
    doc: str


PARAMS: dict[str, Param] = {
    "max_num_batched_tokens": Param(
        "max_num_batched_tokens",
        "worker",
        "token_buffers",
        "Per-step token budget. The worker rebuilds its per-token buffers and "
        "re-captures the decode graphs.",
    ),
    "max_model_len": Param(
        "max_model_len",
        "worker",
        "request_buffers",
        "Longest sequence the engine accepts. Lowering is supported; raising "
        "needs the KV cache manager rebuilt, so it is refused.",
    ),
    "max_num_scheduled_tokens": Param(
        "max_num_scheduled_tokens",
        "scheduler",
        "none",
        "Budget the scheduler fills in one step, capped by "
        "max_num_batched_tokens.",
    ),
}


def describe() -> dict[str, dict[str, Any]]:
    return {
        name: {"scope": p.scope, "rebuild": p.rebuild, "doc": p.doc}
        for name, p in PARAMS.items()
    }


def validate(values: dict[str, Any], engine: Any) -> dict[str, int]:
    """Check a set of new parameter values against the running engine.

    Args:
        values: Parameter name to new integer value.
        engine: The `EngineCore`, used to read current limits.

    Returns:
        The validated values.

    Raises:
        KeyError: A name is not a replaceable parameter.
        ValueError: A value is out of range for this engine.
    """
    unknown = sorted(set(values) - set(PARAMS))
    if unknown:
        raise KeyError(f"not a replaceable parameter: {unknown}; known: {sorted(PARAMS)}")

    checked: dict[str, int] = {}
    scheduler = engine.scheduler
    config = engine.vllm_config

    for name, raw in values.items():
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"{name} must be an integer, got {raw!r}")
        if raw <= 0:
            raise ValueError(f"{name} must be positive, got {raw}")
        checked[name] = raw

    if "max_model_len" in checked:
        block_size = config.cache_config.block_size
        blocks = scheduler.kv_cache_manager.block_pool.num_gpu_blocks
        widest = blocks * block_size
        if checked["max_model_len"] > widest:
            raise ValueError(
                f"max_model_len {checked['max_model_len']} exceeds what the "
                f"{blocks} KV blocks of {block_size} tokens can hold ({widest})"
            )
        if checked["max_model_len"] > scheduler.max_model_len:
            raise ValueError(
                "raising max_model_len needs the KV cache manager and its "
                "coordinators rebuilt; lowering it is supported"
            )

    return checked
