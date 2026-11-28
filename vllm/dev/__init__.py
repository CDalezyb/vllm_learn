# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dev-time replacement of engine parameters on a running engine.

A parameter that vLLM normally fixes at startup (the step token budget, the
sequence limit, the context length) is described here once: how to validate a
new value, which side of the process boundary has to change, and what has to be
rebuilt for the new value to be legal. Applying one drains the engine first, so
no in-flight request ever sees a half-applied value.

This is a development tool: the route is unauthenticated and gated behind
`VLLM_SERVER_DEV_MODE` and `VLLM_DEV_CONFIG`.
"""

from vllm.dev.params import PARAMS, Param, validate

__all__ = ["PARAMS", "Param", "validate"]
