# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How a sweep point reaches the server.

A point can be reached by restarting the server with different arguments, which
is what a plain sweep does, or by applying the difference to a server that is
already serving. The second mode is what makes the cost of a change measurable:
the restart pays for process start and warm-up, while an apply pays only for
what the change invalidates.
"""

import json
import time
import urllib.error
import urllib.request
from string import Template

from .param_sweep import ParameterSweepItem


class HttpApplier:
    """Apply a sweep point to a running server by POSTing a JSON body.

    The body is a template over the point's keys, so a sweep JSON such as
    `{"max_num_batched_tokens": [2048, 4096]}` can drive any endpoint that
    takes those values:

    ```bash
    --apply-url http://127.0.0.1:8000/dev/config \
    --apply-json '{"params": {"max_num_batched_tokens": "$max_num_batched_tokens"}}'
    ```

    Args:
        url: Endpoint to POST to.
        template: Body template; `$name` is replaced with the point's value for
            `name`. Keys the point does not carry are left alone.
        timeout: Seconds to wait for one application.
    """

    def __init__(self, url: str, template: str = "{}", timeout: float = 600.0):
        self.url = url
        self.template = Template(template)
        self.timeout = timeout

    def payload(self, item: ParameterSweepItem) -> bytes:
        values = {key: str(value) for key, value in item.items()}
        return self.template.safe_substitute(values).encode()

    def apply(self, item: ParameterSweepItem) -> float:
        """Apply one point and return how long the server took to accept it.

        Raises:
            RuntimeError: The endpoint answered that it did not apply the point.
        """
        start = time.monotonic()
        request = urllib.request.Request(
            self.url,
            data=self.payload(item),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            raise RuntimeError(
                f"applying {dict(item)} to {self.url} failed: "
                f"HTTP {exc.code}: {exc.read().decode()}"
            ) from exc
        result = json.loads(body) if body else {}
        if isinstance(result, dict) and result.get("applied") is False:
            raise RuntimeError(
                f"{self.url} did not apply {dict(item)}: {result.get('reason', result)}"
            )
        return round(time.monotonic() - start, 3)
