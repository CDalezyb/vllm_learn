# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Command line for replacing start-up parameters on a running dev engine.

Examples:
    python -m vllm.dev.cli config
    python -m vllm.dev.cli config max_num_batched_tokens=16384
    python -m vllm.dev.cli verify --repeat 3
"""

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request


def request(base: str, path: str, payload: dict | None = None, timeout: float = 600):
    url = base.rstrip("/") + path
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode()
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{path}: HTTP {e.code}: {e.read().decode()}") from e
    return json.loads(body) if body else {}


def model_id(base: str) -> str:
    return request(base, "/v1/models")["data"][0]["id"]


def complete(base: str, prompt: str, max_tokens: int) -> tuple[list[int], float]:
    payload = {
        "model": model_id(base),
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "return_token_ids": True,
    }
    start = time.perf_counter()
    body = request(base, "/v1/completions", payload)
    elapsed = time.perf_counter() - start
    choice = body["choices"][0]
    token_ids = choice.get("token_ids")
    if token_ids is None:
        token_ids = [ord(c) for c in choice["text"]]
    return token_ids, elapsed


def parse_pairs(pairs: list[str]) -> dict[str, int]:
    values: dict[str, int] = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"expected name=value, got {pair!r}")
        name, raw = pair.split("=", 1)
        try:
            values[name.strip()] = int(raw)
        except ValueError:
            raise SystemExit(f"{name} expects an integer, got {raw!r}") from None
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vllm.dev.cli")
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    subs = parser.add_subparsers(dest="cmd", required=True)

    config = subs.add_parser("config", help="show or replace parameters")
    config.add_argument("pairs", nargs="*", help="name=value")
    config.add_argument(
        "--no-wait-empty", dest="wait_empty", action="store_false", default=True
    )
    config.add_argument("--dry-run", dest="dry_run", action="store_true")

    verify = subs.add_parser("verify", help="greedy run: tokens and time")
    verify.add_argument("--prompt", default="The capital of France is")
    verify.add_argument("--max-tokens", type=int, default=32)
    verify.add_argument("--repeat", type=int, default=3)

    args = parser.parse_args(argv)
    base = args.base

    if args.cmd == "config":
        if not args.pairs:
            print(json.dumps(request(base, "/dev/config"), indent=2))
            return 0
        start = time.perf_counter()
        result = request(
            base,
            "/dev/config",
            {
                "params": parse_pairs(args.pairs),
                "wait_empty": args.wait_empty,
                "dry_run": args.dry_run,
            },
        )
        result["elapsed_s"] = round(time.perf_counter() - start, 3)
        print(json.dumps(result, indent=2))
        return 0 if result.get("applied") else 1

    if args.cmd == "verify":
        runs = []
        for _ in range(args.repeat):
            tokens, elapsed = complete(base, args.prompt, args.max_tokens)
            runs.append(
                {
                    "digest": hashlib.sha256(
                        ",".join(map(str, tokens)).encode()
                    ).hexdigest()[:16],
                    "seconds": round(elapsed, 3),
                    "tokens_per_s": round(len(tokens) / elapsed, 1),
                }
            )
        digests = {run["digest"] for run in runs}
        times = sorted(run["seconds"] for run in runs)
        print(
            json.dumps(
                {
                    "runs": runs,
                    "identical": len(digests) == 1,
                    "median_seconds": times[len(times) // 2],
                    "median_tokens_per_s": sorted(
                        run["tokens_per_s"] for run in runs
                    )[len(runs) // 2],
                },
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
