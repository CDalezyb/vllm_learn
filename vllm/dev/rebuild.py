# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright For contributors to the vLLM project
"""What a parameter change invalidates, and in what order to rebuild it.

A parameter is not handled by its own code path. It is declared as a dependency
of one or more rebuild groups; a change selects the groups that depend on it,
adds the groups that depend on those, and the result is the minimal set to
rebuild, in dependency order.

Adding a parameter therefore means naming the groups it invalidates, and adding
a group means implementing one rebuild method. Nothing else changes.
"""

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Group:
    """A unit of device state that can be rebuilt at run time."""

    name: str
    params: tuple[str, ...]
    needs: tuple[str, ...]
    doc: str


#: Declaration order is rebuild order: a group comes after everything it needs.
GROUPS: tuple[Group, ...] = (
    Group(
        "token_buffers",
        ("max_num_batched_tokens",),
        (),
        "Per-token inputs and slot mappings, sized by the step budget.",
    ),
    Group(
        "request_buffers",
        ("max_model_len",),
        (),
        "Per-request state and block tables, sized by the context length.",
    ),
    Group(
        "kv_meta",
        ("max_model_len",),
        (),
        "KV cache manager limits derived from the context length.",
    ),
    Group(
        "cuda_graphs",
        (),
        ("token_buffers", "request_buffers", "kv_meta"),
        "Captured decode graphs; they bake in buffer addresses.",
    ),
)

_BY_NAME = {group.name: group for group in GROUPS}


def describe() -> dict[str, dict[str, list[str] | str]]:
    return {
        group.name: {
            "params": list(group.params),
            "needs": list(group.needs),
            "doc": group.doc,
        }
        for group in GROUPS
    }


def plan(changed: Iterable[str]) -> list[str]:
    """Groups to rebuild for a set of changed parameters, in rebuild order.

    Args:
        changed: Parameter names whose value changes.

    Returns:
        Group names, dependencies first.
    """
    changed = set(changed)
    dirty = {group.name for group in GROUPS if changed & set(group.params)}
    for group in GROUPS:
        if dirty & set(group.needs):
            dirty.add(group.name)
    return [group.name for group in GROUPS if group.name in dirty]
