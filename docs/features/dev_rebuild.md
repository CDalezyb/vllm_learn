# Dev-time rebuild of engine state

An agent iterating on an inference engine needs one thing from the engine: after
a change, get back to a state where the change can be measured, without paying
for what the change did not touch. A restart pays for everything — process
start, weight load, buffer allocation, graph capture — so the useful unit is
smaller than a restart.

This branch adds that unit: a rebuild group.

## Groups and the plan

Device state is declared as rebuild groups. Each group names the parameters it
depends on and the groups that must be rebuilt before it:

| Group | Depends on parameters | Needs first |
| --- | --- | --- |
| `token_buffers` | `max_num_batched_tokens` | — |
| `request_buffers` | `max_model_len` | — |
| `kv_meta` | `max_model_len` | — |
| `cuda_graphs` | — | all of the above |

A change is then a planner call, not a code path: select the groups that depend
on a changed parameter, add the groups that depend on those, and rebuild the
result in declaration order. Weights and the process are not groups; nothing
here touches them, which is why a parameter change never reloads the model.

Captured CUDA graphs are last because they bake in the address of every buffer
recorded into them. Rebuilding a buffer invalidates the graph that points at it,
so the graphs are released first and captured again at the end.

## Asking what will happen

The planner is available before anything is applied:

```bash
python -m vllm.dev.cli config --dry-run max_model_len=8192
```

```json
{"applied": false, "plan": ["request_buffers", "kv_meta", "cuda_graphs"],
 "params": {"max_model_len": 8192}}
```

An agent can therefore decide whether a change is worth applying without paying
for it, and can record which groups a measurement included.

## Applying a change

```bash
python -m vllm.dev.cli config max_num_batched_tokens=16384
```

The engine drains first (`pause_scheduler("wait")`), the workers rebuild the
planned groups and report per-group timings, the scheduler installs the new
values, and the engine resumes. A rebuild that fails puts the buffers back at
their previous sizes, re-captures, and raises, so a failed change leaves a
serving engine behind.

## What is proven, and what is not

Measured on one H100 with `Qwen3-8B`, started with `--max-num-batched-tokens
2048 --max-num-seqs 8 --max-model-len 4096`:

| Change | Plan | Time | Result |
| --- | --- | --- | --- |
| budget 2048 → 16384 (8x) | token_buffers, cuda_graphs | 0.59 s | tokens unchanged, 149.5 tok/s |
| context 4096 → 8192 | request_buffers, kv_meta, cuda_graphs | 1.02 s | tokens unchanged |
| context 8192 → 2048 | request_buffers, kv_meta, cuda_graphs | 1.02 s | tokens unchanged |
| context 2048 → 4096 again | same | — | device assert |

So the mechanism is in place and the budget is repeatable, but the context
length is only good for one change in each direction: some device-side structure
sized by the context length is still built once at start-up. That structure
belongs in `request_buffers` or a new group; until it is found, treat a context
change as a one-shot.
