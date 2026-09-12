# Design note: replicas and load balancing

> Why the feature is shaped the way it is. For usage see the
> [functional overview, section 18](../01-functional-overview.md#18-replicas-and-load-balancing).

## Goal

A model that fits on a single GPU should be able to run on several GPUs in
parallel as replicas. LiteLLM distributes requests across all replicas
automatically. Clients see a single model name.

## Use case

- a machine with 4x A100 + 4x H100, or a similarly heterogeneous mix
- the model fits on one GPU (a 30B FP8 or 27B MoE, say)
- 4 replicas on 4x H100 for high throughput
- the client uses `model: "qwen-35-27b"` and LiteLLM spreads the load

## Functional requirements

**FR-1 Replicas field:** `replicas: int = 1` in `ModelConfig`. The default of 1
preserves the previous behaviour. Above 1 the manager creates several
containers.

**FR-2 GPU assignment:** the user selects several GPUs and the manager splits
them evenly.

- 4 GPUs, replicas=4 -> 4 containers with 1 GPU each (TP=1)
- 4 GPUs, replicas=2 -> 2 containers with 2 GPUs each (TP=2)
- validation: the GPU count has to divide evenly by the replica count

**FR-3 Container naming:**

```
vllm-qwen-35-27b-0    (GPU 4)
vllm-qwen-35-27b-1    (GPU 5)
vllm-qwen-35-27b-2    (GPU 6)
vllm-qwen-35-27b-3    (GPU 7)
```

With replicas=1 the name stays as before: `vllm-qwen-35-27b`.

**FR-4 LiteLLM load balancing:** LiteLLM natively supports several backends
for the same model name. The generated config repeats the model entry once per
replica with a different `api_base`, and sets:

```yaml
router_settings:
  routing_strategy: least-busy
```

LiteLLM then routes to the replica with the fewest active requests. Alternative
strategies are `simple-shuffle` (round robin) and `latency-based-routing`.

**FR-5 to FR-9:** the UI exposes a replica slider; start and stop act on all
replicas; Prometheus scrapes each replica with its own `replica` label; direct
routes and open access are unavailable when replicas > 1 (LiteLLM path only);
the field is persisted in `config.json`.

## Non-goals

- no autoscaling - replicas are configured manually
- no TP > 1 within a replica in this version
- no cross-GPU-type load balancing inside one TP group (mixing A100 and H100 in
  the same container)
- no dynamic replica count at runtime - changing it requires a restart

## Security

No new security aspects. Replicas run in the same Docker network and use the
same authentication through LiteLLM.

## One definition of the replica layout

`get_replica_names()`, `split_gpus_for_replicas()`, `validate_replica_layout()`
and `build_replica_model()` live at module level and are shared by the start
path, `apply_updates` and the consistency report.

This is deliberate rather than incidental. If the report derived the layout
separately it would compute its target once per model with the full GPU list,
while the start path cuts a slice per replica. The two would then disagree
about `--max-num-seqs` (which scales with the GPU count) and about the device
IDs, and the report would flag correctly running containers as divergent. One
definition, three callers.
