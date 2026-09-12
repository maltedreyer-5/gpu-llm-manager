# Design note: Grafana monitoring

> Why the monitoring stack is shaped the way it is. For the architecture as
> built see
> [03-architecture.md](../03-architecture.md#monitoring-architecture); for usage
> see the
> [functional overview, section 19](../01-functional-overview.md#19-grafana-monitoring).

## Goal

An integrated monitoring system based on Prometheus and Grafana, visualising
token usage, latency, throughput, energy and related metrics - per model, per
model type and as an overall view. Historical data survives model changes.

## Metrics

Collected from the vLLM `/metrics` endpoint, LiteLLM `/metrics` and the DCGM
exporter:

| Metric | Source | Granularity | Aggregatable |
|--------|--------|-------------|:------------:|
| Input tokens (`prompt_tokens_total`) | vLLM | Per model | Sum |
| Output tokens (`generation_tokens_total`) | vLLM | Per model | Sum |
| Time to first token (TTFT) | vLLM (histogram) | Per model | P50/P95/P99 |
| End-to-end latency | vLLM (histogram) | Per model | P50/P95/P99 |
| Token throughput (tokens/s) | vLLM (counter rate) | Per model | Sum |
| Request throughput (requests/s) | vLLM (counter rate) | Per model | Sum |
| Active requests (`num_requests_running`) | vLLM (gauge) | Per model | Sum |
| Waiting requests (`num_requests_waiting`) | vLLM (gauge) | Per model | Sum |
| KV cache usage (`kv_cache_usage_perc`) | vLLM (gauge) | Per model | Individually only |
| Queue time, prefill time, decode time | vLLM (histograms) | Per model | P50/P95/P99 |
| Prefix cache hit rate | vLLM (counter) | Per model | Rate |
| GPU power, temperature, utilisation, memory | DCGM exporter | Per GPU | Power sums |
| LiteLLM request count and spend | LiteLLM | Per model / per key | Sum |

Note the metric name: it is `kv_cache_usage_perc`, not
`gpu_cache_usage_perc` as some documentation suggests.

## Dashboards

**Overview (all models):** total token usage split by input/output, total token
throughput, active models, requests per hour and day, total GPU power draw,
top models by token usage over the last 24 h.

**Per model (template variable):** a dropdown selecting the model, including
historical models within the retention window, with token usage, TTFT
distribution, end-to-end latency, token and request throughput, KV cache usage,
and active versus waiting requests.

**Comparison:** a multi-select for several models, overlaying TTFT, throughput
and token usage. Useful when evaluating a successor model against the current
one.

**Energy:** GPU power draw per GPU over time, temperature, utilisation, VRAM,
total power and efficiency in Wh per 1000 tokens.

## Non-goals

- no alerting - Grafana can do it, but nothing is preconfigured
- no log aggregation (no Loki/Promtail)
- no tracing (no Jaeger/Tempo)
- no metric collection of its own in the manager; only existing vLLM and
  LiteLLM metrics are used
- no multi-node monitoring - the local server only

## Decisions taken during the design

- **GPU power metrics:** a separate DCGM exporter container
  (`nvcr.io/nvidia/k8s/dcgm-exporter`), rather than scraping `nvidia-smi` from
  the manager.
- **Dashboard language: English.** This is the Grafana community standard and
  PromQL metric names are English anyway. Dashboards are not translated, even
  though the manager UI is bilingual.
- **Grafana plugins:** standard panels only. They cover every planned
  visualisation.
- **Metric availability:** validated against a running vLLM instance on real
  hardware. Every referenced metric exists.

## Labels

Metrics carry `model_name` and `model_type`, plus `replica` where applicable,
so aggregation survives model changes and replica counts. `prometheus.yml` is
regenerated on every model start and stop and reloaded through the `/-/reload`
API.
