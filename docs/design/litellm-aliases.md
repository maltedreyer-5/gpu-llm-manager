# Design note: LiteLLM aliases (operating modes of a model)

> Why the feature is shaped the way it is. For usage instructions see the
> [operations manual, section 16](../06-operations-manual.md#16-aliases).

## Goal

The same model should be reachable under several LiteLLM names, each with a
**fixed parameter bundle** bound to it. Applications select an operating mode
through the model name instead of setting parameters.

The motivation: modern reasoning models have two knobs that belong together but
are technically separate - the **sampling parameters** (`temperature`, `top_p`,
`presence_penalty`, `top_k`, `min_p`, `repetition_penalty`) and the **thinking
configuration** (`chat_template_kwargs`). vLLM holds only *one* set of sampling
defaults per instance and derives nothing from the thinking mode. Anyone who
can set both separately will eventually set them inconsistently.

An alias binds both to one name. An operating mode is then either fully active
or not at all; there are no half-configured intermediate states.

## Use case

A 27B FP8 model with 4 replicas offering five operating modes:

| Alias | Thinking | reasoning_effort | Use |
|-------|----------|------------------|-----|
| `llm3` | off | - | Default. All existing applications. |
| `llm3-low` | on | `low` | Short reasoning when speed matters. |
| `llm3-med` | on | `medium` | Recommended reasoning default. |
| `llm3-xhigh` | on | `xhigh` | Complex single tasks only, not for agent loops. |
| `llm3-xhigh-keep` | on | `xhigh` | As above, plus `preserve_thinking`. Experimental. |

The key property: **`llm3` keeps its name and semantics.** Existing
applications need no change. All five aliases share the same four vLLM
replicas - no additional GPU allocation, no second container.

The sampling bundles differ substantially: the non-thinking alias runs
`temperature 0.7 / top_p 0.80 / presence_penalty 1.5` (the instruct
recommendation), while every thinking alias runs `1.0 / 0.95 / 0.0` (the
thinking recommendation). `presence_penalty` is the critical difference - over
a reasoning trace of thousands of tokens, a flat logit penalty punishes exactly
the repetitions that are legitimate while working through a problem.

## Non-goals

- **No domain values in the code.** Sampling bundles and effort levels are
  configuration content, not wired in. The manager knows nothing about any
  particular model family's semantics.
- **No validation of alias parameters against the model.** Whether
  `reasoning_effort: medium` is valid for a given model is something the
  manager cannot know. It writes the structure; the validity of the values is a
  matter for the model documentation.
- **No separate vLLM instance per alias.** Aliases are pure proxy
  configuration.
- **No direct routes for aliases.** Aliases exist only in the LiteLLM
  namespace, not under `/models/<n>/v1` or `/open/<n>/v1`.
- **No per-alias monitoring.** Prometheus scrapes containers, not LiteLLM
  names, so metrics appear under the base model.

## Generator behaviour

- One entry in `litellm_config.yaml` per alias and per replica, so load
  balancing across replicas applies per alias automatically.
- The replica's base parameters (`model`, `api_base`, `timeout`, including the
  `litellm_extra` merge) are copied, `params` is merged on top, and
  `extra_body` is set as a **complete dict** rather than deep-merged. The
  source specification warns explicitly against flat anchor-merge semantics;
  because the generator builds dicts, every `extra_body` is complete by
  construction.
- `model_info` is inherited from the base model.
- Aliases follow the model status: they are emitted only for a running model
  and only when the model type is routed through LiteLLM.
- An alias with the same name as its own base model **replaces** the base
  entry. Otherwise deployments with and without a parameter bundle would sit
  side by side under the same `model_name` and the router would switch between
  them - exactly the inconsistency the feature is meant to prevent.

Alias names must be unique among themselves, against all model names and
against other models' aliases. A violation is rejected on save.

## Watermark exceptions

An alias may carry `watermark: false`. On a model in Managed marking mode this
turns the alias into an explicit exception: its output is not watermarked, and
only keys that list the alias by name may call it. On any other model the key
is rejected when saving. See [watermarking.md](watermarking.md).

## Security

No new security aspects: aliases are additional names on existing backends in
the same Docker network. Authentication, virtual keys and RPM limits apply
unchanged through LiteLLM.

Two points matter when granting access:

**An alias does not inherit the base model's restriction.** To LiteLLM an alias
is an independent `model_name`. A virtual key whose allowlist contains only
`llm3` may **not** call `llm3-xhigh` - and conversely, a key with no allowlist
opens every alias. To restrict an expensive operating mode to a group of users,
put the desired alias names individually into the allowlist. The "permitted
models" field in the API keys tab is free text (comma-separated) and accepts
alias names as typed; they are not offered as suggestions.

**Alias hostnames do not know about LiteLLM aliases.** An alias hostname binds
to a *configured model*, because it also has to serve the direct routes for
embedding and reranker. A LiteLLM alias cannot be selected as its target. To
offer an operating mode under its own hostname, point the hostname at the base
model and keep selecting the mode through the model name in the request.

## Operational notes

**Name binding is strict.** Only `low`, `medium` and `xhigh` are valid effort
levels. Other values some frameworks offer (`minimal`, `high`, `max`) make the
chat template fail at runtime: the server starts normally and then throws an
exception on *every* request, which is hard to attribute the first time it
happens.

**Set `preserve_thinking` explicitly.** The model default is `true`. Without an
explicit value the same alias behaves differently depending on the caller,
which is the worst possible state. Put `false` into every standard alias.

**Applications set no sampling parameters.** Passing `temperature`, `top_p` or
`presence_penalty` on the call overrides the bundle and leaves the tested
configuration. The point of the feature is that applications choose only the
model name.

## Verification

The generator writes the structure exactly as configured. Whether LiteLLM
passes `extra_body.chat_template_kwargs` through to vLLM unchanged is a
property of the LiteLLM version in use and has to be **verified
operationally** - inspect the request that actually arrives at the backend once
after rolling out.
