# Marking of AI-generated content

How the manager marks text and audio that its models generate, how a text is
checked afterwards, and which parts of the system are involved.

- Step-by-step instructions: [operations manual, section 17](06-operations-manual.md#17-marking).
- Reasons behind the design and what it deliberately leaves out:
  [design/watermarking.md](design/watermarking.md).

> Not legal advice. The feature implements a technical mechanism for marking
> synthetic output in a machine-readable way, as Article 50(2) of the EU AI
> Act requires of providers. Whether it is sufficient in a given deployment is
> for the operator to assess.

## Contents

1. [Overview](#1-overview)
2. [Marking modes](#2-marking-modes)
3. [How marked text is produced](#3-how-marked-text-is-produced)
4. [Which requests are marked](#4-which-requests-are-marked)
5. [How a text is checked](#5-how-a-text-is-checked)
6. [Audio](#6-audio)
7. [Components and files](#7-components-and-files)
8. [Settings](#8-settings)
9. [Endpoints and headers](#9-endpoints-and-headers)
10. [Limits](#10-limits)

## 1. Overview

Marking is optional and set per model. The default is off, and a model that is
not marked needs no configuration.

| Output | Mechanism | Set on | Checked with |
|--------|-----------|--------|--------------|
| Text | Statistical watermark in the token choice (vLLM, algorithm `gumbel`) | Chat and vision models | The detector of the manager |
| Audio | Inaudible signal in the waveform (AudioSeal in vLLM-Omni) | TTS models | The AudioSeal detector, outside the manager |
| Images | Not marked | - | - |

A text watermark does not change what a text says. The model picks each token
with the help of a secret key, and the picks form a pattern that can be tested
for later with the same key. Without the key the pattern cannot be told from
ordinary sampling.

## 2. Marking modes

Each chat or vision model has one setting, `watermark_mode`.

| Mode | Output | Client opt-out | temperature 0 | Exempt aliases |
|------|--------|----------------|---------------|----------------|
| Off (default) | Not marked | - | Served | - |
| Managed | Marked | Removed | Served, not marked | Possible |
| Strict | Marked | Removed, and refused by vLLM | Raised to the temperature floor | Not possible |

**Managed** marks output without restricting how the model is used. It suits
models that also serve agents or code generation, where deterministic output
or an unmarked route is needed.

**Strict** is for models whose output has to be marked completely. vLLM is
started so that it ignores a request-level opt-out, and LiteLLM keeps sampling
in a range that can carry the watermark.

TTS models have two values, off and strict; see [Audio](#6-audio).

## 3. How marked text is produced

![Producing marked text](img/watermarking-1-generation.svg)

| Station | Role in marking |
|---------|-----------------|
| Caddy | Terminates HTTPS and records which route a request came in on. On an open-access route it names the model of that route; on every other route it removes such a header. |
| LiteLLM | Runs the policy callback for every text generation request: removes a client-supplied `watermarking` field, applies the temperature floor to strict models, admits an exempt alias only for a key that lists it, and binds an open-access request to the model of its route. |
| vLLM | Samples with the key. The container is started with `--watermark-config`, which names the algorithm and the key file. |
| Response | The text, plus the response headers of [section 9](#9-endpoints-and-headers). |

The policy callback reads a policy file that the manager regenerates whenever
models start or stop. If the file cannot be read, generation requests are
answered with 503 instead of being served unmarked.

## 4. Which requests are marked

| Request | Managed | Strict |
|---------|---------|--------|
| Ordinary request (temperature > 0) | Marked | Marked |
| `"watermarking": false` in the request | Marked; the field is removed | Marked; the field is removed |
| temperature 0 (greedy decoding) | Not marked | Marked; temperature is raised to the floor |
| Alias with `watermark: false`, key lists the alias | Not marked | Alias cannot be configured |
| Alias with `watermark: false`, key does not list it | 403 | Alias cannot be configured |
| Alias with `watermark: false` on an open-access route | 403 | Alias cannot be configured |

The Marking tab shows the same information per model and alias, together with
three counters read from vLLM:

| Counter | Meaning |
|---------|---------|
| marked | Requests that carry the watermark |
| skipped | Requests decoded greedily, which cannot carry a watermark |
| unmarked | Requests through an exempt alias |

## 5. How a text is checked

![Checking a text](img/watermarking-2-detection.svg)

The detector is a separate container without GPU. It splits a text into
tokens with the tokenizer of each marked model and tests them against each key
profile. It answers with one verdict:

| Verdict | API value | Meaning |
|---------|-----------|---------|
| Watermark detected | `watermarked` | The pattern of one of the keys is present. |
| Not detected | `not_detected` | No pattern found. This does not show that a human wrote the text. |
| Text too short | `too_short` | Fewer scored tokens than the configured minimum. |
| No target | `no_target` | The detector has no model and key to test against yet. |

Who can ask:

| Who | How | Authentication |
|-----|-----|----------------|
| Operator | Marking tab: check a text, self-test, evidence report | Access to the manager |
| Third party (optional) | `POST /watermark/detect` over HTTPS | Detection key, one per requester |

Every pair of tokenizer and key profile is one statistical test. The p-values
are corrected across all tests, so the verdict keeps its significance level
when several models or keys exist. The answer contains the verdict and one
corrected p-value, never per-token scores. Submitted text is not stored.

The self-test has a marked model write several texts and checks that the
detector recognises them and that human-written reference texts are not
flagged. The evidence report collects modes, images, counters and self-test
results in one Markdown file without any key.

## 6. Audio

![Producing marked audio](img/watermarking-3-audio.svg)

A TTS model set to strict is started with an audio watermark configuration.
vLLM-Omni then passes the synthesised audio through AudioSeal, and a request
fails rather than returning unmarked audio.

Audio differs from text in three ways:

- **No gateway.** TTS models are reached on direct routes, without LiteLLM.
  vLLM-Omni accepts a per-request opt-out, and nothing between client and
  container removes it, so a client can switch marking off for its own
  request.
- **No key.** AudioSeal marks with its own model. There is no key profile to
  manage or rotate.
- **No detector in the manager.** Audio is checked with the AudioSeal
  detector.

The Omni image has to contain the `audioseal` package; see the
[operations manual](06-operations-manual.md#mark-audio).

## 7. Components and files

| Component | Kind | Present when |
|-----------|------|--------------|
| Key profile | Entry in `config.json` and a key file `watermark/keys/<profile>.key`, mode 0600 | The first model is marked |
| Policy callback | `watermark/litellm/watermark_policy.py`, mounted into the LiteLLM container | A model is marked |
| Policy file | `watermark/litellm/policy.json`: names and modes, no keys | A model is marked |
| Detector configuration | `watermark/detector/`: program, targets and keys (mode 0600), copies of the tokenizers | A model is marked |
| Detector | Container `watermark-detector`, built from the vLLM image, no GPU, no host port | Started in the Marking tab |

The key is mounted read-only into the vLLM container and into the detector.
It is not part of a container command, a log line, the policy file or the
evidence report. Retired key profiles stay available to the detector, so text
marked with an earlier key remains recognisable.

All paths are relative to the configuration directory of the manager. What
the feature adds to the system is listed in
[04-system-impact.md](04-system-impact.md).

## 8. Settings

Per model:

| Setting | Values | Default |
|---------|--------|---------|
| `watermark_mode` | `off`, `managed`, `strict` (TTS: `off`, `strict`) | `off` |

Per alias (LiteLLM aliases of a managed model):

| Setting | Values | Default |
|---------|--------|---------|
| `watermark` | `true`, `false` | `true` |

Global (Marking tab, section 5):

| Setting | Default | Meaning |
|---------|---------|---------|
| Temperature floor | 0.3 | Lowest temperature of a strict model; 0 switches the floor off |
| Significance level | 0.001 | Threshold for "watermark detected", after correction |
| Minimum scored tokens | 50 | Below this the verdict is "text too short" |
| Requests per minute | 30 | Default rate limit of a detection key; 0 lifts it |
| Operator name, contact | empty | Shown by `/watermark/info` and in the `x-ai-provider` header |
| Publish detection | off | Opens `/watermark/detect` and `/watermark/info` over HTTPS |

Text marking needs vLLM 0.34 or later for the model.

## 9. Endpoints and headers

| Endpoint | Method | Authentication | Purpose |
|----------|--------|----------------|---------|
| `/watermark/detect` | POST | Detection key or master key | Check a text: `{"text": "..."}`, up to 1 MB and 200,000 characters |
| `/watermark/info` | GET | None | Operator, contact and method |

Both exist only while detection is published.

Response headers on text generation through LiteLLM:

| Header | Value |
|--------|-------|
| `x-ai-generated` | `true` |
| `x-ai-watermarked` | `true` or `false` |
| `x-ai-watermark-profile` | Identifier of the key profile, when marked |
| `x-ai-provider` | Operator name, when set |

The headers describe one response. They are lost when text is copied out of
it and are no substitute for the watermark.

## 10. Limits

- Short, heavily edited, translated or very predictable text may carry too
  little signal to be recognised.
- Requests decoded greedily cannot carry a text watermark. Strict mode avoids
  them; managed mode serves them unmarked.
- A text watermark is tied to the tokenizer and the key. Text of a model that
  was never marked, or was marked elsewhere, is not recognised.
- Audio marking can be switched off by the client of a direct route.
- Images are not marked.
- Only the `gumbel` algorithm is offered. Other algorithms can be added once
  vLLM implements them.
