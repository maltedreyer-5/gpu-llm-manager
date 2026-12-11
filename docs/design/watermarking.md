# Design note: marking of AI-generated content

> Why the feature is shaped the way it is, and what it deliberately does not
> do. For usage instructions see the
> [operations manual, section 17](../06-operations-manual.md#17-marking);
> for an overview with diagrams see [08-marking.md](../08-marking.md).
>
> Not legal advice. The feature implements a technical mechanism for marking
> synthetic output in a machine-readable way, as Article 50(2) of the EU AI
> Act requires of providers. Whether it is sufficient in a given deployment is
> for the operator to assess.

## Goal

Text that a model generates carries a statistical watermark, the operator can
prove that it does, and third parties can check a text. The administrator must
be able to see at a glance what is marked, what is not, and who can get around
it.

## One setting per model

Every model has exactly one setting, `watermark_mode`. Everything else - the
vLLM flag, the proxy policy, the detector targets - is derived from it.

| Mode | What happens | Exceptions | Enforced by |
|------|--------------|------------|-------------|
| `off` (default) | Nothing is marked. | - | - |
| `strict` | Every output is marked. | None. | vLLM (`enforce: true`) |
| `managed` | Output is marked. | Requests with temperature 0, and aliases with `watermark: false` for keys that list the alias by name. | LiteLLM policy callback |

Marking is optional and must not dominate operation. `off` is the default, a
model that should not be marked needs no configuration at all, and as long as
no model is marked nothing is active: no policy is loaded into LiteLLM, no
files are written, no container is started. There is no global switch and no
second place where marking is configured. The Marking tab shows
one row per public name (the model and each alias) with the effective result
and who can use it, so the table and the behaviour cannot drift apart.

### Why two modes

vLLM can override request-level opt-outs itself (`enforce`). That is the
strongest guarantee, and it also holds for traffic that bypasses the proxy:
the manager's own chat tab, the benchmark, anything inside the Docker network.
It leaves no room for exceptions, though.

Agent loops, tool calls and code generation are the common case where a
watermark is unwanted: the output is consumed by a program, and it is short or
low in entropy, so it would carry little signal anyway. `managed` covers that
without a second model instance. The exception is an alias on the same vLLM
instance, so it costs no GPU memory. Whether such use is exempt from marking
is a legal question the operator has to answer; the manager only makes the
exception explicit, visible and restricted.

### Why an exception needs an explicit key

A LiteLLM key without a model list may call every model, aliases included. If
that were enough, creating an exempt alias would silently exempt every such
key. The policy therefore admits an exempt alias only for the proxy admin and
for keys whose model list names the alias. Team model lists and wildcards do
not count. Open-access routes never reach an exempt alias.

## What the manager configures

### vLLM

For a marked text model the command gets

```
--watermark-config {"algorithm":"gumbel","context_width":4,"enforce":<bool>,"key_file":"/run/watermark/<profile>.key"}
```

`build_vllm_command()` produces the flag, so the start path and the
consistency check agree by construction. The key is read from a mounted file
with mode 0600 and never appears in the container command. The file name
carries the profile id: after a key rotation the command differs, and the
consistency tab shows which containers still run with the old key.

A marked model does not start on an image older than vLLM 0.34, the first
release with `enforce`. With an image override or a tag that is not a version
number the check cannot decide and warns instead.

### Sampling guard (strict only)

Greedy decoding cannot carry this kind of watermark, and `enforce` does not
change that: temperature 0, `top_k` 1 and beam search stay unmarked. Strict
mode promises that every output is marked, so for strict models the policy
callback raises a client temperature below the configured floor (default 0.3)
and drops `top_k: 1` and beam search. Other sampling parameters are left
alone. Aliases or `litellm_extra` bundles with temperature 0 are rejected for
a strict model when saving.

Managed mode deliberately does none of this. Deterministic requests are a
legitimate need - evaluation, extraction, agent steps - and a managed model
serves them unchanged. Such output is not marked; vLLM counts it as `skipped`,
which the overview shows without treating it as a fault.

### LiteLLM policy callback

A small program mounted into the LiteLLM container. For every text generation
request it

- removes a client-supplied `watermarking` field,
- applies the sampling guard to strict names,
- admits exempt aliases only with explicit permission,
- restricts a request that arrived on an open-access route to the model of
  that route (Caddy names the route in the header `X-LLM-Manager-Route`),
- adds `x-ai-generated`, `x-ai-watermarked` and `x-ai-watermark-profile`
  response headers.

It reads a policy file the manager regenerates whenever models start or stop.
The file contains names and modes, no keys. The callback fails closed: without
a readable policy, generation requests get 503.

The headers are a convenience for integrators. They are gone as soon as text
is copied out of the response and are not a second marking layer.

### Detector

A separate container built from the vLLM image, without GPU and without a host
port. It uses vLLM's own detector classes. The manager copies the tokenizer
files of every marked model next to the detector, so detection keeps working
after the model cache has been cleaned or the model has been updated.

Every pair of tokenizer and key profile is one statistical test, and p-values
are Bonferroni-corrected across them. More tests mean less power, so targets
that share tokenizer and profile are merged, and key rotation is meant to be
rare. The answer is a verdict and one corrected p-value; per-token scores are
never returned, because they would help someone remove the watermark.
Submitted text is not logged.

Publishing the detector is optional. `/watermark/detect` then requires a
detection key; each key has its own rate limit, and a limit of 0 lifts it, for
parties that are entitled to unrestricted access. `/watermark/info` says
without a key how to request one.

The manager's own calls (text check in the UI, self-test) carry a secret
header that exempts them from the rate limit. Caddy removes that header from
requests that arrive from outside.

### Audio

vLLM-Omni can mark generated audio with AudioSeal as a post-processing step.
`strict` on a TTS model adds the corresponding `--watermark-config` with
`strict: true`, so a request fails rather than returning unmarked audio when
marking does not succeed.

Two limits follow from how audio is served. The image has to contain the
`audioseal` package, which the stock image may not. And TTS models are reached
over direct routes, where nothing can remove the per-request opt-out that
vLLM-Omni accepts, so a client can switch marking off for its own request. The
overview states this in the row of every marked audio model.

## Other algorithms

vLLM implements Gumbel-max and a dual-key variant for speculative decoding;
SynthID-Text is announced upstream but not implemented, and vLLM has no plug-in
point for third-party text algorithms. The manager keeps the algorithm in the
key profile and maps it to a detector class in one table
(`WATERMARK_ALGORITHMS`), so an algorithm that vLLM adds becomes available by
adding one entry. vLLM-Omni does have a registry for post-processing
watermarkers; today it contains AudioSeal only.

## Non-goals and limits

- **Images** are not marked.
- **Detectability is statistical.** Short, edited, translated or low-entropy
  text may not be detectable. The self-test shows that marking and detection
  match; it cannot establish a per-mille false positive rate with eight texts.
- **No protection against the host.** Anyone with root access or a foothold in
  the Docker network can talk to vLLM directly. In `managed` mode that includes
  sending the opt-out field; `strict` closes that particular gap.
- **Interoperable detection** across providers is not implemented. Profile ids
  and a stable answer format are the preparation for it.
- **Disclosure towards users** (telling someone they are talking to an AI
  system, labelling published text) is the job of the application, not of this
  feature.
