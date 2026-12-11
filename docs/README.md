# Documentation

Documentation for the GPU LLM Manager.

## Where to start

- **New to running LLMs?** Read section A of the
  [glossary](07-glossary.md) first - five points that explain how the manager,
  vLLM and the models fit together.
- **New administrator?** Start with the
  [functional overview](01-functional-overview.md), then the
  [operations manual](06-operations-manual.md).
- **Installing?** [Installation and setup](02-installation.md).
- **Day-to-day operation?** The [operations manual](06-operations-manual.md) is
  the central reference, with the [glossary](07-glossary.md) alongside it.
- **Marking AI-generated output?** [Marking of AI-generated content](08-marking.md)
  gives the overview with diagrams.
- **Technical detail or debugging?**
  [Architecture and internals](03-architecture.md).

## Contents

| Document | Contents |
|----------|----------|
| [01-functional-overview.md](01-functional-overview.md) | Feature set and usage, tab reference, API usage |
| [02-installation.md](02-installation.md) | Installation, image preparation, updates, troubleshooting |
| [03-architecture.md](03-architecture.md) | System architecture, routing, MIG, security model |
| [04-system-impact.md](04-system-impact.md) | What the manager changes on the system, and how to undo it |
| [05-docker-images.md](05-docker-images.md) | Image builds and the recipe mechanism |
| [06-operations-manual.md](06-operations-manual.md) | Step-by-step instructions for common tasks |
| [07-glossary.md](07-glossary.md) | Concepts and an alphabetical reference |
| [08-marking.md](08-marking.md) | Marking of AI-generated text and audio: modes, request path, detection, settings |
| [design/](design/) | Design notes: why several features are shaped the way they are |

Release notes are in [CHANGELOG.md](../CHANGELOG.md).

## Two vLLM lines

The manager uses **two independently versioned** vLLM images:

| Line | Image | Version | Used for |
|------|-------|---------|----------|
| Standard | `vllm/vllm-openai` | v0.35.0 | Chat, vision, embedding, reranker, STT |
| Omni | `vllm/vllm-omni` | v0.34.0 | TTS, image generation |

They are updated separately: an Omni update does not move standard vLLM. Each
model can also pin its own version, so a model that does not yet run on the
current line can stay behind while the rest moves on.

What actually runs is the version set in the Updates tab and stored in
`config.json`. The `DEFAULT_*_IMAGE` constants in the code are only a fallback
for an instance with no version set.

## A note on the user interface language

The UI is bilingual (German under `/de`, English under `/en`). Internally,
German is the source language and serves as the dictionary key; `i18n/en.json`
holds the English translations. This is an implementation detail of the
translation mechanism, not a statement about the project's language - the
repository, the documentation, the code comments and the issue tracker are
English. See [CONTRIBUTING.md](../CONTRIBUTING.md) for what that means when
changing UI strings.
