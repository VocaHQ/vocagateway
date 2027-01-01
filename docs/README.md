# VocaGateway documentation

Start at the [README](../README.md) — it carries the three quick starts and the
full `VOCAGATEWAY_*` table. These pages go deeper on one topic each.

| Page | Read it when |
| --- | --- |
| [deployment.md](deployment.md) | Choosing between native macOS, native Linux, and Docker; the published images and their tags; running at login; backups; the portable CPU service and `cuda`/`vulkan` Compose profiles; transcript cleanup in the container; where the phone reaches the host |
| [configuration.md](configuration.md) | You need the exact value of a path, an environment variable, or the pairing QR payload |
| [api.md](api.md) | Transcribing from your own scripts and apps: API keys, examples, fields and errors |
| [text-to-speech.md](text-to-speech.md) | The design behind text to speech, and what is left to build |
| [desktop.md](desktop.md) | The desktop app for macOS, Windows and Linux (in development): what it bundles, how to build it, what is missing before a release |
| [tailscale.md](tailscale.md) | You want private HTTPS to the gateway without opening a port |
| [cleanup.md](cleanup.md) | Compact vs full cleanup launch flags; CPU vs GPU; the command line if you run `llama-server` yourself |
| [troubleshooting.md](troubleshooting.md) | Something is failing and you want the symptom, not the theory |
| [models.md](models.md) | Picking a model: all 122 in the catalog, what each speaks, and a reverse index from 116 languages back to the models that cover them |
| [additional-models.md](additional-models.md) | Judging the newer multilingual, English and Indian-language additions — Cohere Transcribe, Parakeet Unified, Granite Speech, IndicConformer |

## I just want it running

1. **Docker on Linux** — [Compose quick start](../README.md#docker-compose-quick-start):
   `compose.yaml` builds from a checkout (`docker compose up --detach --build`).
   After a GitHub release has published images, `compose.prod.yaml` can pull
   instead. Then [`.env.example`](../.env.example) for every knob. On the
   default bridge network, set `VOCAGATEWAY_PUBLIC_URL` before you scan the
   pairing QR.
2. **Apple silicon Mac** — [native macOS quick start](../README.md#native-macos-quick-start).
   MLX Audio and WhisperKit are the fast paths; Docker Desktop cannot reach them.
3. **Linux desktop or home server, no container** —
   [native Linux quick start](../README.md#native-linux-quick-start).

In all three, the gateway is live before any model exists. `GET /health/ready`
answers `503` until you download and select one in the WebUI.

[Transcript cleanup](../README.md#transcript-cleanup) is part of the same setup:
the runtime ships in the container (and is a host tool natively). Fresh installs
default on and stay inert until you download a cleanup model in the WebUI. A
config written before cleanup existed stays off until you enable it.
**Overview → Libraries & tools** says whether this host has the runtime.

## Before you expose it

Gateway mode is not on-device processing: audio leaves the phone for the machine
you chose. Keep port `8765` off the public internet. Use a trusted LAN,
[Tailscale Serve](tailscale.md), or an
[HTTPS reverse proxy](../README.md#https-reverse-proxy-vps) with a real
certificate. HTTP protects neither the bearer token nor the recording.

## Contributing to the docs

`models.md` is generated — run `uv run scripts/generate_model_docs.py` rather
than editing it; a test asserts `--check`. Everything else on this page is
hand-written. [AGENTS.md](../AGENTS.md) has the repository conventions.
