# Troubleshooting

Find the symptom, not the subsystem.

**The gateway**

- [Gateway reachable, model not ready](#gateway-reachable-model-not-ready) — liveness `200`, readiness `503`
- [Gateway unavailable](#gateway-unavailable)
- [401 unauthorized](#401-unauthorized)
- [413, 415, or 422](#413-415-or-422) — upload rejected
- [503 engine_overloaded](#503-engine_overloaded) — two phones at once
- [A model download fails SHA-256 verification](#a-model-download-fails-sha-256-verification)
- [Reporting a gateway bug](#reporting-a-gateway-bug) — attach the redacted diagnostics bundle

**Network and Docker**

- [Docker service does not start](#docker-service-does-not-start) — including image pulls
- [A LAN hostname such as homelabone does not connect](#a-lan-hostname-such-as-homelabone-does-not-connect) — also covers a pairing QR that only offers a `172.x` address

**Speed and accuracy**

- [Native Apple silicon transcription is slow](#native-apple-silicon-transcription-is-slow)
- [Linux transcription is still slow](#linux-transcription-is-still-slow)
- [The transcript came back in the wrong language](#the-transcript-came-back-in-the-wrong-language)
- [Transcript cleanup is not correcting anything](#transcript-cleanup-is-not-correcting-anything)

**The phone app and keyboard**

- [Keyboard is missing](#keyboard-is-missing)
- [Start does not open vocaphone](#start-does-not-open-vocaphone)
- [Keyboard never shows recording](#keyboard-never-shows-recording)
- [Microphone is denied](#microphone-is-denied)
- [AirPods are connected but the wrong microphone is used](#airpods-are-connected-but-the-wrong-microphone-is-used)
- [Media plays through the receiver after dictation](#media-plays-through-the-receiver-after-dictation)
- [Transcript did not insert](#transcript-did-not-insert)
- [Finish appears unresponsive](#finish-appears-unresponsive)

## Keyboard is missing

Confirm the extension is signed with the containing app, then add vocaphone in
iOS Settings → General → Keyboard → Keyboards. Some secure or specialized fields
intentionally reject third-party keyboards.

## Start does not open vocaphone

Launch vocaphone once directly, confirm the `vocaphone` URL scheme is present,
and retry. If iOS does not open it from the keyboard, open vocaphone manually
within two minutes; it recovers the waiting keyboard request and starts recording.
Automatic return to the original app is not available, so swipe back manually
after recording starts.

## Keyboard never shows recording

Confirm that Settings → General → Keyboard → Keyboards → vocaphone has Allow
Full Access enabled. The app and extension must also use exactly the same
registered App Group. Without Full Access, the keyboard now displays an explicit
warning instead of silently failing to create shared state.

## Microphone is denied

Open iOS Settings → Privacy & Security → Microphone and enable vocaphone. The
keyboard extension itself cannot receive microphone permission.

## AirPods are connected but the wrong microphone is used

Open vocaphone and check **Microphone → Input in use**. Use **Automatic** to let
iOS select the combined input/output route, or **iPhone Microphone** to request
the built-in input. Bluetooth input and output routes are linked by iOS, so
changing the microphone can also change where playback is heard while recording.

If the displayed input does not change, stop the current dictation and Quick
Dictation standby, reconnect the accessory, choose the preference again, and
start a new recording.

## Media plays through the receiver after dictation

Update to a build containing the current audio-session handling, then stop any
active recording and disable/re-enable Quick Dictation. With no external audio
route, vocaphone requests the built-in speaker and deactivates its audio session
when standby ends so other apps can restore their normal playback session.

If the orange microphone indicator remains after the ready window should have
expired, force-quit vocaphone once and reopen it. Include the selected input,
connected accessories, and whether Quick Dictation was Ready in a bug report.

## Gateway reachable, model not ready

Liveness and readiness distinguish these states:

```sh
curl --fail http://127.0.0.1:8765/health/live
curl --include http://127.0.0.1:8765/health/ready
```

If liveness is `200` but readiness is `503`, inspect the selected model in the
WebUI. For a native Handy setup, also check:

```sh
test -x /Applications/Handy.app/Contents/MacOS/handy
/Applications/Handy.app/Contents/MacOS/handy --list-models --json
uv run vocagateway-status
```

For a native VocaMac setup, check that the app is installed and its selected
model is reported as downloaded and supported:

```sh
test -x /Applications/VocaMac.app/Contents/MacOS/VocaMac
defaults read com.vocamac.app vocamac.selectedModelSize
/Applications/VocaMac.app/Contents/MacOS/VocaMac --list-models --json
```

The selected entry must have `"selected":true`, `"downloaded":true`, and
`"supported":true`. VocaMac 0.8.0 and later can run WhisperKit, Parakeet, Apple
Speech, and specialized ONNX selections through the headless interface. A
release through 0.7.2 can use only complete VocaMac WhisperKit downloads and
also requires `whisperkit-cli` on `PATH`; update VocaMac to follow other model
families.

With `VOCAGATEWAY_ENGINE=whisper.cpp`, also check
`$VOCAGATEWAY_WHISPER_BINARY` and `$VOCAGATEWAY_WHISPER_MODEL`. Transcription
itself does not need `whisper-server`; a missing or unstartable worker only
costs speed, because the engine falls back to one `whisper-cli` run per
request. When the worker cannot serve the model at all, the reported error
carries the tail of `whisper-server`'s own stderr — which names the ggml
backend it selected, the thread count, and the reason it gave up.

A transcription that times out is reported as a slow transcription, not as a
dead worker, so the same audio is never handed to `whisper-cli` for a second
full timeout. Closing the connection asks the worker to abandon that decode;
one that does not answer again within a few seconds is terminated and reloaded
before the next recording, rather than leaving that recording queued behind
work nobody is waiting for. Repeated timeouts mean the model is too large for
the host, not that the worker is broken.

Check `VOCAGATEWAY_ENGINE` itself before going further. Any value other than
`auto` pins the engine for the whole process and overrides the WebUI's saved
choice, and the host check that returns `422 invalid_engine` in the WebUI does
not apply to the variable. `VOCAGATEWAY_ENGINE=vocamac` (or `handy`,
`whisperkit`, `mlx-audio`) on Linux or in a container is accepted at startup and
then reports unavailable forever, which looks exactly like a missing model.

For Docker, open Models and download/select SenseVoice Small INT8, Parakeet TDT
INT8, or a faster-whisper Base model. CPU + INT8 applies to faster-whisper;
sherpa entries are already quantized. The container cannot run MLX Audio,
WhisperKit folders, VocaMac, or Handy itself.

## Native Apple silicon transcription is slow

For an MLX model, the active engine should start with `mlx-audio:` and the
dependency card should show MLX Audio available. For WhisperKit, Overview should
report `Metal/Core ML` and the active model should start with `whisperkit:`.
Current WhisperKit builds stay resident behind a random
loopback-only service; after gateway startup, `ps` should show a
`whisperkit-cli serve` child process. Restart the gateway after upgrading
WhisperKit so warmup can start the service. If `serve` is unavailable, vocaphone
deliberately falls back to the slower compatible one-shot CLI.

Use the Pair & test tab's three-run benchmark. It reports warm runs 2 and 3
separately from the first model-load run. If normalization is small but inference is slow,
try MLX Whisper Turbo 4-bit or a smaller WhisperKit model before changing
network or iPhone settings. MLX requires a native arm64 macOS gateway installed
with `uv sync --extra engines --extra apple`; it is unavailable inside Docker.

## A TinyASR model says it needs the TinyASR library

The models run on a library that a native install builds itself. Install git and
[Rust](https://rustup.rs), then run `python3 scripts/build_tinyasr.py` and select
the model again. If the message says the library's version is too old, run the
script again: an update to the models needed a newer one. The desktop app and
the container include the library.

## Linux transcription is still slow

Use the Pair & test tab's three-run benchmark, which reports the warm
second/third run. Model load should be zero after the first persistent-engine
request. Check:

- the active engine is `sherpa-onnx`, Moonshine, TinyASR, `faster-whisper`, or a
  `whisper.cpp` model served by the resident worker. The benchmark's warm runs
  should report a model load of zero; a load cost on every run means the worker
  is not up and each request is paying a fresh `whisper-cli` start. `ps` inside
  the container should show a `whisper-server` child process, and
  `whisper-server` has to exist beside the configured `whisper-cli` (the images
  ship both in `/usr/local/bin`, or point `VOCAGATEWAY_WHISPER_SERVER_BINARY` at
  it). Restart the gateway after replacing the binaries so warmup starts the
  worker again
- Precision is INT8 and CPU threads is 0 or no higher than the effective CPU
  allocation shown on Overview. Leave it at 0 unless you are deliberately
  capping the gateway: 0 means the engine counts the host's physical cores,
  clamped by the container's CPU quota, so it neither oversubscribes a cgroup
  nor spreads a batch across hyperthread siblings that then hold it back
- the container has not been assigned a fractional CPU quota
- a compact model is chosen before Small/Medium on low-power servers —
  Moonshine English Base and SenseVoice Small INT8 are the smallest
  portable options, and both read more accurately than Whisper Base did
- for an NVIDIA or Intel/AMD GPU, the matching `cuda` or `vulkan` Compose
  profile is running; CPU hosts should use the portable default, which chooses
  the best compiled CPU backend at runtime and needs no `native` profile

Do not run the default, CUDA, and Vulkan services together: they share port 8765
and the model volume. SenseVoice Small INT8 is the smallest portable
multilingual choice, while Parakeet TDT INT8 covers 25 European languages with
punctuation.

If you need Whisper itself rather than one of the faster architectures, the
choice is between two tiers, and it is a speed/accuracy trade rather than a
free win. On the Open ASR Leaderboard's English average, full Whisper Large v3
scores 5.78 WER and Large v3 Turbo 6.36; on German the gap is wider, 4.00
against 6.12. Turbo keeps Large v3's encoder and replaces its 32-layer decoder
with four, so it is roughly 1.7x faster and half the download. Pick Turbo when
latency matters, full Large v3 when accuracy does — as a faster-whisper model
either way, so the weights stay resident between requests.

Distil-Whisper Large v3.5 beats both on English (5.40) at the same size, if you
do not need other languages. The whisper.cpp Medium builds and the 3 GB
whisper.cpp Large v3 are retired; an installed copy keeps working and the WebUI
points at its replacement.
Moonshine English Tiny/Small Streaming are fast Linux options;
Tiny prioritizes latency and Small balances speed with accuracy. Other Moonshine
languages use the batch upload path after recording. The app automatically
falls back to that batch path whenever live streaming is unavailable.

## Docker service does not start

Run commands from the directory holding your Compose file, and name the file
whenever you deploy a published image — without `-f`, Compose reads
`compose.yaml` and reports on a service you are not running (or starts building
one):

```sh
docker compose -f compose.prod.yaml config
docker compose -f compose.prod.yaml ps
docker compose -f compose.prod.yaml logs gateway
```

A pull that fails with `denied` or `manifest unknown` is usually a tag that
does not exist — check
[Published images](deployment.md#published-images) for the ones that do.
Until the first successful release publish, Hub has no image; build from
`compose.yaml` instead. If Docker Hub answers `429 Too Many Requests`, its
anonymous pull limit has been reached for your IP; either log in with
`docker login` or switch to the other registry, which serves the same
digests:

```sh
VOCAGATEWAY_IMAGE=ghcr.io/vocahq/vocagateway:latest \
  docker compose -f compose.prod.yaml up --detach
```

Print the active container token with
`docker compose exec gateway vocagateway-token --plain`. An empty
`VOCAGATEWAY_TOKEN` is valid: the gateway generates and persists a private
token in the named volume. A non-empty value must be at least 32 characters.
A healthy container can still be not ready until a model is selected; the
Docker healthcheck measures liveness.

If port 8765 is already in use, change `VOCAGATEWAY_PUBLISH_PORT` in `.env` and
recreate the service. Tailscale Serve must then point to that same host port.

## Gateway unavailable

Check that the gateway host is awake, reachable, and running. For a Tailscale
deployment, also confirm Tailscale is connected and Serve is active. The
recording should remain on the iPhone for Retry.

For a container deployment, also check `docker compose ps` from the repository
root and confirm the `vocagateway_vocagateway-data` volume is still mounted.

## A LAN hostname such as homelabone does not connect

Confirm the app URL includes the scheme and port, for example
`http://homelabone:8765/`, and approve Local Network access in iOS Settings.
Then verify the hostname from another LAN device and check that the gateway is
actually listening beyond loopback.

For Docker, `VOCAGATEWAY_PUBLISH_HOST` must be `0.0.0.0` rather than the secure
loopback default. Recreate the service after changing `.env`:

```sh
docker compose up --detach
```

Keep the host firewall enabled. Do not use this LAN configuration to expose port
8765 directly to the internet; use an HTTPS reverse proxy for a VPS.

If the pairing QR itself shows no LAN address to pick from (or only shows a
`172.x`/bridge address), that's the same root cause: the container's default
bridge network only exposes its own private interface to address
auto-discovery, never the host's real LAN NIC. Set
`VOCAGATEWAY_PUBLIC_URL=http://192.168.1.20:8765` in `.env` to name the address
the phone should use — this works on every Docker flavour, including Docker
Desktop. On Linux Docker Engine only, `VOCAGATEWAY_NETWORK_MODE=host` is the
alternative: the container shares the host's network namespace and discovery
finds the `192.168.x.x` address directly. Recreate the service after either
change. See [deployment.md](deployment.md#trusted-local-network).

## 401 unauthorized

If this device was paired with its own token, open the WebUI Settings tab and
confirm it is still listed under **Paired device tokens** — revoking a token
there immediately rejects it. Otherwise confirm the bootstrap token with
`just token` or `uv run vocagateway-token` for a native install, or
`docker compose exec gateway vocagateway-token --plain` for Compose. Copy the
exact value into vocaphone and save/test again. Never put the token in a URL or
screenshot. See [configuration.md](configuration.md).

## 413, 415, or 422

- `413 audio_too_large`: the upload is over 25 MiB. Five minutes of the apps'
  16 kHz WAV is about 10 MB, so this usually means a different client sending
  high-rate or stereo WAV.
- `415 unsupported_audio_type`: use M4A, CAF, or WAV.
- `422 audio_empty`, `invalid_audio`, or `silent_audio`: record again and inspect
  the phone's input route. An `invalid_audio` message saying the recording
  exceeds the duration limit means it ran past `maximum_duration_seconds`
  (300 by default, `VOCAGATEWAY_MAX_DURATION_SECONDS`).
- `422 language_unsupported`: the model loaded on your gateway cannot transcribe
  the language selected in the app. Either set the language to Automatic, pick a
  language the model covers, or download a model that covers it — the Models tab
  lists each model's languages, and [models.md](models.md#language-index) maps
  every language to the models covering it. This failure is deliberately not retryable,
  because retrying sends the same language to the same model. For Hindi and other
  Indian languages, download that language's IndicConformer model, or pin the
  language and use a multilingual Whisper model.

## 503 engine_overloaded

The gateway loads one model. How many clips it decodes at once is the tighter of
`VOCAGATEWAY_MAX_CONCURRENT_TRANSCRIPTIONS` (default 2) and the engine: in-process
models (Whisper, MLX, sherpa-onnx, Moonshine, TinyASR) stay at one decode because they
share decoder or GPU state; Handy, headless VocaMac, and whisper.cpp's CLI can
run two. FFmpeg normalisation always overlaps, so the second phone is not stuck
behind the first's audio conversion or transcript cleanup.

Extra phones wait in line (`VOCAGATEWAY_MAX_QUEUED_TRANSCRIPTIONS`, default 16)
and are served first come, first served in the order their audio is ready. A
clip still in FFmpeg does not hold up one that is ready to decode. Each request
may wait `VOCAGATEWAY_TRANSCRIPTION_QUEUE_TIMEOUT_SECONDS` (default 300) from
arrival, FFmpeg included. Past that, or if the line is already full, the request
fails with recoverable `engine_overloaded` — the client can retry. A full line is
refused before FFmpeg runs, and a refused session stays `uploaded`. Live `/v1/stream`
sessions hold a decode slot for as long as they are open and do not queue: when
no slot is free, the stream is told `unavailable` / `engine_overloaded`
(WebSocket close 4411) straight away.

Raising the concurrent cap above 2 does not make Whisper or MLX decode two
clips at once; the WebUI and `/v1/admin/status` report the loaded engine's own
limit as `concurrency_limit`. A client with a shorter HTTP timeout (VocaLinux is
30 s) can still give up while the gateway is waiting; that is the client's
deadline, not `engine_overloaded`. The gateway notices the hang-up and gives the
place in line to the next phone, so an abandoned request is never decoded.

## The transcript came back in the wrong language

Some models decide the language themselves and cannot be pinned to one. Dolphin,
SenseVoice, and Qwen3-ASR all predict the language as part of
decoding, so the language chosen in the app does not constrain them — their model
cards carry an **auto language** badge. On short recordings they can confuse
closely related languages, most often Hindi with Urdu, Marathi, or Nepali.

If you need a guaranteed language, use a Whisper model. `whisper.cpp`,
faster-whisper, WhisperKit, and MLX Whisper are all passed the language
explicitly, so selecting Hindi transcribes Hindi. For an Indian language the
IndicConformer models go further: each one knows a single language, so there is
nothing to detect and nothing to get wrong.

Speaking for longer also helps the auto-detecting models: a two-second clip
carries much less evidence of which language it is than a full sentence.

## Transcript cleanup is not correcting anything

Cleanup declines rather than guesses, and says which precondition it is. Start
on the **Cleanup** tab: its checklist names the outstanding step, and **Overview
→ Libraries & tools** shows whether the runtime itself is even on this host.
Then work through these — each is reported as the `reason` on the session's
`cleanup` block, in the WebUI mic test, or in the `X-Voca-Cleanup-Reason`
header.

| Reason | What it means | What to do |
| --- | --- | --- |
| no `cleanup` block at all | Nothing was attempted: either the request asked for `off`, or this gateway has no cleanup model installed, in which case `inherit` resolves to `off` rather than to a correction that would fall back | Cleanup tab → download a model. A client can also ask for `cleanup: "conservative"` explicitly, which then answers with one of the reasons below |
| `raw_style` | Raw is never corrected, whatever a request asks for | Choose any other writing style |
| `unsupported_language` | The language is not on the allowlist — most often a session left on `auto` | Ask for `en` (or another listed language) explicitly, or set **When language is auto** on the Cleanup tab. Latin script does not name a language, and nothing detects one, so `auto` will not resolve to English on its own |
| `model_unavailable` | No model installed, no `llama-server` found, or the session was pinned to a model that is no longer selected | Cleanup tab → download a model and **Load model now**. If the *Libraries & tools* tile says the llama.cpp server is missing, that is the fix first: the container ships one, so natively install llama.cpp (`brew install llama.cpp`) or point `VOCAGATEWAY_CLEANUP_BINARY` at your own build |
| `model_loading` | The model is still being loaded into memory. A request never waits for a cold load — that takes minutes, and a request's budget is seconds | Nothing, or press **Load model now** in Settings to pay the cost once. The next dictation finds the model resident |
| `context_too_small` | An operator-run `VOCAGATEWAY_CLEANUP_ENDPOINT` reports a context window too small to hold the prompt, which would silently drop the system instruction | Restart that server with a larger `--ctx-size` (4096 or more). A gateway-managed worker sets its own and cannot hit this |
| `busy` | A correction was already running; cleanup admits one at a time and does not queue | Nothing. The transcript is correct, just uncorrected |
| `timeout` | The correction did not finish inside the time limit | Raise the limit in Settings, warm the model, or choose the smaller model |
| `input_too_long` | Past the 16 KiB input ceiling. Ordinary long dictations are split on sentence boundaries and corrected in pieces; only an enormous transcript is refused whole | Nothing. The full transcript is returned |
| `unsafe_edit` | The model's answer changed a number, a name, a negation, an address, a weekday, or too much of the text | Nothing to fix — this is the safety net working. Repeated `unsafe_edit` on ordinary sentences means the model is a poor fit; try the other one |
| `invalid_output` | The answer was malformed, wrapped in prose, truncated, or leaked reasoning | Check the runtime version supports `--jinja` and the non-thinking chat template. The version the image builds does; a much older host `llama-server` may not |

A correction that **runs** and returns the text unchanged reports `unchanged`,
not a failure: leaving already-correct text alone is the intended behaviour.

Cleanup cannot fix a word the speech model misheard. It only sees text, so a
wrong word that reads as a plausible sentence is left exactly as it is. If the
words themselves are wrong, change the speech model, not this setting.

## Transcript did not insert

Return to the same target field and tap Insert. If the keyboard context changed,
vocaphone intentionally refuses automatic insertion to avoid putting private
text in the wrong app. vocaphone uses iOS's document identifier so returning to
the same field still works if the keyboard extension was recreated while the
containing app was open.

If the transcript is visible but Insert appears inactive, tap once in the target
field, switch back to vocaphone keyboard, and wait for the current session card.
Do not start another dictation for the same text: session revisions deliberately
prevent duplicate insertion.

## Finish appears unresponsive

Finish first writes a finalizing revision that the containing app observes. Keep
vocaphone's Quick Dictation session alive, verify the orange microphone
indicator was present, and wait for the Transcribing state. If the gateway is
offline, the keyboard should surface Retry rather than discarding the recording.

Repeated Finish taps are safe, but they do not create a second server session.
When reporting a failure, include the keyboard state shown before and after the
tap, whether vocaphone was open in the background, and the gateway readiness
response—never include the token or a private transcript.

## Reporting a gateway bug

Attach the redacted diagnostics bundle instead of manually describing gateway
state: open the WebUI **Settings** tab and click **Download diagnostics**, or run
`uv run vocagateway-diagnostics` on the gateway host. It contains version, engine
and dependency status, hardware detection, and operational counters, and never
includes the bearer token, recordings, transcripts, or session identifiers.

### See what the gateway did

The gateway keeps its latest 1,000 log entries in memory until it restarts: model
downloads, transcriptions, spoken texts, refused requests and changed keys. See them
on the **Logs** page of the WebUI or the desktop app, or with the gateway token:

```sh
curl http://127.0.0.1:8765/v1/admin/logs?limit=50 \
  -H "Authorization: Bearer $(cat ~/.config/vocagateway/token)"
```

The same entries go to standard error, so `docker compose logs gateway` and the
service's own log have them too. They never contain a transcript, a text to speak, a
token, a session id, or the name of a key or device.

## A model download fails SHA-256 verification

The gateway pins the expected digest of every catalog model it can
(`app/model_pins.json`) and discards a download that does not match. It retries
short responses and checksum mismatches three times against that same pin; it
never changes or bypasses the expected digest. A reported failure therefore
means the mismatch persisted. The partial file is already deleted; nothing
unverified is kept.

Two very different causes look identical here, so check which one it is before
retrying:

1. **Upstream re-uploaded the model.** Common and usually benign. Confirm the
   repo has a newer commit than the one pinned for that model, then refresh the
   pins and review the diff:

   ```sh
   uv run scripts/harvest-model-pins.py --only sherpa-onnx:
   git diff app/model_pins.json
   ```

2. **The bytes were altered in transit or at the source.** A corrupted proxy or
   mirror, or a compromised upstream. Because the gateway already retried the
   transfer, do not keep clicking Retry. Do not "fix" a reproducible mismatch
   by refreshing the pin unless the upstream commit genuinely changed.

Never work around this by deleting the pin. The check is the only thing
standing between a swapped model file and an ONNX/GGUF/Core ML runtime that
will execute it.

For a custom `.bin`/`.gguf` URL, the digest is whatever you pasted into the
SHA-256 box. Confirm it against the model card; leaving the box empty skips
verification for that download.
