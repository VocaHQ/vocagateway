# Text to speech: design

**Status: steps 1 to 4 are built, and Phonon 31M was added as a second model. See
[api.md](api.md#text-to-speech) for how to use them.** This is the design they came from. It covers hosting text-to-speech
models on the gateway and using them with an API key ([#33](https://github.com/VocaHQ/vocagateway/issues/33)
asked for one such model).

## What people get

- `POST /v1/audio/speech`, compatible with OpenAI's, so existing tools work by
  changing the base URL.
- A **Voices** page: download a model, pick a default voice, type a sentence, listen.
- The same setup as today: one gateway, API keys, no cloud.

```sh
curl http://127.0.0.1:8765/v1/audio/speech \
  -H "Authorization: Bearer $VOCAGATEWAY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"input": "Your meeting starts at 3.", "voice": "F1", "language": "en"}' \
  -o speech.mp3
```

## First model: Supertonic 3

`sherpa-onnx`, which the gateway already ships, can run it, so there is no new
dependency. Tested with `sherpa-onnx` 2.0.4 on an M1 Pro, CPU only, four threads.
Speech was checked by transcribing it again.

| Model | Download | Speed | Peak memory | Result |
| --- | --- | --- | --- | --- |
| **Supertonic 3 INT8** | 122 MB | about 7× real time | 360 MB | Read times, prices and names. 10 voices, 31 languages; Hindi also checked |
| Kokoro 1.0 INT8 | 126 MB | 1.2–1.3× | 445 MB | **Drops words** |
| Kitten nano 0.8 | 29 MB | – | – | No audio |
| Piper Hindi (pratham) | 20 MB | – | – | No audio. Training data is non-commercial |

`sherpa-onnx` 2.x removed espeak-ng, which turned text into sounds for the last
three. Kitten and Piper produce nothing without it. Kokoro falls back to a word
list and skips the rest: "The train leaves at 14:35 from platform 7 and costs $20"
was spoken as "The train leaves at, from platform and costs". It also writes the
skipped words to the log. We cannot go back to 1.x, because some recognition
models need 2.0.4.

So those models wait until the gateway produces the sounds itself, probably with
espeak-ng as a separate GPL-3.0 component, which AGPL-3.0 allows.

Supertonic's weights are under OpenRAIL, which permits commercial use but
restricts some uses. The model card must say so before download.

## API

| Field | Meaning |
| --- | --- |
| `input` | Required. Up to 4,096 characters, as in OpenAI's API |
| `voice` | A voice of the selected model. OpenAI names such as `alloy` use the default voice, so existing clients work |
| `language` | Our addition. Defaults to the one set on the Voices page |
| `response_format` | `mp3` (default), `opus`, `aac`, `flac`, `wav` or `pcm` (24 kHz, 16-bit, mono) |
| `speed` | 0.25 to 4. Default 1 |
| `model` | A voice model's id. Other names are ignored, as for transcription |

`GET /v1/audio/voices` lists voices and languages. `GET /v1/capabilities` gains a
`speech` block, so clients can tell whether it is available. Errors keep the
current shape and add `speech_unavailable`, `invalid_voice` and `text_too_long`.

## How it fits in

A new `app/speech/` package, built like `app/cleanup/`: its own catalog, manager
and settings. It is not another transcription engine, because the gateway selects
one of those at a time and people will want both.

| Reused as is | New |
| --- | --- |
| `ModelManager`: downloads, SHA-256 pins, deletion | `app/speech/catalog.py`: models, voices, languages, licences |
| FFmpeg, now also for encoding | `app/speech/engine.py`: the `sherpa-onnx` adapter |
| Tokens, error format, idle unloading pattern | `app/speech/service.py`: queue, limits, encoding |

- **Queue.** One request speaks at a time, the rest wait in a bounded line. Two at
  once took 7.1 s against 5.2 s for one, so each caller would wait longer.
  Transcription keeps its own queue; both still share the CPU.
- **Streaming.** Audio is sent as each part finishes. For 39 s of speech the first
  part was ready after 2.6 s instead of 5.4 s. Splitting on sentences first should
  shorten that.
- **Cancelling.** If the client leaves, the runtime's callback stops the work.
- **Privacy.** Text and audio are never stored or logged. Only timings are kept,
  in memory, as for transcription.

## API keys

Today a key can only transcribe, and the page says so. Keys therefore get
permissions, `transcribe` and `speak`, chosen when creating one. Existing keys
keep transcribing only. An unknown permission in the token file grants nothing.

## Not included

- **Voice cloning.** It needs a consent design first. Models that depend on it,
  such as ZipVoice, stay out.
- **Breeze TTS 2** (#33). Its licence is non-commercial and it needs an NVIDIA GPU
  with 8 to 14 GB. It fits better later, as a server the operator runs themselves.
- **Conversation** (speech in, speech out in one connection).

## Order of work

Each step is one pull request and useful alone.

1. `app/speech/` with Supertonic 3, and `POST /v1/audio/speech` returning a whole file.
2. Key permissions.
3. The Voices page, with a listening test, and the API page and docs.
4. Streaming.
5. A sounds component, which unlocks Kokoro, Piper and Kitten.

Before step 1 ships: measure on Linux amd64 and arm64 and in the container, have
people listen to each voice (a transcript proves words, not quality), and confirm
which voice is which, because the model file numbers them.

## Decisions

1. **Supertonic 3 is the first model**, with its OpenRAIL licence shown before
   download. Starting with Kokoro (Apache 2.0) would have meant doing step 5 first.
2. **Each API key has its own permissions.** Existing keys do not gain speech.
