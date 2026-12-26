# Using the gateway from your own software

Send a recording and get the text back, or [send text and get speech
back](#text-to-speech). The endpoints follow OpenAI's audio API, so most tools
that accept a custom OpenAI base URL work with them. Everything goes to the
machine running the gateway and nowhere else.

## 1. Create an API key

Open the WebUI, go to **API**, name what will use the key, choose what it may do,
and copy it. It is shown once: the gateway stores only a SHA-256 digest.

A key has the permissions `transcribe`, `speak` or both, and can always read
`/v1/capabilities`. Keys made before permissions existed only transcribe.
Everything else answers `403 api_key_not_allowed`. The gateway token and device tokens also work here,
but they have full control of the gateway, so do not give them to other software.

To create a key without the WebUI, use the gateway token:

```sh
curl http://127.0.0.1:8765/v1/admin/tokens \
  -H "Authorization: Bearer $VOCAGATEWAY_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"label": "Meeting notes script", "kind": "api", "permissions": ["transcribe", "speak"]}'
```

The key is `token` in the answer. `GET /v1/admin/tokens` lists keys without their
secrets, and `DELETE /v1/admin/tokens/{id}` revokes one at once.

## 2. Send a recording

```sh
export VOCAGATEWAY_API_KEY="paste your key"

curl http://127.0.0.1:8765/v1/audio/transcriptions \
  -H "Authorization: Bearer $VOCAGATEWAY_API_KEY" \
  -F file=@recording.mp3 \
  -F language=en
```

```json
{"text": "Hello from the gateway."}
```

Python, with OpenAI's library:

```python
# pip install openai
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8765/v1",
    api_key=os.environ["VOCAGATEWAY_API_KEY"],
)
with open("recording.mp3", "rb") as audio:
    result = client.audio.transcriptions.create(
        model="whisper-1",  # required by the library, ignored by the gateway
        file=audio,
    )
print(result.text)
```

JavaScript:

```js
// Node.js 20 or later. Save as transcribe.mjs
import { openAsBlob } from "node:fs";

const form = new FormData();
form.set("file", await openAsBlob("recording.mp3"), "recording.mp3");

const response = await fetch("http://127.0.0.1:8765/v1/audio/transcriptions", {
  method: "POST",
  headers: { Authorization: `Bearer ${process.env.VOCAGATEWAY_API_KEY}` },
  body: form,
});
const result = await response.json();
if (!response.ok) throw new Error(result.error.message);
console.log(result.text);
```

From another machine, replace `127.0.0.1:8765` with an address from **Pair & test**.
Call the API from a server or script rather than from a web page: the gateway
sends no CORS headers, and a key in a page is visible to every visitor.

## Request

`POST /v1/audio/transcriptions`, as `multipart/form-data`:

| Field | Meaning |
| --- | --- |
| `file` | Required. wav, mp3, m4a, mp4, flac, ogg, opus or webm. Up to 25 MiB and `VOCAGATEWAY_MAX_DURATION_SECONDS` (300 by default). Recognised by its content type, or by its file name when that is missing or `application/octet-stream` |
| `language` | A code such as `en`. Omitted or `auto`: detected, if the model can. `hinglish_roman` asks for Hinglish in Latin script |
| `cleanup` | `off` (default) or `conservative`, which corrects the text with the [cleanup model](cleanup.md). Name the `language` too: English left on `auto` is not corrected |
| `model` | Accepted and ignored. The model selected in the WebUI is used |
| `response_format` | `json` (default), `text`, `srt`, `vtt` or `verbose_json`. See [subtitles](#subtitles-and-timestamps) |
| `timestamp_granularities[]` | Only `segment`; `word` is refused |
| `stream` | Not supported; `true` is refused. See [live transcription](#live-transcription) |

Other fields, such as `prompt` and `temperature`, are ignored.

With `cleanup=conservative`, the headers `X-Voca-Cleanup-Status`, `-Reason`,
`-Model` and `-Duration-Ms` say what happened.

## Subtitles and timestamps

```sh
curl http://127.0.0.1:8765/v1/audio/transcriptions \
  -H "Authorization: Bearer $VOCAGATEWAY_API_KEY" \
  -F file=@recording.mp3 \
  -F response_format=srt > recording.srt
```

`srt` and `vtt` are subtitle files. `verbose_json` has the same times as data, in
seconds:

```json
{"task": "transcribe", "language": "en", "duration": 3.2, "text": "Hello there. How are you?",
 "segments": [{"id": 0, "start": 0.0, "end": 1.1, "text": "Hello there."}]}
```

`language` repeats what you asked for, `auto` included.

Times come from the model, never from a guess. faster-whisper, whisper.cpp,
WhisperKit and Moonshine report them, as do Whisper models on MLX. On
sherpa-onnx and for other MLX models it depends on the model. Handy and VocaMac
do not report them.

Without times, `srt` and `vtt` answer `422 timestamps_unavailable`, and
`verbose_json` has an empty `segments`. Cleanup rewrites the transcript, so it
cannot be combined with these formats.

## Text to speech

First download a voice model on the WebUI's **Voices** page, where you can also
listen to the voices and choose the default one. You can install several:

| Model | Download | Voices | Languages | Licence |
| --- | --- | --- | --- | --- |
| Supertonic 3 | 129 MB | 10 | 31, including Hindi | [OpenRAIL-M](https://huggingface.co/Supertone/supertonic-3/blob/main/LICENSE): commercial use is allowed, some uses are forbidden |
| Phonon 31M | 69 MB | 16, American and British | English | [Apache 2.0](https://huggingface.co/gradium/phonon-31m-en/blob/main/LICENSE) |
| ZONOS3-Mini | 1.4 GB | 24 | 10: English, French, German, Hindi, Italian, Korean, Mandarin, Portuguese, Spanish, Telugu | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |

Phonon starts speaking sooner. ZONOS3-Mini runs only natively on a Mac with Apple
silicon, uses its GPU and about 1.6 GB of memory. For Phonon, an x86 processor needs
AVX2, which most have had since about 2015. Without the WebUI, use the gateway token:

```sh
curl -X POST http://127.0.0.1:8765/v1/admin/speech/models/speech:supertonic-3/download \
  -H "Authorization: Bearer $VOCAGATEWAY_TOKEN"
```

`GET /v1/admin/speech/models` shows the progress. Then, with a key that has the
`speak` permission:

```sh
curl http://127.0.0.1:8765/v1/audio/speech \
  -H "Authorization: Bearer $VOCAGATEWAY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"input": "Your meeting starts at 3.", "voice": "F1", "language": "en"}' \
  -o speech.mp3
```

Python, with OpenAI's library:

```python
# pip install openai
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8765/v1",
    api_key=os.environ["VOCAGATEWAY_API_KEY"],
)
with client.audio.speech.with_streaming_response.create(
    model="tts-1",  # required by the library; the gateway chooses
    voice="F1",
    input="Your meeting starts at 3.",
) as response:
    response.stream_to_file("speech.mp3")
```

JavaScript:

```js
// Node.js 20 or later. Save as speak.mjs
import { writeFile } from "node:fs/promises";

const response = await fetch("http://127.0.0.1:8765/v1/audio/speech", {
  method: "POST",
  headers: {
    Authorization: `Bearer ${process.env.VOCAGATEWAY_API_KEY}`,
    "Content-Type": "application/json",
  },
  body: JSON.stringify({ input: "Your meeting starts at 3.", voice: "F1" }),
});
if (!response.ok) throw new Error((await response.json()).error.message);
await writeFile("speech.mp3", response.body);
```

`POST /v1/audio/speech` takes JSON:

| Field | Meaning |
| --- | --- |
| `input` | Required. Up to 4,096 characters |
| `voice` | An `id` from `GET /v1/audio/voices`, such as `F1` or `Harper`. Omitted, or an OpenAI name such as `alloy`: the default voice |
| `language` | A code such as `en` or `hi`. Omitted or `auto`: the model works from the text |
| `response_format` | `mp3` (default), `opus`, `aac`, `flac`, `wav`, or `pcm` (24 kHz, 16-bit, mono, no header) |
| `speed` | 0.25 to 4. Default 1. Above 2 it is hard to understand |
| `model` | `speech:supertonic-3`, `speech:phonon-31m-en` or `speech:zonos3-mini`. Omitted, or any other name such as `tts-1`: the gateway chooses |

The gateway chooses the default model, unless only another installed one has the
voice you asked for or can speak the language. Hindi text goes to Supertonic even
when Phonon is the default. A voice or model you name is never replaced: if it
cannot speak the text, the answer is `422 language_unsupported`.

A ZONOS3 voice speaks only the `languages` listed for it. Send `language` for text
in French, German, Italian, Portuguese or Spanish: from the letters alone it cannot
be told from English, so an English voice would read it.

The audio is sent while it is still being spoken, so a player that streams can
start after the first sentence. `wav` is the exception: it is sent whole, because
the file starts with its length. To listen as it arrives, with FFmpeg installed:

```sh
curl -N http://127.0.0.1:8765/v1/audio/speech \
  -H "Authorization: Bearer $VOCAGATEWAY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"input": "Your meeting starts at 3. Please bring the report.", "voice": "F1"}' \
  | ffplay -autoexit -nodisp -loglevel error -
```

If the model fails part way, the connection closes before the answer is complete,
so treat an interrupted download as an error.

`GET /v1/audio/voices` lists the voices, languages and formats of the default model,
and the ids of all installed `models`. Add `?model=speech:phonon-31m-en` for another
one. One request is
spoken at a time and the rest wait. Text and audio are not stored or logged.

## Errors

```json
{"error": {"code": "unauthorized", "message": "A valid bearer token is required.", "recoverable": false}}
```

| Status | Codes | What to do |
| --- | --- | --- |
| 400 | `unsupported_response_format`, `unsupported_timestamp_granularity`, `cleanup_not_supported`, `streaming_not_supported` | Change the request |
| 401 | `unauthorized` | The key is missing, wrong or revoked |
| 403 | `api_key_not_allowed` | The key lacks the permission for this |
| 411 | `length_required` | Send `Content-Length`; chunked uploads are refused |
| 413 | `audio_too_large` | Send a smaller file, or compress it |
| 415 | `unsupported_audio_type` | Convert it to a supported type |
| 422 | `audio_empty`, `silent_audio`, `invalid_audio`, `invalid_language`, `language_unsupported`, `timestamps_unavailable` | Retrying will not help |
| 422 | `text_empty`, `text_too_long`, `invalid_voice`, `language_unsupported`, `unsupported_response_format`, `streaming_not_supported` | Speech: change the request |
| 404 | `unknown_model` | Speech: that voice model is not installed |
| 502 | `transcription_failed`, `speech_failed` | The engine failed; try again |
| 503 | `engine_unavailable`, `engine_overloaded` | No model is ready, or the queue is full. Wait and retry |
| 503 | `speech_unavailable` | No voice model is installed |

Extra requests wait their turn, so allow a generous client timeout. The first
request after a restart may also wait for the model to load.

## Other endpoints

- `GET /health/ready` needs no key. `200` means a model can transcribe.
- `GET /v1/capabilities` reports the version, cleanup and speech support, and whether
  the selected model can stream.

### Live transcription

`WS /v1/stream` is experimental and needs a model that supports streaming. Send
the key in the `Authorization` header, then `{"type": "start", "sample_rate": 16000}`, then mono 32-bit
float PCM as binary messages, then `{"type": "finish"}`. The gateway answers with
`ready`, `partial` and `complete` messages.

## Before you share a key

Keep port `8765` off the public internet. Over plain HTTP anyone on the network
can read the key and the audio, so use [Tailscale](tailscale.md) or an
[HTTPS reverse proxy](../README.md#https-reverse-proxy-vps) beyond a network you
trust.
