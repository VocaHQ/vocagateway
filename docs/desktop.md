# Desktop app

The desktop app is VocaGateway with an installer and screens of its own. It needs
no Docker, Python or FFmpeg on the computer: install it, download a model, and
transcribe files or pair a phone. It is for macOS, Windows and Linux.

**Status: in development.** There is no published download yet. The
`Desktop app` workflow builds unsigned installers, and only the Linux arm64
build has been run outside CI so far.

| Transcribe | Phones |
| --- | --- |
| ![Transcribing two files](images/desktop/transcribe.png) | ![Pairing a phone](images/desktop/phones.png) |
| **Logs** | **Settings** |
| ![What the gateway did, newest first](images/desktop/logs.png) | ![Start at login, network access and the port](images/desktop/settings.png) |

## What is inside

| Part | What it does |
| --- | --- |
| `desktop/src-tauri/` | The shell, in Rust on [Tauri 2](https://tauri.app): windows, tray icon, settings, and transcribing files. Uses the system's own web view instead of shipping a browser |
| `desktop/ui/` | The app's screens. Plain modules without a build step, served by the packaged gateway at `/desktop/` |
| `desktop/server/` | The gateway itself, `app/` unchanged, packed by PyInstaller with Python, the speech engines and FFmpeg |
| `desktop/status/` | The page shown while the gateway starts, or when it cannot |

The speech engines are native code (sherpa-onnx, CTranslate2, Moonshine, TinyASR,
and MLX on Apple silicon), so packing the gateway does not change how fast it
transcribes.

The shell starts the packaged server and waits for it to report its address and
token. It then opens the app's page, already signed in. That page may call a
fixed list of shell commands. The gateway's own web UI, under **Settings →
Advanced settings**, may call none of them. If the shell quits or crashes, the server notices
its input closing and stops too.

Both UIs ask with a dialog of their own, never the browser's. Always write
`await confirm(…)`: without it, the answer counts as yes.

## Using it

- **Transcribe** takes dropped or chosen files and recordings. FFmpeg decodes
  them here, and the shell sends pieces of up to a minute, cut at quiet moments,
  to `/v1/audio/transcriptions`. So a file can be any length while the gateway's
  own limits stay as they are. Transcripts are kept until you quit, and written
  to disk only when you save them.
- **Voices** turns text into speech with a voice model you download there: listen
  to it, save it as MP3, or make a voice the default for the API. It speaks up to
  4096 characters at a time, and keeps neither the text nor the audio.
- **Models** downloads, switches and deletes speech models. The first one you
  download is put to use by itself.
- **Phones** shows the pairing code. Network access is **off** at first, so the
  gateway answers only this computer. Turning it on is what makes Windows ask
  about the firewall.
- **Logs** shows what the gateway did since it started, and opens the log file.
- **Settings** has start at login, the port, updates and Quit.

Closing the window leaves the gateway running for phones and other apps, unless
you turn that off in Settings. A gateway that crashes after running for a minute
or more is started again by itself.

If port 8765 is taken, usually by another VocaGateway, stop that one or choose
**Use another port**. The app remembers the new port, and phones paired with the
old one must pair again.

Tokens, configuration and models are where a native install keeps them:
`~/.config/vocagateway` and `~/.local/share/vocagateway`, on Windows under
`%USERPROFILE%`. The two therefore share models, but cannot run at the same time
on one port. Uninstalling the app leaves both folders in place.

The app decides the address and port itself, so `VOCAGATEWAY_BIND_HOST` and
`VOCAGATEWAY_PORT` have no effect on it. Other variables in
[configuration.md](configuration.md) work if they are set for the app.

## Engines

| | sherpa-onnx | faster-whisper | Moonshine | TinyASR | MLX Audio |
| --- | --- | --- | --- | --- | --- |
| macOS, Apple silicon | yes | yes | yes | yes | yes |
| Windows x64 | yes | yes | yes | yes | — |
| Linux x64, arm64 | yes | yes | yes | yes | — |

`whisper.cpp`, WhisperKit and the `llama-server` used by
[transcript cleanup](cleanup.md) are not bundled. The gateway uses them if they
are installed. On macOS it also looks in Homebrew's folders.

## Building it

You need git, [uv](https://docs.astral.sh/uv/), Node 22.18 or later, Rust, and
[Tauri's system packages](https://tauri.app/start/prerequisites/). Each system
builds its own installer; there is no cross-building.

```bash
cd desktop
npm ci
npm run server   # the packaged gateway, in desktop/server/dist
npm run dev      # the app, using that server
npm run build    # installers, in desktop/src-tauri/target/release/bundle
```

Run `npm run server` again after changing `app/` or `ui/`. It builds the web
interface and the TinyASR library first, and ends with a self-test that fails if
those, an engine or FFmpeg are missing. `server/smoke.py` starts and stops the
result the way the shell does.

FFmpeg comes from the `imageio-ffmpeg` wheel, pinned by hash in
`desktop/server/requirements.txt` with the other build tools. It is a GPL build.

## Before a public release

- **Signing.** macOS blocks unsigned downloads and Windows warns about them.
  This needs an Apple Developer ID with notarization, and a Windows certificate.
  The server build reads `APPLE_SIGNING_IDENTITY`, because notarization covers
  every library inside the app.
- **AppImage.** Linux gets `.deb` and `.rpm` only. The AppImage tool re-links
  every library it finds, and fails on the private copies the speech engines
  carry.
- **Updates.** The app can look for a newer release, but installing it is manual.
  Tauri's updater needs its own signing key and a place to publish from.
- **Size.** The packaged server is about 500 MB unpacked, a quarter of it a
  full-featured FFmpeg. An audio-only build would be far smaller.
