from __future__ import annotations

import asyncio
import json
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from app import scripts, system
from app.catalog import CatalogModel
from app.errors import EngineUnavailableError, LanguageUnsupportedError, TranscriptionProcessError
from app.models.base import EngineHealth, EngineTranscription, Segment, TranscriptionOptions
from app.models.warmup import prefetch_model_paths
from app.models.whisper_server import (
    START_TIMEOUT_SECONDS,
    WhisperServerUnavailable,
    WhisperServerWorker,
    elapsed_ms,
    resolve_server_binary,
    time_budget,
)

MILLISECONDS_PER_SECOND = 1000
TRANSCRIPTION_TIMEOUT_SECONDS = 75.0
# One deadline covers the whole request. A cold worker may still spend the model
# load budget before it can decode, but the inference and any CLI fallback then
# share what is left of it instead of each starting a fresh 75 s clock — which
# is how a single recording used to be able to keep the caller waiting for
# minutes.
REQUEST_DEADLINE_SECONDS = START_TIMEOUT_SECONDS + TRANSCRIPTION_TIMEOUT_SECONDS
MAXIMUM_ERROR_MESSAGE_LENGTH = 200
# whisper-cli defaults to a beam of 5 with 5 greedy candidates, which is tuned for
# batch transcription of long recordings. Dictation clips are short and the decoder
# dominates on a CPU-only host, so the gateway narrows the search: measured on a
# 17 s clip with ggml-tiny.en and the GPU disabled, `-t <cores> -bs 2 -bo 2` cut the
# run from 1.83 s to 0.77 s with no change to the transcript. Temperature fallback
# stays on — it is what rescues a degenerate segment from a repetition loop.
DECODER_BEAM_SIZE = 2
DECODER_BEST_OF = 2
QUALITY_PRESET = "quality"
FAST_PRESET = "fast"


@dataclass(frozen=True, slots=True)
class DecoderSearch:
    beam_size: int
    best_of: int


# `fast` asks for greedy decoding — whisper.cpp picks the greedy sampler
# whenever the beam size is not above 1, which drops the per-token search to a
# single candidate. That is cheaper on a CPU-only host and can cost accuracy on
# accented or noisy audio, so `quality` stays the default until a WER comparison
# on the target machine says otherwise. Temperature fallback stays on in both.
DECODER_PRESETS = MappingProxyType(
    {
        QUALITY_PRESET: DecoderSearch(DECODER_BEAM_SIZE, DECODER_BEST_OF),
        FAST_PRESET: DecoderSearch(beam_size=1, best_of=1),
    }
)


def decoder_search(preset: str | None) -> DecoderSearch:
    """The search a preset name asks for, falling back to the documented default."""
    named = DECODER_PRESETS.get((preset or "").strip().lower())
    return named or DECODER_PRESETS[QUALITY_PRESET]


class WhisperCppEngine:
    """whisper.cpp adapter backed by a resident worker, with a one-shot CLI fallback.

    When the build ships `whisper-server` next to `whisper-cli`, the model and
    the accelerator context stay loaded in a private loopback process between
    requests instead of being rebuilt per clip. Hosts without that binary keep
    the original behavior: one `whisper-cli` run per transcription.
    """

    def __init__(
        self,
        binary: Path,
        model: Path,
        catalog_model: CatalogModel | None = None,
        *,
        cpu_threads: int = 0,
        server_binary: Path | None = None,
        decoder_preset: str | None = None,
    ) -> None:
        self.binary = binary
        self.model = model
        self.catalog_model = catalog_model
        self.cpu_threads = system.inference_thread_count(cpu_threads)
        search = decoder_search(decoder_preset)
        self.beam_size = search.beam_size
        self.best_of = search.best_of
        self._worker = self._build_worker(resolve_server_binary(binary, server_binary))

    async def health(self) -> EngineHealth:
        ready = self.binary.is_file() and self.model.is_file()
        model_name = self.model.name
        return EngineHealth(ready=ready, name=f"whisper.cpp:{model_name}")

    async def warmup(self) -> int:
        if not (await self.health()).ready:
            return 0
        advised = await asyncio.to_thread(prefetch_model_paths, [self.model])
        await self._start_worker(None)
        # A resident worker holds the whole model, which is what the readiness
        # report means by warmed bytes. The advised page count only stands in
        # for it when the transcription path is still the one-shot CLI.
        return self.model.stat().st_size if self.model_is_resident else advised

    @property
    def max_parallel_decodes(self) -> int:
        # A resident whisper-server holds a model mutex. The CLI fallback is a
        # fresh process per clip, so two of those can overlap. A worker that is
        # merely stopped (idle offload, a crash) still counts as one: the next
        # clip restarts it, and a second clip would `reclaim()` the worker out
        # from under the first. Only a worker that cannot start is dropped,
        # which is when every clip really does run through the CLI.
        if self._worker is None:
            return 2
        return 1

    @property
    def model_is_resident(self) -> bool:
        return self._worker is not None and self._worker.is_running

    def unload(self) -> None:
        if self._worker is not None:
            self._worker.stop()

    async def transcribe(
        self, audio_path: Path, options: TranscriptionOptions
    ) -> EngineTranscription:
        await self._require_ready()
        language = self._decoder_language(options.language)
        deadline = time.monotonic() + REQUEST_DEADLINE_SECONDS
        clip = _Clip(audio_path, language, options.timestamps)
        outcome = await self._resident_transcription(clip, deadline)
        if outcome is None:
            outcome = await _CliRun(self, clip).transcribe(deadline)
        self._require_fixed_output_script(outcome.text)
        return outcome

    def _build_worker(self, server_binary: Path | None) -> WhisperServerWorker | None:
        if server_binary is None:
            return None
        return WhisperServerWorker(
            server_binary,
            self.model,
            cpu_threads=self.cpu_threads,
            beam_size=self.beam_size,
            best_of=self.best_of,
        )

    async def _start_worker(self, deadline: float | None) -> bool:
        """Bring the resident worker up, reporting whether this call loaded it."""
        worker = self._worker
        if worker is None:
            return False
        try:
            return await worker.ensure_started(deadline=deadline)
        except WhisperServerUnavailable:
            self._retire_worker()
            return False

    def _retire_worker(self) -> None:
        """A build that cannot serve will not serve later either.

        Dropping the worker keeps every following request from paying the
        start timeout again before falling back to the CLI. Selecting another
        model or engine rebuilds the adapter and tries once more.
        """
        self.unload()
        self._worker = None

    async def _resident_transcription(
        self, clip: _Clip, deadline: float
    ) -> EngineTranscription | None:
        pending = self._worker
        if pending is not None:
            # A previous clip that timed out or was cancelled may still be
            # decoding inside the worker; this drops that worker rather than
            # queueing this recording behind it.
            await pending.reclaim()
        load_started = time.monotonic()
        loaded_now = await self._start_worker(deadline)
        worker = self._worker
        if worker is None:
            return None
        load_ms = elapsed_ms(load_started) if loaded_now else 0
        inference_started = time.monotonic()
        try:
            transcript = await worker.transcribe(
                clip.audio_path, clip.language, timestamps=clip.timestamps, deadline=deadline
            )
        except WhisperServerUnavailable:
            worker.stop()
            return None
        return replace(
            transcript,
            text=_collapse_whitespace(transcript.text),
            model_load_ms=load_ms,
            inference_ms=elapsed_ms(inference_started),
        )

    def _decoder_language(self, requested: str) -> str:
        model = self.catalog_model
        if model is None or model.decoder_language_code is None:
            return requested
        if requested != "auto" and requested not in model.language_codes:
            supported = ", ".join(model.language_codes)
            raise LanguageUnsupportedError(
                f"The selected model supports only {supported}; choose that output mode or Auto."
            )
        return model.decoder_language_code

    def _require_fixed_output_script(self, transcript: str) -> None:
        model = self.catalog_model
        if model is None or model.decoder_language_code is None or len(model.language_codes) != 1:
            return
        output_language = model.language_codes[0]
        if not scripts.transcript_matches_language(transcript, output_language):
            raise LanguageUnsupportedError(
                f"The model did not produce the required {output_language} writing system."
            )

    async def _require_ready(self) -> None:
        health = await self.health()
        if not health.ready:
            raise EngineUnavailableError("The whisper.cpp binary or selected model is unavailable.")


@dataclass(frozen=True, slots=True)
class _Clip:
    audio_path: Path
    language: str
    timestamps: bool = False


class _CliRun:
    """One `whisper-cli` process: the fallback when no resident worker is available."""

    def __init__(self, engine: WhisperCppEngine, clip: _Clip) -> None:
        self.engine = engine
        self.clip = clip

    async def transcribe(self, deadline: float | None = None) -> EngineTranscription:
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="vocagateway-transcript-") as temporary:
            output_stem = Path(temporary) / "result"
            arguments = _build_arguments(
                self.engine, self.clip.audio_path, output_stem, self.clip.language
            )
            if self.clip.timestamps:
                arguments.remove("-nt")
                arguments.append("-oj")
            await _execute_whisper_cpp(
                arguments, time_budget(deadline, TRANSCRIPTION_TIMEOUT_SECONDS)
            )
            transcript = _read_output_text(output_stem.with_suffix(".txt"))
            segments: tuple[Segment, ...] = ()
            if self.clip.timestamps:
                segments = _read_output_segments(output_stem.with_suffix(".json"))
        return EngineTranscription(
            text=transcript, inference_ms=elapsed_ms(started), segments=segments
        )


def _collapse_whitespace(transcript: str) -> str:
    """One dictation line out of whisper.cpp's per-segment output.

    Both paths print a segment per line — the server also indents each with a
    leading space — and a client pastes the transcript into a single field.
    """
    return " ".join(transcript.split())


def _build_arguments(
    engine: WhisperCppEngine, audio: Path, output: Path, language: str
) -> list[str]:
    arguments = [str(engine.binary), "-m", str(engine.model), "-f", str(audio)]
    arguments.extend(["-otxt", "-of", str(output), "-np", "-nt"])
    arguments.extend(["-t", str(engine.cpu_threads)])
    arguments.extend(["-bs", str(engine.beam_size), "-bo", str(engine.best_of)])
    if language != "auto":
        arguments.extend(["-l", language])
    return arguments


async def _execute_whisper_cpp(arguments: list[str], budget: float) -> None:
    process = await asyncio.create_subprocess_exec(
        *arguments,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, stderr = await asyncio.wait_for(process.communicate(), timeout=budget)
    except TimeoutError as error:
        process.kill()
        await process.wait()
        raise TranscriptionProcessError("Transcription timed out.") from error
    if process.returncode != 0:
        message = (stderr or b"").decode("utf-8", errors="replace").strip()
        detail = message[-MAXIMUM_ERROR_MESSAGE_LENGTH:]
        raise TranscriptionProcessError(f"whisper.cpp exited unsuccessfully: {detail}")


def _read_output_text(output_path: Path) -> str:
    if not output_path.is_file():
        raise TranscriptionProcessError("whisper.cpp did not produce a transcript.")
    transcript = _collapse_whitespace(output_path.read_text(encoding="utf-8"))
    if not transcript:
        raise TranscriptionProcessError("The transcription result was empty.")
    return transcript


def _read_output_segments(output_path: Path) -> tuple[Segment, ...]:
    try:
        # A model can split a character across two segments.
        document = json.loads(output_path.read_text(encoding="utf-8", errors="replace"))
        entries = [
            (entry["offsets"], _collapse_whitespace(entry["text"]))
            for entry in document["transcription"]
        ]
        return tuple(
            Segment(
                offsets["from"] / MILLISECONDS_PER_SECOND,
                offsets["to"] / MILLISECONDS_PER_SECOND,
                text,
            )
            for offsets, text in entries
            if text
        )
    except (OSError, ValueError, LookupError) as error:
        raise TranscriptionProcessError("whisper.cpp did not report timestamps.") from error
