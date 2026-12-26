"""Turns generated speech into the audio format a client asked for."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import MappingProxyType

from app.audio import reap
from app.errors import SpeechProcessError
from app.speech.engine import Speech

# The range over which one FFmpeg tempo filter keeps every sample.
_SLOWEST_FILTER = 0.5
_FASTEST_FILTER = 2
_READ_BYTES = 65_536


@dataclass(frozen=True, slots=True)
class AudioFormat:
    media_type: str
    container: str
    codec: str
    options: tuple[str, ...] = ()


FORMATS: MappingProxyType[str, AudioFormat] = MappingProxyType(
    {
        "mp3": AudioFormat("audio/mpeg", "mp3", "libmp3lame", ("-b:a", "128k")),
        # Short pages, or the first second would be held back.
        "opus": AudioFormat(
            "audio/ogg", "ogg", "libopus", ("-b:a", "48k", "-page_duration", "20000")
        ),
        "aac": AudioFormat("audio/aac", "adts", "aac", ("-b:a", "128k")),
        "flac": AudioFormat("audio/flac", "flac", "flac"),
        "wav": AudioFormat("audio/wav", "wav", "pcm_s16le"),
        # What OpenAI's API sends, and what clients that play it raw assume.
        "pcm": AudioFormat("audio/pcm", "s16le", "pcm_s16le", ("-ar", "24000")),
    }
)


async def encode(
    pieces: AsyncIterator[Speech],
    response_format: str,
    speed: float,
    ffmpeg_binary: str = "ffmpeg",
) -> AsyncIterator[bytes]:
    """Encode *pieces* as they arrive."""
    encoded = _encoded(pieces, FORMATS[response_format], speed, ffmpeg_binary)
    if response_format != "wav":
        async for chunk in encoded:
            yield chunk
        return
    # A wav file starts with its length, so it can only be sent whole.
    yield _with_wav_length(b"".join([part async for part in encoded]))


async def _encoded(
    pieces: AsyncIterator[Speech], output: AudioFormat, speed: float, ffmpeg_binary: str
) -> AsyncIterator[bytes]:
    first = await anext(pieces)
    process = await asyncio.create_subprocess_exec(
        ffmpeg_binary,
        *_arguments(first.sample_rate, output, speed),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=True,
    )
    async with _fed(process, first, pieces) as feeder:
        async for chunk in _output(process):
            yield chunk
        await feeder
        if await process.wait() != 0:
            raise SpeechProcessError("FFmpeg could not encode the speech.")


@asynccontextmanager
async def _fed(
    process: asyncio.subprocess.Process, first: Speech, pieces: AsyncIterator[Speech]
) -> AsyncIterator[asyncio.Task[None]]:
    feeder = asyncio.create_task(_feed(process, first, pieces))
    try:
        yield feeder
    finally:
        await _stop(process, feeder)


async def _stop(process: asyncio.subprocess.Process, feeder: asyncio.Task[None]) -> None:
    feeder.cancel()
    # Until this returns, the model may still be speaking.
    await asyncio.wait((feeder,))
    await reap(process)


async def _output(process: asyncio.subprocess.Process) -> AsyncIterator[bytes]:
    assert process.stdout is not None
    while chunk := await process.stdout.read(_READ_BYTES):
        yield chunk


async def _feed(
    process: asyncio.subprocess.Process, first: Speech, pieces: AsyncIterator[Speech]
) -> None:
    stdin = process.stdin
    assert stdin is not None
    try:
        stdin.write(first.samples)
        async for piece in pieces:
            await stdin.drain()
            stdin.write(piece.samples)
        await stdin.drain()
    except (BrokenPipeError, ConnectionResetError):
        # FFmpeg stopped early. Its exit status says so.
        return
    finally:
        stdin.close()


def _arguments(sample_rate: int, output: AudioFormat, speed: float) -> list[str]:
    return [
        *str.split("-nostdin -hide_banner -loglevel error"),
        # The format is known. Before version 8, FFmpeg would otherwise read several
        # seconds of audio to work it out before passing any of it on.
        *str.split("-probesize 32 -analyzeduration 0"),
        *str.split("-f s16le -ac 1 -ar"),
        str(sample_rate),
        *("-i", "pipe:0", "-af", _tempo(speed), "-c:a", output.codec),
        *output.options,
        *("-f", output.container, "pipe:1"),
    ]


def _tempo(speed: float) -> str:
    """Change the pace after generation, keeping the pitch.

    Asking the model itself for fast or slow speech makes it drop words.
    """
    first = min(max(speed, _SLOWEST_FILTER), _FASTEST_FILTER)
    rest = speed / first
    return f"atempo={first},atempo={rest}"


def _with_wav_length(encoded: bytes) -> bytes:
    """Fill in the sizes FFmpeg leaves open when it writes to a pipe.

    Players show such a file as hours long, or refuse it.
    """
    start = encoded.index(b"data") + 4
    riff = (len(encoded) - 8).to_bytes(4, "little")
    length = (len(encoded) - start - 4).to_bytes(4, "little")
    return b"".join((encoded[:4], riff, encoded[8:start], length, encoded[start + 4 :]))
