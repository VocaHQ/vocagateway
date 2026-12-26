"""Turns generated speech into the audio format a client asked for."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import MappingProxyType

from app.audio import reap
from app.errors import SpeechProcessError
from app.speech.engine import Speech

# The range over which one FFmpeg tempo filter keeps every sample.
_SLOWEST_FILTER = 0.5
_FASTEST_FILTER = 2


@dataclass(frozen=True, slots=True)
class AudioFormat:
    media_type: str
    container: str
    codec: str
    options: tuple[str, ...] = ()


FORMATS: MappingProxyType[str, AudioFormat] = MappingProxyType(
    {
        "mp3": AudioFormat("audio/mpeg", "mp3", "libmp3lame", ("-b:a", "128k")),
        "opus": AudioFormat("audio/ogg", "ogg", "libopus", ("-b:a", "48k")),
        "aac": AudioFormat("audio/aac", "adts", "aac", ("-b:a", "128k")),
        "flac": AudioFormat("audio/flac", "flac", "flac"),
        "wav": AudioFormat("audio/wav", "wav", "pcm_s16le"),
        # What OpenAI's API sends, and what clients that play it raw assume.
        "pcm": AudioFormat("audio/pcm", "s16le", "pcm_s16le", ("-ar", "24000")),
    }
)


async def encode(
    speech: Speech, response_format: str, speed: float, ffmpeg_binary: str = "ffmpeg"
) -> bytes:
    process = await asyncio.create_subprocess_exec(
        ffmpeg_binary,
        *_arguments(speech.sample_rate, FORMATS[response_format], speed),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        encoded, _ = await process.communicate(speech.samples)
    except BaseException:
        await reap(process)
        raise
    if process.returncode != 0 or not encoded:
        raise SpeechProcessError("FFmpeg could not encode the speech.")
    return _with_wav_length(encoded) if response_format == "wav" else encoded


def _arguments(sample_rate: int, output: AudioFormat, speed: float) -> list[str]:
    return [
        *str.split("-nostdin -hide_banner -loglevel error -f s16le -ac 1 -ar"),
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
