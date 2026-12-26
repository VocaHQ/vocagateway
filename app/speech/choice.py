"""Finds the installed voice model that can do what a request asks."""

from __future__ import annotations

from dataclasses import dataclass

from starlette import status

from app import errors
from app.speech import alphabets
from app.speech.catalog import SpeechModel, Voice
from app.speech.manager import SpeechManager


@dataclass(frozen=True, slots=True)
class Wanted:
    """What the client asked for. None leaves it to the gateway."""

    text: str
    voice: str | None = None
    language: str | None = None
    model: str | None = None


@dataclass(frozen=True, slots=True)
class Choice:
    model: SpeechModel
    voice: Voice
    # None when the model works it out from the text.
    language: str | None


def choose(manager: SpeechManager, wanted: Wanted) -> Choice:
    """The default model if it fits, otherwise another installed one that does."""
    models = _candidates(manager, wanted.model)
    if wanted.voice and not any(model.voice(wanted.voice) for model in models):
        raise unknown_voice(models)
    voices = [(model, voice) for model in models for voice in _voices(manager, model, wanted)]
    for model, voice in voices:
        if _speaks(model, voice, wanted):
            return Choice(model, voice, _language(voice, wanted))
    codes = {code for entry in voices for code in _languages(*entry)}
    known = ", ".join(sorted(codes))
    raise refused("language_unsupported", f"The installed voices for this request speak {known}.")


def unknown_voice(models: list[SpeechModel]) -> errors.APIProblem:
    known = ", ".join(voice.id for model in models for voice in model.voices)
    return refused("invalid_voice", f"Choose one of these voices: {known}.")


def refused(code: str, message: str) -> errors.APIProblem:
    return errors.APIProblem(status.HTTP_422_UNPROCESSABLE_CONTENT, code, message)


def _candidates(manager: SpeechManager, named: str | None) -> list[SpeechModel]:
    # Clients written for OpenAI send a model name of theirs, which means nothing here.
    if named and named.startswith("speech:"):
        return [manager.require_model(named)]
    manager.require_model()
    return manager.installed()


def _voices(manager: SpeechManager, model: SpeechModel, wanted: Wanted) -> list[Voice]:
    """The voices of *model* that may speak, the preferred one first."""
    if wanted.voice:
        named = model.voice(wanted.voice)
        return [named] if named else []
    default = manager.default_voice(model)
    return [default, *(voice for voice in model.voices if voice != default)]


def _languages(model: SpeechModel, voice: Voice) -> tuple[str, ...]:
    return voice.languages or model.languages


def _speaks(model: SpeechModel, voice: Voice, wanted: Wanted) -> bool:
    spoken = _languages(model, voice)
    if wanted.language and wanted.language not in spoken:
        return False
    # Hindi, for one, is also written in Latin letters. Someone who says so means it.
    readable = (*spoken, "en") if wanted.language else spoken
    return alphabets.language_for(wanted.text, readable) is not None


def _language(voice: Voice, wanted: Wanted) -> str | None:
    return wanted.language or alphabets.language_for(wanted.text, voice.languages)
