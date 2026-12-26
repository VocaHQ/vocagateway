"""Finds the installed voice model that can do what a request asks."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from starlette import status

from app import errors
from app.speech.catalog import SpeechModel, Voice
from app.speech.manager import SpeechManager


@dataclass(frozen=True, slots=True)
class Wanted:
    """What the client asked for. None leaves it to the gateway."""

    text: str
    voice: str | None = None
    language: str | None = None
    model: str | None = None


def choose(manager: SpeechManager, wanted: Wanted) -> tuple[SpeechModel, Voice]:
    """The default model if it fits, otherwise another installed one that does."""
    models = _candidates(manager, wanted.model)
    with_voice = [entry for entry in models if wanted.voice is None or entry.voice(wanted.voice)]
    if not with_voice:
        raise unknown_voice(models)
    for model in with_voice:
        if _speaks(model, wanted):
            voice = model.voice(wanted.voice) if wanted.voice else None
            return model, voice or manager.default_voice(model)
    codes = {code for entry in with_voice for code in entry.languages}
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


def _speaks(model: SpeechModel, wanted: Wanted) -> bool:
    if wanted.language and wanted.language not in model.languages:
        return False
    return not model.latin_only or _mostly_latin(wanted.text)


def _mostly_latin(text: str) -> bool:
    letters = [character for character in text if character.isalpha()]
    latin = [letter for letter in letters if unicodedata.name(letter, "").startswith("LATIN")]
    return len(latin) * 2 >= len(letters)
