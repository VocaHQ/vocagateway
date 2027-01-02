from __future__ import annotations

import ipaddress
import os
import secrets
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

DEFAULT_HANDY_FALLBACK_MODEL = "handy-computer/whisper-base-gguf/whisper-base-Q8_0.gguf"
WILDCARD_BIND_HOST = "0.0.0.0"
WILDCARD_BIND_HOSTS = frozenset((WILDCARD_BIND_HOST, "::"))
APP_DIR_NAME = "vocagateway"
DEFAULT_MAXIMUM_UPLOAD_BYTES = 26_214_400
# How long one recording may be. Five minutes matches the longest recording the
# phone apps offer. An operator can move it with VOCAGATEWAY_MAX_DURATION_SECONDS
# within the bounds below, and `GET /health` reports the value in force.
DEFAULT_MAXIMUM_DURATION_SECONDS = 300
MINIMUM_DURATION_LIMIT_SECONDS = 10
# The duration limit must never promise more than the upload limit can carry.
# The apps upload 16 kHz mono 16-bit WAV, 32 kB per second, so ten minutes is
# 19.2 MB and fits the 25 MiB ceiling with room for the header and multipart
# wrapping. Compressed uploads (M4A, WebM, Ogg) are far smaller. Uncompressed
# WAV at a higher rate or in stereo reaches the byte ceiling first; that is the
# upload limit doing its job, not a reason to raise it.
MAXIMUM_DURATION_LIMIT_SECONDS = 600
MINIMUM_TOKEN_LENGTH = 32
CONFIGURATION_DIRECTORY_MODE = 0o700
TOKEN_FILE_MODE = 0o600
TOKEN_SECRET_BYTES = 48
FILE_WRITE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL
TRUTHY_VALUES = frozenset(("1", "true", "yes", "on"))
FALSY_VALUES = frozenset(("0", "false", "no", "off"))
# Hosts an operator may point transcript cleanup at. The runtime is part of the
# local deployment, not a service to be reached across a network: loopback for a
# native install, a private address or a bare Compose service name for a
# container. Anything routable is refused at startup rather than silently
# turning a "runs on your gateway" promise into a request to somebody else.
LOOPBACK_HOST_NAMES = frozenset(("localhost", "127.0.0.1", "::1"))
MAXIMUM_PORT = 65_535
# Compose used to ship a sidecar service literally named `cleanup`. That
# service is gone; the runtime is in the image. An operator who kept
# VOCAGATEWAY_CLEANUP_ENDPOINT=cleanup:8080 would otherwise hit a dead
# hostname while the in-image worker sat unused.
REMOVED_CLEANUP_SIDECAR_HOST = "cleanup"
# What cargo calls a shared library, where it is not the Linux name.
TINYASR_LIBRARY_NAMES = MappingProxyType({"darwin": "libtinyasr.dylib", "win32": "tinyasr.dll"})
CLEANUP_PROFILE_CHOICES = frozenset(("auto", "compact", "full"))


def format_host_port(host: str, port: int) -> str:
    """Format a listener address without pretending it is a browsable URL."""
    display_host = f"[{host}]" if ":" in host else host
    return f"{display_host}:{port}"


def local_webui_url(host: str, port: int) -> str:
    """Return a URL suitable for opening the WebUI on the gateway machine itself."""
    if host == "::":
        host = "::1"
    elif host in WILDCARD_BIND_HOSTS:
        host = "127.0.0.1"
    return f"http://{format_host_port(host, port)}/"


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, "").strip() or default


def _env_flag(name: str) -> bool | None:
    """A tri-state environment switch: on, off, or "the operator said nothing".

    The difference matters for cleanup, where an unset variable has to leave the
    saved WebUI choice alone rather than override it with a default.
    """
    raw = _env(name).lower()
    if raw in TRUTHY_VALUES:
        return True
    return False if raw in FALSY_VALUES else None


def _env_seconds(name: str) -> float | None:
    raw = _env(name)
    if not raw:
        return None
    try:
        seconds = float(raw)
    except ValueError as error:
        raise RuntimeError(f"{name} must be a number of seconds.") from error
    return seconds


def _env_codes(name: str) -> tuple[str, ...]:
    raw = _env(name)
    codes = (code.strip() for code in raw.replace(";", ",").split(","))
    return tuple(code for code in codes if code)


def _cleanup_profile(raw: str) -> str | None:
    choice = raw.strip().lower()
    if not choice:
        return None
    return choice if choice in CLEANUP_PROFILE_CHOICES else None


def parse_local_endpoint(raw: str, *, name: str) -> tuple[str, int]:
    """Parse `host:port`, refusing anything that is not part of this deployment.

    No scheme, no path, no credentials: a URL would invite a redirect or a proxy
    into a path that is deliberately a raw socket to a fixed address. The old
    Compose sidecar hostname `cleanup` is refused too: that service no longer
    exists, and leaving it set would miss the in-image runtime.
    """
    if "://" in raw or "/" in raw or "@" in raw:
        raise RuntimeError(f"{name} must be host:port, without a scheme or path.")
    host, separator, port_text = raw.rpartition(":")
    if not separator or not host or not port_text.isdigit():
        raise RuntimeError(f"{name} must be host:port.")
    host = host.strip("[]")
    port = int(port_text)
    if not 1 <= port <= MAXIMUM_PORT:
        raise RuntimeError(f"{name} has a port outside 1-{MAXIMUM_PORT}.")
    if host.lower() == REMOVED_CLEANUP_SIDECAR_HOST:
        raise RuntimeError(
            f"{name} names the old Compose sidecar host "
            f"'{REMOVED_CLEANUP_SIDECAR_HOST}', which is no longer part of this "
            "deployment. Unset it to use the in-image runtime, or point it at a "
            "service you run yourself under a different name (for example "
            "my-cleanup:8080)."
        )
    if not _is_local_host(host):
        raise RuntimeError(
            f"{name} must name a loopback address, a private address, or a "
            "container service on this deployment's own network."
        )
    return host, port


def _is_local_host(host: str) -> bool:
    if host.lower() in LOOPBACK_HOST_NAMES:
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        # Not an address at all. A bare label with no dots is a Compose service
        # name on the deployment's own private network; a dotted name is a
        # public DNS name and is refused.
        return "." not in host and bool(host)
    return address.is_loopback or address.is_private


def _env_path(name: str, default: Path) -> Path:
    configured_path = _env(name)
    if not configured_path:
        return default
    return Path(configured_path).expanduser()


def _optional_path(name: str) -> Path | None:
    configured_path = _env(name)
    return Path(configured_path).expanduser() if configured_path else None


def _default_token_file() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME", "~/.config")).expanduser()
    return base / APP_DIR_NAME / "token"


def _default_config_file() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME", "~/.config")).expanduser()
    return base / APP_DIR_NAME / "config.json"


def _read_token_file(path: Path, *, empty_is_missing: bool = False) -> str | None:
    try:
        file_status = path.stat()
    except FileNotFoundError:
        if path.is_symlink():
            raise RuntimeError(f"Bootstrap token path is a broken symbolic link: {path}.") from None
        return None
    except OSError as error:
        raise RuntimeError(f"Unable to inspect bootstrap token file {path}: {error}.") from error
    if not stat.S_ISREG(file_status.st_mode):
        raise RuntimeError(f"Bootstrap token path is not a regular file: {path}.")
    try:
        token = path.read_text(encoding="utf-8").strip()
    except OSError as error:
        raise RuntimeError(f"Unable to read bootstrap token file {path}: {error}.") from error
    if not token and empty_is_missing:
        return None
    if not token:
        raise RuntimeError(f"Bootstrap token file is empty: {path}.")
    return token


def _existing_file_token() -> tuple[str | None, Path]:
    token_file = _env_path("VOCAGATEWAY_TOKEN_FILE", _default_token_file())
    source_file = _optional_path("VOCAGATEWAY_TOKEN_SOURCE_FILE")
    if source_file is not None:
        source_token = _read_token_file(source_file, empty_is_missing=True)
        if source_token:
            return source_token, source_file
    return _read_token_file(token_file), token_file


@dataclass(frozen=True, slots=True)
class Settings:
    _concurrent_default: ClassVar[int] = 2
    _concurrent_cap: ClassVar[int] = 4
    _queued_default: ClassVar[int] = 16
    _queued_cap: ClassVar[int] = 32
    _queue_timeout: ClassVar[float] = 300.0
    _queue_timeout_floor: ClassVar[float] = 0.05
    _queue_timeout_cap: ClassVar[float] = 600.0
    token: str
    data_dir: Path
    whisper_binary: Path
    whisper_model: Path
    engine: str = "auto"
    handy_binary: Path = Path("/Applications/Handy.app/Contents/MacOS/handy")
    handy_model: str | None = None
    handy_fallback_model: str | None = DEFAULT_HANDY_FALLBACK_MODEL
    vocamac_app: Path = Path("/Applications/VocaMac.app")
    vocamac_model: str | None = None
    whisperkit_binary: str = "whisperkit-cli"
    # Optional override for the `whisper-server` that keeps a whisper.cpp model
    # resident. Unset means "the sibling of whisper_binary, else PATH".
    whisper_server_binary: Path | None = None
    # `quality` (the default) keeps whisper.cpp's narrowed beam search;
    # `fast` decodes greedily, which is cheaper on a CPU-only host and may cost
    # accuracy on accented or noisy audio. See app/models/whisper_cpp.py.
    whisper_decoder_preset: str = "quality"
    # The tinyasr shared library. Unset means where scripts/build_tinyasr.py
    # puts it, in the data directory.
    tinyasr_library: Path | None = None
    models_dir: Path | None = None
    config_path: Path = Path("~/.config/vocagateway/config.json")
    token_file: Path = Path("~/.config/vocagateway/token")
    bind_host: str = "0.0.0.0"
    port: int = 8765
    maximum_upload_bytes: int = DEFAULT_MAXIMUM_UPLOAD_BYTES
    maximum_duration_seconds: int = DEFAULT_MAXIMUM_DURATION_SECONDS
    retention_hours: int = 24
    delete_successful_audio: bool = True
    maximum_concurrent_transcriptions: int = _concurrent_default
    # How many phones may wait for a decode slot. 0 is fail-fast
    # (the old 50 ms 503). 16 covers a room of devices on a 16 GB host without
    # letting a wedged client pile requests up forever.
    maximum_queued_transcriptions: int = _queued_default
    # How long a request may wait for its decode to start, counted from arrival
    # and including FFmpeg, before `engine_overloaded`. Five minutes covers a
    # line of short clips on Apple silicon; a hung decode still surfaces before
    # the 600 s cap.
    transcription_queue_timeout_seconds: float = _queue_timeout
    debug: bool = False
    # Transcript cleanup. Every one of these is an *override*: None or empty
    # means "the operator said nothing here", which leaves the saved WebUI
    # choice in charge. A set value wins over the UI and is reported as locked
    # rather than pretending a save changed it.
    cleanup_enabled: bool | None = None
    cleanup_mode: str | None = None
    cleanup_model: str | None = None
    cleanup_timeout_seconds: float | None = None
    cleanup_languages: tuple[str, ...] = ()
    cleanup_auto_language: str | None = None
    # Operator-only. An explicit `llama-server` executable for the gateway to
    # launch, or an address of a server the operator runs themselves. The
    # container image sets the first to the runtime it built; a native install
    # leaves it unset and the gateway looks on PATH. Setting the address gives
    # up gateway-controlled warm-up and idle unloading, because the gateway
    # then does not own the process.
    cleanup_binary: Path | None = None
    cleanup_endpoint: tuple[str, int] | None = None
    cleanup_api_key: str | None = None
    # How the managed llama-server is launched. None or "auto" picks compact or
    # full from this host. "compact" and "full" force one set of flags.
    cleanup_profile: str | None = None

    def resolved_models_dir(self) -> Path:
        if self.models_dir is None:
            return self.data_dir / "models"
        return self.models_dir

    def resolved_tinyasr_library(self) -> Path:
        if self.tinyasr_library is None:
            return self.data_dir / "lib" / TINYASR_LIBRARY_NAMES.get(sys.platform, "libtinyasr.so")
        return self.tinyasr_library

    @classmethod
    def from_env(cls) -> Settings:
        token = _env("VOCAGATEWAY_TOKEN")
        if token:
            token_file = _env_path("VOCAGATEWAY_TOKEN_FILE", _default_token_file())
        else:
            file_token, token_file = _existing_file_token()
            token = file_token or cls._generate_token(token_file)
        if len(token) < MINIMUM_TOKEN_LENGTH:
            raise RuntimeError(
                "Set VOCAGATEWAY_TOKEN to at least 32 characters or create "
                f"{cls._display_path(token_file)} with mode 600."
            )
        default_data_dir = (
            Path(os.environ.get("XDG_DATA_HOME", "~/.local/share")).expanduser() / APP_DIR_NAME
        )
        data_dir = _env_path("VOCAGATEWAY_DATA_DIR", default_data_dir)
        models_override = _env("VOCAGATEWAY_MODELS_DIR")
        return cls(
            token=token,
            data_dir=data_dir,
            whisper_binary=Path(
                _env("VOCAGATEWAY_WHISPER_BINARY", "/opt/homebrew/bin/whisper-cli")
            ).expanduser(),
            whisper_model=Path(
                _env(
                    "VOCAGATEWAY_WHISPER_MODEL",
                    "~/.local/share/whisper.cpp/models/ggml-base.en.bin",
                )
            ).expanduser(),
            engine=_env("VOCAGATEWAY_ENGINE", "auto").lower(),
            handy_binary=Path(
                _env(
                    "VOCAGATEWAY_HANDY_BINARY",
                    "/Applications/Handy.app/Contents/MacOS/handy",
                )
            ).expanduser(),
            handy_model=_env("VOCAGATEWAY_HANDY_MODEL") or None,
            handy_fallback_model=_env(
                "VOCAGATEWAY_HANDY_FALLBACK_MODEL",
                DEFAULT_HANDY_FALLBACK_MODEL,
            )
            or None,
            vocamac_app=Path(
                _env("VOCAGATEWAY_VOCAMAC_APP", "/Applications/VocaMac.app")
            ).expanduser(),
            vocamac_model=_env("VOCAGATEWAY_VOCAMAC_MODEL") or None,
            whisperkit_binary=_env("VOCAGATEWAY_WHISPERKIT_BINARY", "whisperkit-cli"),
            whisper_server_binary=_optional_path("VOCAGATEWAY_WHISPER_SERVER_BINARY"),
            whisper_decoder_preset=_env("VOCAGATEWAY_WHISPER_DECODER_PRESET", "quality").lower(),
            tinyasr_library=_optional_path("VOCAGATEWAY_TINYASR_LIBRARY"),
            models_dir=Path(models_override).expanduser()
            if models_override
            else data_dir / "models",
            config_path=_env_path("VOCAGATEWAY_CONFIG_FILE", _default_config_file()),
            token_file=token_file,
            bind_host=_env("VOCAGATEWAY_BIND_HOST", "0.0.0.0"),
            port=int(_env("VOCAGATEWAY_PORT", "8765")),
            retention_hours=int(_env("VOCAGATEWAY_RETENTION_HOURS", "24")),
            delete_successful_audio=_env("VOCAGATEWAY_DELETE_SUCCESSFUL_AUDIO", "true").lower()
            in TRUTHY_VALUES,
            debug=_env("VOCAGATEWAY_DEBUG", "false").lower() in TRUTHY_VALUES,
            **cls._cleanup_env(),
            **cls._admission_env(),
        )

    @property
    def token_file_display(self) -> str:
        return self._display_path(self.token_file)

    @classmethod
    def _admission_env(cls) -> dict[str, Any]:
        return {
            "maximum_duration_seconds": cls._bounded_int(
                "VOCAGATEWAY_MAX_DURATION_SECONDS",
                DEFAULT_MAXIMUM_DURATION_SECONDS,
                MINIMUM_DURATION_LIMIT_SECONDS,
                MAXIMUM_DURATION_LIMIT_SECONDS,
            ),
            "maximum_concurrent_transcriptions": cls._bounded_int(
                "VOCAGATEWAY_MAX_CONCURRENT_TRANSCRIPTIONS",
                cls._concurrent_default,
                1,
                cls._concurrent_cap,
            ),
            "maximum_queued_transcriptions": cls._bounded_int(
                "VOCAGATEWAY_MAX_QUEUED_TRANSCRIPTIONS",
                cls._queued_default,
                0,
                cls._queued_cap,
            ),
            "transcription_queue_timeout_seconds": cls._bounded_float(
                "VOCAGATEWAY_TRANSCRIPTION_QUEUE_TIMEOUT_SECONDS",
                cls._queue_timeout,
                cls._queue_timeout_floor,
                cls._queue_timeout_cap,
            ),
        }

    @classmethod
    def _bounded_int(cls, name: str, default: int, minimum: int, maximum: int) -> int:
        raw = _env(name)
        if not raw:
            return default
        try:
            parsed = int(raw)
        except ValueError as error:
            raise RuntimeError(f"{name} must be an integer.") from error
        if not minimum <= parsed <= maximum:
            raise RuntimeError(f"{name} must be between {minimum} and {maximum}.")
        return parsed

    @classmethod
    def _bounded_float(cls, name: str, default: float, minimum: float, maximum: float) -> float:
        raw = _env(name)
        if not raw:
            return default
        try:
            seconds = float(raw)
        except ValueError as error:
            raise RuntimeError(f"{name} must be a number of seconds.") from error
        if not minimum <= seconds <= maximum:
            raise RuntimeError(f"{name} must be between {minimum} and {maximum}.")
        return seconds

    @classmethod
    def _cleanup_env(cls) -> dict[str, Any]:
        endpoint = _env("VOCAGATEWAY_CLEANUP_ENDPOINT")
        return {
            "cleanup_enabled": _env_flag("VOCAGATEWAY_CLEANUP_ENABLED"),
            "cleanup_mode": _env("VOCAGATEWAY_CLEANUP_MODE").lower() or None,
            "cleanup_model": _env("VOCAGATEWAY_CLEANUP_MODEL") or None,
            "cleanup_timeout_seconds": _env_seconds("VOCAGATEWAY_CLEANUP_TIMEOUT_SECONDS"),
            "cleanup_languages": _env_codes("VOCAGATEWAY_CLEANUP_LANGUAGES"),
            "cleanup_auto_language": _env("VOCAGATEWAY_CLEANUP_AUTO_LANGUAGE").lower() or None,
            "cleanup_binary": _optional_path("VOCAGATEWAY_CLEANUP_BINARY"),
            "cleanup_endpoint": (
                parse_local_endpoint(endpoint, name="VOCAGATEWAY_CLEANUP_ENDPOINT")
                if endpoint
                else None
            ),
            "cleanup_api_key": _env("VOCAGATEWAY_CLEANUP_API_KEY") or None,
            "cleanup_profile": _cleanup_profile(_env("VOCAGATEWAY_CLEANUP_PROFILE")),
        }

    @classmethod
    def _display_path(cls, path: Path | str) -> str:
        """Render paths with `~` instead of an absolute home prefix for operators."""
        text = str(path)
        home = str(Path.home())
        home_prefix = f"{home}{os.sep}"
        if home and (text == home or text.startswith(home_prefix)):
            remainder = text[len(home) :]
            return f"~{remainder}"
        return text

    @classmethod
    def _generate_token(cls, token_file: Path) -> str:
        """First-run friendly default: create a private token automatically."""
        token = secrets.token_urlsafe(TOKEN_SECRET_BYTES)
        try:
            cls._write_token(token_file, token)
        except OSError as error:
            raise RuntimeError(
                f"Unable to write generated bootstrap token to "
                f"{cls._display_path(token_file)}: {error}."
            ) from error
        return token

    @classmethod
    def _write_token(cls, token_file: Path, token: str) -> None:
        token_file.parent.mkdir(parents=True, exist_ok=True)
        token_file.parent.chmod(CONFIGURATION_DIRECTORY_MODE)
        descriptor = os.open(token_file, FILE_WRITE_FLAGS, TOKEN_FILE_MODE)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as token_handle:
                token_handle.write(f"{token}\n")
        except OSError:
            token_file.unlink(missing_ok=True)
            raise
