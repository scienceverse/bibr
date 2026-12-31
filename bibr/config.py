import contextlib
import hashlib
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal, cast
from urllib.parse import quote as _url_quote
from urllib.parse import urlparse, urlunparse

from pydantic import (
    AliasChoices,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    NoDecode,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    SettingsError,
)

# Safe at import time: bibr.exceptions has no bibr dependencies, so no cycle.
from bibr.exceptions import ConfigurationError


def _compute_code_hash() -> str:
    """Compute a short hash of bibr source for automatic cache versioning.

    Returns a deterministic hash that changes only when Python source files
    change, so container restarts without code changes preserve the cache.

    Memoized after first call — every serve process imports
    ``bibr.config`` independently, so eager evaluation at import time used
    to walk every ``*.py`` under the package per worker startup. Most
    callers never read ``CacheOptions.version``, so deferring keeps the
    cold-start cost off the critical path entirely.
    """
    global _CODE_HASH_CACHED
    if _CODE_HASH_CACHED is not None:
        return _CODE_HASH_CACHED
    h = hashlib.sha256()
    pkg_dir = Path(__file__).parent
    for f in sorted(pkg_dir.rglob("*.py")):
        try:
            h.update(f.read_bytes())
        except OSError:
            continue
    _CODE_HASH_CACHED = f"auto-{h.hexdigest()[:8]}"
    return _CODE_HASH_CACHED


_CODE_HASH_CACHED: str | None = None


_ENV_FILE = ".env"

#: Replaces the dotenv fallback chain outright. Unset keeps the default chain;
#: empty disables dotenv loading; otherwise an ``os.pathsep``-separated list of
#: paths, merged in the same last-wins order.
ENV_FILE_OVERRIDE_VAR = "BIBR_ENV_FILE"
# Set to 1/true to make every settings model ignore ``.env`` files (the
# process environment still applies). For harnesses and CI: a run that pins its
# variables in the environment must not inherit the twenty-first one from a
# developer's ``.env`` in the checkout or from ``~/.bibr/.env``.
DOTENV_DISABLE_VAR = "BIBR_DISABLE_DOTENV"


def dotenv_disabled() -> bool:
    """True when ``BIBR_DISABLE_DOTENV`` asks bibr to ignore every ``.env`` file."""
    return os.environ.get(DOTENV_DISABLE_VAR, "").strip().lower() in {"1", "true", "yes", "on"}


def dotenv_disabled_by() -> str | None:
    """The variable that turns ``.env`` loading off right now, or None.

    ``BIBR_DISABLE_DOTENV``, or a ``BIBR_ENV_FILE`` that lists no path. The
    config tools name it when they refuse to write a file nothing would read.
    """
    if dotenv_disabled():
        return DOTENV_DISABLE_VAR
    override = os.environ.get(ENV_FILE_OVERRIDE_VAR)
    if override is not None and not any(override.split(os.pathsep)):
        return ENV_FILE_OVERRIDE_VAR
    return None


def dotenv_enable_hint(variable: str) -> str:
    """How to turn ``.env`` loading back on after *variable* turned it off."""
    if variable == DOTENV_DISABLE_VAR:
        return f"Unset {variable}"
    return f"Set {variable} to a file path or unset it"


def dotenv_files_present() -> list[Path]:
    """The ``.env`` files bibr would read right now, in load order."""
    return [path.resolve() for path in _default_env_files() if path.is_file()]


def _default_env_files() -> tuple[Path, ...]:
    """Dotenv fallback chain: ``~/.bibr/.env`` first, CWD ``./.env`` last.

    pydantic-settings' ``DotEnvSettingsSource`` reads ``env_file`` entries in
    order and merges them key-by-key, later files overriding earlier ones —
    and silently skips any path that doesn't exist. Listing the CWD file last
    means it wins when both are present, while running ``bibr`` from a
    directory with no local ``.env`` still picks up user-global config from
    ``~/.bibr/.env`` instead of silently losing it. Computed fresh on every
    call (not cached at import time) so it reflects the current CWD/home.

    ``BIBR_ENV_FILE`` replaces the chain: an ``os.pathsep``-separated list of
    paths (same last-wins merge), or an empty value to load no dotenv file at
    all. The empty form is what makes a process hermetic from whatever ``.env``
    happens to sit in its CWD or home — the test suite sets it for exactly that
    reason, and it is equally useful for containers and CI. A per-model
    ``_env_file=`` argument still outranks this.

    ``BIBR_DISABLE_DOTENV`` empties the chain too, so ``bibr config``,
    ``bibr preset`` and ``bibr setup`` neither report nor write a file the
    settings ignore.
    """
    if dotenv_disabled():
        return ()
    override = os.environ.get(ENV_FILE_OVERRIDE_VAR)
    if override is not None:
        return tuple(Path(part) for part in override.split(os.pathsep) if part)
    return (Path.home() / ".bibr" / ".env", Path(".env"))


def _section(prefix: str) -> SettingsConfigDict:
    """Build a SettingsConfigDict for a sub-model reading ``.env`` with ``prefix``."""
    return SettingsConfigDict(
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        env_prefix=prefix,
        extra="ignore",
        # The literal ``null`` sets None on nullable fields, so section fields
        # can be set to their documented null from the environment just like
        # top-level fields already could. Empty values are NOT ignored here:
        # a blank still masks lower layers (see ``_BibrSettings``'s
        # before-validator), so ``ML_*_MODEL_ID=`` still disables the model
        # and ``BIBR_RESOLVER_SOURCES=`` still means the resolver tier.
        env_parse_none_str="null",
    )


class _NoInterpolationDotEnvSource(DotEnvSettingsSource):
    """``.env`` source with python-dotenv ``${VAR}`` interpolation disabled.

    Interpolation is on by default in python-dotenv (used under the hood by
    pydantic-settings) and silently shell-expands ``${VAR}`` references inside
    values — e.g. an API key or Redis password literally containing ``${HOME}``
    is mangled on load. bibr always wants ``.env`` values read verbatim, and
    ``env_utils.parse_env`` shares this reader so ``preset diff``/``show``
    displays exactly what the runtime loads.
    """

    def _read_env_file(self, file_path: Path):
        from pydantic_settings.sources.utils import parse_env_vars

        from bibr.env_utils import read_dotenv

        file_vars = read_dotenv(file_path, encoding=self.env_file_encoding or "utf8")
        return parse_env_vars(
            file_vars,
            self.case_sensitive,
            self.env_ignore_empty,
            self.env_parse_none_str,
        )


# Field-name markers that identify a secret (API key / password / token).
# Shared by the repr/model_dump redaction (audit M3) and the cache-fingerprint
# scrub so the two can't drift.
#
# End-anchored, mirroring ``config_introspect._SECRET_RE``. An unanchored
# substring match classified every ``*_max_tokens`` field as a secret, which
# excluded eleven LLM budget knobs from ``compute_behavior_fingerprint`` — so
# changing LLM_MAX_TOKENS or REF_PARSE_MAX_TOKENS left the serve cache
# namespace byte-identical and results produced under the old budget were
# silently re-served.
_SECRET_NAME_MARKERS = ("api_key", "password", "token", "secret", "api_email")


def _is_secret_name(name: str | None) -> bool:
    return str(name).lower().endswith(_SECRET_NAME_MARKERS)


def _redacted_url(name: str, value):
    """A ``*url`` field's value with its user-info password and query secrets
    masked (``REDIS_PASSWORD`` is URL-encoded into ``redis.url``); else unchanged."""
    if isinstance(value, str) and str(name).lower().endswith("url"):
        from bibr.utils.redact import redact_url_secrets

        return redact_url_secrets(value)
    return value


def _with_redis_password(url: str, password: str) -> str:
    """*url* with URL-encoded *password* in its user-info, unless it carries one.

    A user name is kept (``redis://default@host`` for a Redis 6 ACL user), and
    a password containing ``@ : / ? #`` still authenticates. A host-less
    ``unix:///path/redis.sock`` gets ``unix://:password@/path/redis.sock``,
    which redis-py reads the same way.
    """
    parsed = urlparse(url)
    if parsed.password is not None:
        return url
    user, _, hostport = parsed.netloc.rpartition("@")
    netloc = f"{user}:{_url_quote(password, safe='')}@{hostport}"
    return urlunparse(parsed._replace(netloc=netloc))


def _redis_server(url: str) -> tuple[str, str | int] | None:
    """The server *url* connects to: its socket path, or its host and port."""
    parsed = urlparse(url)
    if parsed.scheme == "unix":
        return ("unix", parsed.path) if parsed.path else None
    return (parsed.hostname, parsed.port or 6379) if parsed.hostname else None


def _same_redis_server(url: str, other: str) -> bool:
    server = _redis_server(url)
    return server is not None and server == _redis_server(other)


def _split_csv_env(value, *, lower: bool = False):
    """Accept a comma-separated env string or a list; normalize to tokens.

    A bare ``list[str]`` field is JSON-decoded by pydantic-settings, so the
    comma-separated form the field descriptions and ``docs/guides/mcp.md``
    prescribe raised ``SettingsError`` on the first attribute access of
    ``Settings`` anywhere — taking ``bibr serve`` down with an unhandled
    traceback. Pair with ``Annotated[list[str], NoDecode]``.
    """
    items = value
    if isinstance(items, str):
        text = items.strip()
        if text.startswith("["):
            # The JSON form is what pydantic-settings decodes natively and what
            # existing deployments already set — keep accepting it alongside
            # the comma-separated form the field descriptions prescribe.
            try:
                items = json.loads(text)
            except ValueError:
                items = text.split(",")
        else:
            items = text.split(",")
    if isinstance(items, (list, tuple)):
        cleaned = [str(item).strip() for item in items]
        return [item.lower() if lower else item for item in cleaned if item]
    return value


def _allows_none(annotation) -> bool:
    """Whether *annotation* accepts None (``X | None``), peeling Annotated."""
    import types
    import typing

    ann = annotation
    while typing.get_origin(ann) is typing.Annotated or hasattr(ann, "__metadata__"):
        args = typing.get_args(ann)
        if not args:
            break
        ann = args[0]
    origin = typing.get_origin(ann)
    if origin is typing.Union or isinstance(ann, types.UnionType):
        return type(None) in typing.get_args(ann)
    return ann is type(None)


def _is_list_annotation(annotation) -> bool:
    """Whether *annotation* is (or wraps) a ``list``."""
    import typing

    ann = annotation
    while typing.get_origin(ann) is typing.Annotated or hasattr(ann, "__metadata__"):
        args = typing.get_args(ann)
        if not args:
            break
        ann = args[0]
    if ann is list:
        return True
    origin = typing.get_origin(ann)
    if origin is list:
        return True
    if isinstance(ann, type) and issubclass(ann, list):
        return True
    if origin is typing.Union or str(type(origin)) == "<class 'types.UnionType'>":
        return any(_is_list_annotation(a) for a in typing.get_args(ann) if a is not type(None))
    return False


def _is_plain_str_annotation(annotation) -> bool:
    """Whether *annotation* is exactly ``str`` (nullable or not)."""
    import types
    import typing

    ann = annotation
    while typing.get_origin(ann) is typing.Annotated or hasattr(ann, "__metadata__"):
        args = typing.get_args(ann)
        if not args:
            break
        ann = args[0]
    if ann is str:
        return True
    origin = typing.get_origin(ann)
    if origin is typing.Union or isinstance(ann, types.UnionType):
        non_none = [a for a in typing.get_args(ann) if a is not type(None)]
        return len(non_none) == 1 and non_none[0] is str
    return False


# Section fields where a blank keeps its empty-string spelling instead of
# mapping to None. The per-call reasoning-effort overrides distinguish the
# two: ``None`` inherits ``llm.reasoning_effort`` while ``""`` is falsy, so
# ``OpenAIProvider.call_kwargs`` omits the parameter for that call. The
# pre-fix tree kept the blank as ``""`` (omitting it for the authors and
# citation calls); the literal ``null`` still spells ``None`` (inherit).
_BLANK_MEANS_OMIT_FIELDS = frozenset({"reasoning_effort_authors", "reasoning_effort_citations"})
_BLANK_MEANS_OMIT_ENV_NAMES = frozenset(
    {"LLM_REASONING_EFFORT_AUTHORS", "LLM_REASONING_EFFORT_CITATIONS"}
)


class _BibrSettings(BaseSettings):
    """Base for all bibr settings models.

    Swaps the default dotenv source for :class:`_NoInterpolationDotEnvSource` so
    ``${VAR}`` in ``.env`` values is never shell-interpolated on load.

    ``repr()`` and ``model_dump()`` mask secret-named fields (API keys, passwords,
    tokens), and the password inside ``*url`` fields, so a stray
    ``logger.debug(settings)`` / ``model_dump()`` can't leak plaintext
    credentials (audit M3). The stored value is untouched — only its
    serialized/printed form is redacted.
    """

    def __repr_args__(self):
        for name, value in super().__repr_args__():
            if value is not None and _is_secret_name(name):
                yield name, "***"
            else:
                yield name, _redacted_url(str(name), value)

    @model_serializer(mode="wrap")
    def _redact_secrets_on_dump(self, handler):
        data = handler(self)
        if isinstance(data, dict):
            for key, value in data.items():
                if value is not None and not isinstance(value, dict) and _is_secret_name(key):
                    data[key] = "***"
                else:
                    data[key] = _redacted_url(key, value)
        return data

    def __init__(self, **kwargs):
        # Resolve the CWD-then-home fallback chain fresh at instantiation time
        # unless the caller passed an explicit ``_env_file`` override (tests,
        # tooling) — that override must always win. ``BIBR_DISABLE_DOTENV``
        # empties the chain instead, for every section model alike.
        if "_env_file" not in kwargs:
            kwargs["_env_file"] = None if dotenv_disabled() else _default_env_files()
        super().__init__(**kwargs)

    @model_validator(mode="before")
    @classmethod
    def _empty_str_to_none_or_default(cls, data):
        """Give every blank value the meaning it had before empty-ignoring.

        A blank still masks lower layers (process env beats dotenv beats
        default) because the merged mapping already picked the highest layer's
        ``""`` before this runs — this only decides what ``""`` *means*:

        - nullable fields (``str | None``, ``int | None``, ``Literal | None``,
          ...) → None, so ``LLM_REASONING_EFFORT=`` still omits the parameter
          and ``ML_*_MODEL_ID=`` still disables the model. The per-call
          overrides ``LLM_REASONING_EFFORT_AUTHORS`` /
          ``LLM_REASONING_EFFORT_CITATIONS`` keep ``""`` instead: ``None``
          inherits the global effort while ``""`` omits the parameter for
          that call (see ``_BLANK_MEANS_OMIT_FIELDS``);
        - list fields → left alone (the CSV splitter turns ``""`` into ``[]``,
          so ``BIBR_RESOLVER_SOURCES=`` still means the resolver's own tier);
        - plain ``str`` fields → left alone (``""`` stays ``""``, as before);
        - every other non-nullable field (ints, floats, bools, Literals,
          dicts) → dropped so the default applies, which is the only way the
          ``bibr config example --full`` lines for those fields can load
          (on the old tree they failed instead). The literal ``null`` keeps
          working as an extra None spelling via ``env_parse_none_str``.
        """
        if not isinstance(data, dict):
            return data
        fields = cls.model_fields
        if cls.__name__ == "GlobalSettings":
            # Top-level keeps the pre-fix rule: every blank becomes None
            # (nullable fields disable; plain fields then fail, as before),
            # except HF_HUB_OFFLINE which Hugging Face's own library treats as
            # unset/off when blank or whitespace.
            for key, value in list(data.items()):
                if isinstance(value, str) and key.upper() == "HF_HUB_OFFLINE":
                    value = data[key] = value.strip()
                if value == "":
                    if key.upper() == "HF_HUB_OFFLINE":
                        del data[key]
                    else:
                        data[key] = None
            return data
        for key, value in list(data.items()):
            if value != "":
                continue
            finfo = fields.get(key)
            fname = key if finfo is not None else None
            if finfo is None:
                # Init kwargs may use an alias spelling (``OCR_SGLANG_GPUS``);
                # resolve it to the field so the same rule applies.
                for _fname, candidate in fields.items():
                    alias = candidate.validation_alias
                    names: tuple[str, ...] = ()
                    if isinstance(alias, AliasChoices):
                        names = tuple(str(c) for c in alias.choices)
                    elif isinstance(alias, str):
                        names = (alias,)
                    if key in names:
                        finfo = candidate
                        fname = _fname
                        break
                if finfo is None:
                    continue
            ann = finfo.annotation
            if _is_plain_str_annotation(ann) and (
                fname in _BLANK_MEANS_OMIT_FIELDS
                or (isinstance(key, str) and key.upper() in _BLANK_MEANS_OMIT_ENV_NAMES)
            ):
                # A blank per-call override omits the parameter for that call;
                # mapping it to None would inherit the global effort instead.
                continue
            if _allows_none(ann):
                data[key] = None
            elif _is_list_annotation(ann):
                continue
            elif _is_plain_str_annotation(ann):
                # A blank for a computed (factory) default — ``CACHE_VERSION=``
                # — means the computed value; a blank for an explicit string
                # default stays ``""``, as before.
                if finfo.default_factory is not None:
                    del data[key]
            else:
                del data[key]
        return data

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        no_interp = _NoInterpolationDotEnvSource(
            settings_cls,
            # Preserve the resolved env_file (incl. any ``_env_file`` override)
            # and encoding; fall back to the section defaults if absent.
            env_file=getattr(dotenv_settings, "env_file", _ENV_FILE),
            env_file_encoding=getattr(dotenv_settings, "env_file_encoding", "utf-8"),
        )
        return (init_settings, env_settings, no_interp, file_secret_settings)


# Model each provider gets when ``LLM_PROVIDER`` is set without ``LLM_MODEL``.
# ``bibr setup`` writes the same model (``setup_wizard.LLM_DEFAULTS``). Without
# this, a hand-set provider kept the Gemini default and the provider answered
# 404 for a model it does not serve.
DEFAULT_LLM_MODELS: dict[str, str] = {
    "google": "gemini-helium",
    "openai": "gpt-6-luna",
    # Haiku 5.5 is the recommended hosted extraction model
    # (docs/guides/extraction-models.md).
    "anthropic": "claude-haiku-5-5",
    "groq": "qwen/qwen3.8-27b",
    "ollama": "qwen4:35b-a3b",
}


class LlmOptions(_BibrSettings):
    """LLM client settings. Env: ``LLM_PROVIDER``, ``LLM_MODEL``, ``LLM_API_KEY``, ..."""

    model_config = _section("LLM_")

    provider: Literal["google", "openai", "anthropic", "groq", "ollama"] = Field(
        "google",
        description='LLM provider: "google" (default), "openai", "anthropic", "groq", or "ollama". '
        "Custom adapters added through bibr.clients.providers.register cannot be named here; "
        "set them on the settings object in code instead.",
    )
    model: str = Field(
        DEFAULT_LLM_MODELS["google"],
        description="Model name for the selected provider. Unset, it follows LLM_PROVIDER: "
        + ", ".join(f"{name} uses {model}" for name, model in DEFAULT_LLM_MODELS.items())
        + ". An openai provider with LLM_BASE_URL keeps this default, so name the served "
        "model there.",
    )
    model_revision: str | None = Field(
        None,
        description="Exact model revision/commit deployed (surfaced in qualification_provenance; "
        "null falls back to the expected revision only when LLM_MODEL is "
        "numind/NuExtract3-FP8).",
    )
    jinja_sha256: str | None = Field(
        None,
        description="sha256 of the deployed chat template (surfaced in qualification_provenance; "
        "null falls back to the expected template sha only when LLM_MODEL is "
        "numind/NuExtract3-FP8).",
    )
    api_key: str | None = Field(
        None,
        description="Generic API key for the openai provider and OpenAI-compatible endpoints. "
        "When set, it also takes precedence over GOOGLE_API_KEY, ANTHROPIC_API_KEY, and "
        "GROQ_API_KEY; clear LLM_API_KEY when switching to a provider-specific key.",
    )
    base_url: str | None = Field(
        None, description="Base URL override for custom OpenAI-compatible endpoints."
    )
    allow_insecure_http: bool = Field(
        False,
        description="Send the LLM API key over plain http:// to a public LLM_BASE_URL or "
        "OCR_VISION_BASE_URL host, and REF_LLM_API_KEY to a public REF_LLM_BASE_URL. The same "
        "goes for OPENAI_BASE_URL, ANTHROPIC_BASE_URL, GOOGLE_GEMINI_BASE_URL and GROQ_BASE_URL, "
        "which the providers' libraries read from the environment. Loopback "
        "and private-network hosts (RFC 1918 or tailnet addresses, single-label names, "
        ".local/.internal/.lan/.ts.net) never need it; public hosts default to HTTPS-only.",
    )
    chat_template_kwargs: Annotated[dict[str, Any], NoDecode] = Field(
        default_factory=dict,
        description="Chat-template options for custom OpenAI-compatible endpoints, e.g. "
        "LLM_CHAT_TEMPLATE_KWARGS='{\"enable_thinking\": false}'. Ignored for real OpenAI.",
    )
    ollama_base_url: str = Field(
        "http://localhost:11434", description="Ollama server URL (LLM_PROVIDER=ollama)."
    )
    reasoning_effort: str | None = Field(
        "minimal",
        description="Reasoning effort for reasoning models (minimal/low/medium/high; "
        "null disables the parameter for models that reject it).",
    )
    reasoning_effort_authors: str | None = Field(
        "low",
        description="Per-call reasoning effort override for the authors extraction call "
        "(benefits from more reasoning due to spatial/cross-reference logic).",
    )
    reasoning_effort_citations: str | None = Field(
        "low",
        description="Per-call reasoning effort override for the citation-linking call "
        "(benefits from more reasoning due to spatial/cross-reference logic).",
    )
    rate_limit_rpm: int = Field(
        60,
        ge=1,
        description="LLM rate limit in requests per minute. Guards a cloud provider's quota, "
        "so it is auto-lowered to 10 for the ollama provider and auto-raised to 600 for a "
        "managed local server or an LLM_BASE_URL on loopback, a private network or a tailnet "
        "(which have no external quota) — all unless set explicitly.",
    )
    # Max in-flight LLM requests (0 = unlimited). Local single-device servers
    # share one model/Metal or CUDA context and are often safest serialized;
    # cloud providers handle concurrency fine at the default.
    max_concurrency: int = Field(
        0,
        description="Max in-flight LLM requests (0 = unlimited). Set 1 to serialize against a "
        "local single-device server; cloud providers are fine at the default.",
    )
    temperature: float = Field(
        0.0,
        ge=0.0,
        description="Sampling temperature for OpenAI-compatible LLM responses.",
    )
    max_tokens: int = Field(65536, description="Max completion tokens for LLM responses.")
    title_max_tokens: int | None = Field(
        4096,
        ge=0,
        description="Max completion tokens for title/abstract/keywords extraction; 0 disables the task cap.",
    )
    authors_max_tokens: int | None = Field(
        8192,
        ge=0,
        description="Max completion tokens for author extraction; 0 disables the task cap.",
    )
    paper_classification_max_tokens: int | None = Field(
        1024,
        ge=0,
        description="Max completion tokens for broad paper classification; 0 disables the task cap.",
    )
    paper_type_max_tokens: int | None = Field(
        512,
        ge=0,
        description="Max completion tokens for narrow paper-type labeling; 0 disables the task cap.",
    )
    section_max_tokens: int | None = Field(
        4096,
        ge=0,
        description="Max completion tokens for section classification/detection; 0 disables the task cap.",
    )
    integrity_max_tokens: int | None = Field(
        4096,
        ge=0,
        description="Max completion tokens for research-integrity extraction; 0 disables the task cap.",
    )
    equation_max_tokens: int | None = Field(
        4096,
        ge=0,
        description="Max completion tokens for equation extraction; 0 disables the task cap.",
    )
    citation_max_tokens: int | None = Field(
        8192,
        ge=0,
        description="Max completion tokens for citation resolution; 0 disables the task cap.",
    )
    max_input_chars: int = Field(300_000, description="Max input characters sent to the LLM.")
    context_tokens: int | None = Field(
        None,
        ge=1,
        description="The LLM server's context window in tokens. When set, long inputs are cut "
        "so prompt plus completion fits it, and an Ollama or llama.cpp server gets input and "
        "completion caps sized to it. bibr fills it in for the servers it starts and asks an "
        "Ollama or llama.cpp server for it. Otherwise it learns it from a context-length "
        "rejection, or from the server's /v1/models listing when an answer stops at the window.",
    )
    # Reference-segmentation OUTPUT bound: the anchor-emit call produces ~1 short
    # anchor per reference, so a long bibliography in one window emits too many
    # anchors to finish within the LLM hard-timeout (the LIGO 118->0 collapse).
    # Windowing seg input to this many chars (~50 refs/window) keeps each call's
    # output bounded. Distinct from max_input_chars (the parse-side input budget).
    ref_seg_window_chars: int = Field(
        16_000,
        description="Max input characters per LLM reference-segmentation window (~50 refs/window).",
    )
    classification_max_chars: int = Field(
        20_000, description="Max input characters sent to the LLM section-classification call."
    )
    core_cutoff_max_sentences: int = Field(
        250,
        description="Upper bound (in sentences) on the core-metadata front-matter slice. Caps "
        "late cutoffs caused by misclassified early section headers; also the fallback slice "
        "when no IMRaD header is found. 0 disables the cap (fallback then stays 250).",
    )
    per_task_context: bool = Field(
        True,
        description="Send task-specific context slices to the core-metadata LLM calls: "
        "page-1 + ORCID/correspondence rows to the authors call and front matter through "
        "the end of the abstract to the classification call, instead of the full "
        "front-matter blob. The title/keywords call always receives the full blob.",
    )
    # Experimental: one merged LLM call for title/abstract/keywords + authors
    # + classification instead of three — saves resending the front-matter
    # text 3x. Off until quality-gated against the three-call path.
    merged_core_metadata: bool = Field(
        False,
        description="Experimental: merge title/abstract/keywords + authors + classification into "
        "one LLM call instead of three, saving repeated front-matter tokens. Off until quality-gated.",
    )
    # Experimental: the front-matter calls stop retyping text the prompt already
    # holds. Decoding time follows output tokens, and the abstract is most of the
    # title/keywords call's (bibr.clients.pointer_outputs).
    pointer_outputs: bool = Field(
        False,
        description="Experimental: the title/keywords call names the abstract's first and last "
        "words and bibr copies the abstract from the front matter, and the authors call lists "
        "each affiliation once and numbers it. Cuts the output tokens the slower of the two "
        "calls writes by about a third. Falls back to the verbatim call when the abstract "
        "cannot be placed. Not used by the merged call or the NuExtract native backend. Off "
        "until quality-gated.",
    )
    validation_attempts: int | None = Field(
        None,
        ge=1,
        description="Instructor schema-validation attempts. None auto-selects 1 for deterministic "
        "custom OpenAI-compatible endpoints and 3 for cloud providers.",
    )
    timeout_seconds: int = Field(30, description="Per-request LLM timeout in seconds.")
    track_usage: bool = Field(True, description="Track LLM token usage.")
    capture_trace: bool = Field(
        False,
        description="Opt-in: capture each LLM call's rendered prompt and raw response into "
        "extraction.trace (see LlmTraceExport). Off by default — a default-config export has "
        "no trace key. Prompts/completions are scrubbed of credential-shaped tokens before "
        "capture; callers choose storage and retention for trace-bearing exports. Captures Instructor "
        "backend calls only — the NuExtract-native structured backend is not yet instrumented, "
        "so enabling this on a nuextract-native deployment (a common local/self-hosted setup) "
        "silently produces no trace rows; a warning is logged in that case.",
    )
    thinking_budget: int = Field(
        0, description="Thinking budget for extended-thinking models (0 = disabled)."
    )
    # Default LLM backend for chew when --llm isn't passed: "cloud" or a
    # managed local server ("local", "vllm", "vllm-mlx", "rapid-mlx", "llama-cpp", "llmster"). Written by
    # `bibr setup` when the user picks the local path.
    backend: Literal["cloud", "local", "vllm", "vllm-mlx", "rapid-mlx", "llama-cpp", "llmster"] = (
        Field(
            "cloud",
            description='Default LLM backend for chew when --llm is not passed: "cloud" or a managed '
            'local server ("local", "vllm", "vllm-mlx", "rapid-mlx", "llama-cpp", "llmster"). '
            "Written by `bibr setup`.",
        )
    )
    local_model: str | None = Field(
        None,
        description="Model id served by the managed local LLM backends. Unset picks the "
        "build `bibr setup` would write for the selected backend and the detected memory "
        "(the NVIDIA card's, or system RAM on Apple Silicon; the tier table in "
        "docs/guides/extraction-models.md): bibr's fine-tuned Qwen3.5-4B "
        "(scienceverse/bibr-extract-qwen35-4b) as bf16 on vLLM from 20 GB and its W4A16 "
        "build below; on llama.cpp its GGUF Q8_0 build from 7 GB and Q4_K_M below; on "
        "Apple Silicon its 8-bit MLX build. The 2B student only when a 2B build fits and "
        "no 4B build does; when nothing fits, the build with the smallest minimum. Unknown "
        "memory gets the backend's first build (4B bf16 on vLLM, Q8_0 on llama.cpp). "
        "`bibr setup` writes it explicitly. The registry's 4B builds are pinned to a Hub "
        "commit; on llama.cpp this may also be the path of a local .gguf file.",
    )
    local_mem_fraction: float = Field(
        0.85,
        ge=0.0,
        le=1.0,
        description=(
            "Share of GPU memory (0.0-1.0) for the managed vLLM LLM server. Left unset, it is "
            "the most the server takes: bibr sizes the share from the GPU memory free when the "
            "server starts, and beside a managed PaddleOCR-VL server it lowers that most to "
            "what lets both servers stay up for the run where the card has the room (0.65 on "
            "a 32 GB card). Set it to start the server at exactly this share."
        ),
    )
    local_min_vram_gb: float | None = Field(
        None,
        gt=0.0,
        description=(
            "Minimum budget (GiB) of a managed vLLM LLM server's model: when bibr sizes the "
            "server's share at a start, a share below it is refused before vLLM is launched. "
            "It sets the minimum of a model that bibr's registry does not list, such as a local "
            "path (6.0 for a local copy of the 4B student's W4A16 build served with "
            "--max-num-seqs 64 on vLLM 0.32, 7.25 with an MTP --speculative-config of your "
            "own). For a model the registry lists it can raise the registry's minimum but not "
            "lower it: a lower value is ignored with a warning."
        ),
    )
    vllm_mlx_port: int = Field(8767, description="Port for the managed vllm-mlx LLM server.")
    # Extra CLI args appended to the managed ``vllm_mlx.server`` command
    # (shlex-split). E.g. disable Qwen thinking and strip reasoning content:
    # '--default-chat-template-kwargs {"enable_thinking":false} --reasoning-parser qwen3'
    vllm_mlx_extra_args: str = Field(
        "",
        description="Extra CLI args (shlex-split) appended to the managed vllm-mlx LLM server command.",
    )
    vllm_mlx_continuous_batching: bool = Field(
        True,
        description="Launch the managed vllm-mlx LLM server with --continuous-batching (BatchedEngine) "
        "instead of the serial SimpleEngine. Default ON: bibr launches the server via "
        "bibr.local._vllm_mlx_server, a stable wrapper around the validated vllm-mlx 0.4.x "
        "entrypoint with conservative hybrid-cache handling for Qwen3.5/Qwen3-Next. Managed "
        "local LLM calls are still serialized by default through LLM_MAX_CONCURRENCY=1 unless "
        "the operator explicitly raises that cap after validating their runtime/model combo.",
    )
    # Managed vLLM LLM server (Linux/CUDA twin of vllm-mlx).
    vllm_port: int = Field(
        8769, description="Port for the managed vLLM LLM server (Linux/CUDA; --llm local)."
    )
    vllm_startup_timeout: int = Field(
        600, description="Startup timeout in seconds for the managed vLLM LLM server."
    )
    vllm_extra_args: str = Field(
        "",
        description="Extra CLI args appended to the managed vLLM LLM server command "
        "(overrides registry defaults on repeated flags).",
    )
    vllm_spec_decode: Literal["auto", "none", "mtp", "dflash"] = Field(
        "auto",
        description="Speculative decoding for the managed vLLM LLM server: 'auto' (MTP when "
        "bibr's model registry lists an MTP config for the model, the server stays up for the "
        "whole run, and its budget meets MTP's minimum; none when it restarts every chunk to "
        "take turns with a managed PaddleOCR-VL server, as by default on cards up to 24 GB), "
        "'none', or 'mtp' / 'dflash' at every start when the registry lists that config for "
        "the model (DFlash: both 4B student vLLM builds, bf16 and W4A16); the start then needs "
        "that config's larger minimum. A --speculative-config in LLM_VLLM_EXTRA_ARGS wins.",
    )
    # Managed Rapid-MLX LLM server (Apple Silicon experimental fast path).
    rapid_mlx_model: str = Field(
        "qwen3.5-4b-4bit",
        description="Model id or Rapid-MLX alias for the managed Rapid-MLX LLM server. "
        "Default is Qwen3.5 4B 4-bit, served with no-thinking defaults.",
    )
    rapid_mlx_port: int = Field(8773, description="Port for the managed Rapid-MLX LLM server.")
    rapid_mlx_extra_args: str = Field(
        "",
        description="Extra CLI args appended to the managed Rapid-MLX LLM server command.",
    )
    # External LM Studio/llmster runtime. bibr may start already-installed
    # services and load an already-downloaded model, but never installs or
    # downloads either resource automatically.
    llmster_model: str = Field(
        "", description="LM Studio model key already present in `lms ls --json`."
    )
    llmster_model_id: str = Field(
        "bibr-local", description="Stable loaded-model identifier exposed through the local API."
    )
    llmster_port: int = Field(1234, description="LM Studio OpenAI-compatible server port.")
    llmster_context_length: int = Field(
        32768, description="Context length requested when bibr loads the llmster model."
    )
    llmster_load_args: str = Field(
        "", description="Additional expert arguments appended to `lms load`."
    )
    # Native Windows / low-VRAM GGUF runtime (llama.cpp).
    llama_cpp_port: int = Field(
        8770,
        description="Port for the managed llama.cpp LLM server (native Windows / low-VRAM GGUF).",
    )
    llama_cpp_context_size: int = Field(
        16384,
        description="Context size (tokens) for the managed llama.cpp LLM server. Qwen3.5's "
        "hybrid attention (mostly linear-attention layers) makes KV cheap, so 16384 fits the "
        "24,000-char input cap plus the 4,096-token completion cap with headroom on 6 GB cards.",
    )
    llama_cpp_startup_timeout: int = Field(
        600, description="Startup timeout in seconds for the managed llama.cpp LLM server."
    )
    llama_cpp_extra_args: str = Field(
        "",
        description=(
            "Extra CLI args appended to the managed llama.cpp LLM server command. "
            "Overrides bibr defaults for the same flags. Pass each flag and its "
            "value as separate tokens (--flag value, not --flag=value). Role-based LLM defaults include "
            "--flash-attn on, --cache-type-k/v q8_0, --n-gpu-layers 999, plus probe-gated "
            "--parallel 2 --kv-unified, --spec-type ngram-mod, and --no-mmproj when supported "
            "(else --parallel 1)."
        ),
    )
    # Instructor structured-output mode for custom-base_url (local) servers.
    # "" (default) = JSON_SCHEMA (strict guided decoding). Small models under
    # strict grammar satisfy it with required fields only and skip optional
    # ones (e.g. drop authors); "json" (json_object) keeps output valid JSON
    # but lets the prompt drive full field population. Ignored for real OpenAI.
    instructor_mode: Literal["", "json", "md_json", "markdown_json", "json_schema", "tools"] = (
        Field(
            "",
            description='Instructor structured-output mode for custom-base_url (local) servers: "" '
            '(default, strict JSON_SCHEMA), "json" (json_object, looser but more complete on small '
            'models), or the explicit "md_json"/"markdown_json"/"json_schema"/"tools" spellings. '
            '"json_object" is accepted as "json". Ignored for real OpenAI.',
        )
    )
    # Structured-output backend selector. Native NuExtract templates are
    # experimental and explicit-only pending runtime-specific qualification.
    structured_backend: Literal["auto", "instructor", "nuextract-native"] = Field(
        "auto",
        description='Structured-output backend: "auto" (default), "instructor", or '
        '"nuextract-native". Auto uses Instructor; native NuExtract templates are '
        "experimental, require explicit runtime-specific qualification and need "
        "`pip install 'bibr[nuextract]'`.",
    )

    batch_model: str = Field(
        "claude-haiku-5-5", description="Model name for the offline batch LLM layer."
    )
    batch_poll_interval_s: int = Field(
        60,
        ge=1,
        description="Poll interval in seconds for the offline batch LLM layer's job status checks.",
    )

    @field_validator("provider", "backend", "structured_backend", "vllm_spec_decode", mode="before")
    @classmethod
    def _lower_llm_choice(cls, v):
        """Normalize choice-like values so the Literal check is case-insensitive."""
        return v.strip().lower() if isinstance(v, str) else v

    @field_validator("instructor_mode", mode="before")
    @classmethod
    def _normalize_instructor_mode(cls, v):
        """Normalize the instructor mode: case-insensitive, with ``json_object`` accepted as
        the ``json`` alias the field description itself suggests."""
        if not isinstance(v, str):
            return v
        mode = v.strip().lower()
        return "json" if mode == "json_object" else mode

    @field_validator("chat_template_kwargs", mode="before")
    @classmethod
    def _parse_chat_template_kwargs(cls, v):
        """Parse the JSON mapping, with ``""`` meaning the default (``{}``).

        ``NoDecode`` keeps pydantic-settings from JSON-decoding the env value
        (a blank would raise ``SettingsError`` before any validator runs), so
        this decodes here: blank gives the default, malformed JSON falls
        through as a string so pydantic raises a ``ValidationError`` naming
        the setting instead of a raw ``SettingsError`` traceback.
        """
        if v == "" or v is None:
            return {}
        if isinstance(v, str):
            try:
                return json.loads(v)
            except ValueError:
                return v
        return v

    # Fields the USER provided (env var / .env / init kwarg), recorded when the
    # settings are built. bibr later assigns llm fields for the server it talks
    # to (bibr.clients.server_context's caps, a window learned from a
    # rejection), and pydantic v2 adds assigned fields to ``model_fields_set``.
    # See ``OcrOptions.user_set_concurrency``.
    _user_set_fields: frozenset[str] = PrivateAttr(default=frozenset())
    # The values bibr.clients.server_context's caps replaced, by field.
    _server_cap_replaced: dict[str, int] = PrivateAttr(default_factory=dict)

    @property
    def user_set_fields(self) -> frozenset[str]:
        """Fields the user set, recorded before bibr assigned any.

        ``model_fields_set`` alone cannot answer "did the user set this":
        caps bibr assigns for an Ollama or llama.cpp server, or a context
        window it learns, land in it too and would later count as the user's.
        """
        return self._user_set_fields

    @property
    def server_cap_replaced(self) -> dict[str, int]:
        """The values the server-context caps replaced, by field (mutable).

        Lets a later, larger window raise a cap again, never past the value
        it replaced. See :func:`bibr.clients.server_context.apply_server_context`.
        """
        return self._server_cap_replaced

    @model_validator(mode="after")
    def _record_user_set_fields(self) -> "LlmOptions":
        self._user_set_fields = frozenset(self.model_fields_set)
        return self

    @model_validator(mode="after")
    def _default_model_for_provider(self) -> "LlmOptions":
        self.apply_provider_default_model()
        return self

    def apply_provider_default_model(self) -> None:
        """Give an unset ``model`` the default of the current ``provider``.

        Runs when the settings are built and again after ``--llm-provider``
        swaps the provider in place. The default stays out of
        ``model_fields_set``, so a later provider change still counts it as
        unset. An openai provider with ``base_url`` points at a self-hosted
        server whose model name bibr cannot guess, so it is left alone.
        """
        if "model" in self.model_fields_set:
            return
        if self.provider == "openai" and self.base_url:
            return
        default = DEFAULT_LLM_MODELS.get(self.provider)
        if default is not None and default != self.model:
            self.model = default
            self.model_fields_set.discard("model")


_ConsensusPageKind = Literal["scan", "broken_text_layer", "born_digital"]


def _default_consensus_page_kinds() -> list[_ConsensusPageKind]:
    return ["scan"]


class OcrOptions(_BibrSettings):
    """OCR service settings. Env: ``OCR_BACKEND``, ``OCR_BASE_URL``, ..."""

    model_config = _section("OCR_")

    api_key: str | None = Field(
        None, description="OCR server API key, if authentication is required."
    )
    allow_insecure_http: bool = Field(
        False,
        description="Allow plain HTTP to a non-loopback OCR server. Enable only on a trusted "
        "private network; remote OCR defaults to HTTPS-only.",
    )
    request_timeout: int = Field(90, description="OCR request timeout in seconds.")
    backend: str = Field(
        "paddle",
        description='OCR server backend: "local", also called "paddle" (default automatic local '
        "selector: chooses PaddleOCR-VL or GLM-OCR for the current hardware/runtime), "
        '"paddle-vllm" (GPU/vLLM), '
        '"paddle-sglang" (GPU/SGLang), '
        '"paddle-rapid-mlx" (Apple Silicon/Rapid-MLX), "paddle-mlx-vlm" '
        '(Apple Silicon/MLX-VLM), or "paddle-http" (external Paddle server); '
        '"glm-mlx" (disabled — use glm-rapid-mlx), '
        '"glm-rapid-mlx" (Apple Silicon/Rapid-MLX), "glm-llama" (Windows default; llama.cpp), '
        'or "glm-http" (external GLM server) — plus the cloud vision-LLM providers "gemini", '
        '"openai", and "anthropic", and "text-layer", which runs no OCR model and reads '
        "born-digital PDFs from their embedded text layer (image-only scans are refused as "
        "scan_needs_ocr, while eligible searchable scans with an embedded OCR text layer can be "
        "recovered automatically; see OCR_TEXT_LAYER_READ_OCR_LAYER). A standard run (the default, "
        "no LLM call) with none of OCR_BACKEND, OCR_MODEL or OCR_PROFILE set, and no --ocr or "
        "--ocr-url, uses the text-layer backend, whatever GPU the machine has. A standard bibr "
        "serve does the same when OCR_BASE_URL is not set either.",
    )
    fallback_to_text_layer: Literal["off", "auto"] = Field(
        "off",
        description='When no runtime of the automatic OCR backend ("paddle") can start on this '
        "machine (no NVIDIA GPU for vLLM, no llama.cpp, no Apple silicon for MLX; checked "
        'without starting one): "off" (default) stops with an error; "auto" warns once and '
        "reads born-digital PDFs from their embedded text layer instead, as the text-layer "
        "backend does, and marks each export OCR_BACKEND_UNAVAILABLE. Scanned PDFs then fail, "
        "since they need OCR. A runtime that is installed but fails to start is still an "
        "error. Not the OCR_TEXT_LAYER_FALLBACK warning, which is about scanned pages.",
    )
    model: str | None = Field(None, description="OCR model name override.")
    profile: Literal["paddle", "glm"] | None = Field(
        None,
        description="OCR model profile override. Null infers Paddle or GLM from the backend/model name.",
    )
    generation_max_tokens: int | None = Field(
        None,
        description=(
            "OCR generation max-token override for every task in the resolved model profile."
        ),
    )
    generation_temperature: float | None = Field(
        None, description="OCR generation temperature override for the resolved model profile."
    )
    paddle_model: str = Field(
        "PaddlePaddle/PaddleOCR-VL-1.8", description="PaddleOCR-VL HuggingFace model id."
    )
    paddle_revision: str = Field(
        "7ce6ff8e4aac449e61f6086641912161b09216ae",
        description="Pinned revision for the PaddleOCR-VL HuggingFace model.",
    )
    paddle_served_model: str = Field(
        "paddle-ocr-vl-1.8", description="Served model name expected from Paddle OCR HTTP servers."
    )
    paddle_vllm_port: int = Field(8774, description="Port for the managed Paddle vLLM OCR server.")
    paddle_vllm_max_num_seqs: int = Field(
        64,
        ge=1,
        description="Maximum concurrent sequences configured on the managed Paddle vLLM OCR "
        "server (--max-num-seqs). 64 reaches 13.56 crops/s (+73% vs 12) on RTX 5090 while "
        "fitting inside the default 5 GiB managed share across 16-80 GB GPUs; dedicated "
        "--no-llm runs on 32+ GB cards can raise to 96 alongside a higher "
        "--gpu-memory-utilization (14.20 crops/s, +81%).",
    )
    paddle_vllm_prefill_interval: int | None = Field(
        None,
        ge=1,
        description="Optional --prefill-schedule-interval passed to the managed Paddle vLLM OCR "
        "server (e.g., 4 or 8 accumulates image crops into larger packed ViT batches in batch runs).",
    )
    paddle_vllm_startup_timeout: int = Field(
        900, description="Startup timeout in seconds for the managed Paddle vLLM OCR server."
    )
    paddle_vllm_extra_args: str = Field(
        "", description="Extra CLI args appended to the managed Paddle vLLM OCR server command."
    )
    paddle_sglang_port: int = Field(
        8776, description="Port for the managed Paddle SGLang OCR server."
    )
    paddle_sglang_max_running_requests: int = Field(
        64,
        ge=1,
        description="Maximum concurrent running requests configured on the managed Paddle "
        "SGLang OCR server (--max-running-requests).",
    )
    paddle_sglang_enable_mixed_chunk: bool = Field(
        False,
        description="Pass --enable-mixed-chunk to the managed Paddle SGLang OCR server. "
        "Off by default: RTX 5090 benchmarks show mixed_chunk=False reaches 14.02 crops/s (BF16) "
        "and 15.32 crops/s (FP16+fp16_accum), whereas mixed_chunk=True regresses FP16 prefill.",
    )
    paddle_sglang_dtype: Literal["bfloat16", "float16"] = Field(
        "bfloat16",
        description='Weights/compute dtype passed to managed Paddle SGLang ("bfloat16" default, '
        'or "float16" paired with OCR_PADDLE_SGLANG_ALLOW_FP16_ACCUMULATION=true on Blackwell '
        "sm_120 for 15.32 crops/s with 100% numeric & formula parity).",
    )
    paddle_sglang_allow_fp16_accumulation: bool = Field(
        False,
        description="Enable torch.backends.cuda.matmul.allow_fp16_accumulation=True in managed "
        "SGLang worker processes (doubles dense FP16 tensor-core roofline on consumer Blackwell "
        "RTX 5090 sm_120; use with OCR_PADDLE_SGLANG_DTYPE=float16).",
    )
    paddle_sglang_startup_timeout: int = Field(
        900,
        ge=30,
        description="Startup timeout in seconds for the managed Paddle SGLang OCR server.",
    )
    paddle_sglang_extra_args: str = Field(
        "", description="Extra CLI args appended to the managed Paddle SGLang OCR server command."
    )
    managed_batch_window: int = Field(
        8,
        ge=1,
        description="Number of PDF files pooled into a single cross-paper OCR window for "
        "continuous-batching managed OCR servers (paddle-vllm, paddle-sglang) in balanced/keep_all "
        "memory modes. Pooling regions across papers prevents single-paper table stragglers from "
        "starving the GPU. Aggressive memory mode always keeps window size 1.",
    )
    lazy_crop_render: bool = Field(
        False,
        description="Render pages at LAYOUT_TEXT_LAYER_DPI (default 100 DPI) for layout detection "
        "and draw only the regions that need OCR at high DPI, each from the PDF by itself. "
        "Saves the full-page image of pages without tables, formulas or scans. Off by default: "
        "on 420 papers with an RTX 5090 it saved 1 to 2% of the time, and fewer tables kept "
        "their rows and columns.",
    )
    font_scaled_table_dpi: bool = Field(
        False,
        description="Scale lazy table crop DPI from each table's native median glyph height "
        "(targeting ~15 px glyph height, clamped to [120, LAYOUT_DPI]) to cut vision-encoder "
        "FLOPs on ordinary 8-10 pt tables. Experimental; benchmark before enabling by default.",
    )
    project_pdf_text_on_tables: bool = Field(
        False,
        description="Project exact PDF text-layer words onto PaddleOCR-VL OTSL table grids "
        "on born-digital pages so the VLM provides structure (rows, columns, spans, headers) "
        "while exact digits and text come from the PDF text layer (anti-hallucination). "
        "Automatically falls back to raw VLM output on scans, broken fonts, or low agreement.",
    )
    ground_formulas: bool = Field(
        False,
        description="Verify VLM formula LaTeX for unbalanced braces/environments and repetition "
        "loops, and conservatively repair unambiguous 1-digit numeric typos against clean "
        "PDF text-layer constants inside the formula box.",
    )
    hybrid_text_layer: bool = Field(
        False,
        description="On born-digital pages passing the text-layer quality gate, let --ocr / --xl "
        "read body text, headings, captions, and clean AE3-TL tables from the embedded text layer, "
        "dispatching only scans, broken text layers, image/unreadable regions, display formulas, "
        "and tables flagged doubtful or rejected by AE3-TL to the VLM OCR model.",
    )
    image_format: Literal["jpeg", "png"] = Field(
        "png",
        description='Image encoding format sent to HTTP OCR servers: "png" (default, fast '
        'compress_level=1) or "jpeg". RTX 5090 parity testing showed JPEG-75 causes 7.5% table '
        "OTSL skeleton drift and 1.7% numeric drift vs lossless PNG, while PNG over /dev/shm IPC "
        "is equally fast on born-digital tables and formulas.",
    )
    local_media_transport: Literal["auto", "off"] = Field(
        "auto",
        description='How crops are sent to a managed local vLLM OCR server: "auto" (default on '
        "Linux when /dev/shm is writable: write crops to a private 0700 /dev/shm directory "
        "passed via --allowed-local-media-path and send file:// URIs to skip base64/JSON "
        'bloat) or "off" (always inline base64 data URLs).',
    )
    paddle_mlx_model: str = Field(
        "mlx-community/PaddleOCR-VL-1.8-8bit",
        description="Model id for the managed Paddle MLX OCR server.",
    )
    paddle_mlx_port: int = Field(
        8775,
        description="Port for the managed Paddle MLX OCR server (shared with the "
        "paddle-rapid-mlx fallback candidate, which runs in sequence, never alongside).",
    )
    paddle_mlx_startup_timeout: int = Field(
        600, description="Startup timeout in seconds for the managed Paddle MLX OCR server."
    )
    paddle_mlx_extra_args: str = Field(
        "",
        description="Extra CLI args for the managed Paddle MLX-VLM OCR server (paddle-mlx-vlm "
        "only). It shares OCR_PADDLE_MLX_PORT with paddle-rapid-mlx because the paddle chain "
        "never runs them at the same time.",
    )
    paddle_rapid_mlx_model: str = Field(
        "mlx-community/PaddleOCR-VL-1.8-8bit",
        description="Model id for the managed Paddle Rapid-MLX OCR server.",
    )
    paddle_rapid_mlx_extra_args: str = Field(
        "",
        description="Extra CLI args for the managed Paddle Rapid-MLX OCR server (paddle-rapid-mlx "
        "only). It shares OCR_PADDLE_MLX_PORT with paddle-mlx-vlm because the paddle chain "
        "never runs them at the same time.",
    )
    llama_cpp_model: str = Field(
        "ggml-org/GLM-OCR-GGUF:Q8_0", description="Model id for the managed llama.cpp OCR server."
    )
    llama_cpp_port: int = Field(8771, description="Port for the managed llama.cpp OCR server.")
    llama_cpp_context_size: int = Field(
        8192, description="Context size (tokens) for the managed llama.cpp OCR server."
    )
    llama_cpp_startup_timeout: int = Field(
        600, description="Startup timeout in seconds for the managed llama.cpp OCR server."
    )
    llama_cpp_extra_args: str = Field(
        "",
        description=(
            "Extra CLI args appended to the managed llama.cpp OCR server command. "
            "Overrides bibr defaults for the same flags. Pass each flag and its "
            "value as separate tokens (--flag value, not --flag=value). Role-based OCR defaults include "
            "--flash-attn on, --cache-type-k/v q8_0, --n-gpu-layers 999, --parallel 1 "
            "(OCR image encode serializes across slots, so it stays single-slot)."
        ),
    )
    native_text_enabled: bool = Field(
        True, description="Native text extraction — skip OCR for text-layer PDFs."
    )
    native_text_min_chars: int = Field(
        20, description="Minimum character count for a native-text extraction to be accepted."
    )
    # Minimum fraction of "reasonable" characters (letters/digits/punctuation/
    # whitespace/math symbols, any script) a native-text extraction must have
    # to be trusted. Guards against corrupt CID-to-Unicode maps that produce
    # mojibake/garbage — such pages fall back to OCR instead. See
    # bibr/ocr/native_text.py::_is_native_text_usable.
    native_text_min_printable_ratio: float = Field(
        0.85,
        description="Minimum fraction of printable characters a native-text extraction must have "
        "to be trusted; below this the page falls back to OCR.",
    )
    native_text_header_footer: bool = Field(
        True,
        description="Read header/footer regions from the PDF text layer instead of OCR "
        "on born-digital PDFs, under the same printable-ratio gate as body text. "
        "Short running heads use the short-text allowance. A header or footer stays "
        "with OCR in a right-to-left script, as a first-page masthead the text layer "
        "barely covers, and on scanned pages. On by default: in the 2026-10-26 evaluation "
        "it changed no scored field on born-digital PDFs or scans and sent about 42% fewer "
        "OCR requests per born-digital paper. Set false to OCR them.",
    )
    native_text_formula_number: bool = Field(
        False,
        description='Read equation-number regions (formula_number, e.g. "(3)") from the PDF '
        "text layer instead of OCR on born-digital PDFs, under the same printable-ratio gate. "
        "They are 1-16 characters, so they get their own short-text allowance; longer text "
        "(the box caught part of the formula) falls back to OCR. Off by default; enable to A/B.",
    )
    native_text_reject_invisible_layer: bool = Field(
        True,
        description="Read a scanned page with OCR even when it carries a text layer, if "
        "the page is a page-sized image under invisible text (the searchable layer an "
        "OCR engine adds to a scan). The legacy layer is often worse than OCR; disable "
        "to trust it as before.",
    )
    text_layer_read_ocr_layer: bool | None = Field(
        None,
        description="With the text-layer backend (no OCR model), read a scanned page from the "
        "OCR text layer the PDF carries, when it has one: invisible text over an image that "
        "covers the page, as scanners and publishers add to make a scan searchable. True "
        "reads it on every such page. Unset (the default) reads it only when the PDF would "
        "otherwise be refused as a scan (scan_needs_ocr) and most of the layer's words are "
        "known words. False never reads it, so such a PDF is refused. The layer is somebody "
        "else's OCR and is often less accurate than an OCR model; pages read this way are "
        "named in a TEXT_LAYER_OCR_LAYER_READ warning. A scan with no such layer, or one "
        "cropped to its text block, is still refused.",
    )
    formula_specialist: Literal["auto", "off"] = Field(
        "auto",
        description="Lightweight local ONNX display-formula recognizer used with the text-layer "
        'backend: "auto" (default, lazy-loads and auto-downloads Pix2Text MFR 1.5 on demand '
        "when a PDF contains standalone display formulas, degrading to plain text if offline "
        'before first fetch) or "off" (read display formulas from the PDF text layer as plain '
        "text only).",
    )
    formula_specialist_model_id: str = Field(
        "strangelab/pix2text-mfr-1.5-onnx-cache",
        description="HF Hub repo id (or local directory path) holding encoder_model.onnx, "
        "decoder_model_merged.onnx, and tokenizer.json for the display-formula specialist.",
    )
    formula_specialist_revision: str = Field(
        "876b9db2c04562782a112fa036f8e2abec20e431",
        description="HF Hub revision (commit SHA or branch) of OCR_FORMULA_SPECIALIST_MODEL_ID "
        "to load. Pinned so a Hub push cannot change formula output; 'main' tracks the head.",
    )
    formula_specialist_max_tokens: int = Field(
        512,
        ge=32,
        le=1024,
        description="Maximum autoregressive tokens decoded per display formula by the local "
        "formula specialist.",
    )
    table_specialist: Literal["auto", "off"] = Field(
        "auto",
        description="Local ONNX model that finds the rows and columns of tables, used with the "
        'text-layer backend: "auto" (default) downloads and loads AE3-TL when a PDF has tables '
        "and puts the words of the text layer into the cells it finds, or rebuilds tables from "
        "glyph positions alone when the model is not available; "
        '"off" always rebuilds them from glyph positions.',
    )
    table_specialist_model_id: str = Field(
        "scienceverse/bibr-ae3-tl",
        description="HF Hub repo id (or local directory/file path) of the AE3-TL page model "
        "(ONNX) for the local table-structure specialist. The default is an unchanged copy "
        "of the one in APEXE3HQ/ae3-tl.",
    )
    table_specialist_revision: str = Field(
        "14d6d8bbdc89b0d5ccf7eb832b8ccc2fbd323c4f",
        description="HF Hub revision (commit SHA or branch) of OCR_TABLE_SPECIALIST_MODEL_ID "
        "to load. Pinned so a Hub push cannot change table structure output; 'main' tracks head.",
    )
    # Scan path (bibr.scan.consensus): a second recognizer re-reads the text
    # regions of scanned pages and the regions where the two disagree most are
    # escalated. Off until a backend is named; only server or cloud clients
    # qualify, so it never starts a second local engine on the OCR GPU.
    consensus_backend: (
        Literal["glm-http", "paddle-http", "gemini", "openai", "anthropic"] | None
    ) = Field(
        None,
        description="OCR backend that re-reads scanned regions for two-recognizer consensus "
        "(glm-http or paddle-http against a running server, or a cloud vision provider). "
        "Null (default) disables consensus.",
    )
    consensus_url: str | None = Field(
        None, description="Base URL of the consensus recognizer's OpenAI-compatible server."
    )
    consensus_model: str | None = Field(
        None, description="Served model name of the consensus recognizer (backend default if null)."
    )
    consensus_profile: Literal["paddle", "glm"] | None = Field(
        None,
        description="Prompt/output profile of the consensus recognizer; inferred from its "
        "backend and model when null.",
    )
    consensus_threshold: float = Field(
        0.15,
        ge=0.0,
        le=1.0,
        description="Normalized edit distance between the two readings of a region at or "
        "above which the recognizers disagree.",
    )
    consensus_escalate_share: float = Field(
        0.07,
        gt=0.0,
        le=1.0,
        description="Largest share of a paper's compared regions that is escalated, worst "
        "disagreement first (at least one region when any disagrees).",
    )
    consensus_page_kinds: Annotated[list[_ConsensusPageKind], NoDecode] = Field(
        default_factory=_default_consensus_page_kinds,
        description="Page classes whose OCR'd text regions are compared (comma-separated).",
    )
    escalation_backend: (
        Literal["glm-http", "paddle-http", "gemini", "openai", "anthropic"] | None
    ) = Field(
        None,
        description="OCR backend that re-reads the escalated regions; the reading closest to "
        "the other two is kept. Null keeps the primary reading and only flags the region.",
    )
    escalation_url: str | None = Field(
        None, description="Base URL of the escalation recognizer's OpenAI-compatible server."
    )
    escalation_model: str | None = Field(
        None, description="Served model name of the escalation recognizer."
    )
    escalation_profile: Literal["paddle", "glm"] | None = Field(
        None, description="Prompt/output profile of the escalation recognizer."
    )
    local_gpus: int = Field(
        1,
        description="Number of GPUs dedicated to the local OCR server (tensor parallelism). Also "
        "sets ocr.max_concurrent_regions = 64 x this value.",
        # OCR_SGLANG_GPUS kept as an alias: the setting predates the removal of
        # the bundled SGLang backend and is not SGLang-specific.
        validation_alias=AliasChoices("OCR_LOCAL_GPUS", "OCR_SGLANG_GPUS"),
    )
    max_concurrent_files: int = Field(
        4, ge=1, description="Max concurrent files being OCR'd simultaneously."
    )
    max_concurrent_regions: int = Field(
        64,
        ge=1,
        description="Max concurrent OCR region requests server-wide "
        "(default 64 x OCR_LOCAL_GPUS on continuous-batching GPUs, 1 on Apple Silicon MLX). "
        "Binds every OCR path and determines how deeply cross-paper batching feeds the engine.",
    )
    concurrent_regions_per_file: int = Field(
        16,
        ge=1,
        description="Max concurrent OCR region requests per file (prevents one file starving "
        "others when files overlap). Never exceeds OCR_MAX_CONCURRENT_REGIONS.",
    )
    # Which of the two concurrency fields above the USER explicitly provided
    # (env var / .env / init kwarg). Recorded by GlobalSettings'
    # ``compute_ocr_concurrency`` validator before it auto-tunes them.
    _user_set_concurrency: frozenset[str] = PrivateAttr(default=frozenset())

    @property
    def user_set_concurrency(self) -> frozenset[str]:
        """Concurrency fields the user explicitly set, recorded pre-auto-tune.

        ``model_fields_set`` alone cannot answer "did the user set this":
        ``GlobalSettings.compute_ocr_concurrency`` assigns
        ``max_concurrent_regions`` (all platforms) and
        ``concurrent_regions_per_file`` (Apple Silicon) at construction, and
        pydantic v2 adds assigned fields to ``model_fields_set`` — so after
        construction both fields look "set" regardless of origin. Backends
        that want to clamp only non-user-set values (e.g. the single-slot
        llama.cpp OCR client) must consult this snapshot instead.
        """
        return self._user_set_concurrency

    local_model: str = Field(
        "THUDM/GLM-OCR", description="HuggingFace model id for the local GLM OCR backends."
    )
    rapid_mlx_model: str = Field(
        "mlx-community/GLM-OCR-8bit",
        description="Model id for the managed Rapid-MLX OCR server. Defaults to GLM-OCR 8-bit.",
    )
    rapid_mlx_port: int = Field(8772, description="Port for the managed Rapid-MLX OCR server.")
    rapid_mlx_extra_args: str = Field(
        "",
        description="Extra CLI args appended to the managed Rapid-MLX OCR server command.",
    )
    rapid_mlx_recycle_after: int = Field(
        80,
        description="Restart the managed Rapid-MLX OCR subprocess after this many regions. "
        "Mitigates a vendored rapid-mlx bug (vllm_mlx MLLMBatchGenerator's VisionEmbeddingCache "
        "pixel cache is bounded by entry count, not bytes — 100 entries, no eviction by size) "
        "that never gets useful reuse on bibr's unique-crop-per-region workload, so it fills "
        "with ~100 dead ~34-72MB float32 tensors (~3.4GB) and OCR then fails silently while "
        "/health stays green. 80 leaves headroom below the ~100-entry saturation point. 0 "
        "disables recycling.",
    )
    # Files whose OCR success rate falls below this fraction of OCR-needed
    # regions are marked failed with code ``ocr_mostly_failed``. Set to 0
    # to disable. Default 0.5 = "fail if more than half the OCR calls
    # returned no content" — catches silent-engine-crash regressions
    # without false-positives on legitimately empty pages.
    min_success_rate: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="Mark a file failed (code ocr_mostly_failed) when fewer than this fraction of "
        "OCR-needed regions return content. With the text-layer backend, a file whose text "
        "regions are read below this fraction fails as a scanned PDF (code scan_needs_ocr). "
        "Set to 0 to disable.",
    )
    # When to tear down a local in-process OCR engine between batch chunks.
    # "auto" (default) keeps it resident in balanced mode unless a local LLM
    # needs its GPU memory — avoiding per-chunk weight reloads (vllm-mlx
    # 30-60s) on multi-chunk batches. A managed PaddleOCR-VL server beside a
    # managed vLLM LLM server stays up when their shares fit together.
    # "always" forces the legacy per-chunk teardown;
    # "never" keeps it loaded until the pipeline closes. aggressive always
    # tears down (8 GB boxes); keep_all never does.
    unload_between_chunks: Literal["auto", "always", "never"] = Field(
        "auto",
        description='When to tear down a local in-process OCR engine between batch chunks: "auto" '
        "(default, keep resident in balanced mode unless a local LLM needs its GPU memory: a "
        "managed PaddleOCR-VL server stays up beside a managed vLLM LLM server when their "
        'shares fit together), "always" '
        '(legacy per-chunk teardown), or "never".',
    )

    @field_validator("consensus_page_kinds", mode="before")
    @classmethod
    def _split_consensus_page_kinds(cls, v):
        """Accept a comma-separated env string or a list."""
        return _split_csv_env(v, lower=True)

    @field_validator("backend", mode="before")
    @classmethod
    def _lower_ocr_backend(cls, v):
        """Normalize the backend name: lowercase, and ``paddle`` for its plain name ``local``."""
        from bibr.ocr.registry import requested_backend

        return requested_backend(v.strip().lower()) if isinstance(v, str) else v

    @model_validator(mode="after")
    def validate_profile(self) -> "OcrOptions":
        """Require an explicit profile when a backend/model has no known OCR family."""
        # Cloud vision models take no OCR profile, and the text layer runs no model.
        if self.backend.lower() in {"gemini", "openai", "anthropic", "text-layer"}:
            return self

        from bibr.ocr.profiles import resolve_ocr_profile

        resolve_ocr_profile(
            explicit=self.profile,
            backend=self.backend,
            model=self.model or "",
            max_tokens=self.generation_max_tokens,
            temperature=self.generation_temperature,
        )
        return self


class OcrVisionOptions(_BibrSettings):
    """Vision LLM OCR settings. Env: ``OCR_VISION_PROVIDER``, ``OCR_VISION_MODEL``, ..."""

    model_config = _section("OCR_VISION_")

    provider: str = Field(
        "google",
        description='Vision LLM provider for OCR: "google" (default), "openai", "anthropic".',
    )
    model: str = Field(
        DEFAULT_LLM_MODELS["google"],
        description="Vision LLM model for OCR. Unset, each cloud backend uses its "
        "provider default (gemini-helium for gemini, claude-haiku-5-5 for anthropic, "
        "gpt-6-luna for openai).",
    )
    base_url: str | None = Field(None, description="Vision LLM base URL override.")
    rate_limit_rpm: int = Field(
        30, ge=1, description="Vision LLM rate limit in requests per minute."
    )
    max_tokens: int = Field(
        16384,
        description="Vision LLM max completion tokens. With anthropic each region asks for one "
        "token per 32 crop pixels at 200 DPI (scaled with LAYOUT_DPI), at least 2048, never more "
        "than this.",
    )
    timeout_seconds: int = Field(60, description="Vision LLM request timeout in seconds.")


class FigureOptions(_BibrSettings):
    """Figure structured-data extraction. Env: ``FIG_EXTRACT``, ``FIG_MODEL``, ...

    Sends each figure crop to a cloud vision LLM and attaches structured
    metadata (chart type, panels, axes, series names) to the export as
    ``figure[].analysis``. Ships dark: ``extract="off"``. The values tier
    ("data") is Phase 2 and not yet accepted.

    NOT YET IMPLEMENTED. No stage reads any field in this section, so setting
    ``FIG_EXTRACT=meta`` produces no ``figure[].analysis`` — the pipeline logs
    a warning saying so rather than failing silently.
    """

    model_config = _section("FIG_")

    extract: Literal["off", "meta"] = Field(
        "off",
        description='Reserved figure-analysis tier: "off" (default) or "meta". Not yet '
        "implemented: meta logs a warning and does not add figure analysis. "
        "All FIG_* settings are inactive until the analysis stage is implemented.",
    )
    provider: str = Field(
        "google",
        description='Vision LLM provider: "google" (default), "openai", "anthropic".',
    )
    model: str = Field(DEFAULT_LLM_MODELS["google"], description="Vision LLM model.")
    base_url: str | None = Field(None, description="Vision LLM base URL override.")
    rate_limit_rpm: int = Field(30, description="Rate limit in requests per minute.")
    max_tokens: int = Field(8192, description="Max completion tokens per figure call.")
    timeout_seconds: int = Field(90, description="Per-figure request timeout in seconds.")
    max_figures: int = Field(
        15, description="Max figures analyzed per paper; the rest are skipped with a warning."
    )
    max_concurrency: int = Field(4, description="Concurrent figure calls per paper.")
    min_crop_px: int = Field(
        120, description="Skip crops whose width or height is below this many pixels."
    )


class LayoutOptions(_BibrSettings):
    """PP-DocLayout detection tuning. Env: ``LAYOUT_DPI``, ``LAYOUT_BATCH_SIZE``, ..."""

    model_config = _section("LAYOUT_")

    # The torch checkpoint: PP-DocLayoutV4 (released 2026-12-03), which loads
    # through the same Auto classes on transformers 5.25 or later. Keep this,
    # the revision and the ONNX pair below on the same model. PP-DocLayoutV3 is
    # PaddlePaddle/PP-DocLayoutV3_safetensors at 97d101e6db2642e162a1d05392d1b0231c91033e.
    model_id: str = Field(
        "PaddlePaddle/PP-DocLayoutV4_safetensors",
        description="HF Hub repo id (or local directory) of the PP-DocLayout torch checkpoint "
        "(PP-DocLayoutV3 or PP-DocLayoutV4) used when layout runs on torch.",
    )
    model_revision: str = Field(
        "129c3f7aa406953441d56d443ac6883733d69f24",
        description="HF Hub revision (commit SHA or branch) of LAYOUT_MODEL_ID to load. Pinned "
        "so a hub push cannot change layout output; 'main' tracks the repo head.",
    )
    # ONNX artifact for the layout model. The torch weights live in a
    # third-party repo, so the exported graph is hosted in a bibr-owned repo
    # (or a local bundle directory containing onnx/model.onnx). Resolved under
    # ML_RUNTIME (bibr/utils/ml_runtime.py); a missing repo/revision falls back
    # to torch in "auto" mode. The bundle manifest records which architecture
    # (PP-DocLayoutV3 or V4) it was exported from.
    onnx_model_id: str | None = Field(
        "scienceverse/bibr-layout-onnx",
        description="HF Hub repo id (or local bundle directory) holding the ONNX export of the "
        "layout model under onnx/. Null disables the ONNX runtime for layout.",
    )
    onnx_revision: str = Field(
        "4b2f0ed6ff146a92f59bace402c0666e636d80aa",
        description="HF Hub revision (commit SHA or branch) of LAYOUT_ONNX_MODEL_ID to load. "
        "Pinned to the export whose regions match the torch model exactly; 'main' tracks the head.",
    )
    dpi: int = Field(200, gt=0, description="Page rasterization DPI for layout detection.")
    text_layer_dpi: int | None = Field(
        100,
        gt=0,
        description="Page rasterization DPI cap used in text-layer mode when figure image "
        "exports and consensus OCR are disabled (pages are only consumed by layout detection, "
        "which resizes to 800x800). Capped at LAYOUT_DPI; null disables the override.",
    )
    max_render_pixels: int = Field(
        25_000_000,
        ge=1,
        description="Maximum rasterized pixels for one PDF page. A page over it at LAYOUT_DPI "
        "renders at the largest DPI that fits, down to 24; below that it is rejected.",
    )
    max_render_dimension: int = Field(
        10_000,
        ge=1,
        description="Maximum rasterized width or height for one PDF page, handled like "
        "LAYOUT_MAX_RENDER_PIXELS.",
    )
    detection_threshold: float = Field(
        0.3, description="Minimum confidence score for a layout detection to be kept."
    )
    v4_text_rescue_threshold: float = Field(
        0.15,
        ge=0.0,
        le=1.0,
        description="PP-DocLayoutV4 only: a text, abstract, paragraph "
        "title or reference entry detection scoring from this value up to "
        "LAYOUT_DETECTION_THRESHOLD is kept when no kept region overlaps it. V4 scores the "
        "opening paragraph of some structured abstracts below the threshold. A value at or "
        "above LAYOUT_DETECTION_THRESHOLD turns it off.",
    )
    nms_iou_same: float = Field(
        0.6, description="Non-max-suppression IoU threshold for boxes of the same class."
    )
    nms_iou_diff: float = Field(
        0.98, description="Non-max-suppression IoU threshold for boxes of different classes."
    )
    large_image_area_landscape: float = Field(
        0.82,
        description="Page-area fraction above which a landscape image region is treated as a "
        "large/full-page figure.",
    )
    large_image_area_portrait: float = Field(
        0.93,
        description="Page-area fraction above which a portrait image region is treated as a "
        "large/full-page figure.",
    )
    section_classification_score: float = Field(
        0.85, description="Minimum confidence score for a detected section heading region."
    )
    containment_threshold: float = Field(
        0.5,
        description="Minimum overlap fraction for one detected region to be treated as contained in another.",
    )
    batch_size: int = Field(
        8,
        ge=1,
        description="Page batch size for layout model inference. The configured value is "
        "the non-CPU batch; on CPU the local and serve detectors run one page at a time "
        "unless this was set explicitly (a CPU batch of 8 grows the ORT CPU arena to "
        "several GB with no throughput gain).",
    )
    # Coalescing window (ms) for the serve GpuBatcher: how long the layout
    # micro-batcher keeps gathering pages from concurrent requests after the
    # first queued page before flushing a partial batch. A single paper's
    # pages already pack without waiting; this only adds latency on the final
    # partial chunk, so a small value buys cross-request coalescing at
    # negligible cost. 0 = flush immediately (admission-gate only, no wait).
    batch_timeout_ms: int = Field(
        5,
        description="Coalescing window in milliseconds for the serve layout GpuBatcher "
        "(0 = flush immediately, admission-gate only).",
    )
    # Overlap-resolution pass in layout postprocessing. "legacy" = pairwise
    # containment filter with the coincident-pair collapse; "rulebook" = the
    # Docling-derived resolver (union-find grouping, keep-best-absorb-union,
    # IoU-based coincident dedup separated from containment-based nesting).
    # Ships dark: flip after an eval gate.
    overlap_resolver: Literal["legacy", "rulebook"] = Field(
        "legacy",
        description='Overlap-resolution pass for layout regions: "legacy" (pairwise containment '
        'filter) or "rulebook" (union-find keep-best-absorb-union resolver). '
        "Rulebook ships dark pending an eval gate.",
    )
    # Reading-order fallback used only when the layout model emits no order_seq.
    # "xy" = lexsort by (y, x) box centers; "rb" = rule-based horizontal-dilation
    # + up/down adjacency ordering (column-aware, Docling-derived).
    read_order_fallback: Literal["xy", "rb"] = Field(
        "xy",
        description='Reading-order fallback when the layout model emits no order_seq: "xy" '
        '(lexsort by box centers) or "rb" (column-aware horizontal-dilation adjacency ordering).',
    )
    torch_compile: bool = Field(False, description="Enable torch.compile for the layout model.")
    # Run the serve layout model on GPU. None = auto-detect (cuda→mps→cpu in the
    # worker). The API process never imports torch, so it cannot tell the
    # device; the worker auto-detects it. PP-DocLayout
    # on CPU is dramatically slower; force CPU with LAYOUT_USE_GPU=false only on
    # VRAM-tight boxes that co-locate OCR (mirrors SEGMENTER_USE_GPU).
    use_gpu: bool | None = Field(
        None,
        description="Run the serve layout model on GPU. Null = auto-detect (cuda->mps->cpu). "
        "Force CPU only on VRAM-tight boxes that co-locate OCR.",
    )


class CrossrefOptions(_BibrSettings):
    """Crossref enrichment. Env: ``CROSSREF_API_EMAIL``, ``CROSSREF_RATE_LIMIT_RPM``,
    ``CROSSREF_REDIS_CACHE``, ``CROSSREF_CACHE_REDIS_URL``, ``CROSSREF_CACHE_TTL_SECONDS``, ..."""

    model_config = _section("CROSSREF_")

    api_email: str | None = Field(
        None, description="Contact email for the Crossref polite API pool (strongly recommended)."
    )
    api_key: str | None = Field(
        None, description="Crossref API key, for Plus/Metadata Plus access."
    )
    rate_limit_rpm: int = Field(
        200,
        ge=1,
        description="Crossref rate limit in requests per minute "
        "(raise to 600 if you set an email or have an API key).",
    )
    # Off by default: enrichment is a network fan-out against Crossref (and the
    # optional resolver) that adds seconds per paper and needs a polite-pool
    # email to run at volume. Per-run switches override this setting either
    # way: ``bibr chew --crossref`` / ``--no-crossref``, ``chew(crossref=...)``,
    # and the serve API's ``crossref`` form field.
    enrich: bool = Field(
        False,
        description="Enable Crossref/resolver reference enrichment (off by default). "
        "Per-run overrides: `bibr chew --crossref`/`--no-crossref`, `chew(crossref=...)`, "
        "or the serve API's `crossref` form field.",
    )
    # Every DOI-bearing reference otherwise costs its own /works/{doi} request
    # against a rate limiter shared by the whole process (and, with Redis, the
    # whole fleet). One /works?filter=doi:... request answers up to
    # _BULK_DOI_CHUNK of them and seeds the same response cache, so the per-ref
    # path below finds them already warm. Only hits are seeded: a DOI absent
    # from the bulk response still takes its own lookup, preserving the 404
    # semantics that stop a bad DOI from falling through to a title search.
    bulk_doi_lookup: bool = Field(
        True,
        description="Prefetch all DOI-bearing references in one Crossref filter query "
        "before the per-reference fan-out. Set false to restore one request per DOI.",
    )
    # Pipeline-fill parallelism for reference lookups. The SHARED rate limiter
    # (rate_limit_rpm), not this, enforces polite-pool compliance, so raising
    # concurrency only fills the pipeline — it never raises the request rate.
    # Sized so the 200 RPM polite pool stays saturated at ~4s/search latency.
    enrich_concurrency: int = Field(
        12, ge=1, description="Pipeline-fill parallelism for Crossref reference lookups."
    )
    # Per-paper wall-clock budget (seconds) for the whole enrichment stage.
    enrich_timeout: float = Field(
        120.0, description="Per-paper wall-clock budget in seconds for the whole enrichment stage."
    )
    # Per-HTTP-request timeout (seconds), decoupled from enrich_timeout so a
    # single hung Crossref call cannot monopolize a concurrency slot for the
    # entire per-paper budget.
    request_timeout: float = Field(
        15.0, gt=0, description="Per-HTTP-request timeout in seconds for Crossref calls."
    )
    # In-process LRU cache for works/search responses — duplicate refs across
    # a batch (and repeat serve requests) skip the API. 0 disables.
    cache_size: int = Field(
        1024,
        description="In-process LRU cache size for Crossref works/search responses. 0 disables.",
    )
    # --- Shared (tier-2) Redis response cache (opt-in) -------------------
    # When enabled, works/search responses are cached in Redis so they
    # survive restarts and are shared across bibr-serve and the workers.
    # Off by default → behavior is unchanged (in-process LRU only).
    # Env: CROSSREF_REDIS_CACHE
    redis_cache: bool = Field(
        False,
        description="Enable the shared (tier-2) Redis response cache for Crossref works/search "
        "responses. Off by default (in-process LRU only).",
    )
    # Redis URL for the shared cache. Falls back to REDIS_URL when unset.
    # Use a dedicated instance with `maxmemory-policy allkeys-lru` — cache
    # entries are reconstructible public metadata, unlike privacy-sensitive
    # job data (which needs noeviction). Env: CROSSREF_CACHE_REDIS_URL
    cache_redis_url: str | None = Field(
        None,
        description="Redis URL for the shared Crossref response cache. Falls back to REDIS_URL "
        "when unset; REDIS_PASSWORD is added when it names the same Redis host and port.",
    )
    # TTL for shared-cache entries, seconds (default 30 days). allkeys-lru
    # handles memory pressure; the TTL bounds staleness from upstream
    # corrections. Env: CROSSREF_CACHE_TTL_SECONDS
    cache_ttl_seconds: int = Field(
        2_592_000,
        description="TTL for shared Crossref cache entries, in seconds (default 30 days).",
    )
    # How long both cache tiers remember a DOI lookup's 404 (no Crossref
    # record: a malformed DOI or another registry's). Short next to the
    # positive TTL, since a newly registered DOI starts resolving within days.
    # 0 = never cached. Env: CROSSREF_NOT_FOUND_TTL_SECONDS
    not_found_ttl_seconds: int = Field(
        86_400,
        ge=0,
        description="How long a Crossref 404 for a DOI (no record) is remembered in the response "
        "caches, in seconds (default 1 day), so repeat lookups skip the request. 0 disables.",
    )
    # Merge accepted bib_match data into bib rows at export:
    # "off" (default) | "fill" (fill empty fields only) | "replace" (also overwrite
    # from a match carrying the reference's printed DOI)
    consolidate: Literal["off", "fill", "replace"] = Field(
        "off",
        description='Merge accepted bib_match data into bib rows at export: "off" (default), '
        '"fill" (fill empty fields only), or "replace" (also overwrite printed values, only '
        "from a match carrying the reference's printed DOI).",
    )

    # Check each reference's parsed volume, issue and pages against its
    # confident bib_match record at export. A disagreement is reported in
    # extraction.diagnostics.verification; a missing or misparsed value is
    # replaced only by the record's value as printed in the reference string.
    verify: bool = Field(
        True,
        description="Check parsed reference volume, issue and pages against the matched record "
        "at export: report disagreements, and fill or correct a value only when the record's "
        "value is printed in the reference string. Needs enrichment; off leaves bib[] as parsed.",
    )

    @field_validator("consolidate", mode="before")
    @classmethod
    def _lower_consolidate(cls, v):
        return v.lower() if isinstance(v, str) else v


class RorOptions(_BibrSettings):
    """ROR organization matching for affiliation strings and funder names.

    Runs as part of enrichment (``--crossref``), so it is off unless enrichment
    is on. Env: ``ROR_ENRICH``, ``ROR_CLIENT_ID``, ``ROR_URL``, ...
    """

    model_config = _section("ROR_")

    enrich: bool = Field(
        True,
        description="Match affiliation strings and funder names to ROR IDs when enrichment runs "
        "(`--crossref`). Set false to skip ROR.",
    )
    client_id: str | None = Field(
        None,
        description="ROR API client ID, sent as the Client-Id header. It raises the default "
        "request budget from 1000 to 2000 requests per 5 minutes. ROR client IDs are free, but "
        "ROR has paused new registrations.",
    )
    url: str = Field("https://api.ror.org/v2", description="ROR API base URL.")
    requests_per_5min: int | None = Field(
        None,
        ge=1,
        description="Client-side ROR request budget per 5 minutes, per process. Default: 1000 "
        "without a client ID (half ROR's limit of 2000 per IP address, so two processes on one "
        "address stay under it) and 2000 with one. Every bibr process and other ROR client "
        "behind one outgoing IP address shares ROR's 2000, so with N processes set at most "
        "2000/N. A 429 from ROR halves the budget in that process (not below 50, or this value "
        "if lower); the first lookup after an hour without one doubles it back, and the next "
        "doubling needs another such hour.",
    )
    request_timeout: float = Field(
        10.0, gt=0, description="Per-HTTP-request timeout in seconds for ROR calls."
    )
    enrich_timeout: float = Field(
        60.0,
        description="Per-paper wall-clock budget in seconds for ROR matching. Strings not "
        "matched in time are left without a match.",
    )
    cache_size: int = Field(
        4096,
        ge=0,
        description="In-process cache size for ROR answers (hits and misses). 0 disables.",
    )


class ResolverOptions(_BibrSettings):
    """Optional external bibr-resolver candidate-search service (tier 3 in the
    enrichment chain). Default-off: when ``url`` is unset, bibr behaves exactly
    as today. Env: ``BIBR_RESOLVER_URL``, ``BIBR_RESOLVER_ENRICH``,
    ``BIBR_RESOLVER_TIMEOUT``, ``BIBR_RESOLVER_RETRIES``, ``BIBR_RESOLVER_MAX_CONCURRENCY``,
    ``BIBR_RESOLVER_LIMIT``, ``BIBR_RESOLVER_FALLBACK_SOURCES``."""

    model_config = _section("BIBR_RESOLVER_")

    # Base URL of the resolver service, e.g. http://resolver-host:2010. Unset → disabled.
    url: str | None = Field(
        None,
        description="Base URL of the bibr-resolver service, e.g. http://resolver-host:2010. Unset = disabled.",
    )
    # Master gate: when False, the resolver is skipped even if url is set.
    enrich: bool = Field(
        True,
        description="Master gate for the resolver; when false the resolver is skipped even if url is set.",
    )
    # Per-request timeout (seconds) for single resolver calls (/search, /works, /health).
    # 30, not 10: a resolver under batch load queues searches behind its own
    # concurrency limit, and at 10 s many of them timed out and left the
    # reference unmatched. A healthy resolver answers in well under a second, so
    # this only matters when it is busy, where waiting beats giving up.
    timeout: float = Field(
        30.0,
        gt=0,
        description="Per-request timeout in seconds for resolver /search and /works calls "
        "(/health probes cap this at 10 s and do not retry timeouts).",
    )
    # A busy resolver answers 503; bibr used to take that as a failed search.
    retries: int = Field(
        3,
        ge=0,
        description="Retries for busy answers (429/502/503/504) and dropped connections; "
        "search timeouts retry at most once and /health probes do not retry timeouts. "
        "0 disables retries.",
    )
    retry_backoff: float = Field(
        1.0,
        ge=0,
        description="First wait in seconds before retrying a resolver call; it doubles on each "
        "retry (with jitter) and honors a longer Retry-After from the resolver, with every wait "
        "capped at 30 s.",
    )
    # Each paper builds its own resolver client, so the per-paper limits below
    # multiply by the papers in flight: 12 papers x 8 searches flooded a
    # resolver that runs 16 searches at once. This cap is shared by every paper
    # in the process.
    max_concurrency: int = Field(
        8,
        ge=0,
        description="Max resolver requests in flight across all papers in this process (per "
        "resolver URL). 0 = no cap.",
    )
    # Max candidates to request from the resolver /search endpoint.
    limit: int = Field(
        20, ge=1, description="Max candidates to request from the resolver /search endpoint."
    )
    # Max concurrent /search calls when prefetching a reference list's title searches.
    search_concurrency: int = Field(
        4,
        ge=1,
        description="Max concurrent /search calls when prefetching a reference list's title searches.",
    )
    # Assert the resolver is backed by the same corpus as CrossRef. When True, a
    # *clean* resolver miss (queried OK, no accepted match) skips the redundant
    # CrossRef fallback — it would only re-query the same data. A resolver *error*
    # (including an invalid response) still falls through to CrossRef.
    authoritative: bool = Field(
        False,
        description="Treat a clean resolver miss (queried OK, no accepted match) as final, skipping "
        "the redundant CrossRef fallback. A resolver error still falls through to CrossRef.",
    )
    # Corpora to query on /search. CrossRef only by default: the resolver serves OpenAlex
    # off separate slow-disk shards (8 indices, ~128 Quickwit splits per query vs 86 for
    # CrossRef — measured ~8x the per-search latency, and worse under concurrency because
    # Quickwit's split-search semaphore is global). Putting it on the primary path costs
    # every reference that penalty to rescue a few; use fallback_sources to pay it only for
    # the references CrossRef missed.
    # Empty → send no `sources`, letting the resolver use its own default tier.
    # NoDecode: keep pydantic-settings from JSON-decoding the env value so the
    # validator below receives the raw comma-separated string (env is "a,b", not JSON).
    sources: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["crossref"],
        description="Resolver corpora to query on /search (comma-separated in env, e.g. "
        '"crossref,openalex"). CrossRef only by default — OpenAlex is ~8x slower per '
        "search, so route it through fallback_sources instead. "
        "Empty = the resolver's own default tier.",
    )
    fallback_sources: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        description="Resolver corpora queried only for references left unmatched by the primary pass.",
    )
    # 4, not more: the fallback pass targets the slow OpenAlex shards, where one query
    # claims ~128 of Quickwit's 300 global split-search permits. Measured, /search starts
    # returning 503 ("resolver backend unavailable") from ~8 concurrent OpenAlex searches,
    # which costs more than the serialization it buys.
    fallback_search_concurrency: int = Field(
        4,
        ge=1,
        description="Max concurrent resolver searches in the unmatched-reference fallback pass.",
    )
    fallback_timeout: float = Field(
        30.0,
        gt=0,
        description="Whole-paper wall-clock deadline in seconds for the resolver fallback pass.",
    )
    # A reference the title passes left unmatched is searched once more with its
    # whole printed string, so a misparsed or missing title can still find its
    # work. On a 119-paper validation set it matched 115 of 923 references the
    # title passes missed, and agreed with the existing DOI on 98.6% of
    # references that were already matched.
    raw_search: bool = Field(
        True,
        description="Search the resolver with the whole reference string for references the "
        "title passes left unmatched; a candidate is accepted only when its title, year and "
        "first author (or volume and first page) are printed in that string.",
    )

    @field_validator("sources", "fallback_sources", mode="before")
    @classmethod
    def _split_sources(cls, v):
        """Accept a comma-separated env string or a list; normalize to lowercased tokens."""
        # Route through the shared CSV/JSON splitter (not a JSON-less comma
        # split) so the JSON form pydantic-settings decodes natively keeps
        # working alongside the comma-separated form the field descriptions
        # prescribe; ``lower=True`` keeps the previous lowercasing.
        return _split_csv_env(v, lower=True)

    @property
    def effective_fallback_sources(self) -> list[str]:
        """Corpora the fallback pass queries, in order, excluding primary searches."""
        primary = set(self.sources)
        return [s for s in dict.fromkeys(self.fallback_sources) if s not in primary]


class CacheOptions(_BibrSettings):
    """Result cache. Env: ``CACHE_ENABLED``, ``CACHE_TTL_SECONDS``, ..."""

    model_config = _section("CACHE_")

    enabled: bool = Field(True, description="Enable the result cache.")
    version: str = Field(
        default_factory=lambda: _compute_code_hash(),
        description="Cache version namespace; invalidates stored entries on change. Defaults to a "
        "hash of the code — override only to pin or force-invalidate manually.",
    )
    ttl_seconds: int = Field(
        86400,
        description="Result cache entry TTL in seconds. 0 or a negative value means no expiry.",
    )
    distributed_singleflight: bool = Field(
        True,
        description="Coalesce identical Redis-backed cache misses across workers. Fail-open.",
    )
    singleflight_wait_seconds: float = Field(
        10.0,
        ge=0,
        description="Maximum time a distributed waiter polls for the owner's result. "
        "Unset (left at its default without explicitly setting it) follows PIPELINE_TIMEOUT; "
        "an explicitly set value is the wait budget.",
    )
    singleflight_lease_ttl_seconds: int = Field(
        120, ge=1, description="TTL for a distributed extraction ownership lease."
    )
    singleflight_renew_interval_seconds: float = Field(
        30.0, gt=0, description="Interval between token-safe ownership renewals."
    )
    singleflight_poll_interval_ms: int = Field(
        100, ge=1, description="Base cache polling interval for distributed waiters."
    )
    operation_timeout_seconds: float = Field(
        5.0,
        gt=0,
        description="Upper bound in seconds for one response-cache operation (get, set, lease) "
        "in `bibr serve`. A slower Redis counts as a cache miss instead of stalling the request.",
    )
    # Opt-in disk cache for OCR stage output. When on, re-processing the same
    # PDF (same page range + OCR backend/model) reuses the cached OCR regions
    # from disk instead of re-running the OCR backend — the lever for eval
    # sweeps that re-run identical PDFs under different ref/parse parameters.
    # Off by default: never silently changes results unless opted in.
    # Env: CACHE_OCR.
    ocr: bool = Field(
        False,
        description="Opt-in disk cache for OCR stage output — reuses cached OCR regions for the "
        "same PDF instead of re-running the OCR backend. A complete entry also skips page "
        "rendering, layout detection and native-text analysis, so leave it off when timing "
        "runs. Entries are keyed on the settings, model pins and bibr version, not on source "
        "changes between releases; use a fresh CACHE_OCR_DIR per source revision when "
        "comparing revisions that touch those stages. Off by default.",
    )
    # Directory for the OCR disk cache. None → $XDG_CACHE_HOME/bibr/ocr (else
    # ~/.cache/bibr/ocr). Env: CACHE_OCR_DIR.
    ocr_dir: str | None = Field(
        None,
        description="Directory for the OCR disk cache. Null = $XDG_CACHE_HOME/bibr/ocr "
        "(else ~/.cache/bibr/ocr).",
    )
    # Opt-in disk cache for structured LLM responses, keyed on model, options,
    # schema and messages. A hit costs no tokens and no rate-limit slot. This is
    # not written by the offline Message Batches path (bibr/clients/batch.py
    # has no CLI or pipeline caller), so nothing prefills it today.
    # Off by default — like the OCR cache, it never silently changes
    # results unless opted in. Env: CACHE_LLM.
    llm: bool = Field(
        False,
        description="Opt-in disk cache for structured LLM responses, keyed on provider, model, "
        "options, schema, system prompt and ordered messages. Not written by the offline batch "
        "layer. Off by default.",
    )
    # Directory for the LLM response cache. None → $XDG_CACHE_HOME/bibr/llm
    # (else ~/.cache/bibr/llm). Env: CACHE_LLM_DIR.
    llm_dir: str | None = Field(
        None,
        description="Directory for the LLM response cache. Null = $XDG_CACHE_HOME/bibr/llm "
        "(else ~/.cache/bibr/llm).",
    )


class CircuitBreakerOptions(_BibrSettings):
    """Circuit breaker for upstream services. Env: ``CB_FAILURE_THRESHOLD``, ..."""

    model_config = _section("CB_")

    failure_threshold: int = Field(
        5,
        description="Consecutive failures before the circuit breaker opens for an upstream service.",
    )
    reset_timeout_seconds: float = Field(
        30.0, description="Seconds the circuit breaker stays open before allowing a retry probe."
    )
    failure_dedup_window: float = Field(
        2.0,
        description="Seconds within which repeated failures are deduplicated as a single event.",
    )


class AuthOptions(_BibrSettings):
    """HTTP API auth. Env: ``AUTH_API_KEY``."""

    model_config = _section("AUTH_")

    api_key: str | None = Field(
        None,
        description="When set, bibr serve enforces bearer-token auth on all endpoints except "
        "the public /health and /ready probes (anonymous /ready returns status only). "
        "Required in production (ENVIRONMENT=production refuses to start without it).",
    )

    @property
    def required(self) -> bool:
        """True when AUTH_API_KEY is set; server will enforce bearer-token auth."""
        return bool(self.api_key)


class CorsOptions(_BibrSettings):
    """HTTP CORS config. Env: ``CORS_ORIGINS``, ``CORS_ALLOW_CREDENTIALS``, ..."""

    model_config = _section("CORS_")

    origins: Annotated[list[str], NoDecode] = Field(
        [], description="Comma-separated list of allowed CORS origins for production."
    )
    allow_credentials: bool = Field(
        False, description="Allow credentials (cookies/auth headers) in CORS requests."
    )
    allow_methods: Annotated[list[str], NoDecode] = Field(
        ["*"], description="Allowed HTTP methods for CORS requests."
    )
    allow_headers: Annotated[list[str], NoDecode] = Field(
        ["*"], description="Allowed HTTP headers for CORS requests."
    )

    @field_validator("origins", "allow_methods", "allow_headers", mode="before")
    @classmethod
    def _split_lists(cls, v):
        return _split_csv_env(v)


class RedisOptions(_BibrSettings):
    """Redis client. Env: ``REDIS_URL``, ``REDIS_PASSWORD``."""

    model_config = _section("REDIS_")

    password: str | None = Field(
        None,
        description="Redis password. Required in production; injected into redis.url if unset there.",
    )
    url: str | None = Field(
        None,
        description="Redis connection URL. Defaults work with docker-compose; auto-built from password if unset.",
    )
    connect_timeout_seconds: float = Field(
        2.0,
        gt=0,
        description="Seconds to wait for a Redis TCP connection before treating Redis as down.",
    )
    socket_timeout_seconds: float = Field(
        5.0,
        gt=0,
        description="Seconds to wait for a single Redis command reply. A Redis that accepts "
        "connections but never answers fails the command instead of hanging the request.",
    )


class MlOptions(_BibrSettings):
    """Optional local ML models.

    The ``section_classifier_*`` fields are live: they configure the trained
    MiniLM section classifier used by ``structure/section_classifier.py``
    on the default pipeline path (see ``ML_SECTION_CLASSIFIER_MODEL_ID``).
    The ``paper_classifier_*`` fields likewise configure the trained paper-type
    classifier.
    """

    model_config = _section("ML_")

    # Which inference runtime serves bibr's own local models (layout detector,
    # section/paper classifiers, NER parser). "auto" prefers a model's ONNX
    # bundle (core install, onnxruntime) and falls back to the torch classes
    # when the bundle is absent and torch is importable; "onnx"/"torch" force
    # one and fail with a ConfigurationError naming the fix otherwise. See
    # bibr/utils/ml_runtime.py.
    runtime: Literal["auto", "onnx", "torch"] = Field(
        "auto",
        description="Inference runtime for the local models: 'auto' (ONNX bundle when published "
        "or configured, else torch when installed), 'onnx' (require the ONNX bundle), or 'torch' "
        "(require the torch extra).",
    )

    # CPU sessions of bibr's own ONNX models (layout, sentence segmenter, NER
    # parser, section/paper classifiers, front-matter tagger). onnxruntime sizes
    # each session's thread pool from the machine's CPU count and ignores a CPU
    # affinity mask or a cgroup CPU quota, and its idle workers spin-wait.
    # See bibr/utils/onnx_providers.py.
    onnx_threads: int = Field(
        0,
        ge=0,
        description="Intra-op threads of each CPU ONNX session. 0 (default) uses the CPUs this "
        "process may run on (the CPU affinity mask and any cgroup CPU quota applied to the "
        "machine's CPU count), instead of onnxruntime's own count, which ignores both.",
    )
    onnx_spinning: bool = Field(
        False,
        description="Let idle onnxruntime worker threads spin-wait for the next operator "
        "(onnxruntime's own default). Off by default: spinning burns CPU that the next "
        "stage or a second batch process could use.",
    )
    onnx_cpu_arena: bool = Field(
        True,
        description="Keep onnxruntime's CPU memory arena on bibr's CPU ONNX sessions "
        "(onnxruntime's own default). On by default together with ML_ONNX_CPU_ARENA_SHRINK "
        "(reuses buffers inside a forward pass, then returns unused blocks to the OS after each "
        "run). Set to false to disable the arena completely; layout and the sentence segmenter run "
        "without one either way.",
    )
    onnx_cpu_arena_shrink: bool = Field(
        True,
        description="Shrink onnxruntime's CPU memory arena after each inference call "
        "(memory.enable_memory_arena_shrinkage=cpu:0) when ML_ONNX_CPU_ARENA is enabled. "
        "Keeps intra-call buffer reuse while preventing peak-allocation retention across papers.",
    )

    # Trained section classifier (mmBERT-small two-head, document-context input
    # template, v7 multilingual; ships both INT8-embedding ONNX bundle and
    # PyTorch weights). When ``section_classifier_model_id`` is None,
    # classification falls back to the LLM path. Env: ``ML_SECTION_CLASSIFIER_MODEL_ID``,
    # ``ML_SECTION_CLASSIFIER_REVISION``.
    section_classifier_model_id: str | None = Field(
        "scienceverse/bibr-section-classifier-v7-mmbert-small",
        description="HF Hub repo id for the trained section classifier. Null falls back to the LLM "
        "classification path.",
    )
    section_classifier_revision: str = Field(
        "2be80ea3cef22e8d8c01421235b4906e20ac0920",
        description="HF Hub revision (commit SHA or branch) for the section classifier. Pinned "
        "to the audited commit (plus the additive ONNX bundle) so a hub push cannot change "
        "output; 'main' tracks the repo head.",
    )
    # Type-head softmax probability below which a trained-model prediction
    # collapses to UNKNOWN. Unset, it follows section_classifier_llm_escalation
    # (see section_classifier._min_confidence): 0.9 while escalation is on,
    # because the LLM types the headers the model is less sure of better than
    # the model does, and 0.5 when it is off, because there a collapse stays
    # UNKNOWN and 0.9 discards labels the model mostly gets right. With 16
    # classes the uniform baseline is ~0.06, so 0.5 keeps only predictions
    # where the model is meaningfully decisive. Set to 0.0 to disable.
    section_classifier_min_confidence: float | None = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Type-head softmax probability below which a section-classifier prediction "
        "collapses to UNKNOWN. Unset, it is 0.9 while ML_SECTION_CLASSIFIER_LLM_ESCALATION is "
        "on (the LLM types the collapsed headers) and 0.5 when it is off. Set to 0.0 to "
        "disable.",
    )
    # When the trained classifier's prediction is UNKNOWN — either collapsed
    # below ``section_classifier_min_confidence`` or confidently predicted as
    # the model's own 'unknown' class — escalate those headers to the batched
    # LLM classifier instead of discarding the header. Fires for every UNKNOWN,
    # so on papers with many topic subheadings most non-alias headings reach
    # the LLM; narrowing that to collapses-only needs a val-set measurement.
    section_classifier_llm_escalation: bool = Field(
        True,
        description="Escalate section headers the trained classifier leaves UNKNOWN "
        "(below-confidence collapses and confident unknown predictions) to the batched LLM "
        "classifier instead of discarding them. Also sets the default of "
        "ML_SECTION_CLASSIFIER_MIN_CONFIDENCE.",
    )
    # Override the device the classifier runs on. ``None`` picks automatically
    # (CUDA → CPU). MPS is opt-in via ``ML_SECTION_CLASSIFIER_DEVICE=mps`` —
    # benchmarked slower than CPU on this 22M-param model and the chunked
    # workaround for the MPS attention/softmax bug only matches CPU at
    # batch=64 (see ``section_classifier_model._pick_device``).
    section_classifier_device: str | None = Field(
        None,
        description="Device the section classifier runs on. Null = auto (CUDA -> CPU); "
        "MPS is opt-in (benchmarked slower than CPU on this model).",
    )
    # Trained OECD L1/L2 + paper_type multitask classifier (doc_context_v2
    # document-aware input; legacy title_abstract_v1 bundles also supported).
    # Mirrors the section_classifier_* fields above. Null falls back to
    # CoreMetadataExtractor._validate_classification's per-paper LLM call.
    # Env: ``ML_PAPER_CLASSIFIER_MODEL_ID``, ``ML_PAPER_CLASSIFIER_REVISION``.
    paper_classifier_model_id: str | None = Field(
        "scienceverse/bibr-paper-classifier",
        description="HF Hub repo id for the trained OECD/paper_type multitask classifier. "
        "Set to null to fall back to the existing LLM classification path. Defaults to the "
        "published v3 multilingual hierarchical classifier (jhu-clsp/mmBERT-small KD encoder; "
        "all 6 OECD L1, all 36 OECD L2, and all 8 paper types).",
    )
    paper_classifier_revision: str = Field(
        "4b137b2203d1f5d7d84fcf3bb2f8b50dbfae3596",
        description="HF Hub revision (commit SHA or branch) for the paper classifier. Pinned to "
        "the v3 multilingual hierarchical mmBERT-small KD release (torch weights and INT8-embedding "
        "ONNX bundle) so a hub push cannot change output; 'main' tracks the repo head.",
    )
    # paper_type-head softmax probability below which a trained-model
    # prediction is escalated to the LLM fallback (see
    # ``paper_classifier_llm_escalation``). OECD L1/L2 predictions are never
    # escalated to an LLM, so this threshold only gates paper_type escalation.
    paper_classifier_min_confidence: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="paper_type-head softmax probability below which a paper-classifier "
        "prediction is escalated to the LLM fallback (label_paper_type).",
    )
    # When the trained classifier's paper_type prediction falls below
    # ``paper_classifier_min_confidence``, escalate to the batched LLM
    # paper_type labeler instead of keeping the low-confidence prediction.
    paper_classifier_llm_escalation: bool = Field(
        True,
        description="Escalate low-confidence paper_type predictions to the LLM "
        "paper_type labeler instead of keeping them as-is.",
    )
    # OECD L1 (top-level domain) minimum softmax confidence gate. 0.0 disables
    # gating (default, preserving legacy behavior). When > 0 and below the
    # threshold, both L1 and L2 are emitted as null rather than a low-confidence
    # domain guess.
    paper_classifier_l1_min_confidence: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description="OECD L1 (domain) head softmax probability below which both domain and "
        "subdomain are emitted as null instead of a low-confidence label. 0.0 = always emit.",
    )
    # OECD L2 (subdomain) is the hardest, most ambiguous head; below this
    # softmax probability the subdomain is emitted as null rather than a
    # low-confidence guess (there is no LLM escalation for OECD). 0.0 disables
    # gating (always emit). L1/paper_type are emitted unconditionally
    # (paper_type has its own LLM escalation).
    paper_classifier_l2_min_confidence: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="OECD L2 (subdomain) head softmax probability below which the subdomain is "
        "emitted as null instead of a low-confidence label. 0.0 = always emit.",
    )
    paper_classifier_device: str | None = Field(
        None,
        description="Device the paper classifier runs on. Null = auto (CUDA -> CPU).",
    )

    # First-page region-role classifier (bibr/extract/front_role.py): a GBM
    # bundle over the front_role_features contract, trained separately
    # from publisher JATS projected onto OCR regions. Its role scores are
    # evidence for front-matter ownership (title/byline/affiliation/abstract
    # admission, masthead suppression) and for non-English reference headers.
    # Null disables it; front matter then rests on the lexical heuristics alone.
    # Loaded via bibr.utils.gbm_bundle.load_gbm_bundle: front_role.json and its
    # .npz (bibr-gbm/1), read with numpy alone.
    front_role_model_id: str | None = Field(
        "scienceverse/bibr-front-role-v2",
        description="HF Hub repo id (or local path) of the first-page region-role classifier "
        "bundle. Null disables the model and rests front matter on the lexical heuristics "
        "alone. A local path names the front_role.json manifest (bibr-gbm/1, its .npz "
        "beside it) or the directory holding them; scripts/export_gbm_bundle.py converts "
        "a .joblib bundle.",
    )
    # The pinned revision holds front_role.json/.npz (bibr-gbm/1) beside the joblib bundle.
    front_role_revision: str = Field(
        "460d701f4b39a12a11b0d17e33da771d4e71588d",
        description="Pinned revision for the front-role classifier bundle. Pinned so a hub push "
        "cannot change front-matter output; 'main' tracks the repo head.",
    )
    front_role_enabled: bool = Field(
        True,
        description="Consult the front-role classifier when a model id is configured. False "
        "keeps the model unloaded even when ML_FRONT_ROLE_MODEL_ID is set.",
    )
    # Minimum role probability before a model role counts as evidence in
    # front-matter resolution. 0.5 = the argmax must also be a majority.
    front_role_min_confidence: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="Minimum front-role probability for a model role to count as evidence.",
    )
    # A masthead this confident denies the row the right to root a record
    # (journal name / running head / volume line typed as a title by layout).
    front_role_masthead_confidence: float = Field(
        0.8,
        ge=0.0,
        le=1.0,
        description="Front-role masthead probability above which a row cannot be a title seed.",
    )
    # A row the heuristics seeded as a title but the classifier confidently
    # types as something else ("Correspondence", "A R T I C L E I N F O",
    # "CITATION", "Key Features" all score heading 1.00) keeps its title role
    # and loses only the right to *root a second record*. See
    # bibr/extract/front_matter.py::_record_title_indices.
    front_role_record_root_confidence: float = Field(
        0.9,
        ge=0.0,
        le=1.0,
        description="Front-role probability of a non-title role above which a title seed cannot "
        "root a second front-matter record. 1.0 disables the veto.",
    )
    # Front-matter tagger (bibr/front_tagger/): an encoder + CRF that labels the
    # printed title, names, affiliations and abstract on the first two pages, so
    # the title/keywords and authors LLM calls run only when it misses something.
    # bibr.run_mode.run_settings decides 'auto' for each run; standard mode sets 'only'.
    front_tagger_mode: Literal["auto", "off", "first", "primary", "only"] = Field(
        "auto",
        description="Who reads title, abstract, keywords and authors when a run has an LLM. "
        "'first': the front-matter tagger, and the LLM where that misses a part or is more likely "
        "wrong than right. 'primary': the tagger where it is confident "
        "(ML_FRONT_TAGGER_MIN_CONFIDENCE), else the LLM. 'off': always the LLM. 'auto': 'first' "
        "when the LLM is one of bibr's own models (what `--llm local` loads by default), 'off' "
        "with any other. 'only': the tagger alone, whatever its confidence, as standard mode does.",
    )
    front_tagger_model_id: str | None = Field(
        "scienceverse/bibr-front-tagger",
        description="HF Hub repo id or local directory of the front-matter tagger's ONNX bundle "
        "(an onnx/ directory with bibr_onnx.json). Not read when ML_FRONT_TAGGER_MODE is 'off'; "
        "null leaves the tagger off.",
    )
    front_tagger_revision: str | None = Field(
        "3af857ad9ba4821f5e7033389a7b565d2a1d9107",
        description="Pinned revision of the front-matter tagger bundle on the Hub.",
    )
    # Statement tagger (bibr/statement_tagger/): a small encoder that types the
    # paper's paragraphs as funding, competing interests, ethics, data
    # availability, acknowledgments or author contributions. On by default since
    # 0.9.0; set to null to read the statements with the rules alone.
    statement_tagger_model_id: str | None = Field(
        "scienceverse/bibr-statement-tagger-v2",
        description="Statement tagger: a local directory or Hub repo id of its ONNX bundle "
        "(bibr_onnx.json with model statement_tagger, model.onnx and tokenizer.json, in onnx/ or "
        "the directory itself). When set, the statements it finds replace the rules' funding, "
        "competing interests, ethics and data availability statements of their type, and give "
        "acknowledgments and author contributions a section when the paper has none. Defaults "
        "to the published tagger; null reads the statements with the rules alone.",
    )
    statement_tagger_revision: str | None = Field(
        "2c6cf05ab6f120a3accdec7db77df041eae66173",
        description="Hub revision (commit, branch or tag) of ML_STATEMENT_TAGGER_MODEL_ID when it "
        "is a Hub repo id; unset reads main. Ignored for a local directory.",
    )
    statement_tagger_device: str | None = Field(
        None,
        description="Device the statement tagger runs on. Null = auto (CUDA -> CPU).",
    )
    front_tagger_min_confidence: float = Field(
        0.9,
        ge=0.0,
        le=1.0,
        description="Lowest tag posterior on the title and author names (and mean on the "
        "abstract) at which the tagger's answer replaces the LLM calls with "
        "ML_FRONT_TAGGER_MODE=primary.",
    )
    classifiers_required: bool = Field(
        False,
        description="Fail readiness when a configured local classifier cannot be loaded. "
        "False keeps the existing LLM fallback and reports degraded readiness.",
    )
    paper_classifier_batch_size: int = Field(
        64, ge=1, description="Maximum paper-classifier micro-batch size."
    )
    paper_classifier_batch_timeout_ms: float = Field(
        5.0, ge=0, description="Paper-classifier cross-request coalescing window in milliseconds."
    )
    section_classifier_batch_size: int = Field(
        64, ge=1, description="Maximum section-classifier micro-batch size."
    )
    section_classifier_batch_timeout_ms: float = Field(
        5.0,
        ge=0,
        description="Section-classifier cross-request coalescing window in milliseconds.",
    )
    classifier_vram_safety_reserve_mb: int = Field(
        2048,
        ge=0,
        description="VRAM kept free after managed vLLM and classifier placement.",
    )
    paper_classifier_estimated_peak_mb: int = Field(
        1536,
        ge=0,
        description="Conservative paper-classifier weights plus forward-workspace estimate.",
    )
    section_classifier_estimated_peak_mb: int = Field(
        512,
        ge=0,
        description="Conservative section-classifier weights plus forward-workspace estimate.",
    )


class VllmMlxOptions(_BibrSettings):
    """vLLM-MLX subprocess. Env: ``VLLM_MLX_STARTUP_TIMEOUT``, ``VLLM_MLX_WARMUP_TIMEOUT``."""

    model_config = _section("VLLM_MLX_")

    startup_timeout: int = Field(
        180, description="Startup timeout in seconds for the managed vllm-mlx subprocess."
    )
    # First-inference paging on a 2 GB+ MLX model can take 30-60 s; allow a
    # generous ceiling so the warmup itself doesn't time out before paging
    # finishes. Only paid once per process lifetime.
    warmup_timeout: int = Field(
        300,
        description="Warmup timeout in seconds for the managed vllm-mlx subprocess's first inference "
        "(first-inference paging on a 2 GB+ model can take 30-60s).",
    )


class RapidMlxOptions(_BibrSettings):
    """Rapid-MLX subprocess. Env: ``RAPID_MLX_EXECUTABLE``, ``RAPID_MLX_PREFILL_STEP_SIZE``."""

    model_config = _section("RAPID_MLX_")

    executable: str = Field(
        "rapid-mlx",
        description="rapid-mlx executable path or command name for managed Rapid-MLX servers.",
    )
    startup_timeout: int = Field(
        600, description="Startup timeout in seconds for the managed Rapid-MLX subprocess."
    )
    warmup_timeout: int = Field(
        300, description="Warmup timeout in seconds for the managed Rapid-MLX subprocess."
    )
    prefill_step_size: int = Field(
        8192,
        description="Chunk size passed as --prefill-step-size to managed Rapid-MLX servers.",
    )
    max_num_seqs: int = Field(
        4,
        description="Max concurrent sequences for managed Rapid-MLX servers. Apple Silicon "
        "decode is bandwidth-bound, so batched sequences amortize weight reads and raise "
        "aggregate throughput; Rapid-MLX continuous batching is on by default.",
    )
    max_concurrent_requests: int = Field(
        4, description="Admission cap for managed Rapid-MLX servers."
    )
    spec_decode: Literal["auto", "mtp", "none"] = Field(
        "auto",
        description="Speculative decoding for the managed Rapid-MLX LLM server: 'auto' "
        "(attempt native MTP for Qwen3.5/3.6 models, relaunching without it when the "
        "checkpoint lacks MTP layers), 'mtp' (fail hard if unsupported), or 'none'. The "
        "multimodal OCR server is never launched with speculative decoding.",
    )
    pin_system_prompt: bool = Field(
        True,
        description="Pass --pin-system-prompt so the shared system prompt stays in the "
        "Rapid-MLX prefix cache under memory pressure.",
    )
    force_disk_check: bool = Field(
        True,
        description="Pass --force-disk-check so external HF caches are not rejected by the "
        "current filesystem's free-space check.",
    )
    hf_home: str | None = Field(
        None,
        description="HF_HOME override for managed Rapid-MLX subprocesses, useful for external "
        "model-cache drives.",
    )
    hf_hub_cache: str | None = Field(
        None,
        description="HF_HUB_CACHE override for managed Rapid-MLX subprocesses.",
    )
    home: str | None = Field(
        None,
        description="HOME override for managed Rapid-MLX subprocesses; Rapid-MLX stores some "
        "runtime files under the home directory.",
    )

    @field_validator("spec_decode", mode="before")
    @classmethod
    def _lower_spec_decode(cls, v):
        """Normalize the spec-decode choice so the Literal check is case-insensitive."""
        return v.strip().lower() if isinstance(v, str) else v


class PipelineOptions(_BibrSettings):
    """Pipeline orchestration. Env: ``PIPELINE_TIMEOUT``, ``PIPELINE_MEMORY_MODE``, ..."""

    model_config = _section("PIPELINE_")

    timeout: int = Field(300, description="Pipeline timeout in seconds.")
    mode: Literal["standard", "xl", "auto"] = Field(
        "standard",
        description='Run mode: "standard" (default) uses local models for metadata extraction '
        "with no LLM call (the front-matter tagger reads the title, authors and abstract), "
        '"xl" enables the configured LLM and OCR backend, and "auto" runs xl when an LLM is '
        "configured and standard otherwise. OCR and Crossref enrichment are configured "
        "separately: `bibr chew --standard` resets a saved OCR backend to text-layer unless "
        "an explicit OCR option is passed, `bibr.chew(..., mode='standard')` and `bibr mcp "
        "--standard` keep an explicitly configured OCR backend unless overridden (`ocr=False` "
        "or `--no-ocr`), and `bibr serve --standard` routes to text-layer or the HTTP OCR "
        "endpoint at `OCR_BASE_URL` unless overridden with `--ocr text-layer`.",
    )
    bibr_sha: str | None = Field(
        None,
        description="Deployed bibr commit SHA surfaced in qualification_provenance "
        "(falls back to BIBR_BUILD_SHA when unset).",
    )
    platform_sha: str | None = Field(
        None,
        description="Deployed serving-platform commit SHA surfaced in qualification_provenance.",
    )
    # Default memory mode when no --memory flag / LocalPipeline arg is given;
    # None uses system RAM and CUDA VRAM to select a memory mode.
    memory_mode: Literal["aggressive", "balanced", "keep_all"] | None = Field(
        None,
        description="Default memory mode when no --memory flag / LocalPipeline arg is given: "
        '"aggressive", "balanced", or "keep_all". Null selects aggressive on systems '
        "with <=8 GB RAM or CUDA GPUs below 12 GB of VRAM; otherwise balanced.",
    )
    integrity_statement_mode: Literal["legacy", "shadow", "active"] = Field(
        "shadow",
        description="Research-integrity statement resolver rollout mode. Shadow exports the "
        "compatibility statements and logs the comparison with the bounded selection at "
        "debug level.",
    )
    # Experimental: proximity alone does not establish the correct title in
    # multilingual front matter. Keep off until validated for the target inputs.
    title_prefer_byline_adjacent: bool = Field(
        False,
        description="Prefer the printed title row directly above the byline over a disagreeing "
        "model title (multilingual front matter). Experimental; validate on representative inputs.",
    )
    html_parser: Literal["html5lib", "lxml"] = Field(
        "lxml",
        description="HTML parser backend for native HTML/ePub documents and OCR HTML tables: "
        '"lxml" (default, fast C libxml2 parser; ~5-20x faster than html5lib) or "html5lib" '
        "(pure-Python spec-compliant HTML5 parser).",
    )
    # There is deliberately no workers-per-device setting: bibr serve pins one
    # inference worker (see bibr/serve/app.py). Concurrency comes from the
    # worker's async loop and the layout/segmenter GpuBatcher; a second worker
    # would duplicate the models (~1.5 GB RSS each), split the batcher, and
    # parallelize only GIL-bound Python, since the heavy stages already use
    # every core from one process.
    deployment_ready_timeout: int = Field(120, description="Deployment ready timeout in seconds.")
    max_file_size: int = Field(50 * 1024 * 1024, description="Max upload file size in bytes.")
    multipart_overhead_bytes: int = Field(
        1024 * 1024,
        ge=0,
        description="Bytes reserved above max_file_size for multipart boundaries and headers.",
    )
    restart_workers: bool = Field(
        False,
        description="Start a new inference worker when it dies, instead of stopping bibr serve. "
        "Either way the requests in flight on the dead worker are answered with a 503 at once; "
        "with true, async jobs still in the queue wait for the new worker; "
        "the default (false) stops the server so a supervisor restarts it.",
    )
    upload_spool_memory_bytes: int = Field(
        1024 * 1024,
        ge=0,
        description="Upload bytes retained in memory before the bounded spool rolls to disk.",
    )
    max_pages: int = Field(
        200,
        ge=1,
        description="Hard maximum pages processed per file. Requests beyond this range are capped "
        "to prevent compact many-page PDFs from exhausting render memory.",
    )
    max_concurrent_post_parse: int = Field(
        4, ge=1, description="Max concurrent post-parse tasks per request."
    )
    # Cloud-LLM only: with a remote LLM there is no OCR->LLM VRAM handoff, so
    # each OCR window's back half (parse -> extract -> enrich -> export) can
    # start as soon as that window's OCR completes, hiding the LLM/Crossref
    # tail under subsequent windows' OCR. Managed local LLM backends and
    # aggressive memory mode always keep the stage barrier regardless.
    stream_backhalf: bool = Field(
        True,
        description="Overlap each OCR window's back half (parse/extract/enrich/export) with "
        "subsequent windows' OCR. Only applies to the cloud-LLM path (LLM_BACKEND=cloud, memory "
        "mode not aggressive); managed local LLM backends keep the stage barrier. Escape hatch "
        "for debugging.",
    )
    # bibr batch only, and only with stream_backhalf: the next chunk starts once
    # this chunk's pages are read, so it renders while this chunk's last files
    # parse and export instead of after (bibr.batch.runner.LocalExecutor).
    overlap_chunks: bool = Field(
        True,
        description="In a local bibr batch on the streaming path (PIPELINE_STREAM_BACKHALF), "
        "start each chunk once the one before has read its last page, so the next chunk's "
        "pages are read while the last files of the one before are parsed and exported. At "
        "most two chunks are in flight and they share the back-half limit; each chunk still "
        "gets its own verdicts. false runs each chunk after the one before has ended.",
    )
    # glibc keeps freed page images and model buffers in its per-thread malloc
    # arenas, so a long batch keeps every chunk's high-water mark unless the
    # free pages are handed back (bibr.utils.heap).
    heap_trim: Literal["off", "chunk", "window"] = Field(
        "chunk",
        description='When freed heap goes back to the OS (glibc malloc_trim): "chunk" after each '
        "batch chunk, after each single paper, when bibr serve has no request left running and "
        'when a pipeline closes, "window" also between the render/OCR windows inside a chunk '
        '(lower footprint in large chunks, some throughput cost), "off" never. No effect on '
        "Windows or musl.",
    )
    # glibc gives threads up to eight malloc arenas per CPU core, and each one
    # keeps its own free memory (bibr.utils.heap). A single-paper library call
    # leaves this alone: the cap holds for the whole process and cannot be undone.
    malloc_arenas: int = Field(
        2,
        ge=0,
        description="malloc arenas a process may use (glibc's M_ARENA_MAX), set when a batch, "
        "the bibr serve worker, the demo or the MCP server starts. 0 leaves glibc's default of "
        "eight per CPU core. Ignored when MALLOC_ARENA_MAX is set in the environment; a "
        "single-paper library call keeps glibc's default; no effect off glibc Linux.",
    )
    # Max requests running the pipeline concurrently per worker (0 = unlimited).
    # The worker's async loop runs unbounded concurrent predicts; this
    # bounds peak host RAM (page images) under an upload flood. GPU peak VRAM is
    # bounded separately by the layout/segmenter GpuBatcher.
    max_inflight_requests: int = Field(
        8,
        description="Max requests running the pipeline concurrently per worker (0 = unlimited). "
        "Bounds peak host RAM under an upload flood.",
    )
    max_active_uploads: int = Field(
        8,
        ge=1,
        description="Maximum concurrent upload requests admitted by the API server before "
        "multipart parsing (excess requests receive HTTP 429).",
    )
    # Per-paper text-quality score (report-only): rates every region's text for
    # extraction garbage (mojibake, replacement chars, fragmented/spaced-out
    # words), aggregates the 10th percentile per page, and exports a paper-level
    # scalar plus a processing warning below the threshold. Never changes
    # extraction behavior.
    text_quality_report: bool = Field(
        True,
        description="Compute and export a per-paper text-quality score (report-only; "
        "10th-percentile aggregation of per-region garbage/fragmentation ratings).",
    )
    text_quality_warn_threshold: float = Field(
        0.5,
        description="Text-quality score below which a processing warning is attached to the paper.",
    )
    # Use the PDF's embedded outline (bookmarks) as a heading-level signal:
    # outline entries are fuzzy-matched to detected section headers and, on a
    # confident match, override numbering-inferred levels. Ships dark: flip
    # after an eval gate.
    outline_headings: bool = Field(
        False,
        description="Use the PDF outline (bookmarks) as a heading-level signal for section "
        "hierarchy. Ships dark pending an eval gate.",
    )
    # Build the internal lossless document layer (bibr.document): glyph fonts,
    # effective sizes, baselines, spans, lines, superscripts, furniture and
    # render recipes, read from the PDF text layer next to the native-text
    # pass. Changes no output; costs pdfium lock time per glyph.
    scan_article_split: bool = Field(
        False,
        description="On scanned pages, drop the regions of neighbouring articles (the "
        "previous article's tail and references before the paper's title, the next article "
        "after its references) before parsing. Off by default pending an eval on scans.",
    )
    document_layer: bool = Field(
        False,
        description="Build the internal document layer (glyph fonts, sizes, spans, lines, "
        "superscripts, furniture) from the PDF text layer. Internal only; changes no output.",
    )
    # Reviews and commentaries argue rather than report: their body headings
    # are discussion, not the introduction/methods/results the classifier
    # guesses one heading at a time. Applies only when the paper type says so
    # and the paper prints no methods or results part (a heading typed so from
    # its own words, or a guess on a heading that names the part).
    non_imrad_body_as_discussion: bool = Field(
        True,
        description="Type the guessed body headings of reviews and commentaries that print no "
        "Methods or Results part as discussion.",
    )

    @field_validator("heap_trim", mode="before")
    @classmethod
    def _lower_choice(cls, v):
        """Case-insensitive, like the other choice settings."""
        return v.strip().lower() if isinstance(v, str) else v

    @field_validator("mode", mode="before")
    @classmethod
    def _normalize_mode(cls, v):
        """Case-insensitive; legacy ``lite``/``fast`` → ``standard``, ``full`` → ``xl``."""
        if not isinstance(v, str):
            return v
        val = v.strip().lower()
        if val in ("lite", "fast"):
            return "standard"
        if val == "full":
            return "xl"
        return val


class JobsOptions(_BibrSettings):
    """Async job API (serve). Env: ``JOBS_ENABLED``, ``JOBS_TTL_SECONDS``, ``JOBS_MAX_ACTIVE``,
    ``JOBS_MAX_RUNNING``, ``JOBS_MAX_RETAINED``, ``JOBS_MAX_RETAINED_BYTES``, ``JOBS_STORE``,
    ``JOBS_REDIS_URL``, ``JOBS_KEY_PREFIX``, ``JOBS_REPLICA_ID``, ``JOBS_DEDUPE_INFLIGHT``.

    By default jobs are held in an in-process store on the single HTTP API-server
    process (``serve.app.main`` always pins ``num_api_servers=1`` because upload
    ownership, dispatch tracking, and readiness state are process-local).
    ``JOBS_STORE=redis`` moves job status, results, and the active-job cap into Redis
    so several ``bibr serve`` replicas behind one load balancer answer status/result
    polls for each other's jobs; uploads and execution stay on the replica that
    accepted the upload. Nothing here affects extraction output (see
    ``_FINGERPRINT_EXCLUDED_SECTIONS``).
    """

    model_config = _section("JOBS_")

    enabled: bool = Field(True, description="Enable the async job API (serve).")
    store: Literal["memory", "redis"] = Field(
        "memory",
        description="Where job status and results live: 'memory' (one replica; lost on "
        "restart) or 'redis' (shared by every replica pointed at the same Redis, so the "
        "active-job cap is global and any replica can answer status/result polls). "
        "Uploads and execution always stay on the replica that received the upload.",
    )
    redis_url: str | None = Field(
        None,
        description="Redis URL for JOBS_STORE=redis. Falls back to REDIS_URL (the cache's "
        "Redis) when unset; startup fails if neither is set. REDIS_PASSWORD is added when it "
        "names the same Redis host and port.",
    )
    key_prefix: str = Field(
        "bibr:jobs",
        description="Key prefix for the Redis job store. Every replica sharing one job "
        "namespace must use the same prefix; change it to isolate deployments that share "
        "a Redis.",
    )
    replica_id: str | None = Field(
        None,
        description="Identifier of this bibr serve replica, recorded on each job it "
        "executes and reported as `replica` in job status. Defaults to `<hostname>:<pid>`.",
    )
    ttl_seconds: int = Field(
        3600,
        description="TTL in seconds for completed job records. bibr serve needs at least 1.",
    )
    max_active: int = Field(32, description="Max admitted queued plus running jobs.")
    max_running: int = Field(
        8,
        ge=1,
        description="Max job inference descriptors dispatched concurrently.",
    )
    max_retained: int = Field(
        1024,
        ge=0,
        description="Max completed job results retained (in the process, or in Redis across "
        "every replica); oldest results are evicted.",
    )
    max_retained_bytes: int = Field(
        256 * 1024 * 1024,
        ge=0,
        description="Byte budget for retained job results (their encoded JSON bodies; the "
        "Redis store charges the same encoded size while holding the body compressed). "
        "Oldest results are evicted until the rest fit; the newest result is always kept so "
        "that an export larger than the budget can still be fetched once. 0 disables the "
        "budget (count-only retention).",
    )
    dedupe_inflight: bool = Field(
        False,
        description="Answer a job upload whose file (sha256), filename and options match a "
        "job this replica still has queued or running with that job, instead of running the "
        "paper twice. bibr serve has a single principal (the shared API key), so enable it only "
        "when every caller may share jobs; a multi-user front end should deduplicate per "
        "user itself.",
    )


class MeteringOptions(_BibrSettings):
    """Per-request usage metering (serve). Env: ``METER_ENABLED``, ``METER_LOG_PATH``.

    When ``log_path`` is set, request records are written as JSONL to that
    file while the inference worker writes extraction records (the only ones
    carrying LLM token usage) to the sibling ``<stem>.worker<suffix>`` file;
    each process rotates only its own file, so usage tallies must read both.
    Purely observational — does not affect extraction output.
    """

    model_config = _section("METER_")

    enabled: bool = Field(True, description="Enable per-request usage metering (serve).")
    log_path: str | None = Field(
        None,
        description="Path to write metering records as JSONL (request records; the worker "
        "writes extraction records to the sibling '<stem>.worker<suffix>' file, "
        "so read both files for token usage).",
    )
    log_max_bytes: int = Field(
        100 * 1024 * 1024,
        ge=0,
        description="Rotate the metering JSONL at this size (bytes). The metering middleware "
        "sits outside the auth gate, so unauthenticated request spam would otherwise grow the "
        "log without bound and exhaust disk. 0 disables rotation (unbounded).",
    )
    log_backup_count: int = Field(
        3,
        ge=0,
        description="Number of rotated metering-log backups to keep.",
    )


class McpOptions(_BibrSettings):
    """MCP endpoint on the serve app. Env: ``MCP_ENABLED``.

    When enabled (and the ``mcp`` extra is installed), ``bibr serve`` mounts a
    Model Context Protocol endpoint at ``/mcp`` (streamable HTTP) exposing the
    same chew-then-query tool surface as ``bibr mcp``, with extraction routed
    through the regular serve inference dispatch. Gated by the same bearer
    auth as every other route. Serve-only and purely additive — does not
    affect extraction output (see ``_FINGERPRINT_EXCLUDED_SECTIONS``). The
    stdio server (``bibr mcp``) honours ``chew_url_enabled`` and
    ``url_allowed_hosts`` too.
    """

    model_config = _section("MCP_")

    enabled: bool = Field(
        False,
        description="Mount the MCP endpoint at /mcp on bibr serve (requires the mcp extra).",
    )
    max_papers_per_session: int = Field(
        16,
        ge=1,
        description="Chewed papers retained in memory per MCP client session; the oldest "
        "is evicted beyond this.",
    )
    session_idle_timeout_seconds: float = Field(
        1800.0,
        ge=0,
        description="Seconds an MCP client session may sit idle before the server closes it "
        "and drops its papers. A client that disconnects without DELETE would otherwise pin "
        "its session — and up to max_papers_per_session full exports — for the process "
        "lifetime. 0 disables the timeout.",
    )
    chew_url_enabled: bool = Field(
        True,
        description="Expose the chew_url tool on the MCP servers (bibr mcp and the serve "
        "endpoint): a server-side, SSRF-guarded download of a public https:// URL routed "
        "into extraction. Disable to keep them free of outbound fetches an agent could "
        "use to send data out.",
    )
    url_allowed_hosts: Annotated[list[str], NoDecode] = Field(
        [],
        description="Restrict chew_url downloads to these hosts (subdomains included, "
        "e.g. 'arxiv.org' admits 'export.arxiv.org'). Empty = any public host.",
    )

    @field_validator("url_allowed_hosts", mode="before")
    @classmethod
    def _split_hosts(cls, v):
        # Hostnames are case-insensitive; the SSRF guard compares lowercased.
        return _split_csv_env(v, lower=True)


class GlobalSettings(_BibrSettings):
    """Application settings loaded from ``.env`` / environment.

    Each section is its own ``BaseSettings`` subclass with a short env prefix, so
    env vars read naturally: ``LLM_PROVIDER``, ``OCR_BACKEND``, ``CROSSREF_API_EMAIL``,
    ``REDIS_URL``, etc. No global ``BIBR_`` prefix, no ``__`` delimiters.

    Top-level, un-clustered vars (``ENVIRONMENT``, ``WTPSPLIT_MODEL``,
    ``WTPSPLIT_THRESHOLD``, ``WTPSPLIT_BLOCK_SIZE``, ``WTPSPLIT_STRIDE``, API keys, ...)
    are read bare.
    """

    model_config = SettingsConfigDict(
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        # Same null policy as the sections (see ``_section``): the literal
        # ``null`` sets None. Empty values are NOT ignored: a blank still
        # masks lower layers (see ``_BibrSettings``'s before-validator).
        env_parse_none_str="null",
    )

    # Top-level survivors (not clustered into any sub-model)
    ENVIRONMENT: str = Field(
        "development",
        description='Runtime environment: "development" or "production". '
        "In production mode, redis.password and auth.api_key are required.",
    )
    BIBR_BUILD_SHA: str | None = Field(
        None,
        pattern=r"^[0-9a-f]{40}$",
        description="Exact lowercase Git commit deployed by the serving environment.",
    )
    SERVE_LOG_LEVEL: str = Field(
        "info",
        description="Log level for bibr serve's own loggers (bibr.*), also handed to uvicorn: "
        "debug, info, warning or error. Metering records (METER_ENABLED) are "
        "emitted regardless of this level.",
    )

    @field_validator("SERVE_LOG_LEVEL", mode="before")
    @classmethod
    def _normalize_serve_log_level(cls, value):
        level = str(value).strip().lower()
        if level not in ("debug", "info", "warning", "error"):
            raise ValueError("SERVE_LOG_LEVEL must be one of debug, info, warning, error")
        return level

    HF_HUB_OFFLINE: bool = Field(
        False,
        description="Use only the models that are already on this computer, and download nothing. "
        "Fetch them first with bibr models download. The variable belongs to Hugging Face's own "
        "library; bibr also reads it from its settings files.",
    )
    WTPSPLIT_MODEL: str = Field(
        "scienceverse/bibr-sat-6l-sm-v31",
        description="WtP-split sentence segmentation model.",
    )
    WTPSPLIT_MODEL_REVISION: str | None = Field(
        None,
        description="HF Hub revision for a Hub-hosted wtpsplit model. Unset pins known "
        "defaults (scienceverse/bibr-sat-6l-sm-v31 and sat-6l-sm) to their audited commits "
        "and loads other Hub models from main; local bundles carry their own manifest revision.",
    )
    WTPSPLIT_THRESHOLD: float | None = Field(
        None,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Optional explicit wtpsplit sentence-boundary threshold.",
    )
    WTPSPLIT_BLOCK_SIZE: int | None = Field(
        None,
        gt=0,
        description="Optional explicit wtpsplit inference block size.",
    )
    WTPSPLIT_STRIDE: int | None = Field(
        None,
        gt=0,
        description="Optional explicit wtpsplit inference stride.",
    )
    EQUATION_EXTRACTION: bool = Field(True, description="Extract equations from OCR output.")
    EQUATION_EXTRACTION_TIMEOUT_SECONDS: int = Field(
        90, description="Timeout in seconds for equation extraction."
    )
    EQUATION_LLM_FALLBACK_MIN_REGEX_STATS: int = Field(
        0,
        description=(
            "Opt-in cost gate for the LLM equation fallback. When > 0, the "
            "fallback runs only on papers whose regex pass already found at "
            "least this many non-LaTeX statistical components — a paper-level "
            "proxy for 'this paper reports statistics'. 0 (default) always "
            "runs the fallback. Measured on a 149-paper run: threshold 1 cut "
            "~20% of fallback calls at ~95% recall of LLM-only stat components."
        ),
    )
    IMPLICIT_SECTION_DETECTION: bool = Field(
        True, description="Infer implicit sections from body text when headers are absent."
    )
    FRONT_TAGGER_RULES: bool = Field(
        False,
        description="Read the front matter with the local rules that put right what the tagger "
        "alone leaves wrong: author names and keywords it cut short, abstracts it split, "
        "affiliations it left untagged, and the title's language. A run that asks the tagger "
        "sets it; where the LLM reads the front matter, those readings are left to it.",
    )
    EQUATION_REPAIR_GLITCHES: bool = Field(
        False,
        description="Read statistic text through the deterministic glitch-repair rules and leave "
        "out a value whose power of ten was not read. Standard mode sets it. Stays false by "
        "default in XL so partial regex repairs do not starve the LLM equation fallback on "
        "sentences with dropped threshold comparators (opt-in via EQUATION_REPAIR_GLITCHES=true "
        "for bounded deterministic repair in XL).",
    )
    CITATION_RULE_TIER3: bool = Field(
        False,
        description="Link the author-year citations the exact reading leaves over with the "
        "matcher's rules (family prefixes, a close spelling, et al. forms) where an LLM "
        "would be asked. Standard mode sets it; an XL run asks the LLM.",
    )
    EXPORT_UNMATCHED_CITATIONS: bool = Field(
        False,
        description="Emit high-confidence citations without a matching reference as bib xref "
        "rows with target_id=null. Standard mode enables this unless explicitly disabled.",
    )
    FUNDING_RULES: bool = Field(
        False,
        description="With no LLM, read the funders and award numbers from the funding statement "
        "with the local rules, so ``funding`` is not left empty. Standard mode sets it; an XL run "
        "asks the LLM, which reads long multi-agency statements better.",
    )
    AFFILIATION_RULES: bool = Field(
        False,
        description="With no LLM, read the institution, department, city and country of each "
        "affiliation string with the local rules. Standard mode sets it; an XL run asks the LLM.",
    )
    CONTRIBUTION_RULES: bool = Field(
        True,
        description="Read each author's roles from the author-contributions statement with the "
        "local rules. An XL run skips the LLM contribution prompt when all authors are already "
        "covered and falls back to the LLM only for unresolved human authors (preserving local, "
        "native JATS, and organization roles); when false, it asks the LLM for every paper. "
        "Standard mode always uses the rules.",
    )
    SELF_CITATION_METADATA: bool = Field(
        True,
        description="Read the citation a paper prints on its first page ('Citation: ...', 'To "
        "cite this article: ...') with the reference parser, and fill the journal, volume, issue, "
        "pages and publication year the extraction left empty, and the title and authors when it "
        "found none, when the line is about this paper (same DOI, else same title, else a "
        "matching first author, else a label that names this article). What is still missing "
        "of the journal, volume, issue and pages is read from the running heads ('BMC "
        "Psychology (2026) 14:1934'). Never overwrites a value. The line on the first page is "
        "read with the local reference parser (REF_PARSE_STRATEGY=ner), not without an LLM "
        "(--no-llm); the running heads need no model.",
    )
    FIGURE_IMAGES: bool = Field(False, description="Extract figure images from PDFs.")
    # Reference extraction strategy — DECOUPLED segmentation + parsing axes
    # (resolved in bibr.run_mode.resolve_ref_strategies; per-run
    # overrides ride RunConfig via chew(refs=...) / CLI --refs/--ref-seg).
    # The local encoder-CRF parser ("ner") is the default: reference parsing
    # is the bulk of bibr's LLM tokens, so doing it locally cuts most of the
    # per-paper cost. To use LLM field parsing instead, set parse=llm (CLI
    # `--refs llm`). Segmentation defaults to the local geometry GBM ("geom"),
    # which cascades region anchors → LLM → CRF when geometry is absent or
    # unconfident — val-86 paired judge GEOM 13 / llm 9 / tie 6, aggregate F1
    # >= llm on all domains, ~free. REF_SEG_STRATEGY=region makes region
    # anchors the primary tier (still LLM → CRF fallback); REF_SEG_LLM_FALLBACK
    # =false removes the LLM tier from the cascade entirely. Set
    # REF_SEG_STRATEGY=llm (CLI `--ref-seg llm`) to force the LLM segmenter.
    REF_SEG_STRATEGY: Literal["llm", "crf", "geom", "region"] | None = Field(
        "geom",
        description='Reference-segmentation strategy: "geom" (default; local line tagger and '
        "geometry GBM, cascading through layout-region anchors, optional LLM, and the ONNX text "
        'tagger / legacy CRF), "region" (zero-cost layout-region anchors as primary tier), '
        '"llm" (force the LLM segmenter), or "crf" (ONNX text reference tagger by default; falls '
        "back to the torch ModernBERT+CRF segmenter when REF_TEXT_SEG_MODEL_ID is null).",
    )
    REF_PARSE_STRATEGY: Literal["llm", "ner", "llm-chunked", "ref-llm", "off"] | None = Field(
        "ner",
        description='Reference-parsing strategy: "ner" (default; local encoder-CRF parser, no '
        'per-reference LLM cost), "ref-llm" (dedicated fine-tuned reference model), "llm" (batched LLM), "llm-chunked" (chunk-tolerant '
        'LLM parse over region-aligned chunks), or "off" (disable reference extraction entirely).',
    )
    # "off" disables reference extraction entirely (no segmentation, no
    # parsing, empty bib/bib_match/xref tables) while keeping core metadata,
    # sections, and equations. --no-llm also skips metadata LLM calls and equations.
    REF_NER_LLM_FALLBACK: bool = Field(
        True,
        description="Review flagged NER reference parses with the configured fine-tuned endpoint; retain NER on failed or weaker reviews.",
    )
    REF_NER_LLM_MIN_COVERAGE: float = Field(
        0.8,
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="Route references below this source-word coverage to fine-tuned review; this is a routing check, not confidence.",
    )
    REF_NER_LLM_LONG_CHARS: int = Field(
        1200,
        ge=1,
        description="Route longer reference strings to fine-tuned review to check NER input-window loss.",
    )
    REF_NER_LLM_MAX_REVIEWS: int = Field(
        32,
        ge=0,
        description="Maximum fine-tuned NER reviews per reference list; unrevised entries retain their NER parse.",
    )
    REF_LLM_BASE_URL: str | None = Field(
        None,
        description="OpenAI-compatible /v1 endpoint for the dedicated fine-tuned reference parser.",
    )
    REF_LLM_MODEL: str | None = Field(
        None,
        description="Served fine-tuned model or LoRA alias implementing ref-llm-sft@1; not the base model.",
    )
    REF_LLM_API_KEY: str | None = Field(
        None,
        repr=False,
        description="Bearer credential for the dedicated reference parser endpoint.",
    )
    REF_LLM_MAX_CONCURRENCY: int = Field(
        4, ge=1, le=64, description="Concurrent reference-parser requests per paper."
    )
    REF_LLM_TIMEOUT_SECONDS: float = Field(
        30, gt=0, allow_inf_nan=False, description="Deadline for one reference-parser request."
    )
    REF_LLM_TOTAL_TIMEOUT_SECONDS: float = Field(
        120,
        gt=0,
        allow_inf_nan=False,
        description="Total reference-parser request budget per paper; unfinished entries use NER.",
    )
    REF_LLM_MAX_TOKENS: int = Field(
        512, ge=1, le=8192, description="Output-token cap for one fine-tuned reference parse."
    )
    REF_LLM_MAX_INPUT_CHARS: int = Field(
        4000,
        ge=1,
        description="Maximum reference input size; longer entries use NER without silent truncation.",
    )

    # llm-chunked: chunk-tolerant LLM parse over region-aligned chunks (no
    # numbered-list contract) — seg-error-immune on the generative path since
    # the model finds its own reference boundaries. Opt-in pending judge gate.
    # References per LLM parse call. Each call carries ~1.7k fixed input
    # tokens (schema + instructions), so larger batches cut per-paper cost
    # near-proportionally; 15 ≈ -35% total ref tokens vs 5. Sample-validated
    # 2026-06-12 (3 gold-val papers, metrics unchanged); full judge re-gate
    # pending.
    REF_PARSE_BATCH_SIZE: int = Field(
        15,
        description="References per LLM parse call. Larger batches cut per-paper token cost "
        "near-proportionally (each call carries ~1.7k fixed schema/instruction tokens).",
    )
    # Output-token cap for a single ref-parse batch (overrides the global
    # LLM_MAX_TOKENS, which also sizes the much larger metadata calls). A
    # 15-ref batch emits ~1.5-4k JSON tokens, so 8192 is ample headroom — its
    # real job is to bound a *degenerate* generation: a small model under greedy
    # decode can loop on repetitive input (e.g. APA-ellipsis author lists) and
    # run to the cap. Keeping the cap below the per-request hard timeout makes
    # such a batch return as a truncated `IncompleteOutputException` (fast,
    # detectable → NER fallback) instead of burning the whole pipeline budget on
    # a timeout. See `_parse_references_llm`.
    REF_PARSE_MAX_TOKENS: int = Field(
        8192,
        description="Output-token cap for a single LLM ref-parse batch, overriding LLM_MAX_TOKENS "
        "for this call. Bounds degenerate generations to a fast, detectable truncation.",
    )
    # Local geometry reference segmenter (REF_SEG_STRATEGY=geom). Frozen GBM
    # bundle in a public HF repo, loaded via bibr.utils.gbm_bundle.load_gbm_bundle:
    # geom_segmenter.json and its .npz (bibr-gbm/1), read with numpy alone.
    REF_GEOM_SEG_MODEL_ID: str = Field(
        "scienceverse/bibr-geom-segmenter-v1",
        description="HF Hub repo id for the local geometry reference segmenter (REF_SEG_STRATEGY=geom). "
        "A local path names the geom_segmenter.json manifest (bibr-gbm/1, its .npz beside it) "
        "or the directory holding them; scripts/export_gbm_bundle.py converts a .joblib bundle.",
    )
    # Keep the pinned bundle compatible with geom_adjacent_features patterns.
    # The pinned revision holds geom_segmenter.json/.npz (bibr-gbm/1) beside the joblib bundle.
    REF_GEOM_SEG_REVISION: str = Field(
        "88a292ffc709e5338dc5faf078fd8337b3ff962d",
        description="Pinned commit revision for the geometry reference segmenter bundle.",
    )
    # Line-sequence tagger the geom tier tries before the GBM
    # (bibr/extract/geom_tagger.py). On by default since 0.9.0.
    REF_GEOM_TAGGER_MODEL_ID: str | None = Field(
        "scienceverse/bibr-ref-line-tagger-v2",
        description="Geometry line tagger: a Hub repo id or a local directory (gate.json plus "
        "tagger.onnx and tagger.json, beside it or in onnx/). When set, the geom reference "
        "segmentation tier asks it first and its answer is final when its gate accepts; otherwise "
        "the tier goes on with REF_GEOM_SEG_MODEL_ID exactly as without it. Defaults to the "
        "published tagger; null leaves the tier to REF_GEOM_SEG_MODEL_ID alone.",
    )
    REF_GEOM_TAGGER_REVISION: str | None = Field(
        "e22fe891d5fab467d1f5a66e7f4bf5ec0bf53464",
        description="Hub revision (commit, branch or tag) of REF_GEOM_TAGGER_MODEL_ID when it is "
        "a Hub repo id; unset reads main. Ignored for a local directory.",
    )
    # Per-paper geometry confidence below which segmentation cascades to the LLM.
    REF_GEOM_SEG_CASCADE_THRESHOLD: float = Field(
        0.90,
        ge=0.0,
        le=1.0,
        description="Per-paper geometry confidence below which reference segmentation cascades to the LLM.",
    )
    # A decisive boundary classifier can still lose anchors during alignment.
    # Decline when too few labeled boundaries survive, regardless of confidence.
    REF_GEOM_MIN_ALIGN_YIELD: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="Alignment-yield (aligned/labeled boundaries) below which the geometry segmenter "
        "declines regardless of confidence, cascading to the next tier.",
    )
    # Split merged references before parsing, while preserving citations that
    # belong inside a reference title (such as reply/comment titles).
    REF_SPLIT_MERGED_REFS: bool = Field(
        True,
        description="Split a reference string containing a second author-date onset before parsing "
        "(segmenter-agnostic, post-segmentation merged-reference splitter).",
    )
    # Law, history and much of the humanities cite in notes and print no
    # reference list. With no list found, or one that parses to at most two
    # references, and at least five notes citing works in full, the notes'
    # citations become the reference list (bibr.extract.footnote_citations).
    REF_FOOTNOTE_CITATIONS: bool = Field(
        True,
        description="Read the reference list from the citations in the paper's footnotes and "
        "endnotes when no reference list is found, or one that parses to at most two references, "
        "and at least five notes cite works in full.",
    )
    # Layout-region anchor segmentation, the zero-cost fallback tier between
    # LLM seg and the CRF last resort: reference_content region onsets are
    # filtered to genuine ref starts and snapped onto the ref text. Occupies
    # only the failure slot (LLM timeout/0-spans), where CRF-or-nothing used
    # to be the remaining option; also covers scanned PDFs with no text layer.
    REF_SEG_REGION_ANCHORS: bool = Field(
        True,
        description="Enable layout-region anchor segmentation, the zero-cost fallback tier between "
        "geom/LLM segmentation and the CRF last resort.",
    )
    # Allow the token-costly LLM anchor-emit tier in the segmentation fallback
    # chain (geom decline → region anchors → LLM → CRF). Regions cover nearly
    # all PDFs, so the LLM tier now mostly serves DOCX (no layout regions) and
    # no-`ml` installs. Off = skip straight to the local CRF/marker-split
    # tiers. An explicit REF_SEG_STRATEGY=llm is unaffected.
    REF_SEG_LLM_FALLBACK: bool = Field(
        True,
        description="Allow the token-costly LLM tier in the reference-segmentation fallback chain "
        "(geom decline -> region anchors -> LLM -> CRF). Off skips straight to CRF/marker-split.",
    )
    # Compare region segments with an independent source-record count to catch
    # missing anchors. Keep the region result as a reserve if LLM recovery fails.
    REF_SEG_MIN_SOURCE_RECALL: float = Field(
        0.6,
        ge=0.0,
        le=1.0,
        description="Fraction of reference-section source records the region tier must recover as "
        "segments; below it, escalate to the LLM tier instead of accepting the segmentation. "
        "0 disables the backstop.",
    )
    REF_TRAINING_DATA_DIR: str | None = Field(
        None,
        description="Directory to save raw bibliography text + LLM extracts as JSON pairs for "
        "reference-extraction model training. Unset disables capture.",
    )
    # NER checkpoints — accept either a local path or an HF Hub repo id
    # (optionally suffixed ``:filename.pt``). Override to pin a local build or
    # a forked repo.
    NER_SEG_CKPT: str = Field(
        "scienceverse/bibr-segmenter-v1",
        description="Local path or HF Hub repo id for the NER reference-segmenter checkpoint "
        "(optionally suffixed :filename.pt).",
    )
    # ONNX token tagger that takes the CRF segmenter's place
    # (bibr/extract/text_segmenter.py). On by default since 0.9.0.
    REF_TEXT_SEG_MODEL_ID: str | None = Field(
        "scienceverse/bibr-ref-text-segmenter-v2",
        description="Text reference segmenter: a Hub repo id or a local directory (segmenter.json, "
        "model.onnx and tokenizer.json, in it or in onnx/). When set, it replaces the CRF "
        "segmenter (NER_SEG_CKPT) as the last-resort segmentation tier and needs no torch; the "
        "CRF is then not loaded. Setting both this and NER_SEG_CKPT away from its default is an "
        "error. Defaults to the published segmenter; null brings back the CRF segmenter.",
    )
    REF_TEXT_SEG_REVISION: str | None = Field(
        "529dd7e40f7a2809da54daea513f8288d6cc929c",
        description="Hub revision (commit, branch or tag) of REF_TEXT_SEG_MODEL_ID when it is a "
        "Hub repo id; unset reads main. Ignored for a local directory.",
    )
    # Parser default is v8: mmBERT-small + feature-gated CRF on 1.60M leak-free BIO
    # refs, published as an ONNX bundle (onnx/model.onnx), so it runs through ONNX
    # Runtime by default (including under ML_RUNTIME=torch when no torch weights are
    # bundled). To load PyTorch weights instead, point this at a torch v4-format
    # checkpoint such as scienceverse/bibr-parser-v5-1-ultrabert; legacy v1 parser
    # checkpoints are no longer loadable here.
    NER_PARSER_CKPT: str = Field(
        "scienceverse/bibr-parser-v8-mmbert-small",
        description="Local path or HF Hub repo id for the NER reference-parser bundle/checkpoint "
        "(ONNX bundle or torch v4-format checkpoint, optionally suffixed :filename.pt).",
    )
    # Pin each checkpoint to an immutable commit SHA. This makes loads
    # reproducible and lets ``hf_hub_download`` serve the cached snapshot with no
    # network round-trip (a SHA revision skips the etag check). Set to ``"main"``
    # to track the latest revision instead. See bibr/ner/checkpoint.py.
    NER_SEG_REVISION: str = Field(
        "344f27d851ffb901b2659629ac879f10b6eba234",
        description='Pinned commit revision for the NER segmenter checkpoint. Set to "main" to '
        "track the latest revision instead.",
    )
    NER_PARSER_REVISION: str = Field(
        "5723be8a47f07dee397afac7d26107310a324234",
        description='Pinned commit revision for the NER parser checkpoint. Set to "main" to track '
        "the latest revision instead; a parser repo that ships its own encoder code (v5) loads "
        "only from a commit SHA or a local directory.",
    )
    # Unset, the encoder comes from the checkpoint (bibr.ner.parser.resolve_encoder):
    # the parser repo itself when it ships a config.json, else ModernBERT-base.
    NER_PARSER_ENCODER: str | None = Field(
        None,
        description="Encoder (HF Hub repo id or local directory) whose config, modeling code and "
        "tokenizer the torch NER parser loads. Unset: the checkpoint's own (a parser repo with a "
        "config.json, at NER_PARSER_REVISION), else answerdotai/ModernBERT-base.",
    )
    NER_PARSER_ENCODER_REVISION: str | None = Field(
        None,
        description="Revision of NER_PARSER_ENCODER. An encoder with its own modeling code runs it "
        "only from a local directory or a commit SHA revision.",
    )
    NER_DEVICE: str | None = Field(
        None, description="Device for NER checkpoints: cpu, cuda, or mps (auto-detected if unset)."
    )
    OCR_BASE_URL: str = Field(
        "http://localhost:8080",
        description="OCR server base URL (Docker Compose overrides this with its private bibr-ocr host).",
    )
    SEGMENTER_SUB_BATCH_SIZE: int = Field(
        32,
        description="Texts per sentence-splitter call on a CUDA session, and the most texts "
        "bibr serve gathers into one splitter batch.",
    )
    # wtpsplit pads every text of a call to the longest one in it. On a CPU the
    # padded positions cost more than batching saves, so each text is split on
    # its own (see BaseSentenceSegmenter._split_many).
    SEGMENTER_CPU_SUB_BATCH_SIZE: int = Field(
        1,
        ge=1,
        description="Texts per sentence-splitter call on a CPU session. With 1, each text is "
        "split on its own: nothing is padded, and its sentences do not depend on the other "
        "texts of the batch. 32 restores the grouping of 0.9.2 and earlier.",
    )
    SEGMENTER_GPU_MEM_LIMIT_MB: int = Field(
        0, description="GPU memory limit in MB for the sentence segmenter (0 = unlimited)."
    )
    # Coalescing window (ms) for the serve segmenter's GpuBatcher — gathers
    # texts from concurrent requests into one wtpsplit call. Mirrors
    # LAYOUT_BATCH_TIMEOUT_MS; 0 = no coalescing wait (admission-gate only).
    SEGMENTER_BATCH_TIMEOUT_MS: int = Field(
        5,
        description="Coalescing window in milliseconds for the serve segmenter's GpuBatcher "
        "(0 = no coalescing wait, admission-gate only).",
    )
    # Run the serve sentence segmenter on GPU. None = auto-detect (use CUDA when
    # onnxruntime exposes it). CPU segmentation is NOT cheap on large papers
    # (~197s for a 137k-char doc vs ~0.7s on GPU — the dominant cost of the
    # pipeline timeout), so the accelerator is used by default. Force CPU with
    # SEGMENTER_USE_GPU=false only on VRAM-tight boxes that co-locate OCR.
    SEGMENTER_USE_GPU: bool | None = Field(
        None,
        description="Run the serve sentence segmenter on GPU. Null = auto-detect (CUDA when "
        "onnxruntime exposes it). Force CPU only on VRAM-tight boxes that co-locate OCR.",
    )
    GOOGLE_API_KEY: str | None = Field(
        default=None,
        validation_alias=AliasChoices("GOOGLE_API_KEY", "GEMINI_API_KEY", "LANGEXTRACT_API_KEY"),
        description="Google AI API key, for LLM_PROVIDER=google. Legacy aliases GEMINI_API_KEY "
        "and LANGEXTRACT_API_KEY also accepted.",
    )
    ANTHROPIC_API_KEY: str | None = Field(
        default=None,
        validation_alias=AliasChoices("ANTHROPIC_API_KEY", "CLAUDE_API_KEY"),
        description="Anthropic API key, for LLM_PROVIDER=anthropic. Alias CLAUDE_API_KEY also accepted.",
    )
    GROQ_API_KEY: str | None = Field(
        default=None,
        validation_alias="GROQ_API_KEY",
        description="Groq API key, for LLM_PROVIDER=groq.",
    )

    # Sub-sections — each reads its own env prefix on instantiation.
    llm: LlmOptions = Field(default_factory=LlmOptions)
    ocr: OcrOptions = Field(default_factory=OcrOptions)
    ocr_vision: OcrVisionOptions = Field(default_factory=OcrVisionOptions)
    fig: FigureOptions = Field(default_factory=FigureOptions)
    layout: LayoutOptions = Field(default_factory=LayoutOptions)
    crossref: CrossrefOptions = Field(default_factory=CrossrefOptions)
    resolver: ResolverOptions = Field(default_factory=ResolverOptions)
    ror: RorOptions = Field(default_factory=RorOptions)
    cache: CacheOptions = Field(default_factory=CacheOptions)
    cb: CircuitBreakerOptions = Field(default_factory=CircuitBreakerOptions)
    cors: CorsOptions = Field(default_factory=CorsOptions)
    redis: RedisOptions = Field(default_factory=RedisOptions)
    ml: MlOptions = Field(default_factory=MlOptions)
    vllm_mlx: VllmMlxOptions = Field(default_factory=VllmMlxOptions)
    rapid_mlx: RapidMlxOptions = Field(default_factory=RapidMlxOptions)
    pipeline: PipelineOptions = Field(default_factory=PipelineOptions)
    auth: AuthOptions = Field(default_factory=AuthOptions)
    jobs: JobsOptions = Field(default_factory=JobsOptions)
    metering: MeteringOptions = Field(default_factory=MeteringOptions)
    mcp: McpOptions = Field(default_factory=McpOptions)

    # ------------------------------------------------------------------
    # Validators (rewritten against nested form)
    # ------------------------------------------------------------------
    @field_validator("REF_SEG_STRATEGY", "REF_PARSE_STRATEGY", mode="before")
    @classmethod
    def lower_ref_strategy(cls, v):
        """Normalize strategy values so the Literal check is case-insensitive."""
        return v.lower() if isinstance(v, str) else v

    @model_validator(mode="after")
    def validate_wtpsplit_windowing(self) -> "GlobalSettings":
        """Require explicit sentence-segmenter windowing to be a valid pair."""
        block_size = self.WTPSPLIT_BLOCK_SIZE
        stride = self.WTPSPLIT_STRIDE
        if (block_size is None) != (stride is None):
            raise ValueError("WTPSPLIT_BLOCK_SIZE and WTPSPLIT_STRIDE must be set together")
        if block_size is not None and stride is not None and stride > block_size:
            raise ValueError("WTPSPLIT_STRIDE cannot exceed WTPSPLIT_BLOCK_SIZE")
        return self

    @model_validator(mode="after")
    def compute_ocr_concurrency(self) -> "GlobalSettings":
        """Auto-compute OCR concurrency knobs from platform/GPU count.

        On Apple Silicon, vision-prefill requests can serialize on the GPU.
        Limit client-side concurrency to avoid extending queued requests
        toward their read timeout. Default both knobs to 1 there:

        - ``max_concurrent_regions`` (used by the remote/serve path)
        - ``concurrent_regions_per_file`` (used by the local-CLI path)

        Override with ``OCR_MAX_CONCURRENT_REGIONS`` /
        ``OCR_CONCURRENT_REGIONS_PER_FILE`` if you have a non-MLX backend
        target (e.g. running ``--ocr-url`` against a remote vLLM server).
        """
        import platform
        import sys

        is_apple_silicon = sys.platform == "darwin" and platform.machine() == "arm64"
        # Remote HTTP servers (--ocr-url) and cloud vision APIs do not run on
        # the local Apple Silicon GPU, so they must not be clamped to 1.
        from bibr.ocr.registry import CLOUD_VISION_OCR_BACKENDS

        is_remote_target = (
            "OCR_BASE_URL" in self.model_fields_set and bool(self.OCR_BASE_URL)
        ) or (
            self.ocr.backend in CLOUD_VISION_OCR_BACKENDS
            or self.ocr.backend in {"glm-http", "paddle-http", "serve-http"}
        )
        pin_local_mlx = is_apple_silicon and not is_remote_target

        # Snapshot which fields the USER provided before the auto-tune
        # assignments below add them to ``model_fields_set`` (pydantic v2
        # marks assigned fields as set). See ``OcrOptions.user_set_concurrency``.
        self.ocr._user_set_concurrency = frozenset(
            field
            for field in ("max_concurrent_regions", "concurrent_regions_per_file")
            if field in self.ocr.model_fields_set
        )

        if "max_concurrent_regions" not in self.ocr.model_fields_set:
            self.ocr.max_concurrent_regions = 1 if pin_local_mlx else 64 * self.ocr.local_gpus
        if pin_local_mlx and "concurrent_regions_per_file" not in self.ocr.model_fields_set:
            self.ocr.concurrent_regions_per_file = 1
        return self

    @model_validator(mode="after")
    def adjust_ollama_rate_limit(self) -> "GlobalSettings":
        """Auto-lower LLM rate limit for Ollama if not explicitly set."""
        import logging

        logger = logging.getLogger("bibr.config")
        if self.llm.provider == "ollama" and "rate_limit_rpm" not in self.llm.model_fields_set:
            self.llm.rate_limit_rpm = 10
            logger.info("Ollama LLM provider detected — auto-lowering llm.rate_limit_rpm to 10")
        return self

    @model_validator(mode="after")
    def raise_self_hosted_llm_rate_limit(self) -> "GlobalSettings":
        """Raise the LLM rate limit for a self-hosted ``LLM_BASE_URL`` if not set explicitly.

        The 60 rpm default guards a cloud provider's quota. A server on this machine,
        the LAN or a tailnet (vLLM, SGLang, llama.cpp started by someone else) has no
        quota, and at 5-8 calls per paper the default only adds waits: the
        front-matter fan-out sends more calls than the limiter's three slots. Use
        the rate bibr already gives the local servers it starts itself, so the
        server's queue and ``LLM_MAX_CONCURRENCY`` are the real bound. Decided from
        the host name alone (:func:`bibr.utils.hosts.is_private_network_host`).
        """
        import logging
        from urllib.parse import urlsplit

        from bibr.local.http_runtime import MANAGED_LOCAL_LLM_RATE_LIMIT_RPM
        from bibr.utils.hosts import is_private_network_host

        if (
            self.llm.provider == "ollama"
            or not self.llm.base_url
            or "rate_limit_rpm" in self.llm.model_fields_set
        ):
            return self
        try:
            host = urlsplit(self.llm.base_url.strip()).hostname
        except ValueError:
            return self
        if host and is_private_network_host(host):
            self.llm.rate_limit_rpm = MANAGED_LOCAL_LLM_RATE_LIMIT_RPM
            logging.getLogger("bibr.config").info(
                "Self-hosted LLM_BASE_URL (%s) — raising llm.rate_limit_rpm to %d",
                host,
                MANAGED_LOCAL_LLM_RATE_LIMIT_RPM,
            )
        return self

    @model_validator(mode="after")
    def raise_enrich_concurrency_for_resolver(self) -> "GlobalSettings":
        """With the bibr-resolver enabled, most reference lookups resolve against the
        fast local resolver instead of CrossRef. But ``enrich_references`` gates every
        lookup — resolver included — on ``crossref.enrich_concurrency`` (default 3, sized
        for CrossRef politeness), needlessly serializing the resolver path. Raise it when
        the resolver is configured and the user hasn't set it explicitly; the CrossRef
        rate limiter independently paces the now-rare CrossRef fall-through, so politeness
        is unaffected."""
        import logging

        logger = logging.getLogger("bibr.config")
        if self.resolver.url and "enrich_concurrency" not in self.crossref.model_fields_set:
            self.crossref.enrich_concurrency = 16
            logger.info(
                "bibr-resolver enabled — raising crossref.enrich_concurrency 3->16 "
                "(CrossRef rate limiter still paces fall-through calls)"
            )
        return self

    @model_validator(mode="after")
    def set_redis_url(self) -> "GlobalSettings":
        """Set a default redis.url if not provided, using redis.password.

        The password also goes into JOBS_REDIS_URL and CROSSREF_CACHE_REDIS_URL
        when they name the same Redis server (another database on it, say); a
        separate server keeps whatever credentials its own URL carries.
        """
        import logging

        logger = logging.getLogger("bibr.config")

        if not self.redis.url:
            if self.redis.password:
                self.redis.url = f"redis://:{_url_quote(self.redis.password, safe='')}@redis:6379/0"
            # else: leave self.redis.url as None — cache/limiter callers
            #       must check before initializing.
        elif self.redis.password:
            try:
                self.redis.url = _with_redis_password(self.redis.url, self.redis.password)
            except (ValueError, AttributeError) as e:
                logger.warning(f"Failed to inject redis.password into redis.url: {e}")
        if self.redis.password and self.redis.url:
            for section, field in ((self.jobs, "redis_url"), (self.crossref, "cache_redis_url")):
                url = getattr(section, field)
                try:
                    if url and _same_redis_server(url, self.redis.url):
                        setattr(section, field, _with_redis_password(url, self.redis.password))
                except (ValueError, AttributeError) as e:
                    logger.warning(f"Failed to inject redis.password into {field}: {e}")
        return self


# Sections that never affect extraction output — connection plumbing, auth,
# and the cache's own keys. Everything else is included: over-invalidating
# the cache on an irrelevant knob costs one recompute; under-invalidating
# serves a stale result silently.
_FINGERPRINT_EXCLUDED_SECTIONS = frozenset(
    {"redis", "auth", "cors", "cache", "cb", "jobs", "metering", "mcp"}
)


# Excluded so credential rotation doesn't wipe the cache. Covers both nested
# fields (``api_key``/``password``) and top-level un-sectioned secrets whose
# names don't match a section (``GOOGLE_API_KEY``/``ANTHROPIC_API_KEY``).
def _is_secret_fingerprint_key(name: str) -> bool:
    return _is_secret_name(name)


def compute_behavior_fingerprint(settings: "GlobalSettings") -> str:
    """Short stable hash of every behavior-affecting setting.

    Folded into the serve response-cache namespace (see :func:`cache_namespace`)
    so changing e.g. ``LLM_MODEL`` or ``REF_PARSE_STRATEGY`` and restarting can
    never serve JSON produced under the old configuration.
    """
    import json

    def _scrub(value):
        if isinstance(value, dict):
            return {k: _scrub(v) for k, v in value.items() if not _is_secret_fingerprint_key(k)}
        return value

    dump = settings.model_dump(mode="json")
    scrubbed = {
        k: _scrub(v)
        for k, v in dump.items()
        if k not in _FINGERPRINT_EXCLUDED_SECTIONS and not _is_secret_fingerprint_key(k)
    }
    payload = json.dumps(scrubbed, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:8]


def cache_namespace(settings: "GlobalSettings") -> str:
    """Redis prefix for the serve response cache.

    Composes the code-hash ``cache.version`` (invalidates on deploys) with the
    behavior fingerprint (invalidates on config changes).
    """
    return f"bibr:{settings.cache.version}:{compute_behavior_fingerprint(settings)}"


def validate_production_settings(settings: "GlobalSettings") -> None:
    """Fail-fast hardening checks for production serve deployments.

    Called from ``bibr.serve.app.build_server()`` — deliberately NOT run at
    settings construction, so ``import bibr.config`` (and with it ``bibr
    --help`` / ``bibr setup``, the tools that would fix the config) still
    works on a production-flagged box with incomplete env.
    """
    if settings.ENVIRONMENT != "production":
        return
    if not settings.redis.password:
        raise ValueError("redis.password must be set in production environment")
    if not settings.auth.api_key:
        raise ValueError(
            "auth.api_key must be set in production environment "
            "(set AUTH_API_KEY) — refusing to start unauthenticated"
        )
    if len(settings.auth.api_key) < 32:
        raise ValueError("auth.api_key must be at least 32 characters in production")
    if "*" in settings.cors.origins:
        raise ValueError(
            "cors.origins must not contain '*' in production. "
            "Set CORS_ORIGINS to an explicit list of allowed origins."
        )


def _env_prefix_for_model(model_name: str) -> str:
    """Env-var prefix for a settings model by class name.

    ``GlobalSettings`` itself (top-level, un-clustered vars) has no prefix; each
    sub-model carries its own via ``model_config["env_prefix"]`` (e.g.
    ``CrossrefOptions`` -> ``CROSSREF_``). Derived from the model structure so it
    stays correct as sections are added.
    """
    if model_name == GlobalSettings.__name__:
        return ""
    for finfo in GlobalSettings.model_fields.values():
        ann = finfo.annotation
        if isinstance(ann, type) and getattr(ann, "__name__", None) == model_name:
            model_config = getattr(ann, "model_config", {})
            return cast(str, model_config.get("env_prefix", "") or "")
    return ""


def _env_prefix_for_attr(section_attr: str) -> str:
    """Env-var prefix for a ``GlobalSettings`` section attribute (e.g. ``llm`` -> ``LLM_``).

    Companion to :func:`_env_prefix_for_model` for error paths that only know
    the attribute name (a nested ``ValidationError`` loc starts with it).
    """
    for name, finfo in GlobalSettings.model_fields.items():
        if name != section_attr:
            continue
        ann = finfo.annotation
        if isinstance(ann, type):
            return cast(str, getattr(ann, "model_config", {}).get("env_prefix", "") or "")
    return ""


def _configuration_error(exc: ValidationError) -> ConfigurationError:
    """Translate a pydantic ``ValidationError`` into a ``ConfigurationError``.

    Maps each error ``loc`` back to the actual environment variable the user
    must fix (``('pipeline', 'memory_mode')``-style loc collapses to
    ``PIPELINE_MEMORY_MODE`` via the section's env prefix) and surfaces the
    offending value plus the allowed values pydantic already carries for
    ``Literal``/enum fields.
    """
    import re

    problems: list[str] = []
    for err in exc.errors():
        loc = err.get("loc") or ()
        if len(loc) >= 2 and isinstance(loc[0], str):
            # Nested section error from ``GlobalSettings`` (e.g.
            # ``('llm', 'rate_limit_rpm')``): resolve the section prefix live
            # so the message names the real env var (``LLM_RATE_LIMIT_RPM``).
            section_prefix = _env_prefix_for_attr(loc[0])
            field = str(loc[-1])
            env_var = f"{section_prefix}{field.upper()}" if section_prefix else field
        else:
            prefix = _env_prefix_for_model(exc.title)
            field = str(loc[-1]) if loc else exc.title
            if field == field.upper() and "_" in field:
                # The loc already holds the env spelling (alias values such
                # as ``OCR_SGLANG_GPUS`` surface verbatim) — using it as-is
                # avoids a doubled ``OCR_OCR_...`` prefix.
                env_var = field
            else:
                # Top-level fields are already the bare env-var name;
                # sub-model fields are prefix + FIELD_NAME.
                env_var = field if not prefix else f"{prefix}{field.upper()}"
        expected = (err.get("ctx") or {}).get("expected")
        if not loc:
            # A model-level validator reports ``loc == ()`` and ``input`` == the
            # whole merged source mapping — every env/dotenv value matching a
            # field on this model, API keys included. The settings models' own
            # redaction cannot help: what pydantic hands back is a plain dict.
            problems.append(f"{env_var} is invalid — {err.get('msg')}")
            continue
        value = "***" if _is_secret_name(field) else err.get("input")
        if expected:
            allowed = ", ".join(re.findall(r"'([^']*)'", expected)) or expected
            problems.append(f"{env_var}={value} is invalid — allowed values: {allowed}")
        else:
            problems.append(f"{env_var}={value} is invalid — {err.get('msg')}")

    if len(problems) == 1:
        message = f"{problems[0]}. Fix it in your .env or environment."
    else:
        body = "\n".join(f"  - {p}" for p in problems)
        message = f"Invalid configuration:\n{body}\nFix these in your .env or environment."
    return ConfigurationError(message, problems=problems)


def _env_names_for_attr(field_attr: str) -> list[str]:
    """Env-var spellings for a settings *attribute* name (e.g. ``chat_template_kwargs``).

    Used by the ``SettingsError`` path, which only names the attribute.
    Multiple sections can share an attribute (``model``); all spellings are
    returned so the message can name each one.
    """
    from bibr.config_introspect import iter_setting_docs

    names: list[str] = []
    for doc in iter_setting_docs():
        if doc.field_name == field_attr and doc.env_name not in names:
            names.append(doc.env_name)
    return names


def _settings_error(exc: SettingsError) -> ConfigurationError:
    """Translate a pydantic-settings ``SettingsError`` into a ``ConfigurationError``.

    Raised when a dotenv/env value cannot even be decoded (malformed JSON for
    a mapping field). Names the env var (via the settings registry), never
    echoing a secret field's value back — the raw decode error can carry the
    offending text.
    """
    import re

    match = re.search(r'field "([^"]+)"', str(exc))
    field = match.group(1) if match else "configuration"
    names = _env_names_for_attr(field)
    env_var = " / ".join(names) if names else field
    secret = _is_secret_name(field) or any(_is_secret_name(name) for name in names)
    detail = "could not be parsed" if secret else str(exc)
    message = f"Invalid value for {env_var} — {detail}. Fix it in your .env or environment."
    return ConfigurationError(message, problems=[f"Invalid value for {env_var}"])


@contextlib.contextmanager
def _overlaid_environ(overrides: Mapping[str, str]):
    """Temporarily layer *overrides* over ``os.environ`` (restored on exit)."""
    saved: dict[str, str | None] = {key: os.environ.get(key) for key in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def validate_env_overrides(overrides: Mapping[str, str]) -> "GlobalSettings":
    """Build a ``GlobalSettings`` with *overrides* layered over the environment.

    The single parser shared by ``PresetManager.apply_to_settings`` and
    ``bibr config set``: NoDecode/CSV/JSON parsing, Literal and constraint
    checks, field/model validators, alias handling and the auto-tune
    model_validators all run, because this constructs the real model. Process
    env and the ``.env`` chain underneath still apply; *overrides* win, the
    way process env beats dotenv. Errors surface as
    :class:`~bibr.exceptions.ConfigurationError` naming the setting(s) to
    fix, via :func:`_configuration_error`.
    """
    str_overrides: dict[str, str] = {}
    for key, value in overrides.items():
        if isinstance(value, str):
            str_overrides[key] = value
        else:
            # Preset files are JSON: a hand-edited non-string (number, bool,
            # list, dict) is serialized to its env spelling — JSON for
            # containers so the NoDecode/CSV splitters and dict fields parse
            # it the way the ``.env`` form would.
            try:
                str_overrides[key] = json.dumps(value)
            except (TypeError, ValueError):
                str_overrides[key] = str(value)
    with _overlaid_environ(str_overrides):
        try:
            return GlobalSettings()
        except ValidationError as exc:
            raise _configuration_error(exc) from exc
        except SettingsError as exc:
            raise _settings_error(exc) from exc


def baseline_problems() -> set[str]:
    """Problems the current environment already reports, with no overrides.

    The ownership check shared by ``PresetManager.apply`` and ``bibr config
    set``: a candidate is at fault only for problems absent from this set.
    Matching names is unreliable — a model-level validator reports
    ``OCR_OCROPTIONS`` for an ``OCR_BACKEND`` mistake, an alias value error
    surfaces under the canonical spelling, and preset keys may be lowercase
    — so callers compare whole problem lines instead.
    """
    try:
        validate_env_overrides({})
    except ConfigurationError as exc:
        return set(getattr(exc, "problems", None) or [str(exc)])
    return set()


def _hand_on_hub_offline(settings: GlobalSettings) -> None:
    """Put ``HF_HUB_OFFLINE`` from a settings file where the Hub library and child processes look.

    The library reads the environment once, when it is imported, and the servers bibr
    starts inherit it.
    """
    if not settings.HF_HUB_OFFLINE:
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None:
        setattr(constants, "HF_HUB_OFFLINE", True)  # noqa: B010 — a module, typed as one


class _SettingsProxy:
    """Lazy, identity-stable stand-in for the global settings singleton.

    Constructs the real :class:`GlobalSettings` on first *attribute access*
    rather than at import, so a single bad ``.env`` value no longer makes
    ``import bibr.config`` — and with it ``bibr --help`` / ``bibr doctor`` /
    ``bibr setup``, the very tools that would fix the config — die with a raw
    pydantic traceback. On validation failure it raises
    :class:`~bibr.exceptions.ConfigurationError` naming the env var(s) to fix.

    Forwards ``__getattr__`` *and* ``__setattr__`` to the underlying instance so
    identity-preserving mutation keeps working unchanged:
    ``setup_wizard._reload_settings_in_place`` copies every section back onto
    this same object, and ``Settings.llm.local_model = ...`` mutates the nested
    model in place. The proxy keeps a stable identity forever, so the ~85
    modules that did ``from bibr.config import Settings`` at import time all
    share the one object those mutations target.

    A failed construction is not cached: the next access re-attempts, so
    ``doctor`` / ``setup`` can retry after the user fixes ``.env``.
    """

    __slots__ = ("_instance",)

    def __init__(self) -> None:
        object.__setattr__(self, "_instance", None)

    def _get(self) -> "GlobalSettings":
        inst = cast(GlobalSettings | None, object.__getattribute__(self, "_instance"))
        if inst is None:
            try:
                inst = GlobalSettings()
            except ValidationError as exc:
                raise _configuration_error(exc) from exc
            except SettingsError as exc:
                raise _settings_error(exc) from exc
            _hand_on_hub_offline(inst)
            object.__setattr__(self, "_instance", inst)
        return inst

    def __getattr__(self, name: str):
        return getattr(self._get(), name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self._get(), name, value)

    def __repr__(self) -> str:
        inst = object.__getattribute__(self, "_instance")
        if inst is None:
            return "<bibr Settings (not yet loaded)>"
        return repr(inst)


# Lazy singleton used throughout the application. Attribute access constructs
# and validates the real settings on first use — see ``_SettingsProxy``.
# The proxy forwards attribute reads and writes to GlobalSettings. Expose that
# interface at this boundary so every consumer gets typed sections and fields.
Settings = cast(GlobalSettings, _SettingsProxy())


def snapshot_settings(settings: GlobalSettings | None = None) -> GlobalSettings:
    """Return an isolated, concrete settings snapshot for one runtime owner.

    ``Settings`` intentionally remains a mutable process-global proxy for CLI
    and setup boundaries.  Pipelines cross that boundary once, at
    construction, and retain this deep copy so later global mutations cannot
    change a running pipeline or leak between pipeline instances.
    """
    source = settings if settings is not None else Settings
    return source.model_copy(deep=True)
