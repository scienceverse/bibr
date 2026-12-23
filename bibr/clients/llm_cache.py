"""Content-addressed disk cache for structured LLM responses.

Requests share an entry across runs when their provider, call settings,
schema, system prompt and ordered messages agree. Only the digest is used
as a filename. Entries contain the response and its provenance.

That property would make this a safe *prefill* target, but no offline path
writes here today: the Anthropic Message Batches layer
(``bibr/clients/batch.py``) has no CLI or pipeline caller and never touches
this cache, and a batch request does not carry the full request identity
(``max_tokens``, reasoning effort, mode, schema), so a hand-written prefill
would miss every live key. A key that misses simply falls through to a live
call, so a prefill that is stale, partial, or absent costs correctness
nothing.

Storage is one JSON file per key, fanned out by the first two hex characters to
keep directory sizes sane. Entries hold the metadata of papers that may be
unpublished, so directories bibr creates are private to the user (0700) and
every entry is 0600. Writes are atomic (tmp + ``os.replace``) and every failure
degrades to "uncached" rather than raising — same contract as the OCR disk
cache.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import uuid
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from bibr.config import GlobalSettings, LlmOptions

logger = logging.getLogger(__name__)

# Bump when the stored payload shape changes. Entries carrying a different
# version are ignored (and rewritten on the next put) rather than migrated.
_CACHE_FORMAT_VERSION = 1

# Version the lookup separately. A v1 key discarded roles, message boundaries
# and native blocks, so even a well-formed entry under it cannot be trusted.
_KEY_VERSION = 2

# Owner-only (see the module docstring); the umask can only narrow these.
_DIR_MODE = 0o700
_FILE_MODE = 0o600

# 32 hex chars of SHA-256. Collision risk is negligible at any corpus size bibr
# will see, and short keys keep the batch custom_id well inside Anthropic's
# 64-character limit.
_KEY_CHARS = 32


# A fan-out may use a shared boundary while a standalone call derives
# its own. Only the outer bibr fence can vary without changing the request.
_FENCE_MARKER_RE = re.compile(r"^--- ([0-9a-f]{32}) [A-Z][A-Z ]*---$", re.MULTILINE)
_BOUNDARY_PLACEHOLDER = "<bibr:boundary>"


def canonical_user_text(text: str) -> str:
    """Normalise the outer boundary, retaining marker-like lines inside the paper."""
    # A literal placeholder must never stand in for a generated token.
    if _BOUNDARY_PLACEHOLDER in text:
        raise ValueError("Ambiguous prompt boundary")
    markers = _FENCE_MARKER_RE.finditer(text)
    first = next(markers, None)
    if first is None or not any(marker[1] == first[1] for marker in markers):
        return text
    return _FENCE_MARKER_RE.sub(
        lambda m: m[0].replace(first[1], _BOUNDARY_PLACEHOLDER),
        text,
    )


def _message_identity(message: dict) -> dict:
    """Normalise document parts made by bibr, leaving provider blocks intact."""
    content = message.get("content")
    if not isinstance(content, list):
        return message
    parts = []
    for part in content:
        if (
            isinstance(part, dict)
            and "cache" in part
            and part.get("nuextract_role") == "document"
            and isinstance(part.get("text"), str)
            and part["text"].startswith("\n--- ")
        ):
            part = {**part, "text": canonical_user_text(part["text"])}
        parts.append(part)
    return {**message, "content": parts}


def _require_json(value: object) -> None:
    """Reject silent JSON coercions such as tuple to list or 1 to "1" as a key."""
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError("Cache identity requires string keys")
            _require_json(item)
    elif type(value) is list:
        for item in value:
            _require_json(item)
    elif value is not None and type(value) not in (str, bool, int, float):
        raise TypeError("Cache identity requires JSON values")


def endpoint_identity(url: str | None) -> str:
    """``scheme://host[:port]/path`` of an endpoint URL, without credentials.

    User-info and the query string can carry secrets and do not say which
    server answers; a rotated key must not empty the cache.
    """
    if not url or not url.strip():
        return ""
    parts = urlsplit(url.strip())
    host = parts.netloc.rpartition("@")[2].lower()
    return f"{parts.scheme.lower()}://{host}{parts.path.rstrip('/')}"


def provider_identity(llm: LlmOptions, params: dict) -> str:
    """Identify the server, weights and resolved provider options without credentials."""
    provider = llm.provider.strip().lower()
    identity = {
        "provider": provider,
        "endpoint": endpoint_identity(
            llm.ollama_base_url if provider == "ollama" else llm.base_url
        ),
        "instructor_mode": llm.instructor_mode,
        "temperature": llm.temperature,
        "revision": llm.model_revision,
        "template_sha256": llm.jinja_sha256,
        "params": params,
        "chat_template": llm.chat_template_kwargs,
    }
    if llm.model == llm.llmster_model_id:
        # Managed llmster can load different weights under one alias and URL.
        identity["weights"] = llm.llmster_model
    _require_json(identity)
    return json.dumps(identity, sort_keys=True, allow_nan=False, ensure_ascii=False)


def request_key(
    *,
    model: str,
    schema_name: str,
    system: str,
    messages: list[dict] | None = None,
    user_text: str | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    mode: str | None = None,
    schema_json: str | None = None,
    chat_template_json: str | None = None,
    call_json: str | None = None,
) -> str:
    """Stable identity for one structured request.

    Supply the original messages before any backend-specific projection.
    The single-text form is retained for callers with a flat bibr prompt.
    The client treats encoding errors as cache misses and skips the write.
    """
    if messages is None:
        if user_text is None:
            raise ValueError("A prompt is required")
        messages = [{"role": "user", "content": canonical_user_text(user_text)}]
    elif user_text is not None:
        raise ValueError("Supply messages or user_text, never both")
    if type(messages) is not list or any(type(m) is not dict for m in messages):
        raise TypeError("Expected a list of message objects")
    _require_json(messages)
    fields = {
        "version": _KEY_VERSION,
        "model": model,
        "schema_name": schema_name,
        "system": system,
        "messages": [_message_identity(message) for message in messages],
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
        "mode": mode,
        "schema": schema_json,
        "chat_template": chat_template_json,
        "call": call_json,
    }
    encoded = json.dumps(fields, sort_keys=True, allow_nan=False, ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:_KEY_CHARS]


def _effective_settings(settings: GlobalSettings | None) -> GlobalSettings:
    if settings is not None:
        return settings
    from bibr.config import snapshot_settings

    return snapshot_settings()


def cache_dir(settings: GlobalSettings | None = None) -> Path:
    """Resolve the cache directory: ``CACHE_LLM_DIR`` else ``$XDG_CACHE_HOME``/~."""
    configured = _effective_settings(settings).cache.llm_dir
    if configured:
        return Path(configured).expanduser()
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base) if base else Path.home() / ".cache"
    return root / "bibr" / "llm"


def is_enabled(settings: GlobalSettings | None = None) -> bool:
    """Whether the LLM response cache is turned on (``CACHE_LLM``)."""
    return _effective_settings(settings).cache.llm


class LlmResponseCache:
    """Read/write access to one cache root. Never raises on I/O failure."""

    def __init__(self, root: Path | str | None = None, *, settings: GlobalSettings | None = None):
        self.root = Path(root).expanduser() if root is not None else cache_dir(settings)

    def path_for(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        """Return the cached response body, or ``None`` on any miss."""
        path = self.path_for(key)
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as e:
            logger.debug("LLM cache read failed for %s (%s); treating as a miss", key, e)
            return None
        if not isinstance(entry, dict) or entry.get("version") != _CACHE_FORMAT_VERSION:
            return None
        body = entry.get("response")
        return body if isinstance(body, dict) else None

    def put(
        self,
        key: str,
        response: dict,
        *,
        model: str,
        schema_name: str,
        label: str | None = None,
        source: str = "live",
    ) -> bool:
        """Store one response. Returns whether it was written.

        ``source`` records where the answer came from (``"live"`` or
        ``"batch"``) purely as provenance for anyone inspecting the cache.
        """
        path = self.path_for(key)
        payload = {
            "version": _CACHE_FORMAT_VERSION,
            "model": model,
            "schema": schema_name,
            "label": label,
            "source": source,
            "response": response,
        }
        tmp = None
        try:
            # ``mode`` applies to the directory named, not to missing parents
            # (~/.cache), so the root and the fan-out level are made apart.
            self.root.mkdir(mode=_DIR_MODE, parents=True, exist_ok=True)
            path.parent.mkdir(mode=_DIR_MODE, exist_ok=True)
            data = json.dumps(payload)
            tmp = path.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, _FILE_MODE)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(data)
            os.replace(tmp, path)
            return True
        except (OSError, TypeError, ValueError) as e:
            logger.info("LLM cache write failed (%s); continuing uncached", e)
            if tmp is not None:
                Path(tmp).unlink(missing_ok=True)
            return False
