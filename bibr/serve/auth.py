"""Bearer-token auth dependency for the bibr HTTP API.

When ``Settings.auth.api_key`` is unset, the dependency is a no-op: the
endpoint is reachable without credentials. When set, the dependency
requires ``Authorization: Bearer <token>`` and rejects anything else
with HTTP 401. A keyless server is refused to browsers on other sites by
:func:`check_keyless_request`.
"""

from __future__ import annotations

import hmac
import ipaddress
import logging
from collections.abc import Mapping
from urllib.parse import urlsplit

from fastapi import Header, HTTPException, status

from bibr.config import Settings

logger = logging.getLogger(__name__)

# A bearer key shorter than this is trivially brute-forceable.
_MIN_API_KEY_LEN = 32

# Paths reachable without credentials: liveness/readiness probes carry none.
PUBLIC_PATHS = frozenset({"/health", "/ready"})

# The only host names a server without AUTH_API_KEY binds and answers to, in
# ``Host`` headers and in browser ``Origin``s. The MCP transport's DNS-rebinding
# check admits the same names (``bibr.serve.mcp.mount_mcp``).
KEYLESS_HOSTS = ("127.0.0.1", "localhost", "[::1]")
_KEYLESS_HOSTNAMES = frozenset(name.strip("[]") for name in KEYLESS_HOSTS)


def _is_keyless_bind(host: str) -> bool:
    try:
        return ipaddress.ip_address(host) in (
            ipaddress.ip_address("127.0.0.1"),
            ipaddress.ip_address("::1"),
        )
    except ValueError:
        return host == "localhost"


def validate_bind_auth(host: str, api_key: str | None) -> None:
    """Refuse a network-visible bind unless bearer authentication is enabled.

    Without a key only ``127.0.0.1``, ``::1`` and ``localhost`` are allowed,
    the names :func:`check_keyless_request` answers to.
    """
    normalized = host.strip().strip("[]").lower()
    is_loopback = normalized == "localhost"
    if not is_loopback:
        try:
            is_loopback = ipaddress.ip_address(normalized).is_loopback
        except ValueError:
            is_loopback = False
    if not api_key and not _is_keyless_bind(normalized):
        raise ValueError(
            f"Refusing to bind unauthenticated bibr server to {host!r}. "
            "Set AUTH_API_KEY or bind to 127.0.0.1/::1."
        )
    if api_key is not None and len(api_key) < _MIN_API_KEY_LEN:
        # Hard-fail on a network-visible bind; on loopback a short key is
        # lower-risk (local processes only) but still warned so it isn't carried
        # into a later non-loopback deployment unnoticed (audit L4).
        if not is_loopback:
            raise ValueError(
                f"AUTH_API_KEY must be at least {_MIN_API_KEY_LEN} characters "
                "for a network-visible bind"
            )
        logger.warning(
            "AUTH_API_KEY is shorter than %d characters; use a strong key even on loopback binds.",
            _MIN_API_KEY_LEN,
        )


def check_bearer(authorization: str | None) -> str | None:
    """Validate a bearer token; return the 401 detail string, or None if OK.

    Shared by the route dependency and the app-wide middleware so the two
    can't drift.
    """
    expected = Settings.auth.api_key
    if not expected:
        return None  # auth disabled (None or empty string)

    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        return "Missing bearer token"

    # Compare bytes: ``compare_digest`` refuses str operands with non-ASCII
    # characters (TypeError), so a stray high byte in the header would
    # otherwise surface as a 500 instead of a 401. Starlette decodes header
    # bytes as latin-1, so encoding back to latin-1 recovers the bytes the
    # client sent; a client sends a non-ASCII key either as UTF-8 (curl, Go)
    # or as latin-1 (browsers, Python's http.client), so both forms of the
    # key are accepted. Both comparisons always run. ``surrogatepass`` keeps
    # a lone surrogate from raising on either side.
    try:
        presented = token.encode("latin-1")
    except UnicodeEncodeError:
        # Not a decoded header (an in-process caller): compare its UTF-8 form.
        presented = token.encode("utf-8", "surrogatepass")
    expected_utf8 = expected.encode("utf-8", "surrogatepass")
    try:
        expected_latin1 = expected.encode("latin-1")
    except UnicodeEncodeError:
        expected_latin1 = expected_utf8
    matches_utf8 = hmac.compare_digest(presented, expected_utf8)
    matches_latin1 = hmac.compare_digest(presented, expected_latin1)
    if not (matches_utf8 or matches_latin1):
        return "Invalid bearer token"

    return None


_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def _keyless_host(value: str, *, origin: bool = False) -> bool:
    """Whether a ``Host`` header (``host[:port]``) or an http(s) ``Origin``
    names one of :data:`KEYLESS_HOSTS`."""
    if not value or any(ch in value for ch in ("@", "?", "#")) or any(ch.isspace() for ch in value):
        return False
    if not origin and "/" in value:
        return False
    try:
        parts = urlsplit(value if origin else f"//{value}")
        host = parts.hostname
    except ValueError:
        return False
    if parts.username is not None or parts.password is not None:
        return False
    if parts.path or parts.query or parts.fragment:
        return False
    if origin and parts.scheme not in ("http", "https"):
        return False
    return host in _KEYLESS_HOSTNAMES


def check_keyless_request(method: str, headers: Mapping[str, str]) -> tuple[int, str] | None:
    """Refuse a browser on another site; return ``(status, detail)`` or None if OK.

    Without ``AUTH_API_KEY`` the server may bind only loopback, and loopback is
    then the whole boundary, which a page open in the operator's browser can
    cross: a cross-site form POST needs no CORS preflight, and a DNS-rebinding
    page reaches 127.0.0.1 under a host name of its own and reads the answers.
    So a keyless server answers only a ``Host`` in :data:`KEYLESS_HOSTS`, and
    takes a state-changing request only from an ``Origin`` on those hosts (or
    one listed in ``CORS_ORIGINS``; ``*`` admits no origin here) or, without an
    ``Origin``, when ``Sec-Fetch-Site`` does not say ``cross-site``.

    ``bibr batch``, MCP clients and curl send a loopback Host and no Origin; the
    operator's own browser on ``http://127.0.0.1:<port>/docs`` sends a loopback
    Origin. With ``AUTH_API_KEY`` set the bearer token is the boundary (a
    browser never attaches it cross-site by itself) and nothing here applies,
    so a proxy or tunnel in front of the server needs the key.
    """
    if Settings.auth.api_key:
        return None
    host = headers.get("host")
    if host is not None and not _keyless_host(host):
        return (
            status.HTTP_421_MISDIRECTED_REQUEST,
            "Host not allowed: without AUTH_API_KEY bibr serve answers only loopback names",
        )
    if method.upper() in _SAFE_METHODS:
        return None
    cross_site = "Cross-site request refused: bibr serve has no AUTH_API_KEY"
    origin = headers.get("origin")
    if origin is not None:
        if origin in Settings.cors.origins or _keyless_host(origin, origin=True):
            return None
        return status.HTTP_403_FORBIDDEN, cross_site
    if (headers.get("sec-fetch-site") or "").lower() == "cross-site":
        return status.HTTP_403_FORBIDDEN, cross_site
    return None


async def require_api_key(authorization: str | None = Header(default=None)) -> None:
    detail = check_bearer(authorization)
    if detail is not None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=detail,
            headers={"WWW-Authenticate": "Bearer"},
        )
