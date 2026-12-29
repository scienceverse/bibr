#!/usr/bin/env python3
"""Stage ``spaces/huggingface/`` with a pinned ``bibr[demo]`` requirement and upload to HF Spaces."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

_DEFAULT_SPACE_REPO = "thesanogoeffect/bibr"
_PYPI_JSON_URL = "https://pypi.org/pypi/bibr/json"
_STABLE_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
# The first release whose demo reads the settings app.py protects the public
# Space with (DEMO_PUBLIC_NOTICE, DEMO_MAX_PAGES, DEMO_QUEUE_MAX_SIZE) and
# supports create_local_demo(..., defer_warmup=True) plus DEMO_WARMUP. Older
# releases lack defer_warmup and fail on import/startup or ignore the caps.
_MIN_STABLE_VERSION = (0, 10, 0)
_SPACE_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_UNSAFE_SPEC_CHARS = ('"', "\n", "\r", "$", "`")


class _HttpsOnlyRedirect(HTTPRedirectHandler):
    """Follow a redirect only to another ``https://`` URL."""

    def redirect_request(self, request, file_pointer, code, message, headers, new_url):
        if urlsplit(new_url).scheme != "https":
            return None
        return super().redirect_request(request, file_pointer, code, message, headers, new_url)


def _fetch_https_json(url: str, *, timeout: float = 15.0) -> dict:
    """Fetch JSON from an ``https://`` URL; any other scheme is refused before a request."""
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError(f"Expected https:// URL, got {url!r}")
    # The scheme is checked above and on every redirect.
    request = Request(url, headers={"Accept": "application/json"})  # noqa: S310
    with build_opener(_HttpsOnlyRedirect).open(request, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"GET {url} returned HTTP {resp.status}")
        return json.loads(resp.read().decode("utf-8"))


def latest_stable_pypi_version(url: str = _PYPI_JSON_URL, *, timeout: float = 15.0) -> str:
    """Return the latest stable ``X.Y.Z`` release of ``bibr`` currently published on PyPI."""
    payload = _fetch_https_json(url, timeout=timeout)

    info_version = str((payload.get("info") or {}).get("version") or "").strip()
    if _STABLE_VERSION_RE.fullmatch(info_version):
        return info_version

    releases = payload.get("releases") or {}
    stable = [
        tuple(int(part) for part in ver.split("."))
        for ver, files in releases.items()
        if _STABLE_VERSION_RE.fullmatch(ver) and files
    ]
    if not stable:
        raise RuntimeError(f"No stable X.Y.Z release found in PyPI metadata from {url}")
    return ".".join(str(part) for part in max(stable))


class ReleaseTooOldError(RuntimeError):
    """The newest stable bibr on PyPI predates the demo settings the Space relies on."""


def _check_explicit_spec_version(spec: str) -> None:
    """Reject explicit requirement specifiers that permit releases older than :data:`_MIN_STABLE_VERSION`."""
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.version import InvalidVersion, Version

    needed = ".".join(str(part) for part in _MIN_STABLE_VERSION)
    min_ver = Version(needed)
    try:
        req = Requirement(spec)
    except InvalidRequirement as exc:
        raise ValueError(f"Invalid bibr requirement specifier: {spec!r}") from exc
    if req.name.lower() != "bibr":
        raise ValueError(f"Expected a bibr requirement specifier, got {spec!r}")
    if req.url:
        return
    if not req.specifier:
        raise ReleaseTooOldError(
            f"Explicit specifier {spec!r} has no version bound; "
            f"the Space scaffold needs {needed} or newer (defer_warmup and public-demo controls)"
        )

    probes = (
        Version("0.0.1"),
        Version("0.9.0"),
        Version("0.9.6"),
        Version("0.9.99"),
        Version(f"{needed}.dev0"),
        Version(f"{needed}a1"),
        Version(f"{needed}rc1"),
    )
    if any(req.specifier.contains(probe, prereleases=True) for probe in probes):
        raise ReleaseTooOldError(
            f"Explicit specifier {spec!r} permits releases older than {needed}; "
            f"the Space scaffold needs {needed} or newer (defer_warmup and public-demo controls)"
        )

    for clause in req.specifier:
        if clause.operator not in ("==", "===", "~=", "<", "<="):
            continue
        raw_ver = clause.version
        if raw_ver.endswith(".*"):
            raw_ver = raw_ver[:-2]
        try:
            ver = Version(raw_ver)
        except InvalidVersion:
            raise ReleaseTooOldError(
                f"Explicit specifier {spec!r} uses non-PEP-440 version {clause.version!r}; "
                f"the Space scaffold needs {needed} or newer (defer_warmup and public-demo controls)"
            ) from None
        too_old = ver <= min_ver if clause.operator == "<" else ver < min_ver
        if too_old:
            raise ReleaseTooOldError(
                f"Explicit specifier {spec!r} targets bibr {clause.version}; "
                f"the Space scaffold needs {needed} or newer (defer_warmup and public-demo controls)"
            )


def resolve_bibr_spec(raw_spec: str | None) -> str:
    """Validate an explicit specifier or resolve ``bibr[demo]==<latest stable PyPI>``.

    Raises :class:`ReleaseTooOldError` when the resolved or explicitly pinned
    release is older than the Space scaffold needs.
    """
    spec = (raw_spec or "").strip()
    if any(ch in spec for ch in _UNSAFE_SPEC_CHARS):
        raise ValueError(f"Refusing unsafe bibr requirement specifier: {spec!r}")
    if not spec:
        version = latest_stable_pypi_version()
        if tuple(int(part) for part in version.split(".")) < _MIN_STABLE_VERSION:
            needed = ".".join(str(part) for part in _MIN_STABLE_VERSION)
            raise ReleaseTooOldError(
                f"bibr {version} is the newest stable release on PyPI; the Space needs "
                f"{needed} or newer for its public-demo settings"
            )
        return f"bibr[demo]=={version}"
    _check_explicit_spec_version(spec)
    return spec


def stage_space(source_dir: Path, stage_dir: Path, *, bibr_spec: str) -> Path:
    """Copy *source_dir* into *stage_dir* and stamp ``requirements.txt`` with *bibr_spec*.

    The bytecode caches a local test run leaves in the scaffold stay behind.
    """
    shutil.copytree(source_dir, stage_dir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    reqs = stage_dir / "requirements.txt"
    text = reqs.read_text(encoding="utf-8")
    updated, count = re.subn(
        r"^bibr\[demo\].*$",
        bibr_spec,
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise RuntimeError(f"Expected exactly one bibr[demo] line in {reqs}")
    reqs.write_text(updated, encoding="utf-8")
    return stage_dir


def sync_space(
    *,
    source_dir: Path,
    space_repo: str,
    bibr_spec: str,
    token: str,
    dry_run: bool = False,
) -> None:
    """Stage *source_dir* and upload it to Hugging Face Spaces."""
    if not _SPACE_REPO_RE.fullmatch(space_repo):
        raise ValueError(f"Invalid Hugging Face Space repo: {space_repo!r}")
    if not dry_run and not token:
        raise ValueError("HF_TOKEN / HF_SPACE_TOKEN is required unless --dry-run is passed")

    with tempfile.TemporaryDirectory(prefix="bibr-hf-space-") as tmp:
        staged = stage_space(source_dir, Path(tmp) / "space", bibr_spec=bibr_spec)
        if dry_run:
            print(f"[dry-run] Would upload {staged} -> {space_repo} ({bibr_spec})")
            return

        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.upload_folder(
            folder_path=str(staged),
            repo_id=space_repo,
            repo_type="space",
            commit_message=f"Sync bibr Space ({bibr_spec})",
            delete_patterns="*",
        )
        print(f"Uploaded Space {space_repo} with requirements={bibr_spec}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("spaces/huggingface"),
        help="Path to the Space scaffold directory (default: spaces/huggingface)",
    )
    parser.add_argument(
        "--space-repo",
        default=_DEFAULT_SPACE_REPO,
        help=f"Target Hugging Face Space repo (default: {_DEFAULT_SPACE_REPO})",
    )
    parser.add_argument(
        "--bibr-spec",
        default="",
        help="Requirement line for requirements.txt (default: latest stable bibr[demo] on PyPI)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Stage and validate locally without contacting Hugging Face",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        spec = resolve_bibr_spec(args.bibr_spec)
    except ReleaseTooOldError as exc:
        if (args.bibr_spec or "").strip():
            print(f"::error::{exc}", file=sys.stderr)
            return 1
        # Nothing to publish yet: the release workflow syncs the Space once it exists.
        print(
            f"::notice::Skipping the Space sync: {exc}. Pass --bibr-spec to publish another build."
        )
        return 0
    space_repo = (args.space_repo or _DEFAULT_SPACE_REPO).strip()
    token = os.environ.get("HF_TOKEN") or os.environ.get("HF_SPACE_TOKEN") or ""
    sync_space(
        source_dir=args.source_dir,
        space_repo=space_repo,
        bibr_spec=spec,
        token=token,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
