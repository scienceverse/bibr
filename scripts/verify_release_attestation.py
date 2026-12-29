#!/usr/bin/env python3
"""Pre-publish release attestation gate for ``bibr``.

Verifies a content-addressed (and optionally HMAC-SHA256 signed)
``bibr-validation`` release lockfile / release-check attestation before
publishing wheels or containers:

1. Cryptographic integrity (canonical JSON ``manifest_sha256`` and optional
   HMAC-SHA256 signature verification).
2. Target ``bibr`` identity: 40-char commit SHA matching ``--expected-commit``
   (or live ``HEAD``), clean git state, source/wheel digest alignment,
   ``_CACHE_FORMAT_VERSION``, ``TSR_NORMALIZER_VERSION``, and ``pyproject.toml``
   version.
3. Evaluator & metric pins: ``eval_code_sha256`` matching live ``evaluation/``,
   ``METRICS_VERSION``, ``JATS_METRICS_VERSION``, ``TABLE_METRICS_VERSION``, and
   ``validation_wrapper_sha256``.
4. Producer-published Schema v13 bundle digest matching live
   ``docs/schema/bibr-export-v13{,-reader,-core}.schema.json``.
5. Gold governance, anti-leakage status (``clean`` / ``0`` cross-tier overlaps),
   engine commit pins (``pytacheck``, ``metacheck``), and XL repetitions (``>= 3``).
6. Passing ``release_check`` / ``reader_check`` semantic correctness attestation
   (zero text/table p-value comparator flips, zero lost furniture URLs, zero
   dropped ``url.where`` tags).
7. Dual-ISA (``avx2`` and ``avx512``) determinism canary metadata passing within
   tolerance.
8. Offline model contract verification
   (``scripts/check_model_contracts.py --verify-manifests --offline``).

Uses the Python standard library only so it can execute in minimal CI runners.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import re
import subprocess
import sys
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

SUPPORTED_SCHEMA_VERSION = 1
SUPPORTED_KINDS = frozenset({"bibr_release_lockfile", "bibr_release_attestation"})
REQUIRED_CANARY_ISAS = frozenset({"avx2", "avx512"})
DEFAULT_XL_MIN_REPS = 3
GOLD_PROVENANCE_TIERS = frozenset(
    {
        "human_adjudicated",
        "llm_adjudicated_spotchecked",
        "rule_resolved",
        "legacy_llm_unverified",
    }
)
SCHEMA_V13_FILES: tuple[str, ...] = (
    "docs/schema/bibr-export-v13.schema.json",
    "docs/schema/bibr-export-v13-reader.schema.json",
    "docs/schema/bibr-export-v13-core.schema.json",
)
REQUIRED_READER_SEMANTIC_KEYS: tuple[str, ...] = (
    "text_p_comparator_flips",
    "table_p_comparator_flips",
    "furniture_urls_lost",
    "url_where_dropped",
)
OPTIONAL_ZERO_READER_KEYS: tuple[str, ...] = (
    "all_lost_papers",
    "unreadable_exports",
    "error_regressions",
)

_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PASSING_STATUSES = frozenset({"pass", "passed", "ok", "ship", "approved"})
_FAILING_STATUSES = frozenset({"fail", "failed", "error", "stop", "block", "blocked", "regression"})


def canonical_json_bytes(payload: Any) -> bytes:
    """Canonical JSON byte representation matching ``bibr-validation`` lockfile signing."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sign_attestation(
    payload: Mapping[str, Any], *, signing_key: str | bytes | None = None
) -> dict[str, Any]:
    """Attach canonical ``manifest_sha256`` and optional HMAC-SHA256 signature."""
    body = {k: v for k, v in payload.items() if k != "integrity"}
    raw = canonical_json_bytes(body)
    digest = sha256_bytes(raw)
    if signing_key is not None:
        key_bytes = (
            signing_key.encode("utf-8") if isinstance(signing_key, str) else bytes(signing_key)
        )
        sig: str | None = hmac.new(key_bytes, raw, hashlib.sha256).hexdigest()
        alg = "hmac-sha256"
    else:
        sig = None
        alg = "sha256-content-hash"
    return {
        **body,
        "integrity": {
            "manifest_sha256": digest,
            "signature_alg": alg,
            "signature": sig,
        },
    }


def _git_head(repo: Path) -> str | None:
    try:
        proc = subprocess.run(  # noqa: S603 - fixed read-only git command without shell
            ["git", "--no-optional-locks", "-C", str(repo), "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    out = proc.stdout.strip()
    return out if proc.returncode == 0 and _COMMIT_RE.fullmatch(out) else None


def _git_tree(repo: Path) -> str | None:
    try:
        proc = subprocess.run(  # noqa: S603 - fixed read-only git command without shell
            ["git", "--no-optional-locks", "-C", str(repo), "rev-parse", "HEAD^{tree}"],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    out = proc.stdout.strip()
    return out if proc.returncode == 0 and _COMMIT_RE.fullmatch(out) else None


def _parse_int_const(path: Path, name: str) -> int | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    match = re.search(rf"^{re.escape(name)}\s*(?::[^=]+)?=\s*(\d+)\b", text, re.MULTILINE)
    return int(match.group(1)) if match else None


def _parse_str_const(path: Path, name: str) -> str | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    match = re.search(
        rf'^{re.escape(name)}\s*(?::[^=]+)?=\s*["\']([^"\']+)["\']',
        text,
        re.MULTILINE,
    )
    return match.group(1) if match else None


def _parse_pyproject_version(repo_root: Path) -> str | None:
    path = Path(repo_root) / "pyproject.toml"
    if not path.is_file():
        return None
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        version = (data.get("project") or {}).get("version")
        return str(version) if version else None
    except (OSError, ValueError):
        return None


def compute_eval_code_sha256(bibr_root: Path) -> str | None:
    """Exact match for ``evaluation/evaluate.py:eval_code_sha256``."""
    eval_dir = Path(bibr_root) / "evaluation"
    if not eval_dir.is_dir():
        return None
    paths = sorted(eval_dir.glob("*.py"))
    if not paths:
        return None
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def compute_source_tree_sha256(bibr_root: Path, subdir: str = "bibr") -> str | None:
    """Deterministic SHA-256 over all ``.py`` files under ``bibr_root/subdir``."""
    base = Path(bibr_root) / subdir
    if not base.is_dir():
        return None
    files = sorted(p for p in base.rglob("*.py") if p.is_file() and "__pycache__" not in p.parts)
    if not files:
        return None
    digest = hashlib.sha256()
    for path in files:
        rel = path.relative_to(bibr_root).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def compute_schema_v13_digests(bibr_root: Path) -> dict[str, Any]:
    """Compute per-file and bundle SHA-256 over ``docs/schema/bibr-export-v13*.schema.json``."""
    root = Path(bibr_root)
    files: dict[str, str] = {}
    for rel in SCHEMA_V13_FILES:
        path = root / rel
        if path.is_file():
            files[rel] = sha256_file(path)
    bundle_sha = (
        sha256_bytes(canonical_json_bytes(files)) if len(files) == len(SCHEMA_V13_FILES) else None
    )
    return {
        "version": "13.0",
        "files": files,
        "bundle_sha256": bundle_sha,
    }


def read_live_repo_pins(bibr_root: Path) -> dict[str, Any]:
    """Inspect live ``bibr`` version constants and content digests from *bibr_root*."""
    root = Path(bibr_root).resolve()
    return {
        "commit": _git_head(root),
        "git_tree_sha": _git_tree(root),
        "version": _parse_pyproject_version(root),
        "source_sha256": compute_source_tree_sha256(root, "bibr"),
        "cache_format_version": _parse_int_const(
            root / "bibr" / "pipeline" / "ocr_cache.py", "_CACHE_FORMAT_VERSION"
        ),
        "tsr_normalizer_version": _parse_str_const(
            root / "bibr" / "ocr" / "table_tsr.py", "TSR_NORMALIZER_VERSION"
        ),
        "eval_code_sha256": compute_eval_code_sha256(root),
        "metrics_version": _parse_int_const(root / "evaluation" / "evaluate.py", "METRICS_VERSION"),
        "jats_metrics_version": _parse_int_const(
            root / "evaluation" / "jats_metrics.py", "JATS_METRICS_VERSION"
        ),
        "table_metrics_version": _parse_int_const(
            root / "evaluation" / "table_metrics.py", "TABLE_METRICS_VERSION"
        ),
        "schema": compute_schema_v13_digests(root),
    }


def _is_zero_or_empty(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value == 0
    if isinstance(value, (list, dict)):
        return len(value) == 0
    return False


def _status_passes(block: Mapping[str, Any]) -> bool:
    passed = block.get("passed")
    status = block.get("status")
    exit_code = block.get("exit_code")
    if passed is False:
        return False
    if exit_code is not None and (isinstance(exit_code, bool) or exit_code != 0):
        return False
    if isinstance(status, str):
        low = status.strip().lower()
        if low in _FAILING_STATUSES:
            return False
        if low in _PASSING_STATUSES:
            return True
    return passed is True


def _verify_integrity(
    manifest: Mapping[str, Any],
    *,
    signing_key: str | bytes | None,
    require_signature: bool,
) -> list[str]:
    errors: list[str] = []
    integrity = manifest.get("integrity")
    if not isinstance(integrity, Mapping):
        return ["missing integrity block"]

    body = {k: v for k, v in manifest.items() if k != "integrity"}
    raw = canonical_json_bytes(body)
    expected_sha = sha256_bytes(raw)
    recorded_sha = integrity.get("manifest_sha256")
    if recorded_sha != expected_sha:
        errors.append(
            f"integrity tamper detected: manifest_sha256 {str(recorded_sha)[:12]} != "
            f"computed {expected_sha[:12]}"
        )

    sig = integrity.get("signature")
    alg = integrity.get("signature_alg")
    if require_signature:
        if not sig:
            errors.append("signature required but integrity.signature is absent")
        if signing_key is None:
            errors.append("signature required but no signing key was provided")
    if sig is not None:
        if alg != "hmac-sha256":
            errors.append(f"unsupported integrity.signature_alg {alg!r} (expected 'hmac-sha256')")
        elif signing_key is None:
            if not require_signature:
                errors.append("manifest is signed (hmac-sha256) but no signing key was provided")
        else:
            key_bytes = (
                signing_key.encode("utf-8") if isinstance(signing_key, str) else bytes(signing_key)
            )
            expected_sig = hmac.new(key_bytes, raw, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(str(sig), expected_sig):
                errors.append("HMAC-SHA256 signature verification failed")
    return errors


def _verify_reader_check(
    reader_blk: Any,
    *,
    expected_commit: str | None,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(reader_blk, Mapping):
        return ["missing reader_check semantic correctness attestation block"]

    if not _status_passes(reader_blk):
        errors.append(
            f"reader_check did not pass (status={reader_blk.get('status')!r}, "
            f"passed={reader_blk.get('passed')!r}, exit_code={reader_blk.get('exit_code')!r})"
        )

    cand_commit = reader_blk.get("candidate_commit")
    if not isinstance(cand_commit, str) or not _COMMIT_RE.fullmatch(cand_commit):
        errors.append(
            "reader_check.candidate_commit is required and must be a 40-char git SHA "
            f"(got {cand_commit!r})"
        )
    elif expected_commit is not None and cand_commit != expected_commit:
        errors.append(
            f"reader_check.candidate_commit {cand_commit!r} != target commit {expected_commit!r}"
        )

    schema_ver = reader_blk.get("schema_version")
    if schema_ver is None or str(schema_ver).strip() != "13.0":
        errors.append(
            f"reader_check.schema_version is required and must be '13.0' (got {schema_ver!r})"
        )

    semantic = reader_blk.get("semantic_correctness")
    if semantic is None:
        semantic = reader_blk.get("correctness")
    if not isinstance(semantic, Mapping):
        errors.append(
            "reader_check missing required semantic_correctness block "
            "(must report comparator flips, furniture URLs, and url.where status)"
        )
        return errors

    for key in REQUIRED_READER_SEMANTIC_KEYS:
        if key not in semantic:
            errors.append(f"reader_check.semantic_correctness missing required key {key!r}")
        elif not _is_zero_or_empty(semantic[key]):
            errors.append(
                f"reader_check semantic correctness regression in {key}: {semantic[key]!r}"
            )

    for key in OPTIONAL_ZERO_READER_KEYS:
        if key in semantic and not _is_zero_or_empty(semantic[key]):
            errors.append(f"reader_check regression in {key}: {semantic[key]!r}")

    return errors


def _is_nonneg_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0.0
    )


def _is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _verify_determinism_canary(
    canary_blk: Any,
    *,
    expected_commit: str | None,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(canary_blk, Mapping):
        return ["missing dual-ISA determinism_canary metadata block (requires avx2 and avx512)"]

    if not _status_passes(canary_blk):
        errors.append(
            f"determinism_canary did not pass (status={canary_blk.get('status')!r}, "
            f"passed={canary_blk.get('passed')!r})"
        )

    commit = canary_blk.get("commit")
    if not isinstance(commit, str) or not _COMMIT_RE.fullmatch(commit):
        errors.append(
            f"determinism_canary.commit is required and must be a 40-char git SHA (got {commit!r})"
        )
    elif expected_commit is not None and commit != expected_commit:
        errors.append(f"determinism_canary.commit {commit!r} != target commit {expected_commit!r}")

    if canary_blk.get("within_tolerance") is not True:
        errors.append(
            "determinism_canary.within_tolerance must be True "
            f"(got {canary_blk.get('within_tolerance')!r})"
        )

    tested_isas: set[str] = set()
    raw_isas = canary_blk.get("isas_tested")
    if isinstance(raw_isas, list):
        tested_isas.update(str(item).strip().lower() for item in raw_isas if str(item).strip())

    runs = canary_blk.get("runs")
    passing_run_isas: set[str] = set()
    if isinstance(runs, Mapping):
        for isa_name, run_info in runs.items():
            norm_isa = str(isa_name).strip().lower()
            tested_isas.add(norm_isa)
            if isinstance(run_info, Mapping):
                if _status_passes(run_info):
                    passing_run_isas.add(norm_isa)
                else:
                    errors.append(f"determinism_canary.runs[{isa_name!r}] did not pass")
            else:
                errors.append(f"determinism_canary.runs[{isa_name!r}] must be an object")
    elif isinstance(runs, list):
        for idx, run_info in enumerate(runs):
            if not isinstance(run_info, Mapping) or not run_info.get("isa"):
                errors.append(f"determinism_canary.runs[{idx}] must be an object with 'isa'")
                continue
            norm_isa = str(run_info["isa"]).strip().lower()
            tested_isas.add(norm_isa)
            if _status_passes(run_info):
                passing_run_isas.add(norm_isa)
            else:
                errors.append(f"determinism_canary run for ISA {norm_isa!r} did not pass")
    else:
        errors.append(
            "determinism_canary.runs is required with passing run records for both avx2 and avx512"
        )

    missing_isas = sorted(REQUIRED_CANARY_ISAS - tested_isas)
    if missing_isas:
        errors.append(
            f"determinism_canary missing required dual-ISA coverage: {missing_isas} "
            f"(observed: {sorted(tested_isas)})"
        )
    if isinstance(runs, (Mapping, list)):
        unverified_isas = sorted(REQUIRED_CANARY_ISAS - passing_run_isas)
        if unverified_isas:
            errors.append(
                f"determinism_canary missing passing run records for ISAs: {unverified_isas}"
            )

    # Require measured drift + explicit tolerance bounds (label-only stubs fail closed).
    diff_rate = canary_blk.get("sentence_boundary_diff_rate")
    max_rate = canary_blk.get("max_sentence_boundary_diff_rate", canary_blk.get("tolerance"))
    has_rate_bound = _is_nonneg_finite_number(diff_rate) and _is_nonneg_finite_number(max_rate)
    if has_rate_bound and float(diff_rate) > float(max_rate):
        errors.append(
            f"determinism_canary sentence_boundary_diff_rate {diff_rate} exceeds tolerance {max_rate}"
        )

    diff_count = canary_blk.get("sentence_boundary_diffs")
    max_count = canary_blk.get("max_sentence_boundary_diffs")
    has_count_bound = _is_nonneg_int(diff_count) and _is_nonneg_int(max_count)
    if has_count_bound and diff_count > max_count:
        errors.append(
            f"determinism_canary sentence_boundary_diffs {diff_count} exceeds limit {max_count}"
        )

    if not (has_rate_bound or has_count_bound):
        errors.append(
            "determinism_canary missing measured drift and tolerance bounds "
            "(requires sentence_boundary_diff_rate + max_sentence_boundary_diff_rate/tolerance "
            "or sentence_boundary_diffs + max_sentence_boundary_diffs)"
        )

    return errors


def verify_offline_model_contracts(bibr_root: Path) -> list[str]:
    """Run ``scripts/check_model_contracts.py --verify-manifests --offline``."""
    script = Path(bibr_root).resolve() / "scripts" / "check_model_contracts.py"
    if not script.is_file():
        return [f"missing model contract verifier script: {script}"]

    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    proc = subprocess.run(  # noqa: S603 - fixed local script path without shell
        [sys.executable, str(script), "--verify-manifests", "--offline"],
        cwd=str(Path(bibr_root).resolve()),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        return []
    detail = (proc.stderr or proc.stdout).strip().splitlines()
    summary = "; ".join(detail[:5]) if detail else f"exit code {proc.returncode}"
    return [f"offline model contract verification failed: {summary}"]


def verify_release_attestation(
    manifest: Mapping[str, Any],
    *,
    bibr_root: Path = REPO_ROOT,
    expected_commit: str | None = None,
    expected_tree: str | None = None,
    expected_version: str | None = None,
    wheel_path: Path | None = None,
    reader_check_override: Mapping[str, Any] | None = None,
    determinism_canary_override: Mapping[str, Any] | None = None,
    signing_key: str | bytes | None = None,
    require_signature: bool = False,
    require_clean_git: bool = True,
    verify_source_tree: bool = False,
    verify_model_contracts: bool = True,
) -> list[str]:
    """Validate a complete release attestation against live ``bibr`` checkout invariants.

    Returns an empty list when every gate passes; otherwise returns human-readable
    failure messages.
    """
    errors: list[str] = []
    if not isinstance(manifest, Mapping):
        return ["release attestation must be a JSON object"]

    if manifest.get("schema_version") != SUPPORTED_SCHEMA_VERSION:
        errors.append(
            f"unsupported attestation schema_version {manifest.get('schema_version')!r} "
            f"(expected {SUPPORTED_SCHEMA_VERSION})"
        )
    if manifest.get("kind") not in SUPPORTED_KINDS:
        errors.append(
            f"unsupported attestation kind {manifest.get('kind')!r} "
            f"(expected one of {sorted(SUPPORTED_KINDS)})"
        )

    # 1. Cryptographic content-hash & optional HMAC-SHA256 signature.
    errors.extend(
        _verify_integrity(
            manifest,
            signing_key=signing_key,
            require_signature=require_signature,
        )
    )

    live = read_live_repo_pins(bibr_root)
    target_commit = expected_commit or live["commit"]
    target_tree = expected_tree or live["git_tree_sha"]
    target_version = expected_version or live["version"]

    # 2. bibr commit, git tree, cleanliness, digests, cache & TSR versions.
    bibr_blk = manifest.get("bibr")
    if not isinstance(bibr_blk, Mapping):
        errors.append("missing bibr section in attestation")
    else:
        commit = bibr_blk.get("commit")
        if not isinstance(commit, str) or not _COMMIT_RE.fullmatch(commit):
            errors.append(f"bibr.commit must be a 40-char git SHA (got {commit!r})")
        elif target_commit is not None and commit != target_commit:
            errors.append(f"bibr.commit {commit} != target commit {target_commit}")

        att_tree = bibr_blk.get("git_tree_sha")
        if att_tree is not None:
            if not isinstance(att_tree, str) or not _COMMIT_RE.fullmatch(att_tree):
                errors.append(f"bibr.git_tree_sha must be a 40-char git SHA (got {att_tree!r})")
            elif target_tree is not None and att_tree != target_tree:
                errors.append(f"bibr.git_tree_sha {att_tree} != target tree {target_tree}")

        if require_clean_git and bibr_blk.get("dirty") is not False:
            errors.append(
                f"bibr.dirty must be False for release publication (got {bibr_blk.get('dirty')!r})"
            )

        att_version = bibr_blk.get("version")
        if (
            att_version is not None
            and target_version is not None
            and str(att_version) != str(target_version)
        ):
            errors.append(f"bibr.version {att_version!r} != target version {target_version!r}")

        src_sha = bibr_blk.get("source_sha256")
        whl_sha = bibr_blk.get("wheel_sha256")
        if not (isinstance(src_sha, str) and _SHA256_RE.fullmatch(src_sha)) and not (
            isinstance(whl_sha, str) and _SHA256_RE.fullmatch(whl_sha)
        ):
            errors.append("bibr must lock a valid 64-char source_sha256 and/or wheel_sha256")
        if (
            verify_source_tree
            and live["source_sha256"] is not None
            and src_sha != live["source_sha256"]
        ):
            errors.append(
                f"bibr.source_sha256 {str(src_sha)[:12]} != live {live['source_sha256'][:12]}"
            )
        if wheel_path is not None:
            if not Path(wheel_path).is_file():
                errors.append(f"wheel artifact not found: {wheel_path}")
            elif not (isinstance(whl_sha, str) and _SHA256_RE.fullmatch(whl_sha)):
                errors.append(
                    "wheel verification requested (--wheel) but bibr.wheel_sha256 is missing or invalid"
                )
            else:
                actual_whl = sha256_file(Path(wheel_path))
                if whl_sha != actual_whl:
                    errors.append(
                        f"bibr.wheel_sha256 {whl_sha[:12]} != built wheel {actual_whl[:12]}"
                    )

        cache_v = bibr_blk.get("cache_format_version")
        if type(cache_v) is not int:
            errors.append(f"bibr.cache_format_version must be an int (got {cache_v!r})")
        elif live["cache_format_version"] is not None and cache_v != live["cache_format_version"]:
            errors.append(
                f"bibr.cache_format_version {cache_v} != live _CACHE_FORMAT_VERSION "
                f"{live['cache_format_version']}"
            )

        tsr_v = bibr_blk.get("tsr_normalizer_version")
        if not isinstance(tsr_v, str) or not tsr_v:
            errors.append(f"bibr.tsr_normalizer_version must be a non-empty string (got {tsr_v!r})")
        elif live["tsr_normalizer_version"] is not None and tsr_v != live["tsr_normalizer_version"]:
            errors.append(
                f"bibr.tsr_normalizer_version {tsr_v!r} != live TSR_NORMALIZER_VERSION "
                f"{live['tsr_normalizer_version']!r}"
            )

    # 3. Evaluator digest & METRICS_VERSION pins.
    ev_blk = manifest.get("evaluator")
    if not isinstance(ev_blk, Mapping):
        errors.append("missing evaluator section in attestation")
    else:
        for key in ("eval_code_sha256", "validation_wrapper_sha256"):
            val = ev_blk.get(key)
            if not isinstance(val, str) or not _SHA256_RE.fullmatch(val):
                errors.append(f"evaluator.{key} must be a 64-char sha256")
        if (
            live["eval_code_sha256"] is not None
            and ev_blk.get("eval_code_sha256") != live["eval_code_sha256"]
        ):
            errors.append(
                f"evaluator.eval_code_sha256 {str(ev_blk.get('eval_code_sha256'))[:12]} != "
                f"live {live['eval_code_sha256'][:12]}"
            )
        mv = ev_blk.get("metrics_version")
        if type(mv) is not int:
            errors.append(f"evaluator.metrics_version must be an int (got {mv!r})")
        elif live["metrics_version"] is not None and mv != live["metrics_version"]:
            errors.append(
                f"evaluator.metrics_version {mv} != live METRICS_VERSION {live['metrics_version']}"
            )
        for field_name, live_key in (
            ("jats_metrics_version", "jats_metrics_version"),
            ("table_metrics_version", "table_metrics_version"),
        ):
            if (
                ev_blk.get(field_name) is not None
                and live[live_key] is not None
                and ev_blk[field_name] != live[live_key]
            ):
                errors.append(
                    f"evaluator.{field_name} {ev_blk[field_name]!r} != live {live[live_key]!r}"
                )

    # 4. Producer-published Schema v13 bundle digest.
    schema_blk = manifest.get("schema")
    live_schema = live["schema"]
    if not isinstance(schema_blk, Mapping):
        errors.append("missing schema section in attestation")
    else:
        if schema_blk.get("version") != "13.0":
            errors.append(f"schema.version {schema_blk.get('version')!r} != '13.0'")
        att_bundle = schema_blk.get("bundle_sha256")
        if not isinstance(att_bundle, str) or not _SHA256_RE.fullmatch(att_bundle):
            errors.append("schema.bundle_sha256 must be a 64-char sha256")
        elif live_schema["bundle_sha256"] is None:
            errors.append("live checkout missing one or more docs/schema/bibr-export-v13*.json")
        elif att_bundle != live_schema["bundle_sha256"]:
            errors.append(
                f"schema.bundle_sha256 {att_bundle[:12]} != live {live_schema['bundle_sha256'][:12]}"
            )
        att_files = schema_blk.get("files")
        if isinstance(att_files, Mapping):
            for rel, live_sha in live_schema["files"].items():
                if att_files.get(rel) != live_sha:
                    errors.append(f"schema.files[{rel!r}] digest does not match live schema file")

    # 5. Runtime XL repetitions, gold governance & engine pins.
    rt_blk = manifest.get("runtime")
    if not isinstance(rt_blk, Mapping):
        errors.append("missing runtime section in attestation")
    else:
        xl = rt_blk.get("xl_repetitions")
        if not isinstance(xl, Mapping):
            errors.append("runtime.xl_repetitions is required")
        else:
            cnt = xl.get("count")
            if type(cnt) is not int or cnt < DEFAULT_XL_MIN_REPS:
                errors.append(
                    f"runtime.xl_repetitions.count ({cnt!r}) must be >= {DEFAULT_XL_MIN_REPS}"
                )
            bands = xl.get("noise_bands")
            if not isinstance(bands, Mapping) or not bands:
                errors.append("runtime.xl_repetitions.noise_bands must be non-empty")

    gold_blk = manifest.get("gold")
    if not isinstance(gold_blk, Mapping):
        errors.append("missing gold section in attestation")
    else:
        gm = gold_blk.get("gold_manifest_sha256")
        if not isinstance(gm, str) or not _SHA256_RE.fullmatch(gm):
            errors.append("gold.gold_manifest_sha256 must be a 64-char sha256")
        cohorts = gold_blk.get("cohorts")
        if not isinstance(cohorts, list) or not cohorts:
            errors.append("gold.cohorts must list at least one locked cohort")
        else:
            for cohort in cohorts:
                if not isinstance(cohort, Mapping):
                    errors.append("gold.cohorts entries must be objects")
                    continue
                if cohort.get("gold_provenance_tier") not in GOLD_PROVENANCE_TIERS:
                    errors.append(
                        f"cohort {cohort.get('cohort_id')!r}: invalid gold_provenance_tier "
                        f"{cohort.get('gold_provenance_tier')!r}"
                    )
                if cohort.get("status") == "quarantined":
                    errors.append(
                        f"cohort {cohort.get('cohort_id')!r}: quarantined cohort forbidden"
                    )
                if cohort.get("tier") in ("development", "regression") and cohort.get(
                    "unseen_validation_allowed"
                ):
                    errors.append(
                        f"cohort {cohort.get('cohort_id')!r}: {cohort.get('tier')!r} cohort "
                        "cannot claim unseen_validation_allowed"
                    )
        al = gold_blk.get("anti_leakage")
        if not isinstance(al, Mapping) or al.get("status") != "clean":
            errors.append("gold.anti_leakage.status must be 'clean'")
        elif al.get("cross_tier_overlaps", 0) != 0:
            errors.append(
                f"gold.anti_leakage.cross_tier_overlaps must be 0 "
                f"(got {al.get('cross_tier_overlaps')!r})"
            )

    eng_blk = manifest.get("engines")
    if not isinstance(eng_blk, Mapping):
        errors.append("missing engines section in attestation")
    else:
        for eng_name in ("pytacheck", "metacheck"):
            eb = eng_blk.get(eng_name)
            sha = eb.get("commit") if isinstance(eb, Mapping) else None
            if not isinstance(sha, str) or not _COMMIT_RE.fullmatch(sha):
                errors.append(f"engines.{eng_name}.commit must be a 40-char git SHA (got {sha!r})")

    # 6. release_check verdict (required PASS) + reader_check semantic correctness.
    rc_wrapper = manifest.get("release_check")
    if not isinstance(rc_wrapper, Mapping):
        errors.append("missing release_check block (requires release_check.verdict == 'PASS')")
    else:
        verdict = rc_wrapper.get("verdict")
        if not isinstance(verdict, str) or verdict.strip().upper() != "PASS":
            errors.append(f"release_check.verdict must be 'PASS' (got {verdict!r})")

    reader_blk: Any = reader_check_override
    if reader_blk is None:
        if isinstance(rc_wrapper, Mapping) and "reader_check" in rc_wrapper:
            reader_blk = rc_wrapper.get("reader_check")
        else:
            reader_blk = manifest.get("reader_check")
    errors.extend(_verify_reader_check(reader_blk, expected_commit=target_commit))

    # 7. Dual-ISA (avx2 / avx512) determinism canary metadata.
    canary_blk: Any = determinism_canary_override
    if canary_blk is None:
        if isinstance(rc_wrapper, Mapping) and "determinism_canary" in rc_wrapper:
            canary_blk = rc_wrapper.get("determinism_canary")
        elif "determinism_canary" in manifest:
            canary_blk = manifest.get("determinism_canary")
        elif isinstance(rt_blk, Mapping) and "determinism_canary" in rt_blk:
            canary_blk = rt_blk.get("determinism_canary")
    errors.extend(_verify_determinism_canary(canary_blk, expected_commit=target_commit))

    # 8. Offline model contract verification.
    if verify_model_contracts:
        errors.extend(verify_offline_model_contracts(bibr_root))

    return errors


def _load_json_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read {label} JSON at {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{label} at {path} must be a JSON object")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "attestation",
        type=Path,
        help="Path to the bibr-validation release_lockfile / release_check attestation JSON.",
    )
    parser.add_argument(
        "--bibr-root",
        type=Path,
        default=REPO_ROOT,
        help="Path to the bibr checkout being released (defaults to this repository).",
    )
    parser.add_argument(
        "--expected-commit",
        default=None,
        help="Expected 40-char git commit SHA (defaults to live HEAD of --bibr-root).",
    )
    parser.add_argument(
        "--expected-tree",
        default=None,
        help="Expected 40-char git tree SHA (defaults to live HEAD^{tree} of --bibr-root).",
    )
    parser.add_argument(
        "--expected-version",
        default=None,
        help="Expected package version (defaults to pyproject.toml version of --bibr-root).",
    )
    parser.add_argument(
        "--wheel",
        type=Path,
        default=None,
        help="Optional built .whl file whose SHA-256 must match bibr.wheel_sha256 when locked.",
    )
    parser.add_argument(
        "--reader-check",
        type=Path,
        default=None,
        help="Optional sidecar reader_check JSON if not embedded inside the attestation.",
    )
    parser.add_argument(
        "--determinism-canary",
        type=Path,
        default=None,
        help="Optional sidecar dual-ISA determinism canary JSON if not embedded.",
    )
    parser.add_argument(
        "--signing-key-env",
        default="RELEASE_ATTESTATION_KEY",
        help="Environment variable holding optional HMAC-SHA256 signing key.",
    )
    parser.add_argument(
        "--require-signature",
        action="store_true",
        help="Require a verified HMAC-SHA256 signature on the attestation.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow attestations stamped with bibr.dirty=true (disabled by default).",
    )
    parser.add_argument(
        "--verify-source-tree",
        action="store_true",
        help="Also verify bibr.source_sha256 matches the live bibr/ Python tree.",
    )
    parser.add_argument(
        "--skip-model-contracts",
        action="store_true",
        help="Skip scripts/check_model_contracts.py --verify-manifests --offline.",
    )
    args = parser.parse_args(argv)

    try:
        manifest = _load_json_object(args.attestation, label="attestation")
        reader_override = (
            _load_json_object(args.reader_check, label="reader_check")
            if args.reader_check is not None
            else None
        )
        canary_override = (
            _load_json_object(args.determinism_canary, label="determinism_canary")
            if args.determinism_canary is not None
            else None
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    signing_key = os.environ.get(args.signing_key_env) or None
    errors = verify_release_attestation(
        manifest,
        bibr_root=args.bibr_root,
        expected_commit=args.expected_commit,
        expected_tree=args.expected_tree,
        expected_version=args.expected_version,
        wheel_path=args.wheel,
        reader_check_override=reader_override,
        determinism_canary_override=canary_override,
        signing_key=signing_key,
        require_signature=args.require_signature,
        require_clean_git=not args.allow_dirty,
        verify_source_tree=args.verify_source_tree,
        verify_model_contracts=not args.skip_model_contracts,
    )
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    commit_short = str((manifest.get("bibr") or {}).get("commit", ""))[:12]
    print(f"release attestation OK (commit={commit_short}, schema=13.0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
