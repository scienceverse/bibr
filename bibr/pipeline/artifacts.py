"""Durable extraction artifact contracts and replay validation."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Literal, Protocol

from bibr.processing_warnings import ProcessingWarning, WarningCode
from bibr.validation import payload_validation

if TYPE_CHECKING:
    from bibr.pipeline.context import PipelineContext
    from bibr.pipeline.state import FileState

# Bumped to "2" for v11: the persisted paper-enrichment key was renamed
# ``info_match`` -> ``metadata_match``. A v1 sidecar now fails its own version
# check with an accurate message instead of the misleading core-version one.
# "3" (v12) adds the ROR ``affiliation_match`` and ``funding_match`` rows.
# "4" stores warnings as ``{code, message}`` objects instead of prose.
ENRICHMENT_SIDECAR_SCHEMA_VERSION = "4"
CORE_SCHEMA_VERSION = "13.0"
# Each major is a clean break: a v12 core cannot be replayed into a v13
# payload, so the gate accepts only the current schema version.
SUPPORTED_CORE_SCHEMA_VERSIONS = frozenset({CORE_SCHEMA_VERSION})
# v1 did not identify the resolver corpora. A current replay must reject
# those digests even when today's configuration uses the default sources.
CROSSREF_ENRICHMENT_SCHEMA_REVISION = "crossref-v2"


class RunState(StrEnum):
    STARTED = "started"
    CORE_WRITTEN = "core_written"
    ENRICHMENT_PARTIAL = "enrichment_partial"
    ENRICHMENT_COMPLETE = "enrichment_complete"
    FAILED = "failed"
    CUTOFF_INTERRUPTED = "cutoff_interrupted"


class ArtifactDisposition(StrEnum):
    PROMOTABLE = "promotable"
    REFERENCES_INCOMPLETE = "references_incomplete"
    IDENTITY_CONFLICT = "identity_conflict"
    SOURCE_INTEGRITY = "source_integrity"
    BLOCKED = "blocked"


class ArtifactReplayError(ValueError):
    """An enrichment sidecar is invalid or does not match the requested core/configuration."""


_Completeness = Literal["partial", "complete"]


def _validate_completeness(value: object) -> _Completeness:
    # Arrays and objects from malformed JSON are unhashable.
    if value not in ("partial", "complete"):
        raise ArtifactReplayError("invalid enrichment completeness")
    return value


def _replay_array(value: object, field: str) -> list | tuple:
    # JSON supplies lists, while an in-memory sink can retain the original
    # tuples. A falsey scalar or object must not silently erase the rows.
    if not isinstance(value, (list, tuple)):
        raise ArtifactReplayError(f"{field} must be an array")
    return value


@dataclass(frozen=True)
class EnrichmentSidecar:
    """The minimum external-enrichment delta needed to replay a core payload."""

    schema_version: str
    core_sha256: str
    settings_digest: str
    completeness: _Completeness
    bib_match: tuple[dict, ...] = ()
    metadata_match: tuple[dict, ...] = ()
    affiliation_match: tuple[dict, ...] = ()
    funding_match: tuple[dict, ...] = ()
    warnings: tuple[ProcessingWarning, ...] = ()
    detail: str | None = None

    def to_dict(self) -> dict:
        value = asdict(self)
        # Keep the common complete sidecar compact.
        for key in ("affiliation_match", "funding_match", "warnings"):
            if not value[key]:
                value.pop(key)
        if self.detail is None:
            value.pop("detail")
        return value

    @classmethod
    def from_dict(cls, value: dict) -> EnrichmentSidecar:
        def items(field: str) -> tuple:
            return tuple(_replay_array(value.get(field, ()), field))

        raw_warnings = items("warnings")
        try:
            warnings = tuple(
                ProcessingWarning(warning.code, warning.message[:512])
                for warning in map(ProcessingWarning.from_dict, raw_warnings)
            )
        except ValueError as exc:
            raise ArtifactReplayError("invalid enrichment processing warning") from exc
        return cls(
            schema_version=str(value.get("schema_version", "")),
            core_sha256=str(value.get("core_sha256", "")),
            settings_digest=str(value.get("settings_digest", "")),
            completeness=_validate_completeness(value.get("completeness")),
            bib_match=items("bib_match"),
            metadata_match=items("metadata_match"),
            affiliation_match=items("affiliation_match"),
            funding_match=items("funding_match"),
            warnings=warnings,
            detail=(str(value["detail"])[:512] if value.get("detail") is not None else None),
        )


class ArtifactSink(Protocol):
    def write_core(self, fs: FileState, payload: dict) -> str: ...

    def write_enrichment(self, fs: FileState, sidecar: EnrichmentSidecar) -> None: ...

    def read_enrichment(self, fs: FileState) -> EnrichmentSidecar: ...

    def materialize(self, fs: FileState, payload: dict) -> None: ...

    def record(self, fs: FileState, state: RunState, *, detail: str | None = None) -> None: ...


def canonical_json_bytes(value: object) -> bytes:
    """Serialize canonical JSON for stable content identity."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def enrichment_settings_digest(ctx: PipelineContext) -> str:
    """Hash result-affecting enrichment settings without persisting secrets."""

    crossref = ctx.settings.crossref
    resolver = ctx.settings.resolver
    ror = ctx.settings.ror
    settings = {
        "schema_revision": CROSSREF_ENRICHMENT_SCHEMA_REVISION,
        "enabled": ctx.config.enrichment_enabled(ctx.settings),
        "consolidate": ctx.config.consolidate or crossref.consolidate,
        "verify": crossref.verify,
        "bulk_doi_lookup": crossref.bulk_doi_lookup,
        "enrich_concurrency": crossref.enrich_concurrency,
        "enrich_timeout": crossref.enrich_timeout,
        "request_timeout": crossref.request_timeout,
        "rate_limit_rpm": crossref.rate_limit_rpm,
        "cache_size": crossref.cache_size,
        "redis_cache": crossref.redis_cache,
        "cache_ttl_seconds": crossref.cache_ttl_seconds,
        "not_found_ttl_seconds": crossref.not_found_ttl_seconds,
        "resolver": {
            "url": resolver.url,
            "enabled": bool(resolver.enrich),
            "timeout": resolver.timeout,
            "retries": resolver.retries,
            "retry_backoff": resolver.retry_backoff,
            "max_concurrency": resolver.max_concurrency,
            "limit": resolver.limit,
            "search_concurrency": resolver.search_concurrency,
            "authoritative": resolver.authoritative,
            "sources": resolver.sources,
            "fallback_sources": resolver.effective_fallback_sources,
            "fallback_search_concurrency": resolver.fallback_search_concurrency,
            "fallback_timeout": resolver.fallback_timeout,
            "raw_search": resolver.raw_search,
        },
        "ror": {
            "enabled": bool(ror.enrich),
            "url": ror.url,
            "requests_per_5min": ror.requests_per_5min,
            "request_timeout": ror.request_timeout,
            "enrich_timeout": ror.enrich_timeout,
            "cache_size": ror.cache_size,
        },
    }
    return canonical_json_sha256(settings)


def disposition_for_issues(issues) -> ArtifactDisposition:
    """Derive one terminal artifact disposition from blocking issue codes.

    Source corruption outranks identity disagreement because the latter may be
    a consequence of processing the wrong/corrupt bytes. Identity disagreement
    then outranks incomplete references; both keep their diagnostic artifact.
    """

    def _field(issue, name, default=None):
        return (
            issue.get(name, default) if isinstance(issue, dict) else getattr(issue, name, default)
        )

    blocking_codes = {
        _field(issue, "code") for issue in issues if bool(_field(issue, "blocking", False))
    }
    if "VAL_SOURCE_INTEGRITY" in blocking_codes:
        return ArtifactDisposition.SOURCE_INTEGRITY
    if blocking_codes & {"VAL_EXPECTED_ID_MISMATCH", "VAL_EXPECTED_ID_MISSING"}:
        return ArtifactDisposition.IDENTITY_CONFLICT
    if "VAL_REFERENCES_INCOMPLETE" in blocking_codes:
        return ArtifactDisposition.REFERENCES_INCOMPLETE
    if blocking_codes:
        return ArtifactDisposition.BLOCKED
    return ArtifactDisposition.PROMOTABLE


def mark_enrichment_pending(payload: dict) -> dict:
    """Add a temporary fail-closed promotion gate to an enrichment-bound core."""

    extraction = payload.setdefault("extraction", {})
    validation = extraction.setdefault(
        "validation",
        {"errors": 0, "warnings": 0, "blocking": 0, "promotable": True, "issues": []},
    )
    issues = validation.setdefault("issues", [])
    if not any(issue.get("code") == "VAL_ENRICHMENT_PENDING" for issue in issues):
        issues.append(
            {
                "code": "VAL_ENRICHMENT_PENDING",
                "severity": "error",
                "message": "Optional enrichment was requested but has not completed",
                "origin_stage": "core_checkpoint",
                "evidence_ids": [],
                "count": 1,
                "blocking": True,
            }
        )
        validation["errors"] = int(validation.get("errors") or 0) + 1
        validation["blocking"] = int(validation.get("blocking") or 0) + 1
    validation["promotable"] = False
    # The pending gate lives only in ``validation.issues``; it is deliberately
    # not mirrored into ``extraction.warnings`` (see _apply_output_validation).
    return payload


def _clear_enrichment_pending(payload: dict) -> None:
    validation = payload_validation(payload) or {}
    issues = validation.get("issues") or []
    removed = [issue for issue in issues if issue.get("code") == "VAL_ENRICHMENT_PENDING"]
    if not removed:
        return
    validation["issues"] = [
        issue for issue in issues if issue.get("code") != "VAL_ENRICHMENT_PENDING"
    ]
    validation["errors"] = max(0, int(validation.get("errors") or 0) - len(removed))
    validation["blocking"] = max(0, int(validation.get("blocking") or 0) - len(removed))
    validation["promotable"] = validation["blocking"] == 0


def make_enrichment_sidecar(
    enriched_payload: dict,
    *,
    core_sha256: str,
    settings_digest: str,
    completeness: _Completeness,
    warnings: tuple[ProcessingWarning, ...] = (),
    detail: str | None = None,
) -> EnrichmentSidecar:
    """Extract only replayable enrichment rows from a fully exported payload."""

    bib_match = sorted(
        copy.deepcopy(enriched_payload.get("bib_match") or ()),
        key=lambda row: (
            (str(row.get("bib_id", "")), str(row.get("service", "")))
            if isinstance(row, dict)
            else ("", "")
        ),
    )
    metadata_match = sorted(
        copy.deepcopy(enriched_payload.get("metadata_match") or ()),
        key=lambda row: str(row.get("service", "")) if isinstance(row, dict) else "",
    )
    affiliation_match = sorted(
        copy.deepcopy(enriched_payload.get("affiliation_match") or ()),
        key=lambda row: str(row.get("affiliation_id", "")) if isinstance(row, dict) else "",
    )
    funding_match = sorted(
        copy.deepcopy(enriched_payload.get("funding_match") or ()),
        key=lambda row: str(row.get("funding_id", "")) if isinstance(row, dict) else "",
    )

    return EnrichmentSidecar(
        schema_version=ENRICHMENT_SIDECAR_SCHEMA_VERSION,
        core_sha256=core_sha256,
        settings_digest=settings_digest,
        completeness=completeness,
        bib_match=tuple(bib_match),
        metadata_match=tuple(metadata_match),
        affiliation_match=tuple(affiliation_match),
        funding_match=tuple(funding_match),
        warnings=tuple(
            ProcessingWarning(warning.code, " ".join(warning.message.split())[:512])
            for warning in warnings
        ),
        detail=" ".join(str(detail).split())[:512] if detail else None,
    )


def _validate_replay_rows(sidecar: EnrichmentSidecar, core_warnings: list) -> None:
    """Check typed rows before using external services and IDs as set keys."""

    from pydantic import ValidationError

    from bibr.export.models import (
        AffiliationMatchExport,
        BibMatchExport,
        FundingMatchExport,
        MetadataMatchExport,
        WarningExport,
    )

    try:
        for field, rows, model in (
            ("bib_match", sidecar.bib_match, BibMatchExport),
            ("metadata_match", sidecar.metadata_match, MetadataMatchExport),
            ("affiliation_match", sidecar.affiliation_match, AffiliationMatchExport),
            ("funding_match", sidecar.funding_match, FundingMatchExport),
        ):
            for row in _replay_array(rows, field):
                if not isinstance(row, dict):
                    raise ArtifactReplayError("invalid typed enrichment row")
                model.model_validate(row, strict=True)
        for warning in _replay_array(sidecar.warnings, "warnings"):
            if not isinstance(warning, ProcessingWarning):
                raise ArtifactReplayError("invalid enrichment warning")
            WarningExport.model_validate(warning.to_dict(), strict=True)
    except ValidationError as exc:
        raise ArtifactReplayError("invalid typed enrichment row") from exc
    try:
        for row in core_warnings:
            WarningExport.model_validate(row, strict=True)
    except ValidationError as exc:
        raise ArtifactReplayError("core payload has invalid warnings") from exc


def _core_ids(core_payload: dict, table: str) -> set[int]:
    key = f"{table}_id"
    ids = set()
    for row in _replay_array(core_payload.get(table, ()), table):
        value = row.get(key) if isinstance(row, dict) else None
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ArtifactReplayError(f"core payload has invalid {key}")
        ids.add(value)
    return ids


def replay_enrichment_sidecar(
    core_payload: dict,
    sidecar: EnrichmentSidecar,
    *,
    expected_settings_digest: str,
) -> dict:
    """Merge a sidecar only when core, settings, and schema identities match."""

    if sidecar.schema_version != ENRICHMENT_SIDECAR_SCHEMA_VERSION:
        raise ArtifactReplayError("unsupported enrichment sidecar schema")
    version = core_payload.get("schema_version")
    if not isinstance(version, str) or version not in SUPPORTED_CORE_SCHEMA_VERSIONS:
        raise ArtifactReplayError("core payload schema does not match replay contract")
    if sidecar.core_sha256 != canonical_json_sha256(core_payload):
        raise ArtifactReplayError("enrichment sidecar core hash mismatch")
    if sidecar.settings_digest != expected_settings_digest:
        raise ArtifactReplayError("enrichment sidecar settings digest mismatch")
    # An artifact sink can supply a sidecar directly, bypassing from_dict.
    _validate_completeness(sidecar.completeness)
    # v11 hangs the completeness receipt and the enrichment diagnostics off
    # ``extraction``. Without that block they would be dropped silently and a
    # partial enrichment would read as clean, so treat its absence as the
    # contract violation it is rather than replaying a lossy payload.
    if not isinstance(core_payload.get("extraction"), dict):
        raise ArtifactReplayError("core payload has no extraction block")
    # Replay appends coded warnings, so a core whose warnings are not all
    # ``{code, message}`` objects (a 12.0 core written before warnings had
    # codes holds prose) would come out with both shapes in one list.
    core_warnings = core_payload["extraction"].get("warnings", [])
    if not isinstance(core_warnings, list):
        raise ArtifactReplayError("core payload has invalid warnings")
    _validate_replay_rows(sidecar, core_warnings)

    core_bib_ids = _core_ids(core_payload, "bib")
    seen_bib_services: set[tuple[int, str]] = set()
    for row in sidecar.bib_match:
        if row["bib_id"] not in core_bib_ids:
            raise ArtifactReplayError("bibliography enrichment references unknown bib_id")
        key = (row["bib_id"], row["service"])
        if key in seen_bib_services:
            raise ArtifactReplayError("duplicate bibliography enrichment service row")
        seen_bib_services.add(key)
    seen_metadata_services: set[str] = set()
    for row in sidecar.metadata_match:
        if row["service"] in seen_metadata_services:
            raise ArtifactReplayError("duplicate paper enrichment service row")
        seen_metadata_services.add(row["service"])
    for table, rows in (
        ("affiliation", sidecar.affiliation_match),
        ("funding", sidecar.funding_match),
    ):
        id_key = f"{table}_id"
        core_ids = _core_ids(core_payload, table)
        seen_ids: set[int] = set()
        for row in rows:
            if row[id_key] not in core_ids:
                raise ArtifactReplayError(f"{table} enrichment references unknown {id_key}")
            if row[id_key] in seen_ids:
                raise ArtifactReplayError(f"duplicate {table} enrichment row")
            seen_ids.add(row[id_key])

    from bibr.export.json_export import append_payload_warning

    replayed = copy.deepcopy(core_payload)
    replayed["bib_match"] = copy.deepcopy(list(sidecar.bib_match))
    replayed["metadata_match"] = copy.deepcopy(list(sidecar.metadata_match))
    replayed["affiliation_match"] = copy.deepcopy(list(sidecar.affiliation_match))
    replayed["funding_match"] = copy.deepcopy(list(sidecar.funding_match))
    bibliography = replayed.get("bib") or []
    # v11: enrichment completeness and warnings live under ``extraction``, whose
    # presence the contract checks above already guaranteed.
    extraction = replayed["extraction"]
    if bibliography:
        matched_ids = {row["bib_id"] for row in sidecar.bib_match}
        extraction["enrichment"] = {
            "complete": sidecar.completeness == "complete",
            "refs_enriched": len(matched_ids),
            "refs_total": len(bibliography),
        }
    else:
        # Nothing to enrich — absent, not a zeroed row.
        extraction.pop("enrichment", None)
    if sidecar.completeness == "complete":
        _clear_enrichment_pending(replayed)
    diagnostics = [*sidecar.warnings]
    if sidecar.detail:
        diagnostics.append(ProcessingWarning(WarningCode.ENRICHMENT_INCOMPLETE, sidecar.detail))
    for diagnostic in diagnostics:
        append_payload_warning(replayed, diagnostic)
    return replayed
