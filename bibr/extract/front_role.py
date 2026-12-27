"""First-page region-role classifier (``ML_FRONT_ROLE_MODEL_ID``).

A small gradient-boosted model over the production feature contract in
:mod:`bibr.extract.front_role_features` scores every text region of a paper
with a distribution over roles (title, byline, affiliation, abstract,
keywords, doi_line, masthead, heading, ref_header, body, other). Trained in
bibr-training from publisher JATS projected onto cached OCR regions, so the
labels are verbatim ground truth rather than an LLM's opinion.

The scores are *evidence*, consumed by :mod:`bibr.extract.front_matter` next
to its lexical heuristics: a region the model calls a byline is admitted as
one even when the English byline shape or the 45-word cap would have rejected
it, a model title is a title seed for scripts the uppercase test cannot read,
and a confident masthead cannot root a record. ``RefLocator`` uses the
``ref_header`` role for non-English reference headings.

Loading is soft: a missing/unloadable bundle logs once and disables the model
(``load_front_role_classifier`` returns ``None``), so extraction never fails
because an optional prior is absent. An overridden bundle (see
:mod:`bibr.utils.model_overrides`) that cannot be loaded, for any reason (a
Hub that cannot be reached included), is the exception: it raises.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from bibr.extract.front_role_features import (
    NON_TEXT_LABELS,
    PROD_FEATURE_KEYS,
    FrontRegion,
    region_features,
)
from bibr.input.consolidate_text import join_unspaced_lines

if TYPE_CHECKING:
    from bibr.config import GlobalSettings

logger = logging.getLogger(__name__)

# The bundle's file stem: front_role.json + .npz (bibr-gbm/1,
# bibr.utils.gbm_bundle.load_gbm_bundle).
_BUNDLE_STEM = "front_role"
MODEL_KIND_FRONT_ROLE_V1 = "front_role_v1"


@dataclass(frozen=True)
class RoleScores:
    """Role distribution for one region."""

    probs: Mapping[str, float]
    top: str
    confidence: float

    def get(self, role: str) -> float:
        return float(self.probs.get(role, 0.0))


class FrontRolePredictions:
    """``(page_number, region_index) -> RoleScores`` for one paper.

    ``page_number`` follows ``RegionSummary.page`` (1-based within the
    processed pages) so front-matter candidates can look themselves up by
    their ``region_order``.
    """

    def __init__(self, scores: Mapping[tuple[int, int], RoleScores], *, model_version: str):
        self._scores = dict(scores)
        self.model_version = model_version

    def get(self, page_number: int | None, index: int | None) -> RoleScores | None:
        if page_number is None or index is None:
            return None
        return self._scores.get((int(page_number), int(index)))

    def __len__(self) -> int:
        return len(self._scores)

    def __iter__(self):
        return iter(self._scores.items())


def _region_attr(region: Any, name: str, default=None):
    if isinstance(region, Mapping):
        return region.get(name, region.get(f"_{name}", default))
    return getattr(region, name, default)


def build_front_regions(
    pages: Sequence[Sequence[Any]], *, first_page_index: int = 0
) -> list[FrontRegion]:
    """Reading-order ``FrontRegion`` rows from typed or dict OCR regions.

    Every region participates (non-text ones included) so neighbour features
    match training, where the labeler saw the full page too.
    """
    rows: list[FrontRegion] = []
    for page_idx, regions in enumerate(pages):
        for pos, region in enumerate(regions):
            bbox = _region_attr(region, "bbox_2d")
            if not bbox or len(bbox) != 4:
                bbox = [0, 0, 0, 0]
            index = _region_attr(region, "index", pos)
            font_size = _region_attr(region, "font_size")
            font_bold = _region_attr(region, "font_bold")
            label = _region_attr(region, "label") or _region_attr(region, "native_label")
            rows.append(
                FrontRegion.from_image_bbox(
                    list(bbox),
                    page=first_page_index + page_idx,
                    index=int(index if index is not None else pos),
                    label=str(label) if label else None,
                    text=join_unspaced_lines(str(_region_attr(region, "content") or "")),
                    font_size=float(font_size) if isinstance(font_size, (int, float)) else None,
                    font_bold=font_bold if isinstance(font_bold, bool) else None,
                    styled=_region_attr(region, "styled"),
                )
            )
    return rows


class FrontRoleClassifier:
    """Loads a bundle and scores regions; safe to share across threads."""

    def __init__(self, model_spec: str, revision: str | None = None) -> None:
        from bibr.utils.gbm_bundle import TreeEnsemble, load_gbm_bundle

        # A pickle-free bibr-gbm/1 bundle, read with numpy, as for the geom segmenter.
        path, bundle = load_gbm_bundle(model_spec, revision, stem=_BUNDLE_STEM)
        self.path = path
        self.model_kind = str(bundle.get("model_kind", MODEL_KIND_FRONT_ROLE_V1))
        if self.model_kind != MODEL_KIND_FRONT_ROLE_V1:
            raise ValueError(f"unknown front-role model_kind: {self.model_kind!r}")
        feature_keys = list(bundle["feature_keys"])
        if set(feature_keys) != set(PROD_FEATURE_KEYS):
            raise ValueError(
                "front-role bundle feature_keys do not match production feature keys "
                f"(bundle={sorted(feature_keys)}, prod={sorted(PROD_FEATURE_KEYS)})"
            )
        self.model = bundle["model"]
        self.vectorizer = bundle["vectorizer"]
        self.feature_keys = feature_keys
        self.roles: list[str] = [str(r) for r in bundle["roles"]]
        self.version = str(bundle.get("version", MODEL_KIND_FRONT_ROLE_V1))
        # Pure-NumPy TreeEnsemble has no OpenMP/native lock hazard.
        self._lock: contextlib.AbstractContextManager[Any] = (
            contextlib.nullcontext() if isinstance(self.model, TreeEnsemble) else threading.Lock()
        )

    def _score_rows(self, rows: list[dict]) -> list[RoleScores]:
        if not rows:
            return []
        vectors = self.vectorizer.transform([{k: r[k] for k in self.feature_keys} for r in rows])
        with self._lock:
            proba = self.model.predict_proba(vectors)
        classes = [int(c) for c in getattr(self.model, "classes_", range(len(self.roles)))]
        out: list[RoleScores] = []
        for row in proba:
            probs = dict.fromkeys(self.roles, 0.0)
            for col, cls in enumerate(classes):
                probs[self.roles[cls]] = float(row[col])
            top = max(probs, key=probs.__getitem__)
            out.append(RoleScores(probs=probs, top=top, confidence=probs[top]))
        return out

    def predict_pages(
        self,
        pages: Sequence[Sequence[Any]],
        *,
        first_page_index: int = 0,
        regions: list[FrontRegion] | None = None,
        scope_for_pipeline: bool = False,
    ) -> FrontRolePredictions:
        """Score text regions; keys are ``(page_number, index)``.

        When *scope_for_pipeline* is ``True``, restricts scoring to regions the
        pipeline actually consults: the first 5 pages (``front_matter.py``,
        covering repository cover pages + multi-page front matter) plus
        ``paragraph_title`` / ``doc_title`` headings on any page
        (``ref_locator.py``). Skips 80–95% of regex + 3,509-tree GBM work on
        multi-page papers while keeping every queried score bit-identical.
        """
        if regions is None:
            regions = build_front_regions(pages, first_page_index=first_page_index)
        if scope_for_pipeline:
            title_labels = ("paragraph_title", "doc_title")
            include_indices = {
                i
                for i, region in enumerate(regions)
                if (region.label or "") not in NON_TEXT_LABELS
                and ((region.page - first_page_index + 1) <= 5 or region.label in title_labels)
            }
        else:
            include_indices = {
                i for i, region in enumerate(regions) if (region.label or "") not in NON_TEXT_LABELS
            }
        feats = region_features(regions, include_indices=include_indices)
        keep = [(regions[i], feats[i]) for i in range(len(regions)) if i in include_indices]
        scores = self._score_rows([feat for _, feat in keep])
        keyed = {
            (region.page - first_page_index + 1, region.index): score
            for (region, _), score in zip(keep, scores, strict=True)
        }
        return FrontRolePredictions(keyed, model_version=self.version)


_CACHE: dict[tuple[str, str | None], FrontRoleClassifier | None] = {}
_CACHE_LOCK = threading.Lock()


def load_front_role_classifier(settings: GlobalSettings) -> FrontRoleClassifier | None:
    """Return the configured classifier, or ``None`` when disabled/unavailable.

    Failures are logged once per (model, revision) and cached as ``None`` so a
    missing optional bundle never costs more than one attempt per process. A
    network failure (the Hub briefly unreachable) is not cached: one blip must
    not turn the default prior off for a long-running worker, so the next
    caller tries again.
    """
    ml = settings.ml
    model_id = getattr(ml, "front_role_model_id", None)
    if not getattr(ml, "front_role_enabled", True) or not model_id:
        return None
    revision = getattr(ml, "front_role_revision", None) or None
    key = (str(model_id), revision)
    with _CACHE_LOCK:
        if key in _CACHE:
            return _note_use(settings, _CACHE[key])
    from bibr.utils.model_overrides import override_load_error

    try:
        clf: FrontRoleClassifier | None = FrontRoleClassifier(str(model_id), revision=revision)
    except Exception as exc:  # noqa: BLE001 - optional prior, never fatal
        # An overridden classifier that cannot be loaded stops the run, whatever the
        # reason; the default goes on without it (a network failure retried later).
        if (strict := override_load_error(settings, "ML_FRONT_ROLE_MODEL_ID", exc)) is not None:
            raise strict from exc
        logger.warning(
            "Front-role classifier %s unavailable (%s); falling back to heuristics",
            model_id,
            exc,
        )
        from bibr.utils.transient import is_transient_network_error

        if is_transient_network_error(exc):
            return None
        clf = None
    with _CACHE_LOCK:
        _CACHE[key] = clf
    return _note_use(settings, clf)


def _note_use(
    settings: GlobalSettings, clf: FrontRoleClassifier | None
) -> FrontRoleClassifier | None:
    """Write an overridden classifier into the run's record (:mod:`bibr.utils.model_overrides`)."""
    if clf is not None:
        from bibr.utils.model_overrides import is_model_override, record_model_load

        path = getattr(clf, "path", None)
        if path is not None and is_model_override(settings, "ML_FRONT_ROLE_MODEL_ID"):
            record_model_load(settings, "ML_FRONT_ROLE_MODEL_ID", [path])
    return clf


def release_front_role_classifier(classifier: FrontRoleClassifier) -> None:
    """Drop the cache's ownership without unloading another pipeline's model."""
    with _CACHE_LOCK:
        for key in [key for key, value in _CACHE.items() if value is classifier]:
            del _CACHE[key]


def reset_front_role_cache() -> None:
    """Test hook: forget cached classifiers (and cached failures)."""
    with _CACHE_LOCK:
        _CACHE.clear()


__all__ = [
    "FrontRoleClassifier",
    "FrontRolePredictions",
    "RoleScores",
    "build_front_regions",
    "load_front_role_classifier",
    "reset_front_role_cache",
]
