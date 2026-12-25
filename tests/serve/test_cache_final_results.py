"""Serve caches only final results.

A result shaped by a failure a retry could avoid (a timed-out enrichment, a
failed LLM call, a blocking issue) used to be cached for the full TTL, so every
later request for the same PDF got the degraded export back.
"""

import pytest

from bibr.pipeline.context import RunConfig

pytest.importorskip("fastapi")  # the serve extra

from bibr.serve.deployments.pipeline import BibrPipelineAPI, _is_final_result  # noqa: E402
from tests.serve.test_cache_singleflight import _inputs, _MemoryCache  # noqa: E402


def _payload(**extraction) -> dict:
    return {"paper_id": "p", "source": {"file_name": "paper.pdf"}, "extraction": extraction}


class _SequencePipeline:
    def __init__(self, results):
        self._config = RunConfig()
        self._results = list(results)
        self.calls = 0

    async def process_file(self, filename, paper_id, content, config):  # noqa: ARG002
        self.calls += 1
        return self._results.pop(0)


_CLEAN = _payload(warnings=[])


@pytest.mark.parametrize("code", ["CROSSREF_ENRICHMENT_FAILED", "OCR_SPECIALIST_FAILED"])
async def test_degraded_result_is_not_cached_and_the_next_request_reruns(tmp_path, code):
    api = BibrPipelineAPI(upload_root=tmp_path)
    degraded = _payload(warnings=[{"code": code, "message": "Temporary failure"}])
    pipeline = _SequencePipeline([degraded, _CLEAN, _CLEAN])
    cache = _MemoryCache()
    api._pipeline, api._cache, api._cache_inited, api._inflight_sem = pipeline, cache, True, None

    first = await api.predict(_inputs())
    second = await api.predict(_inputs())
    third = await api.predict(_inputs())

    assert first["paper_json"]["extraction"]["warnings"]
    assert second["paper_json"]["extraction"]["warnings"] == []
    assert third["paper_json"]["extraction"]["warnings"] == []
    # The degraded run was not cached; the clean one was, and served the third.
    assert pipeline.calls == 2
    assert cache.set_calls == 1


@pytest.mark.parametrize(
    ("payload", "final"),
    [
        (_CLEAN, True),
        (_payload(), True),
        ({"paper_id": "p"}, True),
        (_payload(warnings=[{"code": "LOW_TEXT_QUALITY", "message": "m"}]), True),
        (_payload(warnings=[{"code": "OCR_REGION_FAILED", "message": "m"}]), False),
        # Text read from a scan's layer during an OCR outage; OCR may answer next time.
        (_payload(warnings=[{"code": "OCR_TEXT_LAYER_FALLBACK", "message": "m"}]), False),
        (_payload(warnings=[{"code": "CITATION_LLM_FAILED", "message": "m"}]), False),
        # A fast run is what it is: asking again gives the same export.
        (_payload(warnings=[{"code": "LLM_SKIPPED", "message": "m"}]), True),
        (_payload(warnings=[{"code": "FRONT_TAGGER_FLAGGED", "message": "m"}]), True),
        (_payload(warnings=[{"code": "FRONT_MATTER_NOT_READ", "message": "m"}]), True),
        # A tagger that did not load may load on the next request.
        (_payload(warnings=[{"code": "FRONT_TAGGER_UNAVAILABLE", "message": "m"}]), False),
        # A trained classifier that did not answer a fast run (nothing took over) may answer
        # the next time. Where an LLM tier took over, the same outage is a final answer.
        (_payload(warnings=[{"code": "SECTION_CLASSIFIER_FAILED", "message": "m"}]), False),
        (_payload(warnings=[{"code": "PAPER_CLASSIFICATION_FAILED", "message": "m"}]), False),
        (_payload(warnings=[{"code": "SECTION_CLASSIFIER_DEGRADED", "message": "m"}]), True),
        (_payload(warnings=[{"code": "PAPER_CLASSIFIER_DEGRADED", "message": "m"}]), True),
        (
            _payload(
                validation={
                    "promotable": False,
                    "issues": [{"code": "VAL_METADATA_FIELD_FAILED", "blocking": True}],
                }
            ),
            False,
        ),
        (
            _payload(
                validation={
                    "promotable": False,
                    "issues": [{"code": "VAL_REFERENCES_INCOMPLETE", "blocking": True}],
                }
            ),
            False,
        ),
        # A front-matter abstention is a decision the same input makes again.
        (
            _payload(
                validation={
                    "promotable": False,
                    "issues": [{"code": "VAL_METADATA_MULTI_ITEM", "blocking": True}],
                }
            ),
            True,
        ),
        (_payload(validation={"promotable": True, "issues": []}), True),
        (_payload(enrichment={"complete": False, "refs_enriched": 1, "refs_total": 3}), False),
        # A failed field is not final through the warning or issue that failed
        # it; a deterministic failure fails the same way on the next run.
        (
            _payload(
                warnings=[{"code": "REF_SEG_FAILED", "message": "m"}],
                fields={"bib": {"state": "failed", "source": None, "issues": ["REF_SEG_FAILED"]}},
            ),
            True,
        ),
        (_payload(fields={"title": {"state": "absent", "source": None, "issues": []}}), True),
    ],
)
def test_final_result_rule(payload, final):
    assert _is_final_result(payload) is final
