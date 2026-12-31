"""A printed arXiv number reaches ``bib[].arxiv`` whatever the parser tagged. Texts are invented."""

from __future__ import annotations

import pytest

from bibr.extract.ref_extractor import _arxiv_id_from_segment, _finalize_reference_fields


@pytest.mark.parametrize(
    ("segment", "expected"),
    [
        ("Atil, B. (2025). Stable settings. Preprint, arXiv:2408.04667.", "2408.04667"),
        ("Vlin, J. (2018). Deep trees. arXiv preprint arXiv:1810.04805.", "1810.04805"),
        ("Smith, A. (2023). A title. arXiv preprint arxiv: 2301.07597, 2023.", "2301.07597"),
        ("Smith, A. A title. arXiv 2301.07597 (2023).", "2301.07597"),
        ("Kingham, D. A method. CoRR, abs/1412.6980, 2014.", "1412.6980"),
        ("Karim, A. Explanations. ArXiv, abs/1905.11190, 2020b.", "1905.11190"),
        ("Hen, M. 2023. Music videos. ArXiv preprint, abs/2309.00347.", "2309.00347"),
        ("Hint, G. Knowledge, 2015. URL https://arxiv.org/abs/1503.02531.", "1503.02531"),
        ("Doe, J. A survey. URL https: //arxiv.org/pdf/2407.06204v2.pdf", "2407.06204v2"),
        ("Roe, R. (2022). A model. https://doi.org/10.48550/arXiv.2211.06030", "2211.06030"),
        ("Witt, E. String theory. arXiv:hep-th/9503124 (1995).", "hep-th/9503124"),
        ("Lee, K. (2021). doi:10.1016/j.ipm.2022.103248, arXiv:2211.06030 [cs]", "2211.06030"),
        # The same number twice, once with its version.
        ("Kay, P. arXiv:2306.02308. https://arxiv.org/abs/2306.02308v1", "2306.02308"),
        # No number, a number of something else, or two references run together.
        ("Smith, A. (2020). Something about arXiv preprints. Journal, 3, 1-2.", None),
        ("Smith, A. (2020). Notes on arXiv. 2020.12345 pages. Journal.", None),
        ("A. arXiv:2101.00001. B. arXiv:2101.00002.", None),
        (None, None),
    ],
)
def test_the_arxiv_number_a_reference_prints(segment, expected):
    assert _arxiv_id_from_segment(segment) == expected


def test_a_missing_arxiv_number_is_filled_and_a_parsed_one_stays():
    segment = "Chen, M. (2021). Models trained on code. Preprint, arXiv:2107.03374."

    filled = _finalize_reference_fields({"title": "Models", "arxiv": None}, segment)
    kept = _finalize_reference_fields({"title": "Models", "arxiv": "2107.03374v1"}, segment)

    assert (filled["arxiv"], kept["arxiv"]) == ("2107.03374", "2107.03374v1")
