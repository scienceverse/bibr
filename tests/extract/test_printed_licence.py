"""The licence a paper prints for itself (bibr.extract.printed_licence)."""

import pytest

from bibr.extract.printed_licence import read_printed_licence

BODY = {"label": "text", "content": "We asked 40 people to sort the cards twice."}


def _read(text, *, page=1, pages=8, links=None, label="text"):
    paper = [[BODY] for _ in range(pages)]
    paper[page - 1] = [BODY, {"label": label, "content": text}]
    return read_printed_licence(paper, links)


@pytest.mark.parametrize(
    ("text", "licence"),
    [
        (
            "This is an open access article under the terms of the Creative Commons Attribution "
            "License, which permits use, distribution and reproduction in any medium, provided the "
            "original work is properly cited.",
            "CC BY",
        ),
        (
            "This is an open access article under the terms of the Creative Commons "
            "Attribution\u2010NonCommercial\u2010NoDerivs License, which permits use and "
            "distribution in any medium.",
            "CC BY-NC-ND",
        ),
        (
            "Open Access This article is licensed under a Creative Commons "
            "Attribution-NonCommercial-NoDerivatives 4.0 International License, which permits any "
            "non-commercial use.",
            "CC BY-NC-ND 4.0",
        ),
        (
            "© 2026 The Authors. Published by Example Ltd. This is an open access article under the "
            "CC BY-NC license (http://creativecommons.org/licenses/by-nc/4.0/).",
            "CC BY-NC 4.0",
        ),
        (
            "Copyright: © 2026 by the authors. Licensee Example, Basel. This article is an open "
            "access article distributed under the terms and conditions of the Creative Commons "
            "Attribution (CC BY) license (https://creativecommons.org/licenses/by/4.0/).",
            "CC BY 4.0",
        ),
        (
            "Copyright © 2026 The Authors, some rights reserved; exclusive licensee Example. "
            "Distributed under a Creative Commons Attribution NonCommercial License 4.0 (CC BY-NC).",
            "CC BY-NC 4.0",
        ),
        (
            "This work is published and licensed by Example Press Limited. The full terms of this "
            "license are available at https://www.example.com/terms.php and incorporate the Creative "
            "Commons Attribution \u2013 Non Commercial (unported, v4.0) License "
            "(http://creativecommons.org/licenses/by-nc/4.0/).",
            "CC BY-NC 4.0",
        ),
        (
            "This is an open access article published by Example under the terms of the Creative "
            "Commons Attribution-NonDerivative-NonCommercial-License, permitting copying.",
            "CC BY-NC-ND",
        ),
        ("Re-use permitted under CC BY-NC. No commercial re-use.", "CC BY-NC"),
        ("Copyright 2026 A. Kell. Distributed under Creative Commons CC-BY 4.0", "CC BY 4.0"),
        (
            "This content is licensed\nunder a Creative Commons\nAttribution 4.0 International "
            "License.",
            "CC BY 4.0",
        ),
        (
            "It is made available under a CC-BY-NC-ND 4.0 International license.",
            "CC BY-NC-ND 4.0",
        ),
        (
            "This is an open access article, free of all copyright, and may be used by anyone. The "
            "work is made available under the Creative Commons CC0 public domain dedication.",
            "CC0 1.0",
        ),
    ],
)
def test_the_licence_of_the_paper(text, licence):
    assert _read(text) == licence
    assert _read(text, page=8) == licence


@pytest.mark.parametrize(
    "text",
    [
        "All data sets and the codebook are available to reuse under a Creative Commons CC0 license.",
        "Data and code are available on OSF under a CC BY 4.0 license.",
        "Images are reproduced from Kell et al. (2018) under a Creative Commons Attribution licence.",
        "This figure is adapted from Kell (2023) under the CC BY 4.0 license.",
        "This article uses images that are available under a CC BY-SA 2.0 license.",
        "Republished from a drawing service under a CC BY license, with permission.",
        "Map data © OpenStreetMap contributors, CC BY-SA 2.0.",
        "For the purpose of open access, the author has applied a CC BY public copyright licence to "
        "any Author Accepted Manuscript version arising from this submission.",
        "World Health Organization. Global report. Geneva; 2018. Licence: CC BY-NC-SA 3.0 IGO.",
        "Performed the experiments: YT CC BY YW.",
        "This article is published under licence to Example Ltd.",
        "The images or other third party material in this article are included in the article's "
        "Creative Commons licence, unless a credit line to the material says otherwise.",
    ],
)
def test_a_licence_of_something_else(text):
    assert _read(text) is None


def test_the_licence_of_the_data_behind_that_of_the_paper():
    text = (
        "This is an Open Access article distributed under the terms of the Creative Commons "
        "Attribution License (http://creativecommons.org/licenses/by/2.0), which permits unrestricted "
        "use. The Creative Commons Public Domain Dedication waiver "
        "(http://creativecommons.org/publicdomain/zero/1.0/) applies to the data made available in "
        "this article."
    )
    assert _read(text) == "CC BY 2.0"


def test_a_rights_line_on_a_page_in_the_middle_can_belong_to_a_figure():
    line = "© 2019 A. Kell, CC BY-SA 2.0"
    assert _read(line, page=1) == "CC BY-SA 2.0"
    assert _read(line, page=5) is None


def test_captions_and_references_are_not_read():
    text = "This work is licensed under CC BY 4.0."
    assert _read(text) == "CC BY 4.0"
    assert _read(text, label="figure_title") is None
    assert _read(text, label="reference_content") is None


class TestLinks:
    TEXT = "This is an open access article under the terms of the Creative Commons Attribution License."

    @staticmethod
    def _link(uri, page=1):
        return {"page": page, "bbox": [0, 0, 1, 1], "uri": uri}

    def test_the_link_gives_the_version(self):
        links = [self._link("http://creativecommons.org/licenses/by/4.0/")]
        assert _read(self.TEXT, links=links) == "CC BY 4.0"

    def test_a_link_to_another_licence_gives_none(self):
        links = [self._link("http://creativecommons.org/licenses/by-sa/2.0/", page=5)]
        assert _read(self.TEXT, links=links) == "CC BY"

    def test_two_versions_give_none(self):
        links = [self._link(f"http://creativecommons.org/licenses/by/{v}/") for v in ("3.0", "4.0")]
        assert _read(self.TEXT, links=links) == "CC BY"

    def test_a_badge_on_the_first_page(self):
        uri = "https://creativecommons.org/licenses/by/4.0/legalcode"
        assert _read("Published online: 3 May", links=[self._link(uri)]) == "CC BY 4.0"
        assert _read("Published online: 3 May", links=[self._link(uri, page=4)]) is None
