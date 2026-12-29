"""The author for correspondence named under a label at the end. Every name is invented."""

from __future__ import annotations

import pytest

from bibr.front_tagger.assemble import TaggedFrontMatter
from bibr.front_tagger.contact_label import _EMAIL_RE, with_labelled_contact
from bibr.schemas import AuthorLLM, AuthorsLLM

from .helpers import regions

ADDRESS = (
    "Klinik für Innere Medizin, Universitätsklinikum Musterstadt\nHauptstr. 1, 12345 Musterstadt"
)
EMAIL = "g.keller@example.de"


def _tagged(*authors, **more):
    people = [AuthorLLM(given=given, family=family, **more) for given, family in authors]
    return TaggedFrontMatter(title_keywords=None, byline=AuthorsLLM(authors=people))


def _corresponding(result):
    return [(a.given, a.family, a.email) for a in result.byline.authors if a.corresponding]


@pytest.mark.parametrize(
    "rows",
    [
        # On rows of their own, with the name as a heading, or in one region.
        [
            ("paragraph_title", "Korrespondenzadresse"),
            ("text", f"Prof. Dr. med. G. Keller\n{ADDRESS}\n{EMAIL}"),
        ],
        [
            ("paragraph_title", "Korrespondenzadresse"),
            ("paragraph_title", "PD Dr. Gerda Keller, MBA"),
            ("text", f"{ADDRESS}\n{EMAIL}"),
        ],
        [("text", f"Korrespondenzadresse:\nGerda Keller\n{ADDRESS}\n{EMAIL}")],
    ],
)
def test_the_name_below_the_label(rows):
    result = with_labelled_contact(
        regions(*rows, page=7), _tagged(("Anna", "Maus"), ("Gerda", "Keller"))
    )

    assert _corresponding(result) == [("Gerda", "Keller", EMAIL)]


@pytest.mark.parametrize(
    "authors",
    [
        [("Anna", "Maus"), ("Paul", "Keller")],  # Another first name.
        [("Gerda", "Keller"), ("Gustav", "Keller")],  # Either of the two.
        [("Anna", "Maus"), ("Paul", "Kell")],
    ],
)
def test_a_name_that_is_not_one_of_the_authors(authors):
    rows = [
        ("paragraph_title", "Korrespondenzadresse"),
        ("text", f"Dr. G. Keller\n{ADDRESS}\n{EMAIL}"),
    ]
    tagged = _tagged(*authors)

    assert with_labelled_contact(regions(*rows), tagged) is tagged


def test_a_label_in_a_sentence_and_a_marked_author_change_nothing():
    rows = [("text", f"Die Korrespondenzadresse steht am Ende.\nDr. G. Keller\n{EMAIL}")]
    tagged = _tagged(("Anna", "Maus"), ("Gerda", "Keller"))
    assert with_labelled_contact(regions(*rows), tagged) is tagged

    rows = [("paragraph_title", "Korrespondenzadresse"), ("text", f"Dr. G. Keller\n{EMAIL}")]
    tagged.byline.authors[0].corresponding = True
    assert with_labelled_contact(regions(*rows), tagged) is tagged


def test_an_address_read_before_is_kept():
    rows = [("paragraph_title", "Korrespondenzadresse"), ("text", f"Dr. G. Keller\n{EMAIL}")]
    tagged = _tagged(("Gerda", "Keller"), email="keller@example.org")

    assert _corresponding(with_labelled_contact(regions(*rows), tagged)) == [
        ("Gerda", "Keller", "keller@example.org")
    ]


def test_a_long_word_is_searched_for_an_address_in_no_time():
    # Minutes when each of its letters starts a search of its own.
    assert _EMAIL_RE.search("reeds." * 50_000) is None
    assert _EMAIL_RE.search(f"{'reeds.' * 50_000} ana.ruiz@mail.example.org")[0] == (
        "ana.ruiz@mail.example.org"
    )


def test_after_disclosure_cover_routes_through_with_labelled_contact_on_article_window():
    """Disclosure-cover article window must still run with_labelled_contact (article only)."""
    from bibr.extract.front_role_features import FrontRegion
    from bibr.front_tagger.runtime import tag_front_matter

    from .helpers import label

    title = "Longitudinal Outcomes of Sleep Consolidation in Adults"
    abstract = (
        "This study investigates longitudinal sleep consolidation across forty adult "
        "participants measured over three consecutive laboratory nights."
    )
    cover_regions = [
        FrontRegion(
            page=0,
            index=0,
            label="text",
            text=f"Disclosures of Potential Conflicts of Interest: {title}",
            x0=0.1,
            y0=0.08,
            x1=0.9,
            y1=0.14,
        ),
        # Decoy contact label on the disclosure cover itself must be ignored.
        FrontRegion(
            page=0,
            index=1,
            label="text",
            text="Korrespondenzadresse:\nAnna Maus\ndecoy@cover.example",
            x0=0.1,
            y0=0.20,
            x1=0.9,
            y1=0.30,
        ),
        FrontRegion(
            page=1,
            index=0,
            label="doc_title",
            text=title,
            x0=0.1,
            y0=0.10,
            x1=0.9,
            y1=0.16,
        ),
        FrontRegion(
            page=1,
            index=1,
            label="text",
            text="Consulting: Example Pharma Inc.",
            x0=0.1,
            y0=0.20,
            x1=0.9,
            y1=0.25,
        ),
        FrontRegion(
            page=1,
            index=2,
            label="text",
            text="Research funding: Example Foundation",
            x0=0.1,
            y0=0.26,
            x1=0.9,
            y1=0.31,
        ),
        FrontRegion(
            page=2,
            index=0,
            label="text",
            text="Anna Maus1, Gerda Keller2",
            x0=0.1,
            y0=0.10,
            x1=0.9,
            y1=0.15,
        ),
        FrontRegion(
            page=2,
            index=1,
            label="text",
            text="1 Dept of Psychology, Example University",
            x0=0.1,
            y0=0.16,
            x1=0.9,
            y1=0.21,
        ),
        FrontRegion(
            page=2,
            index=2,
            label="text",
            text="2 Clinic of Medicine, Musterstadt",
            x0=0.1,
            y0=0.22,
            x1=0.9,
            y1=0.27,
        ),
        FrontRegion(
            page=2,
            index=3,
            label="abstract",
            text=f"Abstract. {abstract}",
            x0=0.1,
            y0=0.30,
            x1=0.9,
            y1=0.50,
        ),
        FrontRegion(
            page=3,
            index=0,
            label="paragraph_title",
            text="Korrespondenzadresse",
            x0=0.1,
            y0=0.60,
            x1=0.9,
            y1=0.64,
        ),
        FrontRegion(
            page=3,
            index=1,
            label="text",
            text=f"Prof. Dr. Gerda Keller\n{ADDRESS}\n{EMAIL}",
            x0=0.1,
            y0=0.65,
            x1=0.9,
            y1=0.78,
        ),
    ]

    class _FakeDisclosureTagger:
        def tag(self, inp):
            tags = label(
                inp,
                ("TITLE", title),
                ("GIVEN", "Anna"),
                ("FAMILY", "Maus"),
                ("GIVEN", "Gerda"),
                ("FAMILY", "Keller"),
                ("ABSTRACT", abstract),
            )
            return tags, [0.99] * len(tags)

    result = tag_front_matter(
        _FakeDisclosureTagger(), cover_regions, first_page_index=0, rules=True
    )

    assert result.disclosure_cover is True
    assert _corresponding(result) == [("Gerda", "Keller", EMAIL)]
