"""What a JATS article declares beyond its text (export schema 12.6).

A publisher's JATS declares what a PDF does not print in a form a parser can
rely on: the article's type, its received, revised and accepted dates,
copyright, declared counts, statements of relevance, on the use of AI and on
open practices, subject terms (subject headings, research organisms, eLife's
assessment terms, Psychological Science's open-science badges), related
works (the article a correction corrects, the preprint, peer-review
reports), editors and reviewers, supplementary files, the peer-review
documents a publisher includes (PLOS, eLife) with their paragraphs, funders
with their Crossref Funder Registry DOIs, award numbers and recipients, and
the ROR IDs of affiliations.

:func:`read_declared` reads them from the ``<article>`` element into a
:class:`DeclaredData`, which :mod:`bibr.export.json_export` writes to the
12.6 keys. Peer-review documents are read from the ``<sub-article>``
elements, which the parser leaves out of the paper's own text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from bibr.input.jats_native import (
    _attr,
    _first_child,
    _flatten_excluding,
    _iter_children,
    _ln,
    _text,
    aff_text,
)

_DOI_RE = re.compile(r"10\.[0-9]{4,9}/[^\s\"<>]+")
_ORCID_ID_RE = re.compile(r"[0-9]{4}-[0-9]{4}-[0-9]{4}-[0-9]{3}[0-9X]")
_ROR_ID_RE = re.compile(r"0[a-z0-9]{6}[0-9]{2}$")

# Whole-heading patterns of the statements 12.6 adds; a heading that only
# mentions the words ("Significance of the effect") is not one.
_SIGNIFICANCE_RE = re.compile(
    r"^(statement of (relevance|significance)|(public )?significance statement|"
    r"(author )?impact statement|translational (relevance|significance))$"
)
_AI_RE = re.compile(
    r"^((use of )?(generative )?(ai|artificial intelligence)( statement| disclosure| use)?|"
    r"declaration of (generative )?ai.*|generative ai statement|"
    r"statement on (the use of )?(generative )?ai)$"
)
_OPEN_PRACTICES_RE = re.compile(
    r"^(open (science )?practices( statement)?|transparency and openness( promotion)?|"
    r"research transparency statement)$"
)

_RELATIONS = {
    "corrected-article": "corrects",
    "retracted-article": "retracts",
    "preprint": "preprint",
    "companion": "companion",
    "commentary-article": "comments_on",
    "commentary": "comments_on",
    "article-commented-on": "comments_on",
    "reply-to": "replies_to",
    "in-reply-to": "replies_to",
    "peer-review-report": "peer_review",
    "peer-reviewed-article": "peer_review",
    "object-of-concern": "expression_of_concern_for",
}

_BADGE_CODES = ("open-data", "open-materials", "prereg")

_FLOATS = frozenset(
    {"fig", "fig-group", "table-wrap", "table-wrap-group", "supplementary-material"}
)


@dataclass
class DeclaredData:
    """What :func:`read_declared` found; every list holds plain dicts with the
    columns of the matching 12.6 export table, without its primary key."""

    metadata: dict[str, Any] = field(default_factory=dict)
    subjects: list[dict[str, Any]] = field(default_factory=list)
    related: list[dict[str, Any]] = field(default_factory=list)
    contributors: list[dict[str, Any]] = field(default_factory=list)
    supplements: list[dict[str, Any]] = field(default_factory=list)
    reviews: list[dict[str, Any]] = field(default_factory=list)
    # one list of paragraphs per review, in the order of ``reviews``
    review_paragraphs: list[list[str]] = field(default_factory=list)
    # the input's award groups: funder, award numbers, Funder Registry DOI,
    # recipients (written to funding[]; named apart from the decided funding)
    awards: list[dict[str, Any]] = field(default_factory=list)
    # affiliation text as the parser builds it -> ROR ID (https URI)
    affiliation_ror: dict[str, str] = field(default_factory=dict)
    # one entry per reference, in reference-list order
    bib_relation: list[str | None] = field(default_factory=list)


def _squish(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _iter_desc(el, names: set[str], skip: frozenset[str] = frozenset()):
    """Descendants of *el* named in *names*, not inside a *skip* element."""
    for child in el:
        if not isinstance(getattr(child, "tag", None), str):
            continue
        ln = _ln(child)
        if ln in skip:
            continue
        if ln in names:
            yield child
        yield from _iter_desc(child, names, skip)


def _iter_paragraphs(el):
    """The ``<p>`` elements under *el*, without the ones nested in a ``<p>``
    and without the captions and notes of floats, which are no part of it."""
    for child in el:
        if not isinstance(getattr(child, "tag", None), str):
            continue
        if _ln(child) in _FLOATS:
            continue
        if _ln(child) == "p":
            yield child
        else:
            yield from _iter_paragraphs(child)


def _first_desc_named(el, names: set[str], skip: frozenset[str] = frozenset()):
    return next(_iter_desc(el, names, skip), None)


def _doi(*values: str | None) -> str | None:
    for value in values:
        if not value:
            continue
        hit = _DOI_RE.search(value)
        if hit:
            return hit.group(0).rstrip(".,;)").lower()
    return None


def _iso_date(el) -> str | None:
    """A JATS ``<date>`` or ``<pub-date>`` as ISO 8601, as precise as given."""
    if el is None:
        return None
    year = _text(_first_child(el, "year"))
    if not re.fullmatch(r"[0-9]{4}", year or ""):
        iso = _attr(el, "iso-8601-date") or ""
        hit = re.match(r"[0-9]{4}(-[0-9]{2}(-[0-9]{2})?)?", iso)
        return hit.group(0) if hit else None
    try:
        month = int(_text(_first_child(el, "month")))
    except ValueError:
        return year
    if not 1 <= month <= 12:
        return year
    try:
        day = int(_text(_first_child(el, "day")))
    except ValueError:
        return f"{year}-{month:02d}"
    return f"{year}-{month:02d}-{day:02d}" if 1 <= day <= 31 else f"{year}-{month:02d}"


def _int(value: str | None) -> int | None:
    digits = re.sub(r"[^0-9]", "", value or "")
    return int(digits) if digits else None


def _heading(el) -> str:
    """The title, label or caption title an element is introduced by."""
    for name in ("title", "label"):
        child = _first_child(el, name)
        if child is not None and _squish(_text(child)):
            return _squish(_text(child))
    caption = _first_child(el, "caption")
    if caption is not None:
        title = _first_child(caption, "title")
        if title is not None:
            return _squish(_text(title))
        p = _first_child(caption, "p")
        if p is not None:
            return _squish(_text(p))
    return ""


def _body_text(el) -> str:
    """An element's paragraphs as one text, without its heading."""
    paragraphs = [
        _squish(_text(p))
        for p in _iter_desc(el, {"p"}, skip=frozenset({"caption", "title", "label"}))
    ]
    text = " ".join(p for p in paragraphs if p)
    if text:
        return text
    parts = [
        _squish(_text(child))
        for child in el
        if isinstance(getattr(child, "tag", None), str)
        and _ln(child) not in {"title", "label", "caption"}
    ]
    return " ".join(p for p in parts if p)


def _statement_key(heading: str) -> str | None:
    t = re.sub(r"[^\w\s)]+$", "", heading.lower()).strip()
    t = re.sub(r"\s+", " ", t)
    if _SIGNIFICANCE_RE.match(t):
        return "significance_statement"
    if _AI_RE.match(t):
        return "ai_statement"
    if _OPEN_PRACTICES_RE.match(t):
        return "open_practices_statement"
    return None


def _person(contrib) -> dict[str, Any]:
    name = _first_desc_named(contrib, {"name", "string-name"}, skip=frozenset({"collab"}))
    given = family = None
    if name is not None:
        given = _squish(_text(_first_child(name, "given-names"))) or None
        family = _squish(_text(_first_child(name, "surname"))) or None
        if family is None and _ln(name) == "string-name":
            family = _squish(_text(name)) or None
    collab = _first_child(contrib, "collab")
    roles = [_squish(_text(r)) for r in _iter_children(contrib, "role")]
    roles = [r for r in roles if r]
    if not roles and _attr(contrib, "contrib-type"):
        roles = [re.sub(r"[_-]", " ", _attr(contrib, "contrib-type") or "")]
    orcid = None
    for cid in _iter_children(contrib, "contrib-id"):
        if (_attr(cid, "contrib-id-type") or "").lower() == "orcid":
            hit = _ORCID_ID_RE.search(_text(cid) or "")
            orcid = f"https://orcid.org/{hit.group(0)}" if hit else None
    aff = _first_desc_named(contrib, {"aff"})
    return {
        "given": given,
        "family": family,
        "literal": _squish(_text(collab)) or None if collab is not None else None,
        "orcid": orcid,
        "role": list(dict.fromkeys(roles)),
        "affiliation": aff_text(aff) if aff is not None else None,
    }


def _review_type(sub_article, title: str) -> str:
    article_type = (_attr(sub_article, "article-type") or "").lower()
    use = (_attr(sub_article, "specific-use") or "").lower()
    lowered = title.lower()
    if use == "acceptance-letter" or "acceptance letter" in lowered:
        return "acceptance_letter"
    # before decision letters: "Author response to Decision Letter 0"
    if article_type in {"author-comment", "reply", "author-response"} or (
        "author response" in lowered
    ):
        return "author_response"
    if (
        "decision" in use
        or article_type in {"decision-letter", "aggregated-review-documents"}
        or "decision letter" in lowered
    ):
        return "decision_letter"
    if article_type in {"referee-report", "reviewer-report"}:
        return "referee_report"
    if article_type == "editor-report":
        return "assessment" if "assessment" in lowered else "editor_report"
    return "other"


def read_declared(article) -> DeclaredData:
    """Read what the JATS ``<article>`` element declares beyond its text."""
    out = DeclaredData()
    front = _first_child(article, "front")
    meta = _first_child(front, "article-meta") if front is not None else None
    if meta is None:
        return out
    not_reviews = frozenset({"sub-article", "response"})

    # metadata ----
    md: dict[str, Any] = {}
    article_type = (_attr(article, "article-type") or "").strip().lower()
    md["article_type"] = article_type or None
    history = _first_child(meta, "history")
    dates = list(_iter_children(history, "date")) if history is not None else []

    def date_of(*types: str) -> str | None:
        found = [d for d in dates if (_attr(d, "date-type") or "").lower() in types]
        return _iso_date(found[-1]) if found else None

    md["received_date"] = date_of("received")
    md["revised_date"] = date_of("rev-recd", "revised")
    md["accepted_date"] = date_of("accepted")
    permissions = _first_child(meta, "permissions")
    if permissions is not None:
        md["copyright_statement"] = (
            _squish(_text(_first_child(permissions, "copyright-statement"))) or None
        )
        md["copyright_holder"] = (
            _squish(_text(_first_child(permissions, "copyright-holder"))) or None
        )
        md["copyright_year"] = _int(_text(_first_child(permissions, "copyright-year")))
    counts = _first_child(meta, "counts")
    for key, name in (
        ("word_count", "word-count"),
        ("figure_count", "fig-count"),
        ("table_count", "table-count"),
        ("ref_count", "ref-count"),
        ("page_count", "page-count"),
    ):
        el = _first_child(counts, name) if counts is not None else None
        md[key] = _int(_attr(el, "count") or _text(el)) if el is not None else None
    for el in _iter_desc(article, {"sec", "notes", "fn", "boxed-text"}, skip=not_reviews):
        key = _statement_key(_heading(el))
        if key and not md.get(key):
            md[key] = _body_text(el) or None
    for cm in _iter_desc(meta, {"custom-meta"}):
        key = _statement_key(_squish(_text(_first_child(cm, "meta-name"))))
        if key and not md.get(key):
            md[key] = _squish(_text(_first_child(cm, "meta-value"))) or None
    out.metadata = {k: v for k, v in md.items() if v is not None}

    # subject terms ----
    categories = _first_child(meta, "article-categories")
    if categories is not None:
        for group in _iter_desc(categories, {"subj-group"}):
            scheme = (_attr(group, "subj-group-type") or "heading").lower()
            for subject in _iter_children(group, "subject"):
                term = _squish(_text(subject))
                if term:
                    out.subjects.append({"scheme": scheme, "term": term, "code": None})
            for compound in _iter_children(group, "compound-subject"):
                parts = {
                    (_attr(p, "content-type") or ""): _squish(_text(p))
                    for p in _iter_children(compound, "compound-subject-part")
                }
                code = parts.get("code") or None
                term = parts.get("label") or code
                badge = scheme == "article-features" and (code or "").startswith(_BADGE_CODES)
                if term:
                    out.subjects.append(
                        {
                            "scheme": "open-science-badge" if badge else scheme,
                            "term": term,
                            "code": code,
                        }
                    )
    groups = [g for g in _iter_desc(meta, {"kwd-group"}) if _attr(g, "kwd-group-type")]
    groups += [
        g
        for sub in _iter_desc(article, {"sub-article"})
        for g in _iter_desc(sub, {"kwd-group"})
        if (_attr(g, "kwd-group-type") or "") in {"claim-importance", "evidence-strength"}
    ]
    for group in groups:
        kind = (_attr(group, "kwd-group-type") or "").lower()
        if kind in {"author", "author-keywords", "author-generated", "abbreviations"}:
            continue
        scheme = {
            "claim-importance": "assessment-importance",
            "evidence-strength": "assessment-strength",
        }.get(kind, kind)
        for kwd in _iter_children(group, "kwd"):
            term = _squish(_text(kwd))
            if term:
                out.subjects.append({"scheme": scheme, "term": term, "code": None})

    # related works ----
    seen: set[tuple] = set()

    def add_related(relation: str, doi: str | None, url: str | None, title: str | None) -> None:
        key = (relation, doi, url)
        if key in seen:
            return
        seen.add(key)
        out.related.append({"relation": relation, "doi": doi, "url": url, "title": title})

    for el in list(_iter_children(meta, "related-article")) + list(
        _iter_children(meta, "related-object")
    ):
        href = _attr(el, "href")
        kind = (
            _attr(el, "related-article-type") or _attr(el, "source-type") or _attr(el, "link-type")
        )
        title_el = _first_desc_named(el, {"article-title"})
        add_related(
            _RELATIONS.get((kind or "").lower(), "other"),
            _doi(href, _attr(el, "object-id"), _text(el)),
            href if href and href.startswith(("http://", "https://")) else None,
            _squish(_text(title_el)) or None if title_el is not None else None,
        )
    pub_history = _first_child(meta, "pub-history")
    for event in _iter_children(pub_history, "event") if pub_history is not None else []:
        for uri in _iter_children(event, "self-uri"):
            if (_attr(uri, "content-type") or "") in {"preprint", "reviewed-preprint"}:
                href = _attr(uri, "href")
                add_related(
                    "preprint",
                    _doi(href),
                    href if href and href.startswith(("http://", "https://")) else None,
                    None,
                )

    # contributors who are not authors ----
    def add_contributor(person: dict[str, Any]) -> int:
        if person["family"]:
            for position, known in enumerate(out.contributors, start=1):
                if known["family"] == person["family"] and known["given"] == person["given"]:
                    known["role"] = list(dict.fromkeys(known["role"] + person["role"]))
                    return position
        out.contributors.append(person)
        return len(out.contributors)

    for group in _iter_children(meta, "contrib-group"):
        for contrib in _iter_children(group, "contrib"):
            kind = (_attr(contrib, "contrib-type") or "").lower()
            if kind and kind != "author":
                add_contributor(_person(contrib))
    notes = _first_child(meta, "author-notes")
    for fn in _iter_children(notes, "fn") if notes is not None else []:
        if _attr(fn, "custom-type") or (_attr(fn, "fn-type") or "") == "edited-by":
            text = _squish(_text(fn))
            role = "Reviewer" if text.lower().startswith("reviewed by") else "Editor"
            out.contributors.append(
                {
                    "given": None,
                    "family": None,
                    "literal": re.sub(r"^[^:]*:\s*", "", text) or None,
                    "orcid": None,
                    "role": [role],
                    "affiliation": None,
                }
            )

    # peer reviews ----
    for sub in _iter_desc(article, {"sub-article", "response"}):
        # an lxml element without children is falsy: test for None
        stub = _first_child(sub, "front-stub")
        if stub is None:
            stub = _first_child(sub, "front")
        title_el = _first_desc_named(stub, {"article-title"}) if stub is not None else None
        title = _squish(_text(title_el)) if title_el is not None else ""
        review_type = _review_type(sub, title)
        hit = re.search(r"decision letter\s*([0-9]+)", title.lower())
        date = None
        if stub is not None:
            date = _iso_date(_first_desc_named(stub, {"pub-date"}))
        if date is None:
            for nc in _iter_desc(sub, {"named-content"}):
                if (_attr(nc, "content-type") or "") in {"letter-date", "author-response-date"}:
                    try:
                        date = datetime.strptime(_squish(_text(nc)), "%d %b %Y").strftime(
                            "%Y-%m-%d"
                        )
                    except ValueError:
                        date = None
                    break
        ids: list[int] = []
        if stub is not None and review_type != "author_response":
            # the review's own people (eLife marks a review's reviewers as
            # its authors); an author response is by the paper's authors
            for contrib in _iter_desc(stub, {"contrib"}):
                ids.append(add_contributor(_person(contrib)))
        doi = None
        if stub is not None:
            for aid in _iter_children(stub, "article-id"):
                if (_attr(aid, "pub-id-type") or "") == "doi":
                    doi = _doi(_text(aid))
        body = _first_child(sub, "body")
        paragraphs = []
        if body is not None:
            paragraphs = [_squish(_text(p)) for p in _iter_paragraphs(body)]
        out.reviews.append(
            {
                "review_type": review_type,
                "title": title or None,
                "round": int(hit.group(1)) + 1 if hit else None,
                "date": date,
                "doi": doi,
                "url": None,
                "contributor_ids": ids,
            }
        )
        out.review_paragraphs.append([p for p in paragraphs if p])
    for related in out.related:
        if related["relation"] == "peer_review":
            out.reviews.append(
                {
                    "review_type": "other",
                    "title": related["title"],
                    "round": None,
                    "date": None,
                    "doi": related["doi"],
                    "url": related["url"],
                    "contributor_ids": [],
                }
            )
            out.review_paragraphs.append([])

    # supplementary files ----
    for supp in _iter_desc(article, {"supplementary-material"}, skip=not_reviews):
        media = _first_desc_named(supp, {"media", "inline-supplementary-material"})
        href = _attr(supp, "href") or (_attr(media, "href") if media is not None else None)
        mimetype = _attr(supp, "mimetype") or (
            _attr(media, "mimetype") if media is not None else None
        )
        subtype = _attr(supp, "mime-subtype") or (
            _attr(media, "mime-subtype") if media is not None else None
        )
        caption = _first_child(supp, "caption")
        object_id = None
        for oid in _iter_desc(supp, {"object-id"}):
            if (_attr(oid, "pub-id-type") or "") == "doi":
                object_id = _text(oid)
        is_url = bool(href and href.startswith(("http://", "https://")))
        out.supplements.append(
            {
                "label": _squish(_text(_first_child(supp, "label"))) or None,
                "caption": _squish(_text(caption)) or None if caption is not None else None,
                "doi": _doi(object_id, href),
                "url": href if is_url else None,
                "file_name": (href.split("?")[0].rstrip("/").rsplit("/", 1)[-1] or None)
                if href
                else None,
                "media_type": f"{mimetype}/{subtype}" if mimetype and subtype else None,
            }
        )

    # funding ----
    for funding_group in _iter_children(meta, "funding-group"):
        for award in _iter_children(funding_group, "award-group"):
            source = _first_child(award, "funding-source")
            if source is None:
                continue
            institution = _first_desc_named(source, {"institution"})
            ids_text = [_text(i) for i in _iter_desc(source, {"institution-id"})]
            if institution is not None:
                funder = _squish(_text(institution))
            else:
                funder = _squish(_flatten_excluding(source, {"institution-id"}))
            if not funder:
                continue
            funder_doi = _doi(*ids_text, _attr(source, "href"))
            if funder_doi and not funder_doi.startswith("10.13039/"):
                funder_doi = None
            recipients = []
            for recipient in _iter_children(award, "principal-award-recipient"):
                name = _first_desc_named(recipient, {"name", "string-name"})
                if name is None:
                    recipients.append(_squish(_text(recipient)))
                else:
                    recipients.append(
                        " ".join(
                            p
                            for p in (
                                _squish(_text(_first_child(name, "given-names"))),
                                _squish(_text(_first_child(name, "surname"))),
                            )
                            if p
                        )
                    )
            out.awards.append(
                {
                    "funder": funder,
                    "award_ids": [
                        _squish(_text(a))
                        for a in _iter_children(award, "award-id")
                        if _squish(_text(a))
                    ],
                    "funder_doi": funder_doi,
                    "recipients": [r for r in recipients if r],
                }
            )

    # affiliation ROR IDs, references marked as the paper's own data ----
    for aff in _iter_desc(article, {"aff"}, skip=not_reviews | {"ref-list"}):
        for iid in _iter_desc(aff, {"institution-id"}):
            if (_attr(iid, "institution-id-type") or "").lower() == "ror":
                ror = re.sub(r"^(https?://)?(www\.)?ror\.org/", "", _squish(_text(iid)))
                if _ROR_ID_RE.match(ror):
                    out.affiliation_ror[aff_text(aff)] = f"https://ror.org/{ror}"
    for ref in _iter_desc(article, {"ref"}, skip=not_reviews):
        uses = " ".join(
            (_attr(el, "specific-use") or "").lower()
            for el in ref.iter()
            if _attr(el, "specific-use")
        )
        out.bib_relation.append(
            "supplements" if "issupplementedby" in uses or "is-supplemented-by" in uses else None
        )
    return out
