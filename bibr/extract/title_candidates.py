"""Title candidates other than the model's: printed rows that can stand in for it.

The model reads the selected front-matter record and returns a title; the rows
here are the alternatives the title decision
(:func:`bibr.extract.field_decisions.decide_title`) weighs against it or falls
back to: a selected-record title row, the layout-detected title, the row
printed directly above the byline, the first unclassified heading, and the
filters that keep journal furniture, generic article labels, bare section
headings and mastheads out. Nothing here writes the title.
"""

from __future__ import annotations

import difflib
import logging
import re
import unicodedata
from typing import TYPE_CHECKING

from bibr.extract.field_decisions import FieldCandidate
from bibr.validation import IssueSeverity, ValidationIssue

if TYPE_CHECKING:
    from bibr.extract.front_matter import FrontMatterCandidate

logger = logging.getLogger(__name__)

# Layout doc_title vs LLM title reconciliation (masthead guard). A journal /
# publisher name shorter than this is too generic to treat a match as a
# masthead signal.
_MASTHEAD_MIN_NAME_CHARS = 6
# detected_title fuzzy ratio at/above which it "is" the journal/publisher name.
_MASTHEAD_NAME_RATIO = 0.90
# detected vs LLM title ratio at/above which they agree (keep the verbatim
# layout title even on a masthead match — avoids overriding when the LLM merely
# paraphrased a genuine title).
_TITLE_AGREE_RATIO = 0.85
# Use a narrow masthead grammar: a URL or ISSN is stronger page-furniture evidence than a volume
# label or bare DOI.
_MASTHEAD_MARKER_RE = re.compile(r"https?://|www\.|ISSN\s*\d{4}", re.IGNORECASE)
# These words can distinguish a notice or response from the original work,
# even if they occur again as ordinary words within the cited title.
_NOTICE_OR_RESPONSE_RE = re.compile(
    r"\b(?:correction|retraction|corrigendum|erratum|response|reply|rebuttal|comment(?:ary)?)\b",
    re.IGNORECASE,
)


def _normalize_for_match(s: str) -> str:
    """Lowercase, collapse whitespace, strip surrounding punctuation."""
    return re.sub(r"\s+", " ", s.strip().lower()).strip(" .:;,-")


def _title_ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _normalize_for_match(a), _normalize_for_match(b)).ratio()


def _name_matches(detected_norm: str, name: str | None) -> bool:
    if not name:
        return False
    n = _normalize_for_match(name)
    if len(n) < _MASTHEAD_MIN_NAME_CHARS:
        return False
    if re.search(rf"(?<!\w){re.escape(n)}(?!\w)", detected_norm):
        return True
    return difflib.SequenceMatcher(None, detected_norm, n).ratio() >= _MASTHEAD_NAME_RATIO


def _detected_title_is_masthead(detected: str, journal: str | None, publisher: str | None) -> bool:
    """True when the layout-detected title is really a masthead/banner.

    Layout detection can label the journal or publisher banner as a document title. Matching an independently extracted journal/publisher name or finding a banner-only URL/ISSN marker provides specific evidence that the text is page furniture.
    """
    d = _normalize_for_match(detected)
    if _name_matches(d, journal) or _name_matches(d, publisher):
        return True
    return bool(_MASTHEAD_MARKER_RE.search(detected))


# Reject a composite heading only when every content token belongs to the heading vocabulary,
# using accent-insensitive matching.
_BODY_HEADING_WORDS = frozenset(
    {
        # presentation / introduction
        "apresentacao",
        "presentacion",
        "presentazione",
        "presentation",
        "introducao",
        "introduccion",
        "introduzione",
        "introduction",
        # method / materials
        "metodologia",
        "metodologias",
        "metodologie",
        "methodologie",
        "metodo",
        "metodos",
        "metodi",
        "methode",
        "methodes",
        "materiais",
        "materiales",
        "materiali",
        "materiel",
        "materiels",
        "procedimentos",
        "procedimientos",
        # results / analysis
        "resultado",
        "resultados",
        "resultat",
        "resultats",
        "risultati",
        "risultato",
        "analise",
        "analises",
        "analisis",
        "analisi",
        "analyse",
        "analyses",
        "dados",
        "datos",
        "dati",
        "donnees",
        # discussion / conclusion
        "discussao",
        "discussoes",
        "discusion",
        "discusiones",
        "discussione",
        "discussioni",
        "discussion",
        "conclusao",
        "conclusoes",
        "conclusion",
        "conclusiones",
        "conclusione",
        "conclusioni",
        "conclusions",
        "consideracoes",
        "consideraciones",
        "considerazioni",
        "considerations",
        "sintese",
        "sintesi",
        "synthese",
        "limitacoes",
        "limitaciones",
        "limitazioni",
        "recomendacoes",
        "recomendaciones",
        "raccomandazioni",
        "recommandations",
        "final",
        "finais",
        "finales",
        "finali",
        # framing / literature
        "revisao",
        "revision",
        "revisione",
        "revue",
        "literatura",
        "letteratura",
        "litterature",
        "fundamentacao",
        "fundamentacion",
        "fundamentos",
        "teorica",
        "teorico",
        "teoricos",
        "theorique",
        "objetivo",
        "objetivos",
        "obiettivi",
        "obiettivo",
        "objectif",
        "objectifs",
        "hipotese",
        "hipoteses",
        "hipotesis",
        "ipotesi",
        "hypothese",
        "hypotheses",
        # front/back matter
        "resumo",
        "resumen",
        "riassunto",
        "resume",
        "palavras",
        "palabras",
        "parole",
        "chave",
        "clave",
        "chiave",
        "cle",
        "cles",
        "agradecimentos",
        "agradecimientos",
        "ringraziamenti",
        "remerciements",
        "referencias",
        "riferimenti",
        "bibliografia",
        "bibliografias",
    }
)
# Function words and articles that carry no heading/title signal on their own.
_HEADING_FILLER_WORDS = frozenset(
    {
        "a",
        "ai",
        "al",
        "alla",
        "and",
        "as",
        "com",
        "con",
        "da",
        "das",
        "de",
        "degli",
        "dei",
        "del",
        "della",
        "delle",
        "dello",
        "des",
        "di",
        "do",
        "dos",
        "du",
        "e",
        "ed",
        "el",
        "em",
        "en",
        "et",
        "gli",
        "i",
        "il",
        "in",
        "la",
        "las",
        "le",
        "les",
        "lo",
        "los",
        "na",
        "nas",
        "no",
        "nos",
        "o",
        "of",
        "os",
        "para",
        "per",
        "pour",
        "the",
        "u",
        "um",
        "uma",
        "un",
        "una",
        "unas",
        "uno",
        "unos",
        "y",
    }
)
_HEADING_TOKEN_RE = re.compile(r"[^\W\d_]+")
# A printed heading is short; beyond this the row is prose, not a heading.
_MAX_HEADING_TOKENS = 8


def _strip_accents(value: str) -> str:
    return "".join(
        char for char in unicodedata.normalize("NFD", value) if not unicodedata.combining(char)
    )


def _is_ordinary_body_heading(normalized: str) -> bool:
    """Whether a normalized row is a bare body heading rather than a title.

    Complements ``_ORDINARY_HEADING_TEXT``'s exact-membership test: numbering
    and function words are dropped, and the row is a heading only when every
    remaining token is heading vocabulary.
    """

    tokens = _HEADING_TOKEN_RE.findall(_strip_accents(normalized))
    if not tokens or len(tokens) > _MAX_HEADING_TOKENS:
        return False
    content = [token for token in tokens if token not in _HEADING_FILLER_WORDS]
    return bool(content) and all(token in _BODY_HEADING_WORDS for token in content)


def _title_text_is_unsafe(
    text: str, normalized: str, region_label: str, *, journal: str | None, publisher: str | None
) -> bool:
    """Shared text-level filters for any printed row proposed as the title.

    Journal furniture, generic article labels, bare section headings and
    mastheads all fail closed: asserting a wrong title is worse than asserting
    none.
    """

    from bibr.extract.front_matter import (
        _ORDINARY_HEADING_TEXT,
        _looks_like_masthead,
        is_exact_front_matter_furniture,
    )
    from bibr.utils.metadata import is_exact_generic_article_label

    return bool(
        not text
        or is_exact_generic_article_label(text)
        or is_exact_front_matter_furniture(text)
        or normalized in _ORDINARY_HEADING_TEXT
        or _is_ordinary_body_heading(normalized)
        or _looks_like_masthead(text, region_label)
        or _detected_title_is_masthead(text, journal, publisher)
    )


def _selected_front_matter_block(resolution):
    """The resolved front-matter block, or None when there is no ownership."""

    if resolution is None or resolution.selected_block_id is None:
        return None
    return next(
        (block for block in resolution.blocks if block.block_id == resolution.selected_block_id),
        None,
    )


def _safe_title_candidate(candidate, *, journal: str | None, publisher: str | None) -> bool:
    """Whether one selected-record candidate may stand in as the article title."""

    text = candidate.raw_text.strip()
    return not (
        "title" not in candidate.roles
        or not candidate.roles.isdisjoint({"abstract", "affiliation", "byline", "doi"})
        or _title_text_is_unsafe(
            text,
            candidate.normalized_text,
            (candidate.region_label or "").casefold(),
            journal=journal,
            publisher=publisher,
        )
    )


def _single_boundary_repair(printed: str, verified: str) -> bool:
    """A dropped space/hyphen, or a space inserted around a raised digit.

    Every other character, including case, must agree. Keep hyphens in the
    print and never infer a numeric range, sign or change in punctuation.
    """
    if abs(len(printed) - len(verified)) != 1:
        return False
    short, long = sorted((printed, verified), key=len)
    for i, (a, b) in enumerate(zip(short, long, strict=False)):
        if a == b:
            continue
        if not i or short[i:] != long[i + 1 :]:
            return False
        left, right = short[i - 1], short[i]
        if left.isalpha() and right.isalpha():
            return long == verified and b in "- "
        return b == " " and (
            (left.isdigit() and right.isalpha()) or (left.isalpha() and right.isdigit())
        )
    return False


def _glyph_repair(printed: str, verified: str) -> bool:
    """A broken font map or OCR glyph in an otherwise identical long title.

    A text layer can map every f-ligature to just 'f'. Require multiple
    such losses, since a single missing letter is also an ordinary typo.
    For a single substitution, restrict the change to non-ASCII glyphs.
    """
    if len(verified.split()) < 6:
        return False
    if len(printed) < len(verified) - 1:
        collapsed, count = re.subn(r"f(?:fi|fl|[ifl])", "f", verified)
        return count >= 2 and collapsed == printed
    if len(printed) - len(verified) not in (0, 1):
        return False
    for i, (old, new) in enumerate(zip(printed, verified, strict=False)):
        if old == new:
            continue
        width = 1 + len(printed) - len(verified)
        if not old.isalpha() or printed[i + width :] != verified[i + 1 :]:
            return False
        if width == 2:
            # A diacritic in a scan can become two narrow letters.
            decomposed = unicodedata.normalize("NFD", new)
            return (
                printed[i + 1] == old
                and old.isascii()
                and (old in "il" or old == decomposed[0])
                and new.isalpha()
                and decomposed != new
            )
        if new in "'’":
            # A lowercase, non-ASCII glyph interrupting an all-capitals word.
            return (
                not old.isascii()
                and old.islower()
                and verified.isupper()
                and 0 < i < len(verified) - 1
                and verified[i - 1].isupper()
                and verified[i + 1].isupper()
            )
        # A Symbol font exposed as Latin (e.g. alpha or beta). Require
        # the same initial as the Greek letter's name.
        name = unicodedata.name(new, "")
        return (
            old.isascii() and name.startswith("GREEK ") and name.split()[-1].startswith(old.upper())
        )
    return False


def _title_evidence_rows(contents, pages: tuple[int, ...]):
    """Early text and its heading, excluding the bibliography even in a short paper."""
    from bibr.extract.ref_locator import _REF_HEADER_RE
    from bibr.paper_contents import CanonicalSection

    headers: dict[int, str | None] = {}
    for section in getattr(contents, "sections", ()) or ():
        header = getattr(section, "header", "") or ""
        kind = str(getattr(section, "section_type", "")).casefold()
        reference = kind == CanonicalSection.REFERENCES.value or _REF_HEADER_RE.match(header)
        headers[section.section_id] = None if reference else header
    for sentence in getattr(contents, "sentences", ()) or ():
        if sentence.page_number in pages and sentence.text:
            section_id = getattr(sentence, "section_id", None)
            header = headers.get(section_id, "") if section_id is not None else ""
            if header is not None:
                yield sentence, header


def _citation_hyphen(title: str, contents) -> str | None:
    """The entire title repeated with a lost hyphen in the paper's own citation."""
    if contents is None:
        return None
    from bibr.extract.self_citation import _cue
    from bibr.utils.text import DOI_CANDIDATE_RE

    plain = title.replace("-", "")
    rows = [(row, "") for row in getattr(contents, "detected_footers", ()) or ()]
    rows.extend((s.text, header) for s, header in _title_evidence_rows(contents, (1,)))
    for row, header in rows:
        if not row or len(row) > 2000 or "-" not in row or "10." not in row:
            continue
        line = " ".join(row.split())
        if plain not in line.replace("-", "") or title in line:
            continue
        cue, _ = _cue(line)
        if not cue and not _cue(header)[0]:
            continue
        for mark in re.finditer(r"(?<=[^\W\d_])-(?=[^\W\d_])", line):
            i = mark.start()
            at = (line[:i] + line[i + 1 :]).find(title)
            if at < 0 or not at < i < at + len(title):
                continue
            # Accept a title immediately after the cue, or after an
            # author/date list, and only as a complete field before the DOI.
            prefix = line[cue.end() if cue else 0 : at].strip()
            if prefix and not re.search(r"\((?:[^()]{1,30} )?(?:19|20)\d{2}[a-z]?\)\.?$", prefix):
                continue
            end = at + len(title) + 1
            if line.startswith(". ", end) and DOI_CANDIDATE_RE.search(line, end + 2):
                return line[at:end]
    return None


def aligned_title_candidate(
    resolution,
    title: str,
    verified_pdf_title: str | None,
    *,
    contents,
    journal: str | None,
    publisher: str | None,
) -> FieldCandidate | None:
    """Reconcile a tagger span with the selected record's printed heading.

    A series label in a neighbouring row can leak into the title. Remove
    only a repeated phrase, and only if both the selected heading and the
    verified document title give the same complete remainder. Conversely,
    when the tagger and heading agree, PDF text extraction may have lost a
    word boundary in both. The document title can resolve that single seam.
    """
    block = _selected_front_matter_block(resolution)
    if block is None or len(title.split()) < 4:
        return None
    verified = " ".join(verified_pdf_title.split()) if isinstance(verified_pdf_title, str) else ""
    half = title[: len(title) // 2]
    if len(half.split()) >= 4 and title == half + " " + half:
        verified, wanted, transform = half, half, "duplicate_title"
    elif verified == title:
        return None
    elif len(verified.split()) >= 4 and title.endswith(" " + verified):
        prefix = title[: -len(verified)].strip()
        if not (
            1 <= len(prefix.split()) <= 4
            and all(word.isalpha() for word in prefix.split())
            and not _NOTICE_OR_RESPONSE_RE.search(prefix)
            and re.search(rf"(?<!\w){re.escape(prefix)}(?!\w)", verified, re.I)
        ):
            return None
        wanted, transform = verified, "repeated_title_prefix"
    elif _single_boundary_repair(title, verified):
        wanted, transform = title, "pdf_title_boundary"
    elif _glyph_repair(title, verified):
        wanted, transform = title, "pdf_title_glyph"
    elif cited := _citation_hyphen(title, contents):
        verified, wanted, transform = cited, title, "printed_citation_hyphen"
    else:
        return None
    for candidate in resolution.candidates:
        if (
            candidate.candidate_id in block.title_candidate_ids
            and candidate.region_label == "doc_title"
            and (candidate.page == 1 or transform == "duplicate_title")
            and candidate.raw_text.strip() == wanted
            and _safe_title_candidate(candidate, journal=journal, publisher=publisher)
        ):
            return FieldCandidate(
                "title",
                "title_grounding",
                verified,
                evidence_ids=(candidate.candidate_id,),
                transforms=(transform,),
            )
    return None


def parallel_title_candidate(
    resolution,
    title: str,
    detected: str | None,
    contents,
    *,
    journal: str | None,
    publisher: str | None,
) -> FieldCandidate | None:
    """Choose the primary heading of one record printed in two scripts.

    With a tagger title, the other heading must be the detected document
    title and the tagger span printed below it in smaller text. Without one,
    require two side-by-side title headings. Use only a consistent script
    across substantial text on subsequent pages as the deciding evidence.
    """
    from bibr.extract.front_matter import _dominant_script

    block = _selected_front_matter_block(resolution)
    if (
        not contents
        or not block
        or (title and (not detected or title == detected or len(title.split()) < 3))
    ):
        return None
    selected = [c for c in resolution.candidates if c.candidate_id in block.candidate_ids]
    headings = [
        c
        for c in selected
        if c.candidate_id in block.title_candidate_ids
        and c.page == 1
        and "heading" in c.roles
        and len(c.raw_text.split()) >= 3
        and _safe_title_candidate(c, journal=journal, publisher=publisher)
    ]
    if title and len(headings) == 1:
        primary = headings[0]
        if primary.region_label != "doc_title" or primary.raw_text != detected:
            return None
        if not any(
            c.page == primary.page
            and c.reading_order > primary.reading_order
            and c.roles.isdisjoint({"byline", "doi", "affiliation", "abstract"})
            and c.font_size
            and primary.font_size
            and c.font_size < primary.font_size
            and (" " + " ".join(c.raw_text.split())).endswith(" " + title)
            for c in selected
        ):
            return None
        other = title
    elif not title and len(headings) == 2:
        primary, alternate = headings
        a, b = primary.bbox, alternate.bbox
        if (
            not a
            or not b
            or not (a[2] <= b[0] or b[2] <= a[0])
            or min(a[3], b[3]) <= max(a[1], b[1])
            or primary.region_label != alternate.region_label
            or not primary.font_size
            or not alternate.font_size
            or min(primary.font_size, alternate.font_size)
            < 0.9 * max(primary.font_size, alternate.font_size)
        ):
            return None
        other = alternate.raw_text
    else:
        return None
    if re.findall(r"\d+", primary.raw_text) != re.findall(r"\d+", other):
        return None
    script, other_script = _dominant_script(primary.raw_text), _dominant_script(other)
    if not script or not other_script or script == other_script:
        return None
    # A translated abstract on the opening page cannot decide this. Require
    # two substantial body samples in one script and none in the other.
    samples: dict[int, str] = {}
    for sentence, _ in _title_evidence_rows(contents, (2, 3, 4)):
        page = sentence.page_number
        if len(samples.get(page, "")) < 1000:
            samples[page] = samples.get(page, "") + sentence.text[:1000]
    scripts = [_dominant_script(text) for text in samples.values() if len(text) >= 300]
    if not title and scripts.count(other_script) >= 2 and script not in scripts:
        primary = headings[1]
    elif scripts.count(script) < 2 or other_script in scripts:
        return None
    return FieldCandidate(
        "title",
        "title_grounding",
        primary.raw_text,
        evidence_ids=(primary.candidate_id,),
        transforms=("primary_script",),
    )


def selected_title_candidate(
    resolution, *, journal: str | None, publisher: str | None
) -> tuple[FieldCandidate | None, str]:
    """Exactly one safe title row of the selected front-matter record.

    Reads only the selected block's title candidates — never the global
    detected title or unknown-section headers. Ambiguity (two distinct
    candidates after normalization), mastheads, journal furniture, generic
    article labels, bare section headings, and composite title+byline/abstract/
    affiliation/DOI rows all fail closed. Returns the candidate, or None, and
    the reason.
    """

    selected_block = _selected_front_matter_block(resolution)
    if selected_block is None:
        return None, "no selected record"

    by_id = {candidate.candidate_id: candidate for candidate in resolution.candidates}
    safe = [
        candidate
        for candidate_id in selected_block.title_candidate_ids
        if (candidate := by_id.get(candidate_id)) is not None
        and _safe_title_candidate(candidate, journal=journal, publisher=publisher)
    ]

    distinct: dict[str, FrontMatterCandidate] = {}
    for candidate in safe:
        distinct.setdefault(_normalize_for_match(candidate.raw_text), candidate)
    if len(distinct) != 1:
        return None, (
            f"{len(distinct)} distinct safe title rows" if distinct else "no safe title row"
        )
    candidate = next(iter(distinct.values()))
    issue = ValidationIssue(
        code="VAL_TITLE_RECOVERED",
        severity=IssueSeverity.WARNING,
        message="Recovered null model title from the selected front-matter record",
        origin_stage="extract",
        evidence_ids=(candidate.candidate_id,),
        blocking=False,
    )
    return (
        FieldCandidate(
            "title",
            "front_matter_candidate",
            candidate.raw_text,
            evidence_ids=(candidate.candidate_id,),
            issues=(issue,),
        ),
        "one safe title row",
    )


def detected_title_candidate(
    detected_title: str | None, *, journal: str | None, publisher: str | None
) -> tuple[FieldCandidate | None, str]:
    """The layout ``detected_title`` under the selected-title filters.

    Under ownership scope, a null model title and no safe selected candidate
    can leave the title null even when layout has the printed title. Reuses the
    selected-title filters without enabling the broader unknown-header scan.
    """

    from bibr.extract.front_matter import _normalize_text

    detected = (detected_title or "").strip()
    if _title_text_is_unsafe(
        detected, _normalize_text(detected), "doc_title", journal=journal, publisher=publisher
    ):
        return None, "no safe layout title"
    issue = ValidationIssue(
        code="VAL_TITLE_RECOVERED",
        severity=IssueSeverity.WARNING,
        message="Recovered null model title from the layout-detected title",
        origin_stage="extract",
        blocking=False,
    )
    return FieldCandidate("title", "layout_title", detected, issues=(issue,)), "safe layout title"


def byline_adjacent_candidate(
    resolution, title: str, *, journal: str | None, publisher: str | None
) -> tuple[FieldCandidate | None, str]:
    """The printed title row directly above the byline, when it disagrees with *title*.

    Multilingual front matter may print the original title above the byline
    and a translation above another abstract. Using this row replaces an
    asserted title, so the decision gates it on
    PIPELINE_TITLE_PREFER_BYLINE_ADJACENT (off by default pending broader
    validation).
    """

    llm_title = (title or "").strip()
    if not llm_title:
        return None, "no title to compare"
    selected_block = _selected_front_matter_block(resolution)
    if selected_block is None:
        return None, "no selected record"

    owned = set(selected_block.candidate_ids) | set(selected_block.title_candidate_ids)
    in_block = [candidate for candidate in resolution.candidates if candidate.candidate_id in owned]
    byline_order = min(
        (candidate.reading_order for candidate in in_block if "byline" in candidate.roles),
        default=None,
    )
    if byline_order is None:
        return None, "no byline"
    above = [
        candidate
        for candidate in in_block
        if candidate.reading_order < byline_order
        and _safe_title_candidate(candidate, journal=journal, publisher=publisher)
    ]
    if not above:
        return None, "no safe row above the byline"
    candidate = max(above, key=lambda item: item.reading_order)

    wanted = _normalize_for_match(llm_title)
    if (
        wanted in _normalize_for_match(candidate.raw_text)
        or _title_ratio(candidate.raw_text, llm_title) >= _TITLE_AGREE_RATIO
    ):
        return None, "agrees with the title"
    issue = ValidationIssue(
        code="VAL_TITLE_BYLINE_ADJACENT",
        severity=IssueSeverity.WARNING,
        message="Preferred the printed title row directly above the byline over the model title",
        origin_stage="extract",
        evidence_ids=(candidate.candidate_id,),
        blocking=False,
    )
    return (
        FieldCandidate(
            "title",
            "byline_adjacent",
            candidate.raw_text,
            evidence_ids=(candidate.candidate_id,),
            issues=(issue,),
        ),
        "row above the byline disagrees with the title",
    )


def grounded_in_selected_title(title: str | None, resolution) -> bool:
    """Whether *title* is printed inside one of the selected record's title rows."""

    from bibr.utils.metadata import is_exact_generic_article_label

    if (
        not title
        or is_exact_generic_article_label(title)
        or resolution is None
        or resolution.selected_block_id is None
    ):
        return False
    selected = {
        candidate_id
        for block in resolution.blocks
        if block.block_id == resolution.selected_block_id
        for candidate_id in block.title_candidate_ids
    }
    wanted = _normalize_for_match(title)
    return any(
        candidate.candidate_id in selected
        and "title" in candidate.roles
        and candidate.roles.isdisjoint({"abstract", "byline", "affiliation", "doi"})
        and wanted
        and wanted in _normalize_for_match(candidate.raw_text)
        for candidate in resolution.candidates
    )


def layout_title_yields(
    detected: str, title: str | None, *, journal, publisher, resolution
) -> str | None:
    """Why the layout-detected title must not replace *title*, or None when it may.

    An exact generic label ("Research Article") yields to a title printed in
    the selected record. A layout title with specific masthead evidence
    (journal/publisher agreement, a URL or ISSN) yields to a title it
    disagrees with; disagreement alone is not enough.
    """

    from bibr.utils.metadata import is_exact_generic_article_label

    if is_exact_generic_article_label(detected) and grounded_in_selected_title(title, resolution):
        return "generic label; the title is printed in the selected record"
    if (
        title
        and _detected_title_is_masthead(detected, journal, publisher)
        and _title_ratio(detected, title) < _TITLE_AGREE_RATIO
    ):
        logger.info(
            "Masthead-title guard: layout doc_title %r matches journal/publisher; "
            "using LLM title %r instead",
            detected,
            title,
        )
        return "masthead"
    return None


def section_header_candidate(sections) -> FieldCandidate | None:
    """The first unclassified heading that is not a canonical section name."""

    from bibr.paper_contents import CanonicalSection

    canonical_headers = {s.value for s in CanonicalSection if s != CanonicalSection.UNKNOWN}
    for section in sections:
        if section.level > 0 and section.section_type == CanonicalSection.UNKNOWN:
            header_lower = section.header.lower().strip()
            if header_lower and header_lower not in canonical_headers:
                return FieldCandidate("title", "section_header", section.header)
    return None
