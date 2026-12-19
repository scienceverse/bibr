"""Published review documents appended to the article in a PDF."""

import re
from datetime import date

from bibr.ocr.types import OcrRegionResult
from bibr.paper_contents import PaperReview, PaperReviewText
from bibr.utils.text import normalize_doi

_REVIEW_HEADING = re.compile(
    r"^(Reviewer Report|Author Response)\s+(\d{1,2})\s+([A-Za-z]{3,9})\s+(\d{4})\b",
    re.IGNORECASE,
)
_REVIEW_URL = re.compile(r"https?://(?:dx\.)?doi\.org/10\.\d{4,9}/\S+", re.IGNORECASE)
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def starts_peer_reviews(regions: list[OcrRegionResult]) -> bool:
    """Require a review cover followed by a dated report at the start of the page.

    The cover labels also occur in publication status panels on the title
    page. A mention, a link to the reviews, or a status panel alone does
    not make the rest of the PDF a collection of reports.
    """
    rows = (
        " ".join(r.content.split())
        for r in regions
        if (r.native_label or r.label) in {"doc_title", "paragraph_title", "text", "content"}
        and r.content.strip()
    )
    if next(rows, "").casefold() != "open peer review":
        return False
    if next(rows, "").rstrip(":").casefold() != "current peer review status":
        return False
    title = next(rows, "")
    if re.fullmatch(r"version \d+", title, re.IGNORECASE):
        title = next(rows, "")
    match = _REVIEW_HEADING.match(title)
    if not match or match[1].casefold() != "reviewer report":
        return False
    evidence = " ".join((title[match.end() :], next(rows, ""), next(rows, "")))
    return bool(
        _REVIEW_URL.search(evidence) or "open access peer review report" in evidence.lower()
    )


def parse_peer_reviews(rows: list[str]) -> tuple[list[PaperReview], list[PaperReviewText]]:
    """Keep reports and author replies in their own reading order, as in JATS."""
    reviews: list[PaperReview] = []
    paragraphs: list[PaperReviewText] = []
    paragraph_id = 0
    lines = [" ".join(row.split()) for row in rows if row.strip()]
    for i, text in enumerate(lines):
        if match := _REVIEW_HEADING.match(text):
            kind = (
                "referee_report" if match[1].casefold() == "reviewer report" else "author_response"
            )
            # Only the address immediately following the heading belongs
            # to this report. A later DOI can cite a different document.
            text = text[match.end() :].strip()
            if not text and i + 1 < len(lines) and _REVIEW_URL.match(lines[i + 1]):
                text, lines[i + 1] = lines[i + 1], ""
            url = _REVIEW_URL.match(text)
            review = PaperReview(
                len(reviews) + 1,
                kind,
                title=match[0],
                doi=normalize_doi(url[0]) if url else None,
                url=url[0] if url else None,
            )
            if url:
                text = text[url.end() :].strip()
            try:
                month = _MONTHS.index(match[3][:3].lower()) + 1
                review.date = date(int(match[4]), month, int(match[2])).isoformat()
            except ValueError:
                pass  # Keep a malformed printed date in the title.
            reviews.append(review)
            paragraph_id = 0
        if not reviews or not text:
            continue
        review = reviews[-1]
        paragraph_id += 1
        paragraphs.append(
            PaperReviewText(len(paragraphs) + 1, review.review_id, paragraph_id, text)
        )
    return reviews, paragraphs
