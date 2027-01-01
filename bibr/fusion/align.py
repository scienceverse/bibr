"""Monotonic anchor-guided alignment of JATS sentences and captions to a PDF text index.

Aligns JATS text against :class:`~bibr.fusion.pdf_index.PdfFusionIndex` to attach
accurate 1-based ``page_number`` and 0..1000 layout-space bounding boxes
(``region_meta``) to every grounded sentence, enabling click-to-highlight in PDF
viewers and downstream MetaCheck auditing with zero VLM cost.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from bibr.fusion.pdf_index import (
    PdfFusionIndex,
    PdfFusionWord,
    normalize_for_alignment,
    tokenize_for_alignment,
)
from bibr.paper_contents import CanonicalSection

if TYPE_CHECKING:
    from bibr.paper_contents import PaperContents

# Ignore ultra-frequent n-grams (stopwords) when nominating candidate windows.
_MAX_POSTINGS = 80
_MAX_CANDIDATES = 10
# Maximum forward lookahead inside a candidate window when skipping PDF noise
# (running headers, footnote markers, superscripts, line-wrap insertions).
_MAX_STEP_SKIP = 18
# Monotonic cursor preference radius (in PDF tokens).
_MONOTONIC_BACK_SLACK = 30
_MONOTONIC_FWD_WINDOW = 3500


@dataclass(frozen=True)
class _StreamToken:
    token: str
    word_idx: int  # index in PdfTokenIndex.words
    page: int
    line_idx: int
    bbox: tuple[float, float, float, float]
    font_size: float
    ends_hyphen: bool


@dataclass(frozen=True)
class AlignmentMatch:
    """One grounded JATS text span matched to a companion PDF page and bbox."""

    page: int  # 1-based page number
    bbox: list[float]  # [x0, y0, x1, y1] in 0..1000 layout space
    token_start: int
    token_end: int  # inclusive index in PdfTokenIndex.tokens
    coverage: float
    pdf_text: str
    pdf_context: str = ""
    font_size: float | None = None


@dataclass
class AlignmentResult:
    """Summary of sentence alignment across a document."""

    matches_by_text_id: dict[int, AlignmentMatch] = field(default_factory=dict)
    total_body_sentences: int = 0
    matched_body_sentences: int = 0
    interpolated_pages: int = 0

    @property
    def body_coverage(self) -> float:
        if self.total_body_sentences == 0:
            return 1.0
        return self.matched_body_sentences / self.total_body_sentences


class PdfTokenIndex:
    """Inverted n-gram index over a PDF's flattened word stream for fast alignment."""

    def __init__(self, pdf_index: PdfFusionIndex) -> None:
        self.pdf_index = pdf_index
        self.words: list[PdfFusionWord] = []
        self.tokens: list[_StreamToken] = []
        self._trigrams: dict[tuple[str, str, str], list[int]] = defaultdict(list)
        self._bigrams: dict[tuple[str, str], list[int]] = defaultdict(list)
        self._unigrams: dict[str, list[int]] = defaultdict(list)
        self._split_words: dict[str, list[str]] = {}

        for page in pdf_index.pages:
            for word in page.words:
                w_idx = len(self.words)
                self.words.append(word)
                norm = normalize_for_alignment(word.raw)
                # PDFium can put a discretionary line break inside a word.
                # Keep the original token positions for every existing match.
                if "\ufffe" in norm:
                    for part in re.findall("[a-z]+(?:\ufffe[a-z]+)+", norm):
                        self._split_words[part.replace("\ufffe", "")] = part.split("\ufffe")
                ends_hyphen = norm.endswith("-") and len(norm) > 1
                sub_tokens = tokenize_for_alignment(word.raw)
                for k, tok in enumerate(sub_tokens):
                    self.tokens.append(
                        _StreamToken(
                            token=tok,
                            word_idx=w_idx,
                            page=word.page,
                            line_idx=word.line_idx,
                            bbox=word.bbox,
                            font_size=word.font_size,
                            ends_hyphen=ends_hyphen and k == len(sub_tokens) - 1,
                        )
                    )

        n = len(self.tokens)
        for i in range(n):
            t0 = self.tokens[i].token
            if len(self._unigrams[t0]) <= _MAX_POSTINGS:
                self._unigrams[t0].append(i)
            if i + 1 < n:
                bg = (t0, self.tokens[i + 1].token)
                if len(self._bigrams[bg]) <= _MAX_POSTINGS:
                    self._bigrams[bg].append(i)
            if i + 2 < n:
                tg = (t0, self.tokens[i + 1].token, self.tokens[i + 2].token)
                if len(self._trigrams[tg]) <= _MAX_POSTINGS:
                    self._trigrams[tg].append(i)

    def _candidate_starts(
        self,
        query: list[str],
        *,
        cursor: int | None,
    ) -> list[int]:
        """Vote on candidate start positions in ``self.tokens`` using n-grams."""
        m = len(query)
        if m == 0 or not self.tokens:
            return []

        bin_width = max(4, m // 3)
        votes: dict[int, int] = defaultdict(int)
        anchor_in_bin: dict[int, int] = {}

        def _add_postings(postings: list[int], q_offset: int, weight: int) -> None:
            if not postings or len(postings) > _MAX_POSTINGS:
                return
            for pos in postings:
                est_start = max(0, pos - q_offset)
                b = est_start // bin_width
                votes[b] += weight
                # Keep the earliest plausible start in each bucket.
                prev = anchor_in_bin.get(b)
                if prev is None or est_start < prev:
                    anchor_in_bin[b] = est_start

        if m >= 3:
            for j in range(m - 2):
                _add_postings(
                    self._trigrams.get((query[j], query[j + 1], query[j + 2]), []),
                    j,
                    weight=3,
                )
        if not votes and m >= 2:
            for j in range(m - 1):
                _add_postings(self._bigrams.get((query[j], query[j + 1]), []), j, weight=2)
        if not votes:
            # Rare unigrams (prefer longer tokens >= 4 chars if available).
            candidates_q = [j for j, t in enumerate(query) if len(t) >= 4] or list(range(m))
            for j in candidates_q[:8]:
                _add_postings(self._unigrams.get(query[j], []), j, weight=1)

        if cursor is not None and 0 <= cursor < len(self.tokens):
            b = cursor // bin_width
            votes[b] += 1
            anchor_in_bin.setdefault(b, cursor)

        if not votes:
            return []

        ranked = sorted(
            votes.items(),
            key=lambda kv: (
                kv[1],
                1
                if cursor is not None
                and cursor - _MONOTONIC_BACK_SLACK
                <= anchor_in_bin[kv[0]]
                <= cursor + _MONOTONIC_FWD_WINDOW
                else 0,
            ),
            reverse=True,
        )
        return [anchor_in_bin[b] for b, _ in ranked[:_MAX_CANDIDATES]]

    def _align_window(
        self,
        query: list[str],
        est_start: int,
    ) -> tuple[float, list[int]] | None:
        """Greedy ordered-subsequence alignment inside a local PDF token window."""
        n = len(self.tokens)
        m = len(query)
        slack = max(12, m // 2)
        win_start = max(0, est_start - slack)
        win_end = min(n, est_start + int(m * 1.8) + slack + 10)
        if win_start >= win_end:
            return None

        # Find the best starting point for query[0] (or query[1] if leading token
        # differs, e.g. section number or bullet).
        matched_indices: list[int] = []
        p = win_start
        q_idx = 0

        # Allow skipping up to 2 unmatched leading query tokens to lock onto the span.
        locked = False
        while q_idx < m and p < win_end:
            q_tok = query[q_idx]
            search_limit = win_end if not locked else min(win_end, p + _MAX_STEP_SKIP)
            found = -1
            found_span = 1
            for k in range(p, search_limit):
                st = self.tokens[k]
                if st.token == q_tok:
                    found = k
                    found_span = 1
                    break
                # Handle line-wrap hyphenation: PDF "experi-" + "mental" vs JATS "experimental".
                if (
                    st.ends_hyphen
                    and k + 1 < win_end
                    and self.tokens[k + 1].line_idx != st.line_idx
                    and st.token + self.tokens[k + 1].token == q_tok
                ):
                    found = k
                    found_span = 2
                    break
            if found >= 0:
                matched_indices.append(found)
                if found_span == 2:
                    matched_indices.append(found + 1)
                p = found + found_span
                locked = True
            q_idx += 1

        if not matched_indices:
            return None

        # Unique matched query tokens (count hyphen-joined pairs as 1 query token).
        # Approximate accurately via matched count bounded by m.
        matched_q = 0
        # Re-count distinct query matches cleanly.
        t_start = matched_indices[0]
        t_end = matched_indices[-1]
        span_len = t_end - t_start + 1
        # Guard against wildly bloated matches spanning unrelated pages.
        max_span = max(m * 3 + 25, 40)
        if span_len > max_span:
            return None

        # Recompute exact query token hits (accounting for 2-token hyphen joins).
        matched_q = min(m, len(matched_indices))
        coverage = matched_q / m
        return coverage, matched_indices

    def _match_split_words(self, query: list[str]) -> list[int] | None:
        """Recover one exact passage across PDFium breaks after ordinary alignment fails."""
        if len(query) < 3 or not self._split_words:
            return None
        expanded = [piece for word in query for piece in self._split_words.get(word, [word])]
        if len(expanded) == len(query):
            return None
        starts = self._trigrams.get((expanded[0], expanded[1], expanded[2]), [])
        if len(starts) > _MAX_POSTINGS:
            return None
        found = None
        for start in starts:
            end = start + len(expanded)
            tokens = self.tokens[start:end]
            if [t.token for t in tokens] != expanded:
                continue
            # Only a marked break can join two tokens. Ordinary adjacent
            # words in another passage can have the same expanded spelling.
            words = self.words[tokens[0].word_idx : tokens[-1].word_idx + 1]
            raw = " ".join(w.raw for w in words)
            if tokenize_for_alignment(raw.replace("\ufffe", "")) != query:
                continue
            if found is not None:
                return None
            found = list(range(start, end))
        return found

    def align_text(
        self,
        text: str,
        *,
        cursor: int | None = None,
        prefer_monotonic: bool = True,
        min_coverage: float | None = None,
    ) -> AlignmentMatch | None:
        """Locate *text* in the PDF token stream and return its best :class:`AlignmentMatch`."""
        query = tokenize_for_alignment(text)
        m = len(query)
        if m == 0 or not self.tokens:
            return None

        if min_coverage is None:
            if m <= 2:
                min_coverage = 1.0
            elif m <= 4:
                min_coverage = 0.75
            else:
                min_coverage = 0.55

        # Very short 1–2 token queries are only safe when anchored near a cursor.
        if m <= 2 and (cursor is None or not prefer_monotonic):
            return None

        candidates = self._candidate_starts(query, cursor=cursor if prefer_monotonic else None)
        best_score = -1.0
        best_cov = 0.0
        best_indices: list[int] | None = None

        for est_start in candidates:
            if (
                m <= 2
                and cursor is not None
                and not (cursor - _MONOTONIC_BACK_SLACK <= est_start <= cursor + 250)
            ):
                continue
            aligned = self._align_window(query, est_start)
            if aligned is None:
                continue
            cov, indices = aligned
            if cov < min_coverage:
                continue
            t_start = indices[0]
            t_end = indices[-1]
            span_len = max(1, t_end - t_start + 1)
            compactness = min(1.0, m / span_len)
            score = cov * 0.85 + compactness * 0.15
            if prefer_monotonic and cursor is not None:
                if cursor - _MONOTONIC_BACK_SLACK <= t_start <= cursor + _MONOTONIC_FWD_WINDOW:
                    score += 0.08
                elif t_start < cursor - _MONOTONIC_BACK_SLACK:
                    score -= 0.05
            if score > best_score:
                best_score = score
                best_cov = cov
                best_indices = indices

        if best_indices is None:
            best_indices = self._match_split_words(query)
            if best_indices is None:
                return None
            best_cov = 1.0

        # Choose the dominant page (preferring the starting page on ties so a
        # sentence crossing a page break stays anchored to where it begins).
        page_counts: dict[int, int] = defaultdict(int)
        for idx in best_indices:
            page_counts[self.tokens[idx].page] += 1
        start_page = self.tokens[best_indices[0]].page
        dominant_page = max(
            page_counts.items(),
            key=lambda kv: (kv[1], 1 if kv[0] == start_page else 0),
        )[0]

        page_tokens = [self.tokens[i] for i in best_indices if self.tokens[i].page == dominant_page]
        x0 = min(t.bbox[0] for t in page_tokens)
        y0 = min(t.bbox[1] for t in page_tokens)
        x1 = max(t.bbox[2] for t in page_tokens)
        y1 = max(t.bbox[3] for t in page_tokens)

        font_sizes = sorted(t.font_size for t in page_tokens if t.font_size > 0)
        med_fs = font_sizes[len(font_sizes) // 2] if font_sizes else None

        # Reconstruct the verbatim PDF text across the matched word span, plus a
        # narrow same-page context window so trailing differing tokens (e.g. a
        # changed p-value at sentence end) remain visible to discrepancy checks.
        w_start = self.tokens[best_indices[0]].word_idx
        w_end = self.tokens[best_indices[-1]].word_idx
        pdf_text = " ".join(self.words[w].raw for w in range(w_start, w_end + 1))
        ctx_lo = max(0, w_start - 3)
        ctx_hi = min(len(self.words) - 1, w_end + 6)
        ctx_words = [
            self.words[w].raw
            for w in range(ctx_lo, ctx_hi + 1)
            if self.words[w].page == dominant_page
        ]
        pdf_context = " ".join(ctx_words)

        return AlignmentMatch(
            page=dominant_page,
            bbox=[round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
            token_start=best_indices[0],
            token_end=best_indices[-1],
            coverage=round(best_cov, 4),
            pdf_text=pdf_text,
            pdf_context=pdf_context,
            font_size=med_fs,
        )


def _region_type_for_sentence(section_type: CanonicalSection | None, is_formula: bool) -> str:
    if is_formula:
        return "formula"
    if section_type == CanonicalSection.TITLE:
        return "title"
    if section_type == CanonicalSection.ABSTRACT:
        return "abstract"
    if section_type in (CanonicalSection.FIGURE, CanonicalSection.TABLE):
        return "caption"
    if section_type in (CanonicalSection.FOOTNOTE, CanonicalSection.ENDNOTE):
        return "footnote"
    if section_type == CanonicalSection.REFERENCES:
        return "reference"
    return "text"


def align_jats_to_pdf(
    contents: PaperContents,
    pdf_index: PdfFusionIndex,
    *,
    token_index: PdfTokenIndex | None = None,
) -> AlignmentResult:
    """Ground JATS sentences in *contents* onto pages and bboxes from *pdf_index*.

    Mutates ``contents.page_sizes`` and sets ``page_number`` / ``region_meta``
    on matched sentences. Short unmatched sentences sandwiched between two
    matched sentences on the same page inherit that ``page_number`` without
    fabricating a ``region_meta`` bbox.
    """
    result = AlignmentResult()
    if not pdf_index.pages:
        return result

    contents.page_sizes = dict(pdf_index.page_sizes)
    if not pdf_index.has_usable_text_layer:
        return result

    t_index = token_index or PdfTokenIndex(pdf_index)
    sec_types = {s.section_id: s.section_type for s in contents.sections}

    # Float captions, footnotes, and abstracts can sit outside the main body
    # reading flow (e.g. sidebars or omitted in minimal test PDFs), so only
    # body sections drive the monotonic cursor and body_coverage denominator.
    non_monotonic_types = {
        CanonicalSection.ABSTRACT,
        CanonicalSection.FIGURE,
        CanonicalSection.TABLE,
        CanonicalSection.FOOTNOTE,
        CanonicalSection.ENDNOTE,
    }

    cursor: int | None = 0
    for sent in contents.sentences:
        sec_type = sec_types.get(sent.section_id)
        is_body = sec_type not in (
            CanonicalSection.ABSTRACT,
            CanonicalSection.FIGURE,
            CanonicalSection.TABLE,
            CanonicalSection.FOOTNOTE,
            CanonicalSection.ENDNOTE,
            CanonicalSection.REFERENCES,
            CanonicalSection.TITLE,
        )
        if is_body and len(tokenize_for_alignment(sent.text)) >= 3:
            result.total_body_sentences += 1

        prefer_mono = sec_type not in non_monotonic_types
        match = t_index.align_text(
            sent.text,
            cursor=cursor if prefer_mono else None,
            prefer_monotonic=prefer_mono,
        )
        if match is None:
            continue

        sent.page_number = match.page
        sent.region_meta = {
            "region_page": match.page,
            "bbox": list(match.bbox),
            "region_type": _region_type_for_sentence(sec_type, sent.is_display_formula),
            "font_size": match.font_size,
        }
        result.matches_by_text_id[sent.text_id] = match
        if is_body and len(tokenize_for_alignment(sent.text)) >= 3:
            result.matched_body_sentences += 1

        if prefer_mono and (cursor is None or match.token_start <= cursor + _MONOTONIC_FWD_WINDOW):
            cursor = max(cursor or 0, match.token_end + 1)

    # Interpolate page_number (never bbox) for short ungrounded sentences between
    # two grounded neighbors on the same page in the same section.
    sents = contents.sentences
    n = len(sents)
    for i, sent in enumerate(sents):
        if sent.page_number is not None:
            continue
        prev_page: int | None = None
        for j in range(i - 1, max(-1, i - 6), -1):
            if sents[j].section_id != sent.section_id:
                break
            if sents[j].page_number is not None:
                prev_page = sents[j].page_number
                break
        if prev_page is None:
            continue
        next_page: int | None = None
        for j in range(i + 1, min(n, i + 6)):
            if sents[j].section_id != sent.section_id:
                break
            if sents[j].page_number is not None:
                next_page = sents[j].page_number
                break
        if next_page == prev_page:
            sent.page_number = prev_page
            result.interpolated_pages += 1

    return result
