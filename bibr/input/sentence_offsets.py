"""Match native paragraph anchors to the sentences emitted by the segmenter."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator, Sequence

from bibr.paper_contents import PaperSentence, PaperURLLink
from bibr.structure.assembler import DocumentAssembler
from bibr.utils.text import find_text_links


def sentence_starts(candidates: Sequence[PaperSentence], entry_text: str) -> list[int]:
    """Locate sentences progressively so repeated sentences keep their own offsets."""
    starts = []
    cursor = 0
    for sent in candidates:
        found = entry_text.find(sent.text, cursor)
        start = found if found >= 0 else cursor
        starts.append(start)
        cursor = start + len(sent.text)
    return starts


def resolve_link_sentence(
    candidates: Sequence[PaperSentence],
    url: str,
    link_text: str,
    fallback_id: int | None,
    entry_text: str = "",
    anchor_offset: int | None = None,
    starts: list[int] | None = None,
) -> PaperSentence | None:
    """Prefer a matching anchor at the captured offset, then its text, URL or fallback.

    Offset evidence distinguishes repeated labels and short substrings like
    'here' in 'There'. Check the match because segmentation can change the text.
    """
    needle = link_text.strip()
    if candidates and anchor_offset is not None and entry_text:
        if starts is None:
            starts = sentence_starts(candidates, entry_text)
        picked = candidates[max(bisect_right(starts, anchor_offset) - 1, 0)]
        if not needle or needle in picked.text or url in picked.text:
            return picked
    if needle:
        for sent in candidates:
            if needle in sent.text:
                return sent
    for sent in candidates:
        if url in sent.text:
            return sent
    if fallback_id is not None:
        for sent in candidates:
            if sent.text_id == fallback_id:
                return sent
    return candidates[-1] if candidates else None


def printed_links(
    sent: PaperSentence, covered: set[tuple[str, int]] | None = None
) -> Iterator[PaperURLLink]:
    """Find written-out URLs in prose that the anchor pass has not already linked."""
    if sent.is_display_formula:
        return
    for found in find_text_links(sent.text, bare=False):
        if covered is None or (found.url, sent.text_id) not in covered:
            yield PaperURLLink(
                url=found.url,
                section_id=sent.section_id,
                paragraph_id=sent.paragraph_id,
                text_id=sent.text_id,
            )


class SentenceIndex:
    """Share one offset lookup per deferred entry across URLs and cross-references."""

    def __init__(
        self, assembler: DocumentAssembler, sentences: list[PaperSentence], start_paragraph: int
    ):
        self.assembler = assembler
        self.sentences = sentences
        self.by_entry: dict[int, list[PaperSentence]] = {}
        self._starts: dict[int, list[int]] = {}
        for sent in sentences:
            index = sent.paragraph_id - start_paragraph - 1
            self.by_entry.setdefault(index, []).append(sent)

    def starts(self, index: int) -> list[int]:
        if index not in self._starts:
            self._starts[index] = sentence_starts(
                self.by_entry[index], self.assembler.entries[index].text
            )
        return self._starts[index]

    def links(
        self,
        pending: list[tuple[str, str, int, int, int]],
        *,
        fallback: dict[int, PaperSentence] | None = None,
    ) -> Iterator[PaperURLLink]:
        """Resolve anchors, using an optional nearby sentence for entries without prose."""
        covered: set[tuple[str, int]] = set()
        for url, link_text, section_id, index, offset in pending:
            candidates = self.by_entry.get(index)
            if candidates and not candidates[0].is_display_formula:
                sent = resolve_link_sentence(
                    candidates,
                    url,
                    link_text,
                    self.assembler.last_text_id[index],
                    self.assembler.entries[index].text,
                    offset,
                    self.starts(index),
                )
            else:
                sent = fallback.get(index) if fallback is not None else None
            if sent is not None:
                yield PaperURLLink(
                    url=url,
                    section_id=section_id,
                    paragraph_id=sent.paragraph_id,
                    text_id=sent.text_id,
                    link_text=link_text or None,
                )
                covered.add((url, sent.text_id))
        for sent in self.sentences:
            yield from printed_links(sent, covered)
