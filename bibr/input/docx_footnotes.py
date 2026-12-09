"""OOXML footnote and endnote loaders.

Reads ``footnotes.xml`` / ``endnotes.xml`` via the rels table on the main
document part (python-docx 1.x has no first-class accessor for either).
Returns ``{note_id: text}``. Built-in separator/continuation pseudo-notes are
skipped.

Footnotes and endnotes have *independent* id spaces — both start at 1 — so
callers must keep the two maps apart rather than merging them.
"""

from __future__ import annotations

FOOTNOTES_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes"
ENDNOTES_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/endnotes"
_W_NAMESPACE = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

# Elements that end the run of text they sit in without carrying text of their
# own. A note is flattened to one string, so without these a tab- or
# break-separated bibliography endnote fuses into "Smith, J.2020Title".
_NOTE_SEPARATORS: frozenset[str] = frozenset(
    f"{{{_W_NAMESPACE}}}{name}" for name in ("br", "tab", "cr", "p")
)


def _note_root(doc, *, part_attr: str, reltype: str):
    """Return the parsed XML root of a footnotes/endnotes part, or None."""
    part = getattr(doc.part, part_attr, None)
    if part is None:
        rels = getattr(doc.part, "rels", None)
        if rels:
            for rel in rels.values():
                if rel.reltype == reltype:
                    part = rel.target_part
                    break
    if part is None:
        return None

    root = getattr(part, "element", None)
    if root is None:
        # Fallback for parts whose element isn't auto-parsed (Part vs StoryPart).
        # The blob comes from a user-uploaded file: parse with entity
        # resolution disabled so crafted DOCTYPEs can't leak local files (XXE)
        # or detonate an entity-expansion bomb (billion laughs).
        from lxml import etree

        parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False)
        try:
            root = etree.fromstring(part.blob, parser=parser)
        except Exception:
            return None
    return root


def _load_notes(doc, *, part_attr: str, reltype: str, tag: str) -> dict[str, str]:
    """Return ``{note_id: text}`` for one notes part."""
    root = _note_root(doc, part_attr=part_attr, reltype=reltype)
    if root is None:
        return {}

    out: dict[str, str] = {}
    # Notes are the root's children. Searching the whole tree also took notes
    # nested in notes, each again holding the text of every note inside it: a
    # nest 250 deep turned 1 MB of note text into 250 MB.
    for note in root.iterchildren(f"{{{_W_NAMESPACE}}}{tag}"):
        note_type = note.get(f"{{{_W_NAMESPACE}}}type")
        if note_type in ("separator", "continuationSeparator"):
            continue
        note_id = note.get(f"{{{_W_NAMESPACE}}}id")
        if note_id is None:
            continue
        parts: list[str] = []
        for node in note.iter():
            ntag = node.tag
            if not isinstance(ntag, str):  # comments / PIs
                continue
            if ntag == f"{{{_W_NAMESPACE}}}t":
                if node.text:
                    parts.append(node.text)
            elif ntag == f"{{{_W_NAMESPACE}}}noBreakHyphen":
                parts.append("-")
            elif ntag in _NOTE_SEPARATORS and parts and not parts[-1][-1].isspace():
                # Word splits runs mid-word for formatting, so only explicit
                # separators may contribute whitespace; adjacent <w:t> still
                # concatenates untouched.
                parts.append(" ")
        out[note_id] = "".join(parts).strip()
    return out


def _load_note_styles(doc, *, part_attr: str, reltype: str, tag: str) -> dict[str, str]:
    """Return ``{note_id: styled_markup}`` for notes carrying inline formatting."""
    from bibr.utils.inline_markup import BOLD, ITALIC, SUB, SUP, StyledText

    root = _note_root(doc, part_attr=part_attr, reltype=reltype)
    if root is None:
        return {}

    w_r = f"{{{_W_NAMESPACE}}}r"
    w_t = f"{{{_W_NAMESPACE}}}t"
    w_nbh = f"{{{_W_NAMESPACE}}}noBreakHyphen"
    w_rpr = f"{{{_W_NAMESPACE}}}rPr"
    w_b = f"{{{_W_NAMESPACE}}}b"
    w_i = f"{{{_W_NAMESPACE}}}i"
    w_va = f"{{{_W_NAMESPACE}}}vertAlign"
    w_val = f"{{{_W_NAMESPACE}}}val"
    off_vals = frozenset({"0", "false", "off"})

    def run_style(run) -> int:
        rpr = run.find(w_rpr)
        if rpr is None:
            return 0
        st = 0
        b = rpr.find(w_b)
        if b is not None and (b.get(w_val) or "").lower() not in off_vals:
            st |= BOLD
        i = rpr.find(w_i)
        if i is not None and (i.get(w_val) or "").lower() not in off_vals:
            st |= ITALIC
        va = rpr.find(w_va)
        if va is not None:
            v = (va.get(w_val) or "").lower()
            if v == "superscript":
                st |= SUP
            elif v == "subscript":
                st |= SUB
        return st

    out: dict[str, str] = {}
    for note in root.iterchildren(f"{{{_W_NAMESPACE}}}{tag}"):
        note_type = note.get(f"{{{_W_NAMESPACE}}}type")
        if note_type in ("separator", "continuationSeparator"):
            continue
        note_id = note.get(f"{{{_W_NAMESPACE}}}id")
        if note_id is None:
            continue
        builder = StyledText()
        has_text = False
        last_space = True
        for node in note.iter():
            ntag = node.tag
            if not isinstance(ntag, str):
                continue
            if ntag == w_r:
                st = run_style(node)
                for child in node:
                    ctag = child.tag
                    if ctag == w_t and child.text:
                        builder.add(child.text, st)
                        has_text = True
                        last_space = child.text[-1].isspace()
                    elif ctag == w_nbh:
                        builder.add("-", st)
                        has_text = True
                        last_space = False
                    elif ctag in _NOTE_SEPARATORS and has_text and not last_space:
                        builder.add(" ")
                        last_space = True
            elif ntag == f"{{{_W_NAMESPACE}}}p" and has_text and not last_space:
                builder.add(" ")
                last_space = True
        if markup := builder.markup():
            out[note_id] = markup
    return out


def load_footnotes(doc) -> dict[str, str]:
    """Return ``{footnote_id: text}`` for all real footnote entries.

    Returns an empty dict when the document has no footnotes part.
    """
    return _load_notes(doc, part_attr="footnotes_part", reltype=FOOTNOTES_REL, tag="footnote")


def load_endnotes(doc) -> dict[str, str]:
    """Return ``{endnote_id: text}`` for all real endnote entries.

    Endnotes were previously not read at all, so a document whose notes — or
    whose entire bibliography, the humanities convention — are endnotes rather
    than footnotes lost every one of them silently.
    """
    return _load_notes(doc, part_attr="endnotes_part", reltype=ENDNOTES_REL, tag="endnote")


def load_footnote_styles(doc) -> dict[str, str]:
    """Return ``{footnote_id: styled_markup}`` for formatted footnotes."""
    return _load_note_styles(doc, part_attr="footnotes_part", reltype=FOOTNOTES_REL, tag="footnote")


def load_endnote_styles(doc) -> dict[str, str]:
    """Return ``{endnote_id: styled_markup}`` for formatted endnotes."""
    return _load_note_styles(doc, part_attr="endnotes_part", reltype=ENDNOTES_REL, tag="endnote")
