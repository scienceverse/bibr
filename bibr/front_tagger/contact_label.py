"""Find the author for correspondence under a label far behind the title page.

German journals close a paper with "Korrespondenzadresse": the name, with titles,
the address, and the e-mail address, on rows of their own.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bibr.extract.front_role_features import FrontRegion
    from bibr.front_tagger.assemble import TaggedFrontMatter
    from bibr.schemas import AuthorLLM

_LABEL_RE = re.compile(
    r"\s*(?:korrespondenz(?:adresse|anschrift|autor(?:in)?)|kontaktadresse)"
    r"[^\S\r\n]*+:?[^\S\r\n]*+(?:[\r\n]|$)",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"(?<![\w.+-])[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){0,8}\.[A-Za-z]{2,}")
_WORD_RE = re.compile(r"[^\W\d_]+(?:[-‐‑'’][^\W\d_]+)*")
# The rows below the label that can belong to it, and the regions they stand in.
_MAX_ROWS = 9
_MAX_REGIONS = 4


def _names(row: str, author: AuthorLLM) -> bool:
    """Whether *row* prints the author: the family name behind a given name or its initial."""
    from bibr.front_tagger.assemble import _fold

    words = [_fold(word) for word in _WORD_RE.findall(row)]
    family = [_fold(word) for word in _WORD_RE.findall(author.family or "")]
    given = {_fold(word) for word in _WORD_RE.findall(author.given or "")}
    given |= {name[:1] for name in given}
    return bool(family) and any(
        words[at : at + len(family)] == family and words[at - 1] in given
        for at in range(1, len(words) - len(family) + 1)
    )


def with_labelled_contact(
    regions: Sequence[FrontRegion], result: TaggedFrontMatter
) -> TaggedFrontMatter:
    """Mark the author named under the label, if the title page marks none."""
    from bibr.schemas import AuthorsLLM

    authors = result.byline.authors if result.byline else []
    if not authors or any(author.corresponding for author in authors):
        return result
    ordered = sorted(regions, key=lambda region: (region.page, region.index))
    for at, region in enumerate(ordered):
        label = _LABEL_RE.match(region.text)
        if label is None:
            continue
        rows = region.text[label.end() :].splitlines()
        for below in ordered[at + 1 : at + _MAX_REGIONS]:
            if below.page == region.page:
                rows += below.text.splitlines()
        rows = [row for row in rows if row.strip()][:_MAX_ROWS]
        named = [author for author in authors if rows and _names(rows[0], author)]
        if len(named) != 1:
            continue
        email = named[0].email or next(
            (found[0] for row in rows[1:] if (found := _EMAIL_RE.search(row))), None
        )
        marked = named[0].model_copy(update={"corresponding": True, "email": email})
        everybody = [marked if author is named[0] else author for author in authors]
        return replace(result, byline=AuthorsLLM(authors=everybody))
    return result


__all__ = ["with_labelled_contact"]
