"""An abstract without what the language model copied in front of it.

The model is asked for the prose of the abstract. A small one now and then
copies the heading over it as well ("Abstract Radiotherapy for ...", "RESUMO: O
vírus ..."), and under a heading with no text of its own it goes on copying
into the line that closes the prompt.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

from bibr.front_tagger.assemble import _ABSTRACT_LABEL_RE, _strip_abstract_label

# A line of bibr.clients.prompts.fence, which fences the paper's text in every prompt.
_PROMPT_FENCE_RE = re.compile(r"\s*-{3} [0-9a-f]{32} (?:START|END) -{3}\s*")
# Letters after a bare label with which a printed row has to open.
_OPENING = 30


def _letters(text: str) -> str:
    return "".join(
        char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum()
    )


def without_copied_label(abstract: str, rows: Iterable[str]) -> str:
    """``abstract`` without its heading word and without a line of the prompt.

    The word goes where it is punctuated ("Abstract.", "RESUMO:"), set in
    capitals or all there is. A bare one goes only where one of the printed
    *rows* opens with the words after it: "Abstract Meaning Representation
    (AMR) is ..." stays as printed.
    """
    text = _PROMPT_FENCE_RE.sub(" ", abstract).strip()
    label = _ABSTRACT_LABEL_RE.match(text)
    if not label:
        return text
    rest = text[label.end() :]
    if not rest:
        return ""
    stripped = _strip_abstract_label(text, bare=False)
    if stripped != text:
        return stripped
    opening = _letters(rest[: 3 * _OPENING])[:_OPENING]
    if len(opening) < _OPENING:
        return text
    printed = any(_letters(row[: 3 * _OPENING]).startswith(opening) for row in rows)
    return rest if printed else text
