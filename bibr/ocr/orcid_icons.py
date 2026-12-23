"""The ORCID icon in OCR text.

Many papers print the round green icon behind an author's name. PaddleOCR-VL
reads it as a word or a sign ("Sooyoung Kim iD,1", "Siavash Iravani ⓘ"). A PDF
text layer holds no such word, and it separates a name from its affiliation
numbers.
"""

from __future__ import annotations

import re

# Affiliation keys that the model writes as raised Unicode letters: "Ada Kim iDᵃ".
_RAISED_LETTERS = "ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻª"
_ICON_RE = re.compile(
    r"(?<!\s)\s*(?:i?ⓘ|🆔|\\\((?:\{\})?\^\{(?:\\[a-z]+\{)?(?:iD|ID)\}{1,2}\\\)"
    rf"|(?<![^\W_])(i[D⁰](?=[{_RAISED_LETTERS}])|iD(?![^\W_]|\s*[)\]=:+−/])))([ \t]*)"
)
# Other readings, told by their place between a name and its ORCID address.
_BEFORE_ADDRESS_RE = re.compile(
    r"(?<=[^\W\d_])[ \t]+(?:I{1,2}D|©|®)(?=\s+(?:https?://)?(?:www\.)?orcid\.org/)"
)
_WORD_BEFORE_RE = re.compile(r"([^\W\d_]+)[^\w\s]*\Z")
_WORD_BEHIND_RE = re.compile(rf"[^\W\d_{_RAISED_LETTERS}]{{2,}}")
# "ORCID ID", "Contributor ID", "ID (iD)": here it is no icon.
_ID_NAMES = frozenset({"orcid", "id", "author", "contributor", "researcher"})
# Small words that can follow an author's name; "the iD editor" has no icon.
_FOLLOW_A_NAME = frozenset({"and", "und", "et", "en", "og", "och", "https", "http", "www", "orcid"})
# As far back as the word in front of an icon is looked for.
_WORD_WINDOW = 60


def without_orcid_icons(content: str) -> str:
    """*content* without the ORCID icons behind its names.

    Where nothing but the icon stands between two names, each is printed on a
    line of its own, and a line break takes the icon's place.
    """

    def word_before(icon: re.Match[str]) -> str:
        head = content[max(0, icon.start() - _WORD_WINDOW) : icon.start()]
        word = _WORD_BEFORE_RE.search(head)
        return word[1] if word else ""

    def before_address(icon: re.Match[str]) -> str:
        return icon[0] if word_before(icon).lower() in _ID_NAMES else ""

    def replacement(icon: re.Match[str]) -> str:
        before = word_before(icon)
        behind = _WORD_BEHIND_RE.match(content, icon.end())
        if icon[1]:  # "iD" can be a word of the text: "ORCID iD", "the iD editor", "x = iD"
            if before.lower() in _ID_NAMES or (len(before) > 1 and before.islower()):
                return icon[0]
            if behind and behind[0].islower() and behind[0] not in _FOLLOW_A_NAME:
                return icon[0]
            if icon.start() and content[icon.start() - 1] in "([=:+−/":
                return icon[0]
        return "\n" if before and behind and behind[0][0].isupper() else icon[2]

    if "orcid.org" in content:
        content = _BEFORE_ADDRESS_RE.sub(before_address, content)

    return _ICON_RE.sub(replacement, content)
