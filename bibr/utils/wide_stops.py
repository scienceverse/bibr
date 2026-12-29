"""Sentence ends of Chinese and Japanese text.

These scripts end a sentence with a full stop of their own ("。") and put no space behind it. The
sentence model misses many of them, so :func:`cut_behind_wide_stops` cuts its sentences once more,
but only where no doubt is left: outside brackets and quotation marks, and with the next sentence
right behind the stop. All else stays with the model: "「はい。」と", "。[1]", "。①", "？".
"""

from __future__ import annotations

import re
from itertools import accumulate, cycle

_LETTER = r"\u3005-\u3007\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ffff"
_PAIRS = {
    "(": ")",
    "（": "）",
    "[": "]",
    "［": "］",
    "{": "}",
    "｛": "｝",
    "【": "】",
    "〔": "〕",
    "「": "」",
    "『": "』",
    "｢": "｣",
    "《": "》",
    "〈": "〉",
    "“": "”",
    "‘": "’",
    "«": "»",
}
# Papers mix wide and narrow brackets: "（图 1)".
_SAME = {"）": ")", "］": "]", "｝": "}"}
_CLOSING = frozenset(_PAIRS.values())

# No sentence begins with the particles "を", "の" and "的". A digit before the stop and one behind it
# are a number ("3。5 mg"), Latin letters around it an abbreviation ("Fig。1"), and a "C" behind a
# digit is a temperature ("37。C"). A small number behind the stop can be the mark of a note when a
# sign, a letter or nothing follows it: "。1)", "。12然而", "。12《史记》".
_NOTE = rf"\d{{1,3}}(?:[)）\]］,，、~～〜—–-]|\s*+(?:$|[{_LETTER}《「『“\"]))"
_STOP = re.compile(
    rf"[。｡]\s*(?=(?![をの的])[{_LETTER}])"
    rf"|(?<![A-Za-z\d])[。｡]\s*(?=(?!{_NOTE})\d)"
    rf"|(?<![A-Za-z\d)）])(?<![\d)）]\s)[。｡]\s*(?=[A-Z])"
    rf"|(?<=[\d)）])[。｡]\s*(?=[A-Z])(?![CF](?![A-Za-z]))"
)
# Japanese papers that write "，．" end their sentences with this one. Elsewhere it can stand in a
# name, a label, a reference or a number as well: "約翰．杜威", "図．", "［J］．", "係数は．87".
_JAPANESE_STOP = re.compile(rf"(?<=[\u3041-\u3096])．\s*(?=(?![をの])[{_LETTER}A-Z])")
_WORDS = re.compile(rf"([{_LETTER}])|[^\W\d_{_LETTER}]{{2,}}")
_SIGN = re.compile(r"\w")
# Less than this before the stop is a label: "注。", "1。".
_SHORTEST = 3


def _pairs_around(text: str) -> list[int]:
    """For each character, how many pairs of brackets or quotation marks it stands in.

    A bracket without its partner does not count, so that one lost by the OCR hides nothing.
    """
    turn = cycle("“”")
    change = [0] * (len(text) + 1)
    waiting: list[tuple[int, str]] = []
    for place, sign in enumerate(text):
        if sign == '"':
            sign = next(turn)
        if sign in _PAIRS:
            closing = _PAIRS[sign]
            waiting.append((place, _SAME.get(closing, closing)))
        elif waiting and sign in _CLOSING:
            wanted = _SAME.get(sign, sign)
            for back in range(len(waiting) - 1, max(-1, len(waiting) - 5), -1):
                start, partner = waiting[back]
                if partner == wanted:
                    change[start] += 1
                    change[place] -= 1
                    del waiting[back:]
                    break
    return list(accumulate(change[: len(text)]))


def sentence_starts(text: str) -> list[int]:
    """The places in the paragraph *text* where a sentence begins behind a full stop."""
    pattern = _STOP if "。" in text or "｡" in text else _JAPANESE_STOP
    stops = list(pattern.finditer(text))
    if not stops:
        return []
    letters = words = 0
    for word in _WORDS.finditer(text):
        if word[1]:
            letters += 1
        else:
            words += 1
    if letters <= 2 * words:  # An example in a paper of another language.
        return []
    pairs = _pairs_around(text)
    return [stop.end() for stop in stops if not pairs[stop.start()]]


def cut_behind_wide_stops(sentences: list[str]) -> list[str]:
    """The *sentences* of a paragraph, cut behind each clear full stop of Chinese or Japanese."""
    text = "".join(sentences)
    starts = sentence_starts(text)
    if not starts:
        return sentences
    cut: list[str] = []
    begin = end = used = 0
    for sentence in sentences:
        end += len(sentence)
        while used < len(starts) and starts[used] < end:
            start = starts[used]
            used += 1
            if len(_SIGN.findall(text, begin, start)) >= _SHORTEST:
                cut.append(text[begin:start])
                begin = start
        cut.append(text[begin:end])
        begin = end
    return cut
