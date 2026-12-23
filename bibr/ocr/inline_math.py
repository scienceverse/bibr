"""Inline LaTeX in OCR text, read as plain text with formatting.

PaddleOCR-VL writes every raised or lowered character, every symbol and most
statistics as LaTeX: ``\\(...\\)`` in text regions and ``$...$`` in table cells.
"Smith``\\(^{1,2}\\)``" is a name with two raised numbers, and
``\\(F(1, 23) = 5.02\\)`` is a printed test result. Every later step expects what
a PDF text layer gives: the printed characters ("Smith1,2"), and separately which
of them are raised. :func:`read_inline_math` turns the one into the other.

Display formulas stay LaTeX; they are regions of their own. For OCR models whose text
stays as it is (GLM-OCR), :mod:`bibr.ocr.markup_styles` reads the same markers late, for
the export's ``formatted`` field only.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator

from bibr.input.consolidate_text import LATEX_SYMBOLS
from bibr.utils.inline_markup import BOLD, ITALIC, SUB, SUP, StyledText

# Printed text in one style each (the bits of bibr.utils.inline_markup).
_Runs = list[tuple[str, int]]

_STYLE_COMMANDS = {
    "textit": ITALIC,
    "mathit": ITALIC,
    "emph": ITALIC,
    "textsl": ITALIC,
    "textbf": BOLD,
    "mathbf": BOLD,
    "boldsymbol": BOLD,
    "bm": BOLD,
    "pmb": BOLD,
    "textsuperscript": SUP,
    "textsubscript": SUB,
}
_ACCENTS = {
    "hat": "\u0302",
    "widehat": "\u0302",
    "bar": "\u0304",
    "overline": "\u0304",
    "tilde": "\u0303",
    "widetilde": "\u0303",
    "vec": "\u20d7",
    "dot": "\u0307",
    "ddot": "\u0308",
    "acute": "\u0301",
    "grave": "\u0300",
    "check": "\u030c",
    "breve": "\u0306",
    "mathring": "\u030a",
}
# Commands that print nothing; the bracket after ``\big`` is a character of its own.
_SILENT_RE = re.compile(r"middle|[Bb]igg?[lr]?|(?:display|text|script)style|(?:no)?limits")
_SPACES = frozenset([",", ";", ":", ">", " ", "\n", "\\", "quad", "qquad", "enspace", "thinspace"])
_COMMAND_RE = re.compile(r"\\([A-Za-z]+|.)", re.DOTALL)
# Not a folder of a path ("C:\data\in\x").
_BARE_SYMBOL_RE = re.compile(r"(?<![A-Za-z\\])\\(?:[A-Za-z]{2,}|%)(?!\\)")
_SPACE_RE = re.compile(r"\s+")
# What can follow ``\left`` and ``\right``; a dot prints nothing.
_BRACKET_RE = re.compile(r"[.()\[\]|<>/]|\\[{}|]")
# "a+b" needs brackets next to a fraction bar, "2.5" does not.
_SIMPLE_TERM_RE = re.compile(r"[\w.,%°′]*")
_ROOT_INDEX_RE = re.compile(r"\s*\[([^\[\]]*)\]")
_ROOTS = {"3": "∛", "4": "∜"}
# Deeper nesting does not occur in print. Beyond it the braces are dropped.
_MAX_DEPTH = 40

_PAREN_MATH_RE = re.compile(r"\\\(((?:[^\\\n]|\\[^()\n])+?)\\\)")
# No span crosses a dollar sign, and none starts or ends with a space.
_DOLLAR_MATH_RE = re.compile(r"(?<![\\$])\$(?![\s$])((?:[^$\\\n]|\\.)+)(?<!\s)\$(?!\$)")
_LATEX_RE = re.compile(r"[\^_]\{|\\.")
# A formula without LaTeX in it; see _is_plain_math.
_PLAIN_MATH_RE = re.compile(r"\d[\d.,]*(?:\s*[\^_×·±*/=<>+\-].*)?|(?![\d,;:!?)\]}/]).*(?<![(\[{/])")


class _Reader:
    """Reads the LaTeX of one inline formula, left to right."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.pos = 0

    def read(self) -> _Runs:
        runs: _Runs = []
        while self.pos < len(self.source):
            runs += self._sequence(0)
            self.pos += 1  # a closing brace that nothing opened
        return runs

    def _peek(self) -> str:
        return self.source[self.pos : self.pos + 1]

    def _skip_spaces(self) -> bool:
        space = _SPACE_RE.match(self.source, self.pos)
        if space:
            self.pos = space.end()
        return space is not None

    def _sequence(self, depth: int) -> _Runs:
        """Everything up to the brace that closes this group, or to the end."""
        runs: _Runs = []
        while (ch := self._peek()) and ch != "}":
            if ch in "^_":
                self.pos += 1
                runs += self._script(SUP if ch == "^" else SUB, depth)
            elif not self._skip_spaces():
                runs += self._atom(depth)
            elif self._peek() not in ("^", "_") and not self.source.startswith("\\right", self.pos):
                runs.append((" ", 0))  # but a script and a bracket stay with what is before them
        return runs

    def _atom(self, depth: int) -> _Runs:
        """One group, command or character."""
        ch = self._peek()
        if ch == "{":
            self.pos += 1
            if depth >= _MAX_DEPTH:
                return []
            runs = self._sequence(depth + 1)
            self.pos += 1
            return runs
        if ch == "\\":
            return self._command(depth)
        self.pos += 1
        return [(" " if ch in "~&" else ch, 0)]

    def _argument(self, depth: int) -> _Runs:
        """What a command or a script applies to: the next group, command or character."""
        self._skip_spaces()
        if depth >= _MAX_DEPTH or self._peek() in ("", "}", "^", "_"):
            return []
        return _trimmed(self._atom(depth + 1))

    def _script(self, bit: int, depth: int) -> _Runs:
        runs = self._argument(depth)
        text = _text(runs)
        if text in ("∘", "°"):  # "20^{\circ}C" prints a degree sign
            return [("°", 0)]
        if text and set(text) == {"′"}:
            return runs
        return [(text, style if style & (SUB | SUP) else style | bit) for text, style in runs]

    def _command(self, depth: int) -> _Runs:
        command = _COMMAND_RE.match(self.source, self.pos)
        if command is None:  # a backslash at the very end
            self.pos += 1
            return []
        self.pos = command.end()
        name = command[1]
        if name in _SPACES:
            return [(" ", 0)]
        if name == "!":  # a negative space
            return []
        if not name.isalpha():  # "\%", "\{"
            return [(name, 0)]
        if name in _STYLE_COMMANDS:
            return [(text, style | _STYLE_COMMANDS[name]) for text, style in self._argument(depth)]
        if name in _ACCENTS:
            runs = self._argument(depth)
            if len(_text(runs)) == 1:
                runs = [(unicodedata.normalize("NFC", _text(runs) + _ACCENTS[name]), runs[0][1])]
            return runs
        if name in ("frac", "dfrac", "tfrac"):
            above = _bracketed(self._argument(depth))
            # "1\frac{1}{2}" is one and a half, not 11/2.
            whole = self.source[command.start() - 1 : command.start()].isdigit()
            gap = [(" ", 0)] if whole else []
            return [*gap, *above, ("/", 0), *_bracketed(self._argument(depth))]
        if name == "binom":
            above = self._argument(depth)
            return [("(", 0), *above, (" ", 0), *self._argument(depth), (")", 0)]
        if name == "sqrt":
            root = [("√", 0)]
            if index := _ROOT_INDEX_RE.match(self.source, self.pos):
                self.pos = index.end()
                power = index[1].strip()
                root = [(_ROOTS[power], 0)] if power in _ROOTS else [(power, SUP), *root]
            return [*root, *_bracketed(self._argument(depth))]
        if name in ("left", "right"):  # "\left( a \right)" prints (a)
            bracket = _BRACKET_RE.match(self.source, self.pos)
            if bracket is None:
                return []
            self.pos = bracket.end()
            if name == "left":
                self._skip_spaces()
            return [] if bracket[0] == "." else [(bracket[0][-1], 0)]
        if _SILENT_RE.fullmatch(name):
            return []
        if name in ("begin", "end"):
            if _text(self._argument(depth)) == "array" and name == "begin":
                self._argument(depth)  # its columns
            return [(" ", 0)]
        if symbol := LATEX_SYMBOLS.get("\\" + name):
            if symbol.isalpha():
                # "\Delta T" prints ΔT: the space only ends the command's name.
                before = self.pos
                if self._skip_spaces() and not (self._peek().isalnum() or self._peek() == "\\"):
                    self.pos = before
            return [(symbol, 0)]
        if self._peek() == "{":
            # "\text{...}", "\mathrm{...}" and any unknown command around a group
            return self._atom(depth)
        # "\ln", "\cos": the name itself is printed
        return [(name + " " if self._peek() == "\\" else name, 0)]


def _text(runs: _Runs) -> str:
    return "".join(text for text, _style in runs)


def _trimmed(runs: _Runs) -> _Runs:
    """*runs* without the spaces at either end."""
    start, end = 0, len(runs)
    while start < end and runs[start][0].isspace():
        start += 1
    while end > start and runs[end - 1][0].isspace():
        end -= 1
    return runs[start:end]


def _single_spaced(runs: _Runs) -> _Runs:
    """*runs* with one space where several follow each other ("5 \\text{ min}")."""
    out: _Runs = []
    after_space = False
    for text, style in runs:
        if after_space:
            text = text.lstrip()
        if text:
            out.append((text, style))
            after_space = text[-1].isspace()
    return out


def _bracketed(runs: _Runs) -> _Runs:
    return runs if _SIMPLE_TERM_RE.fullmatch(_text(runs)) else [("(", 0), *runs, (")", 0)]


def _is_plain_math(content: str, span: re.Match[str]) -> bool:
    """Whether two dollar signs with no LaTeX between them enclose a formula.

    They can also be two amounts of money ("$5-$10") or two columns in R
    ("df$y ~ df$x"). Then a word touches one of them from outside, which happens
    with a formula only in "the $n$th".
    """
    if content[span.start() - 1 : span.start()].isalnum():
        return False
    behind = content[span.end() : span.end() + 1]
    if behind.isalnum() and not (span[1].isalpha() and len(span[1]) == 1 and behind.islower()):
        return False
    return _PLAIN_MATH_RE.fullmatch(span[1]) is not None


def _spans(content: str) -> Iterator[tuple[int, int, str]]:
    r"""Start, end and LaTeX of each inline formula in *content*.

    ``$...$`` is looked for only between the ``\(...\)`` spans.
    """
    done = 0
    parens = _PAREN_MATH_RE.finditer(content) if "\\(" in content else iter(())
    for paren in [*parens, None]:
        stop = paren.start() if paren else len(content)
        while dollar := _DOLLAR_MATH_RE.search(content, done, stop):
            if _LATEX_RE.search(dollar[1]) or _is_plain_math(content, dollar):
                yield dollar.start(), dollar.end(), dollar[1]
                done = dollar.end()
            else:
                done = dollar.start() + 1
        if paren:
            yield paren.start(), paren.end(), paren[1]
            done = paren.end()


def _with_bare_symbols(text: str) -> str:
    r"""*text* with the symbols that stand outside of any formula ("6.72 \pm 1.2")."""
    if "\\" not in text:
        return text
    return _BARE_SYMBOL_RE.sub(
        lambda m: "%" if m[0] == "\\%" else LATEX_SYMBOLS.get(m[0], m[0]), text
    )


def read_inline_math(content: str) -> tuple[str, str | None]:
    """*content* with its inline formulas as printed, and the same text as a styled source.

    The styled source (:mod:`bibr.utils.inline_markup`) is None when nothing in it is
    raised, lowered, bold or italic. Text without inline LaTeX is returned as it is.
    """
    if "$" not in content and "\\" not in content:
        return content, None
    out = StyledText()
    done = 0
    for start, end, source in _spans(content):
        out.add(_with_bare_symbols(content[done:start]))
        for text, style in _single_spaced(_trimmed(_Reader(source).read())):
            out.add(text, style)
        done = end
    out.add(_with_bare_symbols(content[done:]))
    return out.text, out.markup()
