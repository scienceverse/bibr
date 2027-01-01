"""Equation extraction from paper sentences.

Extracts decomposed statistical expressions (e.g. ``t(28) = 3.42, p < .001``)
and LaTeX equations (e.g. ``$\\alpha = 0.05$``) from sentence text into
structured ``PaperEquation`` components with ``lhs/df/comp/rhs`` fields
(degrees of freedom shown parenthetically on the LHS, e.g. ``t(28)``, are
split into a separate ``df`` field: ``lhs="t", df="28"``).

Four-pass strategy:
1. **Parenthesized statistical groups** — find ``(...)`` containing statistical
   patterns and decompose each statistic in it into lhs/comp/rhs.
2. **Bare statistical expressions** — scan the sentence for stat expressions
   outside parenthesized groups (e.g. comma-separated ``t(df)=…, p=…, d=…``
   after a closing paren).
3. **LaTeX-delimited equations** — parse ``$...$`` / ``$$...$$`` content for
   ``lhs = rhs`` structure.
4. **Broad equation detection** — a permissive regex (improved by Lisa
   DeBruine) catches remaining stat-like expressions (e.g. ``BF10``, ``ICC``,
   ``P``) that the structured passes missed.

A pass skips any match overlapping a component an earlier pass emitted, so no
two passes export the same printed statistic. Pass 1 groups each parenthesis;
the components of the later passes are grouped by where they are printed:
adjacent ones share a group, and one inside a pass-1 parenthesis joins its
group. Values are captured whole, as printed: scientific notation
(``2.3 × 10−5``, ``1e-10``), decimal commas (``0,05``) and ranges
(``.85–.94``). The passes read a line break as one character, and names and
values are exported on one line (``_single_char_line_breaks``,
``_print_on_one_line``).

Optional LLM fallback for sentences in methods/results sections that contain
parenthesized numeric groups but where regex extraction found nothing.
"""

import asyncio
import logging
import re
import unicodedata
from bisect import bisect_right
from collections.abc import Callable, Iterator

from bibr.clients.skipped import is_skipped
from bibr.exceptions import ProcessingError
from bibr.paper_contents import PaperEquation, PaperSection, PaperSentence

logger = logging.getLogger(__name__)

# (start, end) character range in a sentence's text
Span = tuple[int, int]

# ---------------------------------------------------------------------------
# Comparison operators (order matters: longer patterns first)
# ---------------------------------------------------------------------------

_COMP_PATTERN = r"(?:≤|≥|⩽|⩾|≈|≠|≪|≫|<=|>=|<<|>>|<|>|=|~)"

# LaTeX relations, as OCR prints them inside $...$ before late clean-up, and
# the operator _normalize_comp maps each to.
_LATEX_COMPS = {
    r"\le": "≤",
    r"\leq": "≤",
    r"\leqslant": "≤",
    r"\ge": "≥",
    r"\geq": "≥",
    r"\geqslant": "≥",
    r"\ne": "≠",
    r"\neq": "≠",
    r"\approx": "≈",
    r"\sim": "~",
    r"\ll": "≪",
    r"\gg": "≫",
    r"\lt": "<",
    r"\gt": ">",
}
_LATEX_COMP_PATTERN = (
    r"(?:"
    + "|".join(re.escape(cmd) for cmd in sorted(_LATEX_COMPS, key=len, reverse=True))
    + r")(?![A-Za-z])"
)
_ANY_COMP_PATTERN = r"(?:" + _LATEX_COMP_PATTERN + r"|" + _COMP_PATTERN + r")"
_COMP_RE = re.compile(_ANY_COMP_PATTERN)

# ---------------------------------------------------------------------------
# Statistical LHS patterns
# ---------------------------------------------------------------------------

# Characters that continue a statistic's name, so no name starts right after
# one: ASCII word characters, Greek letters, superscript/subscript digits and
# letters, and the increment sign ∆ (U+2206) that PDF text layers and Word
# print for Δ. "η²p" is partial eta squared, not a p-value, and "ΔR²" is not
# R². Unicode \w would also stop a name printed flush against CJK text.
_NAME_CHARS = r"A-Za-z0-9_\u0370-\u03FF\u00B2\u00B3\u00B9\u2070-\u209F\u2206"

# A change in a statistic: "ΔR²", "Δχ²(1)", "∆AIC"
_DELTA = r"(?:[Δ∆]\s?)?"

# Chi-square, also as PDF text layers and eLife HTML flatten its superscript:
# "χ 2 = 148.9", "χ 2 (4) = 2.09"
_CHI_SQUARE = r"(?:χ|X)\s?[²2]"

# Test statistics with parenthesized/bracketed df: t(df), t[df], F(df1, df2),
# χ²(df), X²(df, N=n), r(df) (APA correlation), H(df) (Kruskal-Wallis), plus
# unparenthesized compact F degrees of freedom (F1,97, F 1, 97) and Unicode
# subscript degrees of freedom (t₃₁, χ²₁, F₁,₉₇).
_DF_STAT_NAMES = r"(?:F|t|r|H|" + _CHI_SQUARE + r")"
_COMPACT_F_WITH_DF = r"F\s?\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?"
_SUBSCRIPT_DF = r"[₀₁₂₃₄₅₆₇₈₉]+(?:\.[₀₁₂₃₄₅₆₇₈₉]+)?"
_SUBSCRIPT_DF_PAIR = _SUBSCRIPT_DF + r"(?:\s*,\s*" + _SUBSCRIPT_DF + r")?"
_STAT_WITH_DF = re.compile(
    r"(?:"
    + _DF_STAT_NAMES
    + r"\s*(?:\(\s*[\d.,\s=Nn]+\s*\)|\[\s*[\d.,\s=Nn]+\s*\])|"
    + _COMPACT_F_WITH_DF
    + r")"
)
# χ² as OCR prints it inside $...$: "\chi^2", "\chi^{2}"
_LATEX_CHI_SQUARE = r"(?:\\chi|X)\s*\^\s*(?:2|\{\s*2\s*\})"

# Named / adjusted / plural p-values kept under their own printed name (never
# silently collapsed to bare "p"):
# - "P for trend = 0.03", "P for interaction = 0.02", "P-value for trend < .001",
#   "Pfor trend = 0.569", "P for heterogeneity = 0.41"
# - "pFWE", "pFWER", "pFDR", "p_adj", "p Bonferroni", "Pinteraction", "Pmeta",
#   "Ptrend", "Phet", "Pdiff", "Pclose", "pHWE", "P_int" (not lowercase "pint")
# - "p-value(s)", "p value(s)", "p_value(s)", "p_val(s)", "Pval"
# - "ps < .001", "Ps ≤ .01", "p's > .10", "p’s < .05" (not uppercase "PS")
_P_SEP = r"(?:_|\s?[-‐‑–]\s?|\s)"
_P_FOR_SEP = r"(?:\s?[-‐‑–]\s?|_|\s+)"
_P_VAL_WORD = r"(?:val(?:ue)?s?|Val(?:ue)?s?|VAL(?:UE)?S?)"
_P_VALUE_NAME = rf"[pP](?:\s?[-‐‑–]\s?|[_.]|\s)?{_P_VAL_WORD}"
_P_FOR_QUALIFIER = (
    r"(?i:(?:(?:linear|quadratic|cubic|non[-‐‑–]?linear|overall)\s+)?trend"
    r"|interactions?|heterogeneity|homogeneity|differences?"
    r"|non[-‐‑–]?linearity|linearity|effect\s+modification|overall|comparison)"
)
_FOR_P_NAMES = (
    rf"(?:{_P_VALUE_NAME}|[pP])"
    r"(?:\s?[-‐‑–]\s?|_|\s*)(?i:for)"
    rf"{_P_FOR_SEP}{_P_FOR_QUALIFIER}"
)
_ADJUSTED_P_NAMES = (
    rf"(?:[pP]{_P_SEP}?"
    r"(?:FWER?|fwer?|FDR|fdr|adj(?:usted)?|Adj(?:usted)?|ADJ(?:USTED)?"
    r"|Bonf(?:erroni)?|bonf(?:erroni)?|BONF(?:ERRONI)?|Holm|holm|HOLM"
    r"|Mantel|mantel|MANTEL|corr(?:ected)?|Corr(?:ected)?|CORR(?:ECTED)?"
    r"|BH|BY|uncorr(?:ected)?|Uncorr(?:ected)?|UNCORR(?:ECTED)?"
    r"|exact|Exact|EXACT|perm(?:utation|uted)?|Perm(?:utation|uted)?|PERM(?:UTATION|UTED)?"
    r"|interaction|Interaction|INTERACTION|meta|Meta|META|trend|Trend|TREND"
    r"|het(?:erogeneity)?|Het(?:erogeneity)?|HET(?:EROGENEITY)?"
    r"|diff(?:erence)?|Diff(?:erence)?|DIFF(?:ERENCE)?"
    r"|close|Close|CLOSE|HWE|hwe"
    r"|nominal|Nominal|NOMINAL|combined|Combined|COMBINED|pooled|Pooled|POOLED"
    r"|overall|Overall|OVERALL|empirical|Empirical|non[-‐‑–]?linear(?:ity)?"
    r"|one[-‐‑–\s]?sided|two[-‐‑–\s]?sided|one[-‐‑–\s]?tailed|two[-‐‑–\s]?tailed"
    r"|One[-‐‑–\s]?sided|Two[-‐‑–\s]?sided|One[-‐‑–\s]?tailed|Two[-‐‑–\s]?tailed)"
    rf"|p{_P_SEP}(?:int|Int|INT|unc|Unc|UNC)"
    rf"|P{_P_SEP}?(?:int|Int|INT|unc|Unc|UNC))"
)
_PLURAL_P_NAMES = r"[pP]['’]?s"

# Confidence interval LHS spellings (used both with explicit comparators and
# with comparator-less APA 7 bracketed intervals like "95% CI [1.1, 1.9]").
_CI_LHS_PATTERN = r"(?:\d{1,2}(?:\.\d+)?\s*%\s*CI|95\s*%?\s*CI|CI)"

# Simple named statistics (no parenthesized args)
_STAT_SIMPLE_NAMES = (
    r"(?:"
    # Confidence intervals, with their level ("90% CI", "99.9% CI") before CI
    + _CI_LHS_PATTERN
    + r"|R²|R2|adj\.\s*R²|adj\.\s*R2"  # R-squared variants
    # Eta and omega squared, partial or generalized, however the sub- and
    # superscript are printed: "η²p", "ηp²", "ηₚ²", "η_p²", "ηG²", "ηg²",
    # and as JATS, HTML and PDF text layers flatten them, "ηp2", "η2p",
    # "η2 p", "η 2 p", "η p 2" and "η 2". Read piecemeal, the p of "η 2 p = .05"
    # was a p-value.
    r"|η(?:[\s_]?[²2][\s_]?[pPₚGg]|[\s_]?[pPₚGg][\s_]?[²2]|[\s_]?[²2]|[pₚGg])?"
    r"|ω(?:[\s_]?[²2][\s_]?[pPₚGg]|[\s_]?[pPₚGg][\s_]?[²2]|[\s_]?[²2])"
    rf"|{_CHI_SQUARE}"  # chi-square printed without its df
    r"|aOR|aHR|aRR|IRR|OR|RR|HR"  # adjusted & unadjusted odds/risk/hazard/rate ratios
    r"|AIC|BIC|VIF"  # model fit
    r"|Mdn|SD|SE"  # descriptives (before single-letter)
    # Named / adjusted / plural p-values kept under their own printed name
    rf"|{_FOR_P_NAMES}"
    rf"|{_ADJUSTED_P_NAMES}"
    # A p-value by its full name: "P-value = 2.3 × 10−5", "p value < .05", "p_val = 0.01"
    rf"|{_P_VALUE_NAME}"
    # Plural p-values: "all ps < .001", "all p's > .10"
    rf"|{_PLURAL_P_NAMES}"
    # Spearman's r_s, and Cohen's d_z and d_av with the subscript flattened
    # as an HTML or PDF text layer prints it: "r s = .42", "d z = 0.30". A
    # tight "dz" is an integral's differential as often as a d_z.
    r"|r[\s_]?s|d[\s_](?:z|av)"
    r"|Cohen['\u2019]s\s+d(?:\s?(?:z|av))?"  # before its bare "d"
    # Statistical power, "1 − β = .80", before its bare β: read as β, a power of
    # .80 became an error rate of .80. The 1 of "Model 1 – β = .25" is a label's.
    r"|(?<!Model )(?<!Step )(?<!Study )(?<!Block )1\s?[-−–‐‑]\s?β"
    r"|[MNndfzZWUkrpdgβBb]"  # single-letter stats
    r")"
)

# "chi2(1, N = 100)" is a statistic's own df argument, not a parenthesized stat
# group of its own. Treating it as one emitted a bare "N = 100" and recorded
# the span, which then vetoed the correct full match in both later passes.
# The owner must be a whole name: the "r" ending "number (N = 100)" is not.
_DF_ARGUMENT_INNER_RE = re.compile(r"[\d.,\s=Nn]+")
_DF_ARGUMENT_OWNER_RE = re.compile(
    r"(?<!["
    + _NAME_CHARS
    + r"])"
    + _DELTA
    + r"(?:"
    + _DF_STAT_NAMES
    + r"|"
    + _LATEX_CHI_SQUARE
    + r")\s*$"
)
# A LaTeX statistic whose parenthesis is its df: "\chi^2(1)" has df "1",
# while "y(n)" and "P''(1)" are function values
_LATEX_DF_NAME_RE = re.compile(
    r"(?:\\Delta\s*|[Δ∆]\s?)?(?:" + _DF_STAT_NAMES + r"|" + _LATEX_CHI_SQUARE + r")"
)

# Full LHS pattern: either stat-with-df or simple stat name, optionally a
# change in it
_LHS_PATTERN = _DELTA + r"(?:" + _STAT_WITH_DF.pattern + r"|" + _STAT_SIMPLE_NAMES + r")"

# ---------------------------------------------------------------------------
# RHS patterns: decimals, decimal commas, scientific notation, ranges
# ---------------------------------------------------------------------------

# A power of ten written with its exponent: "10^-5", OCR LaTeX "10^{-5}",
# "10**-5", Unicode superscripts "10⁻⁵", or mixed superscript + ASCII digits
# ("10⁻5", "10⁻²0", "10⁻¹2") without absorbing trailing citation superscripts
# after an ASCII exponent ("10−6¹,²"). Appended to a literal "10".
_POWER = (
    r"(?:\s*(?:\^|\*\*)\s*"
    r"(?:\{\s*[+−–‐‑-]?\s*\d+\s*\}|\(\s*[+−–‐‑-]?\s*\d+\s*\)|[+−–‐‑-]?\s*\d+)"
    r"|[⁺⁻](?:[⁰¹²³⁴⁵⁶⁷⁸⁹]+\d*|\d+)"
    r"|[⁰¹²³⁴⁵⁶⁷⁸⁹]+\d*)"
)

# Mixed Latin-1 superscript + ASCII exponent digits ("²0", "¹07") without
# absorbing trailing citation superscripts after an ASCII exponent ("10−6¹,²").
_MIXED_EXP_DIGITS = r"(?:[⁰¹²³⁴⁵⁶⁷⁸⁹]+\d*|\d+)"

# Exponent of a number in scientific notation, as the extractor sees it
# (sentence text before late clean-up). Without it "p = 2.3 × 10−5" exported
# as "p = 2.3".
_EXPONENT = (
    # e notation without a sign, printed tight: "2.3e5", "8.0E04"
    r"(?:[eE]\d+"
    # with a sign, tight or spaced: "2.3e-5", "1E−06", "3.2 e -5"
    r"|\s*[eE]\s*[+−–‐‑-]\s*\d+"
    # times a power of ten: "× 10⁻⁵", "x 10^-4", "3.8∙10−35", OCR LaTeX
    # "\times 10^{-5}", "× 10−5" / "× 10‑4" / "× 103" where a JATS or PDF
    # text layer flattened the superscript, and mixed Latin-1 superscript +
    # ASCII digits ("4×10-²0", "1×10-¹07").
    r"|\s*(?:[×xX*·⋅∙]|\\times|\\cdot)\s*10(?:"
    + _POWER
    + r"|\s*[+−–‐‑-]\s*"
    + _MIXED_EXP_DIGITS
    + r"|\d+))"
)

# A whole number: not continued by a digit or a decimal fraction
_WHOLE = r"\d+(?!\d|[.,·⋅∙]\d)"
_MIXED_WHOLE = _MIXED_EXP_DIGITS + r"(?!\d|[.,·⋅∙]\d)"

# A power of ten ahead, whose "10" a "·" before it multiplies ("6·10−6" is
# 6 × 10⁻⁶): its exponent is a whole number, so "0·10–0·20" is a range
_POWER_OF_TEN_AHEAD = r"10(?:\s*(?:\^|\*\*)|[⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹]|\s*[+−–‐‑-]\s*" + _MIXED_WHOLE + r")"

_NUMBER = (
    # Grouped digits first: without it "1,204" matched only "1", so a sample
    # size was exported three orders of magnitude too small.
    r"\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\d)"
    # Decimal comma ("0,05", "3,45", "0,0001"): a comma between digits that
    # does not group thousands separates the fraction, and cutting there made
    # "p = 0,05" "p = 0". Not when a comma continues the run ("i = 1,2,3",
    # "2,3,7,8-TCDD", "k = 1,2,..."): that is a list. Degrees of freedom are
    # safe, since they belong to the LHS ("F(1,23)"), and the value lists that
    # APA prints ("p = .03, .04") put a space after the comma. A count takes
    # no decimal comma at all (_count_value).
    r"|\d+,\d+(?!\d|,[\d.…−–‐‑-])"
    r"|,\d+(?!\d|,[\d.…−–‐‑-])"
    r"|\d+\{,\}\d+"  # decimal comma in OCR LaTeX: "0{,}05"
    # Mid-dot decimal. PDF fonts map the raised decimal in "p=0·008" to
    # a middle dot, dot operator or bullet operator. Keep the printed glyph.
    r"|\d+[·⋅∙](?!" + _POWER_OF_TEN_AHEAD + r")\d+"
    r"|\d+(?:\.\d+)?"
    r"|\.\d+"
)

# A decimal coefficient followed by a negative power of ten can lose its
# multiplication sign in the text layer. Require a real minus, Unicode
# superscript minus, or a caret: "1.5 10–14" could be two columns, the second a range.
_IMPLICIT_PRODUCT = r"[1-9]\.\d+\s+10(?:(?:\^[−–‐‑-]|−)" + _WHOLE + r"|\u207b[⁰¹²³⁴⁵⁶⁷⁸⁹]+)"

# One printed value: a power of ten, or a number with an optional exponent
_VALUE = r"(?:10" + _POWER + r"|" + _IMPLICIT_PRODUCT + r"|(?:" + _NUMBER + r")" + _EXPONENT + r"?)"

# A dash spaced on one side only, then a whole number: a power of ten a text
# layer flattened, "p < 10 −9" and "P < 10− 3" from 10⁻⁹ and 10⁻³, and
# "p = 3.10 −9" from 3·10⁻⁹
_FLATTENED_EXPONENT = r"(?:\s+[−–‐‑-]|[−–‐‑-]\s+)" + _WHOLE

# A range is one value: cut at its dash, "r = .85–.94" read "r = .85". Its
# dash is tight or spaced on both sides, or an en dash after a space, as
# eLife HTML prints "η = 5.1×10 −4 –9.2 × 10 −4". A minus sign or hyphen
# after a space alone is the sign of the next number of a table flattened to
# text, "β = 0.21 −0.05 0.47", unless it is a flattened exponent. "p < 10−8"
# reads as a range too.
_RANGE_END = (
    r"(?:(?:[−–‐‑-]\s*|\s+[−–‐‑-]\s+|\s+–)[−–‐‑-]?" + _VALUE + r"|" + _FLATTENED_EXPONENT + r")?"
)

_RHS_PATTERN = (
    r"(?:"
    r"\[[\d.,;\s−–‐‑-]+\]"  # bracket range [a, b] or European [0,12; 0,45]
    r"|[−–‐‑-]?\s*" + _VALUE + _RANGE_END + r")"
)

# APA 7 bracketed confidence interval printed without an explicit comparator,
# e.g. "95% CI [1.1, 1.9]" or "95% CI: [0,12; 0,45]". Require two numeric
# endpoints so citation brackets like "CI [1]" never match; bare "CI [1, 2]"
# (plain integer pair without a percentage level) is also vetoed in
# _structured_component. Export uses normalized comp="=" (StatCompLiteral
# v13.0 requires one of the 10 standard comparators) while spans.py locates
# the exact printed slice so verbatim stays "95% CI [1.1, 1.9]".
_CI_ENDPOINT = r"[+−–‐‑-]?\s*(?:\d+(?:[.,·⋅∙]\d+)?|\.\d+)"
_BRACKET_CI_RHS_PATTERN = (
    r"\[\s*" + _CI_ENDPOINT + r"\s*(?:,|;|–|−|‐|‑|-|\bto\b)\s*" + _CI_ENDPOINT + r"\s*\]"
)
_BRACKET_CI_RE = re.compile(
    r"(?<!["
    + _NAME_CHARS
    + r"])"
    + _CI_LHS_PATTERN
    + r"(?![A-Za-z0-9_])\s*:?\s*"
    + _BRACKET_CI_RHS_PATTERN,
    re.UNICODE,
)
_BARE_INT_PAIR_BRACKET_RE = re.compile(r"^\[\s*\d+\s*,\s*\d+\s*\]$")

# ---------------------------------------------------------------------------
# Complete component pattern: lhs comp rhs (or APA 7 bracketed CI)
# ---------------------------------------------------------------------------


def _component_pattern(lhs: str) -> re.Pattern[str]:
    return re.compile(
        # A name starts neither inside another nor as a superscript: "l^b \geq 0"
        # holds no statistic b. A caret after a space is a footnote mark, as in
        # "*p < .05, ^p < .01".
        r"(?<![" + _NAME_CHARS + r"])(?<![A-Za-z0-9})]\^)"
        r"(?:"
        r"(?P<lhs>" + lhs + r")"
        r"(?![A-Za-z0-9_])"
        r"\s*"
        r"(?P<comp>" + _ANY_COMP_PATTERN + r")"
        r"\s*"
        r"(?P<rhs>" + _RHS_PATTERN + r")"
        r"|"
        r"(?P<ci_lhs>" + _CI_LHS_PATTERN + r")"
        r"(?![A-Za-z0-9_])"
        r"\s*:?\s*"
        r"(?P<ci_rhs>" + _BRACKET_CI_RHS_PATTERN + r")"
        r")",
        re.UNICODE,
    )


_COMPONENT_RE = _component_pattern(_LHS_PATTERN)
# Native XML keeps subscript degrees of freedom and Bayes factor indices in
# sentence text. The broad fallback only accepts ASCII digits in names.
_XML_COMPONENT_RE = _component_pattern(
    r"(?:BF[₀-₉]+|"
    + _DELTA
    + _DF_STAT_NAMES
    + r"\s*"
    + _SUBSCRIPT_DF_PAIR
    + r"|"
    + _LHS_PATTERN
    + r")"
)

# ---------------------------------------------------------------------------
# LaTeX equation detection
# ---------------------------------------------------------------------------

_LATEX_DISPLAY_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_LATEX_INLINE_RE = re.compile(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)")
# A LaTeX command. It makes a "$" before a digit open math rather than an
# amount (see _inline_math), as in "$2 \times 2$" and "$95 \% \mathrm{CI}$",
# and marks a broad-pass LHS as a LaTeX fragment that pass 3 handles.
_LATEX_COMMAND_RE = re.compile(r"\\[A-Za-z%]")
# A lone number, which makes "$0.5$" math too
_LONE_NUMBER_RE = re.compile(r"\s*\d[\d.,]*\s*")

# ---------------------------------------------------------------------------
# Broad equation detection — regex improved by Lisa DeBruine
# ---------------------------------------------------------------------------
# Catches stat-like expressions whose names the structured passes do not
# list (e.g. BF10, ICC, uppercase P, t without df).

_BROAD_OP_CHARS = "=<>~\u2248\u2260\u2264\u2265\u226a\u226b\u2a7d\u2a7e"
# Group 2 of _BROAD_EQUATION_RE is one or two of these, so a sentence without
# any cannot match — a necessary condition, not a heuristic. Measured on 86
# real exports (29,521 sentences) 5.3% carry one, and the broad pass is the
# most expensive of the four: ~25 ms/paper of the shared serve event loop.
_BROAD_OP_PRESCAN_RE = re.compile("[" + re.escape(_BROAD_OP_CHARS) + "]")

# "Trivial" LaTeX: bare superscript/subscript of digits and commas (citation
# markers like ^{6} or ^{18,28}), not real mathematical content.
_TRIVIAL_LATEX_RE = re.compile(r"^[\^_]\{[\d,\s]+\}$")

_NUMERIC_ONLY_RE = re.compile(r"^-?\d+$")
# "i = 1", and "z \le - 1" as a display formula spaces it
_SMALL_INTEGER_RE = re.compile(r"^-?\s*\d$")

# Greek letters (both cases, and the increment sign ∆), so "ΔCFI" and "Δt"
# are names of their own rather than "CFI" and a t statistic
_BROAD_NAME_CHARS = r"\u0391-\u03A9\u03B1-\u03C9\u2206a-zA-Z\-_\.0-9\{\}\^\\²"

_BROAD_EQUATION_RE = re.compile(
    # A name starts at the start of its token. A match starting inside one
    # read the end of a name as the statistic ("x = 120" of "4x = 120"), and
    # on a long token without an operator every start rescanned the rest of
    # it, which is quadratic.
    r"(?<![" + _BROAD_NAME_CHARS + r"])"
    r"("  # group 1: lhs
    r"(?:(?:Cohen['\u2019]s|\d{1,2}%)\s+)?"  #   optional prefix
    r"[" + _BROAD_NAME_CHARS + r"]+"  #   statistic name
    r"(?:\s*\([^)]*\))?"  #   optional parenthesized args
    r")"
    r"\s*"
    r"([" + _BROAD_OP_CHARS + r"]{1,2})"  # group 2: comp
    r"\s*"
    r"("  # group 3: rhs
    r"[−–‐‑-]?10" + _POWER + r"|" + _IMPLICIT_PRODUCT + r"|"  #   power of ten
    #   number, e-5, × 10−5, 10 −9; a mid-dot decimal, 0·008 (stop before
    #   ·10-²0 so "P = 6·10-²0" does not swallow "·10" as a decimal fraction)
    r"(?:[+\-\u2010\u2011\u2212\u2013]*\d+(?:\.\d+)?(?=[·⋅∙]"
    + _POWER_OF_TEN_AHEAD
    + r")|[0-9.,·⋅∙+\-\u2010\u2011\u2212\u2013]*[0-9])(?:"
    + _EXPONENT
    + r"|"
    + _FLATTENED_EXPONENT
    + r")?"
    r"|\[[^\]]+\]"  #   or bracketed range
    r")",
    re.UNICODE,
)

# The broad pass exists for real statistic names that the structured patterns
# do not enumerate. Letting any ASCII word through turns prose such as
# ``dark green >60%`` into an equation. Keep the useful broad cases while
# requiring an LHS that actually resembles mathematical/statistical notation.
_PLAUSIBLE_BROAD_LHS_RE = re.compile(
    r"^[Δ∆]?(?:"
    r"Cohen['\u2019]s\s+d"
    r"|\d{1,2}%\s+CI"
    r"|[A-Z]{2,8}\d*"
    r"|(?:alpha|beta|gamma|delta|epsilon|theta|lambda|omega)"
    r"|[\u03B1-\u03C9]"
    r"|[A-Za-z]"
    r")(?:\s*\([^)]*\))?$"
)

# ---------------------------------------------------------------------------
# Matches that are not the statistic they look like
# ---------------------------------------------------------------------------

# A lowercase letter printed after a statistic's symbol and a space is that
# symbol's subscript, flattened by an HTML or PDF text layer: "p h = 0.74" (a
# Holm-adjusted p), "R m", "η p", "ε 2 p". Read alone it is another
# statistic: h is a test to Metacheck, p a p-value. (The names above read the
# common ones whole: "r s", "d z", "η 2 p".) The symbol stands alone: "CpxI-3R n = 49" is a group's n, and
# "versus P P < 0.05" a group P's p-value. Only a Greek symbol takes a
# subscript p: "Se d p<0.001" is a p-value.
_STANDALONE = r"(?<![A-Za-z0-9\u0370-\u03FF_.-])"
_GREEK_SYMBOL = r"[\u0370-\u03FF]\s?[²2]?"
_SUBSCRIPT_OWNER_RE = re.compile(_STANDALONE + r"(?:[pPrRdt]|" + _GREEK_SYMBOL + r")\s$")
_GREEK_SUBSCRIPT_OWNER_RE = re.compile(_STANDALONE + _GREEK_SYMBOL + r"\s$")

# A value that runs on was cut: an integer before "/" or ":" is a fraction, a
# time or a ratio ("b \leq 1/3", "t = 12:30"), and a number flush against a
# Greek letter or product sign a coefficient ("M \leq 14\eta M"), though
# "63.0\pm 9.0" is whole. A count before "/" is kept, cut at the slash:
# "n = 12/20 cells" is n = 12 of 20, and "n = 150/123 WT/KO" n = 150 and 123.
_INTEGER_RE = re.compile(r"[−–‐‑-]?\s*\d+")
_FRACTION_OR_TIME_RE = re.compile(r"[/:]\d")
_COEFFICIENT_RE = re.compile(
    r"\\(?:var)?(?:[Aa]lpha|[Bb]eta|[Gg]amma|[Dd]elta|epsilon|[Zz]eta|[Ee]ta|[Tt]heta|iota"
    r"|kappa|[Ll]ambda|mu|nu|[Xx]i|[Pp]i|rho|[Ss]igma|tau|[Uu]psilon|[Pp]hi|chi|[Pp]si"
    r"|[Oo]mega|cdot|times)(?![A-Za-z])"
)

# Counts are whole numbers, so a comma after a count's digits is no decimal
# comma: "n = 9,7 cells" lists two sample sizes, "(n=304,3% of ACSs)" runs
# into a percentage, and "n = 9380,37" into a citation number flattened from
# a superscript. The comma still groups thousands: "N = 1,204", and so does a
# space: "N = 11 360". Genuine part/whole sample counts ("n = 12/30",
# "N = 12/20 cells") keep their full "num/den" when LHS is n/N and 0 <= num <= den
# (rejecting two-group ratios like "n = 150/123 WT/KO" and dates "12/20/2024").
_COUNT_NAMES = frozenset({"n", "N", "k"})
_PART_WHOLE_NAMES = frozenset({"n", "N"})
_PART_WHOLE_SLASH_RE = re.compile(r"/(\d+)(?!\d|[./:]\d)")
_SLASH_GROUP_LABEL_RE = re.compile(r"\s+[A-Za-z]{1,12}/[A-Za-z]{1,12}\b")
# Unbraced raw LaTeX command immediately preceding a symbol (e.g. "\frac a b = 0.5",
# "\mathbf p = 0.05"): the symbol is a LaTeX argument, not a standalone statistic.
_UNBRACED_LATEX_PREFIX_RE = re.compile(
    r"\\(?:[dt]?frac|mathbf|boldsymbol|mathbb|mathcal|mathfrak|bm|vec|hat|bar|tilde|sqrt)"
    r"\s+(?:[A-Za-z0-9]+\s+)?$"
)
_SPACED_THOUSANDS_RE = re.compile(
    r"(?:[ \u00a0\u2009\u202f]\d{3})++"
    # Not a second value with its unit or its range: "n = 12 100 mg", "n = 12 120–140 kg".
    r"(?!\d|\.\d|\s?[–−‐‑-]\s?\d|\s?(?:[%°]|(?:[cmnkµμp]?(?:[gmlLMs]|mol)|[kMG]?(?:Hz|Pa)|k?(?:cal|Da)"
    r"|[mkM][WJV]|mmHg|I?U|rpm|min|h)\b))"
)
_THOUSANDS_RE = re.compile(r"[−–‐‑-]?\s*\d{1,3}(?:,\d{3})+(?!\d)")


# A power of ten whose exponent the value pattern could not read, because the
# text layer printed it as boxes, spaces or a letter: "p = 1.57 × 10 □ⁿ". The
# rhs stops before the "×" and is not the value printed. Something of an
# exponent must follow the 10 (a minus/dash not starting a hyphenated word or
# unit compound like "10-minute", "10-m sprints", "10-s trials", a superscript,
# one letter), or nothing at all: "N = 20 × 10 trials" is a product.
_CUT_POWER_RE = re.compile(
    r"\s*(?:×\s*[−–‐‑-]?\s*10(?=\s*(?:[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ^\u2212]|[–‐‑-](?!(?:[A-Za-z]{2}|[msgh](?=\s+[A-Za-z])))|[A-Za-z](?![A-Za-z])|[,;.)\]]|$))"
    r"|[xX·⋅∙]\s*[−–‐‑-]?\s*10(?=\s*(?:[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ^\u2212]|[–‐‑-](?!(?:[A-Za-z]{2}|[msgh](?=\s+[A-Za-z]))))))"
)
# Picoseconds ("10 ps = 0.01 ns", "1 ps = 10−12 s") are units, not plural p-values.
_PICOSECOND_VALUE_PREFIX_RE = re.compile(r"\d\s+$")
_PLURAL_P_COUNT_LEAD_RE = re.compile(r"\b(?:all|both|other|remaining)\s+\d+\s+$", re.IGNORECASE)
_TIME_UNIT_AFTER_RE = re.compile(r"\s*(?:[fpnµμmc]?s|Hz|THz|GHz)\b")


def _misread(
    text: str, lhs: str, start: int, rhs: str, end: int, *, cut_power: bool = False
) -> bool:
    """Whether the match ``text[start:end]`` of *lhs* and *rhs* is not a statistic.

    See the patterns above: a spaced subscript read as a name, or a value
    that runs on past *end*. With *cut_power*, also a value that is the
    coefficient of a power of ten that was not read (``_CUT_POWER_RE``).
    """
    if cut_power and _CUT_POWER_RE.match(text, end):
        return True
    if _UNBRACED_LATEX_PREFIX_RE.search(text, max(0, start - 24), start):
        return True
    if lhs == "ps":
        if _TIME_UNIT_AFTER_RE.match(text, end):
            return True
        prefix = text[max(0, start - 20) : start]
        if _PICOSECOND_VALUE_PREFIX_RE.search(prefix) and not _PLURAL_P_COUNT_LEAD_RE.search(
            prefix
        ):
            return True
    if len(lhs) == 1 and lhs.isascii() and lhs.islower():
        owner = _GREEK_SUBSCRIPT_OWNER_RE if lhs == "p" else _SUBSCRIPT_OWNER_RE
        if owner.search(text, max(0, start - 4), start):
            return True
    if _COEFFICIENT_RE.match(text, end):
        return True
    if lhs in _COUNT_NAMES and text.startswith("/", end):
        return False
    return bool(_INTEGER_RE.fullmatch(rhs) and _FRACTION_OR_TIME_RE.match(text, end))


def _count_value(lhs: str, rhs: str, text: str, end: int) -> str:
    """*rhs* adjusted for count conventions when *lhs* names a count (see above).

    Preserves genuine part/whole sample counts (``n = 12/30``, ``N = 12/20``)
    when ``lhs`` is ``n``/``N``, ``rhs`` is a non-negative integer, ``text[end:]``
    continues with ``/<den>`` where ``0 <= num <= den`` and ``den > 0``, and no
    slash-paired group label (e.g. ``WT/KO``) follows. Cuts non-decimal commas
    after non-zero counts while keeping thousands groupings and spaced thousands.
    """
    if lhs not in _COUNT_NAMES or _THOUSANDS_RE.match(rhs):
        return rhs
    if (
        lhs in _PART_WHOLE_NAMES
        and rhs.isascii()
        and rhs.isdigit()
        and (slash := _PART_WHOLE_SLASH_RE.match(text, end)) is not None
        and not _SLASH_GROUP_LABEL_RE.match(text, slash.end())
    ):
        num = int(rhs)
        den = int(slash.group(1))
        if 0 <= num <= den and den > 0:
            return rhs + slash.group(0)
    if re.fullmatch(r"[1-9]\d{0,2}", rhs) and (m := _SPACED_THOUSANDS_RE.match(text, end)):
        # Three groups of three digits are a list: "n = 120 130 115 in the three arms".
        return rhs if len(rhs) == 3 and len(m.group()) > 4 else rhs + m.group()
    whole = _INTEGER_RE.match(rhs)
    if whole and rhs.startswith((",", "{,}"), whole.end()) and whole.group().strip("−–‐‑- 0"):
        return whole.group()
    return rhs


def _llm_rhs_is_grounded(rhs: str | None, source_text: str) -> bool:
    """Return whether an LLM equation RHS occurs in its source sentence.

    The fallback may normalize whitespace, Unicode minus signs, or a leading
    zero (``0.05`` ↔ ``.05``), but it must never invent a numeric value.
    """
    if not rhs or not rhs.strip():
        return False

    def _compact(value: str) -> str:
        return re.sub(r"\s+", "", value.translate(str.maketrans("−–‐‑", "----")))

    compact_rhs = _compact(rhs)
    compact_source = _compact(source_text)
    variants = {compact_rhs}
    if compact_rhs.startswith("."):
        variants.add("0" + compact_rhs)
    elif compact_rhs.startswith("-."):
        variants.add("-0" + compact_rhs[1:])
    elif compact_rhs.startswith("0."):
        variants.add(compact_rhs[1:])
    elif compact_rhs.startswith("-0."):
        variants.add("-" + compact_rhs[2:])
    return any(variant in compact_source for variant in variants)


# ---------------------------------------------------------------------------
# LLM-fallback candidate filter — skip sentences whose parenthesized digits
# are only citations or figure/table references
# ---------------------------------------------------------------------------

_DIGIT_RE = re.compile(r"\d")


def _digit_paren_spans(text: str) -> list[Span]:
    """The digit-bearing parenthesized groups of *text*: the fallback's candidate pre-filter.

    A group runs from a "(" to the first ")" after it, a nested "(" included,
    as ``\\([^)]*\\d[^)]*\\)`` read it. That regex retried every "(" with no
    ")" after it against the rest of the text, cubic on "(1 (1 (1 …"; each
    character is looked at once here.
    """
    spans: list[Span] = []
    position = 0
    while (start := text.find("(", position)) != -1:
        end = text.find(")", start + 1)
        if end == -1:
            break
        if _DIGIT_RE.search(text, start + 1, end):
            spans.append((start, end + 1))
        # A later "(" before this ")" closes on it too, with no digit the
        # first one lacked: the next group opens after it.
        position = end + 1
    return spans


# A digit-bearing parenthetical that may carry a statistic the LLM could
# extract shows a statistic hint. Groups without one that match the
# citation/reference patterns below cannot ground an equation component
# (the fallback drops ungrounded answers anyway), so they only burn prompt
# budget — and serialize ahead of the metadata calls on managed local
# backends. Checked first so a group like "(see Figure 3, t = 5.2)" stays
# a candidate. Each alternative is a fixed token or a single
# letter-plus-number (no nested quantifiers), so the scan stays linear.
_STAT_HINT_RE = re.compile(
    r"[=<>~≤≥≈≠±%]"
    r"|\bCI\b"
    r"|\b(?:OR|HR|RR|IQR|SD|SE)\b"
    r"|\b(?:alpha|beta|Alpha|Beta)\b"
    r"|\b[DMNRdmnrtFTf]\s*\d"
)

# A bare decimal (".87", "3.45") usually marks a statistic, but dotted
# section numbers ("Section 2.3") legitimately contain one and must stay
# filtered — so decimals only keep a candidate when no section-like dotted
# number is present. Both searches are plain linear scans.
_DECIMAL_HINT_RE = re.compile(r"(?:\d\.\d+|\.\d+)")
_SECTION_LIKE_RE = re.compile(r"(?:section|chapter|§)\s*\d+\.\d+", re.IGNORECASE)

# Four-digit publication years: 1800-2099 with an optional letter suffix.
_PAREN_YEAR = r"(?:18|19|20)\d{2}[a-z]?"

# One author-year citation piece: a capitalized name plus year(s), with an
# optional "see"/"cf." lead and an optional trailing page span. Examples:
# "Teckchandani et al., 2014", "Smith & Jones, 2020", "WHO, 2021",
# "Smith, 2020, p. 5", "see Smith, 2020". The name part forbids digits and
# ";" so a piece cannot span years; callers split the parenthetical on ";"
# and require every piece to match, which keeps the whole check linear
# (no lazy runs nested inside a repeated group). The name runs to the first
# digit, its comma and spaces included, and the spaces of the lead are taken
# whole (possessive): retrying each split of a long run of spaces was
# quadratic.
_CITATION_PIECE_RE = re.compile(
    r"^\s*+(?:see|cf\.?|e\.g\.?|i\.e\.?)?\.?\s*+,?\s*+"
    r"[A-ZÀ-ÖØ-Þ][^;()\d]*+" + _PAREN_YEAR + r"(?:\s*,\s*" + _PAREN_YEAR + r")*"
    r"(?:\s*[,;:]\s*(?:pp?\.?\s*)?\d+(?:\s*[–—-]\s*\d+)?)?"
    r"\s*$"
)


def _is_citation_piece(piece: str) -> bool:
    """True when one ";"-separated piece looks like names plus year(s).

    The regex above already requires a capitalized start and a year; the
    extra comma/"et al."/"&" check rejects single-letter statistics such
    as "N 1850" (no comma, no "et al.", no "&"), which would otherwise
    read as a one-letter author plus a year-like number.
    """
    if not _CITATION_PIECE_RE.match(piece):
        return False
    low = piece.lower()
    return "," in piece or "et al" in low or "&" in piece


def _is_citation_group(inner: str) -> bool:
    """True when every ";"-separated piece of a group is a citation."""
    pieces = [p.strip() for p in inner.split(";")]
    pieces = [p for p in pieces if p]
    return bool(pieces) and all(_is_citation_piece(p) for p in pieces)


# Bare year mentions: "(2020)", "(2019, 2020)", "(2004–2008)". A year is not
# a statistic, so these groups never ground an equation component.
_BARE_YEAR_PAREN_RE = re.compile(
    r"^\s*" + _PAREN_YEAR + r"(?:\s*[,;/–—-]\s*" + _PAREN_YEAR + r")*\s*$"
)

# Reference keywords and the lookahead that keeps words merely starting
# with one ("Tablet 5mg", "Equal variances") out.
_REF_LEAD_RE = re.compile(r"^\s*(?:see|cf\.?|e\.g\.?)?\s*", re.IGNORECASE)
_REF_KEYWORD_RE = re.compile(
    r"(?:fig(?:ure)?s?|tables?|tab\.|suppl(?:ement(?:ary)?)?"
    r"|eq(?:uation)?s?|sections?|sect?\.|§|chapters?|appendix|appendices)"
    r"(?=[\s.)\]\d]|$)",
    re.IGNORECASE,
)
_REF_KEYWORD_TOKENS = frozenset(
    {
        "fig",
        "figure",
        "figures",
        "table",
        "tables",
        "tab",
        "suppl",
        "supplement",
        "supplementary",
        "eq",
        "equation",
        "equations",
        "section",
        "sections",
        "sect",
        "chapter",
        "chapters",
        "appendix",
        "appendices",
    }
)
_REF_NUMBER_RE = re.compile(r"S?\d+(?:\.\d+)?[a-z]?")
_REF_SINGLE_RE = re.compile(r"[A-Za-z]")


def _is_reference_piece(piece: str) -> bool:
    """True when one ";"-separated piece holds only reference tokens.

    After an optional lead and keyword, the tail may contain numbers and
    panel letters ("3", "3c", "S1", "2.3", "4b"), commas/colons/dashes,
    "and"/"&", and further reference keywords ("Supplementary Table S1").
    Anything else — "%", "CI", "OR", "SD", "beta", "vs", multi-letter
    words — fails the piece, so mixed groups like "(Table 2; M 3.45)"
    stay candidates. A lone letter only passes as a panel continuation
    ("3c,d": "d" follows a number and precedes no number); a letter
    before a number ("M 3.45", "N 1850", "p. 5") is a statistic or page
    span, not a panel, and fails.
    """
    text = _REF_LEAD_RE.sub("", piece.strip(), count=1)
    matched = _REF_KEYWORD_RE.match(text)
    if not matched:
        # No keyword: not a reference (bare "1a" or "M 3.45" stays a
        # candidate; a bare "4" continuation after ";" also stays one —
        # an extra LLM call is safer than filtering a statistic).
        return False
    tail = text[matched.end() :]
    tokens = [t for t in re.split(r"[\s,;:()\[\]–—-]+", tail) if t and t != "."]
    if not tokens:
        return False
    if not any(_REF_NUMBER_RE.fullmatch(t) for t in tokens):
        return False
    for i, tok in enumerate(tokens):
        low = tok.lower().rstrip(".")
        if low in ("and", "&") or low in _REF_KEYWORD_TOKENS:
            continue
        if _REF_NUMBER_RE.fullmatch(tok):
            continue
        if _REF_SINGLE_RE.fullmatch(tok):
            prev_is_number = i > 0 and bool(_REF_NUMBER_RE.fullmatch(tokens[i - 1]))
            next_is_number = i + 1 < len(tokens) and bool(_REF_NUMBER_RE.fullmatch(tokens[i + 1]))
            if prev_is_number and not next_is_number:
                continue
            return False
        return False
    return True


def _is_reference_group(inner: str) -> bool:
    """True when every ";"-separated piece of a group is a reference."""
    pieces = [p.strip() for p in inner.split(";")]
    pieces = [p for p in pieces if p]
    return bool(pieces) and all(_is_reference_piece(p) for p in pieces)


def _is_nonstatistical_paren(group: str) -> bool:
    """True when a parenthesized group carries no statistic for the LLM.

    ``group`` includes its parentheses. Returns True for author-year
    citations, bare year mentions, and figure/table/supplement/equation/
    section references — unless the group shows a statistic hint (an
    operator, "%", "CI", "OR"/"HR"/"SD"/"SE" and kin, "alpha"/"beta", a
    statistic letter with a number, or a non-section decimal), which
    always keeps it a candidate.
    """
    inner = group[1:-1] if len(group) >= 2 else group
    if _STAT_HINT_RE.search(inner):
        return False
    if _DECIMAL_HINT_RE.search(inner) and not _SECTION_LIKE_RE.search(inner):
        return False
    return bool(
        _is_citation_group(inner) or _BARE_YEAR_PAREN_RE.match(inner) or _is_reference_group(inner)
    )


def _has_statistical_paren(text: str) -> bool:
    """True when any digit-bearing parenthetical may carry a statistic.

    A sentence is an LLM-fallback candidate only if at least one
    digit-bearing group is NOT a citation-only / reference-only group (see
    :func:`_is_nonstatistical_paren`) — or if the prose around those groups
    carries digits of its own ("mean was 7.86", "PCC of 0.921"): the regex
    pass already found nothing there, but the LLM can still ground a prose
    statistic, so such sentences stay queued. Sentences without any
    digit-bearing group return False, matching the previous bare-presence
    check.
    """
    spans = _digit_paren_spans(text)
    if not spans:
        return False
    if any(not _is_nonstatistical_paren(text[start:end]) for start, end in spans):
        return True
    previous = 0
    for start, end in spans:
        if _DIGIT_RE.search(text, previous, start):
            return True
        previous = end
    return bool(_DIGIT_RE.search(text, previous))


# ---------------------------------------------------------------------------
# Line breaks
# ---------------------------------------------------------------------------


def _single_char_line_breaks(text: str) -> str:
    """*text* with each line break, ``"\\r\\n"`` or ``"\\r"``, as one ``"\\n"``.

    The passes read the text before late clean-up, where pdfium ends each
    line of a PDF text layer with "\\r\\n", also the lines of stacked sub-
    and superscripts: partial eta squared is "η\\r\\n2\\r\\np = 0.11"
    (Frontiers) or "ηp\\r\\n2 = .61" (SAGE). A name allows one whitespace
    character between a symbol and its scripts ("η 2 p"), so the p of the
    first was a p-value and the second was not read at all. The passes'
    offsets are into this text and stay inside the extractor: the export
    locates each component in the final sentence text.
    """
    if "\r" not in text:
        return text
    return text.replace("\r\n", "\n").replace("\r", "\n")


# ---------------------------------------------------------------------------
# Text-layer glitches
# ---------------------------------------------------------------------------

# A PDF text layer or OCR prints some statistics in a way the passes cannot
# read: the "=" of "t(59) = 0.66" as a 5 (a font-encoding slip), the "<" of
# "p < .01" as a comma, the "=" of "F(1, 208) = 5.01" not at all, math italics
# as the mathematical alphanumerics ("𝑀", "𝜒2"), a space as a box, a Latin p
# as the Cyrillic letter that looks like it. ``repair_statistic_glitches``
# puts the usual ones right, one character for one character, so a position
# in the repaired text is a position in the printed one.

# Runs of the mathematical alphanumeric symbols: every one of them folds to a
# single character under NFKC.
_MATH_ALNUM_RE = re.compile("[\U0001d400-\U0001d7ff]+")
_BOX = "\u25a1"  # □
# The Cyrillic letter that looks like p, alone before a comparator
_CYRILLIC_P_RE = re.compile(r"(?<!\w)\u0440(?=\s*[<>=≤≥])")

# A name whose "=" is printed as a 5, with the df it may carry: "t(59) 5 0.66",
# "p 5 .03", "M 5 3.2", "χ2 5 3.84". The 5 stands alone and a value follows, so
# a 5 that is a value ("t(59) = 5.2", "N = 5 40") or part of one stays.
_NAME_BEFORE_FIVE = r"\b(?:[tFrRZUHpPdgM]s?|x2|χ2|χ²)"
# It is no name after a number ("7 d 5 10 mg/kg": days), and its value is no
# first of a run of numbers ("M 5 3.2 2.1 4.0": a flattened table row). A p-value
# is at most 1 (``_is_possible_p``).
_FIVE_FOR_EQUALS_RE = re.compile(
    r"(?<!\d\s)(" + _NAME_BEFORE_FIVE + r"\s*(?:\([^)]{1,20}\))?\s)5"
    r"(\s+(?=[-−–‐‑]?(?:\d+\.\d+|\d+|\.\d+)(?!\d|\.\d)(?!\s+[-−–‐‑]?\.?\d)))"
)
# "p , .01", the "<" of "p < .01" printed as a comma
_COMMA_FOR_LESS_RE = re.compile(r"(\bps?\s),(\s+(?=\.?\d))")
# A name and a decimal whose "=" is not printed, when a p-value follows:
# "F (1, 208) 5.01, p 0.026", "t 2.73, p .008"
_NAME_BEFORE_DROPPED_EQUALS = r"\b(?:[tFZUWrdg]|χ2|χ²|X2)\s*(?:\([\d.,\s=]{1,24}\))?"
_DROPPED_EQUALS_RE = re.compile(
    r"(" + _NAME_BEFORE_DROPPED_EQUALS + r")\s(?=[-−‐‑]?(?:\d+)?\.\d+\s*[,;]\s*[pP]\b)"
)
# "p 0.026" after a number and a comma, the "=" of "p = 0.026" not printed. Not
# after a year ("(Smith, 2010, p .5)"), and not for the values p is compared
# with: the glyph lost in "p 0.001" is more likely a "<" than an "=", and it
# cannot be recovered.
_DROPPED_P_EQUALS_RE = re.compile(
    r"(?<!\b(?:18|19|20)\d)(\d\s*[,;]\s*[pP])\s(?=0?\.\d)(?!0?\.(?:05|01|001|0001)0*(?!\d))"
)
_P_NAME_RE = re.compile(r"\bps?\s*$", re.IGNORECASE)
_NUMBER_AT_RE = re.compile(r"[-−–‐‑]?\s*(?:\d+\.?\d*|\.\d+)")


def _is_possible_p(text: str, end: int) -> bool:
    """Whether the number at ``text[end:]`` can be a p-value, at most 1."""
    match = _NUMBER_AT_RE.match(text, end)
    if match is None:
        return False
    try:
        value = float(match.group().translate(str.maketrans("−–‐‑", "----")).replace(" ", ""))
    except ValueError:
        return False
    return 0 <= value <= 1


def _stand_in_for(glyph: str, pattern: re.Pattern[str]) -> Callable[[str], str]:
    """A rule that replaces the stand-in character of *pattern*'s matches with *glyph*.

    The pattern's first group is the name and what lies before the stand-in,
    its second what lies after. A match naming a p-value that the number after
    it cannot be is left as printed: "Smith J. Psychol Rev 12, p 5 10." has a
    page, "p , 12" none either.
    """

    def put(match: re.Match[str]) -> str:
        name, after = match.group(1), match.group(2)
        if _P_NAME_RE.search(name) and not _is_possible_p(match.string, match.end(2)):
            return match.group(0)
        return name + glyph + after

    return lambda text: pattern.sub(put, text)


def _fold_math_alnum(text: str) -> str:
    """*text* with each run of mathematical alphanumerics folded to plain characters.

    A run that folds to one letter repeated ("𝑆𝑆𝑆𝑆" is "SSSS") is left as
    printed: a text layer that prints each glyph over itself makes it, and
    no statistic is named so.
    """

    def fold(match: re.Match[str]) -> str:
        # One character for one: NFKC does not lengthen any of them, but a
        # character it would lengthen stays as printed.
        folded = "".join(
            plain if len(plain := unicodedata.normalize("NFKC", char)) == 1 else char
            for char in match.group()
        )
        letters = [char for char in folded if char.isalpha()]
        if len(letters) > 1 and len(set(letters)) == 1:
            return match.group()
        return folded

    return _MATH_ALNUM_RE.sub(fold, text)


# Necessary condition for the 4 extraction passes on a sentence of running
# text: passes 1, 2 and 4 require a comparator (ASCII =<>~, Unicode
# ≤≥⩽⩾≈≠≪≫, or a LaTeX \le/\ge/… command), and pass 3 requires "$". Such a
# sentence failing this skips bytearray allocation, paren grouping, and all
# 4 regex passes. A display-formula sentence is never skipped: pass 3 records
# one whole when it holds no relation, and it has no "$" around it.
_EQ_FAST_PRESCAN_RE = re.compile(r"[$=<>~≤≥⩽⩾≈≠≪≫\\]|\bCI\b")

_FIVE_FOR_EQUALS_RULE = _stand_in_for("=", _FIVE_FOR_EQUALS_RE)
_COMMA_FOR_LESS_RULE = _stand_in_for("<", _COMMA_FOR_LESS_RE)


def repair_statistic_glitches(text: str) -> str:
    """*text* with the usual text-layer glitches in reported statistics put right.

    The result has as many characters as *text*, each in the position it was
    printed at: a span found in one is a span of the other. Rewritten are
    the mathematical alphanumerics (folded to the plain letters), a box
    (to a space), the Cyrillic p before a comparator, a 5 between a
    statistic's name and its value (to "="), a comma between "p" and a value
    (to "<"), and the space that stands for a dropped "=" between a name and
    a decimal before a p-value, or between "p" and its value after a number.
    """
    if not text.isascii():
        text = _fold_math_alnum(text)
        if _BOX in text:
            text = text.replace(_BOX, " ")
        if "\u0440" in text:
            text = _CYRILLIC_P_RE.sub("p", text)
    if "5" in text:
        text = _FIVE_FOR_EQUALS_RULE(text)
    if "," in text and "p" in text:
        text = _COMMA_FOR_LESS_RULE(text)
    if "." in text and ("p" in text or "P" in text):
        text = _DROPPED_EQUALS_RE.sub(r"\1=", text)
        text = _DROPPED_P_EQUALS_RE.sub(r"\1=", text)
    return text


# A name, df or value printed across lines is exported on one, as late
# clean-up prints the sentence: "Cohen’s \r\ndz" is "Cohen’s dz" and "[0.30,
# \r\n0.42]" "[0.30, 0.42]", which a consumer folding names or reading values
# would miss. A display formula's LaTeX, where a line break is a space too,
# is exported on one line as well. Otherwise they stay as printed.
_ANY_DIGIT_RE = re.compile(r"[0-9]")
_WHITESPACE_RUN_RE = re.compile(r"\s+")


def _print_on_one_line(eq: PaperEquation) -> None:
    """Collapse each whitespace run in *eq*'s lhs, df and rhs to one space."""
    if eq.lhs:
        eq.lhs = _WHITESPACE_RUN_RE.sub(" ", eq.lhs)
    if eq.df:
        eq.df = _WHITESPACE_RUN_RE.sub(" ", eq.df)
    if eq.rhs:
        eq.rhs = _WHITESPACE_RUN_RE.sub(" ", eq.rhs)


# ---------------------------------------------------------------------------
# Equation Extractor
# ---------------------------------------------------------------------------


class EquationExtractor:
    """Extracts decomposed equations from paper sentences.

    Usage::

        extractor = EquationExtractor()
        equations = extractor.extract_from_sentences(sentences, sections)
    """

    def __init__(self, *, native_xml: bool = False) -> None:
        self._component_re = _XML_COMPONENT_RE if native_xml else _COMPONENT_RE
        self._grp_counter = 0
        # Error code of each LLM fallback batch that failed in the last
        # ``extract_with_llm_fallback`` call, and how many batches it sent.
        self.llm_batch_failures: list[str] = []
        self.llm_batch_count = 0
        # Sentences that call would have sent, when it was skipped (standard mode).
        self.llm_skipped_candidates = 0

    def _next_grp_id(self) -> int:
        self._grp_counter += 1
        return self._grp_counter

    def extract_from_sentences(
        self,
        sentences: list[PaperSentence],
        sections: list[PaperSection],  # noqa: ARG002
        *,
        repair_glitches: bool = False,
    ) -> list[PaperEquation]:
        """Extract equations from sentences using regex only (synchronous).

        Parameters
        ----------
        sentences : list[PaperSentence]
            All sentences from the paper.
        sections : list[PaperSection]
            Section metadata (kept for API consistency with LLM fallback).
        repair_glitches : bool
            Read the text through :func:`repair_statistic_glitches` and leave
            out a value whose power of ten was not read ("1.57 × 10 □ⁿ"). For
            a run with no LLM, whose fallback would have read what the
            glitches hide. The components are as read in the repaired text:
            the "t" of "𝑡(59) 5 0.66" is "t" and its comparator "=". Off, the
            text is read as printed.

        Returns
        -------
        list[PaperEquation]
            Extracted equation components.
        """
        self._grp_counter = 0
        equations: list[PaperEquation] = []

        for sent in sentences:
            raw_text = sent.text
            text = printed = _single_char_line_breaks(raw_text) if "\n" in raw_text else raw_text
            if repair_glitches and (not printed.isascii() or _ANY_DIGIT_RE.search(printed)):
                text = repair_statistic_glitches(printed)
            if not sent.is_display_formula and not _EQ_FAST_PRESCAN_RE.search(text):
                continue
            # Each pass marks the characters of the components it emitted,
            # and a later pass skips any match overlapping them. Only those
            # characters: a statistic the structured patterns do not know,
            # such as "BF10" in "(p < .001, BF10 = 12.3)", stays available to
            # the broad pass and joins the group of its parenthesis.
            taken = bytearray(len(text))
            parens = _ParenGroups(text)
            # Pass 1: parenthesized statistical groups
            found = self._extract_stat_groups(sent, text, taken, parens, repair_glitches)
            # Pass 2: bare statistical expressions
            loose = self._extract_bare_stats(sent, text, taken, parens, repair_glitches)
            # Pass 3: LaTeX-delimited equations the structured passes did not
            # already decompose ("$t(28) = 2.10$" is pass 1's t)
            loose += self._extract_latex_equations(sent, text, taken)
            # Pass 4: broad equation detection for missed cases
            loose += self._extract_broad_equations(sent, text, taken, parens, repair_glitches)
            # Grouped together, by where they are printed: "Z = 2.84; P =
            # 0.035" is one result though pass 2 reads Z and pass 4 P.
            found += self._group_by_position(text, loose, parens)
            for eq in found:
                _print_on_one_line(eq)
                eq.repaired = text != printed
            equations.extend(found)

        logger.info(
            "Regex equation extraction: %d components from %d sentences",
            len(equations),
            len(sentences),
        )
        return equations

    async def extract_with_llm_fallback(
        self,
        sentences: list[PaperSentence],
        sections: list[PaperSection],
        llm_client=None,
        min_regex_stats: int = 0,
        regex_equations: list[PaperEquation] | None = None,
    ) -> list[PaperEquation]:
        """Extract equations with optional LLM fallback for missed cases.

        First runs regex extraction, then identifies sentences in
        methods/results sections that have parenthesized numeric content
        but where regex found nothing, and sends those to the LLM.
        Sentences whose digit-bearing parentheticals are only author-year
        citations, bare years, or figure/table references (see
        :func:`_has_statistical_paren`) are skipped unless the surrounding
        prose carries digits of its own.

        Parameters
        ----------
        sentences : list[PaperSentence]
            All sentences from the paper.
        sections : list[PaperSection]
            Section metadata.
        llm_client : LLMClient | None
            Optional LLM client for fallback extraction. The standard-mode client
            makes no call: the candidates are counted in
            ``llm_skipped_candidates`` and the regex equations are returned.
        regex_equations : list[PaperEquation] | None
            Results of an already-completed regex pass. Callers that bound
            this coroutine with a timeout run step 1 themselves so a slow LLM
            fan-out cannot discard results that are already in hand.
        min_regex_stats : int
            Opt-in cost gate (0 = disabled). When > 0, the LLM fallback runs
            only if the regex pass already found at least this many non-LaTeX
            statistical components — a paper-level proxy for "this paper
            reports statistics". Skips the fallback on papers (e.g. math/CS
            preprints) unlikely to carry the prose stats the fallback targets.

        Returns
        -------
        list[PaperEquation]
            Combined regex + LLM equation components.
        """
        from bibr.paper_contents import CanonicalSection

        self.llm_batch_failures = []
        self.llm_batch_count = 0
        self.llm_skipped_candidates = 0
        # Step 1: regex extraction
        equations = (
            self.extract_from_sentences(sentences, sections)
            if regex_equations is None
            else regex_equations
        )
        # Results handed in may come from another extractor instance; new
        # groups must not reuse their grp_ids.
        self._grp_counter = max(self._grp_counter, max((eq.grp_id for eq in equations), default=0))

        if llm_client is None:
            return equations

        # Optional paper-level stats-density gate. A non-LaTeX regex component
        # (no backslash in lhs/rhs) is a t/F/p/d-style statistic; a paper with
        # too few is unlikely to reward the fallback's per-sentence LLM cost.
        if min_regex_stats > 0:
            n_stat = sum(
                1 for eq in equations if "\\" not in (eq.lhs or "") and "\\" not in (eq.rhs or "")
            )
            if n_stat < min_regex_stats:
                return equations

        # Step 2: identify candidates for LLM fallback
        extracted_text_ids = {eq.text_id for eq in equations}

        # Only consider sentences in methods/results sections
        target_section_types = {
            CanonicalSection.METHODS,
            CanonicalSection.RESULTS,
        }
        target_section_ids = {
            s.section_id for s in sections if s.section_type in target_section_types
        }

        # Sentences whose digit-bearing parentheticals are all citations or
        # figure/table references, with no digits in the surrounding
        # prose, carry no statistic the LLM could ground (see
        # _has_statistical_paren), so they never become candidates.
        candidates: list[tuple[int, str]] = []
        n_filtered = 0
        for sent in sentences:
            if sent.text_id in extracted_text_ids:
                continue
            if sent.section_id not in target_section_ids:
                continue
            # Display formulas already carry their full LaTeX verbatim in the
            # exported ``formatted`` field; sending them to the LLM only
            # re-decomposes content the parser already captured losslessly.
            if sent.is_display_formula:
                continue
            if _has_statistical_paren(sent.text):
                candidates.append((sent.text_id, sent.text))
            elif _digit_paren_spans(sent.text):
                n_filtered += 1
        if n_filtered:
            logger.debug(
                "LLM equation fallback: %d citation/reference-only sentences skipped",
                n_filtered,
            )

        if not candidates:
            return equations

        if is_skipped(llm_client):
            # Standard mode: the regex components stand. Count what the fallback
            # would have read, so the export can say what was left.
            self.llm_skipped_candidates = len(candidates)
            return equations

        # Step 3: LLM extraction in batches
        logger.info("LLM equation fallback: %d candidate sentences", len(candidates))
        batch_size = 10
        existing_keys = {(eq.text_id, eq.lhs, eq.comp, eq.rhs) for eq in equations}
        batches = [candidates[i : i + batch_size] for i in range(0, len(candidates), batch_size)]
        self.llm_batch_count = len(batches)

        async def _extract_batch(index, batch):
            try:
                return await llm_client.extract_equations(batch, file_hash="equations")
            except ProcessingError:
                raise
            except Exception as e:
                from bibr.clients.llm import _is_blank_completion_error, llm_failure_code

                self.llm_batch_failures.append(llm_failure_code(e))
                # A blank completion is known local-model flakiness: log it
                # quietly. The caller records every failed batch either way.
                log = logger.info if _is_blank_completion_error(e) else logger.warning
                log(
                    "LLM equation extraction failed for batch %d/%d (%d candidates): %s",
                    index + 1,
                    len(batches),
                    len(batch),
                    e,
                )
                return []

        batch_results = await asyncio.gather(
            *(_extract_batch(index, batch) for index, batch in enumerate(batches))
        )
        for batch, llm_equations in zip(batches, batch_results, strict=True):
            source_by_text_id = dict(batch)
            # Group components by sentence: the LLM emits flat components,
            # and a fallback sentence is one statistical statement in
            # practice. A unique grp_id per component would isolate exactly
            # the t/p/d trios Metacheck needs grouped (M7).
            grp_by_text_id: dict[int, int] = {}
            for eq in llm_equations:
                # Drop components where lhs, comp AND rhs are all
                # empty/whitespace — the LLM occasionally emits blank
                # placeholders that add nothing but noise.
                if (
                    not (eq.lhs or "").strip()
                    and not (eq.comp or "").strip()
                    and not (eq.rhs or "").strip()
                ):
                    continue
                source_text = source_by_text_id.get(eq.text_id)
                if source_text is None or not _llm_rhs_is_grounded(eq.rhs, source_text):
                    logger.warning(
                        "Dropping ungrounded LLM equation component "
                        "(text_id=%s, lhs=%r, comp=%r, rhs=%r)",
                        eq.text_id,
                        eq.lhs,
                        eq.comp,
                        eq.rhs,
                    )
                    continue
                _print_on_one_line(eq)
                # Dedupe on (text_id, lhs, comp, rhs), within this LLM batch
                # and against everything already extracted. The regex passes
                # dedupe by where a component is printed, which the LLM's
                # components do not record.
                key = (eq.text_id, eq.lhs, eq.comp, eq.rhs)
                if key in existing_keys:
                    continue
                existing_keys.add(key)
                if eq.text_id not in grp_by_text_id:
                    grp_by_text_id[eq.text_id] = self._next_grp_id()
                eq.grp_id = grp_by_text_id[eq.text_id]
                equations.append(eq)

        return equations

    def _extract_stat_groups(
        self,
        sent: PaperSentence,
        text: str,
        taken: bytearray,
        parens: "_ParenGroups",
        repair: bool = False,
    ) -> list[PaperEquation]:
        """Extract statistical equations from parenthesized groups in a sentence.

        *text* is the sentence's text as the passes read it (see
        _single_char_line_breaks). Marks each emitted component's characters
        in *taken*, which later passes must not extract again, and records in
        *parens* each group that produced equations, whose group a later
        pass's match inside it joins.
        """
        results: list[PaperEquation] = []

        for inner, paren_start, paren_end in _iter_parenthesized_groups(text):
            # Validate: must contain a comparison operator (or APA 7 bracketed CI)
            # and a digit.
            if (not _COMP_RE.search(inner) and not _BRACKET_CI_RE.search(inner)) or not re.search(
                r"\d", inner
            ):
                continue

            # Unwrapped APA form: "chi2(1, N = 100) = 3.84". The df parenthesis
            # is part of the statistic, not a group in its own right.
            if parens.in_df_argument(paren_start, paren_end):
                continue

            # Every component of the group, matched across it rather than
            # part by part, so a value sees what follows its part: "(k =
            # 1,2,…,K)" is a list. Two in one part are both printed counts:
            # "(n = 3 for soil and n = 4 for litter)".
            group_equations: list[PaperEquation] = []
            for m in self._component_re.finditer(text, paren_start + 1, paren_end - 1):
                if parens.in_df_argument(m.start(), m.end()):
                    continue  # "N = 100" of "($\chi^{2}(1, N = 100) = 3.84$)"
                component = _structured_component(text, m, cut_power=repair)
                if component is None:
                    continue
                (start, end), lhs, df, comp, rhs = component
                group_equations.append(
                    PaperEquation(
                        text_id=sent.text_id,
                        grp_id=0,  # assigned below
                        lhs=lhs,
                        df=df,
                        comp=comp,
                        rhs=rhs,
                    )
                )
                _take(taken, start, end)

            if group_equations:
                grp_id = self._next_grp_id()
                for eq in group_equations:
                    eq.grp_id = grp_id
                results.extend(group_equations)
                parens.add_group(paren_start, paren_end, grp_id)

        return results

    def _extract_bare_stats(
        self,
        sent: PaperSentence,
        text: str,
        taken: bytearray,
        parens: "_ParenGroups",
        repair: bool = False,
    ) -> list[tuple[Span, PaperEquation]]:
        """Extract stat expressions the parenthesized-group pass did not.

        Finds comma-separated stat patterns like ``t(97.7)=2.9, p=0.005, d=0.59``
        that appear at the sentence level (outside wrapper parentheses).
        Returns each component with its span, ungrouped, and marks it in
        *taken*.
        """
        results: list[tuple[Span, PaperEquation]] = []

        for m in self._component_re.finditer(text):
            if _is_taken(taken, m.start(), m.end()) or parens.in_df_argument(m.start(), m.end()):
                continue
            component = _structured_component(text, m, cut_power=repair)
            if component is None:
                continue
            (start, end), lhs, df, comp, rhs = component
            raw_lhs = (m.group("lhs") or m.group("ci_lhs") or "").strip()
            if _NUMERIC_ONLY_RE.match(raw_lhs):
                continue
            # On the LHS as printed, so "t(28)" (len > 2) is not collapsed to
            # "t" before the length check.
            if len(raw_lhs) <= 2 and _SMALL_INTEGER_RE.match(rhs):
                continue
            results.append(
                (
                    (start, end),
                    PaperEquation(
                        text_id=sent.text_id, grp_id=0, lhs=lhs, df=df, comp=comp, rhs=rhs
                    ),
                )
            )
            _take(taken, start, end)

        return results

    def _extract_latex_equations(
        self, sent: PaperSentence, text: str, taken: bytearray
    ) -> list[tuple[Span, PaperEquation]]:
        """Extract equations from LaTeX-delimited content in a sentence.

        Of an inline formula the other passes read part of, only the rest is
        read: ``$t(28) = 2.10$`` is theirs alone, and of ``$\\chi^2(1) =
        3.84, p = .05$`` this pass reads ``\\chi^2(1) = 3.84``. Returns each
        equation with the span it was read from, ungrouped, and marks that
        span in *taken*.
        """
        results: list[tuple[Span, PaperEquation]] = []

        # Collect all LaTeX spans (display math first, then inline):
        # (content, format, formula span, content span)
        latex_spans: list[tuple[str, str, Span, Span]] = []
        seen_ranges: list[Span] = []

        if sent.is_display_formula:
            # The entire sentence is a display formula (no $$ delimiters).
            latex_spans.append((text, "display", (0, len(text)), (0, len(text))))
        else:
            for m in _LATEX_DISPLAY_RE.finditer(text):
                latex_spans.append((m.group(1), "display", m.span(), m.span(1)))
                seen_ranges.append((m.start(), m.end()))

            for m in _inline_math(text):
                # Skip if overlaps with display math
                overlaps = any(not (m.end() <= s or m.start() >= e) for s, e in seen_ranges)
                if not overlaps:
                    latex_spans.append((m.group(1), "inline", m.span(), m.span(1)))

        for content, fmt, span, content_span in latex_spans:
            if _covered(text, content_span, taken):
                continue
            if _is_taken(taken, *content_span):
                # "$p < 0.001^{***}$" is the structured passes' "p < 0.001",
                # and "$t = 2.1, p = .03$" no t of "2.1, p = .03"
                # What is left of a formula is a fragment whatever its delimiters.
                pieces = list(_untaken_runs(text, taken, *content_span))
                fmt = "inline"
            else:
                pieces = [(content, span)]
            for piece, piece_span in pieces:
                eq = _latex_equation(
                    sent.text_id, piece, fmt, allow_raw_latex=sent.is_display_formula
                )
                if eq is not None:
                    results.append((piece_span, eq))
                    _take(taken, *piece_span)

        return results

    def _extract_broad_equations(
        self,
        sent: PaperSentence,
        text: str,
        taken: bytearray,
        parens: "_ParenGroups",
        repair: bool = False,
    ) -> list[tuple[Span, PaperEquation]]:
        """Broad regex pass to catch equations missed by the structured passes.

        Uses the permissive ``_BROAD_EQUATION_RE`` pattern. Matches that
        overlap a component an earlier pass extracted are skipped: the
        broad pattern reads "t(28) = 2.10" too, which pass 2 already
        exported. Returns each equation with its span, ungrouped.
        """
        results: list[tuple[Span, PaperEquation]] = []
        if not _BROAD_OP_PRESCAN_RE.search(text):
            return results

        for m in _BROAD_EQUATION_RE.finditer(text):
            start, end = m.span()
            if _is_taken(taken, start, end):
                continue
            # A match reaching into a pass-1 group from outside took its name
            # from the prose around it: "PPR (0.97 ± 0.05; t(d.f.16)=1.58".
            if parens.crosses(start, end):
                continue

            raw_lhs = m.group(1).strip()
            raw_comp = m.group(2).strip()
            rhs = m.group(3).strip()

            # Reject programming equality ("=="), e.g. pseudocode "if t (mod 10) == 0 then".
            if raw_comp == "==":
                continue

            # Skip if LHS contains a LaTeX command — these are LaTeX fragments
            # that should be handled by the LaTeX pass, not classified as stat.
            if _LATEX_COMMAND_RE.search(raw_lhs):
                continue

            if not _PLAUSIBLE_BROAD_LHS_RE.fullmatch(raw_lhs):
                continue

            if _misread(text, raw_lhs, start, rhs, end, cut_power=repair):
                continue
            rhs = _count_value(raw_lhs, rhs, text, m.end(3))
            end = m.start(3) + len(rhs)

            # Skip trivial equations: purely numeric LHS (6 = 24), or
            # short LHS with small bare integer RHS (i = 1, b = 5).
            # Keeps real stats: d = 0.45, N = 120, p < .001.
            if _NUMERIC_ONLY_RE.match(raw_lhs):
                continue
            if len(raw_lhs) <= 2 and _SMALL_INTEGER_RE.match(rhs):
                continue

            # Split parenthesized df off the LHS ("t(28)" -> "t", "28"),
            # as the structured passes do. A parenthesis of variables is a
            # function's argument: "F(x) = 3" is no F test with df "x".
            # Modular arithmetic ("t (mod 10) = 0") is not a test statistic.
            lhs, df = _split_lhs_df(raw_lhs)
            if df and _MOD_ARGUMENT_RE.search(df):
                continue
            if _FUNCTION_ARGUMENT_RE.fullmatch(df):
                lhs, df = raw_lhs, ""
            results.append(
                (
                    (start, end),
                    PaperEquation(
                        text_id=sent.text_id,
                        grp_id=0,
                        lhs=lhs,
                        df=df,
                        comp=_normalize_comp(raw_comp),
                        rhs=rhs,
                    ),
                )
            )

        return results

    def _group_by_position(
        self, text: str, components: list[tuple[Span, PaperEquation]], parens: "_ParenGroups"
    ) -> list[PaperEquation]:
        """Assign grp_ids to passes 2-4's components, in the order printed.

        Consecutive components separated only by commas, semicolons,
        whitespace or "$" share a group; one inside a pass-1 parenthesis
        joins that parenthesis's group.
        """
        components.sort(key=lambda component: component[0][0])
        grouped: list[PaperEquation] = []
        grp_id = 0
        previous_end = 0
        for (start, end), eq in components:
            if not grouped or not _GROUP_SEPARATOR_RE.fullmatch(text, previous_end, start):
                grp_id = parens.group_of(start, end) or self._next_grp_id()
            eq.grp_id = grp_id
            grouped.append(eq)
            previous_end = end
        return grouped


class _ParenGroups:
    """The parentheses of one sentence that the passes treat specially.

    The groups pass 1 emitted components for (outermost, so in text order
    and never nested), whose grp_id a later pass's match inside them joins;
    and statistics' own df arguments, at any depth: "(1, N = 100)" of
    "χ²(1, N = 100) = 3.84" or of OCR's "$\\chi^{2}(1, N = 100) = 3.84$" holds
    no statistic of its own, since the statistic's df holds it.
    """

    def __init__(self, text: str) -> None:
        self._starts: list[int] = []
        self._ends: list[int] = []
        self._grp_ids: list[int] = []
        self._edges: list[int] = []
        df_arguments: list[Span] = []
        stack: list[int] = []
        for index, char in enumerate(text):
            if char == "(":
                stack.append(index)
            elif char == ")" and stack:
                start = stack.pop()
                if _DF_ARGUMENT_INNER_RE.fullmatch(
                    text, start + 1, index
                ) and _DF_ARGUMENT_OWNER_RE.search(text, max(0, start - 24), start):
                    df_arguments.append((start, index + 1))
        # They hold no parenthesis, so they never nest either
        df_arguments.sort()
        self._df_starts = [start for start, _ in df_arguments]
        self._df_ends = [end for _, end in df_arguments]

    def add_group(self, start: int, end: int, grp_id: int) -> None:
        self._starts.append(start)
        self._ends.append(end)
        self._grp_ids.append(grp_id)
        self._edges += (start, end)

    def group_of(self, start: int, end: int) -> int | None:
        """grp_id of the group enclosing ``[start, end)``, if any."""
        index = bisect_right(self._starts, start) - 1
        if index >= 0 and end <= self._ends[index]:
            return self._grp_ids[index]
        return None

    def crosses(self, start: int, end: int) -> bool:
        """Whether a group's parenthesis lies strictly inside ``(start, end)``."""
        index = bisect_right(self._edges, start)
        return index < len(self._edges) and self._edges[index] < end

    def in_df_argument(self, start: int, end: int) -> bool:
        """Whether ``[start, end)`` lies in a statistic's df argument."""
        index = bisect_right(self._df_starts, start) - 1
        return index >= 0 and end <= self._df_ends[index]


# What may separate the components of one reported result: "t(28) = 2.10, p =
# .04" and, in OCR text that wraps each statistic, "$t(28) = 2.10$, $p < .05$".
_GROUP_SEPARATOR_RE = re.compile(r"[\s,;$]+")

# What may be left of a formula whose statistics the structured passes read
_FORMULA_SEPARATORS = frozenset(" \t\n,;.")
# What separates the statistics printed in one formula
_RUN_SEPARATORS = " \t\n,;"


def _structured_component(
    text: str, m: re.Match[str], *, cut_power: bool = False
) -> tuple[Span, str, str, str, str] | None:
    """(span, lhs, df, comp, rhs) of a _COMPONENT_RE match, or None if misread."""
    ci_lhs = m.group("ci_lhs")
    if ci_lhs is not None:
        lhs = ci_lhs.strip()
        rhs = m.group("ci_rhs").strip()
        # Reject plain-integer citation pairs after bare "CI", e.g. "CI [1, 2]".
        if lhs == "CI" and _BARE_INT_PAIR_BRACKET_RE.fullmatch(rhs):
            return None
        return (m.start(), m.end()), lhs, "", "=", rhs
    lhs = m.group("lhs").strip()
    rhs = m.group("rhs").strip()
    if _misread(text, lhs, m.start(), rhs, m.end(), cut_power=cut_power):
        return None
    rhs = _count_value(lhs, rhs, text, m.end("rhs"))
    name, df = _split_lhs_df(lhs)
    return (
        (m.start(), m.start("rhs") + len(rhs)),
        name,
        df,
        _normalize_comp(m.group("comp").strip()),
        rhs,
    )


def _take(taken: bytearray, start: int, end: int) -> None:
    taken[start:end] = b"\x01" * (end - start)


def _is_taken(taken: bytearray, start: int, end: int) -> bool:
    return taken.find(1, start, end) != -1


def _covered(text: str, span: Span, taken: bytearray) -> bool:
    """Whether *taken* covers every character of ``text[span]`` but separators."""
    start, end = span
    return all(taken[index] or text[index] in _FORMULA_SEPARATORS for index in range(start, end))


def _inline_math(text: str) -> Iterator[re.Match[str]]:
    """The inline ``$...$`` formulas of *text*, without currency amounts.

    A "$" before a digit opens an amount ("US$26.3 billion ... to US$42.5"),
    unless the span it would open reads as math: it holds a LaTeX command
    ("$2 \\times 2$") or a lone number ("$0.5$"), and its closing "$" does
    not itself start an amount. After an amount the scan resumes past its
    "$", as late clean-up's strip_inline_math does, so a formula later in
    the sentence still pairs up.
    """
    position = 0
    while (m := _LATEX_INLINE_RE.search(text, position)) is not None:
        content = m.group(1)
        if content[0].isdigit() and (
            text[m.end() : m.end() + 1].isdigit()
            or not (_LATEX_COMMAND_RE.search(content) or _LONE_NUMBER_RE.fullmatch(content))
        ):
            position = m.start() + 1
            continue
        yield m
        position = m.end()


# LaTeX commands permitted inside inline statistical components that enter
# ``stat[]``: Greek letters, scientific-notation multipliers, error signs, and
# thin spacing/percent markers. Structural and formatting commands (``\frac``,
# ``\mathbf``, ``\sum``, ``\sqrt``, ``\left``, ``\begin``, etc.) belong to
# mathematical typesetting and must not leak into ``stat[]``.
_LATEX_CMD_TOKEN_RE = re.compile(r"\\(?:[A-Za-z]+|[^A-Za-z\s])")
_ALLOWED_INLINE_STAT_LATEX_CMDS = frozenset(
    {
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "varepsilon",
        "zeta",
        "eta",
        "theta",
        "vartheta",
        "iota",
        "kappa",
        "lambda",
        "mu",
        "nu",
        "xi",
        "pi",
        "varpi",
        "rho",
        "varrho",
        "sigma",
        "varsigma",
        "tau",
        "upsilon",
        "phi",
        "varphi",
        "chi",
        "psi",
        "omega",
        "Gamma",
        "Delta",
        "Theta",
        "Lambda",
        "Xi",
        "Pi",
        "Sigma",
        "Upsilon",
        "Phi",
        "Psi",
        "Omega",
        "times",
        "cdot",
        "pm",
        "mp",
        "neg",
        "%",
        ",",
        ";",
        "!",
        ":",
    }
)
_ALLOWED_MATHRM_STAT_RE = re.compile(
    r"\\mathrm\{\s*(?:CI|OR|HR|RR|aOR|aHR|aRR|IRR|SD|SE|Mdn|BF\d*|ICC|AIC|BIC|VIF"
    r"|FWE|FDR|adj|p|t|F|r|d|g|n|N|k|z|Z|U|W|H)\s*\}"
)


def _has_disallowed_stat_latex(part: str) -> bool:
    """Return True if *part* contains raw structural/formatting LaTeX commands."""
    if "\\" not in part:
        return False
    stripped = _ALLOWED_MATHRM_STAT_RE.sub("", part)
    for m in _LATEX_CMD_TOKEN_RE.finditer(stripped):
        if m.group(0)[1:] not in _ALLOWED_INLINE_STAT_LATEX_CMDS:
            return True
    return False


def _latex_equation(
    text_id: int, content: str, fmt: str, *, allow_raw_latex: bool = False
) -> PaperEquation | None:
    """The equation LaTeX *content* holds, ungrouped, or None.

    A display formula without a relation is recorded whole, so every display
    formula appears in the equations; inline math without one is notation.
    When *allow_raw_latex* is False (non-display body sentences whose entries
    export to ``stat[]``), structural/formatting LaTeX commands such as
    ``\\frac`` or ``\\mathbf`` are rejected so raw LaTeX cannot leak into
    ``stat[]``.
    """
    # Top-level search skips operators inside _{...} / ^{...} (\sum_{i=1})
    comp_match = _find_toplevel_comp(content)
    if comp_match is None:
        stripped = content.strip()
        if fmt != "display" or not stripped or _TRIVIAL_LATEX_RE.match(stripped):
            return None
        if not allow_raw_latex and _has_disallowed_stat_latex(stripped):
            return None
        return PaperEquation(text_id=text_id, grp_id=0, lhs=stripped, comp="", rhs="")
    lhs = content[: comp_match.start()].strip()
    rhs = content[comp_match.end() :].strip()
    if not (lhs and rhs):
        return None
    if not allow_raw_latex and (_has_disallowed_stat_latex(lhs) or _has_disallowed_stat_latex(rhs)):
        return None
    # "\chi^2(1)" -> "\chi^2", df "1", as the structured passes split
    # "t(28)"; not "y(n)" or "P''(1)", which are function values.
    name, df = _split_lhs_df(lhs)
    if (
        df
        and _LATEX_DF_NAME_RE.fullmatch(name)
        and _DF_ARGUMENT_INNER_RE.fullmatch(df)
        and re.search(r"\d", df)
    ):
        lhs = name
    else:
        df = ""
    return PaperEquation(
        text_id=text_id,
        grp_id=0,
        lhs=lhs,
        df=df,
        comp=_normalize_comp(comp_match.group()),
        rhs=rhs,
    )


def _untaken_runs(text: str, taken: bytearray, start: int, end: int) -> Iterator[tuple[str, Span]]:
    """The runs of ``text[start:end]`` no pass took, without the separators around them."""
    position = start
    while (run_start := taken.find(0, position, end)) != -1:
        run_end = taken.find(1, run_start, end)
        position = end if run_end == -1 else run_end
        run = text[run_start:position]
        left = len(run) - len(run.lstrip(_RUN_SEPARATORS))
        run = run.strip(_RUN_SEPARATORS)
        if run:
            yield run, (run_start + left, run_start + left + len(run))


def _find_toplevel_comp(content: str) -> re.Match | None:
    """Find a comparison operator in LaTeX content that is not inside braces.

    Skips operators inside ``_{...}`` and ``^{...}`` subscript/superscript
    groups as well as any nested ``{...}`` braces.  This prevents
    ``\\sum_{i=1}`` from being split into ``lhs={i, comp==, rhs=1``.
    An operator inside parentheses is an argument, not the formula's
    relation: ``P(X \\geq x) = ...`` and ``\\chi^{2}(1, N = 100) = 3.84``
    split at the ``=`` after the parenthesis. Only when there is none
    outside parentheses (an unclosed one, or ``P(X < x)`` alone) does a
    plain operator inside them count, as it did before.

    Returns the first :class:`re.Match` at brace depth 0, or ``None``.
    """
    depth = 0
    parens = 0
    fallback: re.Match | None = None
    for i, ch in enumerate(content):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == "(":
            parens += 1
        elif ch == ")":
            parens = max(0, parens - 1)
        elif depth == 0:
            m = _COMP_RE.match(content, i)
            if m is None:
                continue
            if not parens:
                return m
            if fallback is None and not m.group().startswith("\\"):
                fallback = m
    return fallback


def _normalize_comp(comp: str) -> str:
    """Normalize comparison operator to Unicode form."""
    return {
        "<=": "≤",
        ">=": "≥",
        "⩽": "≤",
        "⩾": "≥",
        "<<": "≪",
        ">>": "≫",
        **_LATEX_COMPS,
    }.get(comp, comp)


# Statistic LHS with a trailing parenthesized degrees-of-freedom suffix:
# "t(28)", "F(2, 47)", "χ²(4, N=200)".  Captures (name, df), both stripped by
# the caller. The name ends on a non-space and the df is read whole: a lazy
# group that could end anywhere in a run of spaces rescanned the run from
# each place, quadratic on "t(1 … 2)" or a long LaTeX LHS.
_LHS_DF_RE = re.compile(r"^(?P<name>.*?\S)\s*\((?P<df>[^()]*)\)\s*$")
_LHS_BRACKET_DF_RE = re.compile(
    r"^(?P<name>" + _DELTA + _DF_STAT_NAMES + r")\s*\[(?P<df>[^\[\]]*)\]\s*$"
)
_COMPACT_F_DF_RE = re.compile(
    r"^(?P<name>" + _DELTA + r"F)\s?(?P<df>\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?)\s*$"
)
# The variables of a function value, "x" of "F(x)" and "x, y" of "f(x, y)"; a
# qualifier such as "FWE-corrected" of "P (FWE-corrected)" is longer.
_FUNCTION_ARGUMENT_RE = re.compile(r"[A-Za-zα-ω](?:\s*,\s*[A-Za-zα-ω])*")
# Modular arithmetic congruence, e.g. "t (mod 10) = 0", never a degree of freedom.
_MOD_ARGUMENT_RE = re.compile(r"\bmod\b", re.IGNORECASE)


_SUB_TO_ASCII = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_SUBSCRIPT_DF_RE = re.compile(
    r"^(?P<name>" + _DELTA + _DF_STAT_NAMES + r")\s*(?P<df>" + _SUBSCRIPT_DF_PAIR + r")$"
)


def _split_lhs_df(lhs: str) -> tuple[str, str]:
    """Split a statistic LHS into ``(name, degrees_of_freedom)``.

    ``"t(28)"`` -> ``("t", "28")``; ``"t[28]"`` -> ``("t", "28")``;
    ``"F(2, 47)"`` -> ``("F", "2, 47")``; ``"F1,97"`` -> ``("F", "1,97")``;
    ``"t₃₁"`` -> ``("t", "31")``; ``"χ²₁"`` -> ``("χ²", "1")``.
    Returns ``(lhs, "")`` when there is no df suffix on the LHS.
    """
    m = _LHS_DF_RE.match(lhs)
    if m and m.group("name").strip():
        return m.group("name").strip(), m.group("df").strip()
    m = _LHS_BRACKET_DF_RE.match(lhs)
    if m and m.group("name").strip():
        return m.group("name").strip(), m.group("df").strip()
    m = _COMPACT_F_DF_RE.match(lhs)
    if m:
        return m.group("name").strip(), m.group("df").strip()
    m = _SUBSCRIPT_DF_RE.match(lhs)
    if m:
        return m.group("name").strip(), m.group("df").strip().translate(_SUB_TO_ASCII)
    if lhs.startswith("BF"):
        return lhs.translate(_SUB_TO_ASCII), ""
    return lhs, ""


def _iter_parenthesized_groups(text: str):
    """Yield balanced parenthesized groups as ``(inner, start, end)`` tuples.

    *inner*: text between the parentheses (not including them).
    *start*: index of the opening ``(``.
    *end*: index after the closing ``)``.

    This intentionally avoids complex nested-parentheses regex patterns,
    which can exhibit severe backtracking on malformed OCR text.
    """
    stack: list[int] = []
    for idx, char in enumerate(text):
        if char == "(":
            stack.append(idx)
            continue
        if char != ")":
            continue
        if not stack:
            continue

        start = stack.pop()
        # Only emit outermost completed groups to avoid duplicate extraction
        # from nested pieces like (t(28) = 2.1, p = .04).
        if not stack:
            inner = text[start + 1 : idx]
            if inner:
                yield inner, start, idx + 1
