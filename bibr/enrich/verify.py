"""Check parsed reference locators against the matched record (verification).

A reference parser mislabels or drops the volume and page tokens far more
often than it misreads the title: on val120 (bibr 0.3.0) about a quarter of
the printed volumes were missing from ``bib`` while the matched record had the
right one. The record cannot simply be copied in, though: ``bib`` is what the
paper printed, and a record's pagination can legitimately differ from the
printed one (article numbers, e-locators, a reprint's page range).

So the record is used only as a key for *which printed token* is the volume,
issue or page. For each of those fields the parsed value is compared with a
confident match's value, and the outcome is one of:

- ``agree``: they are the same.
- ``filled``: the parser found nothing, and the record's value is printed in
  the reference string. It is written into ``bib``.
- ``corrected``: they differ, and the record's value is printed in the
  reference string. It replaces the parsed value.
- ``disagree``: they differ and the record's value is not printed. ``bib``
  keeps the parsed value; the disagreement is only reported.

A record value that another parsed field of the same reference already holds
(the issue, a page, the year) is never moved into this one: the parser saw
that token and gave it a role, and a record that disagrees about the role is
weaker evidence than the token's position. Operates on the export-dict shape,
like :mod:`bibr.enrich.consolidate`, so the same function runs at export and
on a saved result.
"""

from __future__ import annotations

import itertools
import re
import unicodedata
from dataclasses import dataclass, field

from bibr.enrich.consolidate import SERVICE_PRECEDENCE, record_consolidation

# Locator fields checked against the matched record, in the order a reference
# prints them.
VERIFIED_FIELDS = ("volume", "issue", "first_page", "last_page")

# Below this match score (0–1) the record is not trusted to say which token is
# which. A DOI lookup scores 1; a title search scores its title similarity.
MIN_MATCH_SCORE = 0.9

_DASHES = "-‐‑‒–—―"


def _norm(value) -> str:
    """Whitespace-free, lowercase, leading zeros dropped: ``"04"`` == ``"4"``."""
    return re.sub(r"\s+", "", str(value)).lower().lstrip("0") or "0"


def _same(parsed, record: str) -> bool:
    """Whether the parsed value already says what the record says. Besides
    equality, a record value that only adds to the parsed one ("50 Suppl",
    "10(1)" for a parsed "50", "10") and a parsed range whose either end is the
    record's value ("64-73" in ``last_page``) leave the parsed value standing:
    the record is not the better reading of the page there."""
    if _norm(parsed) == _norm(record):
        return True
    lead = re.match(r"\s*([0-9A-Za-z]+)", record)
    if lead and _norm(lead.group(1)) == _norm(parsed):
        return True
    ends = re.split(rf"\s*[{_DASHES}]\s*", str(parsed).strip())
    return len(ends) == 2 and any(_norm(end) == _norm(record) for end in ends if end)


def _printed(raw: str, value: str) -> bool:
    """Whether *value* is printed in *raw* as a whole token, not inside a longer
    number or word ("12" is not printed in "2012" or "e124")."""
    pattern = r"(?<![0-9A-Za-z])" + re.escape(value) + r"(?![0-9A-Za-z])"
    return re.search(pattern, raw, flags=re.IGNORECASE) is not None


def _count_printed(raw: str, value: str) -> int:
    """Count whole-token occurrences of *value* in *raw* (allowing leading zeros
    for pure-digit tokens, matching :func:`_norm`)."""
    if value.isdigit():
        stripped = value.lstrip("0") or "0"
        token_re = r"(?<![0-9A-Za-z])0*" + re.escape(stripped) + r"(?![0-9A-Za-z])"
    else:
        token_re = r"(?<![0-9A-Za-z])" + re.escape(value) + r"(?![0-9A-Za-z])"
    return len(re.findall(token_re, raw, flags=re.IGNORECASE))


def _norm_alnum_spans(text: str) -> tuple[str, list[int], list[int]]:
    """Return NFKD-folded alphanumeric string and per-char (start, end) offsets in *text*."""
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    for i, ch in enumerate(text):
        for folded in unicodedata.normalize("NFKD", ch).casefold():
            if folded.isalnum():
                chars.append(folded)
                starts.append(i)
                ends.append(i + 1)
    return "".join(chars), starts, ends


def _find_boundary_span(
    raw: str,
    raw_norm: str,
    starts: list[int],
    ends: list[int],
    needle: str,
    from_idx: int = 0,
) -> tuple[int, int, int] | None:
    """Find *needle* in *raw_norm* at whole-token boundaries in *raw*."""
    pos = from_idx
    n = len(needle)
    while pos <= len(raw_norm) - n:
        idx = raw_norm.find(needle, pos)
        if idx < 0:
            return None
        raw_start = starts[idx]
        raw_end = ends[idx + n - 1]
        while raw_end < len(raw) and unicodedata.category(raw[raw_end]).startswith("M"):
            raw_end += 1
        prev_idx = raw_start - 1
        while prev_idx >= 0 and unicodedata.category(raw[prev_idx]).startswith("M"):
            prev_idx -= 1
        left_ok = prev_idx < 0 or not raw[prev_idx].isalnum()
        right_ok = raw_end == len(raw) or not raw[raw_end].isalnum()
        if left_ok and right_ok:
            return idx, raw_start, raw_end
        pos = idx + 1
    return None


def _after_title(raw: str, title: object) -> tuple[str, str]:
    """Return ``(before_title, after_title)`` when *title* locates in *raw*.

    Scoping locator checks past the extracted title prevents numbers inside the
    title (e.g. ``"Study 2"``) from satisfying locator fields. Falls back to
    ``("", raw)`` when *title* is missing, too short/non-alphabetic, or cannot
    be located cleanly.
    """
    if not raw or not isinstance(title, str) or not title.strip():
        return "", raw
    title_norm, _, _ = _norm_alnum_spans(title)
    if len(title_norm) < 3 or not any(ch.isalpha() for ch in title_norm):
        return "", raw

    raw_norm, starts, ends = _norm_alnum_spans(raw)
    if not raw_norm:
        return "", raw

    span = _find_boundary_span(raw, raw_norm, starts, ends, title_norm)
    if span is not None:
        _, raw_start, raw_end = span
        return raw[:raw_start], raw[raw_end:]

    words = [w for w in (_norm_alnum_spans(part)[0] for part in title.split()) if w]
    if len(words) >= 4:
        head = "".join(words[:2])
        tail = "".join(words[-2:])
        if len(head) >= 4 and len(tail) >= 4:
            head_span = _find_boundary_span(raw, raw_norm, starts, ends, head)
            if head_span is not None:
                h_idx, h_start, _ = head_span
                tail_span = _find_boundary_span(
                    raw, raw_norm, starts, ends, tail, from_idx=h_idx + len(head)
                )
                if tail_span is not None:
                    t_idx, _, t_end = tail_span
                    span_len = t_idx + len(tail) - h_idx
                    if span_len <= int(len(title_norm) * 1.4) + 10:
                        return raw[:h_start], raw[t_end:]

    if len(words) >= 3:
        min_words = max(3, len(words) // 2)
        for k in range(len(words) - 1, min_words - 1, -1):
            prefix = "".join(words[:k])
            if len(prefix) < 12 or not any(ch.isalpha() for ch in prefix):
                continue
            prefix_span = _find_boundary_span(raw, raw_norm, starts, ends, prefix)
            if prefix_span is not None:
                _, p_start, p_end = prefix_span
                return raw[:p_start], raw[p_end:]

    return "", raw


def _printed_last_page(raw: str, first: str, last: str) -> str | None:
    """The last page as printed: in full, or abbreviated after the first page
    ("1267–89" for 1267–1289). ``None`` when neither form is printed."""
    if _printed(raw, last):
        return last
    for cut in range(1, len(last)):
        suffix = last[cut:]
        pattern = (
            r"(?<![0-9A-Za-z])"
            + re.escape(first)
            + rf"\s*[{_DASHES}]\s*"
            + re.escape(suffix)
            + r"(?![0-9A-Za-z])"
        )
        if last.startswith(first[: len(last) - len(suffix)]) and re.search(
            pattern, raw, flags=re.IGNORECASE
        ):
            return suffix
    return None


def _has_printed_range_from(raw: str, first: str, current_last: object = None) -> bool:
    """Whether *raw* prints *first* as the start of a multi-page range ``first-end``."""
    pattern = (
        r"(?<![0-9A-Za-z])" + re.escape(first) + rf"\s*[{_DASHES}]\s*([0-9A-Za-z]+)(?![0-9A-Za-z])"
    )
    first_norm = _norm(first)
    last_norm = _norm(current_last) if current_last not in (None, "") else None
    for m in re.finditer(pattern, raw, flags=re.IGNORECASE):
        end = m.group(1)
        end_norm = _norm(end)
        if end_norm == first_norm:
            continue
        if last_norm is not None and end_norm == last_norm:
            return True
        if first.isdigit() and end.isdigit():
            if int(end) > int(first):
                return True
            if len(end) < len(first) and int(first[: len(first) - len(end)] + end) > int(first):
                return True
        elif any(ch.isdigit() for ch in end):
            return True
    return False


def _score(match: dict) -> float:
    """Match score on the 0–1 export scale (older exports scored 0–100)."""
    score = match.get("score")
    if not isinstance(score, (int, float)):
        return 0.0
    return score / 100 if score > 1 else float(score)


def _best_match(matches: list[dict]) -> dict | None:
    """The confident match to verify against: highest-precedence service first."""
    rank = {s: i for i, s in enumerate(SERVICE_PRECEDENCE)}
    confident = [m for m in matches if _score(m) >= MIN_MATCH_SCORE]
    confident.sort(key=lambda m: (rank.get(m.get("service"), len(rank)), -_score(m)))
    return confident[0] if confident else None


@dataclass
class VerificationReport:
    """Tally of field outcomes across one payload's references."""

    checked: int = 0
    outcomes: dict[str, dict[str, int]] = field(default_factory=dict)

    def add(self, field_name: str, outcome: str) -> None:
        per_field = self.outcomes.setdefault(field_name, {})
        per_field[outcome] = per_field.get(outcome, 0) + 1


def _claimed(
    bib: dict,
    field_name: str,
    value: str,
    *,
    match: dict | None = None,
    scoped_raw: str = "",
    before_title: str = "",
) -> bool:
    """Whether another field's claim blocks assigning *value* to *field_name*.

    Allows legitimate equal values when *scoped_raw* contains enough whole-token
    occurrences for all claiming fields plus *field_name*, and allows single-page
    articles (``first_page == last_page``) when *scoped_raw* does not print a
    multi-page range starting at ``first_page``.
    """
    norm_val = _norm(value)
    holders = {
        f
        for f in (*VERIFIED_FIELDS, "year")
        if f != field_name and bib.get(f) not in (None, "") and _norm(bib[f]) == norm_val
    }
    if not holders:
        return False

    if "year" in holders and before_title and _printed(before_title, str(bib["year"])):
        holders.discard("year")
        if not holders:
            return False

    if match is not None:
        m_first = match.get("first_page")
        m_last = match.get("last_page")
        single_page_match = (
            m_first not in (None, "")
            and m_last not in (None, "")
            and _norm(m_first) == _norm(m_last) == norm_val
        )
        if single_page_match and not _has_printed_range_from(
            scoped_raw, str(m_first).strip(), bib.get("last_page")
        ):
            if field_name in ("first_page", "last_page"):
                other_page = "first_page" if field_name == "last_page" else "last_page"
                holders.discard(other_page)
            elif "first_page" in holders and "last_page" in holders:
                holders.discard("last_page")

    if not holders:
        return False
    if not scoped_raw:
        return True
    return _count_printed(scoped_raw, value) < len(holders) + 1


def _find_printed(
    field_name: str, record: str, scoped_raw: str, match: dict, working: dict
) -> str | None:
    if not scoped_raw:
        return None
    if field_name == "last_page":
        first = str(match.get("first_page") or working.get("first_page") or "").strip()
        printed = _printed_last_page(scoped_raw, first, record) if first else None
        if printed is None and _printed(scoped_raw, record):
            printed = record
        return printed
    return record if _printed(scoped_raw, record) else None


def _candidate_printed(
    field_name: str,
    working: dict[str, object],
    match: dict,
    scoped_raw: str,
) -> str | None:
    record = match.get(field_name)
    if record in (None, ""):
        return None
    record = str(record).strip()
    current = working.get(field_name)
    if current not in (None, "") and _same(current, record):
        return None
    printed = _find_printed(field_name, record, scoped_raw, match, working)
    if printed is None:
        return None
    if current not in (None, "") and _norm(current) == _norm(printed):
        return None
    return printed


def _resolve_pure_cycle(
    working: dict[str, object],
    changed: set[str],
    *,
    match: dict,
    scoped_raw: str,
    before_title: str,
) -> bool:
    """Resolve a 2-way or k-way pure cycle among blocked ``VERIFIED_FIELDS``.

    A pure cycle occurs when each participating field has a printed Crossref
    replacement currently held by the next field in the cycle, and applying all
    replacements in the cycle simultaneously satisfies ``_claimed`` for every
    member against the non-cycle fields and post-cycle values.
    """
    candidates: dict[str, str] = {}
    for field_name in VERIFIED_FIELDS:
        printed = _candidate_printed(field_name, working, match, scoped_raw)
        if printed is not None:
            candidates[field_name] = printed

    if len(candidates) < 2:
        return False

    cands_fields = list(candidates)
    order = {f: i for i, f in enumerate(cands_fields)}
    for cycle_len in range(2, len(cands_fields) + 1):
        for perm in itertools.permutations(cands_fields, cycle_len):
            if any(order[f] < order[perm[0]] for f in perm[1:]):
                continue
            if not all(
                working.get(perm[(i + 1) % cycle_len]) not in (None, "")
                and _norm(working[perm[(i + 1) % cycle_len]]) == _norm(candidates[perm[i]])
                for i in range(cycle_len)
            ):
                continue
            trial = dict(working)
            for f in perm:
                trial[f] = candidates[f]
            if all(
                not _claimed(
                    trial,
                    f,
                    candidates[f],
                    match=match,
                    scoped_raw=scoped_raw,
                    before_title=before_title,
                )
                for f in perm
            ):
                for f in perm:
                    working[f] = candidates[f]
                    changed.add(f)
                return True
    return False


def _verify_one(bib: dict, match: dict, raw: str, apply: bool) -> dict[str, str]:
    before_title, scoped_raw = _after_title(raw, bib.get("title")) if raw else ("", "")
    working: dict[str, object] = {f: bib.get(f) for f in (*VERIFIED_FIELDS, "year")}
    orig = dict(working)
    changed: set[str] = set()

    # Iterate to fixpoint so fields that are corrected release their old token
    # claims before other fields evaluate whether a printed value is claimed.
    # If greedy passes stall on a pure cycle (e.g. swapped volume and issue),
    # resolve the cycle simultaneously and resume greedy propagation.
    while True:
        for _ in range(len(VERIFIED_FIELDS)):
            progressed = False
            for field_name in VERIFIED_FIELDS:
                printed = _candidate_printed(field_name, working, match, scoped_raw)
                if printed is None:
                    continue
                if _claimed(
                    working,
                    field_name,
                    printed,
                    match=match,
                    scoped_raw=scoped_raw,
                    before_title=before_title,
                ):
                    continue
                working[field_name] = printed
                changed.add(field_name)
                progressed = True
            if not progressed:
                break
        if not _resolve_pure_cycle(
            working,
            changed,
            match=match,
            scoped_raw=scoped_raw,
            before_title=before_title,
        ):
            break

    outcomes: dict[str, str] = {}
    for field_name in VERIFIED_FIELDS:
        record = match.get(field_name)
        if record in (None, ""):
            continue
        record = str(record).strip()
        parsed = orig.get(field_name)
        if parsed not in (None, "") and _same(parsed, record):
            outcomes[field_name] = "agree"
            continue
        if field_name in changed:
            outcomes[field_name] = "filled" if parsed in (None, "") else "corrected"
            if apply:
                bib[field_name] = working[field_name]
            continue
        printed = _find_printed(field_name, record, scoped_raw, match, working)
        if printed is not None and parsed not in (None, "") and _norm(parsed) == _norm(printed):
            # An abbreviated last page the parser already read ("89" for 1289).
            outcomes[field_name] = "agree"
            continue
        if parsed not in (None, ""):
            outcomes[field_name] = "disagree"
    return outcomes


def verify_bibs(data: dict, *, apply: bool = True) -> VerificationReport:
    """Check every ``bib`` row's locators against its confident ``bib_match``.

    With ``apply`` the ``filled`` and ``corrected`` values are written into
    ``bib``, and their field names are added to
    ``extraction.diagnostics.consolidation`` like any other consolidated field.
    Every outcome is recorded in ``extraction.diagnostics.verification``.
    The reference string is the ``text[]`` row the bib row's ``text_id``
    names; a row without one can still ``agree`` or ``disagree``, but never
    takes a value, since nothing shows the value was printed.
    """
    report = VerificationReport()
    raw_by_id = {
        t.get("text_id"): t.get("text") or "" for t in data.get("text") or [] if isinstance(t, dict)
    }
    matches_by_bib: dict[int, list[dict]] = {}
    for m in data.get("bib_match") or []:
        matches_by_bib.setdefault(m.get("bib_id"), []).append(m)

    rows: list[dict] = []
    taken_by_bib: dict[int, list[str]] = {}
    for bib in data.get("bib") or []:
        match = _best_match(matches_by_bib.get(bib.get("bib_id"), []))
        if match is None:
            continue
        raw = raw_by_id.get(bib.get("text_id"), "")
        outcomes = _verify_one(bib, match, raw, apply)
        if not outcomes:
            continue
        report.checked += 1
        for field_name, outcome in outcomes.items():
            report.add(field_name, outcome)
        rows.append({"bib_id": bib["bib_id"], "service": match.get("service"), **outcomes})
        taken = [f for f, o in outcomes.items() if o in ("filled", "corrected")]
        if apply and taken:
            taken_by_bib[bib["bib_id"]] = taken
    _record_verification(data, rows)
    if taken_by_bib:
        record_consolidation(data, taken_by_bib)
    return report


def _record_verification(data: dict, rows: list[dict]) -> None:
    extraction = data.get("extraction")
    if not isinstance(extraction, dict):
        return
    diagnostics = extraction.get("diagnostics")
    if not isinstance(diagnostics, dict):
        diagnostics = extraction["diagnostics"] = {}
    diagnostics["verification"] = rows
