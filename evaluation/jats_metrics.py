"""What a program takes from a paper, scored against the publisher's XML (JATS).

``evaluation.evaluate`` scores the title page and the references against a gold
export. This module scores the rest of the text directly against the XML:
p-values, tables, headings, paragraphs, statements and grant numbers::

    uv run python -m evaluation.jats_metrics RAW PREDICTIONS scores.json
    uv run python -m evaluation.jats_metrics RAW grobid-json/ scores.json --tei grobid-tei/

``RAW/<id>/jats.xml`` is the answer. ``RAW/<id>/paper.pdf`` tells what is
printed. ``PREDICTIONS/<id>.json`` is a bibr export, or GROBID's output from
``evaluation.grobid_tei``; tables, notes and grant numbers of GROBID are read
from its TEI, because the converter leaves them out. A paper without a
prediction counts with nothing found.

Each measure gives ``[found, given, asked, right]`` for a paper: recall is
found / asked, precision is right / given. An answer that is printed but not
marked in the XML counts neither way, so found and right can differ.

========== ==================================================================
p_text     p-values in the running text, captions and notes ("p < .001")
p_power    p-values with a power of ten, in the text and in p columns of
           tables. Right only where a program can read the power: 10⁻⁴,
           10^-4, 1e-4 or 10<sup>-4</sup>, but not "10-4". They do not count
           in p_text and tab_p
stat_text  test statistics with degrees of freedom in brackets ("t(23) = 2.45")
tab_found  tables with their printed number
tab_num    numbers in tables, wherever they stand in the paper's tables
tab_val    the same with the name of their column (its lowest cell is enough)
tab_p      numbers in columns that hold p-values
tab_head   tables whose header rows are counted right (not for GROBID)
cell_place number cells in the right row and column of the right table
cell_named the same, with the right row labels and the whole column name
heading    headings, without title, abstract and references
body       runs of five words in the paragraphs (recall only)
st_*       statements on data, coi, funding and ethics: at least half of the
           statement stands under its heading or in the reader's field. The
           heading may be marked as text: "heading" asks how it is marked
stf_*      the reader's field holds the statement and little else
award      grant numbers printed in the paper (recall only)
========== ==================================================================

GROBID does not say where the header of a table ends. For tab_val, tab_p and
cell_named each of its tables gets the number of header rows that suits it
best, which favours GROBID. It has no field for ethics, so it has no
stf_ethics.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lxml import html as lxml_html

from bibr.input.xml_entities import parse_xml
from evaluation.grobid_tei import TEI_NS, TEI_SUFFIX
from evaluation.jats_statements import (
    after_heading,
    holds,
    holds_little_else,
    letter_runs,
    names_statement,
    under_heading,
)
from evaluation.jats_tables import (
    MAX_HEADER_ROWS,
    Grid,
    Places,
    TableNumbers,
    find_owners,
    make_grid,
    named_hits,
    score_places,
    span,
    table_numbers,
)
from evaluation.jats_text import (
    heading_key,
    is_inside,
    key,
    local,
    norm,
    p_values,
    statistics,
    text,
)
from evaluation.paper_shares import count_papers

JATS_METRICS_VERSION = 1

TEI = f"{{{TEI_NS}}}"
# Measure -> (section_type of the export, field in the export's metadata, types in the XML)
STATEMENTS = {
    "data": ("data_availability", "data_availability", r"data-availability|availability"),
    "coi": ("coi", "coi_statement", r"coi-statement|conflict|competing-interests?"),
    "funding": (
        "funding",
        "funding_statement",
        r"funding(?:-information)?|financial-disclosure|supported-by",
    ),
    "ethics": ("ethics", "ethics_statement", r"ethics(?:-statement)?"),
}
# Measures that only ask what is there. What a reader gives beyond that is not looked at.
RECALL_ONLY = frozenset({"body", "award", "tab_head", *(f"st_{name}" for name in STATEMENTS)})

_OTHER_ARTICLE = frozenset({"sub-article", "response"})
_NOT_RUNNING_TEXT = _OTHER_ARTICLE | {
    "table-wrap", "table-wrap-group", "ref-list", "supplementary-material",
}  # fmt: skip
_NOT_A_PARAGRAPH = _OTHER_ARTICLE | {
    "table-wrap", "fig", "boxed-text", "supplementary-material", "front", "ref-list",
}  # fmt: skip


@dataclass
class PaperTable:
    number: str | None
    grids: list[Grid] = field(default_factory=list)


@dataclass
class Answers:
    """What is asked for (from the XML), or what a reader gives. *_free: printed, but not asked for."""

    p: Counter[Any] = field(default_factory=Counter)
    p_free: Counter[Any] = field(default_factory=Counter)
    powers: Counter[Any] = field(default_factory=Counter)
    powers_free: Counter[Any] = field(default_factory=Counter)
    statistics: Counter[Any] = field(default_factory=Counter)
    statistics_free: Counter[Any] = field(default_factory=Counter)
    tables: list[PaperTable] = field(default_factory=list)
    numbers: TableNumbers = field(default_factory=TableNumbers)
    headings: Counter[str] = field(default_factory=Counter)
    headings_free: Counter[str] = field(default_factory=Counter)
    word_runs: set[Any] = field(default_factory=set)
    statements: dict[str, list[str]] = field(default_factory=dict)
    # The same with their printed headings, as (heading, text); only from the XML.
    headed_statements: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    fields: dict[str, str | None] = field(default_factory=dict)
    awards: set[str] = field(default_factory=set)
    printed: str = ""


# ---------------------------------------------------------------------------
# Shared by the XML and the readers
# ---------------------------------------------------------------------------


def table_number(label: str | None) -> str | None:
    """ "2" for "Table 2.", "A1" for "Table A.1", "IV" for "TABLE IV"."""
    m = re.search(
        r"\b(?:table|tab|tabelle|tabla|tableau)\.?\s*([A-Z]?\.?\d+[A-Z]?|[IVX]+)\b",
        label or "",
        re.I,
    ) or re.fullmatch(r"\s*([A-Z]?\.?\d+[A-Z]?|[IVX]+)\s*\.?", label or "")
    return m.group(1).upper().replace(".", "") if m else None


_P_NAME = re.compile(
    r"(?:p|ps|pvalues?[a-z]?|pval|sig|significance|psig|padj|adjustedpvalue|adjustedp|adjp|poverall"
    r"|pfortrend|ptrend)\d?"
)


def is_p_column(name: str) -> bool:
    """ "p", "p value (two-sided)", "Holm-adjusted P", but not "t (p)" or "F, p"."""
    s = re.sub(r"\([^)]*\)?\s*$", "", norm(name)).strip(" *†‡§¶#") or name
    if _P_NAME.fullmatch(key(s)) or "pvalue" in key(s):
        return True
    return bool(re.search(r"(?:^|[ -])[pP][a-z]?$", s)) and not re.search(r"[,;/(]", s)


def word_runs(s: str) -> set[tuple[str, ...]]:
    """Runs of five words. Letters and digits are apart: a raised number may touch its word or not."""
    words = re.findall(r"[^\W\d_]+|\d+", norm(s).lower())
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


def award_key(s: str) -> str:
    """A grant number without spaces, signs and the words before it ("project no. 1024262")."""
    s = re.sub(r"^\D*\b(?:no|nr|number|grant|project|award)\b\W*", "", norm(s).lower())
    return re.sub(r"[^0-9a-z]", "", s)


def _cells(row: Any, cell_tags: tuple[str, ...], spans: tuple[str, str]) -> list[Any]:
    return [
        (span(c.get(spans[0])), span(c.get(spans[1])), text(c, raised="^"))
        for c in row
        if local(c) in cell_tags
    ]


def _header_rows(rows: list[Any]) -> int:
    """The number of first rows that stand in <thead>. A second <thead> further down repeats it."""
    return next((i for i, tr in enumerate(rows) if local(tr.getparent()) != "thead"), len(rows))


def markup_grid(rows: list[Any], head: int) -> Grid:
    """The grid of an XML or HTML table from its <tr> elements."""
    return make_grid([_cells(tr, ("td", "th"), ("rowspan", "colspan")) for tr in rows], head)


# ---------------------------------------------------------------------------
# The publisher's XML
# ---------------------------------------------------------------------------


def _own_text(element: Any, name: str) -> str:
    return next((text(child) for child in element if local(child) == name), "")


def _key_tables(article: Any) -> list[PaperTable]:
    """The tables. One that is only a picture has no grid."""
    tables = []
    for wrap in article.iter("{*}table-wrap"):
        if is_inside(wrap, _OTHER_ARTICLE | {"supplementary-material"}):
            continue
        table = PaperTable(table_number(_own_text(wrap, "label")))
        for element in wrap.iter("{*}table"):
            rows = list(element.iter("{*}tr"))
            head = _header_rows(rows)
            if not head:  # Ubiquity marks header rows by their cells (th) alone
                body = (i for i, tr in enumerate(rows) if any(local(c) == "td" for c in tr))
                head = next(body, 0)
            if rows:
                table.grids.append(markup_grid(rows, head))
        tables.append(table)
    return tables


def _key_headings(article: Any, page_headings: set[str], out: Answers) -> None:
    whole_page = " ".join(page_headings)
    for title in article.iter("{*}title"):
        parent = title.getparent()
        if is_inside(title, _NOT_A_PARAGRAPH) or local(parent) not in (
            "sec", "ack", "app", "notes", "glossary", "def-list",
        ):  # fmt: skip
            continue
        heading, kind = heading_key(text(title)), (parent.get("sec-type") or "").lower()
        # Publishers add two headings to the XML that they do not print: "Introduction" and the one of
        # the supplementary files. They are not asked for, and no error where a reader gives them.
        added = (heading == "introduction" and heading not in page_headings) or (
            kind == "supplementary-material" and heading not in whole_page
        )
        if heading:
            (out.headings_free if page_headings and added else out.headings)[heading] += 1


def _run_in_heading(s: str) -> tuple[str, str]:
    """(heading, text) of a note such as "Conflicts of interest: None declared."."""
    m = re.match(r"([^:.]{4,80})[:.]\s+(?=\S)", s) or re.match(
        r"(funding information)\s+(?=\S)", s, re.IGNORECASE
    )
    if m and any(
        names_statement(kind, m.group(1), weak=weak)
        for kind, _, _ in STATEMENTS.values()
        for weak in (False, True)
    ):
        return m.group(1), s[m.end() :]
    return "", s


def _key_statements(article: Any) -> dict[str, list[tuple[str, str]]]:
    """(heading, text) of each statement. Statements without a heading have "" there."""
    thanks = [letter_runs(text(e)) for e in article.iter("{*}ack")]
    notes: list[tuple[str, str, str, str]] = []  # (tag, type, heading, text)
    for e in article.iter():
        tag = local(e)
        outside = _OTHER_ARTICLE | ({"table-wrap", "body"} if tag == "fn" else set())
        if tag not in ("sec", "notes", "fn", "ack", "funding-statement", "app") or is_inside(
            e, outside
        ):
            continue
        if any(local(child) in ("sec", "notes", "fn") for child in e):
            continue  # its parts are read on their own
        kind = (e.get("sec-type") or e.get("notes-type") or e.get("fn-type") or "").lower()
        heading, content = _own_text(e, "title"), text(e, frozenset({"title", "label"}))
        if not heading and tag in ("fn", "funding-statement"):
            heading, content = _run_in_heading(content)
        runs = letter_runs(content)
        in_thanks = any(len(runs & t) >= 0.7 * len(runs) for t in thanks)
        if tag == "funding-statement" and runs and in_thanks:
            continue  # printed as acknowledgements only
        if re.search(r"\w", content):
            notes.append((tag, kind, heading, content))
    out = {}
    for name, (section_type, _, xml_type) in STATEMENTS.items():
        clear = [
            (heading, content)
            for tag, kind, heading, content in notes
            if (kind and re.fullmatch(xml_type, kind))
            or names_statement(section_type, heading)
            or (tag == "funding-statement" and name == "funding")
        ]
        out[name] = clear or [
            (h, c) for _, _, h, c in notes if names_statement(section_type, h, weak=True)
        ]
    return out


def read_key(root: Any, page: str) -> Answers:
    """The answers of one paper. *page* is the text of its PDF, to tell what is printed."""
    article = root if local(root) == "article" else next(root.iter("{*}article"))
    out = Answers()
    asked: list[Any] = []  # elements of the running text
    free: list[Any] = []  # those whose numbers are not asked for
    for part in article:
        if local(part) == "front":
            for abstract in part.iter("{*}abstract", "{*}trans-abstract"):
                main = local(abstract) == "abstract" and not abstract.get("abstract-type")
                (asked if main else free).append(abstract)
        elif local(part) in ("body", "back", "floats-group"):
            asked.append(part)
    apart = frozenset({"table-wrap", "supplementary-material"})
    free += [
        e
        for e in article.iter("{*}table-wrap", "{*}supplementary-material")
        if not is_inside(e, apart)
    ]

    running, other = (
        " ¶ ".join(text(e, _NOT_RUNNING_TEXT if es is asked else frozenset()) for e in es)
        for es in (asked, free)
    )
    out.p, out.powers = p_values(running)
    out.p_free, out.powers_free = p_values(other)
    out.statistics, out.statistics_free = statistics(running), statistics(other)
    # t₃₁ in the XML can be "t(31)" or t₃₁ on the page. Only the first is asked for.
    bracketed = " ¶ ".join(text(e, _NOT_RUNNING_TEXT, bracket_df=True) for e in asked)
    subscripts, on_page = statistics(bracketed) - out.statistics, statistics(page)
    out.statistics += Counter({s: n for s, n in subscripts.items() if s in on_page})
    out.statistics_free += Counter({s: n for s, n in subscripts.items() if s not in on_page})

    out.tables = _key_tables(article)
    for table in out.tables:
        for grid in table.grids:
            out.numbers.add(table_numbers(grid, grid.head or 0, is_p_column))
    _key_headings(article, {heading_key(line) for line in page.splitlines()} - {""}, out)
    if any(local(part) == "body" for part in article):
        skip = _NOT_A_PARAGRAPH | {"disp-formula"}
        for p in article.iter("{*}p"):
            if not is_inside(p, _NOT_A_PARAGRAPH):
                out.word_runs |= word_runs(text(p, skip, frozenset({"xref"})))
    out.headed_statements = _key_statements(article)
    for name, found in out.headed_statements.items():
        out.statements[name] = [content for _, content in found]
    # A funding note can stand on the first page, which the XML keeps in <front>.
    front_notes = [
        text(e)
        for e in article.iter("{*}fn", "{*}notes", "{*}funding-statement")
        if is_inside(e, frozenset({"front"}))
    ]
    out.printed = re.sub(r"[^0-9a-z]", "", norm(" ".join([running, *front_notes])).lower())
    awards = {
        award_key(text(e)) for e in article.iter("{*}award-id") if not is_inside(e, _OTHER_ARTICLE)
    }
    out.awards = {a for a in awards if len(a) >= 4 and re.search(r"\d", a) and a in out.printed}
    return out


# ---------------------------------------------------------------------------
# A bibr export, or GROBID's output
# ---------------------------------------------------------------------------


def _export_tables(export: dict[str, Any]) -> Iterable[PaperTable]:
    for table in export.get("table") or []:
        rows = list(lxml_html.fromstring(table["html"]).iter("tr")) if table.get("html") else []
        if rows:
            grid = markup_grid(rows, _header_rows(rows) or table.get("header_rows") or 1)
        else:  # contents repeats merged cells, and its first row is the header
            contents = [[(1, 1, str(c or "")) for c in row] for row in table.get("contents") or []]
            grid = make_grid(contents, 1)
        yield PaperTable(table_number(table.get("label")), [grid])


def _tei_tables(tei: Any) -> Iterable[PaperTable]:
    for figure in tei.iter(f"{TEI}figure"):
        if figure.get("type") != "table":
            continue
        said = [s for name in ("head", "label") if (s := _own_text(figure, name))]
        captions = [s for s in said if re.match(r"\W*(?:supplementary |appendix )?tab", s, re.I)]
        found = [n for s in [*captions, *reversed(said)] if (n := table_number(s))]
        rows = [_cells(row, ("cell",), ("rows", "cols")) for row in figure.iter(f"{TEI}row")]
        yield PaperTable(found[0] if found else None, [make_grid(rows, None)])


def _best_header(grid: Grid, asked: TableNumbers) -> TableNumbers:
    """The numbers of a table of GROBID, with the number of header rows that suits it best."""
    most = max(1, min(MAX_HEADER_ROWS, grid.rows - 1))
    views = [table_numbers(grid, n, is_p_column) for n in range(1, most + 1)]
    return max(
        views,
        key=lambda v: (named_hits(asked.named, v.named), sum((asked.plain & v.plain).values())),
    )


def read_prediction(export: dict[str, Any], tei: Any, asked: Answers) -> Answers:
    """The answers of a reader. *asked* is used for two things only: the header rows of GROBID's tables,
    and the statements that stand after their printed heading in the text."""
    out = Answers()
    metadata, sections = export.get("metadata") or {}, export.get("section") or []
    rows = [r for r in export.get("text") or [] if r.get("kind") != "reference"]
    if tei is not None:
        # The converter leaves out the notes under GROBID's tables and figures.
        notes = (n for f in tei.iter(f"{TEI}figure") for n in f.iter(f"{TEI}note"))
        rows += [{"text": text(n), "text_id": f"note {i}"} for i, n in enumerate(notes)]

    parts = [r["text"] for r in rows]
    kinds = {r.get("kind") for r in rows}
    if "abstract" not in kinds and metadata.get("abstract"):
        parts.append(metadata["abstract"])
    if "caption" not in kinds:
        floats = (export.get("figure") or []) + (export.get("table") or [])
        parts += [f.get("caption") or "" for f in floats]
    joined = " ¶ ".join(parts)
    out.p, out.powers = p_values(joined)
    out.statistics = statistics(joined)
    paragraphs: OrderedDict[Any, list[str]] = OrderedDict()
    for r in rows:
        paragraphs.setdefault(r.get("paragraph_id") or f"t{r.get('text_id')}", []).append(r["text"])
    out.word_runs = word_runs(
        " ".join(s for p in paragraphs.values() for s in p) or " ".join(parts)
    )

    out.tables = list(_export_tables(export) if tei is None else _tei_tables(tei))
    for table in out.tables:
        for grid in table.grids:
            if grid.head is None:
                out.numbers.add(_best_header(grid, asked.numbers))
            else:
                out.numbers.add(table_numbers(grid, grid.head, is_p_column))

    # Title, abstract and reference list are measured on their own; the XML has no heading for them.
    skip = ("title", "abstract", "references")
    headings = (
        heading_key(s.get("header") or "") for s in sections if s.get("section_type") not in skip
    )
    out.headings = Counter(filter(None, headings))

    for name, (section_type, meta_field, _) in STATEMENTS.items():
        headed = asked.headed_statements.get(name, [])
        printed = {key(heading) for heading, _ in headed} - {""}
        typed = [i for i, s in enumerate(sections) if s.get("section_type") == section_type]
        chosen = {i for i, s in enumerate(sections) if key(s.get("header")) in printed}
        chosen.update(under_heading(section_type, [s.get("header") for s in sections]))
        out.statements[name] = [
            *_section_text(sections, sorted(chosen) or typed, rows),
            *after_heading(headed, " ".join(r["text"] for r in rows)),
        ]
        if tei is None:
            out.fields[name] = metadata.get(meta_field) or ""
        else:  # GROBID marks the section instead of filling a field; it has no mark for ethics
            marked = " ".join(_section_text(sections, typed, rows))
            out.fields[name] = None if name == "ethics" else marked
    if tei is None:
        numbers = [a for f in export.get("funding") or [] for a in f.get("award_ids") or []]
    else:
        numbers = [text(n) for n in tei.iter(f"{TEI}idno") if n.get("type") == "grant-number"]
    out.awards = {award_key(str(n)) for n in numbers} - {""}
    return out


def _section_text(sections: list[Any], chosen: list[int], rows: list[Any]) -> list[str]:
    """Headings and text of these sections: "Funding NA" can stand in the line of the heading."""
    ids = {sections[i]["section_id"] for i in chosen}
    headings = [sections[i].get("header") or "" for i in chosen]
    return [*headings, " ".join(r["text"] for r in rows if r.get("section_id") in ids)]


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def _counted(asked: Counter[Any], free: Counter[Any], given: Counter[Any]) -> list[int]:
    """[found, given, asked, right], where what is *free* counts neither way."""
    found = (asked & given).total()
    unasked = ((given - asked) & free).total()
    return [found, given.total() - unasked, asked.total(), found]


def _power_row(asked: Answers, given: Answers) -> list[int]:
    """Only a readable power is found or right. One that lost its raised sign is given, but wrong."""

    def values(counts: Counter[Any], readable: bool | None = None) -> Counter[Any]:
        out: Counter[Any] = Counter()
        for (relation, value, is_readable), n in counts.items():
            if readable is None or readable == is_readable:
                out[relation, value] += n
        return out

    wanted = values(asked.powers + asked.numbers.powers)
    free = values(asked.powers_free)
    given_powers = given.powers + given.numbers.powers
    found, count, total, right = _counted(wanted, free, values(given_powers, readable=True))
    return [found, count + values(given_powers, readable=False).total(), total, right]


def score(asked: Answers, given: Answers) -> dict[str, list[int]]:
    """{measure: [found, given, asked, right]} for one paper."""
    out = {
        "p_text": _counted(asked.p, asked.p_free, given.p),
        "p_power": _power_row(asked, given),
        "stat_text": _counted(asked.statistics, asked.statistics_free, given.statistics),
        "heading": _counted(asked.headings, asked.headings_free, given.headings),
    }
    out.update(_table_rows(asked, given))
    n = len(asked.word_runs & given.word_runs)
    out["body"] = [n, n, len(asked.word_runs), n]
    for name, printed in asked.statements.items():
        if not printed:
            continue
        in_field = given.fields.get(name)
        there = holds(printed, given.statements.get(name, [])) or holds(printed, [in_field or ""])
        out[f"st_{name}"] = [int(there), int(there), 1, int(there)]
        if in_field is not None:
            clean = holds(printed, [in_field]) and holds_little_else(printed, [in_field])
            out[f"stf_{name}"] = [int(clean), int(bool(in_field)), 1, int(clean)]
    if asked.awards:
        # A number that is printed, but not marked in the XML, counts neither way.
        n = len(asked.awards & given.awards)
        wrong = sum(a not in asked.printed for a in given.awards - asked.awards)
        out["award"] = [n, n + wrong, len(asked.awards), n]
    return out


def _table_rows(asked: Answers, given: Answers) -> dict[str, list[int]]:
    pictures = any(not t.grids for t in asked.tables)
    unnamed = any(not g.head for t in asked.tables for g in t.grids)

    def row(found: int, given_count: int, asked_count: int, unknown: bool) -> list[int]:
        """Where a table of the XML is a picture or does not mark its header, a number that the XML
        does not have may still be printed: the paper then counts for recall only."""
        return [found, 0 if unknown else given_count, asked_count, 0 if unknown else found]

    a, g = asked.numbers, given.numbers
    places = table_places(asked, given)
    return {
        "tab_found": _tables_found(asked, given),
        "tab_num": row(_shared(a.plain, g.plain), g.plain.total(), a.plain.total(), pictures),
        "tab_val": row(
            named_hits(a.named, g.named), g.named.total(), a.named.total(), pictures or unnamed
        ),
        "tab_p": row(_shared(a.p, g.p), g.p.total(), a.p.total(), pictures or unnamed),
        "tab_head": _header_rows_right(asked, given),
        "cell_place": row(places.placed, places.given, places.asked, pictures),
        "cell_named": row(
            places.named, places.given_named, places.asked_named, pictures or unnamed
        ),
    }


def _shared(asked: Counter[Any], given: Counter[Any]) -> int:
    return (asked & given).total()


def _tables_found(asked: Answers, given: Answers) -> list[int]:
    numbers, offered = ({t.number for t in a.tables} - {None} for a in (asked, given))
    # A table without a number is right only if the XML has one, too.
    nameless = [sum(t.number is None for t in a.tables) for a in (asked, given)]
    found = len(numbers & offered)
    return [found, len(offered) + max(0, nameless[1] - nameless[0]), len(numbers), found]


def _header_rows_right(asked: Answers, given: Answers) -> list[int]:
    wanted, offered = {}, {}
    for t in asked.tables:
        if t.number and len(t.grids) == 1:
            grid = t.grids[0]  # an empty header row only draws a rule
            wanted[t.number] = len(
                {c.row for c in grid.cells if c.row < (grid.head or 0) and c.text}
            )
    for t in reversed(given.tables):
        if t.number:
            offered[t.number] = t.grids[0].head
    both = [n for n, rows in wanted.items() if rows and offered.get(n)]
    right = sum(wanted[n] == offered[n] for n in both)
    return [right, len(both), len(both), right]


def table_places(asked: Answers, given: Answers) -> Places:
    pieces = [(t.number, grid) for t in given.tables for grid in t.grids]
    owners = find_owners(pieces, [(t.number, t.grids) for t in asked.tables])
    return score_places(
        [t.grids for t in asked.tables],
        [(owner, grid) for owner, (_, grid) in zip(owners, pieces, strict=True)],
    )


def summarise(per_paper: dict[str, dict[str, list[int]]]) -> dict[str, dict[str, Any]]:
    """All papers added up, and the papers by kind of mistake."""
    out = {}
    for measure in dict.fromkeys(m for scores in per_paper.values() for m in scores):
        rows = [scores[measure] for scores in per_paper.values() if measure in scores]
        found, given, asked, right = map(sum, zip(*rows, strict=True))
        recall_only = measure in RECALL_ONLY
        out[measure] = {
            "found": found,
            "given": given,
            "asked": asked,
            "right": right,
            "recall": round(found / asked, 4) if asked else None,
            "precision": round(right / given, 4) if given and not recall_only else None,
            **count_papers(rows, recall_only=recall_only),
        }
    return out


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def pdf_text(path: Path) -> str:
    """The text layer of a PDF."""
    import pypdfium2

    document = pypdfium2.PdfDocument(str(path))
    try:
        return "\n".join(page.get_textpage().get_text_range() for page in document)
    finally:
        document.close()


def differences(measure: str, asked: Answers, given: Answers) -> list[str]:
    """What is wrong in this measure, for --show."""
    if measure.startswith("cell_"):
        return [" | ".join(w) for w in table_places(asked, given).wrong]
    pick = {
        "p_text": lambda a: a.p,
        "p_power": lambda a: a.powers + a.numbers.powers,
        "stat_text": lambda a: a.statistics,
        "heading": lambda a: a.headings,
        "tab_num": lambda a: a.numbers.plain,
        "tab_val": lambda a: a.numbers.named,
        "tab_p": lambda a: a.numbers.p,
    }[measure]
    lost, extra = pick(asked) - pick(given), pick(given) - pick(asked)
    return [f"lost {x}" for x in lost.elements()] + [f"extra {x}" for x in extra.elements()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("raw", type=Path, help="Folder with <id>/jats.xml and <id>/paper.pdf")
    parser.add_argument("predictions", type=Path, help="Folder with <id>.json")
    parser.add_argument("output", type=Path)
    parser.add_argument("--tei", type=Path, help=f"GROBID's TEI files (<id>{TEI_SUFFIX})")
    parser.add_argument("--ids", type=Path, help="Score only these papers, one id per line")
    parser.add_argument(
        "--show", help="Print what is wrong in this measure, for example cell_named"
    )
    args = parser.parse_args(argv)

    ids = sorted(p.parent.name for p in args.raw.glob("*/jats.xml"))
    if args.ids:
        ids = args.ids.read_text(encoding="utf-8").split()
    per_paper, missing = {}, []
    for paper in ids:
        folder = args.raw / paper
        asked = read_key(
            parse_xml((folder / "jats.xml").read_bytes()), pdf_text(folder / "paper.pdf")
        )
        files = [args.predictions / f"{paper}.json"]
        if args.tei:
            files.append(args.tei / f"{paper}{TEI_SUFFIX}")
        if all(f.is_file() for f in files):
            export = json.loads(files[0].read_text(encoding="utf-8"))
            tei = parse_xml(files[1].read_bytes()) if args.tei else None
        else:
            missing.append(paper)
            export, tei = {}, parse_xml(b"<TEI/>") if args.tei else None
        given = read_prediction(export, tei, asked)
        per_paper[paper] = score(asked, given)
        for line in differences(args.show, asked, given) if args.show else []:
            print(f"{paper}: {line}")

    summary = summarise(per_paper)
    report = {
        "metric_family": "jats",
        "jats_metrics_version": JATS_METRICS_VERSION,
        "missing": missing,
        "recall_only": sorted(RECALL_ONLY),
        "summary": summary,
        "per_paper": per_paper,
    }
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{len(ids)} papers, {len(missing)} without a prediction")
    print(f"{'measure':12} {'found':>7} {'right':>7} {'papers':>7} {'no mistake':>11}")
    for measure, s in summary.items():
        clean = s["without_mistake"] / s["papers"] if s["papers"] else None
        cells = ["-" if v is None else f"{v:.1%}" for v in (s["recall"], s["precision"], clean)]
        print("{:12} {:>7} {:>7} {:>7} {:>11}".format(measure, *cells[:2], s["papers"], cells[2]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
