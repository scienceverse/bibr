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
import unicodedata
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from html.entities import html5 as _HTML5_ENTITIES
from html.entities import name2codepoint as _HTML4_ENTITIES
from pathlib import Path
from typing import Any

from lxml import etree as _lxml_etree
from lxml import html as lxml_html

from evaluation.jats_statements import (
    _letter_run_counts,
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
    _alike,
    column_name,
    find_owners,
    inherit_continuation_headers,
    make_grid,
    named_hits,
    pair_rows,
    score_places,
    span,
    table_numbers,
)
from evaluation.jats_text import (
    heading_key,
    is_inside,
    is_inside_unprinted,
    key,
    local,
    norm,
    p_values,
    statistics,
    text,
)
from evaluation.paper_shares import count_papers

# Avoid importing the TEI converter here. It depends on the native XML reader.
TEI_NS = "http://www.tei-c.org/ns/1.0"
TEI_SUFFIX = ".grobid.tei.xml"
JATS_METRICS_VERSION = 5
JATS_XML_ONLY_METRICS_VERSION = 1

# Independent oracle XML parser — intentionally decoupled from bibr.input.xml_entities
# so a parsing bug in bibr cannot hide on both sides of the benchmark.
_ORACLE_DTD = "\n".join(
    f"<!ATTLIST {r} "
    'xmlns:xlink CDATA "http://www.w3.org/1999/xlink" '
    'xmlns:mml CDATA "http://www.w3.org/1998/Math/MathML" '
    'xmlns:ali CDATA "http://www.niso.org/schemas/ali/1.0/" '
    'xmlns:xsi CDATA "http://www.w3.org/2001/XMLSchema-instance">'
    for r in ("article", "book", "book-part-wrapper", "book-part", "pmc-articleset", "OAI-PMH")
)


class _OracleDtdResolver(_lxml_etree.Resolver):
    def resolve(self, _url, _pubid, context):
        return self.resolve_string(_ORACLE_DTD, context)


def parse_oracle_xml(data: bytes) -> Any:
    """Read the answer key without calling the importer or loading external resources."""
    parser = _lxml_etree.XMLParser(
        resolve_entities=False, no_network=True, load_dtd=True, attribute_defaults=True
    )
    parser.resolvers.add(_OracleDtdResolver())
    try:
        root = _lxml_etree.fromstring(data, parser)
    except _lxml_etree.XMLSyntaxError as exc:
        # Some exports omit both the DTD and the namespace declarations it supplied.
        # Only retry this particular syntax failure. A second DOCTYPE is invalid XML.
        if not any(
            err.type_name in {"NS_ERR_UNDEFINED_NAMESPACE", "ERR_UNDECLARED_ENTITY"}
            for err in parser.error_log
        ):
            raise
        codec = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        try:
            source = data.decode(codec)
        except UnicodeError:
            raise exc from None
        source = re.sub(r"^<\?xml\s+.*?\?>", "", source, count=1, flags=re.DOTALL)
        source = '<!DOCTYPE article SYSTEM "urn:oracle:jats-ns">' + source
        root = _lxml_etree.fromstring(source.encode(), parser)

    # Replace unresolved nodes using standard character tables only. A declared
    # entity's value, including any external resource, must never be expanded.
    for node in list(root.iter(_lxml_etree.Entity)):
        name = node.name
        value = _HTML5_ENTITIES.get(name + ";")
        if value is None and name.startswith("b."):
            greek = _HTML5_ENTITIES.get(name[2:] + ";", "")
            if len(greek) == 1:
                value = unicodedata.normalize("NFKC", greek)
        if value is None and name in _HTML4_ENTITIES:
            value = chr(_HTML4_ENTITIES[name])
        suffix = (value or f"&{name};") + (node.tail or "")
        previous, parent = node.getprevious(), node.getparent()
        if previous is None:
            parent.text = (parent.text or "") + suffix
        else:
            previous.tail = (previous.tail or "") + suffix
        parent.remove(node)
    return root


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
# All measures report precision/FP penalties; kept empty for report schema compatibility.
RECALL_ONLY: frozenset[str] = frozenset()

_OTHER_ARTICLE = frozenset({"sub-article", "response"})
_NOT_RUNNING_TEXT = _OTHER_ARTICLE | {
    "table-wrap", "table-wrap-group", "ref-list", "supplementary-material", "alt-text", "long-desc",
}  # fmt: skip
_NOT_A_PARAGRAPH = _OTHER_ARTICLE | {
    "table-wrap", "fig", "boxed-text", "supplementary-material", "front", "ref-list",
    "alt-text", "long-desc",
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
    word_run_counts: Counter[Any] = field(default_factory=Counter)
    word_run_counts_free: Counter[Any] = field(default_factory=Counter)
    statements: dict[str, list[str]] = field(default_factory=dict)
    # The same with their printed headings, as (heading, text); only from the XML.
    headed_statements: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    # Whether absence of each statement kind is confirmed by full XML + PDF text (False when XML
    # lacks body/back or when the PDF explicitly prints a heading omitted from XML).
    statement_absence_confirmed: dict[str, bool] = field(default_factory=dict)
    # Clear (non-weak) statement sections emitted by a reader, for confirmed-absence FP scoring.
    statement_explicit: dict[str, bool] = field(default_factory=dict)
    fields: dict[str, str | None] = field(default_factory=dict)
    awards: set[str] = field(default_factory=set)
    printed: str = ""
    printed_text: str = ""
    page_text: str = ""
    has_table_headers: bool = True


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


def _word_run_counts(s: str) -> Counter[tuple[str, ...]]:
    """Multiset of five-word runs. Letters and digits are apart: a raised number may touch its word or not."""
    words = re.findall(r"[^\W\d_]+|\d+", norm(s).lower())
    return Counter(tuple(words[i : i + 5]) for i in range(len(words) - 4))


def word_runs(s: str) -> set[tuple[str, ...]]:
    """Runs of five words. Letters and digits are apart: a raised number may touch its word or not."""
    return set(_word_run_counts(s))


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


def _cals_markup_grid(tgroup: Any) -> Grid | None:
    """Build a :class:`Grid` from an OASIS/CALS ``<tgroup>`` element."""
    colspec_map: dict[str, int] = {}
    spanspec_map: dict[str, tuple[str, str]] = {}
    seq = 0
    for child in tgroup:
        tag = local(child)
        if tag == "colspec":
            seq += 1
            cname = (child.get("colname") or "").strip()
            raw_num = (child.get("colnum") or "").strip()
            cnum = span(raw_num) if raw_num else seq
            seq = cnum
            if cname:
                colspec_map[cname] = cnum
        elif tag == "spanspec":
            sname = (child.get("spanname") or "").strip()
            nst = (child.get("namest") or "").strip()
            nend = (child.get("nameend") or "").strip()
            if sname and nst:
                spanspec_map[sname] = (nst, nend)
    rows_els = [r for r in tgroup.iter("{*}row") if not is_inside(r, frozenset({"entrytbl"}))]
    if not rows_els:
        return None
    head = sum(1 for r in rows_els if local(r.getparent()) == "thead")
    parsed_rows: list[list[tuple[int, int, str]]] = []
    for row in rows_els:
        entries = [c for c in row if local(c) in ("entry", "entrytbl")]
        row_out: list[tuple[int, int, str]] = []
        for entry in entries:
            raw_more = (entry.get("morerows") or "").strip()
            rspan = span(raw_more) + 1 if raw_more.strip("0") else 1
            sname = (entry.get("spanname") or "").strip()
            namest = (entry.get("namest") or "").strip()
            nameend = (entry.get("nameend") or "").strip()
            if sname and not namest and sname in spanspec_map:
                namest, nameend = spanspec_map[sname]
            cspan = 1
            if namest and namest in colspec_map:
                s_col = colspec_map[namest]
                e_col = colspec_map.get(nameend) if nameend else None
                if e_col is not None and e_col >= s_col:
                    cspan = span(str(e_col - s_col + 1))
            row_out.append((rspan, cspan, text(entry, raised="^")))
        parsed_rows.append(row_out)
    return make_grid(parsed_rows, head)


def _select_oracle_tables(wrap: Any) -> list[Any]:
    """Select table/tgroup elements from *wrap*, picking at most ONE per ``<alternatives>``."""
    selected: list[Any] = []

    def _walk(node: Any) -> None:
        for child in node:
            tag = local(child)
            if not tag or tag == "table-wrap-foot":
                continue
            if tag == "alternatives":
                tables = [
                    c for c in child.iter("{*}table") if any(local(d) == "tr" for d in c.iter())
                ]
                if tables:
                    selected.append(tables[0])
                else:
                    tgroups = [
                        c
                        for c in child.iter("{*}tgroup")
                        if any(local(d) == "row" for d in c.iter())
                    ]
                    if tgroups:
                        selected.append(tgroups[0])
            elif tag == "table":
                if any(local(d) == "tr" for d in child.iter()):
                    selected.append(child)
                else:
                    selected.extend(child.iter("{*}tgroup"))
            elif tag == "tgroup":
                selected.append(child)
            else:
                _walk(child)

    _walk(wrap)
    return selected


def _key_tables(article: Any) -> list[PaperTable]:
    """The tables (XHTML or CALS, deduplicated across ``<alternatives>``)."""
    tables = []
    for wrap in article.iter("{*}table-wrap"):
        if is_inside(wrap, _OTHER_ARTICLE | {"supplementary-material"}) or is_inside_unprinted(
            wrap
        ):
            continue
        table = PaperTable(table_number(_own_text(wrap, "label")))
        for element in _select_oracle_tables(wrap):
            if local(element) == "tgroup":
                grid = _cals_markup_grid(element)
                if grid is not None:
                    table.grids.append(grid)
                continue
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
        if (
            is_inside(title, _NOT_A_PARAGRAPH)
            or is_inside_unprinted(title)
            or local(parent) not in ("sec", "ack", "app", "notes", "glossary", "def-list")
        ):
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
        if (
            tag not in ("sec", "notes", "fn", "ack", "funding-statement", "app")
            or is_inside(e, outside)
            or is_inside_unprinted(e)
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


def _unwrap_oracle_root(root: Any) -> Any:
    """Return the effective ``<article>`` or BITS ``<book-part>`` root."""
    tag = local(root)
    if tag in ("article", "book-part"):
        return root
    found = next(root.iter("{*}article"), None)
    if found is not None:
        return found
    found_bp = next(root.iter("{*}book-part"), None)
    if found_bp is not None:
        return found_bp
    return root


def read_key(root: Any, page: str) -> Answers:
    """The answers of one paper. *page* is the text of its PDF, to tell what is printed."""
    article = _unwrap_oracle_root(root)
    out = Answers()
    asked: list[Any] = []  # elements of the running text
    free: list[Any] = []  # those whose numbers are not asked for
    for part in article:
        if local(part) in ("front", "book-part-meta"):
            for abstract in part.iter("{*}abstract", "{*}trans-abstract"):
                if is_inside_unprinted(abstract):
                    continue
                atype = (abstract.get("abstract-type") or "").strip().lower()
                main = local(abstract) == "abstract" and atype in ("", "standard")
                (asked if main else free).append(abstract)
        elif local(part) in ("body", "named-book-part-body", "back", "floats-group"):
            asked.append(part)
    apart = frozenset({"table-wrap", "supplementary-material"})
    free += [
        e
        for e in article.iter("{*}table-wrap", "{*}supplementary-material")
        if not is_inside(e, apart) and not is_inside_unprinted(e)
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
            if not is_inside(p, _NOT_A_PARAGRAPH) and not is_inside_unprinted(p):
                out.word_run_counts += _word_run_counts(text(p, skip, frozenset({"xref"})))
        out.word_runs = set(out.word_run_counts)
    out.headed_statements = _key_statements(article)
    for name, found in out.headed_statements.items():
        out.statements[name] = [content for _, content in found]
    out.page_text = page
    has_full_xml = any(
        local(part) in ("body", "back") and (list(part) or (part.text or "").strip())
        for part in article
    )
    page_lines = [line.strip() for line in page.splitlines() if line.strip()]
    for name, (section_type, _, _) in STATEMENTS.items():
        if out.statements[name]:
            out.statement_absence_confirmed[name] = True
            continue
        printed_on_page = any(
            names_statement(section_type, line)
            or names_statement(section_type, _run_in_heading(line)[0])
            for line in page_lines
        )
        # Absence is confirmed only when XML has body/back content AND the PDF page does not
        # print an unannotated statement heading of that kind.
        out.statement_absence_confirmed[name] = has_full_xml and not printed_on_page
    # A funding note can stand on the first page, which the XML keeps in <front>.
    front_notes = [
        text(e)
        for e in article.iter("{*}fn", "{*}notes", "{*}funding-statement")
        if is_inside(e, frozenset({"front"})) and not is_inside_unprinted(e)
    ]
    # Printed non-body text (front/captions/tables/paragraph joins/PDF) counts neither way so
    # legitimate extra prose is excused while hallucinations and duplicated paragraphs are caught.
    printed_xml_runs = _word_run_counts(running) + _word_run_counts(other)
    for note in front_notes:
        printed_xml_runs += _word_run_counts(note)
    xml_free = printed_xml_runs - out.word_run_counts
    page_runs = _word_run_counts(page)
    out.word_run_counts_free = xml_free + (page_runs - out.word_run_counts - xml_free)
    out.printed_text = " ".join(s for s in (running, other, *front_notes, page) if s)
    out.printed = re.sub(r"[^0-9a-z]", "", norm(" ".join([running, *front_notes])).lower())
    awards = {
        award_key(text(e))
        for e in article.iter("{*}award-id")
        if not is_inside(e, _OTHER_ARTICLE) and not is_inside_unprinted(e)
    }
    out.awards = {a for a in awards if len(a) >= 4 and re.search(r"\d", a) and a in out.printed}
    return out


# ---------------------------------------------------------------------------
# A bibr export, or GROBID's output
# ---------------------------------------------------------------------------


def _explicit_header_rows(table: dict[str, Any]) -> int | None:
    raw = table.get("header_rows")
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    return None


def _markup_header_rows(rows: list[Any]) -> int:
    head = _header_rows(rows)
    if head:
        return head
    body = (i for i, tr in enumerate(rows) if any(local(c) == "td" for c in tr))
    return next(body, 0)


def _html_table_elements(html_str: str) -> list[Any]:
    """Top-level ``<table>`` elements in an HTML snippet (handling multi-table continuations)."""
    fragments = lxml_html.fragments_fromstring(html_str)
    tables: list[Any] = []
    for frag in fragments:
        if isinstance(frag, str):
            continue
        if local(frag) == "table":
            tables.append(frag)
        else:
            for el in frag.iter("table"):
                if not is_inside(el, frozenset({"table"})):
                    tables.append(el)
    return tables


def _same_header_columns(a: Grid, b: Grid) -> bool:
    """Whether two headed grids with equal column counts carry the same column names."""
    if a.cols != b.cols or a.cols <= 0 or not a.head or not b.head:
        return False
    return all(
        _alike(
            " ".join(column_name(a, a.head, col)),
            " ".join(column_name(b, b.head, col)),
        )
        for col in range(a.cols)
    )


def _merge_compatible_table_pieces(
    piece_specs: list[tuple[list[list[tuple[int, int, str]]], int]],
) -> list[Grid]:
    """Join compatible multi-``<table>`` continuation pieces inside one exported table.

    - A headerless continuation piece (``head == 0``) with the same column count joins
      onto the preceding grid with all of its body rows preserved (never dropping row 0)
      so it inherits column names and p-value column semantics cleanly.
    - A repeated-header continuation piece with the same column count, header depth, and
      matching column names strips its repeated header rows and joins its body rows.
    - Incompatible pieces (different column count, header depth, or distinct column names)
      remain separate grids.
    """
    if not piece_specs:
        return []
    out: list[Grid] = []
    acc_rows, acc_head = list(piece_specs[0][0]), piece_specs[0][1]
    acc_grid = make_grid(acc_rows, acc_head)
    for rows_k, head_k in piece_specs[1:]:
        grid_k = make_grid(rows_k, head_k)
        same_cols = acc_grid.cols > 0 and grid_k.cols == acc_grid.cols
        if same_cols and head_k == 0:
            acc_rows.extend(rows_k)
        elif (
            same_cols
            and head_k > 0
            and head_k == acc_head
            and _same_header_columns(acc_grid, grid_k)
        ):
            acc_rows.extend(rows_k[head_k:])
        else:
            finalized = make_grid(acc_rows, acc_head)
            finalized.declared_head = acc_head
            out.append(finalized)
            acc_rows, acc_head = list(rows_k), head_k
            acc_grid = grid_k
    finalized = make_grid(acc_rows, acc_head)
    finalized.declared_head = acc_head
    out.append(finalized)
    return inherit_continuation_headers(out)


def _export_tables(export: dict[str, Any]) -> Iterable[PaperTable]:
    for table in export.get("table") or []:
        explicit_head = _explicit_header_rows(table)
        grids: list[Grid] = []
        raw_html = table.get("html")
        if isinstance(raw_html, str) and raw_html.strip():
            table_els = _html_table_elements(raw_html)
            if table_els:
                piece_specs: list[tuple[list[list[tuple[int, int, str]]], int]] = []
                for idx, tbl in enumerate(table_els):
                    rows = list(tbl.iter("tr"))
                    if not rows:
                        continue
                    markup_head = _markup_header_rows(rows)
                    if markup_head:
                        head = markup_head
                    elif explicit_head is not None and idx == 0:
                        head = min(explicit_head, len(rows))
                    else:
                        head = 0
                    rows_cells = [_cells(tr, ("td", "th"), ("rowspan", "colspan")) for tr in rows]
                    piece_specs.append((rows_cells, head))
                grids.extend(_merge_compatible_table_pieces(piece_specs))
            else:
                rows = list(lxml_html.fromstring(raw_html).iter("tr"))
                if rows:
                    markup_head = _markup_header_rows(rows)
                    head = (
                        markup_head
                        if markup_head
                        else (min(explicit_head, len(rows)) if explicit_head is not None else 0)
                    )
                    grid = markup_grid(rows, head)
                    grid.declared_head = head
                    grids.append(grid)
        if not grids:
            contents = [[(1, 1, str(c or "")) for c in row] for row in table.get("contents") or []]
            if contents:
                # Per Schema v13 TableExport, ``contents`` flattens multi-row HTML headers
                # into a single header row ``contents[0]``, while ``header_rows`` records the
                # physical HTML header depth (0 when unheaded, >=1 collapsed to 1 row here).
                contents_head = 0 if (explicit_head is None or explicit_head == 0) else 1
                grid = make_grid(contents, contents_head)
                grid.declared_head = explicit_head
                grids.append(grid)
        yield PaperTable(table_number(table.get("label")), grids)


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
    out = Answers(has_table_headers=tei is None)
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
    body_text = " ".join(s for p in paragraphs.values() for s in p) or " ".join(parts)
    out.word_run_counts = _word_run_counts(body_text)
    out.word_runs = set(out.word_run_counts)

    out.tables = list(_export_tables(export) if tei is None else _tei_tables(tei))
    by_num_grids: dict[str, list[Grid]] = defaultdict(list)
    for table in out.tables:
        if table.number is not None:
            by_num_grids[table.number].extend(table.grids)
    inherited_by_num = {num: inherit_continuation_headers(gs) for num, gs in by_num_grids.items()}
    num_offsets: dict[str, int] = defaultdict(int)
    for table in out.tables:
        if table.number is not None:
            start = num_offsets[table.number]
            table.grids = inherited_by_num[table.number][start : start + len(table.grids)]
            num_offsets[table.number] = start + len(table.grids)
        else:
            table.grids = inherit_continuation_headers(table.grids)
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

    other_section_types = frozenset(
        {"introduction", "methods", "results", "discussion", "conclusions", "references"}
        | {st for st, _, _ in STATEMENTS.values()}
    )
    for name, (section_type, meta_field, _) in STATEMENTS.items():
        headed = asked.headed_statements.get(name, [])
        printed = {key(heading) for heading, _ in headed} - {""}
        typed = [i for i, s in enumerate(sections) if s.get("section_type") == section_type]
        chosen = {i for i, s in enumerate(sections) if key(s.get("header")) in printed}
        clear_headings = [
            i for i, s in enumerate(sections) if names_statement(section_type, s.get("header"))
        ]
        if clear_headings:
            chosen.update(clear_headings)
        else:
            # Weak headings (e.g. "Disclosure") cannot steal sections explicitly typed as another
            # statement or core body section.
            weak_headings = [
                i
                for i in under_heading(section_type, [s.get("header") for s in sections])
                if (sections[i].get("section_type") or "unknown")
                not in (other_section_types - {section_type})
            ]
            chosen.update(weak_headings)
        out.statements[name] = [
            *_section_text(sections, sorted(chosen) or typed, rows),
            *after_heading(headed, rows),
        ]
        # Explicit claim of this statement kind (non-weak heading or explicit section_type)
        # so unrelated generic "Disclosure" sections do not trigger false FPs on 0-statement papers.
        explicit_idxs = sorted(set(clear_headings) | set(typed))
        out.statement_explicit[name] = any(
            s.strip() for s in _section_text(sections, explicit_idxs, rows)
        )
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


def _is_printed_in_paper(candidate: str, paper_text: str) -> bool:
    """Whether a predicted statement is genuinely printed in the JATS XML or PDF page text.

    Uses multiset 5-letter runs (so repetitive filler padding fails) for texts >= 15 runs,
    and word-boundary containment via ``holds()`` for short statements ("None declared.").
    """
    if not candidate.strip() or not paper_text.strip():
        return False
    cand_counts = _letter_run_counts(candidate)
    total = cand_counts.total()
    if total >= 15:
        paper_counts = _letter_run_counts(paper_text)
        matched = (cand_counts & paper_counts).total()
        return matched >= 0.7 * total
    return holds([candidate], [paper_text])


def _power_values(counts: Counter[Any], readable: bool | None = None) -> Counter[Any]:
    out: Counter[Any] = Counter()
    for (relation, value, is_readable), n in counts.items():
        if readable is None or readable == is_readable:
            out[relation, value] += n
    return out


def _power_counts(
    asked_powers: Counter[Any], free_powers: Counter[Any], given_powers: Counter[Any]
) -> list[int]:
    """[found, given, asked, right] for powers of ten; flattened exponents count as given/wrong."""
    wanted = _power_values(asked_powers)
    free = _power_values(free_powers)
    found, count, total, right = _counted(wanted, free, _power_values(given_powers, readable=True))
    return [found, count + _power_values(given_powers, readable=False).total(), total, right]


def score(asked: Answers, given: Answers) -> dict[str, list[int]]:
    """{measure: [found, given, asked, right]} for one paper."""
    table_scores, table_power = _table_rows(asked, given)
    text_power = _power_counts(asked.powers, asked.powers_free, given.powers)
    p_power = [a + b for a, b in zip(text_power, table_power, strict=True)]
    out = {
        "p_text": _counted(asked.p, asked.p_free, given.p),
        "p_power": p_power,
        "stat_text": _counted(asked.statistics, asked.statistics_free, given.statistics),
        "heading": _counted(asked.headings, asked.headings_free, given.headings),
    }
    out.update(table_scores)
    out["body"] = _counted(asked.word_run_counts, asked.word_run_counts_free, given.word_run_counts)
    for name in STATEMENTS:
        printed = asked.statements.get(name, [])
        given_st = given.statements.get(name, [])
        in_field = given.fields.get(name)
        has_field = bool((in_field or "").strip())
        has_section = any(s.strip() for s in given_st)
        has_given = has_section or has_field
        if printed:
            there = holds(printed, given_st) or holds(printed, [in_field or ""])
            out[f"st_{name}"] = [int(there), int(there or has_given), 1, int(there)]
            if in_field is not None:
                clean = holds(printed, [in_field]) and holds_little_else(printed, [in_field])
                out[f"stf_{name}"] = [int(clean), int(has_field), 1, int(clean)]
        else:
            # Mirror ``award``'s exemption: real statement text printed in the JATS XML or PDF
            # (e.g., an ethics note inside Methods or funding inside Acknowledgements) that XML
            # simply did not wrap in statement tags counts neither way; only genuinely unprinted
            # hallucinations or filler-padded predictions count as false positives.
            confirmed_absent = asked.statement_absence_confirmed.get(name, True)
            explicit_section = given.statement_explicit.get(name, has_section)
            paper_source = asked.printed_text if confirmed_absent else asked.page_text
            if explicit_section or has_field:
                section_body = " ".join(s for s in given_st if s.strip())
                field_text = (in_field or "").strip()
                section_printed = bool(
                    section_body and _is_printed_in_paper(section_body, paper_source)
                )
                field_printed = bool(field_text and _is_printed_in_paper(field_text, paper_source))
                if confirmed_absent or asked.page_text:
                    if (explicit_section and not section_printed) or (
                        has_field and not field_printed
                    ):
                        out[f"st_{name}"] = [0, 1, 0, 0]
                    if in_field is not None and has_field and not field_printed:
                        out[f"stf_{name}"] = [0, 1, 0, 0]
    # A number that is printed, but not marked in the XML, counts neither way.
    wrong_awards = sum(a not in asked.printed for a in given.awards - asked.awards)
    if asked.awards or wrong_awards:
        n = len(asked.awards & given.awards)
        out["award"] = [n, n + wrong_awards, len(asked.awards), n]
    return out


def _table_rows(asked: Answers, given: Answers) -> tuple[dict[str, list[int]], list[int]]:
    """Score tables per table (and per grid for header-dependent measures) to avoid cross-table
    value/power leakage and whole-paper wipeouts."""
    pieces = [(t.number, grid) for t in given.tables for grid in t.grids]
    owners = find_owners(pieces, [(t.number, t.grids) for t in asked.tables])
    by_owner: dict[int | None, list[Grid]] = defaultdict(list)
    for (_, grid), owner in zip(pieces, owners, strict=True):
        by_owner[owner].append(grid)

    num_found = num_given = num_asked = num_right = 0
    val_found = val_given = val_asked = val_right = 0
    p_found = p_given = p_asked = p_right = 0
    pw_found = pw_given = pw_asked = pw_right = 0

    for idx, table in enumerate(asked.tables):
        if not table.grids:
            # Picture-only XML table: excluded per table without wiping out other tables.
            continue
        owned_pieces = inherit_continuation_headers(by_owner[idx])
        a_nums = TableNumbers()
        for grid in table.grids:
            a_nums.add(table_numbers(grid, grid.head or 0, is_p_column))
        g_nums = TableNumbers()
        for piece in owned_pieces:
            if piece.head is None:
                g_nums.add(_best_header(piece, a_nums))
            else:
                g_nums.add(table_numbers(piece, piece.head, is_p_column))

        nf = _shared(a_nums.plain, g_nums.plain)
        num_found += nf
        num_given += g_nums.plain.total()
        num_asked += a_nums.plain.total()
        num_right += nf

        # Per-grid header eligibility: never let one unheaded continuation erase a headed grid.
        headed_grids = [g for g in table.grids if g.head]
        unheaded_grids = [g for g in table.grids if not g.head]
        if not headed_grids:
            continue
        if not unheaded_grids:
            a_headed = a_nums
            g_headed = g_nums
            mixed = False
        else:
            mixed = True
            a_headed = TableNumbers()
            for g in headed_grids:
                a_headed.add(table_numbers(g, g.head or 0, is_p_column))
            g_headed = TableNumbers()
            for piece in owned_pieces:
                best_h = max((_grid_overlap(g, piece) for g in headed_grids), default=0)
                best_u = max((_grid_overlap(g, piece) for g in unheaded_grids), default=0)
                if best_h >= best_u:
                    if piece.head is None:
                        g_headed.add(_best_header(piece, a_headed))
                    else:
                        g_headed.add(table_numbers(piece, piece.head, is_p_column))

        vf = named_hits(a_headed.named, g_headed.named)
        pf = _shared(a_headed.p, g_headed.p)
        val_found += vf
        val_asked += a_headed.named.total()
        p_found += pf
        p_asked += a_headed.p.total()
        val_given += g_headed.named.total() if not mixed or g_headed.named else vf
        val_right += vf
        p_given += g_headed.p.total() if not mixed or g_headed.p else pf
        p_right += pf

        t_pw = _power_counts(a_headed.powers, Counter(), g_headed.powers)
        pw_found += t_pw[0]
        pw_given += t_pw[1]
        pw_asked += t_pw[2]
        pw_right += t_pw[3]

    # Unowned predicted pieces count as false positives unless matched to an unmatched nameless
    # picture-only XML table.
    unmatched_nameless_pics = sum(
        1
        for i, t in enumerate(asked.tables)
        if not t.grids and t.number is None and not by_owner[i]
    )
    place_pieces: list[tuple[int | None, Grid]] = []
    for (num, piece), owner in zip(pieces, owners, strict=True):
        if owner is None:
            if num is None and unmatched_nameless_pics > 0:
                unmatched_nameless_pics -= 1
                continue
            u_nums = table_numbers(piece, 1 if piece.head is None else piece.head, is_p_column)
            num_given += u_nums.plain.total()
            val_given += u_nums.named.total()
            p_given += u_nums.p.total()
            pw_given += u_nums.powers.total()
        place_pieces.append((owner, piece))

    places = score_places([t.grids for t in asked.tables], place_pieces)
    scores = {
        "tab_found": _tables_found(asked, given),
        "tab_num": [num_found, num_given, num_asked, num_right],
        "tab_val": [val_found, val_given, val_asked, val_right],
        "tab_p": [p_found, p_given, p_asked, p_right],
        "tab_head": _header_rows_right(asked, given, by_owner),
        "cell_place": [places.placed, places.given, places.asked, places.placed],
        "cell_named": [places.named, places.given_named, places.asked_named, places.named],
    }
    return scores, [pw_found, pw_given, pw_asked, pw_right]


def _shared(asked: Counter[Any], given: Counter[Any]) -> int:
    return (asked & given).total()


def _table_body_sig(table: PaperTable) -> Counter[str]:
    body = Counter(
        cell.text
        for grid in table.grids
        for cell in grid.cells
        if cell.row >= (grid.head or 0) and cell.text
    )
    if body:
        return body
    return Counter(cell.text for grid in table.grids for cell in grid.cells if cell.text)


def _tables_found(asked: Answers, given: Answers) -> list[int]:
    asked_counts = Counter(t.number for t in asked.tables if t.number is not None)
    numbers = set(asked_counts)
    by_num: dict[str, list[PaperTable]] = defaultdict(list)
    for t in given.tables:
        if t.number is not None:
            by_num[t.number].append(t)

    offered_count = 0
    for num, tables in by_num.items():
        # Permutation-invariant duplicate classification: sort deterministically by descending
        # body size + canonical cell multiset, and compare overlap against min(|A|, |B|) so
        # subset/identical duplicates are flagged regardless of input order while disjoint
        # multi-page continuations stay merged as one logical table.
        sigs = [_table_body_sig(tbl) for tbl in tables]
        ordered = sorted(sigs, key=lambda s: (-s.total(), tuple(sorted(s.items()))))
        kept_sigs: list[Counter[str]] = []
        duplicates = 0
        for sig in ordered:
            is_dup = any(
                (not sig and not prev)
                or (sig and prev and (sig & prev).total() >= 0.5 * min(sig.total(), prev.total()))
                for prev in kept_sigs
            )
            if is_dup:
                duplicates += 1
            else:
                kept_sigs.append(sig)
        allowed_extra = max(0, asked_counts.get(num, 1) - 1)
        offered_count += 1 + max(0, duplicates - allowed_extra)

    # A table without a number is right only if the XML has one, too.
    nameless = [sum(t.number is None for t in a.tables) for a in (asked, given)]
    found = len(numbers & set(by_num))
    return [found, offered_count + max(0, nameless[1] - nameless[0]), len(numbers), found]


def _nonempty_header_rows(grid: Grid) -> int:
    """Count non-empty header rows (an empty header row only draws a rule)."""
    return len({c.row for c in grid.cells if c.row < (grid.head or 0) and c.text})


def _effective_declared_head(grid: Grid) -> int | None:
    """Physical header depth of a predicted grid (using declared_head for flattened contents)."""
    return grid.declared_head if grid.declared_head is not None else grid.head


def _grid_overlap(a: Grid, b: Grid) -> int:
    ca = Counter(x for c in a.cells for x in c.contents)
    cb = Counter(x for c in b.cells for x in c.contents)
    return (ca & cb).total()


def _header_rows_right(
    asked: Answers,
    given: Answers,
    by_owner: dict[int | None, list[Grid]] | None = None,
) -> list[int]:
    if not given.has_table_headers:
        return [0, 0, 0, 0]
    if by_owner is None:
        pieces = [(t.number, grid) for t in given.tables for grid in t.grids]
        owners = find_owners(pieces, [(t.number, t.grids) for t in asked.tables])
        by_owner = defaultdict(list)
        for (_, grid), owner in zip(pieces, owners, strict=True):
            by_owner[owner].append(grid)

    found = given_count = asked_count = right = 0
    for idx, table in enumerate(asked.tables):
        if not table.grids:
            continue
        g_pieces = [g for g in by_owner[idx] if _effective_declared_head(g) is not None]
        if len(table.grids) == 1:
            g_a = table.grids[0]
            wanted = _nonempty_header_rows(g_a)
            asked_count += 1
            if not g_pieces:
                continue
            given_count += 1
            ok = _effective_declared_head(g_pieces[0]) == wanted
            for extra in g_pieces[1:]:
                extra_head = _effective_declared_head(extra)
                if extra_head == wanted:
                    continue
                if extra_head == 0 and wanted > 0:
                    # A continuation piece with no repeated header must start at a body row.
                    row_map = pair_rows(g_a, extra)
                    first_asked = next((a for a, b in row_map.items() if b == 0), None)
                    if first_asked is not None and first_asked >= (g_a.head or 0):
                        continue
                ok = False
            if ok:
                found += 1
                right += 1
        else:
            # Multi-grid XML table: one-to-one matching without reopening exhausted pieces so
            # one predicted grid can never receive credit for two independent gold grids.
            asked_count += len(table.grids)
            if not g_pieces:
                continue
            scored_edges = [
                (_grid_overlap(g_a, g_p), gi, pi)
                for gi, g_a in enumerate(table.grids)
                for pi, g_p in enumerate(g_pieces)
            ]
            scored_edges.sort(key=lambda e: (-e[0], e[1], e[2]))
            used_g: set[int] = set()
            used_p: set[int] = set()
            for _ov, gi, pi in scored_edges:
                if gi in used_g or pi in used_p:
                    continue
                used_g.add(gi)
                used_p.add(pi)
                wanted = _nonempty_header_rows(table.grids[gi])
                given_count += 1
                if _effective_declared_head(g_pieces[pi]) == wanted:
                    found += 1
                    right += 1
    return [found, given_count, asked_count, right]


def table_places(asked: Answers, given: Answers) -> Places:
    pieces = [(t.number, grid) for t in given.tables for grid in t.grids]
    owners = find_owners(pieces, [(t.number, t.grids) for t in asked.tables])
    by_owner: dict[int | None, list[Grid]] = defaultdict(list)
    for (_, grid), owner in zip(pieces, owners, strict=True):
        by_owner[owner].append(grid)
    unmatched_nameless_pics = sum(
        1
        for i, t in enumerate(asked.tables)
        if not t.grids and t.number is None and not by_owner[i]
    )
    place_pieces: list[tuple[int | None, Grid]] = []
    for (num, grid), owner in zip(pieces, owners, strict=True):
        if owner is None and num is None and unmatched_nameless_pics > 0:
            unmatched_nameless_pics -= 1
            continue
        place_pieces.append((owner, grid))
    return score_places([t.grids for t in asked.tables], place_pieces)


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


def xml_inputs(raw: Path, ids: Path | None, *, flat: bool) -> dict[str, Path]:
    """With a manifest, look up only its entries, even in a mixed input directory."""
    if ids is not None:
        files: dict[str, Path] = {}
        for name in ids.read_text(encoding="utf-8").split():
            if name in {".", ".."} or Path(name).name != name or "\\" in name:
                raise ValueError("Expected one basename per line")
            candidates = [raw / name / "jats.xml"]
            if flat:
                candidates.extend(raw / f"{name}.{ext}" for ext in ("xml", "nxml", "jats"))
            files[name] = next((p for p in candidates if p.is_file()), candidates[0])
        return files

    files = {path.parent.name: path for path in sorted(raw.glob("*/jats.xml"))}
    if flat:
        for ext in ("*.xml", "*.nxml", "*.jats"):
            for path in sorted(raw.glob(ext)):
                files.setdefault(path.stem, path)
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("raw", type=Path, help="Folder with <id>/jats.xml and <id>/paper.pdf")
    parser.add_argument("predictions", type=Path, help="Folder with <id>.json")
    parser.add_argument("output", type=Path)
    parser.add_argument("--tei", type=Path, help=f"GROBID's TEI files (<id>{TEI_SUFFIX})")
    parser.add_argument("--ids", type=Path, help="Score only these papers, one id per line")
    parser.add_argument(
        "--xml-only",
        action="store_true",
        help="Score XML imports without requiring paper.pdf (accepts <id>/jats.xml or <id>.{xml,nxml,jats}); "
        "versioned separately as metric_family='jats_xml_only'.",
    )
    parser.add_argument(
        "--show", help="Print what is wrong in this measure, for example cell_named"
    )
    args = parser.parse_args(argv)

    xml_by_id = xml_inputs(args.raw, args.ids, flat=args.xml_only)
    ids = sorted(xml_by_id)
    per_paper, missing = {}, []
    for paper in ids:
        xml_path = xml_by_id.get(paper) or (args.raw / paper / "jats.xml")
        pdf_path = args.raw / paper / "paper.pdf"
        page_str = "" if args.xml_only else pdf_text(pdf_path)
        asked = read_key(parse_oracle_xml(xml_path.read_bytes()), page_str)
        files = [args.predictions / f"{paper}.json"]
        if args.tei:
            files.append(args.tei / f"{paper}{TEI_SUFFIX}")
        if all(f.is_file() for f in files):
            export = json.loads(files[0].read_text(encoding="utf-8"))
            tei = parse_oracle_xml(files[1].read_bytes()) if args.tei else None
        else:
            missing.append(paper)
            export, tei = {}, parse_oracle_xml(b"<TEI/>") if args.tei else None
        given = read_prediction(export, tei, asked)
        per_paper[paper] = score(asked, given)
        for line in differences(args.show, asked, given) if args.show else []:
            print(f"{paper}: {line}")

    summary = summarise(per_paper)
    report: dict[str, Any] = {
        "metric_family": "jats_xml_only" if args.xml_only else "jats",
        "jats_metrics_version": JATS_METRICS_VERSION,
        "missing": missing,
        "recall_only": sorted(RECALL_ONLY),
        "summary": summary,
        "per_paper": per_paper,
    }
    if args.xml_only:
        report["jats_xml_only_metrics_version"] = JATS_XML_ONLY_METRICS_VERSION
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
