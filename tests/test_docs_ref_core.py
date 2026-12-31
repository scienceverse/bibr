"""Generated-reference renderers produce the content the docs nav links to."""

import importlib.util
import re
from pathlib import Path

import pytest

_CORE_PATH = Path(__file__).parents[1] / "scripts" / "docs_ref_core.py"


@pytest.fixture(scope="module")
def core():
    spec = importlib.util.spec_from_file_location("docs_ref_core", _CORE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_settings_md_has_sections_and_fields(core):
    md = core.render_settings_md()
    assert "## LLM" in md
    assert "`LLM_PROVIDER`" in md
    assert "`OCR_BACKEND`" in md
    assert "`ENVIRONMENT`" in md  # top-level section
    # descriptions actually flow through
    assert "provider" in md.lower()


def test_settings_md_intro_cites_config_commands(core):
    """``bibr config show``/``config path`` now exist — the intro should

    point readers at them, in addition to the underlying env vars / .env
    mechanism (this pointer was intentionally dropped in a prior docs pass
    before the ``bibr config`` subcommand suite shipped; restored here).
    """
    md = core.render_settings_md()
    assert "bibr config show" in md
    assert "bibr config path" in md
    assert "environment variables" in md.lower()
    assert ".env" in md


def test_cli_md_covers_subcommands_and_flags(core):
    md = core.render_cli_md()
    assert "## bibr chew" in md
    assert "## bibr setup" in md
    assert "## bibr preset save" in md  # nested subparser flattened
    assert "`-o" in md or "`--output" in md


def test_cli_md_protects_path_placeholders_and_globs_from_html_and_emphasis(core):
    md = core.render_cli_md()
    batch = md.split("## bibr batch\n", 1)[1].split("\n## ", 1)[0]
    description, options = batch.split("| Flag |", 1)
    path = "`<out>/tables/<table>/part-*.parquet`"
    assert path in description
    assert path in options
    assert "`<out>/shards/part-*.jsonl.zst`" in options
    assert "`<name>.json.receipt.json`" in md
    assert "`*_match`" in md and "`extraction_*`" in md


def test_cli_md_includes_delegated_help_and_demo_flags(core):
    md = core.render_cli_md()
    assert "bibr setup --advanced" in md
    assert "bibr serve --help" in md
    demo = md.split("## bibr demo\n", 1)[1].split("\n## ", 1)[0]
    assert "`--share`" in demo
    assert "`--presets`" in demo
    assert "`--port` | `7860`" in demo


def test_cli_md_no_bare_sections(core):
    """Every '## bibr <cmd>' heading must be followed by real content

    (prose and/or an options table) before the next heading — not a bare
    heading with nothing under it. Regression for subcommands built with
    only ``help=`` and no ``description=`` (bibr setup/serve/demo/doctor,
    preset list/deactivate), which used to render as heading + empty table.
    """
    md = core.render_cli_md()
    lines = md.splitlines()
    heading_idxs = [i for i, line in enumerate(lines) if line.startswith("## bibr")]
    assert heading_idxs, "no '## bibr ...' headings found"
    for pos, i in enumerate(heading_idxs):
        end = heading_idxs[pos + 1] if pos + 1 < len(heading_idxs) else len(lines)
        body = lines[i + 1 : end]
        assert any(line.strip() for line in body), f"bare section: {lines[i]!r}"


def test_cli_serve_has_description(core):
    """'bibr serve' is built with only help= (no description=); the renderer

    must still surface that help text as prose under the heading.
    """
    md = core.render_cli_md()
    lines = md.splitlines()
    i = lines.index("## bibr serve")
    following = next(line for line in lines[i + 1 :] if line.strip())
    assert not following.startswith("|"), "expected prose, not a table row"
    assert "litserve" in following.lower() or "http api" in following.lower()


def test_cli_md_no_empty_options_tables(core):
    """A '| Flag | Default | Description |' header must always be followed

    by at least one data row — never left dangling with zero rows (that's
    the "empty three-column table" bug, now handled by omitting the table
    entirely when a parser has nothing to document).
    """
    md = core.render_cli_md()
    lines = md.splitlines()
    for i, line in enumerate(lines):
        if line == "| Flag | Default | Description |":
            assert i + 2 < len(lines), "table header with no separator/rows at all"
            assert lines[i + 1] == "|---|---|---|"
            next_line = lines[i + 2] if i + 2 < len(lines) else ""
            assert next_line.startswith("|"), f"empty options table after: {line!r}"


def test_schema_md_pins_live_version(core):
    from bibr.export.json_export import _SCHEMA_VERSION

    md = core.render_schema_md()
    assert f"v{_SCHEMA_VERSION}" in md
    assert "`metadata`" in md
    assert "`validation`" in md


# Block/type names are backtick-delimited and never contain a backtick
# themselves, so this splits correctly on backticks even though a union type
# cell (e.g. ``ExtractionExport | None``) contains a raw, unescaped pipe that
# a naive pipe-split would mistake for a column separator. Pipes inside a
# code span don't need escaping in Python-Markdown's `tables` extension
# (mkdocs-material's toolchain), which is code-span-aware when splitting
# row cells.
_SCHEMA_ROW_RE = re.compile(r"^\| `([^`]*)` \| `([^`]*)` \| (.*) \|$")


def _schema_table_rows(md: str) -> list[tuple[str, str, str]]:
    """Parse the `| Block | Type | Description |` rows out of rendered markdown.

    Cells are returned verbatim — no pipe-unescaping, since a correctly
    rendered code-span cell never contains a backslash-pipe escape.
    """
    rows = []
    top_level = md.split("## Top-level blocks\n", 1)[1].split("\n## ", 1)[0]
    for line in top_level.splitlines():
        if not line.startswith("| `"):
            continue
        m = _SCHEMA_ROW_RE.match(line)
        assert m, f"unexpected schema row shape: {line!r}"
        rows.append(m.groups())
    return rows


def test_schema_md_every_row_has_a_description(core):
    from bibr.export.json_export import PaperExport

    rows = _schema_table_rows(core.render_schema_md())
    assert len(rows) == len(PaperExport.model_fields)
    for block, _type_cell, desc in rows:
        assert desc, f"empty Description cell for {block}"


def test_schema_md_list_field_keeps_item_type(core):
    schema_rows = _schema_table_rows(core.render_schema_md())
    rows = {block: type_cell for block, type_cell, _desc in schema_rows}
    assert rows["author"] == "list[AuthorExport]"
    assert rows["text"] == "list[TextExport]"
    # unions render short names, not fully-qualified module paths
    assert rows["extraction"] == "ExtractionExport"


def test_schema_md_type_cells_have_no_module_paths(core):
    rows = _schema_table_rows(core.render_schema_md())
    for block, type_cell, _desc in rows:
        assert "bibr." not in type_cell, (
            f"module path leaked into type cell for {block}: {type_cell}"
        )


def test_schema_md_union_type_cell_is_not_escaped(core):
    # Pipes inside a backtick code span don't need escaping for
    # Python-Markdown's `tables` extension (code-span-aware row splitter);
    # escaping them renders a literal backslash in the built HTML. No
    # schema field description contains a "|", so a bare substring search
    # for the two-char sequence "\|" anywhere in the render is equivalent
    # to checking every backticked Type cell is unescaped.
    md = core.render_schema_md()
    assert "\\|" not in md
    assert "`str | None`" in md


def test_schema_md_uses_serialized_json_names(core):
    rows = {name for name, _, _ in _schema_table_rows(core.render_schema_md())}
    assert {"schema_version", "source", "metadata", "extraction"} <= rows
    assert not {"info", "_regions", "native_source"} & rows
    text_fields = core.render_schema_md().split("### TextExport\n", 1)[1].split("###", 1)[0]
    assert "`_bbox_2d`" not in text_fields  # v12: layout features ride extraction
    regions = core.render_schema_md().split("### TextRegionExport\n", 1)[1].split("###", 1)[0]
    assert "`bbox`" in regions and "`bbox_2d`" not in regions


def test_schema_md_explains_nested_records_and_links_schema(core):
    md = core.render_schema_md()
    assert "[Download the generated JSON Schema](paper.schema.json)" in md
    assert "### AuthorExport" in md
    assert "| `author_id` | `int` | Yes | — | Primary key; 1-based position in the byline. |" in md
    assert "### TextExport" in md
    assert "| `bbox` | `list[float] | None` | Yes | `None` | Bounding box" in md
    # Keys the exporter leaves out when absent are the ones not always present.
    assert "| `settings` | `ExtractionSettingsExport | None` | No |" in md
    assert "### PageExport" in md
    assert "### FloatPartExport" in md
    assert "### ValidationIssueExport" in md


def test_settings_md_union_type_cell_is_not_escaped(core):
    # Same defect, same fix, in the settings table: AUTH_API_KEY (str | None)
    # must render its Type cell without an escaped pipe.
    md = core.render_settings_md()
    for line in md.splitlines():
        if line.startswith("| `AUTH_API_KEY`"):
            assert "\\|" not in line
            assert "`str | None`" in line
            break
    else:
        raise AssertionError("AUTH_API_KEY row not found in settings table")


def test_schema_md_lists_long_enums_in_the_description(core):
    md = core.render_schema_md()
    section = md.split("### SectionExport\n", 1)[1].split("###", 1)[0]
    row = next(line for line in section.splitlines() if line.startswith("| `section_type`"))
    assert "| `enum | None` |" in row
    assert "One of: `title`, `abstract`, `intro`" in row


def test_schema_md_lists_every_warning_code(core):
    from bibr.processing_warnings import DESCRIPTIONS, WarningCode

    md = core.render_schema_md()
    assert "[the codes are listed below](#warning-codes)" in md
    section = md.split("## Warning codes\n", 1)[1]
    for code in WarningCode:
        assert f"| `{code}` | {DESCRIPTIONS[code]} |" in section


def test_settings_md_leads_with_the_unconfigured_defaults(core):
    """The reference opens with what an unconfigured install does, then the sections
    that decide a run (pipeline mode, OCR, LLM), and keeps top-level settings last."""
    from bibr.config_introspect import iter_setting_docs

    md = core.render_settings_md()
    box, rest = md.split("\n## ", 1)
    assert '!!! info "With nothing configured"' in box
    assert "**standard mode**" in box
    defaults = {d.env_name: d.default_repr for d in iter_setting_docs()}
    # The box quotes the shipped defaults, so it cannot drift from bibr.config.
    assert defaults["PIPELINE_MODE"] == '"standard"'
    assert "`PIPELINE_MODE` defaults to `standard`" in box
    assert defaults["CROSSREF_ENRICH"] == "False"
    assert "`CROSSREF_ENRICH` is `false`" in box
    assert f"(`{defaults['OCR_BACKEND'].strip(chr(34))}`) applies in XL mode" in box

    headings = [line for line in md.splitlines() if line.startswith("## ")]
    assert headings[:4] == [
        "## Pipeline (`PIPELINE_*`)",
        "## OCR (`OCR_*`)",
        "## OCR vision (`OCR_VISION_*`)",
        "## LLM (`LLM_*`)",
    ]
    assert headings[-1] == "## Top-level"
    assert len(headings) == len(set(headings))  # every section exactly once


def _subcommand(parser, words):
    import argparse

    for word in words:
        action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
        parser = action.choices[word]
    return parser


def test_cli_cheat_sheet_commands_exist(core):
    """Every command in the cheat-sheet names a real subcommand and real flags."""
    import argparse

    from bibr.local.cli import _build_parser

    root = _build_parser()
    md = core.render_cli_md()
    sheet = md.split("## Common tasks\n", 1)[1].split("\n## ", 1)[0]
    assert "Parquet by default" in sheet
    assert "`bibr export-json corpus/ -o papers-json/`" in sheet
    assert len(core.CLI_CHEAT_SHEET) >= 10
    for task, command in core.CLI_CHEAT_SHEET:
        assert f"| {task} | `{command}` |" in sheet
        words = command.split()
        assert words[0] == "bibr"
        parser, consumed = root, 1
        while True:
            subs = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
            if not subs or consumed >= len(words) or words[consumed] not in subs[0].choices:
                break
            parser = subs[0].choices[words[consumed]]
            consumed += 1
        assert consumed > 1, f"no subcommand in {command!r}"
        known = set(parser._option_string_actions)
        for word in words[consumed:]:
            if word.startswith("-"):
                assert word in known, f"{command!r}: {word} is not an option of {parser.prog}"


def test_cli_md_groups_chew_options_under_their_argparse_groups(core):
    """bibr chew's options render once each, under the group --help shows them in."""
    import argparse

    from bibr.local.cli import _build_parser

    chew = _subcommand(_build_parser(), ["chew"])
    md = core.render_cli_md()
    section = md.split("\n## bibr chew\n", 1)[1].split("\n## ", 1)[0]
    for group in core._titled_groups(chew):
        title = group.title[:1].upper() + group.title[1:]
        assert f"### {title}\n" in section
        body = section.split(f"### {title}\n", 1)[1].split("\n### ", 1)[0]
        for action in group._group_actions:
            if action.help is argparse.SUPPRESS:
                continue
            assert f"| `{action.option_strings[0]}`" in body, (title, action.option_strings)
    for action in chew._actions:
        if action.dest == "help" or action.help is argparse.SUPPRESS:
            continue
        flag = action.option_strings[0] if action.option_strings else action.dest
        assert section.count(f"| `{flag}`") == 1, flag
    run_mode = section.split("### Run mode\n", 1)[1].split("\n### ", 1)[0]
    assert "| `--standard` |" in run_mode
    assert "| `--xl` |" in run_mode
    assert "| `--lite` |" not in run_mode
    assert "| `--fast` |" not in run_mode
    assert "| `--full` |" not in run_mode


_CHANGELOG = """# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added

- Something nobody has yet.

## [2.1.0] - 2027-01-04

bibr reads papers better. See the [limitations page](LIMITATIONS.md).

**In brief**

- **Tables.** A new model.

**When you upgrade**

- Python 3.11 needs to be 3.11.5 or later.

### Added

- `bibr models` lists the models.

### Fixed: what bibr reads

**Scans (`--ocr` and `--xl`)**

- **Bold words** that begin an entry stay as they are.

## [2.0.0] - 2026-12-25

### Fixed

- An older fix.
"""


def test_whats_new_shows_the_newest_release_alone(core):
    md = core.render_whats_new_md(_CHANGELOG)
    assert "# What is new in bibr 2.1.0" in md.splitlines()
    assert "Released on 4 January 2027." in md
    assert "A new model." in md
    assert "nobody has yet" not in md
    assert "An older fix." not in md


def test_whats_new_turns_its_parts_into_headings(core):
    """The page's table of contents is built from headings, and links lead to them."""
    lines = core.render_whats_new_md(_CHANGELOG).splitlines()
    assert "## In brief" in lines
    assert "## When you upgrade" in lines
    assert "## Added" in lines
    assert "## Fixed: what bibr reads" in lines
    assert "### Scans (`--ocr` and `--xl`)" in lines
    assert "- **Bold words** that begin an entry stay as they are." in lines


def test_whats_new_links_stay_on_the_site(core):
    md = core.render_whats_new_md(_CHANGELOG)
    assert "](limitations.md)" in md
    assert "LIMITATIONS.md" not in md
    assert "](getting-started/install.md#updating)" in md
    assert "](https://github.com/scienceverse/bibr/blob/main/CHANGELOG.md)" in md


def test_whats_new_reads_the_changelog_of_this_repository(core):
    changelog = (_CORE_PATH.parents[1] / "CHANGELOG.md").read_text(encoding="utf-8")
    md = core.render_whats_new_md(changelog)
    assert md.count("\n# What is new in bibr ") == 1
    assert "\n## [" not in md
    # A link to a file of the repository would lead nowhere on the site.
    local = re.findall(r"\]\((?!https?://|#)([^)]+)\)", md)
    assert set(local) <= {"limitations.md", "getting-started/install.md#updating"}
