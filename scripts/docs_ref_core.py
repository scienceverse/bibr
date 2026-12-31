"""Render bibr's reference docs (settings, CLI, schema) as markdown strings.

Pure functions over live code — imported by scripts/gen_docs_reference.py at
``mkdocs build`` time and by tests. Keep this module free of mkdocs imports.
"""

from __future__ import annotations

import argparse
import datetime
import inspect
import re
import typing
from types import UnionType

from pydantic import BaseModel

from bibr.config_introspect import SettingDoc, iter_setting_docs
from bibr.maturity import FeatureMaturity

_SECTION_TITLES = {
    "": "Top-level",
    "LLM_": "LLM",
    "OCR_": "OCR",
    "OCR_VISION_": "OCR vision",
    "FIG_": "Figure extraction",
    "LAYOUT_": "Layout detection",
    "CROSSREF_": "Crossref enrichment",
    "BIBR_RESOLVER_": "bibr-resolver",
    "ROR_": "ROR organization matching",
    "CACHE_": "Cache",
    "CB_": "Circuit breaker",
    "CORS_": "CORS",
    "REDIS_": "Redis",
    "ML_": "ML models",
    "VLLM_MLX_": "vLLM-MLX",
    "RAPID_MLX_": "Rapid-MLX",
    "PIPELINE_": "Pipeline",
    "AUTH_": "HTTP auth",
    "JOBS_": "Serve jobs",
    "METER_": "Metering",
    "MCP_": "MCP endpoint (serve)",
}

#: Settings sections shown first, in this order: the ones that decide what a run does.
#: The rest follow in the order bibr.config declares them, top-level settings last.
_SETTINGS_SECTIONS_FIRST = ("PIPELINE_", "OCR_", "OCR_VISION_", "LLM_")

_HEADER = (
    "<!-- GENERATED at mkdocs build time by scripts/gen_docs_reference.py — do not edit. -->\n"
)


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _readable_type(type_repr: str) -> str:
    """Cosmetically relabel type reprs that collapse to a bare typing token.

    ``config_introspect._type_repr()`` picks ``annotation.__name__`` first,
    which for old-style ``typing.Literal[...]`` / ``typing.Optional[...]``
    annotations returns just ``"Literal"`` / ``"Optional"`` — the choices are
    lost (they're still spelled out in the Description column). PEP 604
    unions (``str | None``) aren't affected; those already render in full.
    """
    if type_repr == "Literal":
        return "enum"
    if type_repr == "Optional":
        return "enum, optional"
    return type_repr


def _settings_table(docs: list[SettingDoc]) -> str:
    lines = ["| Variable | Type | Default | Description |", "|---|---|---|---|"]
    for d in docs:
        desc = _md_escape(d.description)
        if d.maturity is FeatureMaturity.EXPERIMENTAL and not desc.lower().startswith(
            ("experimental", "**[experimental]")
        ):
            desc = f"**[Experimental]** {desc}"
        if d.aliases:
            desc += f" (aliases: {', '.join(f'`{a}`' for a in d.aliases)})"
        # Type cell is a code span (backtick-wrapped): pipes inside a code
        # span don't need escaping for Python-Markdown's `tables` extension
        # (code-span-aware row splitter) and _md_escape would render a
        # visible literal backslash instead. Only the Description cell
        # (not inside backticks) needs pipe-escaping.
        type_cell = _readable_type(d.type_repr)
        lines.append(f"| `{d.env_name}` | `{type_cell}` | `{d.default_repr}` | {desc} |")
    return "\n".join(lines)


def _unconfigured_box(docs: list[SettingDoc]) -> str:
    """The "with nothing configured" admonition, with defaults read from the settings."""
    default = {
        d.env_name: {"True": "true", "False": "false"}.get(
            d.default_repr, d.default_repr.strip('"')
        )
        for d in docs
    }
    return (
        '!!! info "With nothing configured"\n'
        f"    `PIPELINE_MODE` defaults to `{default['PIPELINE_MODE']}` (**standard mode**): "
        "bibr's local models only, no LLM call and no API key. A standard run with no OCR "
        "setting reads PDFs from their text layer (the `text-layer` backend); the "
        f"`OCR_BACKEND` default (`{default['OCR_BACKEND']}`) applies in XL mode or once you "
        f"set an OCR option, and `LLM_PROVIDER` (`{default['LLM_PROVIDER']}`) only in XL mode. "
        f"Crossref enrichment is off (`CROSSREF_ENRICH` is `{default['CROSSREF_ENRICH']}`). "
        "`bibr setup` lets you keep standard mode or configure XL mode (OCR + LLM), and "
        "`--xl` / `--standard` choose the mode for one run.\n"
    )


def _settings_section_order(sections: list[str]) -> list[str]:
    """Run-deciding sections first, then the rest in declaration order, top-level last."""
    first = [s for s in _SETTINGS_SECTIONS_FIRST if s in sections]
    rest = [s for s in sections if s and s not in first]
    return first + rest + [s for s in sections if not s]


def render_settings_md() -> str:
    docs = iter_setting_docs(include_internal=False)
    by_section: dict[str, list[SettingDoc]] = {}
    for d in docs:
        by_section.setdefault(d.section, []).append(d)
    parts = [
        _HEADER,
        "# Settings reference\n",
        _unconfigured_box(docs),
        "Configuration loads `~/.bibr/.env`, then the working directory's `.env`; "
        "environment variables override both. `BIBR_ENV_FILE` replaces this file "
        "chain (use `:` between paths on Unix, `;` on Windows, or an empty value "
        "to disable dotenv loading). Per-run options can override these defaults. "
        "Sections are namespaced by prefix; there is no global `BIBR_` prefix. "
        "The tables below show shipped defaults, not the build machine's settings, "
        "and omit internal or unimplemented research flags. "
        "Use `bibr config show --sources` to see the live "
        "values and where each one comes from, and `bibr config path` to locate "
        "your `.env` file. See the [configuration guide](../guides/configuration.md) "
        "for presets and examples.\n",
    ]
    for section in _settings_section_order(list(by_section)):
        title = _SECTION_TITLES.get(section, section.rstrip("_") or "Other")
        suffix = f" (`{section}*`)" if section else ""
        parts.append(f"## {title}{suffix}\n")
        parts.append(_settings_table(by_section[section]) + "\n")
    return "\n".join(parts)


def _expand_help(action: argparse.Action) -> str:
    help_text = action.help or ""
    try:
        return help_text % {"default": action.default, "prog": ""}
    except (KeyError, TypeError, ValueError):
        return help_text


def _cli_help_md(text: str) -> str:
    """Keep placeholders and globs literal, including the rest of each path.

    Markdown otherwise reads ``<table>`` as HTML and paired wildcards as
    emphasis. Leave a sentence-ending period outside the code span.
    """
    return re.sub(r"[\w./-]*(?:<\w+>|\*)[\w./<>*-]*(?<!\.)", r"`\g<0>`", text)


def _documented(actions: list[argparse.Action]) -> list[argparse.Action]:
    return [
        a
        for a in actions
        if not isinstance(a, argparse._SubParsersAction)  # noqa: SLF001
        and a.dest != "help"
        and a.help is not argparse.SUPPRESS
    ]


def _actions_table(actions: list[argparse.Action]) -> str | None:
    """Render a flag table for *actions*, or ``None`` when none is worth a row."""
    rows = _documented(actions)
    if not rows:
        return None
    lines = ["| Flag | Default | Description |", "|---|---|---|"]
    for action in rows:
        flags = ", ".join(f"`{s}`" for s in action.option_strings) or f"`{action.dest}`"
        default = "" if action.default in (None, argparse.SUPPRESS) else f"`{action.default!r}`"
        description = _md_escape(_cli_help_md(_expand_help(action)))
        lines.append(f"| {flags} | {default} | {description} |")
    return "\n".join(lines)


def _options_table(parser: argparse.ArgumentParser) -> str | None:
    """Render the flag table, or ``None`` if the parser has nothing to document.

    A parser whose only actions are ``-h/--help`` and/or subparser routing
    (e.g. ``bibr setup``, ``bibr doctor``) has no rows to show — an
    empty header-only table reads as a rendering bug, not "no options".
    """
    return _actions_table(parser._actions)  # noqa: SLF001 — argparse has no public tree API


def _titled_groups(parser: argparse.ArgumentParser) -> list[argparse._ArgumentGroup]:
    """The argument groups a command defines itself (``bibr chew``'s "run mode", ...).

    argparse's own two groups (positional arguments and options) are left out.
    """
    defaults = {id(parser._positionals), id(parser._optionals)}  # noqa: SLF001
    return [
        g
        for g in parser._action_groups  # noqa: SLF001
        if id(g) not in defaults and _documented(g._group_actions)  # noqa: SLF001
    ]


def _grouped_options(parser: argparse.ArgumentParser) -> list[str] | None:
    """The options of a command with titled groups, one table per group.

    The ungrouped arguments come first in one untitled table, then each group under a
    heading with its description. ``None`` when the command defines no groups.
    """
    groups = _titled_groups(parser)
    if not groups:
        return None
    grouped = {id(a) for g in groups for a in g._group_actions}  # noqa: SLF001
    parts = []
    ungrouped = _actions_table([a for a in parser._actions if id(a) not in grouped])  # noqa: SLF001
    if ungrouped is not None:
        parts.append(ungrouped + "\n")
    for group in groups:
        title = group.title or ""
        parts.append(f"### {title[:1].upper()}{title[1:]}\n")
        if group.description:
            parts.append(_cli_help_md(" ".join(group.description.split())) + "\n")
        table = _actions_table(group._group_actions)  # noqa: SLF001
        if table is not None:
            parts.append(table + "\n")
    return parts


#: Task → command rows at the top of the CLI reference. Every flag is checked
#: against the parser by tests/test_docs_ref_core.py.
CLI_CHEAT_SHEET: tuple[tuple[str, str], ...] = (
    ("Extract one paper to a JSON file", "bibr chew paper.pdf -o paper.json"),
    ("Extract one paper to a compressed `.bibr` archive", "bibr chew paper.pdf -o paper.bibr"),
    ("Try the sample paper that ships with bibr", "bibr chew --sample -o sample.json"),
    ("Summarize a result and its warnings", "bibr inspect paper.json"),
    ("Every paper in a folder", "bibr chew papers/ -o results/"),
    ("Only some pages", "bibr chew paper.pdf --pages 1-3"),
    ("Use XL mode (OCR + configured LLM)", "bibr chew paper.pdf --xl"),
    ("Force standard mode, even if XL is configured", "bibr chew paper.pdf --standard"),
    ("See the plan and what would download, process nothing", "bibr chew paper.pdf --dry-run"),
    ("Skip the reference list", "bibr chew paper.pdf --refs off"),
    ("Look references up in Crossref", "bibr chew paper.pdf --crossref"),
    (
        "Read a scanned PDF with a cloud vision model "
        "([what it needs](../getting-started/troubleshooting.md#a-scanned-pdf-stops-with-no-usable-text-layer))",
        "bibr chew scan.pdf --ocr anthropic",
    ),
    ("Show bibr's log while it runs", "bibr chew paper.pdf -o paper.json -v"),
    (
        "Reference lists to BibTeX (.ris: RIS, .json: CSL-JSON)",
        "bibr references results/ -o refs.bib",
    ),
    ("Results to Parquet tables", "bibr tables results/ --out tables/"),
    ("Pack exports into one compressed `.bibr` archive", "bibr pack results/ -o corpus.bibr"),
    ("Run a resumable batch (partitioned Parquet by default)", "bibr batch papers/ --out corpus/"),
    ("Export the latest JSON for each paper", "bibr export-json corpus/ -o papers-json/"),
    ("Check this machine and your configuration", "bibr doctor"),
    ("Add an LLM or OCR", "bibr setup"),
    ("Where each setting comes from", "bibr config show --sources"),
    ("A commented-out `.env` to start from", "bibr config example"),
)


def _cheat_sheet_md() -> str:
    lines = ["## Common tasks\n", "| Task | Command |", "|---|---|"]
    lines += [f"| {task} | `{command}` |" for task, command in CLI_CHEAT_SHEET]
    return "\n".join(lines) + "\n"


def _walk_commands(
    parser: argparse.ArgumentParser, prog: str, description: str = ""
) -> list[tuple[str, argparse.ArgumentParser, str]]:
    """Flatten the parser/subparser tree, resolving a description per command.

    Some subcommands (``bibr setup``, ``serve``, ``demo``, ``doctor``,
    ``preset list``, ``preset deactivate``, ...) are built with only
    ``help=`` and no ``description=`` (see ``bibr/local/cli.py``), so
    ``parser.description`` is ``None`` for them. argparse still records that
    ``help=`` text on the parent's ``_SubParsersAction._choices_actions``
    (each pseudo-action's ``.dest`` is the subcommand name, ``.help`` is the
    text) — use it as a description fallback so every command gets prose.
    """
    desc = parser.description or description
    out = [(prog, parser, desc)]
    for action in parser._actions:  # noqa: SLF001
        if isinstance(action, argparse._SubParsersAction):
            help_by_name = {a.dest: (a.help or "") for a in action._choices_actions}  # noqa: SLF001
            for name, sub in action.choices.items():
                out.extend(_walk_commands(sub, f"{prog} {name}", help_by_name.get(name, "")))
    return out


def render_cli_md() -> str:
    from bibr.demo.server import build_parser as demo_parser
    from bibr.local.cli import _build_parser

    delegated_help = {
        "bibr setup": (
            "The wizard handles its own options. Use `bibr setup --advanced` for "
            "the detailed provider/backend picker and `bibr setup --help` for "
            "its full help. See [Quickstart](../getting-started/quickstart.md).\n"
        ),
        "bibr serve": (
            "The server handles `--host` and `--port` in its own parser. "
            "Run `bibr serve --help` for their defaults. See "
            "[Deployment](../guides/deployment.md) for binding, authentication, "
            "and environment settings.\n"
        ),
    }
    parts = [
        _HEADER,
        "# CLI reference\n",
        "In a uv project (the Quickstart install or a source checkout), run these as "
        "`uv run bibr …`. "
        "Tables are generated from the CLI parser; a blank default usually means "
        "the command resolves a value from configuration or hardware at runtime. "
        "Use `bibr chew paper.pdf --dry-run` to preview the resolved processing plan.\n",
        _cheat_sheet_md(),
    ]
    for prog, sub, desc in _walk_commands(_build_parser(), "bibr")[1:]:  # skip the root parser
        if prog == "bibr demo":
            sub = demo_parser()
            desc = sub.description or desc
        parts.append(f"## {prog}\n")
        if desc:
            parts.append(_cli_help_md(desc) + "\n")
        grouped = _grouped_options(sub)
        if grouped is not None:
            parts.extend(grouped)
        elif (table := _options_table(sub)) is not None:
            parts.append(table + "\n")
        if prog in delegated_help:
            parts.append(delegated_help[prog])
    return "\n".join(parts)


def _annotation_repr(annotation: object) -> str:
    """Render a field annotation as short, readable type syntax.

    A bare ``getattr(annotation, "__name__", None)`` collapses every
    parameterized generic to its origin name (``list[TextExport]`` ->
    ``"list"``) and falls back to ``str(annotation)`` for unions, which
    prints fully-qualified module paths (``bibr.export.models.
    ExtractionExport | None``). This recurses through ``get_origin``/
    ``get_args`` instead, preserving generic structure and stripping
    module paths from every leaf.
    """
    if annotation is type(None):
        return "None"
    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        # Constraints (1-based ids, 4-item boxes) show in the JSON Schema;
        # the table names the type.
        return _annotation_repr(typing.get_args(annotation)[0])
    if origin is None:
        name = getattr(annotation, "__name__", None)
        return name if name else str(annotation).replace("typing.", "")
    args = typing.get_args(annotation)
    if origin is typing.Literal:
        return f"Literal[{', '.join(repr(a) for a in args)}]"
    if origin in (typing.Union, UnionType):
        return " | ".join(_annotation_repr(a) for a in args)
    origin_name = getattr(origin, "__name__", str(origin))
    return f"{origin_name}[{', '.join(_annotation_repr(a) for a in args)}]"


def _nested_export_models(model: type[BaseModel]) -> list[type[BaseModel]]:
    """Walk reachable model fields in declaration order, once per model."""
    seen = {model}
    models: list[type[BaseModel]] = []

    def visit(annotation: object) -> None:
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            if annotation in seen:
                return
            # A parent model can validate nested forward references without
            # rebuilding the nested class's public model_fields annotations.
            annotation.model_rebuild()
            seen.add(annotation)
            models.append(annotation)
            for field in annotation.model_fields.values():
                visit(field.annotation)
        else:
            for arg in typing.get_args(annotation):
                visit(arg)

    for field in model.model_fields.values():
        visit(field.annotation)
    return models


def render_schema_md() -> str:
    from bibr.export.models import _SCHEMA_VERSION, PaperExport
    from bibr.processing_warnings import DESCRIPTIONS

    nested_models = _nested_export_models(PaperExport)
    parts = [
        _HEADER,
        f"# JSON schema (v{_SCHEMA_VERSION})\n",
        "Top-level blocks of the export produced by `bibr chew` / `POST /papers/extract`. "
        "The Pydantic model `bibr.export.models.PaperExport` is the single source "
        "of truth for output structure. Schema validation does not establish "
        "factual accuracy.\n",
        "[Download the generated JSON Schema](paper.schema.json). This uses the "
        "same schema builder as the checked-in export artifact, including its "
        "required-root-field contract.\n",
        "## Top-level blocks\n",
        "| Block | Type | Description |",
        "|---|---|---|",
    ]
    for name, finfo in PaperExport.model_fields.items():
        # Type cell is a code span (backtick-wrapped): a union's " | " does
        # NOT need escaping there — Python-Markdown's `tables` extension is
        # code-span-aware when splitting row cells, and escaping instead
        # renders a visible literal backslash in the built HTML (backslash
        # escapes aren't processed inside code spans). Only the Description
        # cell (not inside backticks) needs pipe-escaping.
        ann = _annotation_repr(finfo.annotation)
        desc = _md_escape(finfo.description or "")
        json_name = finfo.serialization_alias or finfo.alias or name
        parts.append(f"| `{json_name}` | `{ann}` | {desc} |")
    parts.extend(
        [
            "\n## Reading an export\n",
            "`extraction` holds everything about how the output was produced. "
            "Everything else is the paper: `paper_id`, `schema_version` and `source` "
            "identify it and its input file, `metadata` and the record tables hold "
            "what it says, and `metadata_match` and `bib_match` hold what external "
            "registries returned. Content rows carry no processing fields: classifier "
            "scores, citation-detector tiers, consolidation receipts, figure/table "
            "piece locations, layout features and the validation result live under "
            "`extraction`, keyed by the rows' IDs.\n",
            "The root `schema_version` identifies the output schema. "
            "`extraction.producer` identifies the software that wrote it. "
            "Use IDs within each paper to join records. For example, "
            "`stat.text_id` points to the sentence reporting the comparison. "
            "`xref.target_id` points to the table selected by `xref_type`, "
            "including `equation` for a mathematical expression. In corpus "
            "tables also join on `paper_id`. Do not treat IDs as array "
            "positions.\n",
            "`bib` holds the parsed printed references. `bib_match` and "
            "`metadata_match` hold external enrichment separately. Explicit "
            "consolidation (`fill` or `replace`) can update reference fields and lists "
            "the fields it took in `extraction.diagnostics.consolidation`. "
            "[See enrichment and consolidation](../guides/configuration.md).\n",
            "Optional parts of `extraction` may be absent rather than null. "
            "`extraction.regions` "
            "requires `include_regions=True` / `--regions`; "
            "`extraction.text_regions` requires `include_region_meta=True` / "
            "`--region-meta`. The `validation` gate is enabled by default "
            "and can be disabled independently of the typed export builder. "
            "Inspect `extraction.warnings` (each a stable `code` and a `message`; "
            "[the codes are listed below](#warning-codes)) and `extraction.validation` "
            "when reviewing results. "
            "The presence of the root `schema_version` key distinguishes v11 and "
            "later from legacy exports. For compatibility, see "
            "[the export overview](../guides/architecture.md).\n",
            "## Nested record fields\n",
            "These tables describe the models referenced above. *Always present* "
            "is what the published schema's `required` states: the key is in every "
            "export, though its value may be `null`. A key marked No is left out "
            "when its stage did not run or its value is absent. The default is the "
            "model constructor's.\n",
        ]
    )
    for model in nested_models:
        parts.append(f"### {model.__name__}\n")
        doc = inspect.cleandoc(model.__doc__ or "").split("\n\n", 1)[0].replace("\n", " ")
        if doc:
            parts.append(f"{doc}\n")
        parts.extend(
            [
                "| Field | Type | Always present | Default | Description |",
                "|---|---|---|---|---|",
            ]
        )
        for name, field in model.model_fields.items():
            json_name = field.serialization_alias or field.alias or name
            ann, choices = _field_type_and_choices(field.annotation)
            omitted = getattr(model, "OMITTED_WHEN_ABSENT", ())
            required = "No" if name in omitted else "Yes"
            if field.is_required():
                default = "—"
            elif field.default_factory is not None:
                default = "(computed)"
            else:
                default = f"`{field.default!r}`"
            desc = _md_escape(" ".join(filter(None, [field.description or "", choices])))
            parts.append(f"| `{json_name}` | `{ann}` | {required} | {default} | {desc} |")
        parts.append("")
    parts.extend(
        [
            "## Warning codes\n",
            "The codes bibr writes to `extraction.warnings[].code`. The schema pins "
            "their form (UPPER_SNAKE), not this list: another producer of the format "
            "may add codes of its own, and a later bibr may add more.\n",
            "| Code | Meaning |",
            "|---|---|",
            *(f"| `{code}` | {_md_escape(meaning)} |" for code, meaning in DESCRIPTIONS.items()),
            "",
        ]
    )
    return "\n".join(parts) + "\n"


# A closed vocabulary longer than this renders as ``enum`` in the Type cell,
# with its values listed in the Description cell instead.
_MAX_INLINE_LITERAL = 3


def _field_type_and_choices(annotation: object) -> tuple[str, str]:
    """Type-cell text for *annotation*, plus a "One of: ..." note for a long enum."""
    literals = [
        arg
        for arg in (typing.get_args(annotation) or (annotation,))
        if typing.get_origin(arg) is typing.Literal
    ]
    if not literals or len(typing.get_args(literals[0])) <= _MAX_INLINE_LITERAL:
        return _annotation_repr(annotation), ""
    values = typing.get_args(literals[0])
    nullable = type(None) in typing.get_args(annotation)
    choices = "One of: " + ", ".join(f"`{v}`" for v in values) + "."
    return ("enum | None" if nullable else "enum"), choices


_RELEASE_RE = re.compile(r"^## \[(\d[^\]]*)\] - (\d{4}-\d{2}-\d{2})$", re.MULTILINE)
_CHANGELOG_URL = "https://github.com/scienceverse/bibr/blob/main/CHANGELOG.md"


def render_whats_new_md(changelog: str) -> str:
    """The newest released section of ``CHANGELOG.md`` as a page of the site."""
    release = _RELEASE_RE.search(changelog)
    if release is None:
        raise ValueError("CHANGELOG.md has no released version.")
    version, date = release.group(1), datetime.date.fromisoformat(release.group(2))
    body = changelog[release.end() :]
    end = re.search(r"^## \[", body, re.MULTILINE)
    lines = (body[: end.start()] if end else body).strip().splitlines()

    # A bold line of its own is a heading in the changelog, one level below the last one.
    page: list[str] = []
    level = "##"
    for line in lines:
        if line.startswith("### "):
            page.append(line[1:])
            level = "###"
        elif match := re.fullmatch(r"\*\*(.+)\*\*", line):
            page.append(f"{level} {match.group(1)}")
        else:
            page.append(line)

    return "\n".join(
        [
            _HEADER.rstrip("\n"),
            f"# What is new in bibr {version}",
            "",
            f"Released on {date.day} {date:%B %Y}. "
            "[How to update](getting-started/install.md#updating) · "
            f"[All versions]({_CHANGELOG_URL})",
            "",
            *page,
            "",
        ]
    ).replace("](LIMITATIONS.md)", "](limitations.md)")
