"""``bibr config`` subcommand suite: show / path / set / unset / example.

Config-safety centerpiece for the CLI: lets a user see what bibr will
actually read, where each value comes from, and edit ``.env`` without
hand-rolling ``sed``. Redaction is non-negotiable — every render path funnels
through :func:`format_value`, which masks secret fields, and there is no flag
anywhere in this module to bypass that.

Secrecy is decided by ``SettingDoc.is_secret`` alone (the end-anchored
``(_KEY|_TOKEN|_PASSWORD|_SECRET)$`` regex in ``bibr/config_introspect.py``)
— the single source of truth, so ``LLM_MAX_TOKENS`` (plural, no match) is
never redacted while ``LLM_API_KEY`` always is.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import os
import re
import shutil
import sys
import textwrap
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

from dotenv import set_key, unset_key

from bibr.config_introspect import SettingDoc, iter_setting_docs
from bibr.env_utils import read_dotenv
from bibr.local.cli import ui
from bibr.utils.redact import redact_url_secrets

# The settings a new user is most likely to touch: the run mode, an LLM
# provider and its key (XL mode), an OCR backend (scanned PDFs), and a
# Crossref contact email (the "polite pool" rate limit for reference
# enrichment). bibr runs with none of them set, so the template writes every
# one commented out: saving it as .env unchanged changes nothing.
_MINIMAL_EXAMPLE_KEYS: tuple[str, ...] = (
    "PIPELINE_MODE",
    "LLM_PROVIDER",
    "GOOGLE_API_KEY",
    "ANTHROPIC_API_KEY",
    "LLM_API_KEY",
    "OCR_BACKEND",
    "CROSSREF_API_EMAIL",
)

_EXAMPLE_COMMENT_WIDTH = 88
_SETTING_ASSIGNMENT = re.compile(r"[A-Z][A-Z0-9_]*=")


class Provenance(NamedTuple):
    """Where a setting's current value comes from, and what it is."""

    value: str | None
    tier: str  # "env" | "dotenv" | "default"
    path: str | None  # populated only for tier == "dotenv"


def _env_chain() -> tuple[Path, ...]:
    """The runtime's configured dotenv files, in highest-first precedence."""
    from bibr.config import _default_env_files

    return tuple(path.absolute() for path in reversed(_default_env_files()))


def _dotenv_disabled_by() -> str:
    from bibr.config import ENV_FILE_OVERRIDE_VAR, dotenv_disabled_by

    return dotenv_disabled_by() or ENV_FILE_OVERRIDE_VAR


def resolve_provenance(doc: SettingDoc) -> Provenance:
    """Resolve where *doc*'s current value comes from.

    Process env beats the configured dotenv chain. Files merge key-by-key
    before aliases resolve, matching pydantic-settings. Keys are case-insensitive.
    """
    names = tuple(name.lower() for name in (doc.env_name, *doc.aliases))
    environment = {name.lower(): value for name, value in os.environ.items()}
    for name in names:
        if name in environment:
            return Provenance(environment[name], "env", None)
    merged: dict[str, tuple[str | None, Path]] = {}
    for path in reversed(_env_chain()):
        if not path.exists():
            continue
        merged.update((name.lower(), (value, path)) for name, value in read_dotenv(path).items())
    for name in names:
        if name in merged:
            value, path = merged[name]
            if value is not None:
                return Provenance(value, "dotenv", str(path))
    return Provenance(None, "default", None)


def format_value(doc: SettingDoc, value: str) -> str:
    """Render *value* for display, redacting it if *doc* is a secret field.

    The mask shape (first 4 / last 4 characters, full mask at <= 8 chars) is
    adapted from ``bibr.presets.redact_value`` for this CLI-display context
    rather than reused verbatim: that helper's own secret check is a broad
    substring match that disagrees with the end-anchored rule here (it would
    also flag ``LLM_MAX_TOKENS``). There is no flag anywhere to skip this.
    """
    if not value:
        return value
    if not doc.is_secret:
        # REDIS_URL and friends may carry a password in their user-info.
        return redact_url_secrets(value) if doc.env_name.endswith("_URL") else value
    if len(value) <= 8:
        return "***"
    return f"{value[:4]}…{value[-4:]}"


def suggest_key(key: str, valid_names: Iterable[str]) -> str | None:
    """Closest known setting name to *key*, or ``None`` if nothing is close."""
    matches = difflib.get_close_matches(key, list(valid_names), n=1)
    return matches[0] if matches else None


def _known_names(docs: list[SettingDoc]) -> dict[str, SettingDoc]:
    lookup: dict[str, SettingDoc] = {}
    for doc in docs:
        lookup[doc.env_name] = doc
        for alias in doc.aliases:
            lookup[alias] = doc
    return lookup


def _default_display(doc: SettingDoc) -> str:
    """Render *doc*'s default as a bare, paste-ready ``.env`` value.

    Secret fields always default to ``None`` (never a real placeholder) —
    rendered as an empty string, same as any other unset default. Booleans
    are lowercased to match ``.env`` convention; computed (factory) defaults
    have no static value worth printing. List defaults render as the
    comma-separated form the fields accept (never the Python ``repr``:
    ``CORS_ALLOW_METHODS=['*']`` would load as the literal string
    ``"['*']"`` and break CORS preflight).
    """
    raw = doc.default_repr
    if raw in ("None", "(computed)"):
        return ""
    if raw.startswith("[") and raw.endswith("]"):
        try:
            items = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            items = None
        if isinstance(items, list):
            return ",".join(str(item) for item in items)
    if len(raw) >= 2 and raw.startswith('"') and raw.endswith('"'):
        return raw[1:-1]
    if raw == "True":
        return "true"
    if raw == "False":
        return "false"
    return raw


def _repair_overrides(baseline: set[str], doc: SettingDoc) -> dict[str, str]:
    """Default ``.env`` spellings for the known settings behind *baseline*.

    Maps each baseline problem line back to its setting (case-insensitively,
    through aliases) and renders that setting's default via
    :func:`_default_display` — every such line loads by construction. Unknown
    names (the model-level ``OCR_OCROPTIONS`` mis-name) are skipped: they
    cannot be neutralized this way. The setting being set is never repaired —
    the candidate is merged last and wins.
    """
    by_spelling: dict[str, SettingDoc] = {}
    for other in iter_setting_docs():
        by_spelling.setdefault(other.env_name.upper(), other)
        for alias in other.aliases:
            by_spelling.setdefault(alias.upper(), other)
    repairs: dict[str, str] = {}
    for problem in sorted(baseline):
        match = re.match(r"(?:Invalid value for )?([A-Za-z0-9_]+(?: / [A-Za-z0-9_]+)*)", problem)
        if not match:
            continue
        for name in match.group(1).split(" / "):
            target = by_spelling.get(name.strip().upper())
            if target is None or target.env_name == doc.env_name:
                continue
            repairs.setdefault(target.env_name, _default_display(target))
    return repairs


def _validate_value_clean(doc: SettingDoc, raw: str):
    """Build the candidate with every known env var removed and dotenv off.

    Historical fallback for reading back the coerced value when unrelated
    settings are broken. It drops ``.env`` context, so a context-dependent
    candidate fails here — the caller then keeps the raw string.
    """
    from bibr.config import DOTENV_DISABLE_VAR, validate_env_overrides

    known = {d.env_name for d in iter_setting_docs()}
    known |= {a for d in iter_setting_docs() for a in d.aliases}
    saved = {key: os.environ.pop(key) for key in list(known) if key in os.environ}
    had_disable = os.environ.get(DOTENV_DISABLE_VAR)
    os.environ[DOTENV_DISABLE_VAR] = "1"
    try:
        return validate_env_overrides({doc.env_name: raw})
    finally:
        os.environ.update(saved)
        if had_disable is None:
            os.environ.pop(DOTENV_DISABLE_VAR, None)
        else:
            os.environ[DOTENV_DISABLE_VAR] = had_disable


def validate_value(doc: SettingDoc, raw: str):
    """Validate *raw* (a plain string) against *doc*'s real settings model.

    Returns the coerced Python value on success. Raises ``ValueError`` with a
    message naming the setting on failure — for ``Literal`` fields this lists
    the allowed choices. The candidate is overlaid on the current environment
    and a fresh ``GlobalSettings`` built (see
    :func:`bibr.config.validate_env_overrides`), so field metadata
    (``NoDecode``, ``gt``/``ge``/``le``, ``pattern``), ``mode="before"``
    validators (CSV splitting, case normalization) and cross-field rules all
    run exactly as they do at load time. Only the error message from the
    translated ``ConfigurationError`` is used (never ``str(exc)`` on the raw
    pydantic error, which embeds the input value) so an invalid value for a
    secret field can never leak through the error text.

    Ownership is decided by difference, not by name: the candidate fails
    only when it adds a problem beyond what the environment already reports
    (see :func:`bibr.config.baseline_problems`). A value that is valid only
    together with ``.env`` context (a private ``OCR_BACKEND`` with its
    ``OCR_PROFILE`` in ``.env``) is therefore accepted even while an
    unrelated key is broken — instead of rebuilding in a stripped
    environment that drops the context, only the unrelated broken keys are
    neutralized to their defaults to read back the coerced value.
    """
    from bibr.config import baseline_problems, validate_env_overrides
    from bibr.exceptions import ConfigurationError

    try:
        fresh = validate_env_overrides({doc.env_name: raw})
    except ConfigurationError as exc:
        problems = list(getattr(exc, "problems", None) or [str(exc)])
        baseline = baseline_problems()
        new = [p for p in problems if p not in baseline]
        if new:
            raise ValueError("; ".join(new)) from exc
        # The candidate adds no new problems — only unrelated settings are
        # invalid. Neutralize just those keys (keeping the .env context a
        # context-dependent candidate needs) to read back its coerced value.
        repairs = _repair_overrides(baseline, doc)
        try:
            fresh = validate_env_overrides({**repairs, doc.env_name: raw})
        except ConfigurationError:
            try:
                fresh = _validate_value_clean(doc, raw)
            except ConfigurationError:
                # Valid in context but no clean build can spell its coerced
                # value (context-dependent and the baseline itself resists
                # repair): hand back the raw string — `config set` writes it
                # verbatim, and load-time parsing coerces it, as before.
                return raw
    section_attr, field_name = _locate_doc_field(doc)
    if section_attr is not None:
        return getattr(getattr(fresh, section_attr), field_name)
    return getattr(fresh, field_name)


def _locate_doc_field(doc: SettingDoc) -> tuple[str | None, str]:
    """Map *doc* to ``(section_attr, field_name)`` on ``GlobalSettings``."""
    from bibr.config import GlobalSettings

    for attr, finfo in GlobalSettings.model_fields.items():
        ann = finfo.annotation
        if isinstance(ann, type):
            prefix = getattr(ann, "model_config", {}).get("env_prefix", "") or ""
            if prefix and prefix == doc.section:
                return attr, doc.field_name
    return None, doc.field_name


def _comment_lines(text: str) -> list[str]:
    """*text* as ``#`` comment lines, wrapped so no line needs a terminal to fold it.

    Every line starts with ``#``: a description that wrapped (or carried a
    newline) without one left bare prose in the file, which python-dotenv
    reports as a parse error on every later command.
    """
    lines: list[str] = []
    for paragraph in text.splitlines():
        wrapped = textwrap.wrap(
            paragraph,
            width=_EXAMPLE_COMMENT_WIDTH - 2,
            break_long_words=False,
            break_on_hyphens=False,
        )
        # A continuation that begins ``NAME=value`` would read as a setting line
        # (``# NAME=value``); carry the previous line's last word down to it.
        for index in range(1, len(wrapped)):
            if _SETTING_ASSIGNMENT.match(wrapped[index]) and " " in wrapped[index - 1]:
                head, _, last = wrapped[index - 1].rpartition(" ")
                wrapped[index - 1] = head
                wrapped[index] = f"{last} {wrapped[index]}"
        lines.extend(f"# {line}" for line in wrapped or [""])
    return [line.rstrip() for line in lines]


def render_env_example(full: bool = False, *, include_internal: bool = False) -> str:
    """Render a ``.env`` template that is safe to save unchanged.

    ``full=False`` (default): the settings a new user is most likely to touch
    (see ``_MINIMAL_EXAMPLE_KEYS``), with descriptions. ``full=True``: every
    public setting, grouped by section (pass ``include_internal=True`` to also
    include internal/unimplemented research knobs). Either way each setting is
    commented out as ``# ENV_NAME=<default>`` with its description above, so
    the file changes nothing until a line is uncommented — secret fields always
    default to ``None`` and render bare (``# LLM_API_KEY=``), never a fake
    placeholder value.
    """
    docs = iter_setting_docs(include_internal=include_internal)
    if not full:
        by_name = {d.env_name: d for d in iter_setting_docs(include_internal=True)}
        lines = [
            "# bibr .env — the settings most people touch.",
            "# Everything is commented out: with nothing set, bibr runs in standard mode",
            "# (local models only, no LLM and no API key). Uncomment what you need,",
            "# or let `bibr setup` write this file for you.",
            "# `bibr config example --full` lists every public setting",
            "# (add `--include-internal` to include internal knobs).",
            "",
        ]
        for name in _MINIMAL_EXAMPLE_KEYS:
            doc = by_name.get(name)
            if doc is None:
                continue
            lines.extend(_comment_lines(doc.description or ""))
            lines.append(f"# {name}={_default_display(doc)}")
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    by_section: dict[str, list[SettingDoc]] = {}
    for doc in docs:
        by_section.setdefault(doc.section, []).append(doc)
    ordered = [s for s in by_section if s] + [s for s in by_section if not s]
    lines = [
        "# bibr .env — every public setting, commented out with its default.",
        "# Uncomment and edit the ones you need; unknown keys are ignored.",
        "",
    ]
    for section in ordered:
        title = section.rstrip("_") or "Top-level"
        lines.append(f"# ==== {title} ====")
        lines.append("")
        for doc in by_section[section]:
            lines.extend(_comment_lines(doc.description or ""))
            default = _default_display(doc)
            if default == "" and doc.default_repr == "None":
                # Spell the null explicitly: uncommenting ``KEY=`` would also
                # fall back to the default, but ``null`` documents how to set
                # a nullable field back to None from the environment.
                default = "null"
            lines.append(f"# {doc.env_name}={default}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _make_console():
    """A rich Console wide enough not to silently ellipsis-truncate values.

    Absolute ``.env`` paths and long (though still-redacted) values are
    exactly the content this command prints. Rich's default table-cell
    overflow is ``ellipsis``, which under a non-tty stdout (piped output,
    ``capsys`` in tests — both report a conservative 80-column fallback)
    would cut a value off with no visual indication. Real terminals keep
    their real width via ``shutil.get_terminal_size``; only the non-tty
    fallback is widened.
    """
    from rich.console import Console

    width = shutil.get_terminal_size(fallback=(200, 24)).columns
    return Console(width=max(width, 200))


def _format_source(prov: Provenance) -> str:
    if prov.tier == "env":
        return "env"
    if prov.tier == "dotenv":
        return f".env ({prov.path})"
    return "default"


def _cmd_show(args: argparse.Namespace, console) -> int:
    from rich.markup import escape

    show_sources = getattr(args, "sources", False)
    show_all = getattr(args, "all", False)

    rows: list[tuple[SettingDoc, str, Provenance]] = []
    for doc in iter_setting_docs():
        prov = resolve_provenance(doc)
        if not show_all and prov.tier == "default":
            continue
        value = _default_display(doc) if prov.value is None else format_value(doc, prov.value)
        rows.append((doc, value, prov))

    if not rows:
        console.print(
            "[dim]No non-default settings found. Run "
            "`bibr config show --all` to see every setting.[/dim]"
        )
        return 0

    rows.sort(key=lambda r: r[0].env_name)
    table = ui.minimal_table("Key", "Value", *(["Default", "Source"] if show_sources else []))
    for doc, value, prov in rows:
        cells = [doc.env_name, escape(value)]
        if show_sources:
            default = _default_display(doc)
            same = value.casefold() == default.casefold()
            cells.append("[dim]same[/dim]" if same else escape(default or "none"))
            cells.append(escape(_format_source(prov)))
        table.add_row(*cells)
    console.print(table)
    if show_all:
        console.print(
            "[dim]Most of these take effect only with --xl, --llm, --ocr or --crossref. "
            "bibr chew paper.pdf --dry-run shows what a run would use.[/dim]"
        )
    if any(doc.is_secret for doc, _, _ in rows):
        console.print("[dim]Secret values are always redacted.[/dim]")
    return 0


def _cmd_path(console) -> int:
    from rich.markup import escape

    paths = _env_chain()
    if not paths:
        console.print(f"[dim]Dotenv loading is disabled by {_dotenv_disabled_by()}.[/dim]")
        return 0
    any_exists = False
    for path in paths:
        exists = path.exists()
        any_exists = any_exists or exists
        marker = "[green]exists[/green]" if exists else "[dim]missing[/dim]"
        console.print(f"  {escape(str(path))} [dim]—[/dim] {marker}")
    if not any_exists:
        console.print(
            f"[dim]none found — `bibr config set` will create {escape(str(paths[0]))}[/dim]"
        )
    return 0


def _home_env_file() -> Path:
    """The user-wide settings file, which bibr reads from every folder."""
    return Path.home() / ".bibr" / ".env"


def _scope_line(target: Path) -> str:
    """Where a setting written to *target* applies, as markup."""
    from rich.markup import escape

    from bibr.config import ENV_FILE_OVERRIDE_VAR

    if ENV_FILE_OVERRIDE_VAR in os.environ:
        return f"bibr reads it while {ENV_FILE_OVERRIDE_VAR} names it."
    if target == _home_env_file():
        return "It applies wherever you run bibr."
    return (
        f"It applies when you run bibr from {escape(str(target.parent))}. For every folder: "
        "[cyan]bibr config set --global KEY VALUE[/cyan]"
    )


def _print_what_wins(console, doc: SettingDoc, target: Path) -> None:
    """Say so when the environment or a file read later has a value of its own for *doc*."""
    from rich.markup import escape

    found = resolve_provenance(doc)
    if found.tier == "env":
        ui.warn(
            console,
            f"{escape(doc.env_name)} is also set in your environment, and that value wins.",
        )
    elif found.path is not None and Path(found.path) != target:
        shown = escape(format_value(doc, found.value or ""))
        ui.warn(
            console,
            f"{escape(found.path)} sets {escape(doc.env_name)}={shown}, which wins in this folder.",
        )


def _editable_files(args: argparse.Namespace, console) -> tuple[Path, ...]:
    """The files ``set`` and ``unset`` may change, the first one read first.

    With ``--global`` only the user-wide file. Empty after an error message when
    bibr reads no such file.
    """
    from bibr.config import ENV_FILE_OVERRIDE_VAR, dotenv_enable_hint

    paths = _env_chain()
    if not paths:
        variable = _dotenv_disabled_by()
        ui.error(
            console,
            f"Dotenv loading is disabled by {variable}.",
            hint=f"{dotenv_enable_hint(variable)} before editing configuration.",
        )
        return ()
    if not getattr(args, "global_env", False):
        return paths
    if _home_env_file() not in paths:
        ui.error(
            console,
            f"--global writes ~/.bibr/.env, which bibr does not read while "
            f"{ENV_FILE_OVERRIDE_VAR} is set.",
            hint=f"Unset {ENV_FILE_OVERRIDE_VAR}, or leave out --global to write the file "
            "it names.",
        )
        return ()
    return (_home_env_file(),)


def _unknown_setting(console, key: str, known: Iterable[str]) -> int:
    """Say that *key* is no setting, name the closest one, and return the exit code."""
    from rich.markup import escape

    suggestion = suggest_key(key, known)
    hint = f"Did you mean [cyan]{escape(suggestion)}[/cyan]?" if suggestion else ""
    ui.error(console, f"Unknown setting [cyan]{escape(key)}[/cyan].", hint=hint)
    return 2


def _cmd_set(args: argparse.Namespace, console) -> int:
    from rich.markup import escape

    key = args.key.strip().upper()
    docs = iter_setting_docs()
    lookup = _known_names(docs)
    doc = lookup.get(key)
    if doc is None:
        return _unknown_setting(console, key, lookup)

    try:
        validate_value(doc, args.value)
    except ValueError as exc:
        ui.error(console, f"Invalid value for [cyan]{escape(key)}[/cyan]: {escape(str(exc))}")
        return 2

    paths = _editable_files(args, console)
    if not paths:
        return 2
    target = next((path for path in paths if path.exists()), paths[0])
    if getattr(args, "global_env", False):
        target.parent.mkdir(parents=True, exist_ok=True)
    # python-dotenv replaces a symlink with a regular file and leaves the real
    # dotfile unchanged; write through the link, like ``write_env_text``.
    set_key(os.path.realpath(target), key, args.value)

    display_value = format_value(doc, args.value)
    ui.ok(
        console,
        f"Set [cyan]{escape(key)}[/cyan]={escape(display_value)} in {escape(str(target))}",
    )
    console.print(f"    [dim]{_scope_line(target)}[/dim]", soft_wrap=True)
    _print_what_wins(console, doc, target)
    return 0


def _cmd_unset(args: argparse.Namespace, console) -> int:
    """Take a setting out of the first file that has it, and say what applies then.

    A name bibr does not know is removed too when a file has it: that is how a
    setting of an older version leaves the file.
    """
    from rich.markup import escape

    key = args.key.strip().upper()
    lookup = _known_names(iter_setting_docs())
    doc = lookup.get(key)
    names = {key} if doc is None else {doc.env_name, *doc.aliases}
    paths = _editable_files(args, console)
    if not paths:
        return 2
    shown = f"[cyan]{escape(key)}[/cyan]"
    for path in paths:
        found = [name for name in read_dotenv(path) if name.upper() in names]
        if not found:
            continue
        for name in found:
            unset_key(os.path.realpath(path), name)
        ui.ok(console, f"Removed {shown} from {escape(str(path))}")
        break
    else:
        if doc is None:
            return _unknown_setting(console, key, lookup)
        where = "~/.bibr/.env" if getattr(args, "global_env", False) else "a .env file"
        ui.note(console, f"{shown} is not set in {where}.")
    if doc is None:
        line = "bibr has no setting of this name, so nothing else changes."
    else:
        now = resolve_provenance(doc)
        value = escape(format_value(doc, now.value or ""))
        if now.tier == "env":
            line = f"{escape(key)} is set in your environment, and that value applies."
        elif now.path is not None:
            line = f"{escape(now.path)} sets {escape(doc.env_name)}={value}, which applies now."
        else:
            default = _default_display(doc)
            line = f"The default, {escape(default)}, applies." if default else "It has no default."
    console.print(f"    [dim]{line}[/dim]", soft_wrap=True)
    return 0


def _cmd_example(args: argparse.Namespace, console) -> int:
    full = getattr(args, "full", False)
    include_internal = getattr(args, "include_internal", False)
    # Written as it is, not through the console: Rich folds long lines at the
    # terminal width, and ``bibr config example > .env`` must stay a valid file.
    del console
    sys.stdout.write(render_env_example(full=full, include_internal=include_internal))
    return 0


def run_config_command(
    args: argparse.Namespace, parser: argparse.ArgumentParser | None = None
) -> int:
    """Handle ``bibr config`` subcommands. Returns the process exit code."""
    console = _make_console()
    cmd = getattr(args, "config_command", None)

    if cmd is None:
        # Render the argparse help instead of a hand-rolled usage line so the
        # output matches every other ``bibr X --help`` page (mirrors
        # ``bibr preset`` with no subcommand).
        if parser is not None:
            parser.print_help()
        return 1

    if cmd == "show":
        return _cmd_show(args, console)
    if cmd == "path":
        return _cmd_path(console)
    if cmd == "set":
        return _cmd_set(args, console)
    if cmd == "unset":
        return _cmd_unset(args, console)
    if cmd == "example":
        return _cmd_example(args, console)

    if parser is not None:
        parser.print_help()
    return 1
