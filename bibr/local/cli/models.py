"""``bibr models``: which models this setup uses, and fetching them before a paper needs them."""

from __future__ import annotations

import argparse
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from rich.markup import escape

from bibr.exceptions import BibrError
from bibr.local.cli import dry_run, ui

if TYPE_CHECKING:
    from rich.console import Console

    from bibr.local.cli.run_config import ResolvedRunConfig

#: One of each kind of file that has models of its own. Neither is opened.
_FILES = [Path("paper.pdf"), Path("paper.docx")]
#: The models that a server loads, which fetches them itself.
_SERVER_LABELS = ("OCR weights", "LLM weights")

_Row = tuple[str, str, str]


def _run_flags(args: argparse.Namespace) -> list[str]:
    """The options of ``bibr models`` as the same options of ``bibr chew``."""
    flags = [f"--{name}" for name in ("standard", "xl") if getattr(args, name)]
    for name in ("ocr", "llm"):
        value = getattr(args, name)
        if value is not None:
            flags += [f"--{name}", value]
    return flags


def _resolve_config(flags: list[str]) -> ResolvedRunConfig:
    from bibr.local.cli.parser import _build_parser
    from bibr.local.cli.run_config import resolve_run_config

    return resolve_run_config(_build_parser().parse_args(["chew", "paper.pdf", *flags]))


def _rows(config: ResolvedRunConfig) -> tuple[list[_Row], list[_Row]]:
    """The models that every paper needs, and the ones that only some papers need."""
    return (
        dry_run.model_rows(config, _FILES, on_demand=False),
        dry_run.model_rows(config, _FILES, on_demand=True),
    )


def setup_rows() -> list[_Row]:
    """``(label, repo_id, cache status)`` of every model that runs with these settings use."""
    every, some = _rows(_resolve_config([]))
    return every + some


def _print_rows(console: Console, rows: list[_Row], width: int) -> None:
    for label, repo_id, status in rows:
        row = (label, repo_id, status)
        missing = dry_run.is_missing(row)
        damaged = dry_run.is_damaged(row)
        unknown = dry_run.is_unknown(row)
        if damaged:
            mark = f"[red]{ui.FAIL}[/red]"
            detail = f" {ui.SEP} {status}"
        elif unknown:
            mark = "[yellow]?[/yellow]"
            detail = f" {ui.SEP} {status}"
        elif missing:
            mark = "[yellow]↓[/yellow]"
            detail = f" {ui.SEP} {dry_run.shown_size(status)}"
        else:
            mark = f"[green]{ui.OK}[/green]"
            detail = ""
        console.print(
            f"  {mark} {escape(label):<{width}}  [dim]{escape(repo_id)}{escape(detail)}[/dim]",
            soft_wrap=True,
        )


def _missing(rows: list[_Row]) -> list[str]:
    """The cache status of each model in *rows* that is not on this computer."""
    return [row[2] for row in rows if dry_run.is_missing(row)]


def _damaged(rows: list[_Row]) -> list[_Row]:
    """Each model in *rows* whose cached files failed integrity validation."""
    return [row for row in rows if dry_run.is_damaged(row)]


def _unknown(rows: list[_Row]) -> list[_Row]:
    """Each model in *rows* whose cache state could not be determined."""
    return [row for row in rows if dry_run.is_unknown(row)]


def _refetch_damaged_files(rows: list[_Row], config: ResolvedRunConfig, console: Console) -> None:
    """Re-fetch structurally damaged cached files in place via ``huggingface_hub``.

    Re-fetching with ``force_download=True`` replaces the damaged blob cleanly
    across both repo-local ``blobs/`` and ``huggingface_hub`` 2.x's shared
    ``hub/blobs/`` store, leaves everything intact if the download fails, and
    never unlinks arbitrary files on disk.
    """
    from huggingface_hub import hf_hub_download

    from bibr.utils.hf_cache import validate_cached_file, validate_cached_snapshot

    for label, repo_id, status in rows:
        if not status.startswith("damaged"):
            continue
        if repo_id.startswith("local bundle: "):
            ui.warn(
                console,
                f"{escape(label)}: local bundle cannot be re-fetched automatically ({escape(status)})",
            )
            continue
        root, bare_repo, snap, quant = dry_run._resolve_repo_snapshot(
            repo_id,
            llm_backend=config.llm_backend,
            ocr_backend=getattr(config, "ocr_backend", None),
        )
        if snap is None or not snap.is_dir():
            continue
        snap_root = snap.resolve()
        bad_files: list[Path]
        if quant is not None:
            entries = [p for p in snap.rglob("*.gguf") if p.is_file() or p.is_symlink()]
            projectors = [p for p in entries if "mmproj" in p.name.lower()]
            models = [p for p in entries if p not in projectors and quant.lower() in p.name.lower()]
            candidates = [
                p
                for p in [*models, *projectors]
                if p.parent.resolve().is_relative_to(snap_root)
                and validate_cached_file(p) is not None
            ]
            bad_files = candidates
        else:
            _problem, bad_files = validate_cached_snapshot(snap)
        for bad in bad_files:
            try:
                if not bad.parent.resolve().is_relative_to(snap_root):
                    continue
                rel = bad.relative_to(snap)
            except (OSError, ValueError):
                continue
            if rel.is_absolute() or ".." in rel.parts:
                continue
            name = rel.as_posix()
            try:
                hf_hub_download(
                    bare_repo,
                    name,
                    revision=snap.name,
                    cache_dir=str(root),
                    force_download=True,
                )
            except Exception as exc:  # noqa: BLE001 — final state summary reports remaining damage
                ui.warn(
                    console,
                    f"{escape(label)}: {escape(name)} not fetched ({escape(str(exc))})",
                )


def _without(rows: list[_Row], others: list[_Row]) -> list[_Row]:
    """The *rows* that are not among the *others*."""
    known = {row[:2] for row in others}
    return [row for row in rows if row[:2] not in known]


def _print_state(
    console: Console,
    rows: list[_Row],
    *,
    fetching: bool,
    flags: list[str] | None = None,
    page_read: bool = True,
    complete: bool = True,
) -> bool:
    """Say how many models are here and what to do about the rest. True when all are healthy."""
    from bibr.utils.hf_cache import FETCH_MODELS_HINT, hub_offline

    missing = _missing(rows)
    damaged = _damaged(rows)
    unknown = _unknown(rows)
    console.print()
    if damaged:
        verb = "is" if len(damaged) == 1 else "are"
        names = ", ".join(escape(label) for label, *_ in damaged[:5])
        more = f" and {len(damaged) - 5} more" if len(damaged) > 5 else ""
        command = " ".join(["bibr models download", *(flags or [])])
        hint = (
            f"Turn HF_HUB_OFFLINE off and re-fetch them with: {command}"
            if hub_offline()
            else f"Re-fetch them with: {command}"
        )
        ui.fail(
            console,
            f"{len(damaged)} of {len(rows)} models {verb} damaged ({names}{more}).",
            hint=hint,
        )
        return False
    if missing:
        verb = "is" if len(missing) == 1 else "are"
        if hub_offline():
            hint = f"Nothing can be downloaded: HF_HUB_OFFLINE is set. {FETCH_MODELS_HINT}"
        else:
            hint = "bibr fetches each one when a paper first needs it."
            if not fetching:
                command = " ".join(["bibr models download", *(flags or [])])
                hint += f" To fetch them now: {command}"
        ui.warn(
            console,
            f"{len(missing)} of {len(rows)} models {verb} missing "
            f"({dry_run.download_total(missing).partition('(')[2]}.",
            hint=hint,
        )
        return False
    if unknown:
        verb = "has" if len(unknown) == 1 else "have"
        ui.warn(
            console,
            f"{len(unknown)} of {len(rows)} models {verb} an unknown cache state.",
            hint="Could not verify the local Hugging Face cache.",
        )
        return False
    if not complete:
        ui.fail(
            console,
            "Some cached models could not be opened.",
            hint="The errors above name the damaged or incomplete model(s).",
        )
        return False
    if not page_read:
        ui.warn(
            console,
            f"All {len(rows)} models are on this computer, but the sample page could not be read.",
            hint="The message above says why. A paper would stop at the same place.",
        )
        return True
    ui.ok(console, f"All {len(rows)} models are on this computer.")
    if not hub_offline():
        console.print(
            "    [dim]To work without internet from now on: "
            "bibr config set --global HF_HUB_OFFLINE true[/dim]",
            soft_wrap=True,
        )
    return True


def _loaders(config: ResolvedRunConfig) -> dict[str, Callable[[], object]]:
    """What opens each model the way a run does, by its label in the plan."""
    from functools import partial

    from bibr.config import snapshot_settings
    from bibr.pipeline.resources import ResourceManager
    from bibr.run_mode import run_settings
    from bibr.utils import model_overrides

    settings = run_settings(
        snapshot_settings(),
        mode=config.mode,
        llm_backend=config.llm_backend or "cloud",
        no_llm=config.no_llm,
    )
    resources = ResourceManager(settings=settings, ocr_backend="text-layer")

    def layout() -> object:
        resources.ensure_layout()
        resources.unload_layout()
        return True

    def sentences() -> object:
        resources.ensure_segmenter()
        resources.unload_segmenter()
        return True

    settings_of = {
        "section classifier": "ML_SECTION_CLASSIFIER_MODEL_ID",
        "paper classifier": "ML_PAPER_CLASSIFIER_MODEL_ID",
        "front-role classifier": "ML_FRONT_ROLE_MODEL_ID",
        "front-matter tagger": "ML_FRONT_TAGGER_MODEL_ID",
        "statement tagger": "ML_STATEMENT_TAGGER_MODEL_ID",
        "ref segmenter (geom)": "REF_GEOM_SEG_MODEL_ID",
        "ref tagger (geom)": "REF_GEOM_TAGGER_MODEL_ID",
        "ref segmenter (text)": "REF_TEXT_SEG_MODEL_ID",
        "ref segmenter (text, fallback)": "REF_TEXT_SEG_MODEL_ID",
        "ref segmenter (crf)": "NER_SEG_CKPT",
        "ref parser (ner)": "NER_PARSER_CKPT",
    }
    return {
        "layout (PP-DocLayout)": layout,
        "sentence segmenter (wtpsplit)": sentences,
        dry_run.FORMULA_SPECIALIST_LABEL: lambda: resources.ensure_formula_mfr(),
        dry_run.TABLE_SPECIALIST_LABEL: lambda: resources.ensure_table_tsr(),
        **{
            label: partial(model_overrides.load_model_override, settings, env)
            for label, env in settings_of.items()
        },
    }


def _open_models(config: ResolvedRunConfig, rows: list[_Row], console: Console) -> bool:
    """Open each model once, fetching it if it is not here. Whether all of them opened.

    Also the ones the cache has: an interrupted download can leave a model without its
    tokenizer, and that shows only when the model is opened.
    """
    loaders = _loaders(config)
    opened = True
    for label, *_ in rows:
        if label in _SERVER_LABELS:
            continue
        problem = "it could not be opened"
        try:
            model = loaders[label]()
        except Exception as exc:  # noqa: BLE001 — one model must not keep the others away
            model = None
            problem = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        if model is None:
            opened = False
            ui.fail(console, f"{escape(label)}: {escape(problem)}")
        else:
            ui.ok(console, escape(label))
    return opened


def _read_a_page(
    config: ResolvedRunConfig,
    labels: list[str],
    console: Console,
    *,
    offline: bool = False,
) -> bool:
    """Read one page of the sample paper, so that the servers fetch or verify their models.

    A language model at a provider has nothing to fetch, and is not asked.
    """
    import asyncio

    from bibr.local import cli
    from bibr.local.cli.parser import _build_parser

    flags = ["--ocr", config.ocr_backend] if "OCR weights" in labels else ["--no-ocr"]
    flags += ["--llm", str(config.llm_backend)] if "LLM weights" in labels else ["--standard"]
    flags += ["--refs", "off"]  # the page has no reference list, and a run would warn about that
    console.print()
    action = (
        "Reading one page of the sample paper to verify the served models:"
        if offline
        else "Reading one page of the sample paper, which fetches the rest:"
    )
    console.print(f"  {action}", soft_wrap=True)
    with tempfile.TemporaryDirectory(prefix="bibr-models-") as folder:
        page = str(Path(folder) / "page.json")
        run = ["chew", "--sample", "--pages", "1", "--no-crossref", "-o", page, *flags]
        try:
            asyncio.run(cli._run_process(_build_parser().parse_args(run)))
        except SystemExit as stopped:
            return not stopped.code
        except BibrError as exc:
            ui.fail(console, escape(str(exc)))
            return False
    return True


def run_models(args: argparse.Namespace) -> int:
    """Handle ``bibr models`` and ``bibr models download``. Returns the exit code."""
    from rich.console import Console

    from bibr.utils.hf_cache import hub_offline, name_download_bars

    console = Console()
    flags = _run_flags(args)
    config = _resolve_config(flags)
    # With an option such as --ocr, the models of a run without it count too: most papers of
    # somebody who also reads scans are none, and those runs use models of their own.
    usual = config if args.standard else _resolve_config([])

    def models() -> tuple[list[_Row], list[_Row], list[_Row]]:
        """Those that every paper needs, those that some need, and what the options add."""
        every, some = _rows(usual)
        added = _rows(config)
        return every, some, _without(added[0] + added[1], every + some)

    every, some, more = models()
    rows = every + some + more
    fetching = args.action == "download"

    ui.brand_header(
        console,
        "bibr models",
        subtitle=f"{config.mode_label} {ui.SEP} {dry_run.hf_cache_root(None)}",
    )
    if not fetching:
        width = max(len(label) for label, *_ in rows)
        ui.section(console, "Every paper needs these")
        _print_rows(console, every, width)
        if some:
            ui.section(console, "Only some papers need these")
            _print_rows(console, some, width)
        if more:
            ui.section(console, f"Also with {' '.join(flags)}")
            _print_rows(console, more, width)
        _print_state(console, rows, fetching=False, flags=flags)
        return 0

    if hub_offline():
        if _missing(rows) or _damaged(rows) or _unknown(rows):
            if _damaged(rows):
                _print_state(console, rows, fetching=True, flags=flags)
                return 1
            ui.fail(
                console,
                "HF_HUB_OFFLINE is set, so nothing can be downloaded.",
                hint="Turn it off, fetch the models, and turn it on again.",
            )
            return 1
        console.print(
            f"  HF_HUB_OFFLINE is set. Checking each of the {len(rows)} cached models.",
            soft_wrap=True,
        )
        opened = _open_models(usual, every + some, console)
        complete = _open_models(config, more, console) and opened
        served = [label for label, *_ in rows if label in _SERVER_LABELS]
        page_read = _read_a_page(config, served, console, offline=True) if served else True
        here = _print_state(
            console,
            sum(models(), []),
            fetching=True,
            flags=flags,
            page_read=page_read,
            complete=complete,
        )
        return 0 if here and complete and page_read else 1

    name_download_bars(True)
    missing = _missing(rows)
    damaged = _damaged(rows)
    if damaged:
        _refetch_damaged_files(damaged, config, console)
    begin = (
        f"Fetching {dry_run.download_total(missing)}, and opening"
        if missing
        else (
            "Re-fetching damaged models, and opening" if damaged else "Every model is here. Opening"
        )
    )
    console.print(f"  {begin} each of the {len(rows)} once.", soft_wrap=True)
    opened = _open_models(usual, every + some, console)
    complete = _open_models(config, more, console) and opened
    served = [label for label, *_ in rows if label in _SERVER_LABELS]
    page_read = _read_a_page(config, served, console) if served else True
    here = _print_state(
        console,
        sum(models(), []),
        fetching=True,
        flags=flags,
        page_read=page_read,
        complete=complete,
    )
    return 0 if here and complete and page_read else 1
