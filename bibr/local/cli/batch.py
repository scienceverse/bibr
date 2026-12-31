"""``bibr batch`` — thin CLI over :mod:`bibr.batch`.

Turns parsed arguments into :class:`bibr.batch.runner.BatchOptions`: the
local executor reuses ``bibr chew``'s option resolution
(:func:`resolve_run_config`, :func:`_apply_runtime_settings`) so both commands
build the same pipeline from the same flags; the remote executor maps the
subset the serve's job API accepts onto multipart form fields.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bibr.local.cli import ui

# ``bibr chew`` flags that configure a *local* pipeline and mean nothing to a
# remote serve (its own settings decide). Named so the runner can say so.
_LOCAL_ONLY_FLAGS = (
    "ocr",
    "ocr_url",
    "ocr_model",
    "ocr_profile",
    "llm",
    "llm_provider",
    "llm_model",
    "memory",
    "device",
    "no_llm",
    "no_equations",
    "batch_size",
    "preset",
)


def chew_options_from_config(config: Any) -> dict[str, Any]:
    """``ResolvedRunConfig`` → :class:`bibr.api.Chewer` kwargs.

    Mirrors the ``LocalPipeline(...)`` construction in ``bibr chew`` field for
    field, through the public option names ``bibr.api`` accepts.
    """
    # Leave an unrequested automatic chain unset, including after a
    # fallback, so the pipeline can mark each affected file. An LLM-only
    # run must carry its text-layer choice across the "xl" mode boundary.
    backend = config.pipeline_ocr_backend
    carry_reader = config.ocr_requested or (config.mode == "xl" and backend == "text-layer")
    options: dict[str, Any] = {
        "ocr_backend": backend if carry_reader else None,
        "memory_mode": config.memory_mode,
        "ocr_url": config.ocr_url,
        "ocr_model": config.ocr_model,
        "ocr_profile": config.ocr_profile,
        "device": config.device,
        "crossref": config.crossref,
        "equations": config.equations,
        "no_llm": config.no_llm,
        "figure_images": config.figure_images,
        "include_regions": config.include_regions,
        "include_region_meta": config.include_region_meta,
        "include_diagnostics": config.include_diagnostics,
        "start_page": config.start_page,
        "end_page": config.end_page,
    }
    options["mode"] = config.mode
    if config.mode != "standard":
        # A standard run starts no LLM; naming a backend beside it would be refused.
        options["llm_backend"] = config.llm_backend
    if config.consolidate:
        options["consolidate"] = config.consolidate
    if config.ref_seg:
        options["ref_seg"] = config.ref_seg
    if config.refs:
        options["refs"] = config.refs
    return options


def _local_summary(config: Any) -> list[str]:
    """Dry-run lines describing the resolved local pipeline (no model loads)."""
    from bibr.local.cli.dry_run import (
        _dry_run_enrichment_lines,
        _dry_run_llm_label,
        _dry_run_mode_label,
        _dry_run_ref_strategies,
    )
    from bibr.run_mode import describe_ref_strategies

    seg, parse = _dry_run_ref_strategies(config)
    model = config.ocr_model or config.ocr_summary_model or "(resolved at startup)"
    lines = [
        f"mode {_dry_run_mode_label(config)}",
        f"ocr {config.ocr_backend} {ui.SEP} {model}",
        f"llm {_dry_run_llm_label(config)}",
        f"refs {'disabled (--no-llm)' if config.no_llm else describe_ref_strategies(seg, parse)}",
    ]
    enrich = _dry_run_enrichment_lines(config, parse)
    lines.append(f"crossref {enrich[0].split(': ', 1)[-1]}")
    lines.append(f"memory {config.memory_mode}")
    return lines


def _cli_options(args: Any) -> dict[str, Any]:
    """The invocation, minus secrets and positionals, for ``run_info.json``."""
    skip = {"command", "inputs", "token"}
    return {k: v for k, v in sorted(vars(args).items()) if k not in skip}


def _form_fields(args: Any, console: Any) -> dict[str, str] | None:
    """Job-API form fields from the flags the serve understands."""
    form: dict[str, str] = {}
    if args.refs:
        form["refs"] = args.refs
    if args.ref_seg:
        form["ref_seg"] = args.ref_seg
    if args.consolidate:
        form["consolidate"] = args.consolidate
    # The serve runs each request in its own mode when asked: --standard / --xl
    # become the form field, and neither leaves it to the serve's PIPELINE_MODE.
    if (
        getattr(args, "standard", False)
        or getattr(args, "lite", False)
        or getattr(args, "fast", False)
    ):
        form["mode"] = "standard"
    elif getattr(args, "xl", False) or getattr(args, "full", False):
        form["mode"] = "xl"
    # The serve honours a per-request enrichment switch; forward an explicit
    # --crossref / --no-crossref and let the serve's CROSSREF_ENRICH decide otherwise.
    if getattr(args, "crossref", False):
        form["crossref"] = "true"
    elif getattr(args, "no_crossref", False):
        form["crossref"] = "false"
    if args.pages:
        from bibr.utils.pages import parse_pages

        try:
            start, end = parse_pages(args.pages)
        except ValueError as exc:
            ui.error(console, f"Invalid --pages value: {exc}")
            return None
        if start is not None:
            form["start_page"] = str(start)
        if end is not None:
            form["end_page"] = str(end)
    if args.figure_images:
        form["include_figures"] = "true"
    if args.regions:
        form["include_regions"] = "true"
    if args.region_meta:
        form["include_region_meta"] = "true"
    if getattr(args, "diagnostics", False):
        form["include_diagnostics"] = "true"
    for raw in args.form:
        key, sep, value = raw.partition("=")
        if not sep or not key:
            ui.error(console, f"--form expects K=V, got {raw!r}")
            return None
        form[key.strip()] = value
    return form


def _remote_options(args: Any, console: Any) -> Any:
    from bibr.batch.remote import RemoteOptions, resolve_token
    from bibr.utils.hosts import cleartext_network_host

    form = _form_fields(args, console)
    if form is None:
        return None
    ignored = [
        f"--{name.replace('_', '-')}"
        for name in _LOCAL_ONLY_FLAGS
        if getattr(args, name, None) not in (None, False, 0)
    ]
    if ignored:
        ui.warn(
            console,
            "ignored by the remote executor (the serve's own settings apply): "
            + ", ".join(ignored),
        )
    token = resolve_token(args.token)
    if not token:
        ui.warn(
            console,
            "no bearer token — set AUTH_API_KEY / BIBR_SERVE_TOKEN or pass --token "
            "(fine only if the serve runs without auth)",
        )
    try:
        options = RemoteOptions(
            serve_url=args.serve_url,
            token=token,
            concurrency=args.concurrency,
            min_concurrency=args.min_concurrency,
            max_concurrency=args.max_concurrency,
            poll_timeout=args.poll_timeout,
            poll_interval=args.poll_interval,
            retries=args.retries,
            ready_timeout=args.ready_timeout,
            form=form,
            allow_insecure_http=bool(getattr(args, "allow_insecure_http", False)),
        )
    except ValueError as e:
        ui.error(console, str(e))
        return None
    if token and (host := cleartext_network_host(options.serve_url)):
        # Allowed (a LAN GPU box is the usual remote), but not private.
        ui.warn(
            console,
            f"the bearer token goes to {host!r} over plain http, readable by anyone on "
            "that network — prefer https://, an SSH tunnel to 127.0.0.1, or a tailnet address",
        )
    return options


def _local_options(args: Any, console: Any) -> Any:
    """Resolve the local pipeline exactly as ``bibr chew`` does; ``None`` on error."""
    from bibr.batch.runner import LocalOptions
    from bibr.local.cli.dry_run import announce_downloads, download_plan_lines
    from bibr.local.cli.run_config import (
        _apply_runtime_settings,
        _preflight_front_tagger,
        _preflight_model_overrides,
        _preflight_ocr_runtime,
        _preflight_opencv,
        apply_text_layer_fallback,
        resolve_run_config,
    )

    _apply_runtime_settings(args)
    try:
        config = resolve_run_config(args)
    except ValueError as exc:
        ui.error(console, f"Invalid option: {exc}")
        return None
    # OCR_FALLBACK_TO_TEXT_LAYER=auto, decided before the options are built; the
    # warning waits for the preflight, which knows whether there are PDFs.
    config, fallback_warning = apply_text_layer_fallback(config, _preflight_ocr_runtime)
    warned = False
    announced = False

    def announce(files: Sequence[Path]) -> None:
        nonlocal announced
        if not announced:
            announced = True
            announce_downloads(config, files, console)

    def preflight(files: Sequence[Path]) -> str | None:
        nonlocal warned
        if any(f.suffix.lower() == ".pdf" for f in files):
            opencv_problem = _preflight_opencv()
            if opencv_problem is not None:
                message, repair = opencv_problem
                return f"{message} (repair with: {repair})"
            if fallback_warning is not None and not warned:
                warned = True
                ui.warn(console, fallback_warning)
            problem = _preflight_ocr_runtime(config)
            if problem is not None:
                return problem
        # A plan fetches and loads nothing, and the front-matter tagger's check
        # fetches it on a first run. The notice comes before that check, and after
        # the ones above: a run that cannot start has downloaded nothing.
        if not args.dry_run and any(f.suffix.lower() in (".pdf", ".docx") for f in files):
            announce(files)
            problem = _preflight_front_tagger(config)
            if problem is not None:
                return problem
        # Every input kind: a DOCX, XML or HTML paper loads the reference,
        # classifier and statement models too.
        problem = _preflight_model_overrides(
            config, warn=lambda m: ui.warn(console, m), load=not args.dry_run
        )
        if problem is not None:
            return problem
        if not args.dry_run:
            announce(files)
        return None

    return LocalOptions(
        chew_options=chew_options_from_config(config),
        batch_size=config.chunk_size,
        stages=config.active_stages(),
        stage_labels=config.stage_labels(),
        summary=_local_summary(config),
        downloads=lambda files: download_plan_lines(config, files),
        preflight=preflight,
    )


def _print_report(out: Path, *, json_output: bool, console: Any) -> int:
    from bibr.batch.ledger import LEDGER_FILENAME, Ledger
    from bibr.batch.report import compute_report, render_report
    from bibr.batch.runner import _read_run_info, is_out_dir_locked

    ui.started()
    ledger = Ledger(out / LEDGER_FILENAME)
    if not ledger.path.is_file():
        ui.error(console, f"No ledger found at {ledger.path}")
        return 2
    locked = is_out_dir_locked(out)
    active_run_id = _read_run_info(out).get("run_id") if locked else None
    report = compute_report(
        ledger.read(started=True),
        active_lock=locked,
        active_run_id=str(active_run_id) if active_run_id else None,
    )
    if json_output:
        print(json.dumps(report, indent=2))
    else:
        print(render_report(report, title=f"bibr batch report {ui.SEP} {out}"))
    return 0


def _run_batch(args: Any) -> int:
    """Entry point for ``bibr batch``; returns the exit code."""
    from rich.console import Console

    console = Console(stderr=True)
    inputs = list(args.inputs or [])

    report_mode = bool(args.report) or (bool(inputs) and inputs[0] == "report")
    if report_mode:
        if inputs and inputs[0] == "report":
            inputs = inputs[1:]
        out = Path(args.out) if args.out else (Path(inputs[0]) if inputs else None)
        if out is None:
            ui.error(console, "bibr batch report needs the run directory: bibr batch report <out>")
            return 2
        return _print_report(out, json_output=args.json, console=console)

    if not inputs:
        ui.error(
            console,
            "No inputs given.",
            hint="bibr batch <manifest.txt|dir|file>... --out DIR",
        )
        return 2
    if not args.out:
        ui.error(console, "--out DIR is required.")
        return 2

    from bibr.batch import DEFAULT_SHARD_SIZE
    from bibr.batch.runner import BatchOptions, OutputFormat, parse_deadline, run_batch
    from bibr.utils.heap import limit_arenas_for_batch

    # Before any pipeline exists, so the cap holds for every thread it starts.
    limit_arenas_for_batch()
    deadline = None
    if args.deadline:
        try:
            deadline = parse_deadline(args.deadline)
        except ValueError as exc:
            ui.error(console, str(exc))
            return 2

    output_format: OutputFormat | None = getattr(args, "format", None)
    if output_format == "parquet" and args.no_tables:
        ui.error(
            console,
            "--no-tables cannot be combined with --format parquet.",
            hint="Use --format json --no-tables or --format jsonl-zst instead.",
        )
        return 2
    shard_size = int(getattr(args, "shard_size", 0) or DEFAULT_SHARD_SIZE)
    if shard_size < 1:
        ui.error(console, f"--shard-size must be >= 1, got {shard_size}")
        return 2
    compression_level = getattr(args, "compression_level", None)
    if compression_level is not None and not 1 <= int(compression_level) <= 22:
        ui.error(console, f"--compression-level must be in 1..22, got {compression_level}")
        return 2

    options = BatchOptions(
        inputs=inputs,
        out=Path(args.out),
        limit=args.limit,
        shuffle=bool(args.shuffle or args.seed is not None),
        seed=args.seed,
        deadline=deadline,
        retry_failed=args.retry_failed,
        force=args.force,
        dry_run=args.dry_run,
        cli_options=_cli_options(args),
        report_json=args.json,
        output_format=output_format,
        shard_size=shard_size,
        tables=not args.no_tables,
        pair_pdf=not getattr(args, "no_pair_pdf", False),
        archive_profile=getattr(args, "profile", "full") or "full",
        compression_level=int(compression_level) if compression_level is not None else None,
        drop_table_html=bool(getattr(args, "drop_table_html", False)),
    )
    if args.serve_url:
        options.remote = _remote_options(args, console)
        if options.remote is None:
            return 2
    else:
        options.local = _local_options(args, console)
        if options.local is None:
            return 2
    ui.started()
    return run_batch(options, console=console)
