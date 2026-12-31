"""CLI entry point for local single-machine pipeline.

Usage:
    bibr chew paper.pdf                     # single file → stdout JSON
    bibr chew paper.pdf -o result.json      # single file → file
    bibr chew papers/ -o results/           # batch → directory
    bibr chew paper.pdf --memory aggressive # 8GB machines
    bibr chew paper.pdf --ocr-url http://localhost:8080  # external OCR server

Implementation lives in this package's submodules (``parser``, ``run_config``,
``inputs``, ``dry_run``, ``doctor``, ``presets``, ``process``); this
``__init__`` wires them together into ``main()`` and re-exports every name
consumed elsewhere in ``bibr`` (and by the test suite) under the historical
``bibr.local.cli`` path.
"""

import argparse
import asyncio
import contextlib
import importlib
import logging
import os
import signal
import sys
import threading
import warnings
from typing import NoReturn

from bibr.exceptions import BibrError, ConfigurationError

# Lazy re-exports: importing ``bibr.local.cli`` (e.g. ``bibr --version`` or
# ``bibr --help``) no longer pulls ``rich``, ``doctor``, ``dry_run``,
# ``process``, ``run_config`` or ``presets`` until a symbol is actually accessed.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ui": ("bibr.local.cli.ui", ""),
    "_check_device": ("bibr.local.cli.doctor", "_check_device"),
    "_check_llm_local_backend": ("bibr.local.cli.doctor", "_check_llm_local_backend"),
    "_check_ocr_backend": ("bibr.local.cli.doctor", "_check_ocr_backend"),
    "_check_onnx_runtime": ("bibr.local.cli.doctor", "_check_onnx_runtime"),
    "_check_ref_strategies": ("bibr.local.cli.doctor", "_check_ref_strategies"),
    "_opencv_unavailable_reason": ("bibr.local.cli.doctor", "_opencv_unavailable_reason"),
    "_probe_ocr_url": ("bibr.local.cli.doctor", "_probe_ocr_url"),
    "_run_doctor": ("bibr.local.cli.doctor", "_run_doctor"),
    "_dry_run_blockers": ("bibr.local.cli.dry_run", "_dry_run_blockers"),
    "_dry_run_cloud_credential_blocker": (
        "bibr.local.cli.dry_run",
        "_dry_run_cloud_credential_blocker",
    ),
    "_print_dry_run_plan": ("bibr.local.cli.dry_run", "_print_dry_run_plan"),
    "_collect_files": ("bibr.local.cli.inputs", "_collect_files"),
    "_find_stem_collisions": ("bibr.local.cli.inputs", "_find_stem_collisions"),
    "_prepare_output_path": ("bibr.local.cli.inputs", "_prepare_output_path"),
    "_resolve_single_output_path": ("bibr.local.cli.inputs", "_resolve_single_output_path"),
    "_suffix_for_stdin_payload": ("bibr.local.cli.inputs", "_suffix_for_stdin_payload"),
    "_zip_payload_suffix": ("bibr.local.cli.inputs", "_zip_payload_suffix"),
    "_EXAMPLES": ("bibr.local.cli.parser", "_EXAMPLES"),
    "_build_parser": ("bibr.local.cli.parser", "_build_parser"),
    "_get_version": ("bibr.local.cli.parser", "_get_version"),
    "_safe_version": ("bibr.local.cli.parser", "_safe_version"),
    "normalize_ocr_backend": ("bibr.local.cli.parser", "normalize_ocr_backend"),
    "_run_preset": ("bibr.local.cli.presets", "_run_preset"),
    "ChunkProcessor": ("bibr.local.cli.process", "ChunkProcessor"),
    "_as_count": ("bibr.local.cli.process", "_as_count"),
    "_format_validation_line": ("bibr.local.cli.process", "_format_validation_line"),
    "_hint_for_file_error": ("bibr.local.cli.process", "_hint_for_file_error"),
    "_print_validation_line": ("bibr.local.cli.process", "_print_validation_line"),
    "_run_process": ("bibr.local.cli.process", "_run_process"),
    "_validation_counts": ("bibr.local.cli.process", "_validation_counts"),
    "_write_chunk_results": ("bibr.local.cli.process", "_write_chunk_results"),
    "_write_stdout_json": ("bibr.local.cli.process", "_write_stdout_json"),
    "ResolvedRunConfig": ("bibr.local.cli.run_config", "ResolvedRunConfig"),
    "_apply_runtime_settings": ("bibr.local.cli.run_config", "_apply_runtime_settings"),
    "_managed_llm_model": ("bibr.local.cli.run_config", "_managed_llm_model"),
    "_managed_llm_weight_repo": ("bibr.local.cli.run_config", "_managed_llm_weight_repo"),
    "_preflight_local_backend": ("bibr.local.cli.run_config", "_preflight_local_backend"),
    "_resolve_llm_backend": ("bibr.local.cli.run_config", "_resolve_llm_backend"),
    "resolve_run_config": ("bibr.local.cli.run_config", "resolve_run_config"),
    "_parse_pages": ("bibr.utils.pages", "parse_pages"),
}


def __getattr__(name: str):
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name) if attr_name else mod
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


def _resolve(name: str):
    if name in globals():
        return globals()[name]
    return __getattr__(name)


__all__ = [
    "BibrError",
    "ChunkProcessor",
    "ResolvedRunConfig",
    "_EXAMPLES",
    "_apply_runtime_settings",
    "_as_count",
    "_dry_run_blockers",
    "_dry_run_cloud_credential_blocker",
    "_build_parser",
    "_check_device",
    "_check_llm_local_backend",
    "_check_ocr_backend",
    "_check_onnx_runtime",
    "_check_ref_strategies",
    "_collect_files",
    "_find_stem_collisions",
    "_format_validation_line",
    "_get_version",
    "_hint_for_file_error",
    "_safe_version",
    "_managed_llm_model",
    "_managed_llm_weight_repo",
    "_opencv_unavailable_reason",
    "_parse_pages",
    "_prepare_output_path",
    "_preflight_local_backend",
    "_print_dry_run_plan",
    "_print_validation_line",
    "_probe_ocr_url",
    "_resolve_llm_backend",
    "_resolve_single_output_path",
    "_run_doctor",
    "_run_preset",
    "_run_process",
    "_suffix_for_stdin_payload",
    "_validation_counts",
    "_write_chunk_results",
    "_write_stdout_json",
    "_zip_payload_suffix",
    "main",
    "normalize_ocr_backend",
    "resolve_run_config",
]


class _ShowOnceFilter(logging.Filter):
    """Let the first record whose message contains a marker through and drop the repeats.

    Hugging Face Hub warns that requests are unauthenticated once per process in
    each library that talks to it (and per worker), so a first run printed the
    same advice several times between the progress bars.
    """

    def __init__(self, *markers: str) -> None:
        super().__init__()
        self._markers = markers
        self._shown: set[str] = set()

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        for marker in self._markers:
            if marker in message:
                if marker in self._shown:
                    return False
                self._shown.add(marker)
        return True


#: Messages that are advice repeated by every client of a library, shown once.
_REPEATED_ADVICE = ("unauthenticated requests",)

#: Loggers that stay at INFO without ``-v``: the managed OCR and LLM servers,
#: whose start-up can take minutes and would otherwise look like a hang.
_LIFECYCLE_LOGGERS = (
    "bibr.local.ocr",
    "bibr.local.vllm_ocr",
    "bibr.local.sglang_ocr",
    "bibr.local.vllm_llm",
    "bibr.local.llama_cpp",
    "bibr.local.rapid_mlx",
    "bibr.local.mlx_vlm_ocr",
    "bibr.local.llmster",
    "bibr.local.llm",
)

_VERBOSE_LOG_FORMAT = "%(asctime)s %(name)s %(levelname)s %(message)s"


class _QuietFormatter(logging.Formatter):
    """The default (no ``-v``) log format: the message behind a status glyph.

    Without ``-v`` the progress display is the interface, and the few records
    that still reach the terminal (warnings, errors, a managed server starting)
    read as part of it rather than as ``HH:MM:SS logger.name LEVEL`` lines.
    """

    def __init__(self) -> None:
        super().__init__("%(message)s")

    def format(self, record: logging.LogRecord) -> str:
        ui_mod = _resolve("ui")
        if record.levelno >= logging.ERROR:
            glyph = ui_mod.FAIL
        elif record.levelno >= logging.WARNING:
            glyph = ui_mod.WARN
        else:
            glyph = ui_mod.SEP
        # The message only: a traceback logged beside it (``exc_info``) is for
        # ``-v``, and the command reports the failure itself in one line.
        return f"{ui_mod.INDENT}{glyph} {record.getMessage()}"


class _DropFilter(logging.Filter):
    """Drop every record whose message contains one of the markers."""

    def __init__(self, *markers: str) -> None:
        super().__init__()
        self._markers = markers

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not any(marker in message for marker in self._markers)


def _configure_logging(verbosity: int) -> None:
    """Send log records to stderr at the verbosity the user asked for.

    * no flag: warnings and errors, plus the start-up lines of managed servers;
    * ``-v``: every ``bibr.*`` INFO record (stage decisions, model loads,
      fallbacks), with time, logger and level;
    * ``-vv``: DEBUG for everything except the chattiest transport libraries.
    """
    handler = _LiveStderrHandler()
    if verbosity >= 1:
        handler.setFormatter(logging.Formatter(_VERBOSE_LOG_FORMAT, datefmt="%H:%M:%S"))
    else:
        handler.setFormatter(_QuietFormatter())
    logging.basicConfig(
        level=logging.DEBUG if verbosity >= 2 else logging.WARNING,
        handlers=[handler],
    )
    # Scrub credential-shaped substrings (?key=…, Bearer …, AIza…/sk-…) from every
    # emitted record, including SDK tracebacks logged with exc_info (audit L12).
    from bibr.utils.redact import install_secret_scrubbing

    install_secret_scrubbing(*logging.getLogger().handlers)
    for installed in logging.getLogger().handlers:
        installed.addFilter(_ShowOnceFilter(*_REPEATED_ADVICE))
    # The same advice raised as a Python warning rather than a log record.
    warnings.filterwarnings("once", message=".*unauthenticated requests.*")
    if verbosity == 1:
        logging.getLogger("bibr").setLevel(logging.INFO)
    elif verbosity == 0:
        for name in _LIFECYCLE_LOGGERS:
            logging.getLogger(name).setLevel(logging.INFO)
        # Hugging Face's advice to set a token is not something a first run
        # needs to act on: anonymous downloads of the public models work.
        for installed in logging.getLogger().handlers:
            installed.addFilter(_DropFilter(*_REPEATED_ADVICE))
        # huggingface_hub prints through a handler of its own, which the filter
        # above never sees; the logger that emits the advice takes one too.
        logging.getLogger("huggingface_hub.utils._http").addFilter(_DropFilter(*_REPEATED_ADVICE))
        warnings.filterwarnings("ignore", message=".*unauthenticated requests.*")
        # torch prints this from its own import when the installed wheel and the
        # NVIDIA driver disagree; the device bibr then uses is reported by the
        # run summary and by ``bibr doctor``.
        warnings.filterwarnings("ignore", message="CUDA initialization", category=UserWarning)
    # Silence noisy 3rd-party HTTP/transport loggers even with -vv — they bury
    # our own messages under thousands of frame-level DEBUG lines.
    for name in (
        "httpcore",
        "httpx",
        "urllib3",
        "huggingface_hub",
        "filelock",
        "asyncio",
        "hf_xet",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)


class _LiveStderrHandler(logging.StreamHandler):
    """StreamHandler that resolves ``sys.stderr`` at emit time.

    The OCR progress bar (``RichProgress``) is a Rich ``Live`` display; while
    it is active Rich replaces ``sys.stderr`` with a proxy that reprints
    whole lines above the bar. A plain ``StreamHandler`` binds the stream
    object once at ``basicConfig`` time, so ``bibr.*`` INFO lines emitted
    while a bar is live — routine in streaming mode, where a window's back
    half overlaps a later window's OCR — would bypass the proxy and garble
    the bar. Resolving the stream per record routes them through the proxy
    exactly when a Live display is active; otherwise behavior is identical.
    """

    @property
    def stream(self):
        return sys.stderr

    @stream.setter
    def stream(self, value):
        # Always dynamic; ignore the base __init__'s assignment.
        pass


def _print_error(message: str) -> None:
    """Print a fatal CLI error as a styled one-liner on stderr."""
    from rich.console import Console

    _resolve("ui").error(Console(stderr=True), message)


def _suppress_progress_bars_if_not_tty() -> None:
    """Silence tqdm and HF Hub progress bars when output is being piped.

    Transformers / vllm-mlx / safetensors emit per-weight tqdm bars during
    model loading. In a TTY they redraw in place; redirected to a file or
    pipe they balloon to thousands of lines that drown out everything else.
    Set the env vars before any heavy import so per-instance ``tqdm``
    reads them on construction.
    """
    if sys.stderr.isatty():
        return
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")


# Signals the active ``_interrupt_on_termination`` has turned into an interrupt.
_received_signals: list[int] = []
# Set once the running command has nothing left to shut down.
_exit_at_once = threading.Event()


def _terminating_signal() -> int | None:
    """The SIGTERM or SIGHUP stopping the running command, if one arrived.

    ``bibr mcp`` exits with it as soon as its cleanup has run, since its stdio
    transport cannot finish unwinding while the client keeps stdin open.
    """
    return _received_signals[0] if _received_signals else None


def _exit_at_once_on_termination() -> None:
    """Make a later SIGTERM or SIGHUP end the running command at once.

    For ``bibr mcp`` once its cleanup has run: the session may have ended
    without one (the host stopped reading stdout) while the stdio transport
    still waits on a stdin the host keeps open, where an interrupt no longer
    reaches anything.
    """
    _exit_at_once.set()


def _exit_now(code: int) -> NoReturn:
    """Flush stdout and stderr, then exit without unwinding the interpreter."""
    try:
        for stream in (sys.stdout, sys.stderr):
            with contextlib.suppress(Exception):
                stream.flush()
    finally:
        os._exit(code)


@contextlib.contextmanager
def _interrupt_on_termination():
    """Make SIGTERM and SIGHUP take Ctrl-C's path while a command runs.

    Managed inference servers run in their own session, so a closed terminal
    or SSH session never sends them SIGHUP, and Python's default SIGTERM exits
    without running ``finally`` blocks: ``kill``, ``docker stop``, ``timeout``
    or an MCP host stopping ``bibr mcp`` left vLLM or llama.cpp holding VRAM
    and the port. Raising SIGINT reaches whatever handles Ctrl-C right then
    (KeyboardInterrupt, ``asyncio.run`` cancelling its main task, the batch
    runner's graceful stop), so the same shutdown paths run. An interrupt that
    began as one of these signals then exits 128 + its number; ``bibr batch``
    exits 130 for any interrupt, and ``bibr mcp`` exits from its lifespan once
    its cleanup has run.
    """
    received = _received_signals
    received.clear()
    _exit_at_once.clear()

    def handler(signum, _frame) -> None:
        received.append(signum)
        if _exit_at_once.is_set():
            _exit_now(128 + received[0])
        if callable(signal.getsignal(signal.SIGINT)):
            signal.raise_signal(signal.SIGINT)
        else:
            # SIGINT is ignored (a background job): interrupt directly.
            raise KeyboardInterrupt

    previous = {}
    if os.name == "posix" and threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGTERM, signal.SIGHUP):
            # Keep an inherited SIG_IGN (nohup) or an embedder's own handler.
            if signal.getsignal(signum) is signal.SIG_DFL:
                previous[signum] = signal.signal(signum, handler)
    try:
        yield
    except KeyboardInterrupt:
        if not received:
            raise
        sys.exit(128 + received[0])
    finally:
        received.clear()
        _exit_at_once.clear()
        for signum, old in previous.items():
            signal.signal(signum, old)


def main():
    """Entry point for ``bibr`` CLI command."""
    # serve runs under uvicorn, which installs, restores and
    # re-raise their own SIGINT/SIGTERM handlers.
    serving = len(sys.argv) >= 2 and sys.argv[1] == "serve"
    try:
        with contextlib.nullcontext() if serving else _interrupt_on_termination():
            _main()
    except BrokenPipeError:
        # Whatever read stdout has gone (``bibr chew paper.pdf | head``). Point
        # stdout at the null device so the interpreter's exit flush cannot raise
        # a second time, and leave the way a SIGPIPE-killed program does.
        with contextlib.suppress(Exception):
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(141 if os.name == "posix" else 1)


def _configure_output_streams_fast() -> None:
    """Keep status glyphs from aborting commands without eagerly importing rich."""
    ui_mod = globals().get("ui")
    if ui_mod is not None:
        ui_mod.configure_output_streams()
        return
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(errors="backslashreplace")


def _main():
    _configure_output_streams_fast()
    _suppress_progress_bars_if_not_tty()
    parser = _resolve("_build_parser")()

    # For delegated subcommands (setup, serve, demo), we need to intercept
    # before argparse consumes their flags. Check sys.argv manually.
    if len(sys.argv) >= 2 and sys.argv[1] in ("setup", "serve", "demo"):
        subcmd = sys.argv[1]
        # Remove our subcommand from argv so the delegate sees its own args
        sys.argv = [sys.argv[0]] + sys.argv[2:]

        try:
            if subcmd == "setup":
                from bibr.setup_wizard import main as setup_main

                setup_main()
            elif subcmd == "serve":
                from bibr.serve.app import main as serve_main

                serve_main()
            elif subcmd == "demo":
                from bibr.demo.server import main as demo_main

                demo_main()
        except ConfigurationError as e:
            _print_error(str(e))
            sys.exit(1)
        return

    args = parser.parse_args()

    if args.command is None:
        # Bare ``bibr``: the main parser's format_help() renders the designed
        # landing screen (brand header, command list, quick start).
        parser.print_help()
        sys.exit(0)

    _configure_logging(int(getattr(args, "verbose", 0) or 0))

    # A bad .env surfaces as ConfigurationError the moment any subcommand
    # touches Settings; convert it to a clean stderr message + exit 1 for every
    # path (chew catches it inside its own BibrError handler; doctor degrades it
    # into a failed check itself and never re-raises).
    try:
        if args.command == "chew":
            try:
                asyncio.run(_resolve("_run_process")(args))
            except KeyboardInterrupt:
                # Ctrl-C, or a SIGTERM/SIGHUP turned into one (which keeps its
                # own exit status): one line, not asyncio's chained tracebacks.
                _print_error("Interrupted.")
                signum = _terminating_signal()
                sys.exit(128 + signum if signum else 130)
            except BibrError as e:
                # Convert known bibr exceptions to a clean stderr message + exit 1.
                # Without this, users see a Python traceback for things like
                # "vllm-mlx not installed" or "OCR server unreachable" that we
                # already provide a clear message for.
                _print_error(str(e))
                sys.exit(1)
        elif args.command == "batch":
            from bibr.local.cli.batch import _run_batch

            try:
                sys.exit(_run_batch(args))
            except KeyboardInterrupt:
                # The executors already map an interrupt mid-run to 130; one
                # during discovery, planning, teardown or the closing table
                # rebuild exits 130 too, not 128 + the signal or a traceback.
                from bibr.batch.runner import EXIT_INTERRUPTED

                sys.exit(EXIT_INTERRUPTED)
            except BibrError as e:
                _print_error(str(e))
                sys.exit(1)
            except ValueError as e:
                # ``Chewer`` preflight: missing LLM credentials surface as ValueError.
                _print_error(str(e))
                sys.exit(1)
        elif args.command == "doctor":
            _resolve("_run_doctor")()
        elif args.command == "models":
            from bibr.local.cli.models import run_models

            try:
                sys.exit(run_models(args))
            except KeyboardInterrupt:  # what is here stays; the next try goes on from there
                _print_error("Interrupted.")
                signum = _terminating_signal()
                sys.exit(128 + signum if signum else 130)
        elif args.command == "ref-model":
            from pathlib import Path

            from bibr.local.ref_model import download

            try:
                print(str(download(Path(args.output))))
            except BibrError as e:
                _print_error(str(e))
                sys.exit(1)
        elif args.command == "inspect":
            from bibr.local.inspect import run_inspect

            paper_id = getattr(args, "paper_id", None)
            if paper_id is not None:
                sys.exit(run_inspect(args.json_file, paper_id=paper_id))
            sys.exit(run_inspect(args.json_file))
        elif args.command == "pack":
            from bibr.local.cli.pack import run_pack

            sys.exit(run_pack(args))
        elif args.command == "tables":
            from bibr.local.cli.tables import run_tables

            sys.exit(run_tables(args))
        elif args.command == "export-json":
            from bibr.local.cli.export_json import run_export_json

            sys.exit(run_export_json(args))
        elif args.command == "references":
            from bibr.local.cli.references import run_references

            sys.exit(run_references(args))
        elif args.command == "statistics":
            from bibr.local.cli.statistics_csv import run_statistics

            sys.exit(run_statistics(args))
        elif args.command == "mcp":
            try:
                from bibr.mcp_server import run_mcp
            except ModuleNotFoundError as e:
                if e.name and e.name.split(".")[0] == "mcp":
                    _print_error(
                        "bibr mcp requires the optional 'mcp' dependency — install it "
                        "with: uv tool install 'bibr[mcp]' "
                        "(in a source checkout: uv sync --extra mcp)."
                    )
                    sys.exit(1)
                raise
            try:
                sys.exit(run_mcp(args))
            except BibrError as e:
                _print_error(str(e))
                sys.exit(1)
            # No ``except ValueError`` here: run_mcp turns the build-time
            # ValueError (a bad option or --allow-dir) into ConfigurationError, so a
            # ValueError escaping the server session keeps its traceback.
        elif args.command == "preset":
            # Pull the preset subparser out of argparse's tree so ``bibr preset``
            # (no subcommand) can render its help via the standard argparse path
            # instead of a hand-rolled usage line.
            preset_parser = None
            for action in parser._actions:  # noqa: SLF001
                if isinstance(action, argparse._SubParsersAction):  # noqa: SLF001
                    preset_parser = action.choices.get("preset")
                    break
            _resolve("_run_preset")(args, parser=preset_parser)
        elif args.command == "config":
            # Pull the config subparser out of argparse's tree so ``bibr config``
            # (no subcommand) can render its help via the standard argparse path
            # instead of a hand-rolled usage line (mirrors ``bibr preset`` above).
            config_parser = None
            for action in parser._actions:  # noqa: SLF001
                if isinstance(action, argparse._SubParsersAction):  # noqa: SLF001
                    config_parser = action.choices.get("config")
                    break
            from bibr.config_cli import run_config_command

            sys.exit(run_config_command(args, parser=config_parser))
        else:
            parser.print_help()
            sys.exit(1)
    except ConfigurationError as e:
        _print_error(str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
