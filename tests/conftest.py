import copy
import importlib.util
import ipaddress
import logging
import os
import socket
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Load no dotenv file at all. Real env vars outrank dotenv in pydantic-settings,
# so the pins below were already safe from a developer's ``.env`` — but every
# setting they do *not* pin (OCR_BACKEND, LLM_MODEL, SERVE_*, ...) was read
# straight out of ./.env or ~/.bibr/.env, so a local .env silently changed what
# the suite asserted (and individual tests had started working around it by
# chdir-ing to a tmp_path and faking Path.home). One switch covers every
# settings model, since _BibrSettings.__init__ resolves the chain centrally.
# Tests that exercise the chain itself delenv this; tests that want a specific
# file still pass ``_env_file=``.
os.environ["BIBR_ENV_FILE"] = ""

# Set default environment variables for tests
os.environ["REDIS_URL"] = "memory://"
os.environ["REDIS_PASSWORD"] = "test-redis-password"
os.environ["GOOGLE_API_KEY"] = "test-google-key"
os.environ["LLM_PROVIDER"] = "google"
os.environ["LLM_BACKEND"] = "cloud"
# Production default is "standard" (local models, no LLM); pinned to "auto"
# here alongside GOOGLE_API_KEY so existing unit/smoke tests exercise the XL
# (LLM) pipeline path. Mode-default tests clear PIPELINE_MODE first.
os.environ["PIPELINE_MODE"] = "auto"
os.environ["LLM_INSTRUCTOR_MODE"] = ""
os.environ["ENVIRONMENT"] = "development"
os.environ["LLM_TRACK_USAGE"] = "false"
# Keep unit tests hermetic from a developer's real resolver .env. Individual
# resolver tests opt in explicitly via monkeypatch.
os.environ["BIBR_RESOLVER_URL"] = ""
os.environ["BIBR_RESOLVER_ENRICH"] = "false"
os.environ["BIBR_RESOLVER_AUTHORITATIVE"] = "false"
# Production default is "ner" (local parser); pinned to "llm" here so the test
# suite doesn't pull the ModernBERT-CRF checkpoint. See
# test_config.test_ref_strategy_defaults_are_local for the real default.
os.environ["REF_PARSE_STRATEGY"] = "llm"
# Production default is "geom" (local geometry segmenter); pinned to "llm" here
# so the suite doesn't fetch the remote geom HF artifact. Tests that assert
# the real default delenv this first; geom tests set it explicitly.
os.environ["REF_SEG_STRATEGY"] = "llm"
# Production default is the published paper classifier; disabled here so extract
# tests don't pull the HF snapshot. Classifier-path tests opt in via monkeypatch;
# test_config.test_paper_classifier_defaults_to_published_model asserts the real
# default after delenv.
os.environ["ML_PAPER_CLASSIFIER_MODEL_ID"] = ""
# Keep section-classifier tests offline for the same reason. Tests for the
# trained path opt in explicitly; config-default tests clear this override.
os.environ["ML_SECTION_CLASSIFIER_MODEL_ID"] = ""
# Production default is the published front-role bundle; disabled here so
# front-matter tests don't pull the HF snapshot. Tests for the model path build
# their own FrontRolePredictions or point at a local bundle.
os.environ["ML_FRONT_ROLE_MODEL_ID"] = ""
# Production defaults since 0.9.0 are the published geometry line tagger, text
# reference segmenter and statement tagger; disabled here for the same reason.
# Tests of those models point at local bundles, and the config-default tests
# read the field defaults.
os.environ["REF_GEOM_TAGGER_MODEL_ID"] = ""
os.environ["REF_TEXT_SEG_MODEL_ID"] = ""
os.environ["ML_STATEMENT_TAGGER_MODEL_ID"] = ""
# Production default is "auto" (probe the Hub for a model's ONNX bundle, else
# torch). Pinned to "torch" here so constructing a detector/classifier in a
# test never makes a network round-trip; ONNX-runtime tests set ML_RUNTIME (or
# a settings override) explicitly and point at local bundles.
os.environ["ML_RUNTIME"] = "torch"
# Never inherit a developer's local resolver service from ``.env``. Tests that
# exercise resolver routing pass an explicit client and opt into authoritative
# mode with monkeypatch; all other tests should remain offline and hermetic.
os.environ["BIBR_RESOLVER_URL"] = ""
os.environ["BIBR_RESOLVER_ENRICH"] = "false"
os.environ["BIBR_RESOLVER_AUTHORITATIVE"] = "false"


# ---------------------------------------------------------------------------
# Guard: never let a test signal process group 0 or 1.
#
# The managed-server shutdown paths call ``os.killpg(proc.pid, ...)``. A test
# that fakes the process with a bare ``MagicMock`` gets ``pid`` back as a mock,
# and ``os.killpg`` coerces it through ``__index__`` — which MagicMock answers
# with 1. The result is ``killpg(1, SIGTERM)``: a SIGTERM to init's process
# group. On a developer machine that is EPERM and invisible; on a CI runner it
# terminates the runner agent mid-suite ("The runner has received a shutdown
# signal"), which is how this went unnoticed for weeks.
#
# pgid 0 (our own group) is equally fatal, so both are refused loudly. A test
# exercising a shutdown path must either patch ``os.killpg`` in the module under
# test or give the fake process a plausible integer pid.
# ---------------------------------------------------------------------------
# Windows has no process-group signalling API. Keep it absent there so
# tests exercise the real platform surface; Unix-backend tests mock it explicitly.
_real_killpg = getattr(os, "killpg", None)


def _guarded_killpg(pgid, sig):
    try:
        target = pgid.__index__()
    except (AttributeError, TypeError):
        target = pgid
    if isinstance(target, int) and target <= 1:
        raise RuntimeError(
            f"os.killpg({target!r}, {sig!r}) blocked: signalling process group "
            f"{target} would hit init (1) or this test session (0). The process "
            "under test is almost certainly a mock whose .pid is not a real pid — "
            "patch os.killpg in the module under test, or set a plausible int pid."
        )
    return _real_killpg(pgid, sig)


if _real_killpg is not None:
    os.killpg = _guarded_killpg


@pytest.fixture(autouse=True)
def _killpg_guard():
    """Reinstate the guard if a test replaced ``os.killpg`` without restoring it."""
    yield
    if _real_killpg is not None and getattr(os, "killpg", None) is not _guarded_killpg:
        os.killpg = _guarded_killpg


# ---------------------------------------------------------------------------
# Guard: never let a test install packages into the environment running it.
#
# ``bibr setup`` installs extras for real: in a source checkout
# ``SetupWizard._install_selected_extras`` runs ``uv sync --inexact
# --extra=ml`` against the checkout's ``.venv``. Wizard tests that reached it
# unmocked installed torch partway through any run in a core-only venv —
# including CI's core-install job, which checks torch is absent only before
# the suite starts — while a full ``--extra all`` env skipped that branch and
# hid it. A test exercising an install path must stub ``subprocess.run`` in
# the module under test.
# ---------------------------------------------------------------------------
_real_subprocess_run = subprocess.run


def _changes_environment(args) -> bool:
    """True for the uv/pip commands that install into or remove from an env."""
    if isinstance(args, str):
        argv = args.split()
    elif isinstance(args, (bytes, os.PathLike)):
        argv = [os.fsdecode(args)]
    else:
        argv = [os.fsdecode(arg) for arg in args]
    if not argv:
        return False
    tool = Path(argv[0]).name.lower().removesuffix(".exe")
    rest = argv[1:]
    if rest[:2] == ["-m", "pip"]:
        tool, rest = "pip", rest[2:]
    words = [arg for arg in rest if not arg.startswith("-")]
    if tool == "uv":
        return words[:1] in (["sync"], ["add"], ["remove"]) or words[:2] in (
            ["pip", "install"],
            ["pip", "uninstall"],
            ["pip", "sync"],
        )
    return tool in ("pip", "pip3") and words[:1] in (["install"], ["uninstall"])


def _guarded_run(*popenargs, **kwargs):
    args = popenargs[0] if popenargs else kwargs.get("args", ())
    if _changes_environment(args):
        # pytest.fail raises a BaseException, so no ``except Exception`` in the
        # code under test can swallow it and let the test pass.
        pytest.fail(
            f"subprocess.run({args!r}) blocked: it would install into the "
            "environment running the tests. Stub subprocess.run in the module "
            "under test, or keep the test off the install path."
        )
    return _real_subprocess_run(*popenargs, **kwargs)


@pytest.fixture(autouse=True)
def _package_install_guard(monkeypatch):
    """Tests that stub ``subprocess.run`` themselves replace this for their duration."""
    monkeypatch.setattr(subprocess, "run", _guarded_run)


@pytest.fixture(autouse=True)
def _pin_cuda_probe_for_platform_tests(monkeypatch):
    """The automatic Linux OCR chain now asks the hardware before listing
    ``paddle-vllm``. Tests that pin ``sys.platform`` to linux were written
    against the old unconditional chain, so pin a roomy GPU here; tests that
    exercise the CPU-only / small-GPU paths patch the probe themselves.

    The managed vLLM servers' card (``_managed_gpu_vram_gb``, which reads
    ``CUDA_VISIBLE_DEVICES``) follows whatever a test pins ``_cuda_vram_gb``
    to, so the suite never sizes shares from the host's own GPU. The compute
    capability reads as unknown (routing as before the guard), so the host's
    card never decides between vLLM and llama.cpp; tests of the guard pin it."""
    from bibr.ocr import registry

    monkeypatch.setattr(registry, "_cuda_vram_gb", lambda: 24.0)
    monkeypatch.setattr(registry, "_managed_gpu_vram_gb", lambda: registry._cuda_vram_gb())
    monkeypatch.setattr(registry, "_nvidia_compute_capability", lambda: None)


@pytest.fixture(autouse=True)
def _no_llama_server_for_setup(monkeypatch):
    """``bibr setup`` looks on PATH for a CUDA llama.cpp server on a 10–11 GB
    card (``bibr.setup_wizard._probe_llama_server``) and runs its LLM and OCR
    there when one qualifies. Pin it to none found, so the host's PATH never
    changes a recommendation; tests of that pick pin it themselves."""
    monkeypatch.setattr("bibr.setup_wizard._probe_llama_server", lambda: (None, None))


@pytest.fixture(autouse=True)
def _no_live_gpu_memory_reading(monkeypatch):
    """Keep the suite off the host GPU's free memory.

    The managed vLLM LLM server sizes its share from ``managed_gpu_memory``
    (None keeps the configured share), and a bare ORT ``cudaError`` counts as
    out-of-memory only on a nearly full card or after a recent recognised
    out-of-memory failure, which ``bibr.utils.gpu_oom`` remembers per process.
    Tests that exercise either patch them back themselves.
    """
    from bibr.ocr import registry
    from bibr.utils import gpu_oom

    monkeypatch.setattr(registry, "managed_gpu_memory", lambda: None)
    monkeypatch.setattr(gpu_oom, "_last_oom_at", None)


@pytest.fixture(autouse=True)
def _skip_installed_onnxruntime_builds_check(monkeypatch):
    """Keep ``get_ort_providers()``'s installed-builds check off the test venv.

    It reads the installed distributions and warns, once per process, when
    ``onnxruntime`` and ``onnxruntime-gpu`` are both installed and the CPU
    build loads. In a venv with the ``gpu`` extra, the first test to mock a
    CPU-only onnxruntime would log that warning. Mark it checked;
    tests/test_onnx_providers_builds.py resets it with stubbed metadata.
    """
    monkeypatch.setattr("bibr.utils.onnx_providers._gpu_build_shadowed", False)


#: Where the stub below puts pinned registry builds; nothing is created there.
FAKE_PINNED_HF_CACHE = "/nonexistent-hf-cache"


def _fake_pinned_download(repo_id, files, revision, cache_dir):
    snapshot = (
        Path(cache_dir or FAKE_PINNED_HF_CACHE)
        / f"models--{repo_id.replace('/', '--')}"
        / "snapshots"
        / revision
    )
    return [str(snapshot / name) for name in files]


@pytest.fixture(autouse=True)
def _no_question_to_the_hub(monkeypatch):
    """Before a vLLM or SGLang server starts, bibr asks whether Hugging Face answers.

    It always does here. tests/local/test_servers_without_hub.py patches the answer.
    """
    monkeypatch.setattr("bibr.utils.hf_cache.hub_answers", lambda: True)


@pytest.fixture(autouse=True)
def _no_pinned_build_downloads(monkeypatch, request):
    """Pinned registry builds resolve to paths in a fake Hugging Face cache.

    A managed llama.cpp or MLX server given a registry build pinned to a Hub
    commit downloads it before launching (``bibr.local.hub_pins``). Unit tests
    get its would-be cache path instead of a download, and the real HF cache
    is not read. Opt-in ``slow`` tests launch real servers and keep the real
    download; tests/local/test_hub_pins.py restores the real functions.
    """
    if request.node.get_closest_marker("slow") is not None:
        return
    from bibr.local import hub_pins

    monkeypatch.setattr(hub_pins, "_cached_file", lambda *args, **kwargs: None)
    monkeypatch.setattr(hub_pins, "_download_files", _fake_pinned_download)


@pytest.fixture(autouse=True)
def _front_tagger_bundle_present(monkeypatch, tmp_path_factory):
    """Keep ``bibr chew`` and ``bibr batch`` in standard mode off the Hub.

    Before a standard run starts, the CLI resolves the front-matter tagger's bundle
    (``bibr.local.cli.run_config._preflight_front_tagger``), which downloads it
    on a first run. Tests that run those commands with a fake pipeline get a
    path that is never opened; tests of the check replace this themselves."""
    monkeypatch.setattr(
        "bibr.local.cli.run_config._front_tagger_bundle",
        lambda model_id, revision: Path("front-tagger-bundle-for-tests") / "onnx",
    )


def _module_absent(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is None
    except ImportError:  # a missing parent package
        return True


# Instructor provider prefixes whose SDK is an extra, and the SDK's module.
_EXTRA_SDK_PROVIDERS = {"google/": "google.genai", "anthropic/": "anthropic"}
_ABSENT_SDK_PROVIDERS = tuple(
    prefix for prefix, module in _EXTRA_SDK_PROVIDERS.items() if _module_absent(module)
)


@pytest.fixture(autouse=True)
def _cloud_sdks_count_as_installed(monkeypatch, request):
    """Let the cloud-SDK extra check pass in every test that does not test it.

    The Google and Anthropic SDKs are extras (``bibr.clients.sdk_extras``), and a
    provider, the dry run, doctor and the cloud OCR backends refuse to start
    without them. Most tests that reach those paths replace the client or never
    call it, so they run in the core-only environment too: there, where an SDK is
    really absent, ``instructor.from_provider`` for its provider returns a
    stand-in client (credential checks build one without calling it), and a test
    that replaces ``from_provider`` itself still wins. A test that needs the real
    SDK skips without it; a test of the check itself takes
    ``@pytest.mark.real_cloud_sdks``."""
    if request.node.get_closest_marker("real_cloud_sdks") is not None:
        return
    monkeypatch.setattr("bibr.clients.sdk_extras.missing_packages", lambda extra: [])
    if not _ABSENT_SDK_PROVIDERS:
        return
    import instructor

    real_from_provider = instructor.from_provider

    def from_provider(model, *args, **kwargs):
        if isinstance(model, str) and model.startswith(_ABSENT_SDK_PROVIDERS):
            return MagicMock(name=f"instructor client for {model} (SDK not installed)")
        return real_from_provider(model, *args, **kwargs)

    monkeypatch.setattr(instructor, "from_provider", from_provider)


@pytest.fixture(autouse=True)
def _no_llm_server_context_probe(monkeypatch):
    """Keep ``LLMClient`` from asking an ``LLM_BASE_URL`` server for its
    context window before the first call. Tests that point a client at a
    made-up or loopback URL and stub the call would otherwise send real GETs
    there; tests/clients/test_server_context.py drives the probe itself."""

    async def no_probe(settings, *, transport=None):
        return None

    monkeypatch.setattr("bibr.clients.server_context.probe_server_context", no_probe)


# ---------------------------------------------------------------------------
# Isolation: the process-global Settings must not leak between tests.
#
# ``Settings`` (bibr/config.py) is a process-global singleton whose nested
# sections are pydantic v2 models. Pydantic records every attribute assignment
# in ``model_fields_set``, and ``monkeypatch.setattr`` undoes itself with
# another assignment — so the field stays marked "user-set" after the test.
# About 15 production sites read ``model_fields_set`` as "the user explicitly
# set this" (llama_cpp.py, local/llm.py, ocr/registry.py, ...), which made the
# suite pass only in one file order (x-tests-1). Snapshot every section's
# values, ``model_fields_set`` and private attributes before each test and
# restore them in place afterwards (in place, so modules holding a section
# reference keep seeing the same object).
# ---------------------------------------------------------------------------


def _snapshot_settings():
    from pydantic import BaseModel

    from bibr.config import Settings

    inst = object.__getattribute__(Settings, "_instance")
    if inst is None:
        # The test would construct the singleton on first touch and any
        # pollution would then have no baseline to restore to. Construct it
        # now (once per session — later tests reuse the instance) so every
        # test starts from, and returns to, the same state. A failure here
        # means the pinned test env itself is invalid; fall back to no
        # snapshot rather than erroring the whole suite at setup.
        try:
            inst = Settings._get()
        except Exception:
            return None
    saved_sections = {}
    for name in type(inst).model_fields:
        value = getattr(inst, name, None)
        if isinstance(value, BaseModel):
            saved_sections[name] = (
                set(value.model_fields_set),
                value.model_copy(deep=True),
            )
    return {
        "fields_set": set(inst.model_fields_set),
        "extras": copy.deepcopy(inst.__pydantic_extra__),
        "private": copy.deepcopy(inst.__pydantic_private__),
        "root_values": {
            name: copy.deepcopy(getattr(inst, name, None))
            for name in type(inst).model_fields
            if name not in saved_sections
        },
        "sections": saved_sections,
    }


def _restore_settings(saved) -> None:
    from pydantic import BaseModel

    from bibr.config import Settings

    inst = object.__getattribute__(Settings, "_instance")
    if inst is None or saved is None:
        return
    for name, (fields_set, snapshot) in saved["sections"].items():
        current = getattr(inst, name, None)
        if isinstance(current, BaseModel) and type(current) is type(snapshot):
            for field in type(snapshot).model_fields:
                setattr(current, field, getattr(snapshot, field))
            current.model_fields_set.clear()
            current.model_fields_set.update(fields_set)
            if current.__pydantic_private__ is not None and snapshot.__pydantic_private__:
                current.__pydantic_private__.clear()
                current.__pydantic_private__.update(copy.deepcopy(snapshot.__pydantic_private__))
        else:
            setattr(inst, name, snapshot)
    for name, value in saved["root_values"].items():
        setattr(inst, name, value)
    inst.model_fields_set.clear()
    inst.model_fields_set.update(saved["fields_set"])
    if inst.__pydantic_extra__ is not None:
        inst.__pydantic_extra__.clear()
        if saved["extras"]:
            inst.__pydantic_extra__.update(saved["extras"])
    if inst.__pydantic_private__ is not None and saved["private"] is not None:
        inst.__pydantic_private__.clear()
        inst.__pydantic_private__.update(saved["private"])


@pytest.fixture
def fresh_ref_models(monkeypatch):
    """Keep model cache tests independent of previously loaded models and failures."""
    from bibr.extract import ref_models

    monkeypatch.setattr(ref_models, "_LOADED", {})
    monkeypatch.setattr(ref_models, "_GEOM_LOAD_FAILED_KEY", None)


@pytest.fixture(autouse=True)
def _isolate_global_settings(monkeypatch):
    """Each test sees pristine global Settings; its mutations die with it.

    Takes ``monkeypatch`` (the same function-scoped instance the test uses)
    so teardown can undo the test's attribute swaps *before* restoring the
    snapshot: ``monkeypatch`` undoes itself with another assignment, which
    pydantic records in ``model_fields_set`` — restoring first and letting
    the undo run afterwards would re-mark every touched field as user-set.
    ``MonkeyPatch.undo()`` is idempotent, so the later automatic teardown is
    a no-op.
    """
    saved = _snapshot_settings()
    yield
    monkeypatch.undo()
    _restore_settings(saved)


# ---------------------------------------------------------------------------
# Isolation: CLI-invoked logging must not leak between tests.
#
# ``bibr chew``/``doctor`` run ``logging.basicConfig`` and pin
# ``bibr.local``/``bibr.pipeline``/``bibr.structure``/``bibr.extract`` to
# INFO. Tests calling ``main()`` left those levels (and root handlers) set,
# which broke the serve log-level test whenever it ran afterwards (x-tests-9
# — not a production bug: ``bibr serve`` dispatches before that setup runs).
# Snapshot the root handlers/level and every existing logger's level, and
# reset any logger created mid-test to NOTSET afterwards.
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _restore_logging_state():
    import _pytest.logging

    root = logging.getLogger()
    before_handlers = list(root.handlers)
    before_level = root.level
    before_levels = {
        name: logger.level
        for name, logger in logging.Logger.manager.loggerDict.items()
        if isinstance(logger, logging.Logger)
    }
    yield
    for handler in root.handlers[:]:
        if handler not in before_handlers and not isinstance(
            handler, _pytest.logging.LogCaptureHandler
        ):
            root.removeHandler(handler)
    root.setLevel(before_level)
    for name, logger in logging.Logger.manager.loggerDict.items():
        if not isinstance(logger, logging.Logger):
            continue
        if name in before_levels:
            logger.setLevel(before_levels[name])
        else:
            logger.setLevel(logging.NOTSET)


# ---------------------------------------------------------------------------
# Guard: unit tests must not open non-loopback sockets.
#
# Three classifier tests used to POST header text to Google's API (conftest's
# ``test-google-key``) and pass only because the call failed; offline they
# each burned ~20 s of retry/backoff (x-tests-2). Those tests now stub the LLM
# tier. This guard sits next to the killpg/subprocess guards so the next leak
# fails loudly instead of slowing the suite or exfiltrating fixture text.
# Loopback stays open (serve TestClients, the wedged-Redis probe, spawned
# LitServe workers all talk to 127.0.0.1); Unix sockets are untouched.
# ---------------------------------------------------------------------------

_LOOPBACK_NAMES = frozenset({"localhost", "ip6-localhost", "ip6-loopback"})


def _is_loopback_host(host) -> bool:
    if host is None:
        return True
    if isinstance(host, bytes):
        try:
            host = host.decode("ascii")
        except (UnicodeDecodeError, AttributeError):
            return False
    if not isinstance(host, str):
        return False
    if not host or host in _LOOPBACK_NAMES:
        return True
    try:
        addr = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return False
    return addr.is_loopback or addr.is_unspecified


def _guarded_connect(real_connect):
    def connect(self, address, *args, **kwargs):
        if self.family not in (socket.AF_INET, socket.AF_INET6):
            return real_connect(self, address, *args, **kwargs)
        host = address[0] if isinstance(address, tuple) else address
        if not _is_loopback_host(host):
            pytest.fail(
                f"socket.connect({address!r}) blocked: unit tests must not open "
                "non-loopback sockets. Stub the client (or the module's LLM tier) "
                "instead of letting the call reach the network."
            )
        return real_connect(self, address, *args, **kwargs)

    return connect


def _guarded_create_connection(real_create_connection):
    def create_connection(address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) else address
        if not _is_loopback_host(host):
            pytest.fail(
                f"socket.create_connection({address!r}) blocked: unit tests must not "
                "open non-loopback sockets. Stub the client instead."
            )
        return real_create_connection(address, *args, **kwargs)

    return create_connection


def _guarded_connect_ex(real_connect_ex):
    def connect_ex(self, address, *args, **kwargs):
        if self.family not in (socket.AF_INET, socket.AF_INET6):
            return real_connect_ex(self, address, *args, **kwargs)
        host = address[0] if isinstance(address, tuple) else address
        if not _is_loopback_host(host):
            pytest.fail(
                f"socket.connect_ex({address!r}) blocked: unit tests must not open "
                "non-loopback sockets. Stub the client instead."
            )
        return real_connect_ex(self, address, *args, **kwargs)

    return connect_ex


def _guarded_gethostbyname(real_gethostbyname):
    def gethostbyname(host, *args, **kwargs):
        if isinstance(host, str) and host not in _LOOPBACK_NAMES:
            try:
                ipaddress.ip_address(host.split("%", 1)[0])
            except ValueError:
                pytest.fail(
                    f"socket.gethostbyname({host!r}) blocked: unit tests must not "
                    "resolve external names. Stub the client instead."
                )
        return real_gethostbyname(host, *args, **kwargs)

    return gethostbyname


def _guarded_getaddrinfo(real_getaddrinfo):
    def getaddrinfo(host, *args, **kwargs):
        if isinstance(host, str) and host not in _LOOPBACK_NAMES:
            try:
                ipaddress.ip_address(host.split("%", 1)[0])
            except ValueError:
                pytest.fail(
                    f"socket.getaddrinfo({host!r}) blocked: unit tests must not "
                    "resolve external names. Stub the client instead."
                )
        return real_getaddrinfo(host, *args, **kwargs)

    return getaddrinfo


@pytest.fixture(autouse=True)
def _block_non_loopback_sockets(monkeypatch, request):
    """Fail any test that tries a real non-loopback connect or DNS lookup.

    Tests marked ``network`` opt out: the live/API tests exist precisely to
    reach the network (gated on env vars/keys and marked slow), so the
    guard would break the runs it is meant to protect.
    """
    if request.node.get_closest_marker("network") is None:
        monkeypatch.setattr(socket.socket, "connect", _guarded_connect(socket.socket.connect))
        monkeypatch.setattr(
            socket.socket, "connect_ex", _guarded_connect_ex(socket.socket.connect_ex)
        )
        monkeypatch.setattr(
            socket, "create_connection", _guarded_create_connection(socket.create_connection)
        )
        monkeypatch.setattr(socket, "getaddrinfo", _guarded_getaddrinfo(socket.getaddrinfo))
        monkeypatch.setattr(socket, "gethostbyname", _guarded_gethostbyname(socket.gethostbyname))


@pytest.fixture(autouse=True)
def _no_pinned_cache_lookups(monkeypatch, request):
    """A file cached at a pinned commit is not served from the developer's real HF cache.

    ``hf_download_or_cached`` returns a file the cache holds at a full commit
    hash without asking the Hub (``bibr.utils.hf_cache``). Unit tests stub the
    download to see what is fetched, so a hit in the real cache would hide it
    and make the result depend on the machine. tests/test_hf_cache.py restores
    the real lookup against a cache it builds.
    """
    if request.node.get_closest_marker("slow") is not None:
        return
    monkeypatch.setattr("bibr.utils.hf_cache.cached_at_pinned_revision", lambda *args: None)
