"""Contract tests for the Hugging Face Gradio SDK Space under ``spaces/huggingface/``."""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import shutil
from fnmatch import fnmatch
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from bibr.ocr.table_tsr import TSR_MODEL_FILE

ROOT = Path(__file__).parents[1]
SPACE_DIR = ROOT / "spaces" / "huggingface"
SYNC_SCRIPT = ROOT / "scripts" / "ci" / "sync_hf_space.py"


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_sync_module() -> ModuleType:
    return _load_module("sync_hf_space", SYNC_SCRIPT)


def _readme_front_matter() -> dict:
    text = (SPACE_DIR / "README.md").read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n", text, flags=re.DOTALL)
    assert match is not None, "spaces/huggingface/README.md must start with YAML front-matter"
    return yaml.safe_load(match.group(1))


def test_space_readme_has_valid_gradio_zerogpu_front_matter():
    meta = _readme_front_matter()

    assert meta["sdk"] == "gradio"
    assert str(meta["sdk_version"]).startswith("6.")
    assert str(meta["python_version"]) == "3.12"
    assert meta["app_file"] == "app.py"
    assert meta["license"] == "agpl-3.0"
    valid_colors = {"red", "yellow", "green", "blue", "indigo", "purple", "pink", "gray"}
    assert meta["colorFrom"] in valid_colors
    assert meta["colorTo"] in valid_colors
    assert len(meta["short_description"]) <= 60
    assert isinstance(meta["models"], list) and meta["models"]
    assert all(m.startswith("scienceverse/") for m in meta["models"])


def test_space_requirements_matches_release_sync_workflow():
    text = (SPACE_DIR / "requirements.txt").read_text(encoding="utf-8")
    # Release sync workflow stamps this exact line.
    assert len(re.findall(r"^bibr\[demo\].*$", text, flags=re.MULTILINE)) == 1


def test_space_app_imports_spaces_first_and_sets_public_hardening():
    src = (SPACE_DIR / "app.py").read_text(encoding="utf-8")
    ast.parse(src, filename="spaces/huggingface/app.py")

    # ZeroGPU requires ``import spaces`` before any ML/CUDA/Gradio import.
    assert src.index("import spaces") < src.index("import gradio")
    assert src.index("import spaces") < src.index("from bibr.demo.local_app")
    assert "SPACES_ZERO_GPU" in src
    assert "onnxruntime-gpu[cuda,cudnn]" in src
    assert "prefetch_standard_models" in src
    # huggingface_hub reads HF_HUB_OFFLINE once, on import: setting it after the
    # prefetch would only look like an offline runtime.
    assert 'os.environ["HF_HUB_OFFLINE"]' not in src
    for setting in (
        '"PIPELINE_MODE": "standard"',
        '"ML_RUNTIME": "onnx"',
        '"PIPELINE_MEMORY_MODE": "balanced"',
        '"GRADIO_ANALYTICS_ENABLED": "False"',
        '"DEMO_PUBLIC_NOTICE": "true"',
        '"DEMO_MAX_FILE_SIZE_MB": "10"',
        '"DEMO_MAX_PAGES": "50"',
        '"DEMO_CACHE_TTL_SECONDS": "300"',
        '"DEMO_QUEUE_MAX_SIZE": "16"',
        '"DEMO_ZEROGPU_DURATION": "120"',
        '"DEMO_WARMUP": "false" if zerogpu else "background"',
    ):
        assert setting in src, f"Missing expected Space setting in app.py: {setting}"


_SPACE_ENV = (
    "PIPELINE_MODE",
    "ML_RUNTIME",
    "PIPELINE_MEMORY_MODE",
    "HF_XET_HIGH_PERFORMANCE",
    "GRADIO_ANALYTICS_ENABLED",
    "DEMO_PUBLIC_NOTICE",
    "DEMO_MAX_FILE_SIZE_MB",
    "DEMO_MAX_PAGES",
    "DEMO_CACHE_TTL_SECONDS",
    "DEMO_QUEUE_MAX_SIZE",
    "DEMO_ZEROGPU",
    "DEMO_ZEROGPU_DURATION",
    "DEMO_WARMUP",
    "SPACES_ZERO_GPU",
)


@pytest.fixture
def _clean_space_env(monkeypatch):
    """Ensure Space defaults mutated directly on ``os.environ`` never leak across tests."""
    saved = {name: os.environ.get(name) for name in _SPACE_ENV}
    for name in _SPACE_ENV:
        monkeypatch.delenv(name, raising=False)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@pytest.mark.usefixtures("_clean_space_env")
@pytest.mark.parametrize(
    ("hardware", "asked", "has_spaces", "route"),
    [
        # ZeroGPU hardware alone keeps the warm CPU pipeline: ZeroGPU reloads
        # every model in a new worker for each request.
        ("1", None, True, False),
        ("1", "false", True, False),
        ("1", "true", True, True),
        # Asked for, but the Space has no ZeroGPU to run it on.
        (None, "true", True, False),
        ("1", "true", False, False),
        (None, None, False, False),
    ],
)
def test_space_app_runs_on_the_cpu_unless_zerogpu_is_asked_for(
    monkeypatch, tmp_path, hardware, asked, has_spaces, route
):
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "gradio"))
    if hardware is not None:
        monkeypatch.setenv("SPACES_ZERO_GPU", hardware)
    if asked is not None:
        monkeypatch.setenv("DEMO_ZEROGPU", asked)
    app = _load_module("bibr_space_app", SPACE_DIR / "app.py")
    monkeypatch.setattr(app, "spaces", object() if has_spaces else None)

    assert app._zerogpu_route() is route
    temp_dir = app._configure_space_defaults(zerogpu=route)

    assert temp_dir == tmp_path / "gradio" and temp_dir.is_dir()
    # The library reads these two: the CPU route warms the models in the background,
    # and the ZeroGPU route must not load any in that process.
    assert app.os.environ["DEMO_ZEROGPU"] == ("true" if route else "false")
    assert app.os.environ["DEMO_WARMUP"] == ("false" if route else "background")
    assert app.os.environ["PIPELINE_MODE"] == "standard"


@pytest.mark.usefixtures("_clean_space_env")
def test_space_app_keeps_an_operators_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "gradio"))
    monkeypatch.setenv("DEMO_MAX_PAGES", "20")
    monkeypatch.setenv("DEMO_WARMUP", "false")
    app = _load_module("bibr_space_app", SPACE_DIR / "app.py")

    app._configure_space_defaults(zerogpu=False)

    assert app.os.environ["DEMO_MAX_PAGES"] == "20"
    assert app.os.environ["DEMO_WARMUP"] == "false"
    assert app.os.environ["DEMO_MAX_FILE_SIZE_MB"] == "10"


@pytest.mark.usefixtures("_clean_space_env")
def test_space_app_caps_the_malloc_arenas_before_it_builds_the_demo(monkeypatch, tmp_path):
    pytest.importorskip("gradio")
    import logging
    import runpy
    from unittest.mock import MagicMock

    import bibr.demo.local_app as local_app
    from bibr.utils import heap

    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "gradio"))
    monkeypatch.setenv("DEMO_CACHE_TTL_SECONDS", "0")  # no sweeper thread
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # no model prefetch
    # The script sets this logger's level: put it back afterwards.
    monkeypatch.setattr(logging.getLogger("bibr.demo.local_app"), "level", logging.NOTSET)
    demo = MagicMock(warm_up_seconds=None, warmup_done=None)
    steps: list[str] = []
    monkeypatch.setattr(heap, "limit_arenas_for_batch", lambda: steps.append("cap"))
    monkeypatch.setattr(local_app, "create_local_demo", lambda **_kw: steps.append("build") or demo)
    runpy.run_path(str(SPACE_DIR / "app.py"), run_name="__main__")

    assert steps == ["cap", "build"]


@pytest.fixture
def shipped_model_pins(monkeypatch):
    """Drop the test suite's model overrides, so settings name the models bibr ships."""
    for name in list(os.environ):
        if name.endswith(("_MODEL_ID", "_REVISION", "_CKPT")) or name == "WTPSPLIT_MODEL":
            monkeypatch.delenv(name)


@pytest.mark.usefixtures("shipped_model_pins")
def test_space_preloads_the_files_bibr_pins():
    """``preload_from_hub`` names Standard models at the commits bibr pins.

    Hugging Face downloads these files while it builds the Space's image, and
    refuses a Space that lists more than 10 repositories ("preload models
    limited to 10"), so the smallest ones are left to the start-up check. After
    a model pin moves, put the new commit (and file names, if they changed) in
    spaces/huggingface/README.md; ``python prefetch_models.py --print-preload``
    in that folder prints the list.
    """
    from bibr.config import GlobalSettings
    from bibr.segmenter_base import resolve_wtpsplit_model

    prefetch = _load_module("bibr_space_prefetch", SPACE_DIR / "prefetch_models.py")
    entries = _readme_front_matter()["preload_from_hub"]
    assert len(entries) <= prefetch.PRELOAD_LIMIT == 10

    preloaded: dict[str, tuple[set[str], str]] = {}
    for entry in entries:
        repo, files, commit = entry.split(" ")
        assert re.fullmatch(r"[0-9a-f]{40}", commit), entry
        preloaded[repo] = (set(files.split(",")), commit)

    settings = GlobalSettings()
    pinned = {
        repo: (rev, patterns) for repo, rev, patterns in prefetch.standard_model_files(settings)
    }
    segmenter = resolve_wtpsplit_model(settings.WTPSPLIT_MODEL)
    pinned[segmenter.repo_id] = (segmenter.revision, ("config.json", "model_optimized.onnx"))

    assert set(preloaded) <= set(pinned)
    # The two largest downloads, 1.1 GB of the 2.9 GB, are in the image.
    assert "scienceverse/bibr-section-classifier-v7-mmbert-small" in preloaded
    assert segmenter.repo_id in preloaded
    for repo, (files, commit) in preloaded.items():
        revision, patterns = pinned[repo]
        assert commit == revision, (
            f"spaces/huggingface/README.md preloads {repo} at {commit}; bibr pins {revision}"
        )
        if patterns:
            unexpected = {f for f in files if not any(fnmatch(f, p) for p in patterns)}
            assert not unexpected, f"{repo}: bibr does not load {sorted(unexpected)}"
            if not any("*" in p for p in patterns):
                assert files == set(patterns)


@pytest.mark.usefixtures("shipped_model_pins")
def test_space_prefetch_names_only_the_files_standard_mode_loads():
    prefetch = _load_module("bibr_space_prefetch", SPACE_DIR / "prefetch_models.py")
    specs = {repo: patterns for repo, _rev, patterns in prefetch.standard_model_files()}

    # The classifier repos keep 0.6 GB and 1.2 GB of PyTorch weights beside the
    # ONNX bundle the runtime opens, and the table repo several versions of its model.
    assert specs["scienceverse/bibr-section-classifier-v7-mmbert-small"] == ("onnx/*",)
    assert specs["scienceverse/bibr-paper-classifier"] == ("onnx/*",)
    assert specs["scienceverse/bibr-ae3-tl"] == (TSR_MODEL_FILE,)
    assert all(revision for _repo, revision, _patterns in prefetch.standard_model_files())
    assert (
        prefetch._repo_of_snapshot(
            "/cache/hub/models--facebookAI--xlm-roberta-base/snapshots/e73636d4f797dec63c30"
        )
        == "facebookAI/xlm-roberta-base"
    )


def test_space_preload_list_keeps_the_largest_repositories(tmp_path):
    prefetch = _load_module("bibr_space_prefetch", SPACE_DIR / "prefetch_models.py")
    snapshots = {}
    for index in range(12):
        snapshot = tmp_path / f"models--org--m{index}" / "snapshots" / f"{index:040x}"
        (snapshot / "onnx").mkdir(parents=True)
        (snapshot / "onnx" / "model.onnx").write_bytes(b"x" * (index + 1))
        snapshots[f"org/m{index}"] = str(snapshot)

    lines = prefetch.preload_from_hub_lines(snapshots)

    assert len(lines) == prefetch.PRELOAD_LIMIT
    assert lines[0] == f"org/m11 onnx/model.onnx {11:040x}"
    assert not any(line.startswith(("org/m0 ", "org/m1 ")) for line in lines)


def test_space_prefetch_script_parses_and_stays_cuda_free():
    src = (SPACE_DIR / "prefetch_models.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="spaces/huggingface/prefetch_models.py")
    assert "GlobalSettings" in src
    assert "materialize_hub_snapshot" in src
    # Prefetching runs before @spaces.GPU on ZeroGPU, so it must not import CUDA runtimes.
    imported = {
        node.names[0].name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import)
    } | {
        (node.module or "").split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    assert "torch" not in imported
    assert "onnxruntime" not in imported


def test_sync_script_resolves_latest_stable_pypi_version(monkeypatch):
    mod = _load_sync_module()

    monkeypatch.setattr(
        mod,
        "_fetch_https_json",
        lambda _url, timeout=15.0: {"info": {"version": "0.9.6"}, "releases": {}},
    )
    assert mod.latest_stable_pypi_version() == "0.9.6"

    # When the latest upload is a pre-release, pick the newest stable X.Y.Z release.
    monkeypatch.setattr(
        mod,
        "_fetch_https_json",
        lambda _url, timeout=15.0: {
            "info": {"version": "0.10.0rc1"},
            "releases": {
                "0.9.5": [{"filename": "bibr-0.9.5.whl"}],
                "0.9.10": [{"filename": "bibr-0.9.10.whl"}],
                "0.10.0rc1": [{"filename": "bibr-0.10.0rc1.whl"}],
                "0.9.11": [],  # empty / yanked release ignored
            },
        },
    )
    assert mod.latest_stable_pypi_version() == "0.9.10"


@pytest.mark.parametrize("url", ["http://pypi.org/pypi/bibr/json", "file:///etc/hostname", "pypi"])
def test_sync_script_fetches_https_only(url):
    mod = _load_sync_module()
    with pytest.raises(ValueError, match="Expected https:// URL"):
        mod._fetch_https_json(url)


@pytest.mark.parametrize("old_version", ["0.9.5", "0.9.6", "0.9.10"])
def test_sync_script_waits_for_the_release_the_space_needs(monkeypatch, capsys, old_version):
    # A 0.9.x release lacks defer_warmup and the controls that limit the public demo.
    mod = _load_sync_module()
    uploads = []
    monkeypatch.setattr(mod, "sync_space", lambda **kwargs: uploads.append(kwargs))
    monkeypatch.setattr(
        mod, "_fetch_https_json", lambda _url, timeout=15.0: {"info": {"version": old_version}}
    )

    with pytest.raises(mod.ReleaseTooOldError, match=r"needs 0\.10\.0 or newer"):
        mod.resolve_bibr_spec("")
    assert mod.main(["--source-dir", str(SPACE_DIR)]) == 0
    assert uploads == []
    assert "Skipping the Space sync" in capsys.readouterr().out

    # Explicit pins older than 0.10.0 are rejected rather than staging a broken Space.
    with pytest.raises(mod.ReleaseTooOldError, match=r"needs 0\.10\.0 or newer"):
        mod.resolve_bibr_spec(f"bibr[demo]=={old_version}")
    assert (
        mod.main(["--source-dir", str(SPACE_DIR), "--bibr-spec", f"bibr[demo]=={old_version}"]) == 1
    )
    assert uploads == []
    assert "0.10.0 or newer" in capsys.readouterr().err

    # Compatible explicit pins and new enough PyPI releases sync cleanly.
    assert mod.main(["--source-dir", str(SPACE_DIR), "--bibr-spec", "bibr[demo]==0.10.0"]) == 0
    monkeypatch.setattr(
        mod, "_fetch_https_json", lambda _url, timeout=15.0: {"info": {"version": "0.10.0"}}
    )
    assert mod.main(["--source-dir", str(SPACE_DIR)]) == 0
    assert [u["bibr_spec"] for u in uploads] == ["bibr[demo]==0.10.0", "bibr[demo]==0.10.0"]


@pytest.mark.parametrize(
    "old_spec",
    [
        "bibr[demo]==v0.9.6",
        "bibr[demo]==0.9.*",
        "bibr[demo]<0.10",
        "bibr[demo]<=0.9.9",
        "bibr[demo]~=0.9.0",
        "bibr[demo]>=0.9.0",
        "bibr[demo]==0.10.0a1",
        "bibr[demo]",
    ],
)
def test_sync_script_rejects_all_specifier_forms_allowing_pre_010(old_spec):
    mod = _load_sync_module()
    with pytest.raises(mod.ReleaseTooOldError, match=r"0\.10\.0 or newer"):
        mod.resolve_bibr_spec(old_spec)


@pytest.mark.parametrize(
    "valid_spec",
    [
        "bibr[demo]==0.10.0",
        "bibr[demo]==v0.10.0",
        "bibr[demo]>=0.10.0",
        "bibr[demo]>=0.10.0,<1.0",
        "bibr[demo]~=0.10.0",
    ],
)
def test_sync_script_accepts_valid_010_plus_specifiers(valid_spec):
    mod = _load_sync_module()
    assert mod.resolve_bibr_spec(valid_spec) == valid_spec


@pytest.mark.parametrize("bad", ['bibr[demo]=="1"', "bibr[demo]\nevil", "bibr[demo]==$VER"])
def test_sync_script_rejects_unsafe_specs(bad):
    mod = _load_sync_module()
    with pytest.raises(ValueError, match="unsafe"):
        mod.resolve_bibr_spec(bad)


def test_sync_script_stages_requirements_without_mutating_source(tmp_path):
    mod = _load_sync_module()
    original_reqs = (SPACE_DIR / "requirements.txt").read_text(encoding="utf-8")

    staged = mod.stage_space(SPACE_DIR, tmp_path / "stage", bibr_spec="bibr[demo]==0.10.0")

    staged_lines = (staged / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert "bibr[demo]==0.10.0" in staged_lines
    assert "tokenizers>=0.21.0,<1" in staged_lines
    assert (SPACE_DIR / "requirements.txt").read_text(encoding="utf-8") == original_reqs
    assert (staged / "app.py").is_file()
    assert (staged / "README.md").is_file()
    assert (staged / "prefetch_models.py").is_file()


def test_sync_script_leaves_bytecode_caches_out_of_the_space(tmp_path):
    # Importing app.py in a test run writes spaces/huggingface/__pycache__.
    mod = _load_sync_module()
    source = tmp_path / "scaffold"
    shutil.copytree(SPACE_DIR, source, ignore=shutil.ignore_patterns("__pycache__"))
    (source / "__pycache__").mkdir()
    (source / "__pycache__" / "app.cpython-313.pyc").write_bytes(b"\0")

    staged = mod.stage_space(source, tmp_path / "stage", bibr_spec="bibr[demo]==0.10.0")

    assert sorted(path.name for path in staged.iterdir()) == [
        "README.md",
        "app.py",
        "prefetch_models.py",
        "requirements.txt",
    ]


def test_sync_script_dry_run_and_validation():
    mod = _load_sync_module()
    with pytest.raises(ValueError, match="Invalid Hugging Face Space repo"):
        mod.sync_space(
            source_dir=SPACE_DIR,
            space_repo="bad repo/name",
            bibr_spec="bibr[demo]==0.10.0",
            token="",
            dry_run=True,
        )
    with pytest.raises(ValueError, match="HF_TOKEN"):
        mod.sync_space(
            source_dir=SPACE_DIR,
            space_repo="thesanogoeffect/bibr",
            bibr_spec="bibr[demo]==0.10.0",
            token="",
        )
    # Dry run succeeds without a token or network access.
    assert (
        mod.main(
            [
                "--source-dir",
                str(SPACE_DIR),
                "--space-repo",
                "thesanogoeffect/bibr",
                "--bibr-spec",
                "bibr[demo]==0.10.0",
                "--dry-run",
            ]
        )
        == 0
    )


def test_release_workflow_syncs_hf_space_after_stable_pypi_publish():
    release = yaml.safe_load((ROOT / ".github" / "workflows" / "release.yml").read_text("utf-8"))
    job = release["jobs"]["sync-hf-space"]

    assert set(job["needs"]) == {"validate", "publish-pypi"}
    cond = " ".join(job["if"].split())
    assert "github.event_name == 'push'" in cond
    assert "startsWith(github.ref, 'refs/tags/v')" in cond
    assert "needs.validate.outputs.prerelease == 'false'" in cond
    assert "needs.publish-pypi.result == 'success'" in cond
    assert "vars.PUBLISH_HF_SPACE == 'true'" in cond
    assert job["environment"]["name"] == "huggingface-space"
    assert job["environment"]["url"] == "https://huggingface.co/spaces/thesanogoeffect/bibr"
    assert "secrets" not in job
