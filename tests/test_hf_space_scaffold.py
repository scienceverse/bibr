"""Contract tests for the Hugging Face Gradio SDK Space under ``spaces/huggingface/``."""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import re
from pathlib import Path
from types import ModuleType

import pytest
import yaml

ROOT = Path(__file__).parents[1]
SPACE_DIR = ROOT / "spaces" / "huggingface"
SYNC_SCRIPT = ROOT / "scripts" / "ci" / "sync_hf_space.py"


def _load_sync_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sync_hf_space", SYNC_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_space_readme_has_valid_gradio_zerogpu_front_matter():
    text = (SPACE_DIR / "README.md").read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n", text, flags=re.DOTALL)
    assert match is not None, "spaces/huggingface/README.md must start with YAML front-matter"
    meta = yaml.safe_load(match.group(1))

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
    assert 'os.environ["HF_HUB_OFFLINE"] = "1"' in src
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
        '"DEMO_ZEROGPU_DURATION": "60"',
    ):
        assert setting in src, f"Missing expected Space setting in app.py: {setting}"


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

    def fake_urlopen(payload):
        class _Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

        return lambda _req, timeout=15.0: _Resp(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(
        mod.urllib.request,
        "urlopen",
        fake_urlopen({"info": {"version": "0.9.6"}, "releases": {}}),
    )
    assert mod.latest_stable_pypi_version() == "0.9.6"

    # When the latest upload is a pre-release, pick the newest stable X.Y.Z release.
    monkeypatch.setattr(
        mod.urllib.request,
        "urlopen",
        fake_urlopen(
            {
                "info": {"version": "0.10.0rc1"},
                "releases": {
                    "0.9.5": [{"filename": "bibr-0.9.5.whl"}],
                    "0.9.10": [{"filename": "bibr-0.9.10.whl"}],
                    "0.10.0rc1": [{"filename": "bibr-0.10.0rc1.whl"}],
                    "0.9.11": [],  # empty / yanked release ignored
                },
            }
        ),
    )
    assert mod.latest_stable_pypi_version() == "0.9.10"


@pytest.mark.parametrize("bad", ['bibr[demo]=="1"', "bibr[demo]\nevil", "bibr[demo]==$VER"])
def test_sync_script_rejects_unsafe_specs(bad):
    mod = _load_sync_module()
    with pytest.raises(ValueError, match="unsafe"):
        mod.resolve_bibr_spec(bad)


def test_sync_script_stages_requirements_without_mutating_source(tmp_path):
    mod = _load_sync_module()
    original_reqs = (SPACE_DIR / "requirements.txt").read_text(encoding="utf-8")

    staged = mod.stage_space(SPACE_DIR, tmp_path / "stage", bibr_spec="bibr[demo]==0.9.6")

    staged_lines = (staged / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert "bibr[demo]==0.9.6" in staged_lines
    assert "tokenizers>=0.21.0,<1" in staged_lines
    assert (SPACE_DIR / "requirements.txt").read_text(encoding="utf-8") == original_reqs
    assert (staged / "app.py").is_file()
    assert (staged / "README.md").is_file()
    assert (staged / "prefetch_models.py").is_file()


def test_sync_script_dry_run_and_validation():
    mod = _load_sync_module()
    with pytest.raises(ValueError, match="Invalid Hugging Face Space repo"):
        mod.sync_space(
            source_dir=SPACE_DIR,
            space_repo="bad repo/name",
            bibr_spec="bibr[demo]==0.9.6",
            token="",
            dry_run=True,
        )
    with pytest.raises(ValueError, match="HF_TOKEN"):
        mod.sync_space(
            source_dir=SPACE_DIR,
            space_repo="thesanogoeffect/bibr",
            bibr_spec="bibr[demo]==0.9.6",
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
                "bibr[demo]==0.9.6",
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
