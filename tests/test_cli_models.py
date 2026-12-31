"""``bibr models``: which models this setup uses, and fetching them before a paper needs them."""

from __future__ import annotations

import sys

import pytest

from bibr.config import GlobalSettings
from bibr.exceptions import ConfigurationError
from bibr.local import cli
from bibr.local.cli import dry_run
from bibr.pipeline.resources import ResourceManager
from bibr.utils import hf_cache, model_overrides

# What the suite blanks or changes so that no test downloads a model (tests/conftest.py).
_SUITE_SETTINGS = (
    "REF_PARSE_STRATEGY",
    "REF_SEG_STRATEGY",
    "ML_PAPER_CLASSIFIER_MODEL_ID",
    "ML_SECTION_CLASSIFIER_MODEL_ID",
    "ML_FRONT_ROLE_MODEL_ID",
    "ML_STATEMENT_TAGGER_MODEL_ID",
    "REF_GEOM_TAGGER_MODEL_ID",
    "REF_TEXT_SEG_MODEL_ID",
    "PIPELINE_MODE",
)


@pytest.fixture()
def cached(monkeypatch):
    """A core install without a graphics card: the Hub repositories its cache holds, none yet."""
    for name in _SUITE_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ML_RUNTIME", "auto")
    monkeypatch.setattr("bibr.config.Settings", GlobalSettings())
    repos: set[str] = set()
    monkeypatch.setattr(
        dry_run,
        "_hf_cache_status",
        lambda repo_id, **_kw: "cached" if repo_id in repos else "will download (~90 MB)",
    )
    monkeypatch.setattr(hf_cache, "hub_offline", lambda: False)
    return repos


@pytest.fixture()
def loaders(cached, monkeypatch):
    """Every loader of the real run, fetching into *cached* and nothing else."""
    from bibr.config import Settings

    asked: list[str] = []

    def fetch(name: str, repo_id: str | None):
        asked.append(name)
        assert repo_id
        cached.add(repo_id)
        return object()

    monkeypatch.setattr(
        model_overrides,
        "load_model_override",
        lambda settings, env, **_kw: fetch(env, model_overrides.setting_value(settings, env)[0]),
    )
    for method, repo_id in (
        ("ensure_layout", Settings.layout.onnx_model_id),
        ("ensure_segmenter", Settings.WTPSPLIT_MODEL),
        ("ensure_formula_mfr", Settings.ocr.formula_specialist_model_id),
        ("ensure_table_tsr", Settings.ocr.table_specialist_model_id),
    ):
        monkeypatch.setattr(ResourceManager, method, lambda self, m=method, r=repo_id: fetch(m, r))
    return asked


@pytest.fixture()
def pages_read(monkeypatch):
    """The ``bibr chew`` runs that a download starts, none of them run."""
    runs: list = []

    async def run(args):
        runs.append(args)

    monkeypatch.setattr(cli, "_run_process", run)
    return runs


def _bibr(*argv: str) -> int:
    sys.argv = ["bibr", *argv]
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    return stopped.value.code or 0


@pytest.fixture(autouse=True)
def _argv(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["bibr"])
    monkeypatch.setenv("COLUMNS", "200")


def test_it_lists_what_is_missing_and_how_to_fetch_it(cached, capsys):
    cached.add("scienceverse/bibr-layout-onnx")

    assert _bibr("models") == 0

    out = capsys.readouterr().out
    lines = {
        line.split("  ")[1].strip(): line for line in out.splitlines() if "scienceverse/" in line
    }
    assert "✓" in next(line for name, line in lines.items() if "layout" in name)
    assert "↓" in next(line for name, line in lines.items() if "ref parser" in name)
    assert "Only some papers need these" in out
    assert "12 of 13 models are missing (about 1.1 GB)" in out
    assert "bibr models download" in out


def test_it_says_when_every_model_is_here(cached, monkeypatch, capsys):
    monkeypatch.setattr(dry_run, "_hf_cache_status", lambda repo_id, **_kw: "cached")

    assert _bibr("models") == 0

    out = capsys.readouterr().out
    assert "All 13 models are on this computer" in out
    assert "bibr config set --global HF_HUB_OFFLINE true" in " ".join(out.split())
    assert "bibr models download" not in out


def test_the_list_promises_no_download_in_offline_mode(cached, monkeypatch, capsys):
    monkeypatch.setattr(hf_cache, "hub_offline", lambda: True)

    assert _bibr("models") == 0

    out = capsys.readouterr().out
    assert "13 of 13 models are missing" in out
    assert "HF_HUB_OFFLINE is set. Turn it off once and run: bibr models download" in out
    assert "when a paper first needs it" not in out


def test_download_says_first_how_much_it_fetches(cached, loaders, pages_read, capsys):
    cached.add("scienceverse/bibr-layout-onnx")

    _bibr("models", "download")
    _bibr("models", "download")

    first, again = capsys.readouterr().out.split("on this computer.", 1)
    assert "Fetching 12 models (about 1.1 GB), and opening each of the 13 once." in first
    assert first.index("Fetching") < first.index("✓")
    assert "Every model is here. Opening each of the 13 once." in again


def test_download_loads_every_model_the_way_a_run_does(cached, loaders, pages_read, capsys):
    assert _bibr("models", "download") == 0

    assert "All 13 models are on this computer" in capsys.readouterr().out
    assert len(loaders) == len(set(loaders)) == 13
    # The PDF's own text needs no OCR model, so no page has to be read for one.
    assert pages_read == []


def test_download_opens_the_models_that_are_here_too(cached, loaders, pages_read):
    """An interrupted download can leave a model in the cache without its tokenizer."""
    from bibr.config import Settings

    cached.update({Settings.layout.onnx_model_id, Settings.NER_PARSER_CKPT})

    assert _bibr("models", "download") == 0

    assert len(loaders) == 13


def test_download_names_the_model_it_could_not_fetch(
    cached, loaders, pages_read, monkeypatch, capsys
):
    fetch = model_overrides.load_model_override

    def broken(settings, env, **kwargs):
        if env == "NER_PARSER_CKPT":
            raise ConfigurationError("the Hub did not answer")
        return fetch(settings, env, **kwargs)

    monkeypatch.setattr(model_overrides, "load_model_override", broken)

    assert _bibr("models", "download") == 1

    out = capsys.readouterr().out
    assert "ref parser (ner)" in out
    assert "the Hub did not answer" in out
    assert "All 13" not in out
    # The others are here, so the next try has less to fetch.
    assert "1 of 13 models is missing" in out


def test_download_does_not_trust_a_loader_that_only_warned(
    cached, loaders, pages_read, monkeypatch, capsys
):
    """The table reader logs a failed download and returns nothing."""
    monkeypatch.setattr(ResourceManager, "ensure_table_tsr", lambda self: None)

    assert _bibr("models", "download") == 1

    assert "table specialist" in capsys.readouterr().out.split("1 of 13")[0]


def test_download_in_offline_mode_says_so_and_loads_nothing(cached, loaders, monkeypatch, capsys):
    monkeypatch.setattr(hf_cache, "hub_offline", lambda: True)

    assert _bibr("models", "download") == 1

    assert "HF_HUB_OFFLINE" in capsys.readouterr().out
    assert loaders == []


def test_with_ocr_the_models_of_ordinary_pdfs_count_too(cached, loaders, pages_read, capsys):
    """Who prepares a computer for scans reads other papers on it as well, and those use the
    table and the formula reader, which a run with OCR does without."""
    assert _bibr("models", "--ocr", "glm-llama") == 0

    out = capsys.readouterr().out
    ordinary, with_ocr = out.split("Also with --ocr glm-llama")
    assert "table specialist" in ordinary
    assert "formula specialist" in ordinary
    assert "OCR weights" in with_ocr and "OCR weights" not in ordinary
    assert "14 of 14 models are missing" in with_ocr
    assert "bibr models download --ocr glm-llama" in with_ocr

    _bibr("models", "download", "--ocr", "glm-llama")

    assert {"ensure_table_tsr", "ensure_formula_mfr"} <= set(loaders)
    assert len(loaders) == len(set(loaders)) == 13
    assert len(pages_read) == 1


def test_the_model_that_reads_scans_comes_from_reading_one_page(
    cached, loaders, pages_read, monkeypatch
):
    from bibr.config import Settings

    async def run(args):
        pages_read.append(args)
        cached.add(Settings.ocr.llama_cpp_model)

    monkeypatch.setattr(cli, "_run_process", run)

    assert _bibr("models", "download", "--ocr", "glm-llama") == 0

    (page,) = pages_read
    assert (page.sample, page.pages, page.ocr) == (True, "1", "glm-llama")
    assert page.no_crossref
    # One page has no reference list, and a warning about that would only worry people.
    assert page.refs == "off"


def test_download_does_not_call_a_reader_ready_that_did_not_start(
    cached, loaders, pages_read, monkeypatch, capsys
):
    """The weights can be here while the program that runs them is missing or has no memory."""
    from bibr.config import Settings

    async def run(args):
        cached.add(Settings.ocr.llama_cpp_model)
        raise SystemExit(1)

    monkeypatch.setattr(cli, "_run_process", run)

    assert _bibr("models", "download", "--ocr", "glm-llama") == 1

    out = " ".join(capsys.readouterr().out.split())
    assert "All 14 models are on this computer, but the sample page could not be read." in out
    assert "The message above says why" in out
    assert "To work without internet from now on" not in out


def test_download_never_asks_a_cloud_language_model(cached, loaders, pages_read, monkeypatch):
    """bibr XL with a cloud model has nothing more to fetch than its OCR model."""
    _bibr("models", "download", "--xl", "--ocr", "glm-llama")

    (page,) = pages_read
    assert page.standard
    assert page.llm is None


def test_a_mistyped_action_is_named(capsys):
    assert _bibr("models", "donwload") == 2

    assert "Did you mean 'download'?" in capsys.readouterr().err


def test_models_reports_damaged_model_instead_of_all_ready(cached, monkeypatch, capsys):
    monkeypatch.setattr(
        dry_run,
        "_hf_cache_status",
        lambda repo_id, **_kw: (
            "damaged (model.onnx: truncated ONNX file)" if "layout" in repo_id else "cached"
        ),
    )

    assert _bibr("models") == 0

    out = capsys.readouterr().out
    assert "All 13 models are on this computer" not in out
    assert "1 of 13 models is damaged" in out
    assert "layout (PP-DocLayout)" in out


def test_offline_models_download_opens_cached_models_and_fails_on_corrupt_loader(
    cached, loaders, monkeypatch, capsys
):
    """Offline `bibr models download` must actually open cached models so same-size corruption
    or missing tokenizers fail instead of returning exit 0 untouched."""
    monkeypatch.setattr(hf_cache, "hub_offline", lambda: True)
    monkeypatch.setattr(dry_run, "_hf_cache_status", lambda repo_id, **_kw: "cached")

    # All cached and healthy -> opens all 13 loaders and succeeds.
    assert _bibr("models", "download") == 0
    assert len(loaders) == 13
    assert "All 13 models are on this computer" in capsys.readouterr().out

    # One cached model fails to load (e.g. same-size corrupt weights) -> exits 1, never prints All ready.
    loaders.clear()
    real_override = model_overrides.load_model_override

    def corrupt_parser(settings, env, **kwargs):
        if env == "NER_PARSER_CKPT":
            raise RuntimeError("corrupt ONNX graph")
        return real_override(settings, env, **kwargs)

    monkeypatch.setattr(model_overrides, "load_model_override", corrupt_parser)
    assert _bibr("models", "download") == 1
    out = capsys.readouterr().out
    assert "corrupt ONNX graph" in out
    assert "All 13 models are on this computer" not in out


def test_online_models_download_does_not_claim_all_ready_when_a_loader_fails(
    cached, loaders, pages_read, monkeypatch, capsys
):
    """When files exist on disk (not missing) but a loader fails, never print 'All N models are on this computer'."""
    monkeypatch.setattr(dry_run, "_hf_cache_status", lambda repo_id, **_kw: "cached")
    monkeypatch.setattr(ResourceManager, "ensure_table_tsr", lambda self: None)

    assert _bibr("models", "download") == 1
    out = capsys.readouterr().out
    assert "All 13 models are on this computer" not in out
    assert "could not be opened" in out


def test_doctor_warns_when_a_cached_model_is_damaged(monkeypatch):
    from bibr.local.cli import doctor

    rows = [
        (
            "layout (PP-DocLayout)",
            "scienceverse/bibr-layout-onnx",
            "damaged (model.onnx: empty file)",
        ),
        ("sentence segmenter", "scienceverse/bibr-sat-6l-sm-v31", "cached"),
    ]
    monkeypatch.setattr("bibr.local.cli.models.setup_rows", lambda: rows)
    monkeypatch.setattr("bibr.utils.hf_cache.hub_offline", lambda: True)
    ok_lines: list[str] = []
    warn_lines: list[tuple[str, str]] = []

    doctor._check_models_here(ok_lines.append, lambda msg, hint="": warn_lines.append((msg, hint)))

    assert ok_lines == []
    assert len(warn_lines) == 1
    assert "1 of 2 models is damaged" in warn_lines[0][0]


def test_refetch_damaged_files_uses_hf_download_and_respects_cache_revision_and_containment(
    tmp_path, monkeypatch
):
    """Repair re-fetches exact snapshot files via hf_hub_download(force_download=True)
    in the selected cache/revision, never deleting external sentinels or touching
    unrelated revisions or the wrong cache."""
    import json
    from pathlib import Path
    from types import SimpleNamespace

    import huggingface_hub.constants
    from rich.console import Console

    from bibr.config import Settings
    from bibr.local.cli import models
    from bibr.local.llm_models import REGISTRY, variant_revision

    default_hub = tmp_path / "default_hub"
    custom_hub = tmp_path / "custom_rapid_hub"
    sentinel = tmp_path / "external_sentinel.safetensors"
    sentinel.write_bytes(b"do-not-delete")
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(default_hub))
    monkeypatch.setattr(Settings.rapid_mlx, "hf_hub_cache", str(custom_hub))
    monkeypatch.setattr(Settings.rapid_mlx, "hf_home", None)

    # 1. Ordinary classifier with shared hub/blobs store repairs in default_hub (not custom_hub).
    cls_repo = "scienceverse/bibr-front-role-v2"
    cls_pinned = "4" * 40
    other_rev = "9" * 40
    store = default_hub / "blobs" / "11" / ("1" * 64)
    model_dir = default_hub / "models--scienceverse--bibr-front-role-v2"
    snap = model_dir / "snapshots" / cls_pinned
    other_snap = model_dir / "snapshots" / other_rev
    for folder in (store.parent, model_dir / "blobs", snap, other_snap):
        folder.mkdir(parents=True)
    store.write_bytes(b"PK\x03\x04 cut off")
    (model_dir / "blobs" / "etag").symlink_to(Path("../../blobs/11") / store.name)
    (snap / "front_role.npz").symlink_to("../../blobs/etag")
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": str(sentinel)}}), encoding="utf-8"
    )
    (other_snap / "front_role.npz").write_bytes(b"damaged-in-other-rev")

    # 2. Pinned Rapid-MLX build repairs in custom_hub without touching default_hub.
    mlx_repo = "scienceverse/bibr-extract-qwen35-4b-mlx-8bit"
    mlx_variant = next(v for m in REGISTRY for v in m.variants if v.hf_id == mlx_repo)
    mlx_rev = variant_revision(mlx_variant)
    assert mlx_rev is not None
    mlx_snap = custom_hub / f"models--{mlx_repo.replace('/', '--')}" / "snapshots" / mlx_rev
    mlx_snap.mkdir(parents=True)
    (mlx_snap / "model.safetensors").write_bytes(b"cut")
    default_mlx_snap = (
        default_hub / f"models--{mlx_repo.replace('/', '--')}" / "snapshots" / mlx_rev
    )
    default_mlx_snap.mkdir(parents=True)
    (default_mlx_snap / "model.safetensors").write_bytes(b"default-cache-bytes")

    monkeypatch.setattr(
        dry_run, "_pinned_commit", lambda repo: cls_pinned if repo == cls_repo else None
    )

    asked: list[tuple[str, str, str, str, bool]] = []

    def fake_download(repo_id, filename, *, revision, cache_dir, force_download=False):
        asked.append((repo_id, filename, revision, cache_dir, force_download))
        return str(snap / filename)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    cfg = SimpleNamespace(llm_backend="rapid-mlx", ocr_backend="text-layer")

    models._refetch_damaged_files(
        [
            ("front-role classifier", cls_repo, "damaged (front_role.npz: corrupt)"),
            ("LLM weights", mlx_repo, "damaged (model.safetensors: truncated)"),
        ],
        cfg,
        Console(),
    )

    assert set(asked) == {
        (cls_repo, "front_role.npz", cls_pinned, str(default_hub), True),
        (cls_repo, "model.safetensors.index.json", cls_pinned, str(default_hub), True),
        (mlx_repo, "model.safetensors", mlx_rev, str(custom_hub), True),
    }
    assert sentinel.read_bytes() == b"do-not-delete"
    assert (other_snap / "front_role.npz").read_bytes() == b"damaged-in-other-rev"
    assert (default_mlx_snap / "model.safetensors").read_bytes() == b"default-cache-bytes"


def test_offline_models_download_verifies_served_models_via_page_check(monkeypatch, capsys):
    """Offline `bibr models download` must not claim ready when a served OCR/LLM model fails."""
    from bibr.local.cli import models

    monkeypatch.setattr(hf_cache, "hub_offline", lambda: True)
    monkeypatch.setattr(
        models,
        "_rows",
        lambda _cfg: ([("OCR weights", "mlx-community/PaddleOCR-VL-1.8-8bit", "cached")], []),
    )
    page_calls: list[tuple[list[str], bool]] = []

    def fake_read_page(_cfg, labels, _console, *, offline=False):
        page_calls.append((list(labels), offline))
        return False

    monkeypatch.setattr(models, "_read_a_page", fake_read_page)

    assert _bibr("models", "download", "--ocr", "paddle-mlx-vlm") == 1
    assert page_calls == [(["OCR weights"], True)]
    out = capsys.readouterr().out
    assert "sample page could not be read" in out


def test_doctor_paddle_status_fails_when_model_cache_is_damaged(monkeypatch):
    from bibr.local.cli import doctor

    monkeypatch.setattr("importlib.util.find_spec", lambda _name: object())
    monkeypatch.setattr(
        dry_run,
        "_hf_cache_status",
        lambda _model, **_kw: "damaged (model.safetensors: truncated)",
    )

    ok_mlx, msg_mlx = doctor._paddle_mlx_vlm_status("mlx-community/PaddleOCR-VL-1.8-8bit")
    ok_vllm, msg_vllm = doctor._paddle_vllm_status("PaddlePaddle/PaddleOCR-VL-1.5")

    assert ok_mlx is False and "damaged" in msg_mlx
    assert ok_vllm is False and "damaged" in msg_vllm
