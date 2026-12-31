"""Tests for ``bibr chew --dry-run``.

``--dry-run`` resolves and prints the full run plan, then exits 0 with no
network calls and no model loads. The guard tests below patch every heavy
entry point a real run would touch (``LocalPipeline`` construction, httpx
client construction, and huggingface_hub download calls) to raise, proving
dry-run never reaches them — the collision-guard reuse test proves it still
composes correctly with Task 3's guards (they run *before* the dry-run
branch, so a colliding batch still hard-errors instead of previewing).
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _no_ocr_runtime_blocker(monkeypatch):
    """Keep the plan tests independent of the host's OCR runtimes.

    The dry-run blocker list includes the OCR runtime preflight, which fails
    where no automatic runtime can start (the Windows chain is llama.cpp
    only, and CI has no llama-server). No test here is about that blocker.
    """
    monkeypatch.setattr("bibr.local.cli.dry_run._preflight_ocr_runtime", lambda config: None)


def _pdf_bytes() -> bytes:
    return b"%PDF-1.4\n%dry-run fixture\n"


class _ForbiddenPipeline:
    """Stand-in for ``LocalPipeline`` that blows up if ever constructed."""

    def __init__(self, *args, **kwargs):
        raise AssertionError("dry-run must not construct LocalPipeline")


def _neutralize_local_rapid_mlx_env(monkeypatch) -> None:
    """Keep cache-rendering tests independent of a developer's local .env."""
    from bibr.config import Settings

    monkeypatch.setattr(Settings.llm, "backend", "cloud")
    monkeypatch.setattr(Settings.rapid_mlx, "hf_home", None)
    monkeypatch.setattr(Settings.rapid_mlx, "hf_hub_cache", None)


# --- plan contents ------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "display"),
    [
        ("sat-6l-sm", "segment-any-text/sat-6l-sm"),
        ("scienceverse/bibr-sat-science-en", "scienceverse/bibr-sat-science-en"),
    ],
)
def test_display_wtpsplit_repo_id_resolves_short_and_full_ids(value, display):
    from bibr.local.cli.dry_run import display_wtpsplit_repo_id

    assert display_wtpsplit_repo_id(value) == display


def test_display_wtpsplit_repo_id_labels_local_bundle(tmp_path):
    from bibr.local.cli.dry_run import _hf_cache_status, display_wtpsplit_repo_id

    display = display_wtpsplit_repo_id(str(tmp_path))
    assert display == f"local bundle: {tmp_path}"
    # An empty directory has no weights and must not claim to be available locally.
    assert _hf_cache_status(display).startswith("damaged")
    (tmp_path / "model.onnx").write_bytes(_valid_onnx_bytes())
    assert _hf_cache_status(display) == "available locally"


async def test_dry_run_prints_all_plan_sections_and_exits_cleanly(tmp_path, capsys):
    from bibr.local.cli import _build_parser, _run_process

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf_bytes())

    args = _build_parser().parse_args(["chew", str(pdf), "--dry-run"])
    await _run_process(args)  # must return normally (exit 0) — not sys.exit

    out = capsys.readouterr().out
    assert "Input (1)" in out
    assert str(pdf) in out
    assert re.search(r"^  ocr\s+\S", out, re.MULTILINE)
    assert re.search(r"^  llm\s+\S", out, re.MULTILINE)
    assert re.search(r"^  refs\s+\S.* \(\w+, [\w-]+\)$", out, re.MULTILINE)
    assert re.search(r"^  memory\s+\S", out, re.MULTILINE)
    assert "Models" in out
    assert "Output" in out
    assert "Dry run — no files were processed." in out


async def test_dry_run_paddle_automatic_chain_lists_ordered_exact_identities(
    tmp_path, capsys, monkeypatch
):
    """The preview must reveal automatic candidates without starting any runtime."""
    import platform
    import sys
    import urllib.request  # noqa: F401 - looks at the platform once, so before it is changed

    from bibr.local.cli import _build_parser, _run_process

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf_bytes())

    args = _build_parser().parse_args(["chew", str(pdf), "--dry-run", "--ocr", "paddle"])
    await _run_process(args)

    out = capsys.readouterr().out
    assert "local (the first of these that starts)" in out
    assert "1. paddle-rapid-mlx · mlx-community/PaddleOCR-VL-1.8-8bit · profile paddle" in out
    assert "2. paddle-mlx-vlm · mlx-community/PaddleOCR-VL-1.8-8bit · profile paddle" in out
    assert "3. glm-rapid-mlx · mlx-community/GLM-OCR-8bit · profile glm" in out
    assert "4. glm-llama · ggml-org/GLM-OCR-GGUF:Q8_0 · profile glm" in out


async def test_dry_run_url_only_uses_paddle_served_model_and_profile(tmp_path, capsys, monkeypatch):
    from bibr.config import Settings
    from bibr.local.cli import _build_parser, _run_process

    monkeypatch.setattr(Settings.ocr, "paddle_served_model", "paddle-ocr-vl-1.8")
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf_bytes())

    args = _build_parser().parse_args(
        ["chew", str(pdf), "--dry-run", "--ocr-url", "http://ocr.example"]
    )
    await _run_process(args)

    out = capsys.readouterr().out
    assert "ocr        paddle-http · paddle-ocr-vl-1.8 · profile paddle" in out


async def test_dry_run_lists_first_five_and_more_marker(tmp_path, capsys):
    from bibr.local.cli import _build_parser, _run_process

    paths = []
    for i in range(7):
        p = tmp_path / f"paper{i}.pdf"
        p.write_bytes(_pdf_bytes())
        paths.append(p)

    args = _build_parser().parse_args(["chew", *(str(p) for p in paths), "--dry-run"])
    await _run_process(args)

    out = capsys.readouterr().out
    assert "Input (7)" in out
    for p in paths[:5]:
        assert str(p) in out
    assert "… and 2 more" in out


async def test_dry_run_no_llm_shows_disabled_marker(tmp_path, capsys):
    from bibr.local.cli import _build_parser, _run_process

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf_bytes())

    args = _build_parser().parse_args(["chew", str(pdf), "--dry-run", "--no-llm"])
    await _run_process(args)

    out = capsys.readouterr().out
    assert re.search(r"^  llm\s+disabled \(--no-llm\)", out, re.MULTILINE)
    assert re.search(r"^  refs\s+disabled \(--no-llm\)", out, re.MULTILINE)
    # no_llm forces crossref off inside LocalPipeline.__init__ regardless of
    # --no-crossref's own value — the dry-run preview must show *that* as
    # the reason, not silently report Crossref as enabled.
    assert re.search(r"^  crossref\s+disabled \(--no-llm\)", out, re.MULTILINE)
    # --no-llm drops reference extraction entirely for OCR'd input, and the
    # trained section classifier (lookup-only path) — neither should be
    # listed as a model this run would need to download.
    assert "ref segmenter" not in out
    assert "ref parser" not in out
    assert "section classifier" not in out


async def test_dry_run_default_reports_enrichment_off_with_opt_in_hint(tmp_path, capsys):
    """CROSSREF_ENRICH is off by default: the preview says so and how to turn it on."""
    from bibr.config import Settings
    from bibr.local.cli import _build_parser, _run_process

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf_bytes())
    # Assign first: pydantic records every attribute assignment in
    # ``model_fields_set``, and the "off by default" wording keys on the
    # variable never having been set.
    Settings.crossref.enrich = False
    Settings.crossref.model_fields_set.discard("enrich")

    args = _build_parser().parse_args(["chew", str(pdf), "--dry-run"])
    await _run_process(args)

    out = capsys.readouterr().out
    assert re.search(
        r"^  crossref\s+disabled \(off by default; enable with --crossref or CROSSREF_ENRICH=true\)",
        out,
        re.MULTILINE,
    )


async def test_dry_run_crossref_flag_enables_enrichment(tmp_path, capsys, monkeypatch):
    from bibr.config import Settings
    from bibr.local.cli import _build_parser, _run_process

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf_bytes())
    monkeypatch.setattr(Settings.crossref, "enrich", False)

    args = _build_parser().parse_args(["chew", str(pdf), "--dry-run", "--crossref"])
    await _run_process(args)

    out = capsys.readouterr().out
    assert re.search(r"^  crossref\s+enabled \(--crossref\)", out, re.MULTILINE)


async def test_dry_run_no_crossref_overrides_true_setting(tmp_path, capsys, monkeypatch):
    from bibr.config import Settings
    from bibr.local.cli import _build_parser, _run_process

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf_bytes())
    monkeypatch.setattr(Settings.crossref, "enrich", True)

    args = _build_parser().parse_args(["chew", str(pdf), "--dry-run", "--no-crossref"])
    await _run_process(args)

    out = capsys.readouterr().out
    assert re.search(r"^  crossref\s+disabled \(--no-crossref\)", out, re.MULTILINE)


async def test_dry_run_setting_true_reports_setting_as_reason(tmp_path, capsys, monkeypatch):
    from bibr.config import Settings
    from bibr.local.cli import _build_parser, _run_process

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf_bytes())
    monkeypatch.setattr(Settings.crossref, "enrich", True)

    args = _build_parser().parse_args(["chew", str(pdf), "--dry-run"])
    await _run_process(args)

    out = capsys.readouterr().out
    assert re.search(r"^  crossref\s+enabled \(CROSSREF_ENRICH=true\)", out, re.MULTILINE)


async def test_dry_run_refs_off_shows_off_strategies(tmp_path, capsys):
    from bibr.local.cli import _build_parser, _run_process

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf_bytes())

    args = _build_parser().parse_args(
        ["chew", str(pdf), "--dry-run", "--refs", "off", "--crossref"]
    )
    await _run_process(args)

    out = capsys.readouterr().out
    assert re.search(r"^  refs\s+not read \(off\)$", out, re.MULTILINE)
    # refs=off leaves nothing to enrich, even with --crossref.
    assert re.search(r"^  crossref\s+disabled \(refs=off\)", out, re.MULTILINE)


# --- output destinations (no filesystem writes) -------------------------------


async def test_dry_run_output_destination_single_file(tmp_path, capsys):
    from bibr.local.cli import _build_parser, _run_process

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf_bytes())
    out_file = tmp_path / "nested" / "result.json"

    args = _build_parser().parse_args(["chew", str(pdf), "-o", str(out_file), "--dry-run"])
    await _run_process(args)

    out = capsys.readouterr().out
    assert f"paper.pdf -> {out_file}" in out
    assert not out_file.exists()
    assert not out_file.parent.exists()  # dry-run must not create directories


async def test_dry_run_output_destination_batch(tmp_path, capsys):
    from bibr.local.cli import _build_parser, _run_process

    file_a = tmp_path / "a.pdf"
    file_b = tmp_path / "b.pdf"
    file_a.write_bytes(_pdf_bytes())
    file_b.write_bytes(_pdf_bytes())
    out_dir = tmp_path / "out"

    args = _build_parser().parse_args(
        ["chew", str(file_a), str(file_b), "-o", str(out_dir), "--dry-run"]
    )
    await _run_process(args)

    out = capsys.readouterr().out
    assert f"a.pdf -> {out_dir / 'a.json'}" in out
    assert f"b.pdf -> {out_dir / 'b.json'}" in out
    assert not out_dir.exists()  # dry-run must not create the output directory


async def test_dry_run_output_destination_stdout_when_no_o(tmp_path, capsys):
    from bibr.local.cli import _build_parser, _run_process

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf_bytes())

    args = _build_parser().parse_args(["chew", str(pdf), "--dry-run"])
    await _run_process(args)

    out = capsys.readouterr().out
    assert "stdout" in out


async def test_dry_run_output_destination_batch_stdout_when_no_o(tmp_path, capsys):
    """Batch input with no -o writes each result as its own stdout JSON line
    in the real run — the preview must list per-file stdout, not a single
    generic line."""
    from bibr.local.cli import _build_parser, _run_process

    file_a = tmp_path / "a.pdf"
    file_b = tmp_path / "b.pdf"
    file_a.write_bytes(_pdf_bytes())
    file_b.write_bytes(_pdf_bytes())

    args = _build_parser().parse_args(["chew", str(file_a), str(file_b), "--dry-run"])
    await _run_process(args)

    out = capsys.readouterr().out
    assert "a.pdf -> stdout" in out
    assert "b.pdf -> stdout" in out


async def test_manifest_dry_run_lists_authoritative_per_row_destinations(tmp_path, capsys):
    from bibr.local.cli import _build_parser, _run_process

    source = tmp_path / "paper.pdf"
    source.write_bytes(_pdf_bytes())
    destinations = [tmp_path / "first" / "one.json", tmp_path / "second" / "two.json"]
    manifest = tmp_path / "queue.jsonl"
    manifest.write_text(
        "".join(
            json.dumps(
                {
                    "input_path": "paper.pdf",
                    "output_path": str(destination.relative_to(tmp_path)),
                    "queue_record_id": f"record-{index}",
                }
            )
            + "\n"
            for index, destination in enumerate(destinations, start=1)
        ),
        encoding="utf-8",
    )
    args = _build_parser().parse_args(
        ["chew", "--manifest", str(manifest), "--dry-run", "--no-llm"]
    )

    await _run_process(args)

    out = capsys.readouterr().out
    assert f"paper.pdf -> {destinations[0]}" in out
    assert f"paper.pdf -> {destinations[1]}" in out
    assert "stdout" not in out
    assert not destinations[0].parent.exists()
    assert not destinations[1].parent.exists()


# --- composition with Task 3's guards -----------------------------------------


async def test_dry_run_still_hard_errors_on_stem_collision(tmp_path, capsys):
    """The stem-collision guard fires before the dry-run branch, so a
    colliding batch exits 2 with the collision error even under --dry-run —
    that's the reuse: no separate collision detection inside the printer."""
    from bibr.local.cli import _build_parser, _run_process

    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    file_a = dir_a / "x.pdf"
    file_b = dir_b / "x.pdf"
    file_a.write_bytes(_pdf_bytes())
    file_b.write_bytes(_pdf_bytes())

    args = _build_parser().parse_args(
        ["chew", str(file_a), str(file_b), "-o", str(tmp_path / "out"), "--dry-run"]
    )

    with pytest.raises(SystemExit) as exc_info:
        await _run_process(args)
    assert exc_info.value.code == 2

    err = capsys.readouterr().err
    assert str(file_a) in err
    assert str(file_b) in err


async def test_dry_run_still_hard_errors_on_paper_id_batch(tmp_path, capsys):
    from bibr.local.cli import _build_parser, _run_process

    (tmp_path / "one.pdf").write_bytes(_pdf_bytes())
    (tmp_path / "two.pdf").write_bytes(_pdf_bytes())

    args = _build_parser().parse_args(["chew", str(tmp_path), "--paper-id", "my-id", "--dry-run"])

    with pytest.raises(SystemExit) as exc_info:
        await _run_process(args)
    assert exc_info.value.code == 2

    err = capsys.readouterr().err
    assert "--paper-id" in err


# --- side-effect-free proof ----------------------------------------------------


async def test_dry_run_never_touches_pipeline_http_or_hf_downloads(tmp_path, monkeypatch):
    """Patch every heavy entry point a real run would touch to raise, then
    confirm --dry-run still completes cleanly — proving none of them fired."""
    import httpx

    from bibr.local.cli import _build_parser, _run_process

    def _forbidden(*args, **kwargs):
        raise AssertionError("dry-run must not touch this")

    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _ForbiddenPipeline)
    monkeypatch.setattr(httpx.Client, "__init__", _forbidden)
    monkeypatch.setattr(httpx.AsyncClient, "__init__", _forbidden)

    hf_hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(hf_hub, "hf_hub_download", _forbidden)
    monkeypatch.setattr(hf_hub, "snapshot_download", _forbidden)

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf_bytes())

    args = _build_parser().parse_args(["chew", str(pdf), "--dry-run"])
    # Would raise AssertionError if LocalPipeline/httpx/hf-hub-download fired.
    await _run_process(args)


async def test_dry_run_never_touches_pipeline_for_cloud_llm_backend(tmp_path, monkeypatch):
    """Cloud LLM credential preflight (``preflight_credentials``) constructs a
    real provider client and must not run under --dry-run either — otherwise
    a paper with no configured API key would fail before the preview prints."""
    from bibr.local.cli import _build_parser, _run_process

    def _forbidden():
        raise AssertionError("dry-run must not preflight LLM credentials")

    monkeypatch.setattr("bibr.clients.llm.preflight_credentials", _forbidden)
    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _ForbiddenPipeline)

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf_bytes())

    args = _build_parser().parse_args(["chew", str(pdf), "--dry-run"])
    await _run_process(args)


# --- HF cache rendering --------------------------------------------------------


async def test_dry_run_hf_cache_cached_vs_will_download(tmp_path, capsys, monkeypatch):
    """A repo present in the (mocked) local HF cache renders 'cached'; one
    that resolves a known approximate size and is absent renders
    'will download (~size)'."""
    hf_hub = pytest.importorskip("huggingface_hub")
    from bibr.local.cli import _build_parser, _run_process
    from bibr.segmenter_base import resolve_wtpsplit_model

    _neutralize_local_rapid_mlx_env(monkeypatch)
    segmenter = "scienceverse/bibr-sat-6l-sm-v31"

    class _FakeCacheInfo:
        repos = [
            SimpleNamespace(
                repo_id=segmenter,
                revisions=[
                    SimpleNamespace(
                        commit_hash=resolve_wtpsplit_model(segmenter).revision,
                        files=[SimpleNamespace(file_name="model_optimized.onnx")],
                    )
                ],
            )
        ]

    monkeypatch.setattr(hf_hub, "scan_cache_dir", lambda: _FakeCacheInfo())

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf_bytes())

    # Pin the OCR backend so this cache-rendering assertion is independent of
    # platform defaults or settings mutated by earlier tests.
    # Neutralize the dry-run OCR-runtime blocker: --dry-run now surfaces it
    # (and exits 1), but this test asserts cache rendering, not readiness.
    monkeypatch.setattr("bibr.local.cli.dry_run._preflight_ocr_runtime", lambda config: None)
    args = _build_parser().parse_args(["chew", str(pdf), "--dry-run", "--ocr", "glm-llama"])
    await _run_process(args)

    out = capsys.readouterr().out
    assert "scienceverse/bibr-sat-6l-sm-v31 — cached" in out
    assert "will download (~" in out


async def test_dry_run_uncached_repo_without_known_size_still_signals_download(
    tmp_path, capsys, monkeypatch
):
    """A repo that's absent from the local cache but has no documented
    approximate size (e.g. the layout detector) must still say 'will
    download' — a bare 'size unknown' drops the fact a download WILL
    happen."""
    hf_hub = pytest.importorskip("huggingface_hub")
    from bibr.local.cli import _build_parser, _run_process

    _neutralize_local_rapid_mlx_env(monkeypatch)

    class _FakeCacheInfo:
        repos = []

    monkeypatch.setattr(hf_hub, "scan_cache_dir", lambda: _FakeCacheInfo())

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf_bytes())

    # Neutralize the dry-run OCR-runtime blocker (see above): this test
    # asserts cache rendering, not readiness.
    monkeypatch.setattr("bibr.local.cli.dry_run._preflight_ocr_runtime", lambda config: None)
    args = _build_parser().parse_args(["chew", str(pdf), "--dry-run", "--ocr", "glm-llama"])
    await _run_process(args)

    out = capsys.readouterr().out
    assert "PaddlePaddle/PP-DocLayoutV4_safetensors — will download (size unknown)" in out


async def test_dry_run_ocr_weight_repo_has_approximate_size(tmp_path, capsys, monkeypatch):
    """A managed OCR backend's weight repo has a documented approximate
    download size and must render it instead of 'size unknown' — no OCR weight
    repo used to be in the dry-run size table at all."""
    hf_hub = pytest.importorskip("huggingface_hub")
    from bibr.local.cli import _build_parser, _run_process

    _neutralize_local_rapid_mlx_env(monkeypatch)

    class _FakeCacheInfo:
        repos = []

    monkeypatch.setattr(hf_hub, "scan_cache_dir", lambda: _FakeCacheInfo())

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf_bytes())

    # Pin the backend explicitly — the platform default (``default_backend()``
    # in bibr/ocr/registry.py) picks a different runtime (e.g. glm-mlx on
    # Apple Silicon), which would make this test host-dependent.
    # Neutralize the dry-run OCR-runtime blocker (see above): this test
    # asserts cache rendering, not readiness.
    monkeypatch.setattr("bibr.local.cli.dry_run._preflight_ocr_runtime", lambda config: None)
    args = _build_parser().parse_args(["chew", str(pdf), "--dry-run", "--ocr", "glm-llama"])
    await _run_process(args)

    out = capsys.readouterr().out
    assert "OCR weights: ggml-org/GLM-OCR-GGUF:Q8_0 — will download (~1-2 GB)" in out


def test_pinned_llama_cpp_build_cache_status_reads_its_commit(monkeypatch):
    """A registry build pinned to a commit is cached only at that commit."""
    from bibr.local import hub_pins
    from bibr.local.cli.dry_run import _hf_cache_status

    _neutralize_local_rapid_mlx_env(monkeypatch)
    model = "scienceverse/bibr-extract-qwen35-4b-GGUF:Q8_0"
    # tests/conftest.py stubs the cache read to "not cached".
    assert _hf_cache_status(model) == "will download revision 3b0dd4b8 (~4.3 GB)"

    seen = []

    def cached(repo_id, filename, revision, cache_dir):
        seen.append((repo_id, filename, revision, cache_dir))
        return f"/hf/{filename}"

    monkeypatch.setattr(hub_pins, "_cached_file", cached)
    assert _hf_cache_status(model) == "cached (revision 3b0dd4b8)"
    assert seen == [
        (
            "scienceverse/bibr-extract-qwen35-4b-GGUF",
            "bibr-extract-qwen35-4b-Q8_0.gguf",
            "3b0dd4b88913c8fce0081da07fcfe5be7c9a8c19",
            None,
        )
    ]


def _valid_safetensors_bytes() -> bytes:
    import struct

    header = b'{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    return struct.pack("<Q", len(header)) + header + b"\x00\x00\x00\x00"


def _valid_onnx_bytes() -> bytes:
    # Minimal protobuf ModelProto: ir_version=7 (field 1) + GraphProto (field 7) with one node.
    return b"\x08\x07\x3a\x06\x0a\x04\x12\x02op"


def _valid_npz_bytes() -> bytes:
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("arr_0.npy", b"\x93NUMPY")
    return buf.getvalue()


def test_pinned_vllm_build_cache_status_needs_weights_at_its_commit(monkeypatch, tmp_path):
    import huggingface_hub.constants

    from bibr.local.cli.dry_run import _hf_cache_status
    from bibr.local.llm_models import get_model

    _neutralize_local_rapid_mlx_env(monkeypatch)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    model = "scienceverse/bibr-extract-qwen35-4b"
    size = get_model("bibr-extract-4b").variants[0].approx_download_gb
    will_download = f"will download revision 1c86b805 (~{size:.1f} GB)"
    snapshots = tmp_path / "models--scienceverse--bibr-extract-qwen35-4b" / "snapshots"
    assert _hf_cache_status(model) == will_download

    # The previous revision's weights (still on main) do not count.
    old = snapshots / "6ab47a4e4e8b1b76c1ab234aec66f360683ff9fc"
    old.mkdir(parents=True)
    (old / "model-00001-of-00002.safetensors").write_bytes(_valid_safetensors_bytes())
    assert _hf_cache_status(model) == will_download

    pinned = snapshots / "1c86b805c97b25fa855875853147740f5fcfc3d4"
    pinned.mkdir()
    shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    (pinned / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": shards[0], "b": shards[1]}})
    )
    # One shard of two is not the model.
    (pinned / shards[0]).write_bytes(_valid_safetensors_bytes())
    assert _hf_cache_status(model) == will_download
    # A snapshot link whose blob was deleted is not a cached file.
    try:
        (pinned / shards[1]).symlink_to(tmp_path / "gone")
    except OSError:  # Windows without the symlink privilege
        pass
    else:
        assert _hf_cache_status(model) == will_download
        (pinned / shards[1]).unlink()

    (pinned / shards[1]).write_bytes(_valid_safetensors_bytes())
    assert _hf_cache_status(model) == "cached (revision 1c86b805)"


@pytest.mark.parametrize(
    ("llm_backend", "hf_hub_cache", "hf_home", "expected"),
    [
        ("vllm-mlx", "/rapid/hub-cache", None, None),
        ("vllm-mlx", None, "/rapid/home", None),
        (None, "/rapid/hub-cache", None, None),
        ("rapid-mlx", "/rapid/hub-cache", "/rapid/home", "/rapid/hub-cache"),
        ("rapid-mlx", None, "/rapid/home", "hf_home/hub"),
        ("rapid-mlx", None, None, None),
    ],
)
def test_pinned_mlx_build_cache_status_reads_the_serving_backends_cache(
    monkeypatch, llm_backend, hf_hub_cache, hf_home, expected
):
    """bibr downloads a pinned MLX build into Rapid-MLX's own cache only for
    Rapid-MLX; vllm-mlx reads the default Hugging Face cache."""
    from pathlib import Path

    from bibr.config import Settings
    from bibr.local import hub_pins
    from bibr.local.cli.dry_run import _hf_cache_status

    _neutralize_local_rapid_mlx_env(monkeypatch)
    monkeypatch.setattr(Settings.rapid_mlx, "hf_hub_cache", hf_hub_cache)
    monkeypatch.setattr(Settings.rapid_mlx, "hf_home", hf_home)
    if expected == "hf_home/hub":
        expected = str(Path("/rapid/home") / "hub")
    seen = set()

    def cached(repo_id, filename, revision, cache_dir):
        seen.add(cache_dir)
        return f"/hf/{filename}"

    monkeypatch.setattr(hub_pins, "_cached_file", cached)

    status = _hf_cache_status(
        "scienceverse/bibr-extract-qwen35-4b-mlx-8bit", llm_backend=llm_backend
    )

    assert status == "cached (revision 6150d229)"
    assert seen == {expected}


def test_pinned_gguf_build_cache_status_never_reads_rapid_mlxs_cache(monkeypatch):
    from bibr.config import Settings
    from bibr.local import hub_pins
    from bibr.local.cli.dry_run import _hf_cache_status

    _neutralize_local_rapid_mlx_env(monkeypatch)
    monkeypatch.setattr(Settings.rapid_mlx, "hf_hub_cache", "/rapid/hub-cache")
    seen = set()

    def cached(repo_id, filename, revision, cache_dir):
        seen.add(cache_dir)
        return f"/hf/{filename}"

    monkeypatch.setattr(hub_pins, "_cached_file", cached)

    status = _hf_cache_status(
        "scienceverse/bibr-extract-qwen35-4b-GGUF:Q8_0", llm_backend="rapid-mlx"
    )

    assert status == "cached (revision 3b0dd4b8)"
    assert seen == {None}


@pytest.mark.parametrize("backend", ["vllm-mlx", "rapid-mlx"])
async def test_dry_run_checks_the_llm_build_for_its_backend(tmp_path, monkeypatch, backend):
    from bibr.config import Settings
    from bibr.local.cli import _build_parser, _run_process, dry_run

    _neutralize_local_rapid_mlx_env(monkeypatch)
    model = "scienceverse/bibr-extract-qwen35-4b-mlx-8bit"
    monkeypatch.setattr(Settings.llm, "local_model", model)
    calls = []

    def status(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return "cached"

    monkeypatch.setattr(dry_run, "_hf_cache_status", status)
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf_bytes())
    args = _build_parser().parse_args(
        ["chew", str(pdf), "--dry-run", "--ocr", "glm-llama", "--llm", backend]
    )

    try:
        await _run_process(args)
    except SystemExit:  # a blocker (no MLX runtime here) still prints the plan
        pass

    assert (model, {"llm_backend": backend}) in calls


async def test_dry_run_hf_cache_unknown_without_huggingface_hub(tmp_path, capsys, monkeypatch):
    """When huggingface_hub can't be imported, report cache-unknown instead
    of guessing or crashing."""
    import builtins

    from bibr.local.cli import _build_parser, _run_process

    real_import = builtins.__import__

    def _blocked_import(name, *args, **kwargs):
        if name == "huggingface_hub" or name.startswith("huggingface_hub."):
            raise ImportError("simulated: ml extra not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf_bytes())

    args = _build_parser().parse_args(["chew", str(pdf), "--dry-run"])
    await _run_process(args)

    out = capsys.readouterr().out
    assert "cache state unknown (ml extra not installed)" in out


# --- run mode and the first-run download preview --------------------------------------

_MODE_ENV = (
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "LANGEXTRACT_API_KEY",
    "ANTHROPIC_API_KEY",
    "CLAUDE_API_KEY",
    "GROQ_API_KEY",
    "OPENAI_API_KEY",
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_BACKEND",
    "PIPELINE_MODE",
    "OCR_BACKEND",
)


@pytest.fixture
def fresh_machine(tmp_path, monkeypatch):
    """A core install with no LLM configured and no Hugging Face cache directory at all."""
    import huggingface_hub.constants as hf_constants
    from huggingface_hub.utils import _cache_manager as cache_manager

    from bibr.config import GlobalSettings

    for var in _MODE_ENV:
        monkeypatch.delenv(var, raising=False)
    # The suite pins ML_RUNTIME=torch (tests/conftest.py); a core install runs on ONNX.
    monkeypatch.setenv("ML_RUNTIME", "auto")
    for var in (  # blanked by the suite so no test downloads a classifier
        "ML_SECTION_CLASSIFIER_MODEL_ID",
        "ML_PAPER_CLASSIFIER_MODEL_ID",
        "ML_FRONT_ROLE_MODEL_ID",
        "ML_STATEMENT_TAGGER_MODEL_ID",
        "REF_GEOM_TAGGER_MODEL_ID",
        "REF_TEXT_SEG_MODEL_ID",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("bibr.config.Settings", GlobalSettings())
    cache = tmp_path / "no-such-hub-cache"
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(cache))
    # ``scan_cache_dir`` bound the default at import.
    monkeypatch.setattr(cache_manager, "HF_HUB_CACHE", str(cache))
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    return cache


def _plan(argv, tmp_path, capsys):
    """The ``--dry-run`` output for one PDF and *argv*."""
    import asyncio

    from bibr.local.cli import _build_parser, _run_process

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf_bytes())
    args = _build_parser().parse_args(["chew", str(pdf), "--dry-run", *argv])
    try:
        asyncio.run(_run_process(args))
    except SystemExit:  # a blocker still prints the plan
        pass
    return capsys.readouterr().out


def test_a_fresh_machine_with_no_hub_cache_says_every_model_will_download(fresh_machine):
    """``scan_cache_dir`` raises when the cache directory does not exist; that is an empty cache."""
    from bibr.local.cli.dry_run import _hf_cache_status

    assert not fresh_machine.exists()
    status = _hf_cache_status("scienceverse/bibr-layout-onnx")
    assert status.startswith("will download")
    assert "0.13 GB" in status


def _cache_snapshot(
    cache, repo_id, revision, filename="onnx/model.onnx", data: bytes | None = None
):
    """One downloaded file of *repo_id* at *revision*, as the Hub cache lays it out."""
    path = cache / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    if data is None:
        suffix = path.suffix.lower()
        if suffix == ".onnx":
            data = _valid_onnx_bytes()
        elif suffix == ".npz":
            data = _valid_npz_bytes()
        elif suffix == ".safetensors":
            data = _valid_safetensors_bytes()
        elif suffix == ".json":
            data = b"{}"
        else:
            data = b"weights"
    path.write_bytes(data)
    return path


@pytest.mark.parametrize(
    ("repo_id", "group", "field", "filename"),
    [
        (
            "scienceverse/bibr-paper-classifier",
            "ml",
            "paper_classifier_revision",
            "onnx/model.onnx",
        ),
        ("scienceverse/bibr-front-role-v2", "ml", "front_role_revision", "front_role.npz"),
        ("scienceverse/bibr-layout-onnx", "layout", "onnx_revision", "onnx/model.onnx"),
        ("scienceverse/bibr-ae3-tl", "ocr", "table_specialist_revision", "onnx/model.onnx"),
    ],
)
def test_a_model_cached_at_another_commit_is_still_a_download(
    fresh_machine, repo_id, group, field, filename
):
    """After an upgrade the old version of a model is no reason to leave it out.

    The run loads the pinned commit, so the new weights are downloaded, and the
    notice named half of what an upgrade really fetched."""
    from bibr.config import Settings
    from bibr.local.cli.dry_run import _hf_cache_status

    _cache_snapshot(fresh_machine, repo_id, "0" * 40, filename)
    assert _hf_cache_status(repo_id).startswith("will download")

    pinned = getattr(getattr(Settings, group), field)
    # The manifest alone is an interrupted download, not the model.
    _cache_snapshot(fresh_machine, repo_id, pinned, "README.md")
    assert _hf_cache_status(repo_id).startswith("will download")

    _cache_snapshot(fresh_machine, repo_id, pinned, filename)
    assert _hf_cache_status(repo_id) == "cached"


def test_the_sentence_segmenter_is_checked_at_its_pinned_commit(fresh_machine):
    from bibr.config import Settings
    from bibr.local.cli.dry_run import _hf_cache_status, display_wtpsplit_repo_id
    from bibr.segmenter_base import resolve_wtpsplit_model

    repo_id = display_wtpsplit_repo_id(Settings.WTPSPLIT_MODEL)
    _cache_snapshot(fresh_machine, repo_id, "0" * 40, "model_optimized.onnx")
    assert _hf_cache_status(repo_id).startswith("will download")

    pinned = resolve_wtpsplit_model(Settings.WTPSPLIT_MODEL).revision
    _cache_snapshot(fresh_machine, repo_id, pinned, "model_optimized.onnx")
    assert _hf_cache_status(repo_id) == "cached"


def test_a_model_without_a_pinned_commit_is_cached_at_any(fresh_machine, monkeypatch):
    """A branch can move, so nothing here can say which commit it names."""
    from bibr.config import Settings
    from bibr.local.cli.dry_run import _hf_cache_status

    monkeypatch.setattr(Settings.ml, "paper_classifier_revision", "main")
    _cache_snapshot(fresh_machine, "scienceverse/bibr-paper-classifier", "0" * 40)

    assert _hf_cache_status("scienceverse/bibr-paper-classifier") == "cached"


def test_a_hub_cache_that_exists_but_cannot_be_scanned_stays_unknown(fresh_machine, monkeypatch):
    import huggingface_hub as hf_hub

    from bibr.local.cli.dry_run import _hf_cache_status

    fresh_machine.mkdir()

    def broken():
        raise OSError("permission denied")

    monkeypatch.setattr(hf_hub, "scan_cache_dir", broken)

    assert _hf_cache_status("scienceverse/bibr-layout-onnx").startswith("cache state unknown")


def test_dry_run_on_a_fresh_machine_names_the_models_and_the_total(fresh_machine, tmp_path, capsys):
    out = _plan(["--ocr", "glm-llama"], tmp_path, capsys)

    assert "↓ layout (PP-DocLayout): scienceverse/bibr-layout-onnx — will download" in out
    assert "↓ sentence segmenter" in out
    assert "cache state unknown" not in out
    assert re.search(r"Would download \d+ models? \(about [\d.]+ (GB|MB)", out)
    assert "later runs use the cache" in out


def test_dry_run_with_a_warm_cache_has_no_download_total(
    fresh_machine, tmp_path, capsys, monkeypatch
):
    from bibr.local.cli import dry_run

    monkeypatch.setattr(dry_run, "_hf_cache_status", lambda *a, **k: "cached")
    out = _plan(["--ocr", "glm-llama"], tmp_path, capsys)

    assert "Would download" not in out


def test_dry_run_without_a_key_plans_a_standard_run(fresh_machine, tmp_path, capsys):
    out = _plan(["--ocr", "glm-llama"], tmp_path, capsys)

    assert re.search(
        r"^  mode\s+standard \+ OCR: local metadata extraction, no LLM checks", out, re.MULTILINE
    )
    assert re.search(r"^  llm\s+disabled \(standard mode\)", out, re.MULTILINE)
    assert "API key" not in out  # no credential blocker for a run that calls no LLM
    assert "Blockers" not in out


def test_dry_run_standard_lists_the_front_matter_tagger(fresh_machine, tmp_path, capsys):
    out = _plan(["--ocr", "glm-llama"], tmp_path, capsys)

    assert "front-matter tagger: scienceverse/bibr-front-tagger — will download" in out


def test_dry_run_standard_swaps_the_llm_reference_strategies_for_local_ones(
    fresh_machine, tmp_path, capsys
):
    fresh_machine  # noqa: B018 - the fixture sets up the keyless machine
    out = _plan(["--ocr", "glm-llama", "--standard"], tmp_path, capsys)

    assert re.search(r"^  refs\s+bibr's own models$", out, re.MULTILINE)


def test_dry_run_xl_names_the_llm_and_does_not_list_the_tagger(
    fresh_machine, tmp_path, capsys, monkeypatch
):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    from bibr.config import GlobalSettings

    monkeypatch.setattr("bibr.config.Settings", GlobalSettings())
    out = _plan(["--ocr", "glm-llama", "--xl"], tmp_path, capsys)

    assert re.search(
        r"^  mode\s+bibr XL \(OCR \+ LLM\): checks uncertain fields", out, re.MULTILINE
    )
    assert re.search(r"^  llm\s+\S+/\S+", out, re.MULTILINE)
    assert "front-matter tagger" not in out


def test_dry_run_with_a_local_llm_lists_the_tagger_that_is_asked_first(
    fresh_machine, tmp_path, capsys
):
    out = _plan(["--ocr", "glm-llama", "--llm", "llama-cpp"], tmp_path, capsys)

    assert "front-matter tagger: scienceverse/bibr-front-tagger — will download" in out


def test_dry_run_xl_without_a_key_still_blocks_on_the_missing_key(fresh_machine, tmp_path, capsys):
    out = _plan(["--ocr", "glm-llama", "--xl"], tmp_path, capsys)

    assert "Blockers" in out
    assert "API key" in out


def test_dry_run_no_llm_is_structure_only(fresh_machine, tmp_path, capsys):
    out = _plan(["--ocr", "glm-llama", "--no-llm"], tmp_path, capsys)

    assert re.search(r"^  mode\s+structure only \(--no-llm\)", out, re.MULTILINE)
    assert re.search(r"^  llm\s+disabled \(--no-llm\)", out, re.MULTILINE)
    assert "front-matter tagger" not in out
    assert "section classifier" not in out


def test_dry_run_lists_the_classifiers_the_run_uses(fresh_machine, tmp_path, capsys):
    out = _plan(["--ocr", "glm-llama"], tmp_path, capsys)

    for label in ("section classifier", "paper classifier", "front-role classifier"):
        assert label in out


# --- the same preview announced before a real run ---------------------------------------


def _config(*argv):
    from bibr.local.cli import _build_parser, resolve_run_config

    return resolve_run_config(_build_parser().parse_args(["chew", "paper.pdf", *argv]))


def _announced(files, monkeypatch, cached=()):
    """``(labels counted as downloads, whole text)`` of the notice for *files*."""
    from rich.console import Console

    from bibr.local.cli import dry_run
    from bibr.utils import hf_cache

    monkeypatch.setattr(hf_cache, "hub_offline", lambda: False)
    if cached:
        monkeypatch.setattr(
            dry_run,
            "_hf_cache_status",
            lambda repo_id, **_kw: "cached" if repo_id in cached else "will download (~90 MB)",
        )
    console = Console(file=io.StringIO(), width=300)
    dry_run.announce_downloads(_config(), files, console)
    text = console.file.getvalue()
    rows = [line.strip() for line in text.splitlines() if line.startswith("    ")]
    return [row.split(":", 1)[0] for row in rows if "only if" not in row], text


_EVERY_KIND = [
    "sentence segmenter (wtpsplit)",
    "section classifier",
    "paper classifier",
    "statement tagger",
    "ref parser (ner)",
]


@pytest.mark.parametrize(
    ("name", "more"),
    [
        (
            "paper.pdf",
            [
                "layout (PP-DocLayout)",
                "front-role classifier",
                "front-matter tagger",
                "ref tagger (geom)",
            ],
        ),
        ("paper.docx", ["front-matter tagger"]),
        ("paper.xml", []),
        ("paper.html", []),
    ],
)
def test_the_notice_counts_the_models_this_kind_of_file_loads(
    fresh_machine, monkeypatch, name, more
):
    """A run on Word, XML or HTML files announced models that only a PDF loads,
    again on every run, because nothing ever fetched them."""
    labels, _text = _announced([Path(name)], monkeypatch)

    assert sorted(labels) == sorted(_EVERY_KIND + more)


def test_the_notice_names_the_models_only_some_papers_need_apart(fresh_machine, monkeypatch):
    labels, text = _announced([Path("paper.pdf")], monkeypatch)

    assert "First run: downloading 9 models" in text
    last = text.splitlines()[-1]
    assert "only if a paper needs them" in last
    for label in (
        "ref segmenter (geom)",
        "ref segmenter (text, fallback)",
        "formula specialist",
        "table specialist",
    ):
        assert label in last
        assert not [counted for counted in labels if counted.startswith(label)]


def test_the_notice_does_not_come_back_for_models_no_paper_has_needed(fresh_machine, monkeypatch):
    """It said "First run: downloading 2 models" on every run, and downloaded nothing."""
    from bibr.config import Settings
    from bibr.local.cli import dry_run

    seg, parse = dry_run._dry_run_ref_strategies(_config())
    specs = dry_run._dry_run_model_specs(_config(), seg, parse, needs_ocr=True)
    on_demand = {
        Settings.REF_GEOM_SEG_MODEL_ID,
        Settings.REF_TEXT_SEG_MODEL_ID,
        Settings.ocr.formula_specialist_model_id,
        Settings.ocr.table_specialist_model_id,
    }
    cached = {repo_id for _label, repo_id in specs} - on_demand

    labels, text = _announced([Path("paper.pdf")], monkeypatch, cached=cached)

    assert labels == []
    assert text == ""


def test_only_a_run_with_no_model_yet_is_called_the_first(fresh_machine, monkeypatch):
    """A paper without references never fetched the reference models, so every later run
    began with "First run: downloading 2 models"."""
    from bibr.config import Settings
    from bibr.local.cli import dry_run

    seg, parse = dry_run._dry_run_ref_strategies(_config())
    specs = dry_run._dry_run_model_specs(_config(), seg, parse, needs_ocr=True)
    references = {Settings.REF_GEOM_TAGGER_MODEL_ID, Settings.NER_PARSER_CKPT}
    cached = {repo_id for _label, repo_id in specs} - references

    labels, text = _announced([Path("paper.pdf")], monkeypatch, cached=cached)

    assert labels == ["ref tagger (geom)", "ref parser (ner)"]
    assert "First run" not in text
    assert "2 models (about 180 MB) are not on this computer yet" in text
    assert "when a paper first needs" in text


def test_a_scan_does_not_wait_for_the_model_that_reads_line_geometry(fresh_machine, monkeypatch):
    """OCR gives no line geometry, so runs on scans announced the line tagger again and again."""
    from bibr.local.cli import dry_run

    config = _config("--ocr", "glm-llama")
    monkeypatch.setattr(
        dry_run,
        "_hf_cache_status",
        lambda repo_id, **_kw: (
            "will download (~3 MB)" if "line-tagger" in repo_id else "cached (revision 1234)"
        ),
    )

    assert dry_run.pending_downloads(config, [Path("scan.pdf")]) == []
    assert [row[0] for row in dry_run.on_demand_downloads(config, [Path("scan.pdf")])] == [
        "ref tagger (geom)"
    ]


def test_the_geometry_segmenter_counts_when_no_tagger_is_asked_first(fresh_machine, monkeypatch):
    from bibr.config import Settings

    monkeypatch.setattr(Settings, "REF_GEOM_TAGGER_MODEL_ID", None)
    labels, _text = _announced([Path("paper.pdf")], monkeypatch)

    assert "ref segmenter (geom)" in labels


def test_offline_the_notice_still_names_every_missing_model(fresh_machine, monkeypatch):
    """Offline a formula or a table model cannot be fetched when a paper needs it."""
    from rich.console import Console

    from bibr.local.cli import dry_run
    from bibr.utils import hf_cache

    monkeypatch.setattr(hf_cache, "hub_offline", lambda: True)
    console = Console(file=io.StringIO(), width=300)
    dry_run.announce_downloads(_config(), [Path("paper.pdf")], console)

    text = console.file.getvalue()
    assert "13 models are not in the cache" in text
    assert "formula specialist" in text
    assert "bibr models download" in text


def test_an_offline_plan_does_not_promise_a_download(fresh_machine, monkeypatch, tmp_path, capsys):
    from bibr.utils import hf_cache

    monkeypatch.setattr(hf_cache, "hub_offline", lambda: True)

    out = " ".join(_plan([], tmp_path, capsys).split())

    assert "Would download" not in out
    assert "9 models" in out
    assert "nothing can be downloaded. Turn it off once and run: bibr models download" in out


def test_dry_run_counts_only_the_models_every_paper_needs(fresh_machine, tmp_path, capsys):
    out = _plan([], tmp_path, capsys)

    assert "Would download 9 models" in out
    assert re.search(r"formula specialist .* if a paper needs it", out)


def test_pending_downloads_lists_only_what_the_cache_lacks(fresh_machine, monkeypatch):
    from bibr.local.cli import dry_run

    def status(repo_id, **_kwargs):
        return "cached" if "segment-any-text" in repo_id else "will download (~90 MB)"

    monkeypatch.setattr(dry_run, "_hf_cache_status", status)
    pending = dry_run.pending_downloads(_config("--ocr", "glm-llama"), [Path("paper.pdf")])

    assert pending
    assert all(row[2].startswith("will download") for row in pending)
    assert not [row for row in pending if "segment-any-text" in row[1]]


def test_pending_downloads_is_empty_when_the_cache_cannot_be_read(fresh_machine, monkeypatch):
    from bibr.local.cli import dry_run

    def broken(*_args, **_kwargs):
        raise RuntimeError("cache exploded")

    monkeypatch.setattr(dry_run, "_hf_cache_status", broken)

    assert dry_run.pending_downloads(_config("--ocr", "glm-llama"), [Path("paper.pdf")]) == []


def test_the_download_notice_gives_the_count_the_total_and_each_models_size():
    from bibr.local.cli.dry_run import format_download_notice

    lines = format_download_notice(
        [
            ("layout", "org/layout", "will download (~0.13 GB)"),
            ("segmenter", "org/sat", "will download (~0.45 GB)"),
            ("OCR weights", "org/ocr", "will download (~1-2 GB)"),
            ("mystery", "org/other", "will download (size unknown)"),
        ]
    )

    assert "4 models" in lines[0]
    assert "about 2.6 GB" in lines[0]
    assert "1 of unknown size" in lines[0]
    assert len(lines) == 5
    assert "org/layout" in lines[1]
    assert "size unknown" in lines[4]


def test_the_download_notice_says_megabytes_for_a_small_total():
    from bibr.local.cli.dry_run import format_download_notice

    (head, row) = format_download_notice([("classifier", "org/c", "will download (~90 MB)")])

    assert "1 model " in head
    assert "about 90 MB" in head
    assert "org/c" in row


def test_there_is_no_notice_when_nothing_is_pending():
    from bibr.local.cli.dry_run import format_download_notice

    assert format_download_notice([]) == []


def test_announce_downloads_prints_before_anything_moves_and_names_the_bars(
    fresh_machine, monkeypatch
):
    from rich.console import Console

    from bibr.local.cli import dry_run
    from bibr.utils import hf_cache

    monkeypatch.setattr(
        dry_run,
        "pending_downloads",
        lambda config, files: [("layout", "org/layout", "will download (~0.13 GB)")],
    )
    named = []
    monkeypatch.setattr(hf_cache, "name_download_bars", lambda enabled=True: named.append(enabled))
    console = Console(file=io.StringIO(), width=200)

    dry_run.announce_downloads(_config("--ocr", "glm-llama"), [Path("paper.pdf")], console)

    text = console.file.getvalue()
    assert "First run: downloading 1 model (about 130 MB)" in text
    assert "org/layout" in text
    assert named == [True]


def test_announce_downloads_is_silent_on_a_warm_cache(fresh_machine, monkeypatch):
    from rich.console import Console

    from bibr.local.cli import dry_run
    from bibr.utils import hf_cache

    monkeypatch.setattr(dry_run, "pending_downloads", lambda config, files: [])
    monkeypatch.setattr(dry_run, "on_demand_downloads", lambda config, files: [])
    named = []
    monkeypatch.setattr(hf_cache, "name_download_bars", lambda enabled=True: named.append(enabled))
    console = Console(file=io.StringIO(), width=200)

    dry_run.announce_downloads(_config("--ocr", "glm-llama"), [Path("paper.pdf")], console)

    assert console.file.getvalue() == ""
    assert named == []


def test_damaged_cached_models_are_reported_as_damaged_not_cached(fresh_machine):
    """Truncated ONNX, safetensors, NPZ, GGUF and missing OCR GGUF projector are never 'cached'."""
    import struct

    from bibr.config import Settings
    from bibr.local.cli.dry_run import _hf_cache_status

    # 1. Truncated ONNX model (declared 100-byte graph, truncated to 20 bytes)
    layout_repo = Settings.layout.onnx_model_id
    layout_rev = Settings.layout.onnx_revision
    truncated_onnx = b"\x08\x07\x3a\x64" + b"\x00" * 16
    _cache_snapshot(fresh_machine, layout_repo, layout_rev, "onnx/model.onnx", data=truncated_onnx)
    assert _hf_cache_status(layout_repo).startswith("damaged")

    # 2. Zero-byte ONNX file
    _cache_snapshot(fresh_machine, layout_repo, layout_rev, "onnx/model.onnx", data=b"")
    assert _hf_cache_status(layout_repo).startswith("damaged")

    # 3. Cut-in-half safetensors shard
    vllm_model = "scienceverse/bibr-extract-qwen35-4b"
    vllm_rev = "1c86b805c97b25fa855875853147740f5fcfc3d4"
    full_st = _valid_safetensors_bytes()
    _cache_snapshot(fresh_machine, vllm_model, vllm_rev, "model.safetensors", data=full_st[:-2])
    assert _hf_cache_status(vllm_model).startswith("damaged")

    # 4. Corrupt NPZ (flipped CRC / bad zip)
    front_repo = Settings.ml.front_role_model_id
    front_rev = Settings.ml.front_role_revision
    _cache_snapshot(
        fresh_machine, front_repo, front_rev, "front_role.npz", data=_valid_npz_bytes()[:-10]
    )
    assert _hf_cache_status(front_repo).startswith("damaged")

    # 5. OCR GGUF model: empty folder, model without projector, and truncated GGUF
    ocr_gguf = Settings.ocr.llama_cpp_model
    gguf_repo, _, _ = ocr_gguf.partition(":")
    snap = fresh_machine / f"models--{gguf_repo.replace('/', '--')}" / "snapshots" / ("a" * 40)
    snap.mkdir(parents=True)
    refs = snap.parent.parent / "refs"
    refs.mkdir(exist_ok=True)
    (refs / "main").write_text("a" * 40, encoding="utf-8")
    assert _hf_cache_status(ocr_gguf).startswith("will download")

    def _valid_gguf_bytes() -> bytes:
        tname = b"w"
        hdr = (
            struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
            + struct.pack("<Q", len(tname))
            + tname
            + struct.pack("<IQIQ", 1, 4, 0, 0)  # 1-D F32 tensor of 4 elems (16 bytes), offset 0
        )
        pad = (-len(hdr)) % 32
        return hdr + b"\x00" * pad + b"\x00" * 16

    # Valid minimal GGUF without projector -> still will download
    valid_gguf = _valid_gguf_bytes()
    (snap / "GLM-OCR-Q8_0.gguf").write_bytes(valid_gguf)
    assert _hf_cache_status(ocr_gguf).startswith("will download")

    # Add valid projector -> cached
    (snap / "mmproj-GLM-OCR-Q8_0.gguf").write_bytes(valid_gguf)
    assert _hf_cache_status(ocr_gguf) == "cached"

    # Truncate final tensor to 1 of 16 required weight bytes -> damaged
    (snap / "GLM-OCR-Q8_0.gguf").write_bytes(valid_gguf[:-15])
    assert _hf_cache_status(ocr_gguf).startswith("damaged")

    # Zero-tensor GGUF header -> damaged
    (snap / "GLM-OCR-Q8_0.gguf").write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 0))
    assert _hf_cache_status(ocr_gguf).startswith("damaged")


def test_structural_validators_reject_empty_truncated_and_uncontained_artifacts(tmp_path):
    """Cover GGUF final-tensor extents, empty safetensors/ONNX, corrupt deflated NPZ,
    GGUF selection alignment with cached_gguf, missing local bundles, and snapshot containment."""
    import struct
    import zipfile

    from bibr.local.cli.dry_run import _hf_cache_status, _validate_gguf_repo_status
    from bibr.utils.hf_cache import validate_cached_file, validate_cached_snapshot

    # 1. GGUF with 1 F32 tensor (16 bytes) at offset 0, aligned to 64, file size 65 bytes -> damaged.
    tname = b"w"
    gguf_hdr = (
        struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
        + struct.pack("<Q", len(tname))
        + tname
        + struct.pack("<IQIQ", 1, 4, 0, 0)
    )
    gguf_short = gguf_hdr + b"\x00" * (64 - len(gguf_hdr)) + b"\x01"
    p_gguf = tmp_path / "short.gguf"
    p_gguf.write_bytes(gguf_short)
    assert validate_cached_file(p_gguf) is not None

    # 2. GGUF with 0 tensors -> damaged.
    p_gguf0 = tmp_path / "empty.gguf"
    p_gguf0.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 0))
    assert validate_cached_file(p_gguf0) is not None

    # 3. Safetensors with empty JSON header {} -> damaged.
    p_st = tmp_path / "empty.safetensors"
    p_st.write_bytes(struct.pack("<Q", 2) + b"{}")
    assert validate_cached_file(p_st) is not None

    # 4. ONNX with only an empty graph field -> damaged.
    p_onnx = tmp_path / "empty_graph.onnx"
    p_onnx.write_bytes(b"\x08\x07\x3a\x00")
    assert validate_cached_file(p_onnx) is not None
    p_onnx_named = tmp_path / "empty_named_graph.onnx"
    p_onnx_named.write_bytes(b"\x08\x07\x3a\x02\x12\x00")
    assert validate_cached_file(p_onnx_named) is not None

    # 5. NPZ with a corrupted deflated stream returns a damaged string instead of raising zlib.error.
    p_npz = tmp_path / "bad_deflate.npz"
    with zipfile.ZipFile(p_npz, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("arr_0.npy", b"A" * 500)
    raw = bytearray(p_npz.read_bytes())
    # Corrupt compressed payload bytes inside the local file data (after 30-byte header + 9-byte name).
    raw[42:52] = b"\xff\x00\xfe\x01\xfd\x02\xfc\x03\xfb\x04"
    p_npz.write_bytes(bytes(raw))
    err = validate_cached_file(p_npz)
    assert err is not None and "corrupt" in err

    # 6. Missing local bundle is not reported as available locally.
    assert _hf_cache_status("local bundle: /__mock__/missing").startswith("damaged")

    # 7. GGUF readiness matches cached_gguf: absent refs/main, split files, ambiguous projectors -> not cached.
    cache = tmp_path / "gguf_hub"
    repo_dir = cache / "models--org--glm-gguf"
    snap = repo_dir / "snapshots" / ("b" * 40)
    snap.mkdir(parents=True)
    valid_gguf = gguf_hdr + b"\x00" * ((-len(gguf_hdr)) % 32) + b"\x00" * 16
    (snap / "GLM-OCR-Q8_0.gguf").write_bytes(valid_gguf)
    (snap / "mmproj-glm.gguf").write_bytes(valid_gguf)
    # Without refs/main -> None (not cached).
    assert (
        _validate_gguf_repo_status("org/glm-gguf:Q8_0", str(cache), require_projector=True) is None
    )
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text("b" * 40, encoding="utf-8")
    assert (
        _validate_gguf_repo_status("org/glm-gguf:Q8_0", str(cache), require_projector=True)
        == "cached"
    )
    # Ambiguous second projector -> None (matches cached_gguf).
    (snap / "mmproj-glm-f16.gguf").write_bytes(valid_gguf)
    assert (
        _validate_gguf_repo_status("org/glm-gguf:Q8_0", str(cache), require_projector=True) is None
    )
    (snap / "mmproj-glm-f16.gguf").unlink()
    # Split GGUF file -> None (matches cached_gguf).
    (snap / "GLM-OCR-Q8_0.gguf").unlink()
    (snap / "GLM-OCR-Q8_0-00001-of-00002.gguf").write_bytes(valid_gguf)
    assert (
        _validate_gguf_repo_status("org/glm-gguf:Q8_0", str(cache), require_projector=True) is None
    )

    # 8. Snapshot containment rejects ../, absolute paths, and symlinked parent escapes.
    outside = tmp_path / "external_sentinel.safetensors"
    outside.write_bytes(b"precious")
    evil_snap = tmp_path / "hub" / "models--org--evil" / "snapshots" / ("c" * 40)
    evil_snap.mkdir(parents=True)
    escape_dir = tmp_path / "escape_dir"
    escape_dir.mkdir()
    escape_file = escape_dir / "secret.safetensors"
    escape_file.write_bytes(b"secret")
    (evil_snap / "linked_sub").symlink_to(escape_dir)
    (evil_snap / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": str(outside),
                    "b": "../../../../../external_sentinel.safetensors",
                    "c": "linked_sub/secret.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    problem, damaged = validate_cached_snapshot(evil_snap)
    assert problem is not None and "uncontained" in problem
    # External sentinels and symlink-parent targets are NEVER returned in damaged_paths.
    for path in damaged:
        assert path.parent.resolve().is_relative_to(evil_snap.resolve())
    assert outside.read_bytes() == b"precious"
    assert escape_file.read_bytes() == b"secret"

    # 9. Cross-disk leaf symlinks remain valid while corrupt linked targets are caught.
    other_disk = tmp_path / "other_disk"
    other_disk.mkdir()
    linked_st = other_disk / "model.safetensors"
    linked_st.write_bytes(_valid_safetensors_bytes())
    cross_snap = tmp_path / "hub" / "models--org--cross" / "snapshots" / ("d" * 40)
    cross_snap.mkdir(parents=True)
    link = cross_snap / "model.safetensors"
    link.symlink_to(linked_st)
    assert validate_cached_snapshot(cross_snap) == (None, [])
    linked_st.write_bytes(b"cut")
    prob, bad = validate_cached_snapshot(cross_snap)
    assert prob is not None and bad == [link]

    # 10. Validation memo separates suffixes, and safetensors/GGUF validate shapes & dimensions.
    bad_blob = tmp_path / "bad_blob.bin"
    bad_blob.write_bytes(b"not-valid-safetensors")
    st_alias = tmp_path / "bad_blob.safetensors"
    st_alias.symlink_to(bad_blob)
    assert validate_cached_file(bad_blob) is None
    assert validate_cached_file(st_alias) is not None

    # Safetensors F32 shape [4] needs 16 bytes, not 1 byte.
    bad_shape_hdr = json.dumps(
        {"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 1]}}
    ).encode()
    p_bad_shape = tmp_path / "bad_shape.safetensors"
    p_bad_shape.write_bytes(struct.pack("<Q", len(bad_shape_hdr)) + bad_shape_hdr + b"\x00")
    assert validate_cached_file(p_bad_shape) is not None

    # Structurally broken safetensors headers (missing dtype/shape, unknown dtype, overlap, trailing bytes).
    for idx, (hdr_obj, data_len) in enumerate(
        (
            ({"w": {"data_offsets": [0, 0]}}, 0),
            ({"w": {"dtype": "F32", "data_offsets": [0, 4]}}, 4),
            ({"w": {"shape": [1], "data_offsets": [0, 4]}}, 4),
            ({"w": {"dtype": "XYZ", "shape": [1], "data_offsets": [0, 4]}}, 4),
            (
                {
                    "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                    "b": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                },
                4,
            ),
            ({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, 5),
        )
    ):
        hdr_bytes = json.dumps(hdr_obj).encode("utf-8")
        p_st_bad = tmp_path / f"bad_st_{idx}.safetensors"
        p_st_bad.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"\x00" * data_len)
        assert validate_cached_file(p_st_bad) is not None, hdr_obj

    # Valid zero-size tensor + valid F32 tensor passes.
    zero_ok_hdr = json.dumps(
        {
            "empty": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]},
            "w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        }
    ).encode("utf-8")
    p_st_ok = tmp_path / "ok_zero_tensor.safetensors"
    p_st_ok.write_bytes(struct.pack("<Q", len(zero_ok_hdr)) + zero_ok_hdr + b"\x00" * 4)
    assert validate_cached_file(p_st_ok) is None

    # Valid packed and extended safetensors 0.8 dtypes pass exact bit-width validation.
    for dtype, nbytes in (
        ("F8_E4M3FNUZ", 8),
        ("F8_E5M2FNUZ", 8),
        ("F8_E8M0", 8),
        ("C64", 64),
        ("F4", 4),
        ("F6_E2M3", 6),
        ("F6_E3M2", 6),
    ):
        hdr_ext = json.dumps(
            {"w": {"dtype": dtype, "shape": [8], "data_offsets": [0, nbytes]}}
        ).encode("utf-8")
        p_ext = tmp_path / f"ok_{dtype.lower()}.safetensors"
        p_ext.write_bytes(struct.pack("<Q", len(hdr_ext)) + hdr_ext + b"\x00" * nbytes)
        assert validate_cached_file(p_ext) is None, dtype

    # Newer llama.cpp GGML type (e.g. 40 / 143) with present weight byte passes, while 9999 fails.
    gguf_new_type = (
        struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
        + struct.pack("<Q", 1)
        + b"w"
        + struct.pack("<IQIQ", 1, 4, 40, 0)
    )
    p_ntype = tmp_path / "new_type.gguf"
    p_ntype.write_bytes(gguf_new_type + b"\x00" * 64)
    assert validate_cached_file(p_ntype) is None

    # Local bundle with weights inside a linked sub-folder is available locally.
    linked_target = tmp_path / "real_weights_dir"
    linked_target.mkdir()
    (linked_target / "model.onnx").write_bytes(_valid_onnx_bytes())
    bundle_with_link = tmp_path / "linked_bundle"
    bundle_with_link.mkdir()
    (bundle_with_link / "onnx").symlink_to(linked_target)
    assert _hf_cache_status(f"local bundle: {bundle_with_link}") == "available locally"

    # GGUF zero-dimension tensor and unsupported tensor type are rejected.
    gguf_zero_dim = (
        struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
        + struct.pack("<Q", 1)
        + b"w"
        + struct.pack("<IQIQ", 1, 0, 0, 0)
    )
    p_zdim = tmp_path / "zero_dim.gguf"
    p_zdim.write_bytes(gguf_zero_dim + b"\x00" * 64)
    assert validate_cached_file(p_zdim) is not None

    gguf_bad_type = (
        struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
        + struct.pack("<Q", 1)
        + b"w"
        + struct.pack("<IQIQ", 1, 4, 9999, 0)
    )
    p_btype = tmp_path / "bad_type.gguf"
    p_btype.write_bytes(gguf_bad_type + b"\x00" * 64)
    assert validate_cached_file(p_btype) is not None


def test_local_bundle_rapid_mlx_cache_scoping_and_refs_main_authority(
    fresh_machine, tmp_path, monkeypatch
):
    """Cover incomplete local bundles, Rapid-MLX cache isolation from non-Rapid-MLX models,
    and refs/main pointing to a config-only snapshot while an older commit has weights."""
    import struct

    from bibr.config import Settings
    from bibr.local.cli.dry_run import _hf_cache_status

    # 1. Incomplete local bundle dirs (empty, config-only, missing index shard) are damaged.
    empty_dir = tmp_path / "empty_bundle"
    empty_dir.mkdir()
    assert _hf_cache_status(f"local bundle: {empty_dir}").startswith("damaged")

    cfg_only = tmp_path / "cfg_only"
    cfg_only.mkdir()
    (cfg_only / "config.json").write_text("{}", encoding="utf-8")
    assert _hf_cache_status(f"local bundle: {cfg_only}").startswith("damaged")

    missing_shard = tmp_path / "missing_shard"
    missing_shard.mkdir()
    (missing_shard / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00002.safetensors"}}), encoding="utf-8"
    )
    assert _hf_cache_status(f"local bundle: {missing_shard}").startswith("damaged")

    # 2. Rapid-MLX cache overrides never hijack llama-cpp GGUF or ordinary HF models.
    default_hub = fresh_machine
    rapid_hub = tmp_path / "rapid_hub"
    default_hub.mkdir(parents=True, exist_ok=True)
    rapid_hub.mkdir()
    monkeypatch.setattr(Settings.rapid_mlx, "hf_hub_cache", str(rapid_hub))
    monkeypatch.setattr(Settings.rapid_mlx, "hf_home", None)

    # Put valid OCR GGUF ONLY in rapid_hub -> llama-cpp reads default_hub, so NOT cached.
    ocr_gguf = Settings.ocr.llama_cpp_model
    gguf_repo, _, _ = ocr_gguf.partition(":")
    tname = b"w"
    ghdr = (
        struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
        + struct.pack("<Q", len(tname))
        + tname
        + struct.pack("<IQIQ", 1, 4, 0, 0)
    )
    valid_gguf = ghdr + b"\x00" * ((-len(ghdr)) % 32) + b"\x00" * 16
    r_repo = rapid_hub / f"models--{gguf_repo.replace('/', '--')}"
    r_snap = r_repo / "snapshots" / ("a" * 40)
    r_snap.mkdir(parents=True)
    (r_repo / "refs").mkdir()
    (r_repo / "refs" / "main").write_text("a" * 40, encoding="utf-8")
    (r_snap / "GLM-OCR-Q8_0.gguf").write_bytes(valid_gguf)
    (r_snap / "mmproj-glm.gguf").write_bytes(valid_gguf)
    assert _hf_cache_status(ocr_gguf, llm_backend="llama-cpp").startswith("will download")

    # Put valid layout model in default_hub while rapid_hub is empty -> still cached!
    layout_repo = Settings.layout.onnx_model_id
    layout_rev = Settings.layout.onnx_revision
    _cache_snapshot(default_hub, layout_repo, layout_rev, "onnx/model.onnx")
    assert _hf_cache_status(layout_repo) == "cached"

    # 3. Unpinned repo with refs/main pointing to a config-only snapshot must NOT report cached
    # from an older commit's weights.
    unpinned_repo = "org/unpinned-model"
    old_rev = "1" * 40
    main_rev = "2" * 40
    _cache_snapshot(default_hub, unpinned_repo, old_rev, "model.safetensors")
    _cache_snapshot(default_hub, unpinned_repo, main_rev, "config.json", data=b"{}")
    u_refs = default_hub / f"models--{unpinned_repo.replace('/', '--')}" / "refs"
    u_refs.mkdir(exist_ok=True)
    (u_refs / "main").write_text(main_rev, encoding="utf-8")
    assert _hf_cache_status(unpinned_repo).startswith("will download")
    _cache_snapshot(default_hub, unpinned_repo, main_rev, "model.safetensors")
    assert _hf_cache_status(unpinned_repo) == "cached"


def test_rapid_mlx_cache_scoping_covers_all_rapid_mlx_ocr_and_llm_roles(
    fresh_machine, tmp_path, monkeypatch
):
    """GLM Rapid-MLX, auto Paddle (Rapid-MLX primary), custom --ocr-model, changed
    paddle_rapid_mlx_model, and Rapid-MLX LLM aliases all inspect & repair Rapid-MLX's
    cache, while MLX-VLM stays on the default cache."""
    import platform
    import sys

    from rich.console import Console

    from bibr.config import Settings
    from bibr.local.cli import models
    from bibr.local.cli.dry_run import _HF_CACHE_REPO_ALIASES

    default_hub = fresh_machine
    rapid_hub = tmp_path / "rapid_hub"
    default_hub.mkdir(parents=True, exist_ok=True)
    rapid_hub.mkdir()
    monkeypatch.setattr(Settings.rapid_mlx, "hf_hub_cache", str(rapid_hub))
    monkeypatch.setattr(Settings.rapid_mlx, "hf_home", None)

    rev = "a" * 40
    good_st = _valid_safetensors_bytes()
    bad_st = good_st[:-2]

    def populate(repo_id: str, *, default_good: bool, rapid_good: bool) -> None:
        bare = _HF_CACHE_REPO_ALIASES.get(repo_id, repo_id)
        for hub, good in ((default_hub, default_good), (rapid_hub, rapid_good)):
            _cache_snapshot(hub, bare, rev, "model.safetensors", data=good_st if good else bad_st)
            refs = hub / f"models--{bare.replace('/', '--')}" / "refs"
            refs.mkdir(exist_ok=True)
            (refs / "main").write_text(rev, encoding="utf-8")

    # 1. --ocr glm-rapid-mlx -> reads rapid_hub
    populate(Settings.ocr.rapid_mlx_model, default_good=True, rapid_good=False)
    cfg_glm = models._resolve_config(["--ocr", "glm-rapid-mlx"])
    ocr_row_glm = next(r for r in sum(models._rows(cfg_glm), []) if r[0] == "OCR weights")
    assert ocr_row_glm[2].startswith("damaged")

    # 2. --ocr paddle with Rapid-MLX primary on Darwin/arm64 -> reads rapid_hub
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    populate(Settings.ocr.paddle_rapid_mlx_model, default_good=True, rapid_good=False)
    cfg_auto = models._resolve_config(["--ocr", "paddle"])
    ocr_row_auto = next(r for r in sum(models._rows(cfg_auto), []) if r[0] == "OCR weights")
    assert ocr_row_auto[2].startswith("damaged")

    # 3. --ocr paddle-mlx-vlm -> stays on default_hub (cached even when rapid_hub is damaged)
    cfg_vlm = models._resolve_config(["--ocr", "paddle-mlx-vlm"])
    ocr_row_vlm = next(r for r in sum(models._rows(cfg_vlm), []) if r[0] == "OCR weights")
    assert ocr_row_vlm[2] == "cached"

    # 4. --ocr paddle-rapid-mlx --ocr-model my-org/Paddle_alt -> reads rapid_hub
    populate("my-org/Paddle_alt", default_good=True, rapid_good=False)
    cfg_alt = models._resolve_config(
        ["--ocr", "paddle-rapid-mlx", "--ocr-model", "my-org/Paddle_alt"]
    )
    ocr_row_alt = next(r for r in sum(models._rows(cfg_alt), []) if r[0] == "OCR weights")
    assert ocr_row_alt[2].startswith("damaged")

    # 5. Independently changed paddle_rapid_mlx_model -> reads rapid_hub
    monkeypatch.setattr(Settings.ocr, "paddle_rapid_mlx_model", "my-org/Paddle_custom_setting")
    populate("my-org/Paddle_custom_setting", default_good=True, rapid_good=False)
    cfg_changed = models._resolve_config(["--ocr", "paddle-rapid-mlx"])
    ocr_row_changed = next(r for r in sum(models._rows(cfg_changed), []) if r[0] == "OCR weights")
    assert ocr_row_changed[2].startswith("damaged")

    # 6. --xl --llm rapid-mlx with alias (qwen3.5-4b-4bit) -> reads rapid_hub
    monkeypatch.setattr(Settings.llm, "local_model", "qwen3.5-4b-4bit")
    populate("qwen3.5-4b-4bit", default_good=True, rapid_good=False)
    cfg_llm = models._resolve_config(["--xl", "--llm", "rapid-mlx"])
    llm_row = next(r for r in sum(models._rows(cfg_llm), []) if r[0] == "LLM weights")
    assert llm_row[2].startswith("damaged")

    # 7. Repair targets rapid_hub (not default_hub) for Rapid-MLX OCR & LLM rows.
    asked: list[tuple[str, str, str]] = []
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download",
        lambda repo_id, filename, *, revision, cache_dir, force_download=False: asked.append(
            (repo_id, filename, cache_dir)
        ),
    )
    models._refetch_damaged_files([ocr_row_alt], cfg_alt, Console())
    models._refetch_damaged_files([llm_row], cfg_llm, Console())
    assert asked == [
        ("my-org/Paddle_alt", "model.safetensors", str(rapid_hub)),
        (
            _HF_CACHE_REPO_ALIASES["qwen3.5-4b-4bit"],
            "model.safetensors",
            str(rapid_hub),
        ),
    ]
