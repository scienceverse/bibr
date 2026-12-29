"""Every Hub-loaded model artifact is pinned to a commit, and the serve image bakes the same."""

import re
from pathlib import Path

from bibr.config import GlobalSettings
from bibr.segmenter_base import resolve_wtpsplit_model

_SHA = re.compile(r"^[0-9a-f]{40}$")


def _defaults(monkeypatch) -> GlobalSettings:
    for var in (
        "ML_SECTION_CLASSIFIER_REVISION",
        "ML_PAPER_CLASSIFIER_REVISION",
        "LAYOUT_MODEL_ID",
        "LAYOUT_MODEL_REVISION",
        "LAYOUT_ONNX_REVISION",
        "NER_PARSER_REVISION",
        "ML_FRONT_ROLE_REVISION",
        "ML_FRONT_TAGGER_MODEL_ID",
        "ML_FRONT_TAGGER_REVISION",
        "OCR_FORMULA_SPECIALIST_MODEL_ID",
        "OCR_FORMULA_SPECIALIST_REVISION",
        "OCR_TABLE_SPECIALIST_MODEL_ID",
        "OCR_TABLE_SPECIALIST_REVISION",
        "WTPSPLIT_MODEL_REVISION",
    ):
        monkeypatch.delenv(var, raising=False)
    return GlobalSettings()


def test_config_defaults_pin_every_hub_model(monkeypatch):
    """`main` is not reproducible: a hub push would silently change extraction output."""
    s = _defaults(monkeypatch)
    for value in (
        s.ml.section_classifier_revision,
        s.ml.paper_classifier_revision,
        s.layout.model_revision,
        s.layout.onnx_revision,
        s.ml.front_role_revision,
        s.ml.front_tagger_revision,
        s.ocr.formula_specialist_revision,
        s.ocr.table_specialist_revision,
        s.NER_PARSER_REVISION,
        s.NER_SEG_REVISION,
    ):
        assert _SHA.match(value), value


def test_default_segmenter_is_pinned_and_other_hub_models_are_not():
    default = resolve_wtpsplit_model("scienceverse/bibr-sat-6l-sm-v31")
    assert default.revision == "4e99a8878d1775a5acd48e503f9ffcc4231935c0"
    assert default.default_threshold == 0.85
    assert (default.default_block_size, default.default_eval_stride) == (256, 128)
    assert (
        resolve_wtpsplit_model("sat-6l-sm").revision == "d85d2b6ddfb19036c4c8e8b3b7ca45da684b0905"
    )
    assert resolve_wtpsplit_model("sat-12l-sm").revision is None
    assert resolve_wtpsplit_model("sat-6l-sm", revision="abc123").revision == "abc123"
    override = resolve_wtpsplit_model("scienceverse/bibr-sat-6l-sm-v31", revision="abc123")
    assert override.revision == "abc123"
    assert override.default_threshold is None
    assert override.default_block_size is None


def test_serve_image_bakes_the_same_revisions(monkeypatch):
    s = _defaults(monkeypatch)
    dockerfile = Path("Dockerfile.serve").read_text()
    assert f"ARG PAPER_CLASSIFIER_REVISION={s.ml.paper_classifier_revision}" in dockerfile
    assert f"ARG SECTION_CLASSIFIER_REVISION={s.ml.section_classifier_revision}" in dockerfile
    assert f"ARG LAYOUT_MODEL_ID={s.layout.model_id}" in dockerfile
    assert f"ARG LAYOUT_MODEL_REVISION={s.layout.model_revision}" in dockerfile


def test_serve_image_pins_the_runtime_of_its_stack():
    """The classifier revisions carry both Torch weights and an onnx/ bundle.
    The default serve image is the ONNX stack and fetches only onnx/* for the
    classifiers, while the Torch stack ignores onnx/* and pins ML_RUNTIME=torch."""
    import re

    code = _dockerfile_code()
    # The default stack is the ONNX one; the runtime the image pins is the stack's.
    assert "ARG ML_STACK=onnx" in code
    assert "ENV ML_RUNTIME=${ML_STACK}" in code
    matches = [
        m
        for m in re.finditer(
            r'if \[ "\$ML_STACK" = "onnx" \]; then(?P<onnx>.*?)\belse\b(?P<torch>.*?)\bfi\b',
            code,
            re.DOTALL,
        )
        if "PAPER_CLASSIFIER_MODEL" in m.group(0)
    ]
    assert len(matches) == 1, "Expected exactly one ML_STACK=onnx/else classifier bake branch"
    match = matches[0]
    onnx_branch = match.group("onnx")
    torch_branch = match.group("torch")

    # ONNX branch downloads only onnx/* for both classifiers and never ignores onnx/*.
    assert "PAPER_CLASSIFIER_MODEL" in onnx_branch
    assert "SECTION_CLASSIFIER_MODEL" in onnx_branch
    assert len(re.findall(r"allow_patterns\s*=\s*\[['\"]onnx/\*['\"]\]", onnx_branch)) == 2
    assert "ignore_patterns" not in onnx_branch

    # Torch branch ignores onnx/* for both classifiers and never restricts to allow_patterns.
    assert "PAPER_CLASSIFIER_MODEL" in torch_branch
    assert "SECTION_CLASSIFIER_MODEL" in torch_branch
    assert len(re.findall(r"ignore_patterns\s*=\s*\[['\"]onnx/\*['\"]\]", torch_branch)) == 2
    assert "allow_patterns" not in torch_branch


def _dockerfile_code() -> str:
    """Dockerfile.serve without its comment lines."""
    lines = Path("Dockerfile.serve").read_text().splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("#"))


def test_serve_image_torch_stack_keeps_the_ml_extra_in_every_sync():
    """The torch stack is the unchanged image: every uv sync and the lock export
    carry --extra ml, through $ml_extra, which the ONNX stack leaves empty."""
    code = _dockerfile_code()
    assert 'torch) ml_extra="--extra ml"' in code
    assert 'onnx) ml_extra=""' in code
    assert "ML_STACK must be torch or onnx" in code
    # Two syncs in the first RUN, two in the second, and the export; none spells the extra out.
    assert code.count("$ml_extra") == 5
    assert code.count("--extra ml") == 2  # the two places $ml_extra is set


def test_serve_image_bakes_the_front_tagger_onnx_bundle_on_both_stacks():
    """Standard mode reads the front matter with the tagger, which has no torch form: only its
    onnx/ files are baked, from bibr's own default id and revision so a re-pin there
    needs no edit in the image."""
    code = _dockerfile_code()
    # 2 ONNX classifier bakes (in the ML_STACK=onnx branch) + 1 shared front-tagger bake.
    assert code.count("allow_patterns=['onnx/*']") == 3
    assert "ml.front_tagger_model_id, revision=ml.front_tagger_revision" in code
    assert "bibr-front-tagger" not in code  # no id or revision of its own to keep in step
    # The front-tagger bake sits outside the ML_STACK branches that split the classifier downloads.
    (bake,) = [run for run in code.split("\nRUN ") if "ml.front_tagger_model_id" in run]
    assert "allow_patterns=['onnx/*']" in bake
    assert "ML_STACK" not in bake


def test_docs_and_dry_run_mirror_the_parser_pin():
    """The runtime table in the configuration guide and the dry-run download sizes
    name the default reference parser; a re-pin must update them too."""
    from bibr.config import Settings
    from bibr.local.cli.dry_run import _APPROX_MODEL_SIZES

    docs = Path("docs/guides/configuration.md").read_text()
    row = f"| Reference parser | `{Settings.NER_PARSER_CKPT}` | `{Settings.NER_PARSER_REVISION[:8]}` |"
    assert row in docs
    assert Settings.NER_PARSER_CKPT in _APPROX_MODEL_SIZES


def test_docs_mirror_the_front_tagger_pin(monkeypatch):
    """The configuration guide names the front-matter tagger bundle and its pinned commit."""
    s = _defaults(monkeypatch)
    docs = Path("docs/guides/configuration.md").read_text()
    row = f"| Front-matter tagger | `{s.ml.front_tagger_model_id}` | `{s.ml.front_tagger_revision[:8]}` |"
    assert row in docs
