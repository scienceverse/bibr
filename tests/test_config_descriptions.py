"""CI gates for generated settings and current OCR documentation."""

from pathlib import Path

from bibr.config import GlobalSettings
from bibr.config_introspect import iter_setting_docs
from bibr.ocr.profiles import resolve_ocr_runtime_identity
from bibr.pipeline.context import RunConfig


def test_every_setting_has_a_description():
    missing = [d.env_name for d in iter_setting_docs() if not d.description.strip()]
    assert not missing, (
        f"{len(missing)} settings lack Field(description=...): {sorted(missing)}\n"
        "Add a one-line description in bibr/config.py — the settings reference "
        "on bibr.org is generated from these."
    )


def test_current_docs_describe_the_paddle_first_ocr_contract():
    """Keep the user-facing OCR examples aligned with the runtime selector."""
    root = Path(__file__).resolve().parents[1]
    docs = (
        "README.md",
        "docs/getting-started/install.md",
        "docs/getting-started/quickstart.md",
        "docs/guides/architecture.md",
        "docs/guides/configuration.md",
        "docs/guides/deployment.md",
        "docs/guides/library.md",
    )
    content = "\n".join((root / path).read_text(encoding="utf-8") for path in docs)

    for required in (
        "PaddleOCR-VL-1.8",
        "OCR_PROFILE",
        "paddle-ocr-vl-1.8",
        "mlx-community/PaddleOCR-VL-1.8-8bit",
        "startup-only",
        "GLM fallback",
        "OTSL",
        "raw_ocr_content",
    ):
        assert required in content


def test_automatic_paddle_examples_do_not_pin_fallback_overrides():
    """Keep selector examples distinct from concrete Paddle endpoint settings."""
    root = Path(__file__).resolve().parents[1]
    automatic_docs = (
        "docs/getting-started/install.md",
        "docs/getting-started/quickstart.md",
        "docs/guides/configuration.md",
    )
    for path in automatic_docs:
        content = (root / path).read_text(encoding="utf-8")
        assert "OCR_BACKEND=paddle\nOCR_PROFILE=" not in content
        assert "OCR_BACKEND=paddle\nOCR_MODEL=" not in content


def test_paddle_server_example_asks_the_server_for_the_name_it_sets(monkeypatch):
    """The example for a server with its own model name must reach that model."""
    root = Path(__file__).resolve().parents[1]
    example = (
        "OCR_BACKEND=paddle-http",
        "OCR_BASE_URL=https://ocr.example.org",
        "OCR_PADDLE_SERVED_MODEL=team-science-ocr",
    )
    configuration = (root / "docs/guides/configuration.md").read_text(encoding="utf-8")
    assert "\n".join(example) in configuration

    for name in ("OCR_MODEL", "OCR_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    for line in example:
        monkeypatch.setenv(*line.split("=", 1))
    settings = GlobalSettings()
    identity = resolve_ocr_runtime_identity(RunConfig(ocr_backend=settings.ocr.backend), settings)
    assert (identity.backend, identity.model, identity.profile) == (
        "paddle-http",
        "team-science-ocr",
        "paddle",
    )


def test_architecture_input_stage_describes_the_selected_paddle_first_runtime():
    """Prevent the obsolete GLM-only input-stage description from returning."""
    architecture = (Path(__file__).resolve().parents[1] / "docs/guides/architecture.md").read_text(
        encoding="utf-8"
    )

    for obsolete in (
        "PDF files are OCR'd via the glmocr SDK",
        "OCR backend selection (`glm-llama`, `glm-mlx`, `glm-http`)",
        "Tables, formulas, and figures always go through GLM-OCR regardless.",
    ):
        assert obsolete not in architecture

    assert "PP-DocLayoutV4 detects PDF regions" in architecture
    assert "selected OCR runtime" in architecture
