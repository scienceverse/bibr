"""``local`` asks for OCR on this computer, as ``--llm local`` does for the language model.

``paddle`` is the older name of the same automatic selector. It reads like the name of a
model, and people wondered why ``--ocr paddle`` starts ``glm-llama``.
"""

import pytest

from bibr.config import GlobalSettings
from bibr.local.cli import _build_parser, resolve_run_config
from bibr.ocr import registry
from bibr.run_mode import resolve_ocr_request


@pytest.mark.parametrize(
    "command", [["chew", "scan.pdf"], ["batch", "scans"], ["mcp"], ["models"]], ids=lambda c: c[0]
)
@pytest.mark.parametrize("written", [["--ocr", "local"], ["--ocr=local"]], ids=" ".join)
def test_the_command_line_takes_local(command, written):
    args = _build_parser().parse_args([*command, *written])

    assert args.ocr == "paddle"


def test_a_file_after_ocr_local_is_still_the_input():
    args = _build_parser().parse_args(["chew", "--ocr", "local", "scan.pdf"])

    assert args.input == ["scan.pdf"]


def test_local_and_paddle_make_the_same_run():
    parser = _build_parser()
    local, paddle = (
        resolve_run_config(parser.parse_args(["chew", "scan.pdf", "--standard", "--ocr", name]))
        for name in ("local", "paddle")
    )

    assert local == paddle
    assert local.ocr_backend == "paddle"


def test_python_takes_local():
    registry.check_backend_request("local")

    chosen = resolve_ocr_request(
        GlobalSettings(_env_file=None),
        explicit="standard",
        ocr="local",
        url=None,
        model=None,
        profile=None,
        no_llm=False,
    )

    assert chosen == ("paddle", True)


@pytest.mark.parametrize("written", ["local", "Local", " local "])
def test_the_settings_take_local(monkeypatch, written):
    monkeypatch.setenv("OCR_BACKEND", written)

    settings = GlobalSettings(_env_file=None)

    assert settings.ocr.backend == "paddle"
    assert registry.ocr_route_chosen(settings)


def test_the_texts_for_people_say_local():
    assert "--ocr local" in registry.SCAN_NEEDS_OCR_ROUTES
    assert 'ocr="local"' in registry.SCAN_NEEDS_OCR_ROUTES_LIBRARY
    assert registry.OCR_BACKEND_NAMES[0] == "local"
