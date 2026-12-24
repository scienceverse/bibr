"""Section-heading display in the web demo viewer (#108)."""

from __future__ import annotations

import importlib
import sys
import types

import pytest


def _load_local_app(monkeypatch: pytest.MonkeyPatch):
    """Import ``bibr.demo.local_app``, stubbing Gradio when the demo extra is absent."""
    try:
        return importlib.import_module("bibr.demo.local_app")
    except ModuleNotFoundError:
        stub = types.ModuleType("gradio")
        for name in ("Blocks", "Button", "File", "Progress"):
            setattr(stub, name, type(name, (), {}))
        monkeypatch.setitem(sys.modules, "gradio", stub)
        monkeypatch.setitem(sys.modules, "bibr.demo.local_app", None)
        del sys.modules["bibr.demo.local_app"]
        return importlib.import_module("bibr.demo.local_app")


@pytest.mark.xfail(
    strict=True,
    reason=(
        "#108: the demo viewer shows headings that bibr added, and section types that "
        "a model only guessed"
    ),
)
def test_viewer_shows_only_printed_headings_and_high_trust_section_types(monkeypatch):
    local_app = _load_local_app(monkeypatch)

    export = {
        "metadata": {"title": "Causa rara di noduli polmonari: l'iperplasia bronchiale focale"},
        "author": [],
        "section": [
            {
                "section_id": 1,
                "header": "Causa rara di noduli polmonari: l'iperplasia bronchiale focale",
                "parent_section_id": None,
                "section_type": "title",
            },
            {
                "section_id": 2,
                "header": "RIASSUNTO",
                "parent_section_id": None,
                "section_type": "abstract",
            },
            {
                "section_id": 3,
                "header": "Introduction",
                "parent_section_id": None,
                "section_type": "intro",
            },
            {
                "section_id": 4,
                "header": "OSSERVAZIONE PERSONALE",
                "parent_section_id": None,
                "section_type": "method",
            },
            {
                "section_id": 5,
                "header": "DISCUSSIONE E CONCLUSIONI",
                "parent_section_id": None,
                "section_type": "discussion",
            },
            {
                "section_id": 6,
                "header": "BIBLIOGRAFIA",
                "parent_section_id": None,
                "section_type": "references",
            },
        ],
        "text": [
            {
                "text_id": 1,
                "section_id": 2,
                "paragraph_id": 1,
                "text": "Gli autori descrivono un raro caso clinico.",
            },
            {
                "text_id": 2,
                "section_id": 3,
                "paragraph_id": 2,
                "text": "La diagnosi preoperatoria resta complessa.",
            },
            {
                "text_id": 3,
                "section_id": 4,
                "paragraph_id": 3,
                "text": "Paziente di anni 52, ricoverato per controllo toracico.",
            },
            {
                "text_id": 4,
                "section_id": 5,
                "paragraph_id": 4,
                "text": "Il caso descritto conferma i rilievi precedenti.",
            },
            {
                "text_id": 5,
                "section_id": 6,
                "paragraph_id": 5,
                "text": "1. Verdi G. Noduli polmonari solitari. Minerva Med 1974; 65: 12-18.",
            },
        ],
        "extraction": {
            "diagnostics": {
                "section_classification": [
                    {"section_id": 1, "score": 1.0, "source": "title"},
                    {"section_id": 2, "score": 1.0, "source": "exact_alias"},
                    {
                        "section_id": 3,
                        "score": 0.85,
                        "source": "implicit",
                        "header_supplied": True,
                    },
                    {"section_id": 4, "score": 0.65, "source": "model"},
                    {"section_id": 5, "score": 1.0, "source": "exact_alias"},
                    {"section_id": 6, "score": 1.0, "source": "exact_alias"},
                ]
            }
        },
    }

    parsed = local_app._parse_json_response(export)
    rows = local_app._build_sections_data(parsed)
    text_html = local_app._build_text_html(parsed)

    assert rows == [
        ["Causa rara di noduli polmonari: l'iperplasia bronchiale focale", 1, "title"],
        ["RIASSUNTO", 1, "abstract"],
        ["OSSERVAZIONE PERSONALE", 1, ""],
        ["DISCUSSIONE E CONCLUSIONI", 1, "discussion"],
        ["BIBLIOGRAFIA", 1, "references"],
    ]
    assert "La diagnosi preoperatoria resta complessa." in text_html
    assert "<h3>Introduction</h3>" not in text_html
