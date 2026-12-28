"""Tests for v2 multilingual/hierarchical paper classifier runtime & context builder."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from bibr.config import Settings
from bibr.exceptions import ConfigurationError
from bibr.extract.extractor import MetadataExtractor
from bibr.paper_contents import CanonicalSection, PaperContents, PaperSection, PaperSentence
from bibr.schemas import AuthorLLM, CoreMetadataLLM
from bibr.structure import paper_classifier
from bibr.structure.paper_classifier import (
    ALL_OECD_L2_LABELS,
    OECD_L1_LABELS,
    OECD_L2_TO_L1,
    PAPER_TYPE_LABELS,
)
from bibr.structure.paper_classifier_common import (
    INPUT_TEMPLATE_V1,
    INPUT_TEMPLATE_V2,
    PaperClassificationInput,
    build_doc_context_v2,
    decode_paper_logits,
    extract_paper_classification_input,
    format_classifier_item,
    format_doc_stats,
    normalize_article_banner,
)
from bibr.structure.paper_classifier_onnx import OnnxPaperClassifierModel


class TestDocContextV2:
    def test_priority_order_and_omits_empty_fields(self):
        inp = PaperClassificationInput(
            title="Should Governments Invest More in Nudging?",
            banner="Original Research Article",
            journal="Psychological Science",
            keywords="nudging; behavioral economics; public policy",
            stats="pages=8-15; words=4000-8000; refs=41+; visuals=3-6; abstract=yes",
            headings="Introduction | Method | Results | Discussion",
            abstract="Behavioral interventions have attracted widespread interest in public policy."
            * 3,
            excerpt="This should be omitted because the abstract is >= 120 chars.",
        )
        rendered = build_doc_context_v2(inp)
        lines = rendered.splitlines()
        prefixes = [line.split(":", 1)[0] for line in lines]
        assert prefixes == [
            "Title",
            "Banner",
            "Journal",
            "Keywords",
            "Structure",
            "Headings",
            "Abstract",
        ]
        assert "Excerpt:" not in rendered

    def test_excerpt_included_when_abstract_missing_or_short(self):
        inp = PaperClassificationInput(
            title="Corrigendum to 'Quantum Optics'",
            abstract="",
            excerpt="The authors regret that Figure 2 contained a typographical error in the caption.",
        )
        rendered = build_doc_context_v2(inp)
        assert "Title: Corrigendum to 'Quantum Optics'" in rendered
        assert "Abstract:" not in rendered
        assert "Excerpt: The authors regret" in rendered

    def test_format_classifier_item_switches_cleanly_between_v1_and_v2(self):
        v1 = format_classifier_item(("Title A", "Abstract B"), INPUT_TEMPLATE_V1)
        assert v1 == "Title A [SEP] Abstract B"

        v2_from_tuple = format_classifier_item(("Title A", "Abstract B"), INPUT_TEMPLATE_V2)
        assert v2_from_tuple == "Title: Title A\nAbstract: Abstract B"

        v1_from_rich = format_classifier_item(
            PaperClassificationInput(title="Title A", abstract="Abstract B", journal="Nature"),
            INPUT_TEMPLATE_V1,
        )
        assert v1_from_rich == "Title A [SEP] Abstract B"


class TestBannerAndStats:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("ORIGINAL RESEARCH ARTICLE", "ORIGINAL RESEARCH ARTICLE"),
            ("• Systematic Review and Meta-Analysis •", "Systematic Review and Meta-Analysis"),
            ("Article type: Case Report", "Case Report"),
            ("Artículo de revisión", "Artículo de revisión"),
            ("Übersichtsarbeit", "Übersichtsarbeit"),
            ("病例报告", "病例报告"),
            (
                "A very long research paper title about memory consolidation during sleep in adults",
                "",
            ),
            ("", ""),
        ],
    )
    def test_normalize_article_banner(self, raw: str, expected: str):
        assert normalize_article_banner(raw) == expected

    def test_format_doc_stats_buckets(self):
        assert (
            format_doc_stats(n_pages=10, n_words=5200, n_refs=48, n_visuals=5, has_abstract=True)
            == "pages=8-15; words=4000-8000; refs=41+; visuals=3-6; abstract=yes"
        )
        assert (
            format_doc_stats(n_pages=1, n_words=250, n_refs=0, n_visuals=0, has_abstract=False)
            == "pages=1; words=<500; refs=0; visuals=0; abstract=no"
        )


class TestExtractPaperClassificationInput:
    def test_extracts_banner_headings_stats_and_excerpt(self):
        contents = SimpleNamespace(
            detected_headers=[],
            region_summaries=[SimpleNamespace(page=1, text_preview="Case Report")],
            sections=[
                PaperSection(0, "Title", 1, None, CanonicalSection.TITLE, 1.0),
                PaperSection(1, "1. Introduction", 2, None, CanonicalSection.INTRODUCTION, 1.0),
                PaperSection(2, "2. Case Presentation", 2, None, CanonicalSection.METHODS, 1.0),
                PaperSection(3, "References", 2, None, CanonicalSection.REFERENCES, 1.0),
            ],
            sentences=[
                PaperSentence(
                    text_id=0,
                    text="contact@example.edu",
                    section_id=1,
                    paragraph_id=0,
                    page_number=1,
                ),
                PaperSentence(
                    text_id=1,
                    text="A 54-year-old patient presented to the clinic with progressive dyspnea over three weeks.",
                    section_id=1,
                    paragraph_id=1,
                    page_number=1,
                ),
                PaperSentence(
                    text_id=2,
                    text="Smith J. Clinical reference entry for pulmonary assessment in adults.",
                    section_id=3,
                    paragraph_id=2,
                    page_number=2,
                ),
            ],
            page_sizes={1: (612.0, 792.0), 2: (612.0, 792.0)},
            tables=[object()],
            figures=[],
        )
        inp = extract_paper_classification_input(
            contents,  # type: ignore[arg-type]
            title="Rare Pulmonary Presentation",
            abstract="",
            keywords=["pulmonology", "dyspnea"],
            journal="Journal of Medical Case Reports",
        )
        assert inp.banner == "Case Report"
        assert inp.journal == "Journal of Medical Case Reports"
        assert inp.keywords == "pulmonology; dyspnea"
        assert inp.headings == "1. Introduction | 2. Case Presentation | References"
        assert "pages=2-3" in inp.stats
        assert "refs=1-5" in inp.stats
        assert "visuals=1-2" in inp.stats
        assert "abstract=no" in inp.stats
        assert "54-year-old patient" in inp.excerpt
        assert "contact@example.edu" not in inp.excerpt
        assert "Smith J." not in inp.excerpt


class TestHierarchicalDecoding:
    def test_constrain_l2_prevents_hierarchy_violation_and_bounds_score(self):
        # Put highest L1 logit on Social Sciences, but highest unconstrained L2 logit on Physics
        # (a Natural Sciences child), with Psychology second highest.
        l1_logits = np.zeros((1, len(OECD_L1_LABELS)), dtype=np.float32)
        social_idx = OECD_L1_LABELS.index("Social Sciences")
        l1_logits[0, social_idx] = 2.0

        l2_logits = np.zeros((1, len(ALL_OECD_L2_LABELS)), dtype=np.float32)
        phys_idx = ALL_OECD_L2_LABELS.index("Physical Sciences")
        psych_idx = ALL_OECD_L2_LABELS.index("Psychology and Cognitive Sciences")
        l2_logits[0, phys_idx] = 8.0
        l2_logits[0, psych_idx] = 3.0

        pt_logits = np.zeros((1, len(PAPER_TYPE_LABELS)), dtype=np.float32)
        pt_logits[0, PAPER_TYPE_LABELS.index("corrigendum")] = 5.0

        unconstrained = decode_paper_logits(
            l1_logits,
            l2_logits,
            pt_logits,
            l1_classes=OECD_L1_LABELS,
            l2_classes=ALL_OECD_L2_LABELS,
            paper_type_classes=PAPER_TYPE_LABELS,
            constrain_l2=False,
        )[0]
        assert unconstrained.oecd_l1 == "Social Sciences"
        assert unconstrained.oecd_l2 == "Physical Sciences"

        constrained = decode_paper_logits(
            l1_logits,
            l2_logits,
            pt_logits,
            l1_classes=OECD_L1_LABELS,
            l2_classes=ALL_OECD_L2_LABELS,
            paper_type_classes=PAPER_TYPE_LABELS,
            constrain_l2=True,
            oecd_l1_temperature=1.2,
            oecd_l2_temperature=1.5,
            paper_type_temperature=1.1,
        )[0]
        assert constrained.oecd_l1 == "Social Sciences"
        assert constrained.oecd_l2 == "Psychology and Cognitive Sciences"
        assert OECD_L2_TO_L1[constrained.oecd_l2] == constrained.oecd_l1
        assert constrained.oecd_l2_score <= constrained.oecd_l1_score + 1e-6
        assert constrained.paper_type == "corrigendum"


class TestV2ArchAndOnnxParity:
    def test_v2_model_torch_and_onnx_parity_without_sep_token(self, tmp_path: Path):
        torch = pytest.importorskip("torch")
        pytest.importorskip("onnxruntime")
        pytest.importorskip("onnx")
        from safetensors.torch import save_file
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

        from bibr.structure._paper_classifier_arch import PaperClassifierV2Model
        from bibr.structure.paper_classifier_model import PaperClassifierModel

        vocab = {
            "[PAD]": 0,
            "[UNK]": 1,
            "Title:": 2,
            "Abstract:": 3,
            "Memory": 4,
            "sleep": 5,
            "Erratum": 6,
            "Banner:": 7,
            "Journal:": 8,
            "Headings:": 9,
        }
        tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))  # noqa: S106
        tok.pre_tokenizer = Whitespace()
        tok.enable_padding(pad_id=0, pad_token="[PAD]")  # noqa: S106
        tok.enable_truncation(max_length=32)

        bundle_dir = tmp_path / "v2_bundle"
        bundle_dir.mkdir()
        tok_path = bundle_dir / "tokenizer.json"
        tok.save(str(tok_path))

        hf_tok = PreTrainedTokenizerFast(
            tokenizer_file=str(tok_path),
            pad_token="[PAD]",  # noqa: S106
            unk_token="[UNK]",  # noqa: S106
        )
        hf_tok.save_pretrained(str(bundle_dir))

        cfg = BertConfig(
            vocab_size=len(vocab),
            hidden_size=32,
            num_hidden_layers=4,
            num_attention_heads=4,
            intermediate_size=64,
            max_position_embeddings=64,
            output_hidden_states=True,
        )
        torch.manual_seed(7)
        encoder = BertModel(cfg)
        l1_classes = OECD_L1_LABELS
        l2_classes = ALL_OECD_L2_LABELS
        pt_classes = PAPER_TYPE_LABELS
        l1_to_idx = {lbl: i for i, lbl in enumerate(l1_classes)}
        parent_ids = [l1_to_idx[OECD_L2_TO_L1[lbl]] for lbl in l2_classes]

        model = PaperClassifierV2Model(
            num_l1=len(l1_classes),
            num_l2=len(l2_classes),
            num_paper_type=len(pt_classes),
            l2_parent_ids=parent_ids,
            num_mix_layers=4,
            encoder=encoder,
        ).eval()

        # Export ONNX
        class _ExportWrapper(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, input_ids, attention_mask):
                out = self.inner(input_ids=input_ids, attention_mask=attention_mask)
                return out["l1_logits"], out["l2_logits"], out["paper_type_logits"]

        dummy_ids = torch.tensor([[2, 4, 5, 0], [2, 6, 0, 0]], dtype=torch.long)
        dummy_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.long)
        onnx_path = bundle_dir / "model.onnx"
        torch.onnx.export(
            _ExportWrapper(model).eval(),
            (dummy_ids, dummy_mask),
            str(onnx_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["l1_logits", "l2_logits", "paper_type_logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "l1_logits": {0: "batch"},
                "l2_logits": {0: "batch"},
                "paper_type_logits": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )

        manifest = {
            "schema_version": 1,
            "model_file": "model.onnx",
            "tokenizer_file": "tokenizer.json",
            "max_length": 32,
            "input_template": INPUT_TEMPLATE_V2,
            "constrain_l2": True,
            "oecd_l1_temperature": 1.15,
            "oecd_l2_temperature": 1.25,
            "paper_type_temperature": 1.1,
            "l1_classes": l1_classes,
            "l2_classes": l2_classes,
            "paper_type_classes": pt_classes,
        }
        (bundle_dir / "bibr_onnx.json").write_text(json.dumps(manifest))

        # ONNX runtime loads cleanly even though tokenizer has NO [SEP] added token.
        onnx_model = OnnxPaperClassifierModel(bundle_dir, device="cpu")
        onnx_model.check_graph()

        # Verify invalid L1/L2 temperatures fail check_graph.
        onnx_model.oecd_l1_temperature = 0.0
        with pytest.raises(ConfigurationError, match="oecd_l1_temperature"):
            onnx_model.check_graph()
        onnx_model.oecd_l1_temperature = 1.15
        onnx_model.oecd_l2_temperature = float("nan")
        with pytest.raises(ConfigurationError, match="oecd_l2_temperature"):
            onnx_model.check_graph()
        onnx_model.oecd_l2_temperature = 1.25

        # Also verify Torch PaperClassifierModel matches ONNX exactly on rich & bare inputs.
        save_file(model.state_dict(), str(bundle_dir / "model.safetensors"))
        (bundle_dir / "label_maps.json").write_text(
            json.dumps(
                {
                    "l1_classes": l1_classes,
                    "l2_classes": l2_classes,
                    "paper_type_classes": pt_classes,
                }
            )
        )
        torch_model = PaperClassifierModel.__new__(PaperClassifierModel)
        torch_model.device = "cpu"
        torch_model.tokenizer = hf_tok
        torch_model.l1_classes = l1_classes
        torch_model.l2_classes = l2_classes
        torch_model.paper_type_classes = pt_classes
        torch_model.max_length = 32
        torch_model.input_template = INPUT_TEMPLATE_V2
        torch_model.constrain_l2 = True
        torch_model.oecd_l1_temperature = 1.15
        torch_model.oecd_l2_temperature = 1.25
        torch_model.paper_type_temperature = 1.1
        torch_model.model = model

        items = [
            PaperClassificationInput(title="Memory sleep", abstract="Memory"),
            ("Erratum", ""),
        ]
        preds_onnx = onnx_model.classify_batch(items)
        preds_torch = torch_model.classify_batch(items)
        assert len(preds_onnx) == len(preds_torch) == 2
        for po, pt in zip(preds_onnx, preds_torch, strict=True):
            assert po.oecd_l1 == pt.oecd_l1
            assert po.oecd_l2 == pt.oecd_l2
            assert OECD_L2_TO_L1[po.oecd_l2] == po.oecd_l1
            assert po.paper_type == pt.paper_type
            assert po.oecd_l1_score == pytest.approx(pt.oecd_l1_score, abs=1e-4)
            assert po.oecd_l2_score == pytest.approx(pt.oecd_l2_score, abs=1e-4)
            assert po.paper_type_score == pytest.approx(pt.paper_type_score, abs=1e-4)


class TestCoreMetadataV2Wiring:
    async def test_core_metadata_passes_paper_input_and_applies_l1_gate(self, monkeypatch):
        monkeypatch.setattr(Settings.ml, "paper_classifier_model_id", "fake/v2")
        monkeypatch.setattr(Settings.ml, "paper_classifier_l1_min_confidence", 0.6)
        monkeypatch.setattr(Settings.ml, "paper_classifier_l2_min_confidence", 0.5)
        monkeypatch.setattr(Settings.ml, "paper_classifier_min_confidence", 0.5)

        captured: list[PaperClassificationInput | None] = []

        async def fake_classify(title, abstract, *, paper_input=None):  # noqa: ARG001
            captured.append(paper_input)
            return (
                "Social Sciences",
                0.42,  # below L1 gate 0.6 -> both L1 and L2 must be cleared
                "Psychology and Cognitive Sciences",
                0.40,
                "empirical",
                0.91,
            )

        monkeypatch.setattr(paper_classifier, "classify_paper_async", fake_classify)

        df = pd.DataFrame(
            {
                "section_name": ["Abstract", "1. Introduction"],
                "text": ["Some abstract text.", "Some intro text."],
                "page_number": [1, 1],
            }
        )
        contents = mock.Mock(spec=PaperContents)
        contents.sentences_df = df
        contents.detected_headers = ["Original Research Article"]
        contents.detected_footers = []
        contents.layout_hints = []
        contents.region_summaries = []
        contents.page_sizes = {1: (612.0, 792.0)}
        contents.tables = []
        contents.figures = []
        contents.sections = [
            PaperSection(0, "Abstract", 2, None, CanonicalSection.ABSTRACT, 1.0),
            PaperSection(1, "1. Introduction", 2, None, CanonicalSection.INTRODUCTION, 1.0),
            PaperSection(2, "2. Methods", 2, None, CanonicalSection.METHODS, 1.0),
        ]
        contents.sentences = []

        llm_metadata = CoreMetadataLLM(
            title="Working Memory and Attention",
            abstract="We ran three experiments on working memory.",
            keywords=["memory", "attention"],
            authors=[AuthorLLM(given="A.", family="Researcher")],
        )
        llm_client = mock.MagicMock()
        llm_client.extract_core_metadata = mock.AsyncMock(return_value=llm_metadata)
        llm_client.label_paper_type = mock.AsyncMock()
        ext = MetadataExtractor(contents, llm_client=llm_client)

        await ext.extract_core_metadata()

        assert len(captured) == 1
        assert captured[0] is not None
        assert captured[0].banner == "Original Research Article"
        assert "1. Introduction" in captured[0].headings
        assert "2. Methods" in captured[0].headings
        assert captured[0].keywords == "memory; attention"
        # L1 gate cleared both domain and subdomain while keeping paper_type.
        assert ext.metadata.oecd_l1 == ""
        assert ext.metadata.oecd_l2 == ""
        assert ext.metadata.oecd_confidence is None
        assert ext.metadata.paper_type == "empirical"
        assert ext.metadata.paper_type_confidence == pytest.approx(0.91)


class TestV2AuditRegressions:
    def test_region_summary_content_synthetic_headings_and_pdf_ref_count(self):
        from bibr.paper_contents import RegionSummary

        contents = SimpleNamespace(
            detected_headers=["Methods", "Discussion"],
            region_summaries=[
                RegionSummary(
                    page=1,
                    index=0,
                    label="header",
                    bbox=(20.0, 30.0, 300.0, 60.0),
                    content="Brief Report",
                )
            ],
            sections=[
                PaperSection(0, "Root", 0, None, CanonicalSection.UNKNOWN, 1.0),
                PaperSection(1, "Introduction", 1, 0, CanonicalSection.INTRODUCTION, 1.0),
                PaperSection(
                    2, "Figure 1", 1, 0, CanonicalSection.FIGURE, 1.0, synthetic_kind="figure"
                ),
                PaperSection(
                    3, "Table 1", 1, 0, CanonicalSection.TABLE, 1.0, synthetic_kind="table"
                ),
                PaperSection(
                    4, "Footnote 1", 1, 0, CanonicalSection.FOOTNOTE, 1.0, synthetic_kind="footnote"
                ),
                PaperSection(5, "References", 1, 0, CanonicalSection.REFERENCES, 1.0),
            ],
            sentences=[
                # 8 sentence-split fragments across only 2 bibliography entries
                *[
                    PaperSentence(
                        text_id=i,
                        text="Fragment of reference.",
                        section_id=5,
                        paragraph_id=10 + (i // 4),
                        page_number=2,
                    )
                    for i in range(8)
                ],
            ],
            page_sizes={1: (612.0, 792.0), 2: (612.0, 792.0)},
            tables=[],
            figures=[],
        )
        inp = extract_paper_classification_input(
            contents,  # type: ignore[arg-type]
            title="A Study",
            abstract="Short.",
        )
        assert inp.banner == "Brief Report"
        assert inp.headings == "Introduction | References"
        assert "refs=1-5" in inp.stats
        # Bare IMRaD words must not register as article-type banners.
        assert normalize_article_banner("Methods") == ""
        assert normalize_article_banner("Discussion") == ""

    def test_selected_block_excludes_foreign_banner_and_constrains_fallbacks(self):
        from bibr.extract.front_matter import (
            FrontMatterBlock,
            FrontMatterCandidate,
            FrontMatterResolution,
        )
        from bibr.paper_contents import RegionSummary

        c_foreign_banner = FrontMatterCandidate(
            candidate_id="c1",
            source_kind="paragraph",
            reading_order=1,
            page=1,
            bbox=(40.0, 40.0, 300.0, 70.0),
            region_label="header",
            font_size=10.0,
            font_bold=True,
            section_id=1,
            text_ids=(1,),
            paragraph_id=1,
            raw_text="Editorial",
            normalized_text="editorial",
            roles=frozenset(),
        )
        c_foreign_title = FrontMatterCandidate(
            candidate_id="c2",
            source_kind="heading",
            reading_order=2,
            page=1,
            bbox=(40.0, 80.0, 900.0, 130.0),
            region_label="doc_title",
            font_size=16.0,
            font_bold=True,
            section_id=1,
            text_ids=(2,),
            paragraph_id=2,
            raw_text="Editors' Note on the Special Issue",
            normalized_text="editors' note on the special issue",
            roles=frozenset({"title"}),
        )
        c_selected_title = FrontMatterCandidate(
            candidate_id="c3",
            source_kind="heading",
            reading_order=3,
            page=1,
            bbox=(40.0, 500.0, 900.0, 550.0),
            region_label="doc_title",
            font_size=16.0,
            font_bold=True,
            section_id=2,
            text_ids=(3,),
            paragraph_id=3,
            raw_text="Memory Consolidation in Bilingual Adults",
            normalized_text="memory consolidation in bilingual adults",
            roles=frozenset({"title"}),
        )
        b_foreign = FrontMatterBlock(
            block_id="block-1",
            candidate_ids=("c1", "c2"),
            title_candidate_ids=("c2",),
            pages=(1,),
            bbox=(40.0, 40.0, 900.0, 420.0),
            normalized_text="editorial editors' note",
        )
        b_selected = FrontMatterBlock(
            block_id="block-2",
            candidate_ids=("c3",),
            title_candidate_ids=("c3",),
            pages=(1,),
            bbox=(40.0, 500.0, 900.0, 920.0),
            normalized_text="memory consolidation in bilingual adults",
        )
        resolution = FrontMatterResolution(
            candidates=(c_foreign_banner, c_foreign_title, c_selected_title),
            blocks=(b_foreign, b_selected),
            selected_block_id="block-2",
            selection_method="expected_identity",
            reason_flags=(),
            allowed_text_ids=frozenset({3}),
            allowed_section_ids=frozenset({2}),
        )
        contents = SimpleNamespace(
            detected_headers=["Editorial"],
            region_summaries=[
                RegionSummary(
                    page=1,
                    index=0,
                    label="header",
                    bbox=(40.0, 40.0, 300.0, 70.0),
                    section_id=1,
                    content="Editorial",
                )
            ],
            sections=[
                PaperSection(1, "Editorial", 1, None, CanonicalSection.TITLE, 1.0),
                PaperSection(2, "Selected", 1, None, CanonicalSection.TITLE, 1.0),
            ],
            sentences=[],
            page_sizes={1: (612.0, 792.0)},
            tables=[],
            figures=[],
        )
        inp = extract_paper_classification_input(
            contents,  # type: ignore[arg-type]
            title="Memory Consolidation in Bilingual Adults",
            abstract="We tested 80 bilingual adults in a randomized study.",
            front_matter_resolution=resolution,
        )
        assert inp.banner == ""

        # Selected block's own spatially-owned rubric summary is still picked up.
        contents.region_summaries.append(
            RegionSummary(
                page=1,
                index=5,
                label="header",
                bbox=(40.0, 470.0, 320.0, 495.0),
                section_id=None,
                content="Original Research Article",
            )
        )
        inp_owned = extract_paper_classification_input(
            contents,  # type: ignore[arg-type]
            title="Memory Consolidation in Bilingual Adults",
            abstract="We tested 80 bilingual adults in a randomized study.",
            front_matter_resolution=resolution,
        )
        assert inp_owned.banner == "Original Research Article"

    def test_selected_block_preserves_unowned_banner_above_selected_title(self):
        from bibr.extract.front_matter import (
            FrontMatterBlock,
            FrontMatterCandidate,
            FrontMatterResolution,
        )

        unowned_banner = FrontMatterCandidate(
            candidate_id="c0",
            source_kind="paragraph",
            reading_order=0,
            page=1,
            bbox=(40.0, 30.0, 300.0, 60.0),
            region_label="header",
            font_size=10.0,
            font_bold=True,
            section_id=None,
            text_ids=(),
            paragraph_id=None,
            raw_text="Original Research Article",
            normalized_text="original research article",
            roles=frozenset(),
        )
        title_cand = FrontMatterCandidate(
            candidate_id="c1",
            source_kind="heading",
            reading_order=1,
            page=1,
            bbox=(40.0, 80.0, 900.0, 140.0),
            region_label="doc_title",
            font_size=16.0,
            font_bold=True,
            section_id=1,
            text_ids=(1,),
            paragraph_id=1,
            raw_text="Memory Consolidation in Bilingual Adults",
            normalized_text="memory consolidation in bilingual adults",
            roles=frozenset({"title"}),
        )
        block = FrontMatterBlock(
            block_id="block-1",
            candidate_ids=("c1",),
            title_candidate_ids=("c1",),
            pages=(1,),
            bbox=(40.0, 80.0, 900.0, 500.0),
            normalized_text="memory consolidation in bilingual adults",
        )
        resolution = FrontMatterResolution(
            candidates=(unowned_banner, title_cand),
            blocks=(block,),
            selected_block_id="block-1",
            selection_method="unique_block",
            reason_flags=(),
            allowed_text_ids=frozenset({1}),
            allowed_section_ids=frozenset({1}),
        )
        contents = SimpleNamespace(
            detected_headers=[],
            region_summaries=[],
            sections=[],
            sentences=[],
            page_sizes={1: (612.0, 792.0)},
            tables=[],
            figures=[],
        )
        inp = extract_paper_classification_input(
            contents,  # type: ignore[arg-type]
            title="Memory Consolidation in Bilingual Adults",
            abstract="Abstract text.",
            front_matter_resolution=resolution,
        )
        assert inp.banner == "Original Research Article"

    async def test_preparsed_metadata_runs_when_only_one_field_prefilled_and_on_body_context(
        self, monkeypatch
    ):
        from bibr.config import snapshot_settings
        from bibr.models import PaperMetadata
        from bibr.pipeline.stages.post_parse import _classify_preparsed_metadata

        settings = snapshot_settings()
        settings.ml.paper_classifier_model_id = "scienceverse/bibr-paper-classifier"
        settings.ml.paper_classifier_l1_min_confidence = 0.0
        settings.ml.paper_classifier_l2_min_confidence = 0.5

        calls: list[PaperClassificationInput | None] = []

        async def fake_classify(title, abstract, *, paper_input=None, **_kw):  # noqa: ARG001
            calls.append(paper_input)
            return (
                "Social Sciences",
                0.92,
                "Psychology and Cognitive Sciences",
                0.85,
                "empirical",
                0.90,
            )

        monkeypatch.setattr(paper_classifier, "classify_paper_async", fake_classify)

        def _make_contents(*, body: str = "") -> PaperContents:
            sents = (
                [PaperSentence(text_id=1, text=body, section_id=1, paragraph_id=1, page_number=1)]
                if body
                else []
            )
            return PaperContents(
                sentences=sents,
                sections=[
                    PaperSection(1, "Introduction", 1, None, CanonicalSection.INTRODUCTION, 1.0)
                ],
                tables=[],
                links=[],
                sections_text={},
            )

        # 1. paper_type pre-filled, oecd_l1 missing -> runs classifier, keeps paper_type, fills OECD
        meta_pt = PaperMetadata(doi="10.1/a", title="Sleep and Memory", paper_type="review")
        await _classify_preparsed_metadata(_make_contents(), meta_pt, "h1", settings=settings)
        assert len(calls) == 1
        assert meta_pt.paper_type == "review"
        assert meta_pt.oecd_l1 == "Social Sciences"
        assert meta_pt.oecd_l2 == "Psychology and Cognitive Sciences"

        # 2. oecd_l1 pre-filled, paper_type missing -> runs classifier, keeps OECD, fills paper_type
        meta_oecd = PaperMetadata(
            doi="10.1/b",
            title="Sleep and Memory",
            oecd_l1="Natural Sciences",
            oecd_l2="Biological Sciences",
        )
        await _classify_preparsed_metadata(_make_contents(), meta_oecd, "h2", settings=settings)
        assert len(calls) == 2
        assert meta_oecd.paper_type == "empirical"
        assert meta_oecd.oecd_l1 == "Natural Sciences"
        assert meta_oecd.oecd_l2 == "Biological Sciences"

        # 3. Both pre-filled -> skips classifier
        meta_both = PaperMetadata(
            doi="10.1/c", title="Sleep", paper_type="review", oecd_l1="Natural Sciences"
        )
        await _classify_preparsed_metadata(_make_contents(), meta_both, "h3", settings=settings)
        assert len(calls) == 2

        # 4. Empty title+abstract with body/banner context -> classifies gracefully via v2 context
        meta_empty_front = PaperMetadata(
            doi="10.1/d", title="", abstract="", article_type="case-report"
        )
        body_contents = _make_contents(
            body="A 42-year-old patient presented with sudden onset cognitive symptoms after travel."
        )
        await _classify_preparsed_metadata(body_contents, meta_empty_front, "h4", settings=settings)
        assert len(calls) == 3
        assert calls[-1] is not None
        assert calls[-1].banner == "case report"
        assert "42-year-old patient" in calls[-1].excerpt
        assert meta_empty_front.paper_type == "empirical"
        assert meta_empty_front.oecd_l1 == "Social Sciences"

        # 5. Truly empty (no title, abstract, body, banner, headings) -> skips cleanly with no warnings
        empty_contents = PaperContents(
            sentences=[], sections=[], tables=[], links=[], sections_text={}
        )
        meta_blank = PaperMetadata(doi="10.1/e", title="", abstract="")
        await _classify_preparsed_metadata(empty_contents, meta_blank, "h5", settings=settings)
        assert len(calls) == 3
        assert empty_contents.processing_warnings == []
