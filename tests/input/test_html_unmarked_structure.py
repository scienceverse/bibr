"""HTML and ePub text, headings and reference lists that no element marks.

Found in the non-PDF sweep after #215 (a Word manuscript with hand-bolded
headings had no reference list):

- Text sitting directly in a ``<div>`` (ScienceDirect writes its paragraphs
  so), in a ``<dd>`` or in citeproc's ``<div class="csl-entry">`` was dropped:
  a page written that way failed to parse, and a pandoc or Quarto page or
  ePub lost its whole reference list.
- HTML that Word or Google Docs exports from such a manuscript has no heading
  elements, only bold paragraphs, so it had the same problem as the .docx.
- A UTF-8 page without an encoding declaration was read as windows-1252.
- Each ePub chapter's ``<title>`` would have become body text.
"""

from __future__ import annotations

import io
import zipfile

import pytest

from bibr.extract.ref_locator import RefLocator
from bibr.input.epub_native import EpubParser
from bibr.input.html_native import HtmlParser, inspect_html
from bibr.paper_contents import CanonicalSection


def _parse(html: str | bytes):
    data = html.encode("utf-8") if isinstance(html, str) else html
    ok, soup = inspect_html(data)
    assert ok
    parser = HtmlParser(data, parsed_soup=soup)
    contents = parser.parse()
    _segment(parser, contents)
    return contents


def _segment(parser, contents) -> None:
    parser.apply_segmentation(
        contents, [[entry.text] for entry in parser.assembler.entries if entry.needs_segmentation]
    )


def _page(body: str, head: str = "<title>A study</title>") -> str:
    return (
        f'<!doctype html><html><head><meta charset="utf-8">{head}</head><body>{body}</body></html>'
    )


def _headers(contents) -> list[str]:
    return [section.header for section in contents.sections[1:]]


def _texts(contents, header: str | None = None) -> list[str]:
    if header is None:
        return [s.text for s in contents.sentences]
    ids = {s.section_id for s in contents.sections if s.header == header}
    return [s.text for s in contents.sentences if s.section_id in ids]


REFS = [
    "Smith, J. (2020). A paper. Journal of Things, 1, 1-2.",
    "Jones, K. (2019). Another paper. Journal of Things, 2, 3-4.",
]


class TestTextOutsideParagraphs:
    def test_a_page_of_div_paragraphs_parses(self):
        """ScienceDirect's body paragraphs are ``<div>``s; such a page failed
        with "HTML input did not contain parseable article content"."""
        contents = _parse(
            _page(
                "<article><h1>A study</h1><section><h2>1. Introduction</h2>"
                '<div class="u-margin-s-bottom">Body text <a href="#b1">[1]</a> here.</div>'
                "<div><span>A span <b>in bold</b></span> too.</div></section></article>"
            )
        )

        assert _texts(contents, "1. Introduction") == [
            "Body text [1] here.",
            "A span in bold too.",
        ]

    def test_text_around_blocks_keeps_its_order(self):
        contents = _parse(
            _page(
                "<h1>A study</h1><div>Lead text <p>A paragraph.</p>tail text</div>"
                '<a href="https://example.org"><div>A block inside a link</div></a>'
            )
        )

        assert _texts(contents) == [
            "Lead text",
            "A paragraph.",
            "tail text",
            "A block inside a link",
        ]

    def test_a_definition_list_of_references_reads_each_entry_with_its_label(self):
        contents = _parse(
            _page(
                "<h1>A study</h1><h2>Intro</h2><p>Text [1].</p><h2>References</h2>"
                f"<dl><dt>[1]</dt><dd>{REFS[0]}</dd><dt>[2]</dt><dd>{REFS[1]}</dd></dl>"
            )
        )

        assert contents.native_ref_strings == [f"[1] {REFS[0]}", f"[2] {REFS[1]}"]


class TestCiteprocReferences:
    """pandoc and Quarto write the list as ``<div id="refs">`` of
    ``<div class="csl-entry">``, under a heading or under none."""

    _REFS_DIV = (
        '<div id="refs" class="references csl-bib-body hanging-indent" role="list">'
        + "".join(
            f'<div id="ref-{i}" class="csl-entry" role="listitem">{ref}</div>'
            for i, ref in enumerate(REFS)
        )
        + "</div>"
    )

    @pytest.mark.parametrize("heading", ["", '<h1 class="unnumbered">References</h1>'])
    def test_the_list_is_read(self, heading):
        contents = _parse(
            _page(f"<h1>Introduction</h1><p>Text (Smith 2020).</p>{heading}{self._REFS_DIV}")
        )

        assert _headers(contents) == ["Introduction", "References"]
        assert contents.native_ref_strings == REFS
        assert contents.sections[-1].section_type == CanonicalSection.REFERENCES

    def test_a_pandoc_epub_keeps_its_list_and_drops_chapter_titles(self):
        def chapter(title: str, body: str) -> str:
            return (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<html xmlns="http://www.w3.org/1999/xhtml"><head><meta charset="utf-8"/>'
                f"<title>{title}</title></head><body>{body}</body></html>"
            )

        chapters = {
            "ch001.xhtml": chapter(
                "Introduction", "<section><h1>Introduction</h1><p>Text café.</p></section>"
            ),
            "ch002.xhtml": chapter(
                "References",
                f'<section><h1 class="unnumbered">References</h1>{self._REFS_DIV}</section>',
            ),
        }
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
            zf.writestr(
                "META-INF/container.xml",
                '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" '
                'version="1.0"><rootfiles><rootfile full-path="EPUB/content.opf" '
                'media-type="application/oebps-package+xml"/></rootfiles></container>',
            )
            zf.writestr(
                "EPUB/content.opf",
                '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
                '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
                "<dc:title>A study</dc:title></metadata><manifest>"
                + "".join(
                    f'<item id="c{i}" href="{name}" media-type="application/xhtml+xml"/>'
                    for i, name in enumerate(chapters)
                )
                + "</manifest><spine>"
                + "".join(f'<itemref idref="c{i}"/>' for i in range(len(chapters)))
                + "</spine></package>",
            )
            for name, text in chapters.items():
                zf.writestr(f"EPUB/{name}", text)
        parser = EpubParser(buf.getvalue())
        contents = parser.parse()
        _segment(parser, contents)

        assert _headers(contents) == ["Introduction", "References"]
        assert _texts(contents) == ["Text café.", *REFS]
        assert contents.native_ref_strings == REFS


class TestWordProcessorExports:
    def test_word_html_with_bold_headings_and_a_bibliography(self):
        """Word's "Save as Web Page" of the #215 manuscript: Normal paragraphs
        in bold for headings, the list in the Bibliography style."""
        contents = _parse(
            _page(
                '<div class="WordSection1">'
                '<p class="MsoNormal"><b><span lang="EN-US">Method</span></b></p>'
                '<p class="MsoNormal"><span lang="EN-US">We did it (Smith, 2020).</span></p>'
                '<p class="MsoNormal"><b>Discussion</b></p>'
                '<p class="MsoNormal">It worked (Jones, 2019).</p>'
                + "".join(f'<p class="MsoBibliography">{ref}</p>' for ref in REFS)
                + '<p class="MsoNormal">Table 1</p>'
                "</div>"
            )
        )

        assert _headers(contents) == ["Method", "Discussion", "References"]
        assert contents.native_ref_strings == REFS
        assert _texts(contents, "Discussion") == ["It worked (Jones, 2019).", "Table 1"]
        assert RefLocator(contents).collect_reference_rows()["text"].tolist() == REFS

    def test_google_docs_html_bolds_with_font_weight(self):
        contents = _parse(
            _page(
                '<p class="c1"><span class="c3" style="font-weight:700">Method</span></p>'
                '<p class="c1"><span>We did it (Smith, 2020).</span></p>'
                '<p class="c1"><span style="font-weight: bold">References</span></p>'
                + "".join(f'<p class="c1"><span>{ref}</span></p>' for ref in REFS)
            )
        )

        assert _headers(contents) == ["Method", "References"]
        assert contents.native_ref_strings == REFS

    def test_bold_paragraphs_are_body_text_on_a_page_with_headings(self):
        contents = _parse(
            _page("<h1>A study</h1><h2>Intro</h2><p><b>An emphasised remark</b></p><p>Text.</p>")
        )

        assert _headers(contents) == ["A study", "Intro"]

    def test_a_references_paragraph_heads_the_list_on_a_page_with_headings(self):
        contents = _parse(
            _page(
                "<h1>A study</h1><h2>Intro</h2><p>Text.</p><p><strong>References</strong></p>"
                + "".join(f"<p>{ref}</p>" for ref in REFS)
            )
        )

        assert _headers(contents) == ["A study", "Intro", "References"]
        assert [s.level for s in contents.sections[1:]] == [1, 2, 2]
        assert contents.native_ref_strings == REFS


class TestReferenceHeadings:
    @pytest.mark.parametrize("heading", ["Literature Cited", "Reference list", "Literatur"])
    def test_other_reference_headings_type_the_section(self, heading):
        contents = _parse(
            _page(
                f"<h1>A study</h1><h2>Intro</h2><p>Text.</p><h2>{heading}</h2>"
                f"<ol><li>{REFS[0]}</li></ol>"
            )
        )

        assert contents.sections[-1].section_type == CanonicalSection.REFERENCES
        assert contents.native_ref_strings == [REFS[0]]

    def test_a_first_heading_reading_references_is_not_the_title(self):
        """A page without a title takes its first heading as one, which turned
        a lone "References" heading into the title and its list into body text."""
        contents = _parse(_page(f"<h2>References</h2><ol><li>{REFS[0]}</li></ol>", head=""))

        assert contents.sections[-1].section_type == CanonicalSection.REFERENCES
        assert contents.native_ref_strings == [REFS[0]]

    def test_what_follows_a_reference_list_is_not_a_reference(self):
        contents = _parse(
            _page(
                "<h1>A study</h1><h2>Intro</h2><p>Text.</p><h2>References</h2>"
                f'<ol><li>{REFS[0]}</li></ol><p><a href="#">Download references</a></p>'
            )
        )

        assert contents.native_ref_strings == [REFS[0]]
        assert _texts(contents, "Intro") == ["Text.", "Download references"]


_POLISH = (
    "Celem badania była ocena związku między poziomem lęku a jakością życia u pacjentów. "
    "Do badania włączono stu chorych, których poproszono o wypełnienie kwestionariusza."
)
_CROATIAN = (
    "Također je moguće da je među ženama veća razlika. "
    "Češće su tražile liječenje i značajno više pomoći."
)


class TestEncoding:
    def test_undeclared_utf8_is_read_as_utf8(self):
        html = "<html><body><h1>T</h1><p>“Café” – naïve</p></body></html>".encode()

        assert _texts(_parse(html)) == ["“Café” – naïve"]

    def test_a_declared_encoding_still_wins(self):
        html = (
            '<html><head><meta charset="windows-1252"></head>'
            "<body><h1>T</h1><p>caf\xe9</p></body></html>"
        ).encode("cp1252")

        assert _texts(_parse(html)) == ["café"]

    @pytest.mark.parametrize("parser", ["lxml", "html5lib"])
    @pytest.mark.parametrize(
        ("head", "text", "encoding"),
        [
            ("", "España", "cp1252"),
            ("", "a naïve reader", "cp1252"),
            ("", "“Niños” – 5 °C • 10 €", "cp1252"),
            # A browser reads iso-8859-1 and us-ascii as windows-1252 too.
            ('<meta charset="iso-8859-1">', "“España” – naïve", "cp1252"),
            ('<meta charset="us-ascii">', "“España”", "cp1252"),
            # The declaration is wrong: the bytes cannot be UTF-8 or UTF-16, or are UTF-8.
            ('<meta charset="utf-8">', "“España” – naïve", "cp1252"),
            ('<meta charset="utf-16">', "“España” – naïve", "cp1252"),
            ('<meta charset="iso-8859-1">', "“España” – naïve", "utf-8"),
            ('<meta charset="iso-8859-1">', "“España” \x1b", "utf-8"),
            ('<meta name="description" content="a charset">', "“España”", "utf-8"),
            # The declaration is right.
            ('<meta charset="utf-8">', "“España” – 日本", "utf-8"),
            ('<meta charset="Shift_JIS">', "この論文は日本語です", "shift_jis"),
            ('<meta charset="GB18030">', "本研究调查了大学生", "gb18030"),
            # "①" is one of the signs only Windows's Shift_JIS has.
            ('<meta charset="Shift_JIS">', "①この論文", "cp932"),
            ('<meta charset="ISO-2022-JP">', "この論文", "iso2022_jp"),
            ('<meta charset="KOI8-R">', "Результаты исследования", "koi8_r"),
            ('<meta charset="ISO-8859-2">', "Zażółć gęślą jaźń", "iso8859_2"),
            # Encodings that browsers do not read, but Python does.
            ('<meta charset="iso-2022-kr">', "이 연구의 목적", "iso2022_kr"),
            ('<meta charset="ibm850">', "El niño comió la piña", "cp850"),
            # This name stands for no characters.
            ('<meta charset="x-user-defined">', "Результаты исследования", "cp1251"),
            # The declaration comes late, or an earlier one is a comment.
            (
                "<style>" + "p{margin:0}\n" * 500 + '</style><meta charset="windows-1250">',
                "Zażółć",
                "cp1250",
            ),
            ('<!-- <meta charset="KOI8-R"> --><meta charset="windows-1250">', "Zażółć", "cp1250"),
            # A byte-order mark goes before the declaration.
            ('<meta charset="iso-8859-1">', "España", "utf-8-sig"),
            ('<meta charset="iso-8859-1">', "España", "utf-16"),
        ],
    )
    def test_a_page_is_read_in_the_encoding_it_is_written_in(self, parser, head, text, encoding):
        html = f"<html><head>{head}</head><body><h1>T</h1><p>{text}</p></body></html>"

        _, soup = inspect_html(html.encode(encoding), parser=parser)

        # On Windows, lxml leaves the control character out of the text.
        assert soup.p.get_text().replace("\x1b", "") == text.replace("\x1b", "")

    @pytest.mark.parametrize("parser", ["lxml", "html5lib"])
    @pytest.mark.parametrize(
        ("declared", "meta", "text", "encoding"),
        [
            ("ISO-8859-1", "", "“España” – naïve", "cp1252"),
            ("UTF-8", "", "“España” – naïve", "cp1252"),
            ("ISO-8859-1", "", "“España” – naïve", "utf-8"),
            ("ISO-8859-2", "", "Zażółć gęślą jaźń", "iso8859_2"),
            # HTML goes by the <meta>.
            ("ISO-8859-1", '<meta charset="windows-1251" />', "Результаты", "cp1251"),
            ("UTF-8", '<meta charset="windows-1251" />', "Результаты", "cp1251"),
        ],
    )
    def test_an_xml_declaration_names_the_encoding(self, parser, declared, meta, text, encoding):
        html = (
            f'<?xml version="1.0" encoding="{declared}"?>\n'
            f'<html xmlns="http://www.w3.org/1999/xhtml"><head>{meta}</head>'
            f"<body><h1>T</h1><p>{text}</p></body></html>"
        )

        _, soup = inspect_html(html.encode(encoding), parser=parser)

        assert soup.p.get_text() == text

    @pytest.mark.parametrize(
        ("text", "encoding"),
        [
            (_POLISH, "cp1250"),
            (
                "Cílem studie bylo zhodnotit vztah mezi úzkostí a kvalitou života u pacientů. "
                "Do studie bylo zařazeno sto dvacet nemocných, kteří vyplnili dotazník.",
                "cp1250",
            ),
            (
                "Cieľom štúdie bolo zhodnotiť vzťah medzi úzkosťou a kvalitou života ľudí. "
                "Päť dôvodov môže viesť k tomu, že sa vôbec necítia lepšie, pokiaľ sú sami.",
                "cp1250",
            ),
            (
                "A különbségek jelentősek, bár kicsik voltak, különösen a nők és a szülők "
                "körében. A betegek kérdőívet töltöttek ki, és a szerzők köszönetet mondanak.",
                "cp1250",
            ),
            (_CROATIAN, "cp1250"),
            (
                "Scopul studiului a fost să evalueze relaţia dintre anxietate şi calitatea "
                "vieţii. Pacienţii au completat un chestionar în două şedinţe.",
                "cp1250",
            ),
            (
                "Tyrimo tikslas buvo įvertinti nerimo ir gyvenimo kokybės ryšį tarp sergančių "
                "pacientų. Į tyrimą įtraukta šimtas ligonių, kurie užpildė klausimyną.",
                "cp1257",
            ),
            (
                "Pētījuma mērķis bija novērtēt saistību starp trauksmi un dzīves kvalitāti. "
                "Pacienti aizpildīja anketu, un atšķirības bija būtiskas, kaut arī nelielas.",
                "cp1257",
            ),
            (
                "Bu çalışmanın amacı, hastalarda kaygı düzeyi ile yaşam kalitesi arasındaki "
                "ilişkiyi değerlendirmektir. Çalışmaya yüz yirmi hasta alınmıştır.",
                "cp1254",
            ),
            # "š", "ž" and "ą" stand at other bytes here, which are signs in windows-1252.
            (_POLISH, "iso8859_2"),
            (_CROATIAN, "iso8859_2"),
        ],
    )
    def test_an_undeclared_page_is_read_in_the_encoding_its_letters_fit(self, text, encoding):
        html = f"<html><body><h1>T</h1><p>{text}</p></body></html>"

        assert " ".join(_texts(_parse(html.encode(encoding)))) == text

    @pytest.mark.parametrize(
        "text",
        [
            "El análisis será más rápido, está más cerca, es más fácil y además útil cada año.",
            "Le rôle du contrôle a été évalué à côté du diplôme.",
            "La relació és més dèbil, però això també passà a la població, segons l’anàlisi.",
            "Forsøket viser større forskjeller for ærlige søkere, særlig før prøven.",
            "Õpilased võtsid õppetööst osa ja võrdlesid õhtul võõrkeelt.",
            "Für die Förderung danken wir; höhere Angst fällt während großer Prüfungen auf.",
            "A avaliação não é só uma questão de saúde: três opções têm relação às condições.",
            "Það er ekki ljóst hvað þetta þýðir fyrir líðan sjúklinga á næstu árum.",
            # Names from many countries do not make an English page Czech.
            "Sørensen, García, Rivière, Fernández, Bjørn, Hélène, Møller, Pérez, Jørgensen.",
            # Neither do a few foreign words, and two languages fit no single alphabet.
            "A naïve guest ate smørrebrød and a crème at the café.",
            "Según la investigación, el análisis mostró una relación más débil. "
            "Tämän työn tehtävänä on hyvä elämä näissä.",
            # Quotation marks are not in ISO-8859-2, whatever the letters.
            "The items “vežbe”, “masaže”, “drenaže” and “režime” ask für one’s treatment.",
            # Units are no Slovak letters.
            "We gave 5 µl, 10 µl, 20 µl, 40 µg, 80 µg and 160 µg to each group.",
        ],
    )
    def test_an_undeclared_western_page_is_read_as_windows_1252(self, text):
        html = f"<html><body><h1>T</h1><p>{text}</p></body></html>"

        assert _texts(_parse(html.encode("cp1252"))) == [text]

    @pytest.mark.parametrize("filler", ["\xa0" * 6 + "x ", "—" * 40 + " "])
    def test_rows_of_one_sign_are_not_the_words_of_another_script(self, filler):
        html = f"<html><body><h1>T</h1><p>El niño “España”</p><p>{filler * 20}</p></body></html>"

        assert _texts(_parse(html.encode("cp1252")))[0] == "El niño “España”"

    @pytest.mark.parametrize("parser", ["lxml", "html5lib"])
    @pytest.mark.parametrize(
        ("text", "encoding"),
        [
            ("この論文は日本語の文章を含みます。", "shift_jis"),
            ("Результаты исследования", "cp1251"),
        ],
    )
    def test_an_undeclared_page_in_another_script_is_not_windows_1252(self, parser, text, encoding):
        html = f"<html><body><h1>T</h1><p>{text}</p></body></html>"

        _, soup = inspect_html(html.encode(encoding), parser=parser)

        assert soup.p.get_text() == text

    @pytest.mark.parametrize("parser", ["lxml", "html5lib"])
    @pytest.mark.parametrize(
        ("head", "pasted"),
        [("", "It’s"), ('<meta charset="utf-8">', "The “aim” – it’s the “aim” of the study")],
    )
    def test_a_utf8_page_keeps_its_letters_beside_foreign_bytes(self, parser, head, pasted):
        html = f"<html><head>{head}</head><body><h1>T</h1><p>naïve café</p><p>".encode()
        html += pasted.encode("cp1252") + b"</p></body></html>"

        _, soup = inspect_html(html, parser=parser)

        assert [p.get_text() for p in soup.find_all("p")] == ["naïve café", pasted]

    @pytest.mark.parametrize("parser", ["lxml", "html5lib"])
    def test_a_byte_the_encoding_does_not_define_keeps_the_page(self, parser):
        html = b'<meta charset="windows-1252"><h1>T</h1><p>Espa\xf1a</p><p>\x9d</p>'

        _, soup = inspect_html(html, parser=parser)

        assert soup.p.get_text() == "España"
