"""Deterministic repairs of NER reference fields (bibr.extract.ref_field_repair).

Each case is a real reference from the dev set with the fields the NER parser
emitted for it (trimmed to the fields the rule reads), so the tests pin both
the repair and the "leave well-formed fields alone" guards next to it.
"""

import re
import time
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from bibr.config import GlobalSettings
from bibr.extract import ref_extractor as ex
from bibr.extract.ref_field_repair import (
    drop_container_stops,
    lone_container_as_title,
    repair_ner_reference_fields,
)
from bibr.paper_contents import PaperContents


def _repair(fields: dict, text: str) -> tuple[dict, list[str]]:
    fired = repair_ner_reference_fields(fields, text)
    return fields, fired


# --- author_list_cut -----------------------------------------------------------


@pytest.mark.parametrize(
    ("byline", "between", "whole"),
    [
        (
            "Zwir, I., Del-Val, C.,",
            " Kähonen, ¨ M., Lyytikäinen, L.-P., Van Der Rijst, R., 2020. ",
            "Zwir, I., Del-Val, C., Kähonen, M., Lyytikäinen, L.-P., Van Der Rijst, R.,",
        ),
        ("Zwir, I.,", " & Cloninger, C.R. (2020). ", "Zwir, I., & Cloninger, C.R."),
        ("Zwir, I.,", " & and Cloninger, C.R. (2020). ", "Zwir, I., & and Cloninger, C.R."),
        # What stands before the year is no list of names.
        ("Zwir, I.,", " Genes and Temperament, 2nd ed. 2020. ", "Zwir, I.,"),
        ("Zwir, I.,", " 2020. ", "Zwir, I.,"),
    ],
)
def test_byline_takes_the_names_up_to_the_year(byline, between, whole):
    text = f"{byline}{between}The genetics of temperament. Mol. Psychiatry 25, 2275–2294."
    fields, fired = _repair({"authors": byline, "title": "The genetics of temperament"}, text)
    assert fields["authors"] == whole
    assert ("author_list_cut" in fired) == (whole != byline)


def test_many_names_without_a_year_are_read_at_once():
    text = f"Muster, A.,{' and Muster, A.,' * 40} Boats on two lakes."
    start = time.process_time()
    fields, _ = _repair({"authors": "Muster, A.,", "title": "Boats on two lakes"}, text)
    assert fields["authors"] == "Muster, A.,"
    assert time.process_time() - start < 1


# --- title_in_work ---------------------------------------------------------------


def test_proceedings_named_after_the_title_become_the_container():
    title = "MindBridge: a virtual platform for emotional analysis"
    work = "2025 4th International Technology Conference on Smart Computing"
    text = f"Gow S, Kell A. {title}. In: {work}. IEEE; 2025."
    fields, fired = _repair({"authors": "Gow S, Kell A", "title": f"{title}. In: {work}"}, text)
    assert (fields["title"], fields["container"]) == (title, work)
    assert "title_in_work" in fired


@pytest.mark.parametrize(
    "fields",
    [
        {"title": "Life in: a study of rooms and halls"},
        {"title": "What is held in? In: and out of the house", "container": "J Rooms"},
    ],
)
def test_in_inside_a_title_opens_no_work(fields):
    text = f"Kell A. {fields['title']}. J Rooms. 2020;4:1–9."
    fields, fired = _repair(dict(fields), text)
    assert "title_in_work" not in fired


def test_a_title_read_over_the_editors_ends_before_them():
    title, book = "Influences on eye movements", "The Handbook of Eye Movements"
    editors = "Simon P. Kell, and Stefan Moss"
    text = f"Rayne, K. (2011) {title}, in {editors} (Eds.), {book} (2011; online edn)"
    fields, fired = _repair({"title": f"{title} {book}", "editors": editors, "year": 2011}, text)
    assert (fields["title"], fields["container"]) == (title, book)
    assert "title_in_work" in fired


# --- volume_not_page, page_not_issue ---------------------------------------------


@pytest.mark.parametrize(
    ("tail", "number", "volume", "page"),
    [
        ("(2013) 7. doi: 10.1234/abc.55", "7", "7", None),
        ("(2013) 7.", "7", "7", None),
        ("(2013) p. 7.", "7", None, "7"),
        ("2013, 7.", "7", None, "7"),
        # The number of an article.
        ("(2013) 126543.", "126543", None, "126543"),
    ],
)
def test_the_one_number_behind_the_year_is_the_volume(tail, number, volume, page):
    text = f"Suli S. Protein levels in anxiety disorders. Front Integr Neurosci. {tail}"
    fields, _ = _repair(
        {
            "title": "Protein levels in anxiety disorders",
            "container": "Front Integr Neurosci",
            "year": 2013,
            "first_page": number,
        },
        text,
    )
    assert (fields.get("volume"), fields.get("first_page")) == (volume, page)


@pytest.mark.parametrize(
    ("printed", "issue", "page"),
    [
        ("5:14", None, "14"),
        ("5(14)", "14", None),
        ("15:14", "14", None),
        ("5:14 (2018), pages not given", "14", None),
    ],
)
def test_the_number_behind_a_colon_is_a_page(printed, issue, page):
    text = f"Dest, D. (2018). The one health concept. Front. Vet. Sci. {printed}."
    fields, _ = _repair(
        {
            "title": "The one health concept",
            "container": "Front. Vet. Sci.",
            "year": 2018,
            "volume": "5",
            "issue": "14",
        },
        text,
    )
    assert (fields.get("issue"), fields.get("first_page")) == (issue, page)


# --- open_bracket ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "text", "expected"),
    [
        (
            "Isolates in Bogotá (2009-2014",
            "Lara M. Isolates in Bogotá (2009-2014). PLoS One. 2016;11:e1.",
            "Isolates in Bogotá (2009-2014)",
        ),
        (
            "Sleep in shift workers [in Czech",
            "Novák J. Sleep in shift workers [in Czech]. Praha; 2004.",
            "Sleep in shift workers [in Czech]",
        ),
        # The print closes it later, or never.
        (
            "Isolates in Bogotá (2009",
            "Lara M. Isolates in Bogotá (2009 to 2014). PLoS One.",
            "Isolates in Bogotá (2009",
        ),
        ("Trials (part two)", "Lara M. Trials (part two)). PLoS One.", "Trials (part two)"),
    ],
)
def test_a_bracket_the_print_closes_right_behind_a_title_is_closed(title, text, expected):
    fields, _ = _repair({"title": title}, text)
    assert fields["title"] == expected


# --- closing_stop ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Filtration rate and outcomes.", "Filtration rate and outcomes"),
        ("Lung injury (part two).", "Lung injury (part two)"),
        ("Heat shock in E. coli and allies, etc.", "Heat shock in E. coli and allies, etc."),
        ("The rise of the U.S.", "The rise of the U.S."),
    ],
)
def test_the_stop_that_closes_a_title_in_print_is_left_out(title, expected):
    fields, _ = _repair({"title": title}, f"Park S. {title} Nat Med. 2018;43:1688–98.")
    assert fields["title"] == expected


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        (
            ["Nat Med.", "Life (Basel).", "Science.", "Front Immunol", None],
            ["Nat Med", "Life (Basel)", "Science", "Front Immunol", None],
        ),
        # Here the stops belong to the short forms.
        (["Nat. Med.", "Cell Metab.", "Science"], ["Nat. Med.", "Cell Metab.", "Science"]),
    ],
)
def test_the_stop_behind_a_journal_is_left_out_unless_the_list_spells_short_forms_with_it(
    printed, expected
):
    entries = [{"title": "A title", "container": name} for name in printed]
    drop_container_stops(entries)
    assert [fields["container"] for fields in entries] == expected


# --- web_lead_title ------------------------------------------------------------


def test_untitled_web_reference_takes_its_name_as_title():
    text = "AWS Wavelength. https://aws.amazon.com/wavelength/. Accessed 2025-07-15."
    fields, fired = _repair({"authors": "AWS Wavelength"}, text)
    assert fields["title"] == "AWS Wavelength"
    assert fields["authors"] == "AWS Wavelength"
    assert "web_lead_title" in fired


def test_web_name_runs_past_a_short_author_span():
    text = "Ettus USRP X310. https://www.ettus.com/all-products/x310-kit/. Accessed: 2025-09-13."
    fields, _ = _repair({"authors": "Ettus USRP"}, text)
    assert fields["title"] == "Ettus USRP X310"


def test_web_name_stops_at_the_date_and_keeps_a_broken_url_out():
    text = (
        "Faktör Analizi - yunus.hacettepe.edu.tr. (n.d.). Retrieved fromhttp://yunus."
        "hacettepe.edu.tr/~tonta/courses/f all2007/sb5002/sb5002-12-faktor-analizi.pdf"
        "&p=DevEx.LB.1,5459.1"
    )
    fields, _ = _repair({"authors": "Faktör"}, text)
    assert fields["title"] == "Faktör Analizi - yunus.hacettepe.edu.tr"


def test_web_name_split_into_author_and_title_is_rejoined():
    text = (
        "Saldırganlığı Önlemeye Yönelik The Effect of Psycho-Education ... (n.d.). "
        "Retrieved fromhttp://dergisosyalbil.selcuk.edu.tr/susbed/arti cle/download/236/219"
    )
    fields, _ = _repair(
        {
            "authors": "Saldırganlığı Önlemeye Yönelik",
            "title": "The Effect of Psycho-Education ...",
        },
        text,
    )
    assert fields["title"] == "Saldırganlığı Önlemeye Yönelik The Effect of Psycho-Education"


def test_truncated_web_title_is_extended_to_the_web_phrase():
    text = (
        'Timeline - Overview for "Electrical imp... in Publications - Dimensions. Available '
        "at: https://app.dimensions.ai/analytics/publication/overview/tim eline?search_mode="
        "content&year_from=1990&year_to=2021"
    )
    fields, _ = _repair({"title": 'Timeline - Overview for "Electrical imp...'}, text)
    assert (
        fields["title"] == 'Timeline - Overview for "Electrical imp... in Publications - Dimensions'
    )


def test_web_lead_leaves_a_titled_reference_alone():
    text = (
        "Aspinall, Evie. 2022. Brexit timeline. British Foreign Policy Group. "
        "Available at: https://bfpg.co.uk/timeline"
    )
    fields = {"authors": "Aspinall, Evie", "title": "Brexit timeline", "year": 2022}
    _repair(fields, text)
    assert fields["title"] == "Brexit timeline"


def test_web_lead_does_not_swallow_a_publisher_after_a_quoted_title():
    # "“Title,” Publisher, (2018), URL": the name ends at the closing quote.
    text = (
        "“Congenital Heart Disease,” National Health Service (NHS), (2018), "
        "https://www.nhs.uk/conditions/congenital-heart-disease/."
    )
    fields = {
        "container": "National Health Service (NHS),",
        "title": "“Congenital Heart Disease",
        "year": 2018,
    }
    _, fired = _repair(fields, text)
    assert fields["title"] == "“Congenital Heart Disease"
    assert fired == []


# --- author_dash_title ---------------------------------------------------------


def test_author_span_run_through_a_dash_is_split():
    text = "LIPSZYC, Delia — Domínio Público, 14 folhas mimeografadas sem indicações."
    fields, _ = _repair({"authors": "LIPSZYC, Delia — Domínio Público"}, text)
    assert fields["authors"] == "LIPSZYC, Delia"
    assert fields["title"] == "Domínio Público"


@pytest.mark.parametrize(
    ("authors", "text"),
    [
        (
            "EBEL, Petr – SCHMIDT, Ondřej",
            "EBEL, Petr – SCHMIDT, Ondřej. Z Trevisa do Brtnice: Příběhy šlechtického rodu "
            "Collalto ukryté v českých archívech (katalog výstavy)",
        ),
        (
            "BRESCHI, Marco – FORNASIN, Alessio – MANFREDINI, Matteo – ZACCHIGNA, Marianna",
            "BRESCHI, Marco – FORNASIN, Alessio – MANFREDINI, Matteo – ZACCHIGNA, Marianna. "
            "Family Composition and Remarriage in Pre-Transitional Italy: A Comparative Study.",
        ),
        (
            "Abernathy, W. J. – Clark, K. B",
            "Abernathy, W. J. – Clark, K. B. (1985): Innovation: Mapping the winds of creative "
            "destruction. Research Policy, (14): p. 3-22.",
        ),
    ],
    ids=["two-names", "four-names", "initials"],
)
def test_dash_between_co_authors_is_not_a_title_split(authors, text):
    # Czech, Slovak and Romanian lists join co-authors with a spaced dash; an
    # untitled reference whose author span holds only such a list keeps it.
    fields = {"authors": authors}
    _, fired = _repair(fields, text)
    assert fields["authors"] == authors
    assert "title" not in fields
    assert "author_dash_title" not in fired


# --- title_url_tail ------------------------------------------------------------


def test_url_at_the_end_of_the_title_is_cut():
    text = (
        "Traditional, Complementary and Integrative Medicine\n[accessed on 8 August]. "
        "Available at: https://www.who.int/health-topics/traditional-Complementary-and-"
        "integrative-medicine World Health Organization, 16 Nov, 2020."
    )
    fields = {
        "title": "Traditional, Complementary and Integrative Medicine "
        "https://www.who.int/health-topics/traditional-Complementary-and-integrative-medicine",
        "year": 2020,
    }
    _repair(fields, text)
    assert fields["title"] == "Traditional, Complementary and Integrative Medicine"


def test_word_online_inside_a_title_is_not_a_url_tail():
    text = (
        "Kuczerawy, A. (2018). The Proposed Regulation on Preventing the Dissemination of "
        "Terrorist Content Online: Safeguards and Risks for Freedom of Expression. Belgium: "
        "CDT. https://dx.doi.org/10.2139/ssrn.3296864"
    )
    title = (
        "The Proposed Regulation on Preventing the Dissemination of Terrorist Content "
        "Online: Safeguards and Risks for Freedom of Expression"
    )
    fields = {"authors": "Kuczerawy, A", "title": title, "year": 2018}
    _repair(fields, text)
    assert fields["title"] == title


@pytest.mark.parametrize(
    "title",
    [
        "Episodic memories are reconstructed, not retrieved",
        "How often is the mental lexicon accessed",
        "Making trial data available online",
    ],
)
def test_title_ending_in_a_web_word_without_a_locator_is_kept(title):
    # "retrieved", "accessed" and "available online" also end ordinary
    # titles: with no URL and no date after them they are title words.
    text = f"Smith, J. (2019). {title}. Psychological Review, 126(4), 34-56."
    fields = {"authors": "Smith, J", "title": title, "year": 2019}
    _, fired = _repair(fields, text)
    assert fields["title"] == title
    assert "title_url_tail" not in fired


def test_access_date_without_a_url_is_still_cut_from_the_title():
    text = (
        "Our World in Data. 2023. Excess mortality during the Coronavirus pandemic "
        "(COVID-19).Accessed March 22, 2023. https://ourworldindata.org/excess-mortality-covid."
    )
    fields = {
        "authors": "Our World in Data",
        "title": "Excess mortality during the Coronavirus pandemic (COVID-19).Accessed March 22, "
        "2023",
        "year": 2023,
    }
    _, fired = _repair(fields, text)
    assert fields["title"] == "Excess mortality during the Coronavirus pandemic (COVID-19)"
    assert "title_url_tail" in fired


def test_date_of_access_printed_after_a_link_is_no_part_of_it():
    link = "https://www.kbv.de/html/bundesarztregister.php"
    fields, fired = _repair(
        {"title": "Statistische Informationen", "url": f"{link}. 2025-06-19."},
        f"Statistische Informationen. 2023. {link}. 2025-06-19.",
    )
    assert fields["url"] == link
    assert "url_date_tail" in fired
    dated = "https://example.org/archive/report.2025-06-19"
    fields, fired = _repair({"title": "A report", "url": dated}, f"A report. {dated}")
    assert fields["url"] == dated


def test_web_phrase_left_hanging_before_a_url_tagged_apart_is_cut():
    head = (
        "Convenção Internacional dos Direitos da Pessoa com Deficiência (CDPD). "
        "13 de dezembro de 2006. Versão traduzida"
    )
    text = f"ONU. {head} disponível em:http://portal.mec.gov.br/index.php?option=com_docman"
    fields = {"authors": "ONU", "title": f"{head} disponível em"}
    _, fired = _repair(fields, text)
    assert fields["title"] == head
    assert "title_url_tail" in fired


def test_parenthesised_url_inside_a_name_is_kept():
    title = (
        "Surveillance, Epidemiology, and End Results (SEER) Program (www.seer.cancer.gov) "
        "SEER*Stat Database: Incidence - SEER 8 Regs Research Data"
    )
    fields = {"title": title}
    _repair(fields, title + ", Nov 2021 Sub (1975-2019).")
    assert fields["title"] == title


# --- title_quote_runon ---------------------------------------------------------


def test_quoted_title_ends_at_its_closing_quote():
    text = (
        "Aspinall, Evie. 2022. “COVID-19 Timeline.” British Foreign Policy Group, "
        "https://doi.org/https://www. bbc.co.uk/news/uk-politics-51333314."
    )
    fields = {
        "authors": "Aspinall, Evie",
        "title": "COVID-19 Timeline.” British Foreign Policy Group",
        "year": 2022,
    }
    _, fired = _repair(fields, text)
    assert fields["title"] == "COVID-19 Timeline"
    assert "title_quote_runon" in fired


def test_quotation_opening_a_title_is_not_cut():
    text = (
        "Memmert, D., & Furley, P. (2007). “I spy with my little eye!”: Breadth of "
        "attention, inattentional blindness, and tactical decision making in team sports. "
        "Journal of Sport & Exercise Psychology, 29(3)."
    )
    title = (
        "“I spy with my little eye!”: Breadth of attention, inattentional blindness, and "
        "tactical decision making in team sports"
    )
    fields = {"authors": "Memmert, D., & Furley, P", "title": title, "year": 2007}
    _repair(fields, text)
    assert fields["title"] == title


def test_quoted_phrase_before_a_tagged_container_is_not_cut():
    text = (
        "Folstein, M. F., Folstein, S. E. & McHugh, P. R. “Mini-Mental State”. A practical "
        "method for grading the cognitive state of patients for the clinician. J. Psychiatr. "
        "Res 12, 189–198 (1975)."
    )
    title = (
        "Mini-Mental State”. A practical method for grading the cognitive state of patients "
        "for the clinician"
    )
    fields = {"container": "J. Psychiatr. Res", "title": title, "year": 1975}
    _repair(fields, text)
    assert fields["title"] == title


@pytest.mark.parametrize(
    "title",
    [
        "«Biuletyn Informacyjny» żołnierzy 27 Wołyńskiej Dywizji Piechoty Armii Krajowej",
        "«Prevent the Reemergence of a New Rival». The Making of the Cheney Regional Defense "
        "Strategy, 1991-1992",
    ],
)
def test_guillemet_quotation_inside_a_title_is_not_cut(title):
    fields = {"title": title}
    _repair(fields, title + ". Available at: http://nsarchive.gwu.edu/nukevault/ebb245/.")
    assert fields["title"] == title


# --- title_dateline_tail / title_translation_bracket ---------------------------


def test_news_dateline_and_translation_leave_the_original_title():
    text = (
        "Akishev M. Vozmutiteli tikhookeanskogo spokoistviia [Disturbers of the peace of the "
        "Pacific]. Expert Online, 18.11.2011. Available at: http://expert.ru/2011/11/18/"
        "vozmutiteli-tihookeanskogo-spokojstviya/ (Accessed: 28.01.2016). (In Russian)."
    )
    fields = {
        "authors": "Akishev M",
        "title": "Vozmutiteli tikhookeanskogo spokoistviia [Disturbers of the peace of the "
        "Pacific]. Expert Online, 18.11.2011",
    }
    _, fired = _repair(fields, text)
    assert fields["title"] == "Vozmutiteli tikhookeanskogo spokoistviia"
    assert fields["container"] == "Expert Online"
    assert fields["year"] == 2011
    assert fired[:2] == ["title_dateline_tail", "title_translation_bracket"]


def test_place_and_month_closing_a_report_title_are_kept():
    # Surveillance-report titles end in "— County, State, Month YYYY"; the
    # comma before the state is no outlet's sentence break.
    title = (
        "High SARS-CoV-2 attack rate following exposure at a choir practice - Skagit County, "
        "Washington, March 2020"
    )
    text = (
        f"Hamner L, Dubbel P, Capron I, Ross A, Jordan A, Lee J, et al. {title}. MMWR Morb "
        "Mortal Wkly Rep. (2020) 69:606– 10. doi: 10.15585/mmwr.mm6919e6"
    )
    fields = {
        "authors": "Hamner L, Dubbel P, Capron I, Ross A, Jordan A, Lee J, et al",
        "title": title,
        "container": "MMWR Morb Mortal Wkly Rep",
        "year": 2020,
    }
    _, fired = _repair(fields, text)
    assert fields["title"] == title
    assert "title_dateline_tail" not in fired


def test_bracketed_english_translation_is_cut_from_a_transliterated_title():
    text = (
        "V Iuzhnoi Koree poiavitsia krupneishaia v mire voennaia baza SShA [South Korea will "
        "have the world’s largest U.S. military base]. Rossiiskaia gazeta, 15.12.2015."
    )
    fields = {
        "container": "Rossiiskaia gazeta",
        "title": "V Iuzhnoi Koree poiavitsia krupneishaia v mire voennaia baza SShA [South "
        "Korea will have the world’s largest U.S. military base].",
    }
    _repair(fields, text)
    assert fields["title"] == "V Iuzhnoi Koree poiavitsia krupneishaia v mire voennaia baza SShA"


def test_gost_material_designation_is_cut():
    title = "Особенности ценностно-смысловой сферы у студентов в период обучения в вузе"
    fields = {"title": title + " [Электронный ресурс]", "year": 2019}
    _repair(fields, title + " [Электронный ресурс] // Психология и право. 2019. Том 9.")
    assert fields["title"] == title


def test_bracket_on_an_english_title_is_kept():
    title = "The effects of feedback on learning [Doctoral dissertation, University of Utah]"
    fields = {"title": title, "year": 2019}
    _repair(fields, "Smith, J. (2019). " + title + ".")
    assert fields["title"] == title


# --- title_language_note / title_responsibility --------------------------------


def test_language_note_ends_the_title():
    text = "—(1982): Netra Yog Chikitsa (Hindi). Yog Prakshikshan Kendra Publications, Delhi."
    fields = {"title": "Netra Yog Chikitsa (Hindi). Yog Prakshikshan", "year": 1982}
    _repair(fields, text)
    assert fields["title"] == "Netra Yog Chikitsa"


def test_language_note_before_a_subtitle_colon_is_kept():
    # A colon after the note opens the subtitle: the note is inside the title.
    title = "De humani corporis fabrica (Latin): On the fabric of the human body"
    text = f"Vesalius, A. (1543). {title}. Basel: Oporinus."
    fields = {"authors": "Vesalius, A", "title": title, "year": 1543}
    _, fired = _repair(fields, text)
    assert fields["title"] == title
    assert "title_language_note" not in fired


def test_statement_of_responsibility_is_cut():
    text = (
        "Yuldashev, A. A. The influence of altitude and ambient temperature on the output "
        "power of the asynchronous motor / A. A. Yuldashev, Z. Sh. Yuldashev // Bulletin of "
        "the Student Scientific Society. – 2014. – № 3. – P. 105–106."
    )
    fields = {
        "authors": "Yuldashev, A. A",
        "title": "The influence of altitude and ambient temperature on the output power of the "
        "asynchronous motor / A. A. Yuldashev, Z. Sh. Yuldashev",
        "year": 2014,
    }
    _repair(fields, text)
    assert fields["title"] == (
        "The influence of altitude and ambient temperature on the output power of the "
        "asynchronous motor"
    )


# --- title_year_tail / title_imprint_tail --------------------------------------


def test_year_and_thesis_notes_are_cut_from_the_title():
    text = (
        "BOIN, M. N. Chuvas e erosões no oeste paulista: uma análise climatológica aplicada. "
        "2000. 264f. Tese (Doutorado em Geociências e Meio Ambiente) – Instituto Geográfico"
    )
    fields = {
        "authors": "BOIN, M. N",
        "title": "Chuvas e erosões no oeste paulista: uma análise climatológica aplicada. 2000. "
        "264f. Tese (Doutorado em Geociências e Meio Ambiente) – Instituto Geográfico",
    }
    _repair(fields, text)
    assert (
        fields["title"] == "Chuvas e erosões no oeste paulista: uma análise climatológica aplicada"
    )
    assert fields["year"] == 2000


def test_year_inside_the_title_yields_to_the_printed_publication_year():
    # The tagger's year is left out: the case is the same reference with the
    # year tag missed, which the year-tail rule used to answer with 1964.
    title = (
        "Generation and propagation of G waves from the Niigata Earthquake of June 16, 1964. "
        "Part 2. Estimation of earthquake movement, released energy, and stress-strain drop "
        "from the G wave spectrum"
    )
    text = f"Aki, K. {title}. Bull. Earthq. Res. Inst. 43, 237–239 (1965)."
    fields = {
        "authors": "Aki, K",
        "title": title,
        "container": "Bull. Earthq. Res. Inst.",
        "volume": "43",
    }
    _, fired = _repair(fields, text)
    assert fields["title"] == title
    assert fields["year"] == 1965
    assert "title_year_tail" not in fired
    assert "year_from_text" in fired


def test_year_tail_is_cut_when_the_reference_repeats_its_year():
    # Report title run on into the publisher; the year after the publisher is
    # the same one, so the year in the title is the reference's own.
    text = (
        "Wielgosz A, Jaffey J, Williams K, et al. Atlas of Cardiovascular Health in the "
        "Champlain Region, 2011. The Champlain Cardiovascular Disease Prevention Network; "
        "2011. Accessed September 25, 2024. https://haloresearch.ca/wp-content/uploads2/2011/"
        "07/ccpn-atlas.pdf"
    )
    fields = {
        "authors": "Wielgosz A, Jaffey J, Williams K, et al",
        "title": "Atlas of Cardiovascular Health in the Champlain Region, 2011. The Champlain "
        "Cardiovascular Disease Prevention Network",
    }
    _, fired = _repair(fields, text)
    assert fields["title"] == "Atlas of Cardiovascular Health in the Champlain Region"
    assert fields["year"] == 2011
    assert "title_year_tail" in fired


def test_year_tail_before_volume_and_page_is_cut_despite_a_later_year():
    # Two works merged into one segment: the year right before "17, 386" is
    # the first work's, the later 1952 belongs to the second.
    text = (
        "Engstrand. R. D., & Moeller. G. The relative legibility of ten simple geometric "
        "figures. Amer. Psychologist, 1962. 17, 386. Garner. W. R. An equal discriminability "
        "scale for loudness judgments. J. expo Psycho!.. 1952, 49. 232-238."
    )
    fields = {
        "authors": "Engstrand. R. D., & Moeller. G",
        "title": "The relative legibility of ten simple geometric figures. Amer. Psychologist, "
        "1962. 17, 386. Garner. W. R. An equal discriminability scale for loudness judgments",
        "container": "J. expo Psycho!..",
    }
    _, fired = _repair(fields, text)
    assert fields["title"] == (
        "The relative legibility of ten simple geometric figures. Amer. Psychologist"
    )
    assert fields["year"] == 1962
    assert "title_year_tail" in fired


def test_imprint_is_cut_from_the_title_and_gives_the_year():
    title = (
        "Ministério da Saúde. Passo a Passo PSE. Programa Saúde na Escola: tecendo caminhos da "
        "intersetorialidade"
    )
    text = (
        "BRASIL. " + title + ". Brasília, DF, 2011. Disponível em: <https://bvsms.saude.gov.br/"
        "bvs/publicacoes/passo_a_passo_programa_saude_escola.pdf>. Acesso em: 14 abr. 2022."
    )
    fields = {"authors": "BRASIL", "title": title + ". Brasília, DF, 2011"}
    _repair(fields, text)
    assert fields["title"] == title
    assert fields["year"] == 2011


# --- year_not_access_date / year_from_text -------------------------------------


def test_access_year_yields_to_the_printed_publication_year():
    text = (
        "CASTRO, Procópio de. “Parque Linear: a água como destaque na revitalização de rios no "
        "espaço urbano” Jornal Manuelzão, Belo Horizonte, 31 dez. 1969. Disponível em:https://"
        "www.ecodebate.com.br/2011/03/02/parque-linear/. Acesso em: 14 abr. 2022."
    )
    fields = {"authors": "CASTRO, Procópio de", "title": "Parque Linear", "year": 2022}
    _, fired = _repair(fields, text)
    assert fields["year"] == 1969
    assert "year_not_access_date" in fired


def test_missing_year_is_taken_from_the_printed_date():
    text = (
        "MUNFORD, D; LIMA, M. E. C. De C. Ensinar Ciências por Investigação: Em que estamos de "
        "acordo? Revista ensaio, V. 9, n. 1, 72-89, jan-jun. 2007. Disponível em: <https://"
        "www.scielo.br/scielo.php?script=sci_arttext&pid=S1983-21172007000100089>. Acesso "
        "em: 15 de jun. 2020."
    )
    fields = {
        "authors": "MUNFORD, D; LIMA, M. E. C. De C",
        "title": "Ensinar Ciências por Investigação: Em que estamos de acordo? Revista ensaio, "
        "V. 9, n. 1, 72-89",
    }
    _, fired = _repair(fields, text)
    assert fields["year"] == 2007
    assert fired == ["year_from_text"]


@pytest.mark.parametrize(
    ("fields", "text", "year"),
    [
        (
            {
                "authors": "DOZORTSEV, V",
                "title": "Les Editeurs, les Producteurs de Phonogrammes et de Videogrammes et Ia "
                "Protection des Oeuvres du Domaine Public, Doe. PRS/CPÍ/DP/CEG/I/?, apresentado ao "
                "Comitê de Peritos Governamentais sobre a proteção das obras do domínio público",
            },
            "DOZORTSEV, V. — Les Editeurs, les Producteurs de Phonogrammes et de Videogrammes et "
            "Ia Protection des Oeuvres du Domaine Public, Doe. PRS/CPÍ/DP/CEG/I/?, apresentado ao "
            "Comitê de Peritos Governamentais sobre a proteção das obras do domínio público, da "
            "UNESCO, reunido em Paris de 17 a 21-01-1983, 16 págs. mimeografadas.",
            1983,
        ),
        (
            {"title": "Secretary Rumsfeld Interview", "container": "The New York Times"},
            "Secretary Rumsfeld Interview // The New York Times. 12.10.2001.",
            2001,
        ),
    ],
)
def test_missing_year_falls_back_to_a_full_numeric_date(fields, text, year):
    _, fired = _repair(fields, text)
    assert fields["year"] == year
    assert fired == ["year_from_text"]


def test_a_year_in_a_date_position_wins_over_numeric_dates():
    # The citing article's history dates leak into the last reference.
    text = (
        "SPOLIN, Viola. Improvisação para o teatro. São Paulo: Perspectiva, 2010.\n"
        "Recebido: 12/7/2025"
    )
    fields = {"authors": "SPOLIN, Viola", "title": "Improvisação para o teatro"}
    _repair(fields, text)
    assert fields["year"] == 2010


@pytest.mark.parametrize(
    ("fields", "text"),
    [
        # an arXiv identifier is not a date
        (
            {"authors": "A. Chandra, M. Hairer, and H. Shen", "title": "The dynamical model"},
            "A. Chandra, M. Hairer, and H. Shen, The dynamical model. arXiv:1808.02594.",
        ),
        # a year inside the title is the title's
        (
            {
                "authors": "R. Zheng, et al.,",
                "title": "Cancer incidence and mortality in China, 2016",
            },
            "R. Zheng, et al., Cancer incidence and mortality in China, 2016, Journal of the "
            "National Cancer Center 2 (1) (2022/03/01/2022) 1–9.",
        ),
        # a year in a name, not in a date position
        (
            {"title": "Symptoms of Coronavirus"},
            "Symptoms of Coronavirus. Coronavirus Disease 2019 (COVID-19). Available at: "
            "https://www.cdc.gov/coronavirus/2019-ncov/symptoms.html.",
        ),
        # two candidate years: ambiguous
        (
            {"authors": "KROEBER, A. L", "title": "The Speech of a Zuni Child"},
            "KROEBER, A. L. The Speech of a Zuni Child. Amtr. Anthrop., 1916,18, 529—534\n"
            "9. MACNF, J. A. Vocabularies. Ped. Sem., 1919, 26, 209-233",
        ),
        # an article-history date is not the cited work's year
        (
            {"authors": "World Health Organization", "title": "The World Health Report"},
            "World Health Organization. The World Health Report. Reducing Risks, Promoting "
            "Healthy Life, Geneva 2002.\nDate of acceptance: 29-3-2016",
        ),
        # in press: no year
        (
            {"authors": "Doe, J", "title": "A study"},
            "Doe, J. (in press). A study. Journal of Studies, 2021 special issue, 3.",
        ),
    ],
)
def test_year_is_not_guessed_without_one_clear_date(fields, text):
    _repair(fields, text)
    assert "year" not in fields


def test_vancouver_tail_is_left_to_the_finalize_backfill():
    text = (
        "Carabantes N, Grosso-Becerra MV, Thomé PE. Expression of glucose transporters in "
        "Cassiopea xamachana (Bigelow, 1892) jellyfish. Mar Biol 2024;171:54."
    )
    fields = {"authors": "Carabantes N, Grosso-Becerra MV, Thomé PE"}
    _repair(fields, text)
    assert "year" not in fields


def test_well_formed_reference_is_untouched():
    text = (
        "Holder D. Electrical impedance tomography: Methods, history, and applications. "
        "CRC Press, 2005."
    )
    fields = {
        "authors": "Holder D",
        "title": "Electrical impedance tomography: Methods, history, and applications",
        "year": 2005,
    }
    before = dict(fields)
    _, fired = _repair(fields, text)
    assert fired == []
    assert fields == before


# --- Vancouver bylines and quoted titles ---------------------------------------


@pytest.mark.parametrize(
    ("authors", "text", "expected"),
    [
        (
            "Loo J, Spittle DA, Newnham",
            "Loo J, Spittle DA, Newnham M. COVID-19, immunothrombosis and venous "
            "thromboembolism: biological mechanisms. Thorax. 2021; 76(4): 412-420.",
            "Loo J, Spittle DA, Newnham M",
        ),
        (
            "Simpson",
            "Simpson D. The recurrence of memory complaints. Lancet. 2020; 395: 1-2.",
            "Simpson D",
        ),
        (
            "Moreau",
            "Moreau A: Party change: The causes and consequences. Oxford University Press; 2017.",
            "Moreau A",
        ),
    ],
)
def test_last_author_gets_back_a_dropped_single_initial(authors, text, expected):
    fields, fired = _repair({"authors": authors, "title": "x"}, text)
    assert fields["authors"] == expected
    assert "author_final_initial" in fired


@pytest.mark.parametrize(
    ("fields", "text"),
    [
        # two initials survive the tagger: nothing to restore
        (
            {"authors": "Smith JK", "title": "A study"},
            "Smith JK. A study. J Tests. 2019; 1: 1-2.",
        ),
        # the byline ends in an initial
        (
            {"authors": "Brown T", "title": "M. tuberculosis in cattle"},
            "Brown T. M. tuberculosis in cattle. Vet Rec. 2018; 2: 3-4.",
        ),
        # the capital opens the title
        (
            {"authors": "World Health Organization", "title": "M. tuberculosis report"},
            "World Health Organization M. tuberculosis report. Geneva: WHO; 2019.",
        ),
        # "et al" is no family name
        (
            {"authors": "Smith J, Brown K, et al", "title": "A study"},
            "Smith J, Brown K, et al. A study. J Tests. 2019.",
        ),
        # author-date byline: the initial follows a comma
        (
            {"authors": "Smith, J., & Brown", "title": "A study"},
            "Smith, J., & Brown, K. (2019). A study. Journal of Tests, 1, 1-2.",
        ),
    ],
)
def test_final_initial_rule_leaves_complete_bylines_alone(fields, text):
    before = dict(fields)
    _, fired = _repair(fields, text)
    assert "author_final_initial" not in fired
    assert fields["authors"] == before["authors"]


def test_colon_closing_a_byline_is_dropped():
    text = (
        "Kling CC, Kunegis J, Hartmann H, et al.: Voting behaviour and power in online "
        "democracy. Proceedings of ICWSM. 2015; 9(1): 208-217."
    )
    fields, fired = _repair(
        {"authors": "Kling CC, Kunegis J, Hartmann H, et al.:", "title": "Voting behaviour"}, text
    )
    assert fields["authors"] == "Kling CC, Kunegis J, Hartmann H, et al."
    assert "author_trailing_colon" in fired


@pytest.mark.parametrize(
    ("authors", "text", "expected"),
    [
        # Vancouver: the comma stands before "et al."
        (
            "Wielgosz A, Jaffey J, Williams K",
            "Wielgosz A, Jaffey J, Williams K, et al. Atlas of Cardiovascular Health. 2011.",
            "Wielgosz A, Jaffey J, Williams K, et al.",
        ),
        # Nature: a space only, before a title
        (
            "Deppe, U.",
            "Deppe, U. et al. A title of its own. Nature 326, 1-2 (1987).",
            "Deppe, U. et al.",
        ),
        # the last initial lost its full stop, which is printed before "et al."
        (
            "Sharma, N",
            "Sharma, N. et al. The emergence of transcriptional identity. Nature 574 (2019).",
            "Sharma, N. et al.",
        ),
        # the tagger kept the comma
        (
            "R. Zheng,",
            "R. Zheng, et al., Cancer incidence and mortality in China, J. Cancer 2 (2022) 1-9.",
            "R. Zheng, et al.",
        ),
        # a line break inside the byline and before "et al", which has no full stop
        (
            "Johnell O, Kanis JA, Odén A",
            "Johnell O, Kanis JA,\nOdén A,\net al: Mortality after fracture. Bone. 2004;15:38-42.",
            "Johnell O, Kanis JA, Odén A, et al",
        ),
        ("Eugene, S.K.", "Eugene, S.K., et. al., 2015. Montreal.", "Eugene, S.K., et. al."),
        ("Li L", "Li L & et al. Guidelines for care. 2016.", "Li L & et al."),
    ],
)
def test_et_al_printed_after_the_last_name_stays_in_the_author_list(authors, text, expected):
    fields, fired = _repair({"authors": authors, "title": "x"}, text)
    assert fields["authors"] == expected
    assert "author_et_al" in fired


@pytest.mark.parametrize(
    ("authors", "text"),
    [
        # already there
        ("Smith J, et al.", "Smith J, et al. A study of et al. J Tests. 2019."),
        # a complete list
        ("Smith J, Brown K", "Smith J, Brown K. A study. J Tests. 2019."),
        # "et al." later in the entry belongs to something else
        ("Smith J", "Smith J. A reply to Brown et al. J Tests. 2019."),
        # a word that only starts like it
        ("Smith J", "Smith J, et alia res. J Tests. 2019."),
        ("Brown K", "Brown K. Et aliud. J Tests. 2019."),
    ],
)
def test_et_al_is_added_only_where_it_closes_the_byline(authors, text):
    fields, fired = _repair({"authors": authors, "title": "x"}, text)
    assert fields["authors"] == authors
    assert "author_et_al" not in fired


def test_line_break_inside_a_hyphenated_initial_is_closed():
    fields, fired = _repair(
        {"authors": "Adler, K., Falk, L.- S., Hart, A.- G. M., & Young, É.- J."},
        "Adler, K., Falk, L.-\nS., Hart, A.-\nG. M., & Young, É.-\nJ. (2016). A title.",
    )
    assert fields["authors"] == "Adler, K., Falk, L.-S., Hart, A.-G. M., & Young, É.-J."
    assert "author_initial_hyphen_break" in fired


def test_spaced_dash_between_authors_is_not_an_initial_break():
    for authors in ("Adler, K. - Falk, L.", "Adler, K.- Falk, L.", "Adler-Falk, L. S."):
        fields, fired = _repair({"authors": authors}, f"{authors} (2016). A title.")
        assert fields["authors"] == authors
        assert "author_initial_hyphen_break" not in fired


def test_byline_tagged_as_title_moves_to_the_authors():
    fields, fired = _repair(
        {"title": "Deppe, U. et al."}, "Deppe, U. et al. Nature 326, 1-2 (1987)."
    )
    assert fields["authors"] == "Deppe, U. et al."
    assert fields["title"] is None
    assert "title_et_al_byline" in fired


def test_title_naming_et_al_is_not_a_byline():
    text = "Brown, K. Smith, J. et al. revisited. J. Tests 3, 4-5 (1990)."
    fields, fired = _repair({"title": "Smith, J. et al. revisited"}, text)
    assert fields["title"] == "Smith, J. et al. revisited"
    assert "title_et_al_byline" not in fired


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        (
            "Assessment of the effect of haze on visibility in Sumatra,”",
            "Assessment of the effect of haze on visibility in Sumatra",
        ),
        ('Single image haze removal",', "Single image haze removal"),
        ("A study of the “nudge” debate,”", "A study of the “nudge” debate"),
    ],
)
def test_closing_quote_left_on_a_title_is_dropped(title, expected):
    fields, fired = _repair({"authors": "A. Author", "title": title}, f"A. Author, “{title} 2020.")
    assert fields["title"] == expected
    assert "title_closing_quote" in fired


def test_closing_quote_check_is_linear_on_long_space_runs():
    import time

    from bibr.extract.ref_field_repair import _rule_title_closing_quote

    title = "a" + " " * 20000 + "b"
    start = time.perf_counter()
    assert not _rule_title_closing_quote({"title": title}, title)
    assert not _rule_title_closing_quote({"title": title + ' ."'}, title)
    assert time.perf_counter() - start < 0.5


@pytest.mark.parametrize(
    "title",
    [
        "“Mini-Mental State”",
        'The "hot hand" in basketball',
        "Why “nudge” works",
        # Polish/Romanian „…” and Swedish/Finnish ”…” quotes close themselves.
        "Recepcja powieści „Lalka”",
        "Studia nad „Panem Tadeuszem”",
        "Begreppet ”hem”",
        "”Vi och dom”",
    ],
)
def test_balanced_quotes_in_a_title_are_kept(title):
    fields, fired = _repair({"authors": "A. Author", "title": title}, f"A. Author. {title}. 2020.")
    assert fields["title"] == title
    assert "title_closing_quote" not in fired


@pytest.mark.parametrize(
    ("authors", "text", "expected"),
    [
        (
            "USA",
            "USA, “AirForceTimes,” https://www.example.org/news/2019/02/13/a-crash-due-to-signal-"
            "loss [Accessed on 2023-01-01].",
            "AirForceTimes",
        ),
        (
            "P. Ekman",
            "P. Ekman, “Microexpression training tool (METT),” Stanford Univ., Stanford, CA, USA, "
            "Tech. Rep., 2002.",
            "Microexpression training tool (METT)",
        ),
    ],
)
def test_untagged_quoted_title_after_the_byline_becomes_the_title(authors, text, expected):
    fields, fired = _repair({"authors": authors}, text)
    assert fields["title"] == expected
    assert "title_quoted_after_byline" in fired


def test_quotation_later_in_an_untitled_reference_is_not_its_title():
    text = "A. Author, Report on safety, Agency, 2019, see “Annex B,” p. 4."
    fields, fired = _repair({"authors": "A. Author"}, text)
    assert "title_quoted_after_byline" not in fired
    assert not fields.get("title") or fields["title"] != "Annex B"


# --- wiring --------------------------------------------------------------------


def test_list_number_before_a_name_particle_is_stripped_for_the_parser():
    refs = [
        "10 Smith J, Brown K. A study. Lancet. 2019; 1: 1-2.",
        "11 van Nieuwenhuizen D, Ambachtsheer N. Another study. BMJ. 2020; 2: 3-4.",
        "12 Jones K. A third study. JAMA. 2021; 3: 5-6.",
    ]
    assert ex._strip_enum_markers(refs) == [
        "Smith J, Brown K. A study. Lancet. 2019; 1: 1-2.",
        "van Nieuwenhuizen D, Ambachtsheer N. Another study. BMJ. 2020; 2: 3-4.",
        "Jones K. A third study. JAMA. 2021; 3: 5-6.",
    ]


def test_particle_after_a_number_stays_in_an_unnumbered_list():
    refs = [
        "Smith J. A study. Lancet. 2019.",
        "3 de mayo de 2020. Boletín oficial.",
        "Jones K. A third study. JAMA. 2021.",
    ]
    assert ex._strip_enum_markers(refs) == refs


def test_ner_parse_path_applies_the_repairs(monkeypatch):
    class _Parser:
        def parse_batch(self, texts, batch_size=32):
            return [{"authors": "AWS Wavelength"} for _ in texts]

    monkeypatch.setattr(ex, "_get_ner_parser", lambda settings, memory_mode=None: _Parser())
    extractor = ex.ReferenceExtractor(contents=None, file_hash="x", settings=GlobalSettings())
    refs = extractor._parse_references_ner_aligned(
        ["AWS Wavelength. https://aws.amazon.com/wavelength/. Accessed 2025-07-15."]
    )
    assert refs[0] is not None
    assert refs[0].title == "AWS Wavelength"


def test_ner_parse_path_leaves_out_the_stop_behind_a_journal(monkeypatch):
    class _Parser:
        def parse_batch(self, texts, batch_size=32):
            return [{"title": "A study of tides", "container": "Nat Med."} for _ in texts]

    monkeypatch.setattr(ex, "_get_ner_parser", lambda settings, memory_mode=None: _Parser())
    extractor = ex.ReferenceExtractor(contents=None, file_hash="x", settings=GlobalSettings())
    (ref,) = extractor._parse_references_ner_aligned(
        ["Kell A. A study of tides. Nat Med. (2016) 22:238–49."]
    )
    assert ref.container == "Nat Med"


# --- container repairs (#321) --------------------------------------------------


def test_container_trailing_status_and_issue_noise_stripped():
    fields, fired = _repair(
        {"container": "NIHR Open Res. in progress", "title": "Protocol for a meta-analysis"},
        "Howick J. Protocol for a meta-analysis. NIHR Open Res. in progress",
    )
    assert fields["container"] == "NIHR Open Res"
    assert "container_trailing_noise" in fired

    fields2, fired2 = _repair(
        {"container": "die hochschule. No.", "title": "Some study"},
        "Author. Some study. die hochschule. No. 2.",
    )
    assert fields2["container"] == "die hochschule"
    assert "container_trailing_noise" in fired2


def test_container_leading_prefix_restored_from_gap_and_title():
    text1 = (
        "Vogel, B.: Fast transport from Southeast Asia boundary layer sources, "
        "Atmos. Chem. Phys., 14, 123-130, 2014."
    )
    fields1, fired1 = _repair(
        {
            "title": "Fast transport from Southeast Asia boundary layer sources",
            "container": "Chem. Phys.,",
        },
        text1,
    )
    assert fields1["container"] == "Atmos. Chem. Phys.,"
    assert "container_leading_prefix" in fired1

    text2 = (
        "Leahy JG, Colwell RP (1996) Microbial degradation of hydrocarbon in the "
        "environment Microbiol. review, 55: 305-540."
    )
    fields2, _ = _repair(
        {
            "title": "Microbial degradation of hydrocarbon in the environment",
            "container": "review",
        },
        text2,
    )
    assert fields2["container"] == "Microbiol. review"

    text3 = "Johnson R, Wichern D (1998) Principal components. Applied Multivariate Statistical. Analysis 6:430–481"
    fields3, _ = _repair(
        {
            "title": "Principal components. Applied Multivariate Statistical",
            "container": "Analysis",
        },
        text3,
    )
    assert fields3["title"] == "Principal components"
    assert fields3["container"] == "Applied Multivariate Statistical. Analysis"

    # Editors in the gap must NOT be absorbed into container.
    text4 = (
        "Schreiterer, U. (2010). Die überforderte Universität. "
        "In J. Kaube (Ed.), Soziale Systeme, 16(2)."
    )
    fields4, fired4 = _repair(
        {"title": "Die überforderte Universität", "container": "Soziale Systeme"},
        text4,
    )
    assert fields4["container"] == "Soziale Systeme"
    assert "container_leading_prefix" not in fired4


def test_container_arxiv_and_in_venue_and_quote_or_vol_recovered():
    # arXiv preprint
    text1 = "Ding, B. (2023). Lenet: Lightweight segmentation. arXiv preprint arXiv:2301.04275."
    f1, _ = _repair({"title": "Lenet: Lightweight segmentation"}, text1)
    assert f1["container"] == "arXiv preprint arXiv:2301.04275"

    # In <Venue> vol. 2
    text2 = (
        "Ghazvinian, A. Mycelium-Based Bio-Composites for Architecture. "
        "In The eCAADe and SIGraDi Conference vol. 2 505–514 (2019)."
    )
    f2, _ = _repair(
        {
            "title": "Mycelium-Based Bio-Composites for Architecture",
            "volume": "2",
            "first_page": "505",
        },
        text2,
    )
    assert f2["container"] == "The eCAADe and SIGraDi Conference"

    # In: USENIX ...
    text3 = "Van Rossum G. Python programming language. In: USENIX annual technical conference, Santa Clara, CA; 2007."
    f3, _ = _repair({"title": "Python programming language"}, text3)
    assert f3["container"] == "USENIX annual technical conference, Santa Clara, CA"

    # Quoted title -> venue
    text4 = (
        "Convention (1982) “Convention on the conservation of European wild life,” "
        "European Treaty Series, 104. Available at: https://rm.coe.int/1680078aff"
    )
    f4, _ = _repair(
        {"title": "Convention on the conservation of European wild life", "volume": "104"}, text4
    )
    assert f4["container"] == "European Treaty Series"

    # Title-swallowed serial before volume(issue), pages
    text5 = "Lake, S. (2000). Low Cost Strategies for employee retention: Compensation and Benefits Review. 32(4), 65-72"
    f5, _ = _repair(
        {
            "title": "Low Cost Strategies for employee retention: Compensation and Benefits Review",
            "volume": "32",
            "first_page": "65",
        },
        text5,
    )
    assert f5["title"] == "Low Cost Strategies for employee retention"
    assert f5["container"] == "Compensation and Benefits Review"


# --- lone_container_as_title -----------------------------------------------------


def test_lone_container_of_an_untitled_entry_is_its_title():
    """A dossier, database record or web page names one work and no serial."""
    fields = {
        "authors": "Agency for Example Substances",
        "title": "",
        "container": "Substance X (CAS Number 1-2-3). Registration dossier",
        "year": 2021,
        "url": "https://example.org/dossier/1",
    }
    assert lone_container_as_title(fields)
    assert fields["title"] == "Substance X (CAS Number 1-2-3). Registration dossier"
    assert fields["container"] is None


@pytest.mark.parametrize("locator", ["volume", "issue", "first_page", "last_page"])
def test_untitled_journal_citation_keeps_its_container(locator):
    """With a volume, issue or page the container is a serial, not the work."""
    fields = {"authors": "Smith J", "title": None, "container": "J Chem Phys", locator: "110"}
    assert not lone_container_as_title(fields)
    assert fields["container"] == "J Chem Phys"
    assert not fields["title"]


def test_titled_entry_and_wordless_container_are_left_alone():
    titled = {"title": "A study", "container": "Report series"}
    assert not lone_container_as_title(titled)
    assert titled == {"title": "A study", "container": "Report series"}
    assert not lone_container_as_title({"title": "", "container": "12 (3)"})
    assert not lone_container_as_title({"title": "", "container": None})


def test_ner_path_exports_the_lone_container_as_title():
    """End to end on the NER path: the entry is titled and no longer typed by a container."""
    from unittest import mock

    from bibr.paper_contents import PaperContents

    segment = (
        "Agency for Example Substances (2021) Substance X. Registration dossier. "
        "https://example.org/dossier/1, accessed 31 Jan 2023"
    )
    parsed = {
        "authors": "Agency for Example Substances",
        "title": "",
        "container": "Substance X. Registration dossier",
        "year": 2021,
    }

    class _Parser:
        @staticmethod
        def parse_batch(segments):
            return [dict(parsed) for _ in segments]

    contents = mock.Mock(spec=PaperContents)
    contents.processing_warnings = []
    extractor = ex.ReferenceExtractor(contents, llm_client=mock.Mock())
    with mock.patch("bibr.extract.ref_extractor._get_ner_parser", return_value=_Parser()):
        (ref,) = extractor._parse_references_ner([segment])
    assert ref.title == "Substance X. Registration dossier"
    assert ref.container is None
    assert ref.bib_type != "journal_article"

    journal = dict(parsed, container="J Chem Phys", volume="110", first_page="1234")
    _Parser.parse_batch = staticmethod(lambda segments: [dict(journal) for _ in segments])
    with mock.patch("bibr.extract.ref_extractor._get_ner_parser", return_value=_Parser()):
        (ref,) = extractor._parse_references_ner(["Smith J (1999) J Chem Phys 110:1234"])
    assert ref.container == "J Chem Phys"


@pytest.mark.parametrize(
    ("text", "title", "expected_year"),
    [
        (
            "Convención Constitucional. (17 de septiembre de 1787). Constitución Política.",
            "Constitución Política",
            1787,
        ),
        (
            "TJUE. (30 de abril de 1974). Caso 155/73. European Court Reports: 411.",
            "Caso 155/73",
            1974,
        ),
        (
            "Parlamento Europeo. (7 de diciembre de 2000). Carta de los Derechos.",
            "Carta de los Derechos",
            2000,
        ),
        (
            "Dupont, A. (14 juillet 1789). Déclaration historique. Paris: Presse.",
            "Déclaration historique",
            1789,
        ),
        (
            "Müller, K. (3. Dezember 2020). Bericht über Verfahren. Berlin: Verlag.",
            "Bericht über Verfahren",
            2020,
        ),
        (
            "Rossi, M. (5 maggio 2018). Studio comparativo. Milano: Editore.",
            "Studio comparativo",
            2018,
        ),
    ],
)
def test_multilingual_dates_and_connectors_recover_year(text, title, expected_year):
    fields, fired = _repair({"title": title}, text)
    assert fields["year"] == expected_year
    assert "year_from_text" in fired


def test_no_date_reference_does_not_steal_year_from_notes():
    text = "Agency (n.d.). Environmental portal. Archived note, 2020. https://example.org/"
    fields, fired = _repair({"authors": "Agency", "title": "Environmental portal"}, text)
    assert "year" not in fields
    assert "year_from_text" not in fired


def test_page_and_paragraph_tokens_are_not_parsed_as_year():
    text = (
        "Arbitral Award Case (16 April 1938 and 11 March 1941) Volume III pp. 1905-1982. "
        "P.1965. Also available on: https://example.org/case.pdf . Accessed on 19-01-2024."
    )
    fields = {
        "title": "Arbitral Award Case (16 April 1938 and 11 March 1941) Volume III pp. 1905-1982",
        "year": 1965,
    }
    _, fired = _repair(fields, text)
    assert fields["year"] is None
    assert "year_not_page_token" in fired

    # Also test p. 1965 with a space in year_from_text fallback
    text_sp = "Smith, J. Report on boundaries. p. 1965."
    fields_sp, _ = _repair({"title": "Report on boundaries"}, text_sp)
    assert "year" not in fields_sp


def test_edited_volume_container_is_not_promoted_by_lone_container_as_title():
    # Case 1: editors field populated
    fields1 = {
        "authors": "Ali, M., Kumar, S.",
        "title": "",
        "editors": "Masood Ali and Shiv Kumar",
        "container": "Milestones in Food Legumes Research",
        "publisher": "Indian Institute of Pulses Research",
        "year": 2009,
    }
    assert not lone_container_as_title(fields1)
    assert fields1["container"] == "Milestones in Food Legumes Research"
    assert not fields1["title"]

    # Case 2: segment carries "In: ... (Eds." even without editors field
    segment = (
        "Major technological advances in pulses. In: Milestones in Food Legumes Research, "
        "(Eds. Masood Ali and Shiv Kumar). Indian Institute of Pulses Research, Kanpur."
    )
    fields2 = {"title": "", "container": "Milestones in Food Legumes Research", "year": 2009}
    assert not lone_container_as_title(fields2, segment)
    assert fields2["container"] == "Milestones in Food Legumes Research"
    assert not fields2["title"]


def test_container_city_publisher_tail_is_stripped_cleanly():
    fields1, fired1 = _repair(
        {
            "title": "Gestão do conhecimento",
            "container": (
                "Revista de Administração Pública – RAP, Rio de Janeiro: Escola Brasileira de "
                "Administração Pública e de Empresas – EBRAPE – da Fundação Getúlio Vargas – FGV"
            ),
        },
        "Author (2008). Gestão do conhecimento.",
    )
    assert fields1["container"] == "Revista de Administração Pública – RAP"
    assert "container_city_publisher_tail" in fired1

    fields2, fired2 = _repair(
        {
            "title": "As tecnologias de informação",
            "container": (
                "Ciência e Informação, Brasília: Instituto Brasileiro de Informação em Ciência e "
                "Tecnologia – IBICT"
            ),
        },
        "Author (2003). As tecnologias de informação.",
    )
    assert fields2["container"] == "Ciência e Informação"
    assert "container_city_publisher_tail" in fired2

    # Legitimate series/section subtitles must stay intact.
    for series in (
        "Proceedings of the Royal Society of London, Series B: Biological Sciences",
        "Quarterly Journal of Experimental Psychology, Section A: Human Experimental Psychology",
        "Nephrology, dialysis, transplantation: official publication of the European Dialysis Association",
    ):
        f, fired = _repair(
            {"title": "A study", "container": series}, f"Author (2020). A study. {series}."
        )
        assert f["container"] == series
        assert "container_city_publisher_tail" not in fired


@pytest.mark.parametrize(
    ("text", "expected_year"),
    [
        ("Smith, P. 1965. Early work on cognition. Journal A, 1, 1-10.", 1965),
        ("Choi Y-S. 2025. Neural correlates of memory. Journal B, 2, 11-20.", 2025),
        ("Staresina BP. 2023. Hippocampal ripples during sleep. Neuron, 111, 1-12.", 2023),
        ("Santschi F. 1919. Fourmis nouvelles du Congo. Revue Zoologique, 6, 229-240.", 1919),
        ("U.S. 2020. Census statistical abstract. Washington, DC.", 2020),
    ],
)
def test_author_initials_not_treated_as_page_tokens(text: str, expected_year: int):
    fields = {"title": "Study title", "year": expected_year}
    _, fired = _repair(fields, text)
    assert fields["year"] == expected_year
    assert "year_not_page_token" not in fired

    # Fallback year recovery when NER missed the year must also keep the year.
    fields_missing, _ = _repair({"title": "Study title"}, text)
    assert fields_missing["year"] == expected_year


@pytest.mark.parametrize(
    "text",
    [
        "Smith, J. Arbitral Award Case. Volume III P.1965.",
        "Smith, J. Report on boundaries. p. 1965.",
        "Doe, A. Archival study. s. 1965.",
        "Doe, A. Legal code commentary. § 1965.",
    ],
)
def test_lowercase_and_glued_page_tokens_still_clear_year(text: str):
    fields = {"title": "Report on boundaries", "year": 1965}
    _, fired = _repair(fields, text)
    assert fields["year"] is None
    assert "year_not_page_token" in fired


def test_ambiguous_multilingual_abbr_months_require_period():
    # English words "out", "set", "ago", "gen" without a period must not count as month tokens.
    for prose in (
        "Author (2022). Report on outcomes out of 2020 survey data.",
        "Author (2022). Benchmark evaluation on the validation set 2020 benchmark.",
        "Author (2022). Developments from years ago 2020 overview.",
        "Author (2022). Analysis of next gen 2020 hardware.",
    ):
        fields, _ = _repair({"title": "Report"}, prose)
        assert fields["year"] == 2022

    # Standalone prose without punctuation before 2020 must not extract 2020 via month rule.
    for prose in (
        "Report on outcomes out of 2020.",
        "Evaluation on the validation set 2020.",
        "Developments from years ago 2020.",
        "Analysis of next gen 2020.",
    ):
        fields, _ = _repair({"title": "Item"}, prose)
        assert "year" not in fields

    # With a trailing period, multilingual abbreviated months are recognized as dated tokens.
    for dated_text, expected_pub in (
        ("Author. Noticia. 15 out. 2020.", 2020),
        ("Author. Informes. 12 set. 2021.", 2021),
        ("Author. Artículo. 8 ago. 2019.", 2019),
    ):
        fields, _ = _repair({"title": "Item"}, dated_text)
        assert fields["year"] == expected_pub


def test_author_nd_initials_do_not_block_year_recovery():
    for text in (
        "Smith, N. D. (1996). Child development and growth. Journal of Psychology, 12, 1-10.",
        "Smith, N.D. (1996). Child development and growth. Journal of Psychology, 12, 1-10.",
    ):
        fields, fired = _repair({"title": "Child development and growth"}, text)
        assert fields["year"] == 1996
        assert "year_from_text" in fired

    for undated_text in (
        "Smith, J. (n.d.). Child development, 1996. Retrieved from https://example.org/",
        "Smith, J. (N.D.). Child development, 1996. Retrieved from https://example.org/",
        "Smith, J., n.d. Child development, 1996. Retrieved from https://example.org/",
    ):
        fields, _ = _repair({"title": "Child development, 1996"}, undated_text)
        assert "year" not in fields


def test_container_descriptive_journal_subtitles_preserved():
    for subtitle_container in (
        "Nephrology, Dialysis, Transplantation: Official Publication of the European Dialysis Association",
        "Heart, Lung and Circulation: Journal of the Australian and New Zealand Society of Cardiac Surgeons",
    ):
        fields, fired = _repair(
            {"title": "Clinical study", "container": subtitle_container},
            f"Author (2020). Clinical study. {subtitle_container}.",
        )
        assert fields["container"] == subtitle_container
        assert "container_city_publisher_tail" not in fired


def test_lone_container_as_title_ignores_org_urls():
    for url in (
        "https://www.example.org.uk/advice",
        "https://example.org.",
        "www.example.org.uk/guidance",
    ):
        segment = f"Agency (2021). Public health guidance report. {url}"
        fields = {"title": "", "container": "Public health guidance report", "year": 2021}
        assert lone_container_as_title(fields, segment)
        assert fields["title"] == "Public health guidance report"
        assert fields["container"] is None

    # Real Portuguese "(Org.)" editorial cue outside URLs still blocks promotion.
    org_segment = "Silva, J. (2020). Capítulo. In: Coletânea temática, João Pessoa (Org.)."
    org_fields = {"title": "", "container": "Coletânea temática", "year": 2020}
    assert not lone_container_as_title(org_fields, org_segment)
    assert org_fields["container"] == "Coletânea temática"

    # A sentence-ending period on a URL before "In: <Container>" preserves the boundary.
    in_proc_segment = (
        "Liu Y. (2019). Analysis of www.example.com. In: Proceedings of the Web Conference."
    )
    in_proc_fields = {
        "title": "",
        "container": "Proceedings of the Web Conference",
        "year": 2019,
    }
    assert not lone_container_as_title(in_proc_fields, in_proc_segment)
    assert in_proc_fields["container"] == "Proceedings of the Web Conference"


@pytest.mark.xfail(
    strict=True,
    reason=(
        '#146: a book-chapter DOI loses its last part ("_14") when the text layer has a '
        "space where the page prints an underscore"
    ),
)
async def test_springer_chapter_doi_keeps_the_part_behind_a_space():
    contents = PaperContents(
        sentences=[],
        sections=[],
        tables=[],
        links=[],
        sections_text={},
    )
    extractor = ex.ReferenceExtractor(
        contents,
        file_hash="h",
        llm_client=MagicMock(),
        seg_strategy="geom",
        parse_strategy="ner",
    )
    entry = (
        "Doe, J. (2012). Chapter title. In Book Title (pp. 101-120). Springer. "
        "https://doi.org/10.1007/978-3-642-28362-8 14"
    )

    async def one_entry(ref_text: str, _strategy: str) -> list[str]:
        return [ref_text]

    def parse(texts: list[str]) -> list[dict]:
        return [
            {
                "title": "Chapter title",
                "authors": "Doe, J.",
                "doi": re.search(r"10\.\d{4,9}/\S+", text).group(),
            }
            for text in texts
        ]

    parser = MagicMock()
    parser.parse_batch.side_effect = parse
    with (
        patch.object(extractor, "_segment_references", side_effect=one_entry),
        patch("bibr.extract.ref_extractor._get_ner_parser", return_value=parser),
    ):
        (reference,) = await extractor.extract(pd.DataFrame({"text": [entry], "page_number": [9]}))

    assert reference.doi == "10.1007/978-3-642-28362-8_14"


def test_web_lead_title_recovers_ellipsis_truncated_title_with_stray_container():
    # Repro 10.2478_joeb-2022-0001 bib[2]: INT8 batch=1 cut title at "Electrical imp",
    # tagged the remainder as container, and the URL contains a wrapped %22...%22 query.
    text = (
        '2. Timeline - Overview for "Electrical imp... in Publications - Dimensions. '
        "Available at: https://app.dimensions.ai/analytics/publication/overview/timeline"
        "?search_mode=content&search_text=%22Electrical impedance tomography%22 "
        "&search_type=kws. (Accessed: 11th March 2022)"
    )
    fields = {
        "title": 'Timeline - Overview for "Electrical imp',
        "container": "Publications - Dimensions",
    }
    repaired, fired = _repair(fields, text)
    assert "web_lead_title" in fired
    assert repaired["title"] == (
        'Timeline - Overview for "Electrical imp... in Publications - Dimensions'
    )
    assert repaired["container"] is None


def test_title_responsibility_cuts_bracketed_authors_and_editorial_intros():
    # Repro 10.32847_ln.2020.10-2.09 bib[4], bib[10], bib[18].
    f1, fired1 = _repair(
        {
            "title": (
                "Адміністративне право : [підручник] / "
                "[Ю.П. Битяк, В.М. Гаращук, В.В. Зуй та ін.] ; за заг"
            ),
            "year": 2010,
        },
        "Адміністративне право : [підручник] / [Ю.П. Битяк, В.М. Гаращук, В.В. Зуй та ін.] ; "
        "за заг. ред. Ю.П. Битяка. Х. : Право, 2010. 624 с.",
    )
    assert "title_responsibility" in fired1
    assert f1["title"] == "Адміністративне право : [підручник]"
    assert f1["authors"] == "Ю.П. Битяк, В.М. Гаращук, В.В. Зуй та ін"

    f2, fired2 = _repair(
        {
            "title": "Адміністративна реформа для людини: науково-практичний нарис / за заг",
            "year": 2001,
        },
        "Адміністративна реформа для людини: науково-практичний нарис / за заг. ред. І. Б. Коліушка. 2001.",
    )
    assert "title_responsibility" in fired2
    assert f2["title"] == "Адміністративна реформа для людини: науково-практичний нарис"
    assert not f2.get("authors")


def test_case_docket_author_prefix_merges_back_into_lowercase_title():
    # Repro 10.32847_ln.2020.10-2.09 bib[22]: court docket number mis-tagged as author.
    text = (
        "22. Справа 755/9215/15-ц (провадження № 14-382цс19): "
        "постанова Великої Палати Верховного Суду від 19 лютого 2020 року. "
        "URL.: https://reyestr.court.gov.ua/Review/87951334"
    )
    fields = {
        "authors": "Справа 755/9215/15-ц",
        "title": "постанова Великої Палати Верховного Суду від 19 лютого 2020 року",
        "url": "https://reyestr.court.gov.ua/Review/87951334",
    }
    repaired, fired = _repair(fields, text)
    assert "case_docket_author_prefix" in fired
    assert repaired["authors"] is None
    assert repaired["title"] == (
        "Справа 755/9215/15-ц (провадження № 14-382цс19): "
        "постанова Великої Палати Верховного Суду від 19 лютого 2020 року"
    )

    # Guard: normal author + uppercase title must never trigger.
    safe = {"authors": "Smith, J.", "title": "On court dockets"}
    _, safe_fired = _repair(safe, "Smith, J.: On court dockets. 2020.")
    assert "case_docket_author_prefix" not in safe_fired


def test_title_year_tail_handles_glued_period_and_web_trailing_comma_year():
    # Repro 10.1136_bmjnph-2021-000323 bib[19] and bib[27].
    t1 = (
        "Leicester A, Oldfield Z. An Analysis of Consumer Panel Data, IFS Working Paper "
        "W09/09. 2009.Institute for Fiscal Studies. Available: https://ifs.org.uk/wps/wp0909.pdf"
    )
    f1, fired1 = _repair(
        {
            "authors": "Leicester A, Oldfield Z",
            "title": (
                "An Analysis of Consumer Panel Data, IFS Working Paper W09/09. "
                "2009.Institute for Fiscal Studies"
            ),
        },
        t1,
    )
    assert "title_year_tail" in fired1
    assert f1["year"] == 2009
    assert f1["title"] == "An Analysis of Consumer Panel Data, IFS Working Paper W09/09"

    t2 = (
        "Department for Environment, Food and Rural Affairs. Family food 2015, 2017. "
        "Available: https://assets.publishing.service.gov.uk/familyfood-2015.pdf [Accessed 21 Feb 2022]."
    )
    f2, fired2 = _repair(
        {
            "authors": "Department for Environment, Food and Rural Affairs",
            "title": "Family food 2015, 2017",
        },
        t2,
    )
    assert "title_year_tail" in fired2
    assert f2["year"] == 2017
    assert f2["title"] == "Family food 2015"


def test_title_responsibility_excludes_imprint_publisher_and_year_from_authors():
    text = "History of Science / J. Smith. London: Routledge, 2021."
    fields, fired = _repair({"title": text}, text)
    assert "title_responsibility" in fired
    assert fields["title"] == "History of Science"
    assert fields["authors"] == "J. Smith"
    assert fields["year"] == 2021

    text_multi = "Methods in Physics / J. A. Smith, K. Brown. New York: Springer, 2020."
    f_multi, fired_multi = _repair({"title": text_multi}, text_multi)
    assert "title_responsibility" in fired_multi
    assert f_multi["title"] == "Methods in Physics"
    assert f_multi["authors"] == "J. A. Smith, K. Brown"
    assert f_multi["year"] == 2020


@pytest.mark.parametrize(
    ("title", "text"),
    [
        (
            "The Great Earthquake of March 11, 2011",
            "The Great Earthquake of March 11, 2011.",
        ),
        (
            "The Great Earthquake of March 11, 2011",
            "Author A. The Great Earthquake of March 11, 2011. Available at: https://example.org/eq",
        ),
        (
            "Climate Projections for Europe, 2050",
            "Agency. Climate Projections for Europe, 2050.",
        ),
        (
            "Climate Projections for Europe, 2050",
            "Agency. Climate Projections for Europe, 2050. Available at: https://example.org/2050",
        ),
        (
            "Reflections on Modern Ecology, 2019",
            "Smith, J. Reflections on Modern Ecology, 2019.",
        ),
    ],
)
def test_title_year_tail_preserves_event_dates_future_years_and_bare_titles(title, text):
    fields = {"title": title}
    repaired, fired = _repair(fields, text)
    assert "title_year_tail" not in fired
    assert repaired["title"] == title
    assert "year" not in repaired
