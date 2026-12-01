"""correct_table_digits: a digit the OCR model misread in a table, corrected from the text layer."""

from bibr.ocr.table_layer_digits import correct_table_digits

_TABLE = (
    "<table><tr><td>Measure</td><td>t</td><td>df</td><td>p</td></tr>"
    "<tr><td>Recall</td><td>2.41</td><td>t(171)</td><td>.018</td></tr>"
    "<tr><td>Recognition</td><td>-0.52</td><td>t(171)</td><td>.604</td></tr></table>"
)
_LAYER = "Measure t df p\nRecall 2.41 t(111) .018\nRecognition −0.52 t(111) .604"


def test_a_misread_digit_is_corrected_from_the_layer():
    fixed, n = correct_table_digits(_TABLE, _LAYER)
    assert n == 2
    assert fixed == _TABLE.replace("t(171)", "t(111)")


def test_a_number_the_layer_also_prints_is_kept():
    # 171 occurs in the layer as often as in the table: nothing to correct.
    layer = _LAYER.replace("t(111)", "t(171)")
    assert correct_table_digits(_TABLE, layer) == (_TABLE, 0)


def test_a_difference_of_more_than_one_digit_or_of_length_is_kept():
    table = _TABLE.replace("t(171)", "t(18)")
    assert correct_table_digits(table, _LAYER) == (table, 0)
    table = _TABLE.replace("t(171)", "t(222)")
    assert correct_table_digits(table, _LAYER) == (table, 0)


def test_tags_and_attributes_are_never_touched():
    table = '<table><tr><td colspan="2">12</td></tr><tr><td>13</td><td>14</td></tr></table>'
    fixed, n = correct_table_digits(table, "12\n13 15")
    assert n == 1
    assert fixed == '<table><tr><td colspan="2">12</td></tr><tr><td>13</td><td>15</td></tr></table>'


def test_no_layer_or_no_numbers_changes_nothing():
    assert correct_table_digits(_TABLE, "") == (_TABLE, 0)
    assert correct_table_digits("<table><tr><td>a</td></tr></table>", "1 2") == (
        "<table><tr><td>a</td></tr></table>",
        0,
    )


def test_the_native_pass_keeps_a_table_regions_layer_text_and_leaves_it_to_ocr():
    from bibr.ocr.native_text import fill_native_text_and_fonts
    from tests.test_native_text_thorough import make_pdf_with_text

    pdf = make_pdf_with_text([[("Recall 2.41 t(111) .018", 72, 700), ("Body text here", 72, 400)]])
    table = {"label": "table", "task_type": "table", "bbox_2d": [0, 0, 1000, 300], "content": ""}
    fill_native_text_and_fonts(pdf, [[table]], min_chars=5)
    assert "t(111)" in table["_layer_table_text"]
    assert "Body text" not in table["_layer_table_text"]
    assert not table.get("_native_text_used")
    assert table["content"] == ""


def test_numbers_in_latex_maths_are_never_changed():
    # The layer breaks a subscript up ("βµ 10"); a script digit must not be
    # corrected from it, nor a digit in an inline maths span.
    table = (
        r"<table><tr><td>\(\beta_{00} + \beta_{01}\)</td><td>12</td></tr>"
        r"<tr><td>F(\(R^{2}\), 1764)</td><td>14</td></tr></table>"
    )
    fixed, n = correct_table_digits(table, "β00 + βµ 10\n12\nF(3, 1764)\n15")
    assert n == 1
    assert fixed == table.replace("<td>14</td>", "<td>15</td>")


def test_digits_inside_a_word_are_never_changed():
    table = "<table><tr><td>C4H10O3</td><td>JBPGM200000000</td><td>17</td></tr></table>"
    fixed, n = correct_table_digits(table, "C10H10O3 JBPGMA000000000 11")
    assert n == 1
    assert fixed == table.replace("<td>17</td>", "<td>11</td>")
