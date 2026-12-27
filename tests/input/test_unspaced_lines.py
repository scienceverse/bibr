"""Lines of Chinese and Japanese text, which print no space between words."""

from __future__ import annotations

import pytest

from bibr.extract.front_role import build_front_regions
from bibr.front_tagger.contract import build_tagger_input
from bibr.input.consolidate_text import fix_ocr_artifacts, joins_unspaced
from bibr.structure.parse_text import TextHandlersMixin


@pytest.mark.parametrize(
    ("printed", "text"),
    [
        ("本研究纳入患者一百例、随机\r\n分为两组。", "本研究纳入患者一百例、随机分为两组。"),
        # bibr writes the wide comma as a narrow one.
        ("差异有统计学意义，\n说明方法有效。\n下一步", "差异有统计学意义,说明方法有效。下一步"),
        ("睡眠の質は改善し、日中の眠 \n けも減った。", "睡眠の質は改善し、日中の眠けも減った。"),
        # The last word of a title.
        ("肺癌联合治疗的\n应用", "肺癌联合治疗的应用"),
    ],
)
def test_a_line_break_inside_a_sentence_leaves_no_space(printed, text):
    assert fix_ocr_artifacts(printed) == text


SENTENCES = (
    "本研究纳入患者一百例。随机分为两组。对照组接受常规护理。试验组接受延续护理。共随访十二个月。"
)


@pytest.mark.parametrize(
    ("printed", "text"),
    [
        # A line filled with gaps.
        ("采 用 协 方 差 分 析 ，P < 0.05", "采用协方差分析,P < 0.05"),
        ("所有分析均遵循\n意 向 性 分 析 原 则", "所有分析均遵循意向性分析原则"),
        # A short word, and a short name.
        ("讨 论", "讨论"),
        ("2 结 果", "2 结果"),
        ("参 考 文 献", "参考文献"),
        ("[24] 张 骞, 高雅仪. 竞争与博弈", "[24] 张骞, 高雅仪. 竞争与博弈"),
        # In a sentence, also a letter beside a word.
        (
            f"{SENTENCES}组间采 用 协 方 差 分 析 ，结 果如表一。",
            f"{SENTENCES}组间采用协方差分析,结果如表一。",
        ),
        (
            f"{SENTENCES}口服 组 12 例,运行逻 辑,识 别不同制度。",
            f"{SENTENCES}口服组 12 例,运行逻辑,识别不同制度。",
        ),
        # A heading in front of its sentence.
        (
            f"目 的 探讨护理的效果。方法 选 取患者。{SENTENCES}",
            f"目的 探讨护理的效果。方法 选取患者。{SENTENCES}",
        ),
    ],
)
def test_the_gaps_between_the_letters_of_a_word_go(printed, text):
    assert fix_ocr_artifacts(printed) == text


@pytest.mark.parametrize(
    "printed",
    [
        # Two people, and words that are listed.
        "罗 燕 汤 曦",
        "湿浊证 证候分布规律 海昆肾喜 疗效",
        "口服 组",
        "2.1 研究对象 选取住院患者",
    ],
)
def test_the_gaps_between_words_stay(printed):
    assert fix_ocr_artifacts(printed) == printed


@pytest.mark.parametrize(
    "printed",
    [
        # Two people, not one.
        "孙伟臻 周宇珩\n冯寿铖 李明",
        "孙伟臻\n周宇珩",
        "孙伟臻\n北京大学第三医院骨科",
        # A new item, and a word of another script.
        "北京大学第三医院骨科\n2. 清华大学附属医院",
        "随机分为两组\nControl",
        # A new paragraph.
        "随机分为两组。\n\n结果如下",
        # Korean prints spaces.
        "수면의 질이 유의하게\n개선되었다",
    ],
)
def test_other_line_breaks_stay(printed):
    assert fix_ocr_artifacts(printed) == printed


def test_a_sentence_goes_on_in_the_next_column_without_a_space():
    join = TextHandlersMixin._join_parts
    assert join("对照组接受常规", "护理,试验组接受") == ("对照组接受常规", "")
    assert join("对照组接受常规,\n", " 护理") == ("对照组接受常规,", "")
    assert join("共纳入", "120 例") == ("共纳入", " ")
    assert join("The control group", "护理") == ("The control group", " ")
    assert joins_unspaced("常规", "护理")
    assert not joins_unspaced("", "护理")
    assert not joins_unspaced("常规", "")


def test_the_title_and_the_names_under_it():
    rows = [
        {"label": "doc_title", "content": "压力事件对青少年自伤的影响\r\n与缓解"},
        {"label": "text", "content": "孙伟臻 周宇珩\n冯寿铖 李明"},
        # A family name and a given name set apart, as journals print short names.
        {"label": "text", "content": "罗 燕 汤 曦 崔 蕾"},
    ]
    pages = [[{**row, "bbox_2d": [100, 90 * n, 800, 90 * n + 40]} for n, row in enumerate(rows)]]
    title, names, short = build_tagger_input(build_front_regions(pages)).text.split("\n")
    assert title == "压力事件对青少年自伤的影响与缓解"
    assert names == "孙伟臻 周宇珩 冯寿铖 李明"
    assert short == "罗 燕 汤 曦 崔 蕾"


def test_the_wide_brackets_of_a_citation_are_plain_ones():
    assert fix_ocr_artifacts("该材料可重复使用［3-5］。") == "该材料可重复使用[3-5]。"
