"""Lines of Chinese and Japanese text, which print no space between words."""

from __future__ import annotations

import time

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
        # A few letters between two citations.
        ("研究发现[3]\n报\n道,可能与此有关[4]。", "研究发现[3]\n报道,可能与此有关[4]。"),
        # An address in a row of them.
        (
            "车国卫(四川大学华西医院),许峰(四川\n大学华西医院),李潞",
            "车国卫(四川大学华西医院),许峰(四川大学华西医院),李潞",
        ),
        # A line that opens with something counted, not with a heading.
        ("1例重症肺炎患者的\n护理体会", "1例重症肺炎患者的护理体会"),
        ("2 型糖尿病患者自我管理\n行为的影响因素", "2 型糖尿病患者自我管理行为的影响因素"),
        (
            "随访结束。\n12个月后随访发现两组\n患者均好转。",
            "随访结束。\n12个月后随访发现两组患者均好转。",
        ),
        # What opens like an entry of a list of references, and is none.
        ("共纳入患者一百例。\n其中, 男性六十例", "共纳入患者一百例。其中, 男性六十例"),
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
        ("标 准 溶 液 进 行 测 定 ，每 个 浓 度 进 样 3", "标准溶液进行测定,每个浓度进样 3"),
        # A short word, and a short name.
        ("讨 论", "讨论"),
        ("2 结 果", "2 结果"),
        ("参 考 文 献", "参考文献"),
        ("2.1 统 计 学 方 法", "2.1 统计学方法"),
        ("通 过 改 变 代 谢", "通过改变代谢"),
        # One gap inside each name, and one between two people.
        ("罗 燕1 汤 曦2", "罗燕1 汤曦2"),
        ("罗 燕，汤 曦 崔 蕾", "罗燕,汤 曦 崔 蕾"),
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
        # Two people and more, and words that are listed.
        "罗 燕 汤 曦",
        "罗 燕 汤 曦 崔 蕾*",
        "罗 燕 汤 曦\n北京大学第三医院骨科",
        "罗 燕 汤 曦(北京大学第三医院骨科)",
        "选取患者\n罗 燕 汤 曦\n北京",
        "罗 燕 汤 曦1,2",
        "作者：罗 燕 汤 曦",
        # Two letters to choose from.
        "男 女",
        "高 中 低",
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
        "孙伟臻* 周宇珩\n冯寿铖",
        "王小明1 周宇珩\n孙伟臻1",
        "王小明1,2 周宇珩\n孙伟臻3",
        "张伟a 李娜b\n王芳c",
        "長谷川健太郎\n佐藤花子",
        # Two addresses.
        "北京大学第三医院骨科\n清华大学附属医院内科",
        "北京大学第三医院骨科,北京\n清华大学附属医院内科,北京",
        # A heading, and the labels of a title page.
        "1 对象与方法\n本研究纳入患者",
        "2.1 一般资料\n选取我院患者",
        "一、研究方法\n本研究纳入患者",
        "2.3 个体化护理\n根据患者的情况制定计划",
        "关键词：护理；睡眠\n中图分类号：R473",
        "通信作者：张伟\n电子信箱",
        # The entries of a list of references.
        "山田太郎(2010)心理学入門 東京大学出版会\n佐藤花子(2012)発達心理学 有斐閣",
        "山田 太郎(2010)心理学入門 東京大学出版会\n佐藤 花子(2012)発達心理学 有斐閣",
        "東京大学出版会\n佐藤花子(2012)発達心理学 有斐閣\n鈴木一郎(2015)認知の科学",
        "文部科学省(2010)生徒指導提要\nベネッセ教育総合研究所(2012)学習基本調査",
        "・山田太郎(2010)心理学入門\n・ジョン・スミス(2012)発達心理学",
        "张三. 心理健康研究. 心理学报。\n李四. 自我效能研究. 教育研究。",
        # A new item, and a word of another script.
        "北京大学第三医院骨科\n2. 清华大学附属医院",
        "随机分为两组\nControl",
        # A new paragraph.
        "随机分为两组。\n\n结果如下",
        # Korean prints spaces, also between its Chinese words.
        "수면의 질이 유의하게\n개선되었다",
        "선행 硏究\n結果를 보면",
        "硏 究 結 果를 보면",
    ],
)
def test_other_line_breaks_stay(printed):
    assert fix_ocr_artifacts(printed) == printed


def test_an_entry_of_a_list_of_references_opens_with_its_authors():
    printed = "张三, 李四. 心理健康研究. 心理学报。\n李四, 王五. 自我效能研究. 教育研究。"
    assert fix_ocr_artifacts(printed, reference=True) == printed
    assert "\n" not in fix_ocr_artifacts(printed)
    # The year of a title, not of an entry.
    printed = "近视防控中的应用\n专家共识(2024)[J]. 中华眼科杂志"
    assert "\n" not in fix_ocr_artifacts(printed, reference=True)


@pytest.mark.parametrize(
    "row", ["甲 ", "甲乙 ", "甲 甲乙 ", "甲,", "大学 ", "大学", "甲1 ", "张三,", "甲\n"]
)
@pytest.mark.parametrize("end", ["", "x", "\n甲", "(", "。"])
def test_a_long_row_takes_no_long_time(row, end):
    printed = row * (20_000 // len(row)) + end
    started = time.monotonic()
    fix_ocr_artifacts(printed)
    # A quadratic pattern took more than ten seconds.
    assert time.monotonic() - started < 4


def test_words_with_dots_between_them_take_no_long_time():
    printed = "\n".join(["・".join(["教育", "心理", "社会", "文化"] * 9)] * 3)
    started = time.monotonic()
    fix_ocr_artifacts(printed)
    assert time.monotonic() - started < 4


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
