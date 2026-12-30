"""The line of names under a Chinese title. Every name, title and address is invented."""

from __future__ import annotations

import time

import pytest

from bibr.front_tagger.assemble import assemble
from bibr.front_tagger.chinese_names import chinese_byline

from .helpers import label, tagger_input

TITLE = "社区老年人睡眠质量的影响因素研究"
ABSTRACT = (
    "目的 了解社区老年人的睡眠质量及其影响因素。方法 对三个社区的四百名老年人进行问卷调查。"
    "结果 女性的睡眠质量低于男性，经常锻炼者的睡眠质量较高。结论 应当鼓励老年人参加锻炼。"
)
SCHOOL = "江城大学医学院，江城 430000"
HOSPITAL = "江城市中心医院 神经内科，江城 430000"
BYLINE = "赵　敏1, 2，钱小雨1，欧阳明2△"
ADDRESSES = f"（1. {SCHOOL}；2. {HOSPITAL}）"


def _read(*rows, notes=(), spans=()):
    """The authors, where the tagger finds the title, the abstract and *spans* (in the notes)."""
    text = [("text", row) for row in rows]
    behind = [("text", note) for note in notes]
    inp = tagger_input(("doc_title", TITLE), *text, ("abstract", ABSTRACT), *behind)
    tags = label(inp, ("TITLE", TITLE), ("ABSTRACT", ABSTRACT), *spans)
    found = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert found.title_keywords.title == TITLE
    return found.byline.authors if found.byline else []


def test_names_keys_and_addresses():
    authors = _read(BYLINE, ADDRESSES)

    assert [(a.family, a.given, a.affiliation) for a in authors] == [
        ("赵", "敏", f"{SCHOOL}; {HOSPITAL}"),
        ("钱", "小雨", SCHOOL),
        ("欧阳", "明", HOSPITAL),
    ]


def test_repeated_numeric_keys_with_closing_parentheses():
    authors = _read("赵敏1)2) 钱小雨1） 欧阳明2)", ADDRESSES)
    assert [(a.family, a.given, a.affiliation) for a in authors] == [
        ("赵", "敏", f"{SCHOOL}; {HOSPITAL}"),
        ("钱", "小雨", SCHOOL),
        ("欧阳", "明", HOSPITAL),
    ]


@pytest.mark.parametrize(
    "history", ["(2021 年 8 月 2 日收到; 2021 年 10 月 23 日收到修改稿)", "（2022年5月1日收稿）"]
)
def test_a_manuscript_history_in_the_last_address_box_is_no_affiliation(history):
    authors = _read("赵敏1) 钱小雨2)", f"1) ({SCHOOL})", f"2) ({HOSPITAL}) {history}")
    assert [a.affiliation for a in authors] == [SCHOOL, HOSPITAL]


@pytest.mark.parametrize(
    "byline",
    ["赵敏 钱小雨 欧阳明 李 静", "赵敏，钱小雨，欧阳明，李静", "赵　敏、钱小雨、欧阳明、李　静"],
)
def test_names_without_keys(byline):
    authors = _read(byline, SCHOOL)

    assert [(a.family, a.given) for a in authors] == [
        ("赵", "敏"),
        ("钱", "小雨"),
        ("欧阳", "明"),
        ("李", "静"),
    ]
    assert {a.affiliation for a in authors} == {SCHOOL}


@pytest.mark.parametrize("behind", [[SCHOOL], [ADDRESSES], [], ["通信作者：吴宁，教授"]])
def test_a_long_list_goes_on_in_the_regions_below(behind):
    rows = ["赵敏1，钱小雨1，欧阳明2", "黄山雅美1，孙一凡2", "吴宁2"]

    authors = _read(*rows, *behind)

    names = [a.family + " " + a.given for a in authors]
    assert names == ["赵 敏", "钱 小雨", "欧阳 明", "黄 山雅美", "孙 一凡", "吴 宁"]
    assert all(a.affiliation for a in authors) == bool({SCHOOL, ADDRESSES} & {*behind})


def test_two_people_without_a_gap_are_not_one_name():
    assert _read("赵敏李静，钱小雨", SCHOOL) == []


@pytest.mark.parametrize(
    "below", ["方法", "关键词", "安全性评价", "文献综述", "赵敏曾在三个社区工作。"]
)
def test_what_stands_below_the_names_is_no_further_name(below):
    authors = _read("赵敏 钱小雨", below)

    assert [a.family + a.given for a in authors] == ["赵敏", "钱小雨"]


@pytest.mark.parametrize(
    "below", ["摘　要　目的　了解睡眠。", "关键词 抑郁 焦虑", "提要 本文 讨论 睡眠。", "孙丽 周静"]
)
def test_short_words_below_names_with_commas_are_no_further_names(below):
    authors = _read("赵敏，钱小雨", below)

    assert [a.family + a.given for a in authors] == ["赵敏", "钱小雨"]


@pytest.mark.parametrize("behind", [[SCHOOL], []])
def test_one_name_in_a_row_of_its_own_needs_an_address_below(behind):
    authors = _read("赵敏 钱小雨", "欧阳明", *behind)

    assert [a.family + a.given for a in authors] == ["赵敏", "钱小雨", *["欧阳明"] * len(behind)]


@pytest.mark.parametrize(
    "line", ["赵敏1 综述，钱小雨2 审校", "赵敏1，钱小雨2 整理", "赵敏1 钱小雨2 等"]
)
def test_what_somebody_did_is_no_name(line):
    authors = _read(line, ADDRESSES)

    assert [(a.family + a.given, a.affiliation) for a in authors] == [
        ("赵敏", SCHOOL),
        ("钱小雨", HOSPITAL),
    ]


def test_the_title_in_english_does_not_hide_the_names():
    english = "Sleep quality of older people in three towns"
    notes = [english, "Min ZHAO, Xiaoyu QIAN"]

    authors = _read("赵敏 钱小雨", SCHOOL, notes=notes, spans=[("TITLE", english)])

    assert [(a.family, a.given) for a in authors] == [("赵", "敏"), ("钱", "小雨")]


def test_names_in_english_below_are_the_same_people():
    school = "School of Medicine, River City University"
    notes = ["Min ZHAO, Xiaoyu QIAN", school]
    spans = [("GIVEN", "Xiaoyu"), ("FAMILY", "QIAN"), ("AFFILIATION", school)]

    # The Chinese block prints no address, so the English one counts.
    authors = _read("赵敏 钱小雨", notes=notes, spans=spans)
    assert [(a.family + a.given, a.affiliation) for a in authors] == [
        ("赵敏", school),
        ("钱小雨", school),
    ]
    authors = _read("赵敏 钱小雨", SCHOOL, notes=notes, spans=spans)
    assert [(a.family + a.given, a.affiliation) for a in authors] == [
        ("赵敏", SCHOOL),
        ("钱小雨", SCHOOL),
    ]


def test_a_title_page_in_english_that_ends_in_chinese_names_its_people_once():
    title, school = "Sleep Quality of Older People", "School of Medicine, River City University"
    abstract = "We asked older people of three towns about their sleep."
    inp = tagger_input(
        ("doc_title", title),
        ("text", "Min ZHAO, Xiaoyu QIAN"),
        ("text", school),
        ("abstract", abstract),
        ("doc_title", TITLE),
        ("text", "赵敏，钱小雨"),
        ("text", SCHOOL),
        ("abstract", ABSTRACT),
    )
    english = [("GIVEN", "Min"), ("FAMILY", "ZHAO"), ("GIVEN", "Xiaoyu"), ("FAMILY", "QIAN")]
    tags = label(
        inp,
        ("TITLE", title),
        *english,
        ("AFFILIATION", school),
        ("ABSTRACT", abstract),
        ("TITLE", TITLE),
        *[("FAMILY", "赵"), ("GIVEN", "敏"), ("FAMILY", "钱"), ("GIVEN", "小雨")],
        ("AFFILIATION", SCHOOL),
    )

    found = assemble(inp, tags, [1.0] * len(tags), rules=True)

    assert found.title_keywords.title == title
    assert [(a.family, a.given, a.affiliation) for a in found.byline.authors] == [
        ("ZHAO", "Min", school),
        ("QIAN", "Xiaoyu", school),
    ]


def test_names_and_address_in_one_region():
    authors = _read(f"赵敏1，钱小雨2\n{ADDRESSES}")

    assert [(a.family + a.given, a.affiliation) for a in authors] == [
        ("赵敏", SCHOOL),
        ("钱小雨", HOSPITAL),
    ]


@pytest.mark.parametrize(
    "line",
    [
        "赵敏1-2，钱小雨1",
        "赵敏a，钱小雨b",
        "赵敏1，钱小雨（通信作者）2",
        "赵敏1（共同第一作者），钱小雨2",
        "赵敏1，阿卜杜热依木江2，钱小雨1",
        "赵敏1，买买提·艾力2",
        "赵敏1，John Smith2",
        "赵敏，钱小雨",
    ],
)
@pytest.mark.parametrize("address", [f"1.{SCHOOL}；2.{HOSPITAL}", SCHOOL])
def test_names_in_a_form_that_is_not_read_are_no_addresses(line, address):
    if line == "赵敏，钱小雨" and address != SCHOOL:
        pytest.skip("the key of the address parts it from the names")
    inp = tagger_input(("doc_title", TITLE), ("text", f"{line}\n{address}"), ("abstract", ABSTRACT))
    assert chinese_byline(inp, label(inp, ("TITLE", TITLE))) is None


def test_what_the_tagger_reads_in_such_a_form_stands():
    line = "赵敏a，钱小雨b\na.江城大学医学院；b.江城市中心医院"
    inp = tagger_input(("doc_title", TITLE), ("text", line), ("abstract", ABSTRACT))
    names = [("FAMILY", "赵"), ("GIVEN", "敏"), ("FAMILY", "钱"), ("GIVEN", "小雨")]
    tags = label(inp, ("TITLE", TITLE), *names, ("ABSTRACT", ABSTRACT))

    byline = assemble(inp, tags, [1.0] * len(tags), rules=True).byline

    assert [a.family + a.given for a in byline.authors] == ["赵敏", "钱小雨"]


@pytest.mark.parametrize(
    "address",
    [
        "江城省检验检测认证总院，检测技术研究院，江城 430000",
        "（1. 江城省 江城市中心医院，江城 430000）",
        "（１．江城省 江城市中心医院，江城 430000）",
    ],
)
def test_addresses_below_the_names_in_their_region(address):
    authors = _read(f"赵敏1，钱小雨1\n{address}")

    assert [a.family + a.given for a in authors] == ["赵敏", "钱小雨"]
    assert all("江城 430000" in a.affiliation for a in authors)


@pytest.mark.parametrize(
    ("words", "names"),
    [
        ("时间 空间", "赵敏，钱小雨"),
        ("金标准 方法学", "赵敏 钱小雨"),
        ("金标准 方法学", "赵敏1 钱小雨2"),
    ],
)
def test_a_line_of_words_over_the_names_is_not_read(words, names):
    lines = [("text", words), ("text", names), ("text", SCHOOL)]
    inp = tagger_input(("doc_title", TITLE), *lines, ("abstract", ABSTRACT))
    assert chinese_byline(inp, label(inp, ("TITLE", TITLE))) is None


@pytest.mark.parametrize(
    ("note", "corresponding", "emails"),
    [
        # The note names the author.
        (
            "通信作者（Corresponding author）：钱小雨，教授；E-mail：qian@example.edu.cn",
            ["钱小雨"],
            {"钱小雨": "qian@example.edu.cn"},
        ),
        # It prints the author's mark.
        (
            "△ 通信作者，E-mail：ouyang@example.edu.cn",
            ["欧阳明"],
            {"欧阳明": "ouyang@example.edu.cn"},
        ),
        # It gives the names behind the addresses.
        (
            "* 通信联系人. Tel：027-5550100, E-mail：min@example.edu.cn（赵敏）；"
            "E-mail：qian@example.edu.cn（钱小雨）",
            ["赵敏", "钱小雨"],
            {"赵敏": "min@example.edu.cn", "钱小雨": "qian@example.edu.cn"},
        ),
        # The first author's address stands beside.
        (
            "[作者简介] 赵敏（1990—），女，博士，E-mail：min@example.edu.cn "
            "[通信作者] 欧阳明，E-mail：ouyang@example.edu.cn",
            ["欧阳明"],
            {"赵敏": "min@example.edu.cn", "欧阳明": "ouyang@example.edu.cn"},
        ),
        # The name stands in front of the label, and other people behind it.
        (
            "作者简介：钱小雨（1980—），男，教授，通信作者，E-mail：qian@example.edu.cn。"
            "赵敏（1990—），女，硕士研究生，E-mail：min@example.edu.cn",
            ["钱小雨"],
            {"赵敏": "min@example.edu.cn", "钱小雨": "qian@example.edu.cn"},
        ),
        ("欧阳明（通信作者），男，教授。赵敏，女，博士", ["欧阳明"], {}),
        ("通信作者：欧阳明，教授；钱小雨，讲师。赵敏负责数据收集", ["钱小雨", "欧阳明"], {}),
        # No mark behind the first author, or a sentence.
        (
            "第一作者：赵敏，硕士，通信作者 钱小雨，教授，E-mail：qian@example.edu.cn",
            ["钱小雨"],
            {"钱小雨": "qian@example.edu.cn"},
        ),
        (
            "第一作者：赵敏，硕士，通信作者钱小雨教授，E-mail：qian@example.edu.cn",
            ["钱小雨"],
            {"钱小雨": "qian@example.edu.cn"},
        ),
        ("第一作者：赵敏（通信作者（Corresponding author）：钱小雨，教授）", ["钱小雨"], {}),
        ("赵敏，钱小雨，欧阳明为本文作者，通信作者为钱小雨", ["钱小雨"], {}),
        ("本文由三个社区合作完成，欧阳明为通信作者", ["欧阳明"], {}),
        # It tells what the authors did, or thanks one.
        ("通信作者：欧阳明；作者贡献：赵敏、钱小雨负责数据收集", ["欧阳明"], {}),
        ("利益冲突：通信作者声明无利益冲突；赵敏、钱小雨无利益冲突", [], {}),
        ("致谢 通信作者感谢赵敏在数据收集中的帮助", [], {}),
        # The address of the journal.
        ("基金项目：江城科学基金（赵敏主持的项目）。编辑部E-mail：editor@example.org", [], {}),
    ],
)
def test_who_takes_the_letters(note, corresponding, emails):
    authors = _read(BYLINE, ADDRESSES, notes=[note])

    assert [a.family + a.given for a in authors if a.corresponding] == corresponding
    assert {a.family + a.given: a.email for a in authors if a.email} == emails


def test_the_same_names_in_english_below_are_no_further_authors():
    english = "ZHAO Min1, 2, QIAN Xiaoyu1, OUYANG Ming2"
    address = "1. School of Medicine, Jiangcheng University, Jiangcheng 430000, China"
    authors = _read(
        BYLINE,
        ADDRESSES,
        notes=["Sleep Quality of Older People", english, address],
        spans=[
            ("FAMILY", "ZHAO"),
            ("GIVEN", "Min"),
            ("AUTHOR_MARK", "1"),
            ("FAMILY", "QIAN"),
            ("GIVEN", "Xiaoyu"),
            ("AFF_MARK", "1"),
            ("AFFILIATION", address[3:]),
        ],
    )

    assert [a.family + a.given for a in authors] == ["赵敏", "钱小雨", "欧阳明"]
    assert not any("Jiangcheng" in (a.affiliation or "") for a in authors)


@pytest.mark.parametrize(
    "line",
    [
        # Japanese names, a sentence, a date and a heading.
        "山田太郎1，鈴木花子2",
        "本文讨论了睡眠的问题。",
        "收稿日期：2026-01-12",
        "摘要",
        # Only one name, without a key or an address.
        "赵敏",
        "ZHAO Min1, QIAN Xiaoyu2",
    ],
)
def test_a_line_that_is_not_read(line):
    inp = tagger_input(("doc_title", TITLE), ("text", line), ("abstract", ABSTRACT))
    assert chinese_byline(inp, label(inp, ("TITLE", TITLE))) is None


@pytest.mark.parametrize("line", ["高橋 和夫，金子 和宏1", "高橋 和夫　金子 和宏　石川 直樹"])
def test_japanese_names_are_not_read(line):
    title, abstract = "高血圧患者における看護の検討", "目的：患者に対する看護の効果を検討した。"
    inp = tagger_input(("doc_title", title), ("text", line), ("abstract", abstract))
    assert chinese_byline(inp, label(inp, ("TITLE", title))) is None


def test_a_space_beside_commas_is_part_of_a_name():
    # A Japanese title page can go without kana.
    inp = tagger_input(("doc_title", TITLE), ("text", "高橋 和夫，金子 和宏1"))
    assert chinese_byline(inp, label(inp, ("TITLE", TITLE))) is None


def test_a_long_gap_behind_the_names_takes_no_long_time():
    inp = tagger_input(("doc_title", TITLE), ("text", "赵敏，钱小雨 1" + " " * 20_000 + "x"))
    tags = label(inp, ("TITLE", TITLE))
    started = time.monotonic()
    chinese_byline(inp, tags)
    # A quadratic pattern took more than ten seconds.
    assert time.monotonic() - started < 2


def test_chinese_names_under_an_english_title_are_not_read():
    title = "Sleep Quality of Older People"
    inp = tagger_input(("doc_title", title), ("text", BYLINE), ("text", ADDRESSES))
    assert chinese_byline(inp, label(inp, ("TITLE", title))) is None
