"""Read the line of Chinese names under a title.

"罗　燕1, 2，汤　曦1，崔天蕾1△" and "孙伟臻 周宇珩 冯寿铖" follow one pattern: a family name of
one character (rarely two), a given name of one or two (rarely three), keys behind it. The
tagger learned from few Chinese papers. It splits such names wrongly, joins two
people, or takes the rest of the line for the abstract.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING

from bibr.front_tagger.contract import SYMBOL_MARKS, TaggerInput

if TYPE_CHECKING:
    from bibr.front_tagger.assemble import _Author

_HAN_RE = re.compile("[\u3400-\u4dbf\u4e00-\u9fff]")
# Japanese names are written with the same characters, but split in other places.
_KANA_RE = re.compile("[\u3041-\u3096\u30a1-\u30fa]")
_MIN_KANA = 3
_SEPARATORS = frozenset(",，、;；")
_KEY_MARKS = SYMBOL_MARKS | frozenset("△▲＊∗※★☆＃")
_BRACKETS = frozenset("()（）[]［］【】")
_LONGEST_KEY = 2
# What the people before it did: "王芳 综述，李强 审校", "王芳1，李强2 整理".
_DONE_RE = re.compile(
    "综述|综合|审校|审阅|审核|审定|审稿|整理|执笔|编译|编写|编著|编辑|"
    "翻译|译校|校对|校译|摘译|撰写|撰稿|指导|主编|主审|述评|点评|綜述|"
    "審校|審閱|審核|審定|審稿|執筆|編譯|編寫|編著|編輯|翻譯|譯校|校對|"
    "校譯|摘譯|撰寫|指導|主編|主審|述評|點評|[译校审编譯審編著撰等]"
)

# The family names of nearly everybody, in simplified and in traditional characters.
_FAMILY_NAMES = frozenset(
    "王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡余杜叶程苏魏吕丁任沈"
    "姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤"
    "温康施文牛樊葛邢安齐易乔伍庞颜倪庄聂章鲁岳翟殷詹申欧耿关兰焦俞左柳甘祝包宁尚符舒阮柯纪梅童凌毕单季裴"
    "霍涂成苗谷盛曲翁冉骆蓝路游辛靳管柴蒙鲍华喻祁蒲房滕屈饶解牟艾尤阳时穆农司卓古吉缪简车项连芦麦褚娄窦戚"
    "岑景党宫费卜冷晏席卫米柏宗瞿桂全佟应臧闵苟邬边卞姬师和仇栾隋商刁沙荣巫寇桑郎甄丛仲虞敖巩明佘池查麻苑"
    "迟邝官封谈匡鞠惠荆乐冀郁胥南班储原栗燕楚鄢劳谌奚皮粟冼蔺楼盘满闻位厉伊仝区郜海阚花权强帅屠豆朴盖练廉"
    "禹井祖漆巴丰支卿国狄平计索宣晋相初门云容敬来扈晁芮都普阙浦戈伏鹿薄邸雍辜羊阿乌母裘亓修邰赫杭况那宿鲜"
    "印逯隆茹诺战慕危玉银亢嵇公湛宾戎勾茅利呼居揭但尉冶斯元檀展阴昝智幸奉植衡富尧闭由糜曦桓卻撒萨肇"
    "張劉陳楊黃趙吳孫馬羅鄭謝許韓馮鄧蕭蔣葉蘇魏呂盧鍾鐘譚陸賈韋鄒龍賀顧龔萬錢嚴湯溫齊喬龐顏莊聶魯歐關蘭紀"
    "畢單駱藍祁饒簡項連蘆費衛閔鄔邊蓋國烏閻詹賴潘薑傅游闕鄺塗練鮑滿麥婁竇黨欒榮叢鞏遲談樂勞諶閩儲應戰"
)
_TWO_CHARACTER_FAMILY_NAME_RE = re.compile(
    "欧阳|歐陽|司马|司馬|上官|诸葛|諸葛|夏侯|皇甫|尉迟|尉遲|慕容|令狐|司徒|东方|東方|南宫|南宮|长孙|長孫|宇文|端木"
    "|呼延|淳于|申屠|鲜于|鮮于|公孙|公孫|钟离|鍾離|闻人|聞人|轩辕|軒轅|拓跋|西门|西門|东郭|東郭|独孤|獨孤"
)
_ADDRESS_RE = re.compile(
    "大学|大學|学院|學院|医院|醫院|研究所|研究院|研究室|实验室|實驗室|中心|公司|学校|學校|中学|小学|基地|委员会|管理局"
)
# What an address opens with, and what ends it: a mark, or the key of the next one. It is
# longer than a name, or says what it is an address of.
_ADDRESS_KEY_RE = re.compile(r"[\s(（\[［]*([\da-z]{1,2}\s*[.．、]?)?\s*")
_NEXT_ENTRY_RE = re.compile(
    "[,，、;；]|\\s(?=[(（\\[［]?\\s{0,3}[\\da-z]{1,2}\\s{0,3}[.．、]?\\s{0,3}[\u3400-\u9fff])"
)
_LONG_ENTRY_RE = re.compile(f"{_HAN_RE.pattern}{{6}}")
# What is said of a person among the names: "赵敏（共同第一作者）".
_PERSON_NOTE_RE = re.compile("作者|一作|贡献|貢獻|[硕碩博]士|研究生|导师|導師|教授|医师|醫師")
# Words that no name holds: "方法学" and "金标准" open like the names of 方 and 金.
_NO_NAME_RE = re.compile(
    "方法|标准|標準|研究|分析|进展|進展|应用|應用|影响|影響|评价|評價|模型|机制|機制"
    "|治疗|治療|诊断|診斷|病例|报告|報告|讨论|討論|探讨|探討|调查|調查|目的|摘要"
)
# What a line under the names opens with when it is no address.
_NO_ADDRESS_RE = re.compile(
    r"[\s\[［【(（]*(?:摘\s*要|目\s*的|关\s*键|關\s*鍵|通[信讯訊]|基金|收稿|作者简介|DOI|中图|Abstract)",
    re.IGNORECASE,
)
# The last address and a parenthesized manuscript history can share a box.
_RECEIVED_DATE_RE = re.compile(
    r"[(（]\s*\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日\s*(?:收到|收稿|修回)"
)
# "通信作者（Corresponding author）:马 艳，教授；E-mail：…", "* 通信联系人 .Tel：…, E-mail：…（卞雷）",
# "△ Corresponding author": who takes the letters.
_CONTACT_RE = re.compile(
    r"(?:通[信讯訊](?:作者|联系人|聯絡人|聯繫人)|corresponding author)\s*(?:\([^()]{0,60}\))?\)?",
    re.IGNORECASE,
)
_NOTE_MARK_RE = re.compile(r"([^\w\s()\[\]:;,.])\s*$")
# What a note says of other people, or of the paper.
_OTHER_NOTE_RE = re.compile(
    r"第一作者|共同一作|作者单位|作者單位|作者简介|作者簡介|作者贡献|作者貢獻|基金|收稿|利益冲突|利益衝突|[志致]谢|[誌致]謝"
)
# Whose address follows when it is not an author's.
_JOURNAL_RE = re.compile("编辑部|編輯部|杂志社|雜誌社|本刊|投稿")
_NOTED_EMAIL_RE = re.compile(
    r"(?:mail|邮箱|郵箱|信箱)\s*:\s*([\w.+-]+@[\w-]+(?:\.[\w-]+)+)", re.IGNORECASE
)


def _is_han(text: str) -> bool:
    return _HAN_RE.fullmatch(text) is not None


def _split_names(text: str, runs: list[list[int]]) -> list[tuple[list[int], list[int]]] | None:
    """The family and given names in *runs* of characters; ``None`` if one is no name.

    A name of two characters is often spaced to the width of three ("罗　燕").
    *text* holds the characters of all runs, in their order.
    """
    names = []
    done = 0
    if _NO_NAME_RE.search(text):
        return None
    while runs:
        run, *runs = runs
        family = 2 if _TWO_CHARACTER_FAMILY_NAME_RE.match(text, done) else 1
        if len(run) == family and runs and len(runs[0]) <= 2:
            run, *runs = [run + runs[0], *runs[1:]]
        elif len(run) == 2:
            family = 1
        # Four characters are one name, unless they can be two people: "赵敏李静".
        long_name = (
            family == 1
            and text[done] in _FAMILY_NAMES
            and text[done + 2 : done + 3] not in _FAMILY_NAMES
        )
        if not family < len(run) <= family + 2 + long_name:
            return None
        names.append((run[:family], run[family:]))
        done += len(run)
    return names


def _read_names(
    inp: TaggerInput, start: int, stop: int
) -> tuple[list[tuple[list[int], list[int], list[int]]], int, str]:
    """The names (family, given, keys) that open the words *start* to *stop*, and the word behind.

    Then what separates them: a comma, a space, or nothing for a single name.
    No names where some stand between commas and others between spaces: in
    "高橋 和夫，金子 和宏" the space is part of the name.
    """
    words = inp.words
    people: list[tuple[list[int], list[int], list[int]]] = []
    commas = spaces = False
    i = start
    while i < stop and _is_han(words[i].text):
        # The names up to the next key or comma, apart where words like "审校" follow one.
        groups: list[list[list[int]]] = [[]]
        run: list[int] = []
        while i < stop and _is_han(words[i].text):
            run.append(i)
            i += 1
            if i < stop and _is_han(words[i].text) and words[i - 1].end == words[i].start:
                continue
            if _DONE_RE.fullmatch("".join(words[k].text for k in run)):
                groups.append([])
            else:
                groups[-1].append(run)
            run = []
        found: list[tuple[list[int], list[int]]] = []
        for runs in filter(None, groups):
            names = _split_names("".join(words[k].text for run in runs for k in run), runs)
            if names is None:
                people += [(family, given, []) for family, given in found]
                return people, runs[0][0], "," if commas else " " if spaces else ""
            spaces = spaces or len(names) > 1
            found += names
        keys: list[int] = []
        while i < stop:
            text = words[i].text
            after = words[i + 1].text if i + 1 < stop else ""
            if text in _KEY_MARKS or (
                text.isdigit() and len(text) <= _LONGEST_KEY and after not in (".", "．")
            ):
                keys.append(i)
                # Repeated affiliation keys can each end in a right
                # parenthesis ("王林1)2) 李静3)"). Keep just the digits.
                if text.isdigit() and after in (")", "）"):
                    i += 1
            elif not (keys and text in _SEPARATORS and after.isdigit()):
                break
            i += 1
        people.extend((family, given, []) for family, given in found)
        if found:
            people[-1][2].extend(keys)
        while i < stop and words[i].text in _SEPARATORS:
            commas = True
            i += 1
    if commas and spaces:
        return [], start, ""
    return people, i, "," if commas else " " if spaces else ""


def _tag_address(inp: TaggerInput, tags: list[str], start: int, stop: int) -> None:
    """Tag "（1. 中南大学湘雅医院，长沙 410008；2. …）": a key, then an address up to the semicolon."""
    words = inp.words
    if received := _RECEIVED_DATE_RE.search(inp.text, words[start].start, words[stop - 1].end):
        while stop > start and words[stop - 1].end > received.start():
            stop -= 1
            if tags[stop][2:] in {"AFF_MARK", "AFFILIATION"}:
                tags[stop] = "O"
    opens = True
    for i in range(start, stop):
        text = words[i].text
        tags[i] = "O"
        if text in ";；":
            opens = True
        elif opens and (text in _BRACKETS or text in ".．、:："):
            continue
        elif opens and text.isdigit() and len(text) <= _LONGEST_KEY:
            tags[i] = "B-AFF_MARK"
        elif (
            i + 1 < stop
            or text not in _BRACKETS
            or "（" in inp.text[words[start].end : words[i].start]
        ):
            tags[i] = "B-AFFILIATION" if opens else "I-AFFILIATION"
            opens = False


def _are_known(inp: TaggerInput, people: list[tuple[list[int], list[int], list[int]]]) -> bool:
    """Whether most of the *people* have a family name that is known as one."""
    known = sum(
        inp.words[family[0]].text in _FAMILY_NAMES or len(family) > 1
        for family, _given, _keys in people
    )
    return bool(people) and 3 * known >= 2 * len(people)


def chinese_byline(inp: TaggerInput, tags: Sequence[str]) -> list[str] | None:
    """The tags with the Chinese names under the title, and the addresses below them, put right.

    ``None`` when the line under the title holds anything but Chinese names. One
    name alone counts only with a key or an address, and most names must open
    with a known family name.
    """
    words = inp.words
    boxes: dict[int, list[int]] = {}
    for i, word in enumerate(words):
        boxes.setdefault(word.region, []).append(i)
    # The tagger can mark the title in English as well.
    chinese = {box for box, inside in boxes.items() if any(_is_han(words[i].text) for i in inside)}
    titles = {word.region for word, tag in zip(words, tags, strict=True) if tag[2:] == "TITLE"}
    printed = [k for k, box in enumerate(inp.regions) if box.label == "doc_title"]
    above = max(titles & chinese, default=printed[0] if printed else -2)
    line = boxes.get(above + 1)
    if not line or above not in chinese:
        return None
    if len(_KANA_RE.findall(" ".join(box.text for box in inp.regions))) >= _MIN_KANA:
        return None  # Japanese
    start = line[0]
    people, behind, separator = _read_names(inp, start, line[-1] + 1)
    if not _are_known(inp, people):
        return None
    printed_first = {
        tag[2:]
        for word, tag in zip(words, tags, strict=True)
        if min(titles, default=above) < word.region < above and word.region not in chinese
    }
    if "FAMILY" in printed_first and min(titles) not in chinese:
        # A paper in English that ends its title page in Chinese.
        repaired = list(tags)
        again = {box for box in chinese if box > above}
        _drop_translation(inp, repaired, again, "AFFILIATION" in printed_first)
        return repaired

    def address(box: int) -> tuple[int, int] | None:
        """The words of the region *box*, if it prints an address."""
        below = boxes[box]
        text = inp.text[words[below[0]].start : words[below[-1]].end]
        if (
            _NO_ADDRESS_RE.match(text)
            or not _ADDRESS_RE.search(text)
            or "。" in text.rstrip("。 ")  # running text
        ):
            return None
        return below[0], below[-1] + 1

    # A long list goes on in the regions below.
    below = [box for box in sorted(boxes) if box > above + 1]
    while below and behind > line[-1]:
        more = boxes[below[0]]
        others, end, other = _read_names(inp, more[0], more[-1] + 1)
        alone = len(others) == 1 and not others[0][2]
        if (
            end <= more[-1]
            or not _are_known(inp, others)
            or (alone and (len(below) == 1 or address(below[1]) is None))
        ):
            break
        if other and separator and other != separator:
            if separator == " ":  # "时间 空间" over "赵敏，钱小雨": a subtitle, or no names.
                return None
            break
        people += others
        separator = separator or other
        line, behind = more, end
        below = below[1:]

    repaired = list(tags)
    addresses: list[tuple[int, int]] = []
    if behind <= line[-1]:
        rest = inp.text[words[behind].start : words[line[-1]].end]
        _, key, opening = _ADDRESS_KEY_RE.split(rest, maxsplit=1)
        entry = _NEXT_ENTRY_RE.split(opening, maxsplit=1)[0]
        if not key:  # The last name can stand in front of it: "钱小雨 江城大学医学院".
            entry = entry.split(maxsplit=1)[0] if entry else ""
        listed = not key and inp.text[: words[behind].start].rstrip()[-1:] in _SEPARATORS
        if not _ADDRESS_RE.search(entry) and (
            listed or _PERSON_NOTE_RE.search(entry) or not _LONG_ENTRY_RE.search(entry)
        ):
            return None  # Names in a form that is not read here: "钱小雨a", "买买提·艾力".
        addresses.append((behind, line[-1] + 1))
    for box in below:
        if (printed_at := address(box)) is None:
            break
        addresses.append(printed_at)
    if any(
        not _ADDRESS_RE.search(inp.text[words[a].start : words[b - 1].end]) for a, b in addresses
    ):
        return None  # The line goes on with something else.
    if len(people) == 1 and (len(people[0][1]) > 2 or (not addresses and not people[0][2])):
        return None

    for i in range(start, behind):
        repaired[i] = "O"
    for family, given, keys in people:
        for part, name in ((family, "FAMILY"), (given, "GIVEN"), (keys, "AUTHOR_MARK")):
            for k, i in enumerate(part):
                repaired[i] = f"{'I' if k else 'B'}-{name}"
    for start, stop in addresses:
        _tag_address(inp, repaired, start, stop)
    _drop_translation(inp, repaired, boxes.keys() - chinese, bool(addresses))
    return repaired


def _drop_translation(
    inp: TaggerInput, tags: list[str], again: Collection[int], addressed: bool
) -> None:
    """Take no names from the regions *again*, which print the title page in another language.

    They name the same people. Their addresses are taken when the block that
    counts has none (*addressed*).
    """
    taken = {"FAMILY", "GIVEN", "AUTHOR_MARK"} | (
        {"AFFILIATION", "AFF_MARK"} if addressed else set()
    )
    for i, word in enumerate(inp.words):
        if word.region in again and tags[i][2:] in taken:
            tags[i] = "O"


_STARS = str.maketrans("∗⁎＊", "***")
_NOTE_LENGTH = 600
# "通信作者钱小雨教授": a title follows the name without a mark.
_TITLE_OF_A_PERSON = (
    "副?教授|副?主任|副?研究员|[主住]治|住院|医[师生]|讲师|[硕博]士|院士|老师|先生|女士"
)


def _noted(text: str) -> str:
    """The text of a note, without the gaps inside its Chinese names and words."""
    text = unicodedata.normalize("NFKC", text).translate(_STARS)
    return re.sub(rf"(?<={_HAN_RE.pattern})\s+(?={_HAN_RE.pattern})", "", text)


def _named_in_note(note: str, start: int, stop: int, name: str) -> list[str] | None:
    """The names that a note gives for correspondence, by the words from *start* to *stop*.

    They stand behind these words ("通信作者：李娜，教授；王伟，教授"), in brackets behind an
    e-mail address, or in front of them ("王伟，男，教授，通信作者，E-mail: …", "李娜为通信作者").
    *name* matches the name of any author. ``None`` when the words belong to a
    sentence about something else ("通信作者感谢张敏").
    """
    behind = note[stop : stop + _NOTE_LENGTH].split("。", 1)[0]
    if other := _OTHER_NOTE_RE.search(behind):
        behind = behind[: other.start()]
    before = re.split("[。;]", note[max(0, start - _NOTE_LENGTH) : start])[-1]
    listed = re.match(
        rf"[\s:.\]】]*[为為是]?({name}(?:[、,]?{name})*)(?=\W|$|{_TITLE_OF_A_PERSON})", behind
    )
    # "钱小雨（通信作者）李娜": the brackets belong to the name in front.
    words = note[start:stop]
    closed = re.search(r"\(\s*$", before) and (
        words.count(")") > words.count("(") or behind[:1] == ")"
    )
    in_front = re.search(r"[,(、]\s*$", before) and not listed and not re.match(r"\s*:", behind)
    if closed or in_front:
        return re.findall(name, before)[-1:]
    if said := re.search(rf"({name})[为為是]\s*$", before):
        return [said[1]]
    if listed:
        found = re.findall(name, listed[1])
        for part in behind[listed.end() :].split(";")[1:]:
            if (after := re.match(rf"\s*({name})\s*,", part)) is not None:
                found.append(after[1])
        return found
    if re.match(r"\w", behind) and not re.match(r"tel|e-?mail|电话|電話|邮箱|郵箱", behind, re.I):
        return None
    return re.findall(rf"@[\w.-]+\s*\(\s*({name})\s*\)", behind)


def read_contact_notes(inp: TaggerInput, authors: Sequence[_Author]) -> bool:
    """Mark the authors that the notes of a Chinese title page name for correspondence.

    A note names them, or its mark stands behind their names. An e-mail address
    goes to the author named right in front of it or in the brackets behind it,
    or to the only one the note stands for. Returns whether an author was marked.
    """
    names = {
        name: author
        for author in authors
        if _HAN_RE.match(name := _noted("".join(s.text for s in (*author.family, *author.given))))
    }
    if not names:
        return False
    any_name = f"(?:{'|'.join(sorted(map(re.escape, names), key=len, reverse=True))})"
    marked = False
    for region in inp.regions:
        note = _noted(region.text)
        cues = list(_CONTACT_RE.finditer(note))
        for cue in cues:
            found = _named_in_note(note, cue.start(), cue.end(), any_name)
            if found is None:
                continue
            people = [names[name] for name in found]
            mark = _NOTE_MARK_RE.search(note[max(0, cue.start() - 4) : cue.start()])
            if not people and mark:
                people = [
                    a for a in authors if mark[1] in {key.translate(_STARS) for key in a.marks}
                ]
            for author in people:
                author.corresponding = marked = True
            if len({id(author) for author in people}) == 1 and not people[0].email:
                behind = note[cue.end() : cue.end() + _NOTE_LENGTH].split("。", 1)[0]
                address = _NOTED_EMAIL_RE.search(behind)
                people[0].email = address[1] if address else None
        if cues or _OTHER_NOTE_RE.search(note):
            last = 0
            for address in _NOTED_EMAIL_RE.finditer(note):
                named = re.match(
                    rf"\s*\(\s*({any_name})\s*\)", note[address.end() : address.end() + 80]
                )
                between = note[last : address.start(1)]
                last = address.end()
                before = [] if _JOURNAL_RE.search(between) else re.findall(any_name, between)
                name = named[1] if named else (before or [None])[-1]
                if name and not names[name].email:
                    names[name].email = address[1]
    return marked


__all__ = ["chinese_byline", "read_contact_notes"]
