"""Sentence ends of Chinese and Japanese text (bibr/utils/wide_stops.py)."""

from __future__ import annotations

import pytest

from bibr.utils.wide_stops import cut_behind_wide_stops


def _cut(text: str) -> list[str]:
    parts = cut_behind_wide_stops([text])
    assert "".join(parts) == text
    return [part.strip() for part in parts]


@pytest.mark.parametrize(
    "parts",
    [
        ["本研究纳入52例患者。", "结果见表1。"],
        ["差异有统计学意义(P<0.05)。", "两组年龄无差异。", "见图1。"],
        ["既往研究已证实[12] 。", "本研究进一步分析。"],
        ["柱温 30 ℃。", "流动相由水和乙腈组成。"],
        ["样本量为52。", "其中12例患者失访。"],
        ["本文使用BERT模型。", "BERT由Google提出。", "2018年发表。"],
        ["研究對象為國中生。", "其中2名學生退出。"],
        ["采用SPSS软件分析数据。", "5. 预处理方案"],
        ["鉴别能力有限。", "2.3 评估预后"],
        ["多数患者完成了随访。", "79.1%的患者存活。"],
        ["シートの反りを調べた。", "次に、方法を述べる。"],
        ["結果を示す｡", "考察は次のとおり｡"],
        ["果皮障害度で評価した．", "果皮障害度は目視で調べた．"],
        ["その問題が出題された．", "Human-computer interaction はこれを扱う．"],
        # Behind a quotation or a bracket that is closed before the stop.
        ["条目如“我常常觉得孤独”。", "采用5点计分。"],
        ["“五四”以来，两者成为旗帜。", "这一说法广为流传。"],
        # A bracket that is never closed does not hide the stops behind it.
        ["主动监测(逐渐成为主要策略。", "结节可能增大。", "随访每年一次。"],
        ["评分为[12。", "随访一年。", "再次评分。"],
    ],
)
def test_a_sentence_ends_behind_a_clear_full_stop(parts: list[str]):
    assert _cut("".join(parts)) == parts


def test_the_space_behind_a_stop_stays_with_its_sentence():
    assert cut_behind_wide_stops(["目的明确了。  方法如下。\u3000结果良好。"]) == [
        "目的明确了。  ",
        "方法如下。\u3000",
        "结果良好。",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "本研究纳入52例患者。",
        "很有成就感。”",
        # A note mark or a remark behind the stop belongs to the sentence before it.
        "结论成立。[1]但是仍有争议",
        "结论成立。①但是仍有争议",
        "结论成立。〔1〕但是仍有争议",
        "真的很累。（P1）家里人都支持我",
        "とても怖かった。（笑）今は大丈夫です",
        "報告されている。1)しかし、異論もある",
        "報告されている。2,3)しかし、異論もある",
        "护士很忙。——P4",
        # A small number behind the stop can be a note mark that was raised in print.
        "影響很大。12然而仍有爭議",
        "影響很大。12《史記》亦有記載",
        "影響很大。12",
        "此前已有不少研究。1—3但样本量较小",
        # The sentence goes on behind a quotation or a bracket, or both stand inside one.
        "“我很焦虑。”这样的表述反复出现",
        "“我很累。每天都要加班。”的说法很普遍",
        '"我很累。每天都要加班。"的说法很普遍',
        "「はい。」と答えた人が多い",
        "｢はい。いいえ。｣から選ぶ",
        "回答は特になし。のみであった",
        "映画『君の名は。続編』が公開された",
        "同法（平成15年法律第57号。以下「個人情報保護法」という。）に基づく",
        "该方法（详见第一章。另见附录）已被采用",
        # Questions, calls and the full stops that also stand in names, labels and references.
        "人工智能会取代教师吗？基于扎根理论的研究",
        "なぜ人は嘘をつくのか？という問い",
        "歌曲《加油！中国》广为传唱",
        "約翰．杜威認為教育即生活",
        "信頼性係数は．87であった",
        "图１．方法的概要",
        "ア．はい　イ．いいえ",
        "張三．社會學概論．臺北：三民書局",
        "皮肤病中的修饰[J]．中南大学学报",
        "张三, 李四. 皮肤病中的修饰[J]. 中南大学学报, 2022, 47(8): 1154-1162.",
        "注。括号内为标准误",
        "1。资料与方法",
        # Decimal points and degree signs that were read as a full stop.
        "剂量为3。5 mg，每日1次",
        "平均住院时间为12。5天",
        "在37。C下培养",
        "在37 。 C下培养",
        "置于(37±0.5)。C的水浴中",
        "结果见Fig。1，两组无差异",
        "E。coli标准菌株",
        # Papers in other languages with an example or a name in these scripts.
        "Compare 他来了。我走了。 with the two clauses that are joined by a comma.",
        "공자는 이 구절에서 學而時習之。有朋自遠方來。 라고 말하며 배움의 기쁨을 강조한다.",
        "Рис。2 Схема установки",
        "The sentence 我喜欢他。 is ambiguous between two readings.",
        "Many wrote “没有。” or “不知道。” in the open field.",
        "(1) 张三昨天来了。 Zhangsan zuotian lai le ‘Zhangsan came yesterday.’",
        "The greeting 你吃了吗？ (‘Have you eaten?’) is rarely meant literally.",
        "The film Your Name (君の名は。) was released in 2016.",
        "Kindaichi, H. 金田一春彦. 1950. 国語動詞の一分類. Gengo Kenkyu 15: 48–63.",
        "金東仁.(1925). 감자. 조선문단, 4, 12-20.",
        "Was it? No! See Fig. 1. A second trial followed.",
    ],
)
def test_all_else_stays_with_the_model(text: str):
    assert cut_behind_wide_stops([text]) == [text]


def test_the_sentences_of_the_model_are_kept_and_cut_further():
    model = ["Abstract ", "目的 探讨疗效。方法 随机分组。", "Results were good. "]
    assert cut_behind_wide_stops(model) == [
        "Abstract ",
        "目的 探讨疗效。",
        "方法 随机分组。",
        "Results were good. ",
    ]
    assert cut_behind_wide_stops([]) == []


def test_a_quotation_that_the_model_cut_is_still_one_quotation():
    model = ["他说：“我很累。每天都要加班。", "孩子也没人管。”", "他低下了头。"]
    assert cut_behind_wide_stops(model) == model
