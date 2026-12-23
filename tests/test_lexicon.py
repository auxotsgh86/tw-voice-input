"""LexiconStep 與詞庫載入驗證單元測試。"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from app.postprocess.base import StepContext
from app.postprocess.lexicon import (
    CorrectionRule,
    LexiconData,
    LexiconFormatError,
    LexiconStep,
    load_lexicon,
)

REPO_LEXICON_PATH = Path(__file__).resolve().parent.parent / "lexicon" / "lexicon.yaml"


def _ctx(text: str, lexicon: LexiconData) -> StepContext:
    """建立供單元測試使用的唯讀 StepContext。"""
    return StepContext(text=text, lexicon=lexicon)


def test_default_lexicon_all_corrections() -> None:
    """驗證初始 lexicon.yaml 中的每一條誤辨對照皆能正確替換。"""
    lexicon = load_lexicon(REPO_LEXICON_PATH)
    step = LexiconStep(lexicon)

    cases = [
        ("我想吃章魚鴨", "我想吃薑母鴨", "章魚鴨", "薑母鴨"),
        ("今晚煮江母鴨", "今晚煮薑母鴨", "江母鴨", "薑母鴨"),
        ("去市場買壓腿", "去市場買鴨腿", "壓腿", "鴨腿"),
        ("不要加零酸鹽", "不要加磷酸鹽", "零酸鹽", "磷酸鹽"),
        ("幫我叫福芬達外送", "幫我叫foodpanda外送", "福芬達", "foodpanda"),
        ("點一碗綿線狐", "點一碗麵線糊", "綿線狐", "麵線糊"),
        ("叫我主一道菜", "教我煮一道菜", "叫我主", "教我煮"),
    ]
    for source, expected, exp_from, exp_to in cases:
        result = step.process(_ctx(source, lexicon))
        assert result.text == expected
        assert len(result.corrections) == 1
        corr = result.corrections[0]
        assert corr.from_text == exp_from
        assert corr.to == exp_to
        assert corr.step == "lexicon"
        assert result.text[corr.start : corr.start + len(corr.to)] == corr.to


def test_protect_prevents_false_correction() -> None:
    """驗證保護詞生效：叫我主管不被改動，叫我主一道菜正常修正。"""
    lexicon = load_lexicon(REPO_LEXICON_PATH)
    step = LexiconStep(lexicon)

    for protected_sentence in [
        "叫我主管來一下",
        "請叫我主任確認",
        "叫我主持這場會議",
        "叫我主人回來",
        "叫我主動聯絡",
    ]:
        result = step.process(_ctx(protected_sentence, lexicon))
        assert result.text == protected_sentence
        assert result.corrections == []

    normal = step.process(_ctx("叫我主一道菜", lexicon))
    assert normal.text == "教我煮一道菜"
    assert len(normal.corrections) == 1


def test_longest_match_first_and_no_chained_replacement() -> None:
    """驗證長詞優先且單次掃描不發生連鎖替換（A->B 後不會再 B->C）。"""
    lexicon = LexiconData(
        terms_by_category={},
        corrections=(
            CorrectionRule(wrong="甲乙", right="丙丁"),
            CorrectionRule(wrong="丙丁", right="戊己"),
            CorrectionRule(wrong="甲乙丙", right="長詞結果"),
        ),
        global_protect=(),
    )
    step = LexiconStep(lexicon)

    # 長詞優先：「甲乙丙」應優先於「甲乙」
    res_long = step.process(_ctx("測試甲乙丙結束", lexicon))
    assert res_long.text == "測試長詞結果結束"

    # 不連鎖替換：「甲乙」換成「丙丁」後不可再被換成「戊己」
    res_no_chain = step.process(_ctx("測試甲乙結束", lexicon))
    assert res_no_chain.text == "測試丙丁結束"
    assert len(res_no_chain.corrections) == 1


def test_english_case_insensitive_and_word_boundary() -> None:
    """驗證英文詞不分大小寫正規化，且遵守字詞邊界不改動其他英文單字內部。"""
    lexicon = load_lexicon(REPO_LEXICON_PATH)
    step = LexiconStep(lexicon)

    res1 = step.process(_ctx("我用 Foodpanda 和 FOODPANDA 叫外送", lexicon))
    assert res1.text == "我用 foodpanda 和 foodpanda 叫外送"
    assert len(res1.corrections) == 2

    res2 = step.process(_ctx("用 uber eats 訂晚餐", lexicon))
    assert res2.text == "用 Uber Eats 訂晚餐"
    assert len(res2.corrections) == 1

    # 英文已經是正確大小寫時不計入 corrections
    res_same = step.process(_ctx("我用 foodpanda 點餐", lexicon))
    assert res_same.text == "我用 foodpanda 點餐"
    assert res_same.corrections == []

    # 嵌在其他英文字母或數字中間時不可誤改
    res_boundary = step.process(_ctx("myFoodpandaApp foodpanda2 xFOODPANDAy", lexicon))
    assert res_boundary.text == "myFoodpandaApp foodpanda2 xFOODPANDAy"
    assert res_boundary.corrections == []


def test_invalid_lexicon_error_points_to_file_index_and_field(tmp_path: Path) -> None:
    """驗證詞庫格式錯誤時，中文錯誤訊息會指出檔案名稱、第幾筆與哪個欄位。"""
    bad_yaml = tmp_path / "broken_lexicon.yaml"
    bad_yaml.write_text(
        "terms:\n  stock: [天鈺]\ncorrections:\n  - wrong: 章魚鴨\n    right: 薑母鴨\n  - wrong: 壓腿\n",
        encoding="utf-8",
    )

    with pytest.raises(LexiconFormatError) as exc_info:
        load_lexicon(bad_yaml)

    msg = str(exc_info.value)
    assert "broken_lexicon.yaml" in msg
    assert "第 2 筆" in msg
    assert "right" in msg


def test_merge_conflict_prefers_manual_and_logs_without_words(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """驗證雙檔衝突時以 lexicon.yaml 為準，且 log 警告不記錄實際詞彙內容。"""
    manual = tmp_path / "lexicon.yaml"
    manual.write_text(
        "terms: {}\ncorrections:\n  - { wrong: 章魚鴨, right: 薑母鴨 }\nprotect: []\n",
        encoding="utf-8",
    )
    user = tmp_path / "user_lexicon.yaml"
    user.write_text(
        "entries:\n"
        "  - id: u1\n"
        "    type: correction\n"
        "    wrong: 章魚鴨\n"
        "    right: 錯誤覆蓋詞\n"
        "  - id: u2\n"
        "    type: correction\n"
        "    wrong: 天玉\n"
        "    right: 天鈺\n",
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING):
        merged = load_lexicon(manual, user)

    mapping = {r.wrong: r.right for r in merged.corrections}
    assert mapping["章魚鴨"] == "薑母鴨"
    assert mapping["天玉"] == "天鈺"
    # 確認有記衝突警告，且不包含任何實際詞彙內容
    assert any("衝突" in rec.message for rec in caplog.records)
    for rec in caplog.records:
        assert "章魚鴨" not in rec.message
        assert "錯誤覆蓋詞" not in rec.message
