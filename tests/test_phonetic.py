"""PhoneticStep 同音自動修正單元測試。"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pytest

from app.postprocess.lexicon import LexiconData, load_lexicon
from app.postprocess.phonetic import PhoneticStep

REPO_LEXICON_PATH = Path(__file__).resolve().parent.parent / "lexicon" / "lexicon.yaml"


def test_homophone_correction_and_ignore_tone() -> None:
    """驗證同音修正與預設忽略聲調生效（含天鈺、麵線、教我煮）。"""
    lexicon = load_lexicon(REPO_LEXICON_PATH)
    step = PhoneticStep(lexicon, ignore_tone=True)

    # 天玉(tian1 yu4) -> 天鈺(tian1 yu4)
    res1 = step.process("天玉守住月線")
    assert res1.text == "天鈺守住月線"
    assert len(res1.corrections) == 1
    assert res1.corrections[0].from_text == "天玉"
    assert res1.corrections[0].to == "天鈺"
    assert res1.corrections[0].step == "phonetic"
    assert res1.corrections[0].start == 0

    # 面線 -> 麵線（來自 OpenCC 輸出）
    res2 = step.process("我想吃面線不要加香菜")
    assert res2.text == "我想吃麵線不要加香菜"
    assert res2.corrections[0].from_text == "面線"
    assert res2.corrections[0].to == "麵線"

    # 忽略聲調：叫(jiao4)我主(zhu3) -> 教(jiao1)我煮(zhu3)
    res3 = step.process("叫我主晚餐")
    assert res3.text == "教我煮晚餐"


def test_tone_sensitive_mode() -> None:
    """驗證可透過設定改為比對聲調（以「麵 mian4／綿 mian2」測試）。"""
    lexicon = LexiconData(
        terms_by_category={"cooking": ("麵線",)},
        corrections=(),
        global_protect=(),
    )
    step_strict = PhoneticStep(lexicon, ignore_tone=False)
    # 綿(2) 與 麵(4) 聲調不同，在比對聲調模式下不應替換
    res_strict = step_strict.process("點一碗綿線")
    assert res_strict.text == "點一碗綿線"
    assert res_strict.corrections == []

    # 切回忽略聲調模式則應正常修正
    step_loose = PhoneticStep(lexicon, ignore_tone=True)
    res_loose = step_loose.process("點一碗綿線")
    assert res_loose.text == "點一碗麵線"
    assert len(res_loose.corrections) == 1


def test_single_char_terms_are_ignored() -> None:
    """驗證單字詞不參與同音比對。"""
    lexicon = LexiconData(
        terms_by_category={"daily": ("鈺", "天鈺")},
        corrections=(),
        global_protect=(),
    )
    step = PhoneticStep(lexicon, ignore_tone=True)
    res = step.process("一塊玉石")
    assert res.text == "一塊玉石"
    assert res.corrections == []


def test_correct_term_and_protect_phrases_not_modified() -> None:
    """驗證正確詞本身與保護詞（平面線、地面線、表面線）不會被改動。"""
    lexicon = load_lexicon(REPO_LEXICON_PATH)
    step = PhoneticStep(lexicon, ignore_tone=True)

    # 正確詞本身不動
    res_ok = step.process("天鈺守住月線，想吃薑母鴨跟麵線糊")
    assert res_ok.text == "天鈺守住月線，想吃薑母鴨跟麵線糊"
    assert res_ok.corrections == []

    # 幾何保護詞不被「面線 -> 麵線」誤傷
    for phrase in ("畫一條平面線", "檢查地面線高度", "標記表面線位置"):
        res_prot = step.process(phrase)
        assert res_prot.text == phrase
        assert res_prot.corrections == []


def test_ambiguous_window_does_not_replace_and_logs_safely(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """驗證同一視窗同時命中多個正確詞時不替換，且 log 不記錄實際文字或候選詞。"""
    lexicon = LexiconData(
        terms_by_category={"stock": ("台積", "太極")},
        corrections=(),
        global_protect=(),
    )
    step = PhoneticStep(lexicon, ignore_tone=True)

    with caplog.at_level(logging.INFO):
        res = step.process("我看好台極表現")

    assert res.text == "我看好台極表現"
    assert res.corrections == []
    assert any("candidate_count=2" in rec.message for rec in caplog.records)
    for rec in caplog.records:
        assert "台積" not in rec.message
        assert "太極" not in rec.message
        assert "台極" not in rec.message


def test_category_filter_and_locked_spans() -> None:
    """驗證分類過濾與上游已鎖定區段不會被 PhoneticStep 覆蓋。"""
    lexicon = load_lexicon(REPO_LEXICON_PATH)
    step_stock_only = PhoneticStep(lexicon, ignore_tone=True, enabled_categories=("stock",))

    # 僅啟用 stock：天玉會修，面線不修
    res = step_stock_only.process("天玉和面線")
    assert res.text == "天鈺和面線"

    # 若區段 (0, 2) 已被上游步驟鎖定，即使同音也不應替換
    res_locked = step_stock_only.process("天玉守住月線", locked_spans=[(0, 2)])
    assert res_locked.text == "天玉守住月線"


def test_single_sentence_performance_under_10ms() -> None:
    """驗證單句處理效能遠低於規格要求的 10ms 上限。"""
    lexicon = load_lexicon(REPO_LEXICON_PATH)
    step = PhoneticStep(lexicon, ignore_tone=True)
    sentence = "今天看天玉守住月線後準備停損，晚上想去內湖吃薑母鴨配面線糊，順便用星巴克買一送一。"

    # 暖機後測量 10 次平均
    step.process(sentence)
    start = time.perf_counter()
    for _ in range(10):
        step.process(sentence)
    avg_ms = (time.perf_counter() - start) * 1000 / 10
    assert avg_ms < 10.0, f"平均處理時間過慢：{avg_ms:.2f}ms"
