"""PhoneticStep 同音自動修正與 PhoneticIndex 共用索引單元測試。"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pytest

from app.postprocess.base import StepContext, TextSpan
from app.postprocess.lexicon import LexiconData, load_lexicon
from app.postprocess.phonetic import PhoneticStep
from app.postprocess.phonetic_index import PhoneticIndex

REPO_LEXICON_PATH = Path(__file__).resolve().parent.parent / "lexicon" / "lexicon.yaml"


def _ctx(
    text: str,
    lexicon: LexiconData,
    locked_spans: tuple[TextSpan, ...] = (),
    phonetic_index: PhoneticIndex | None = None,
) -> StepContext:
    """建立供單元測試使用的唯讀 StepContext。"""
    return StepContext(
        text=text,
        lexicon=lexicon,
        locked_spans=locked_spans,
        phonetic_index=phonetic_index,
    )


def test_homophone_correction_and_ignore_tone() -> None:
    """驗證同音修正與開啟忽略聲調模式生效（含天鈺、麵線、綿線狐）。"""
    lexicon = load_lexicon(REPO_LEXICON_PATH)
    step = PhoneticStep(lexicon, ignore_tone=True, common_word_min_freq=10)

    # 天玉(tian1 yu4) -> 天鈺(tian1 yu4)
    res1 = step.process(_ctx("天玉守住月線", lexicon))
    assert res1.text == "天鈺守住月線"
    assert len(res1.corrections) == 1
    assert res1.corrections[0].from_text == "天玉"
    assert res1.corrections[0].to == "天鈺"
    assert res1.corrections[0].step == "phonetic"
    assert res1.corrections[0].start == 0

    # 面線 -> 麵線（來自 OpenCC 輸出）
    res2 = step.process(_ctx("我想吃面線不要加香菜", lexicon))
    assert res2.text == "我想吃麵線不要加香菜"
    assert res2.corrections[0].from_text == "面線"
    assert res2.corrections[0].to == "麵線"

    # 忽略聲調：綿(mian2)線(xian4)狐(hu2) -> 麵(mian4)線(xian4)糊(hu2)
    res3 = step.process(_ctx("點一碗綿線狐", lexicon))
    assert res3.text == "點一碗麵線糊"


def test_tone_sensitive_mode() -> None:
    """驗證可透過設定改為比對聲調（以「麵 mian4／綿 mian2」測試）。"""
    lexicon = LexiconData(
        terms_by_category={"cooking": ("麵線",)},
        corrections=(),
        global_protect=(),
    )
    step_strict = PhoneticStep(lexicon, ignore_tone=False)
    # 綿(2) 與 麵(4) 聲調不同，在比對聲調模式下不應替換
    res_strict = step_strict.process(_ctx("點一碗綿線", lexicon))
    assert res_strict.text == "點一碗綿線"
    assert res_strict.corrections == []

    # 切回忽略聲調模式則應正常修正
    step_loose = PhoneticStep(lexicon, ignore_tone=True)
    res_loose = step_loose.process(_ctx("點一碗綿線", lexicon))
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
    res = step.process(_ctx("一塊玉石", lexicon))
    assert res.text == "一塊玉石"
    assert res.corrections == []


def test_correct_term_and_protect_phrases_not_modified() -> None:
    """驗證正確詞本身與保護詞（平面線、地面線、表面線）不會被改動。"""
    lexicon = load_lexicon(REPO_LEXICON_PATH)
    step = PhoneticStep(lexicon, ignore_tone=True)

    # 正確詞本身不動
    res_ok = step.process(_ctx("天鈺守住月線，想吃薑母鴨跟麵線糊", lexicon))
    assert res_ok.text == "天鈺守住月線，想吃薑母鴨跟麵線糊"
    assert res_ok.corrections == []

    # 幾何保護詞不被「面線 -> 麵線」誤傷
    for phrase in ("畫一條平面線", "檢查地面線高度", "標記表面線位置"):
        res_prot = step.process(_ctx(phrase, lexicon))
        assert res_prot.text == phrase
        assert res_prot.corrections == []


def test_ambiguous_window_does_not_replace_and_logs_safely(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """驗證共用索引回傳所有候選詞，且 PhoneticStep 在多候選時不替換、log 不記文字。"""
    lexicon = LexiconData(
        terms_by_category={"stock": ("台積", "太極")},
        corrections=(),
        global_protect=(),
    )
    shared_index = PhoneticIndex(lexicon, ignore_tone=True)

    # PhoneticIndex 必須回傳所有同音候選詞，不自行過濾多候選
    assert set(shared_index.lookup("台極", ignore_tone=True)) == {"台積", "太極"}

    # 「超過一個候選就不替換」的判斷留在 PhoneticStep
    step = PhoneticStep(lexicon, ignore_tone=True, phonetic_index=shared_index)
    with caplog.at_level(logging.INFO):
        res = step.process(_ctx("我看好台極表現", lexicon, phonetic_index=shared_index))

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
    res = step_stock_only.process(_ctx("天玉和面線", lexicon))
    assert res.text == "天鈺和面線"

    # 若區段 (0, 2) 已被上游步驟鎖定，即使同音也不應替換
    res_locked = step_stock_only.process(_ctx("天玉守住月線", lexicon, locked_spans=((0, 2),)))
    assert res_locked.text == "天玉守住月線"


def test_single_sentence_performance_under_10ms() -> None:
    """驗證單句處理效能遠低於規格要求的 10ms 上限。"""
    lexicon = load_lexicon(REPO_LEXICON_PATH)
    shared_index = PhoneticIndex(lexicon, ignore_tone=False)
    step = PhoneticStep(
        lexicon,
        ignore_tone=False,
        common_word_min_freq=10,
        phonetic_index=shared_index,
    )
    sentence = "今天看天玉守住月線後準備停損，晚上想去內湖吃薑母鴨配面線糊，順便用星巴克買一送一。"
    ctx = _ctx(sentence, lexicon, phonetic_index=shared_index)

    # 暖機後測量 10 次平均
    step.process(ctx)
    start = time.perf_counter()
    for _ in range(10):
        step.process(ctx)
    avg_ms = (time.perf_counter() - start) * 1000 / 10
    assert avg_ms < 10.0, f"平均處理時間過慢：{avg_ms:.2f}ms"


def test_phonetic_false_positives() -> None:
    """負面測試：預設設定（比對聲調 + jieba 常用詞保護 + protect）下，正常句子均不得被誤改。"""
    from app.config import load_config
    from app.postprocess import build_pipeline

    config = load_config(load_dotenv=False)
    assert config.phonetic_ignore_tone is False
    assert config.phonetic_common_word_min_freq == 10

    pipeline, _ = build_pipeline(config)

    normal_sentences = [
        "居家隔離",
        "我的極限",
        "邊疆地區",
        "成功擊退敵人",
        "古老的京城",
        "明天天雨路滑",
        "車子越線",
        "用棉線縫衣服",
        "是樣子貨",
        "叫我主管過來",
        "叫我煮飯",
        "教我主持",
        "叫我主要負責這個",
        "叫我主修音樂",
        "叫我主張權利",
        "他叫我主辦活動",
        "老師叫我主導專案",
        "運動前先壓腿拉筋",
        "每天練壓腿",
    ]
    for sentence in normal_sentences:
        res = pipeline.run(sentence)
        assert res.corrected_text == sentence, (
            f"正常句子遭誤改：{sentence!r} -> {res.corrected_text!r}（corrections={res.corrections}）"
        )
        assert res.corrections == []

    # 同時確認所有核心驗收句在新預設設定下依然全部修正成功
    acceptance_cases = [
        ("我想吃章鱼鸭，面线不要加零酸盐", "我想吃薑母鴨，麵線不要加磷酸鹽"),
        ("天玉守住182元，停损月线", "天鈺守住182元，停損月線"),
        ("叫我主章鱼鸭", "教我煮薑母鴨"),
        ("叫我主一道菜", "教我煮一道菜"),
        ("叫我主菜", "教我煮菜"),
        ("去市场买压腿配绵线狐", "去市場買鴨腿配麵線糊"),
        ("点一碗面线糊", "點一碗麵線糊"),
    ]
    for raw, expected in acceptance_cases:
        res = pipeline.run(raw)
        assert res.corrected_text == expected, (
            f"驗收句未正確修正：{raw!r} -> {res.corrected_text!r}（預期 {expected!r}）"
        )


def test_phonetic_boundary_check_prevents_cross_word_damage() -> None:
    """驗證 PhoneticStep 詞邊界檢查：即使詞庫含片語或短詞，跨過常用詞邊界時仍不得替換。"""
    # 刻意建立不含 protect 的測試詞庫，純粹驗證 PhoneticStep 邊界保護生效
    lexicon = LexiconData(
        terms_by_category={"cooking": ("教我煮", "麵線", "麵線糊"), "stock": ("視陽",)},
        corrections=(),
        global_protect=(),
    )
    step = PhoneticStep(lexicon, ignore_tone=True, common_word_min_freq=10)

    # 右邊界為常用詞：「主持」(5153)、「煮飯」(96)、「樣子」(5676)
    assert step.process(_ctx("教我主持", lexicon)).text == "教我主持"
    assert step.process(_ctx("叫我煮飯", lexicon)).text == "叫我煮飯"
    assert step.process(_ctx("是樣子貨", lexicon)).text == "是樣子貨"

    # 左邊界為常用詞：「平面」(2057)、「地面」(6096)、「表面」(4833)
    assert step.process(_ctx("畫一條平面線", lexicon)).text == "畫一條平面線"
    assert step.process(_ctx("檢查地面線", lexicon)).text == "檢查地面線"
    assert step.process(_ctx("標記表面線", lexicon)).text == "標記表面線"

    # 外側已有更強常用詞（「一碗」1097 > 「碗面」25）時不應誤擋正常修正
    assert step.process(_ctx("點一碗面線糊", lexicon)).text == "點一碗麵線糊"
