"""差異比對與詞庫學習建議（app/suggest.py）單元測試。"""

from __future__ import annotations

from pathlib import Path

from app.postprocess.lexicon import load_lexicon
from app.suggest import RevertedSpan, generate_suggestions

REPO_LEXICON_PATH = Path(__file__).resolve().parent.parent / "lexicon" / "lexicon.yaml"


def test_merge_nearby_diffs_into_single_suggestion() -> None:
    """「叫我主」→「教我煮」中間僅隔 1 字，應合併成一組建議而非拆成兩組。"""
    suggestions = generate_suggestions("請叫我主一道菜", "請教我煮一道菜")
    assert len(suggestions) == 1
    assert suggestions[0].kind == "correction"
    assert suggestions[0].wrong == "叫我主"
    assert suggestions[0].right == "教我煮"


def test_ignore_punctuation_whitespace_and_case_only_changes() -> None:
    """只差標點、空白或英文大小寫時不產生建議。"""
    assert generate_suggestions("我想吃薑母鴨", "我想吃薑母鴨。") == []
    assert generate_suggestions("我想吃 薑母鴨", "我想吃薑母鴨") == []
    assert generate_suggestions("用 Foodpanda 點餐", "用 foodpanda 點餐") == []
    assert generate_suggestions("今天，天氣不錯！", "今天、天氣不錯？") == []


def test_ignore_pure_insert_or_delete() -> None:
    """只有新增或刪除文字、沒有替換時不產生建議。"""
    assert generate_suggestions("我想吃薑母鴨", "今天晚上我想吃薑母鴨") == []
    assert generate_suggestions("今天晚上我想吃薑母鴨", "我想吃薑母鴨") == []


def test_ignore_rewrite_longer_than_8_chars() -> None:
    """單一差異段超過 8 個字視為改寫，不產生建議。"""
    original = "開始：甲乙丙丁戊己庚辛壬癸：結束"
    edited = "開始：一二三四五六七八九十：結束"
    assert generate_suggestions(original, edited) == []


def test_extend_single_char_diff_to_at_least_two_chars() -> None:
    """單字差異應自動往前後延伸至至少 2 個字以提供上下文。"""
    # 向右延伸：壓 -> 鴨 延伸為 壓腿 -> 鴨腿
    s1 = generate_suggestions("買一份壓腿", "買一份鴨腿")
    assert len(s1) == 1
    assert s1[0].wrong == "壓腿"
    assert s1[0].right == "鴨腿"

    # 句尾單字差異，改向左延伸：玉 -> 鈺 延伸為 天玉 -> 天鈺
    s2 = generate_suggestions("今天看天玉", "今天看天鈺")
    assert len(s2) == 1
    assert s2[0].wrong == "天玉"
    assert s2[0].right == "天鈺"


def test_skip_when_wrong_is_existing_term_or_protect() -> None:
    """誤辨詞若已是詞庫中的正確詞或保護詞，不產生建議。"""
    lexicon = load_lexicon(REPO_LEXICON_PATH)

    # 「台積電」已是正確詞，將它改成別的詞不應建議把「台積電」當誤辨詞
    assert generate_suggestions("我看台積電走勢", "我看聯發科走勢", lexicon=lexicon) == []

    # 「叫我主管」已是保護詞，不應建議把「叫我主管」當誤辨詞
    assert generate_suggestions("叫我主管來", "請我長官來", lexicon=lexicon) == []


def test_max_five_suggestions() -> None:
    """一次最多回傳 5 組建議。"""
    original = "甲乙，丙丁，戊己，庚辛，壬癸，子丑，寅卯"
    edited = "一二，三四，五六，七八，九十，百千，萬億"
    suggestions = generate_suggestions(original, edited)
    assert len(suggestions) == 5


def test_reverted_correction_generates_protect_suggestion() -> None:
    """使用者點選還原誤改的詞時，應產生包含上下文原文的保護詞建議。"""
    # 假設系統把「叫我主管來」誤改為「教我煮管來」，使用者點擊還原回「叫我主管來」
    suggestions = generate_suggestions(
        original="教我煮管來一下",
        edited="叫我主管來一下",
        reverted=[RevertedSpan(from_text="叫我主", to="教我煮", start=0)],
    )
    assert len(suggestions) == 1
    assert suggestions[0].kind == "protect"
    assert suggestions[0].phrase == "叫我主管"
