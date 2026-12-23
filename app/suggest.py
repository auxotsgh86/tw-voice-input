"""使用者修改差異比對與詞庫學習建議模組。

完全獨立於 FastAPI 路由，便於單元測試與維護。
規則摘要（對齊規格第 4.6 節）：
1. 以字為單位使用 difflib.SequenceMatcher 比對 `original` 與 `edited`。
2. 中間隔 <= 2 個字的相鄰差異合併為同一組（例如「叫我主」→「教我煮」）。
3. 差異段若過短（例如只有 1 個字），往前後延伸至至少 2 個字以提供上下文降低誤傷。
4. 過濾不產生建議的情況：
   - 純新增或純刪除（沒有替換）。
   - 單一差異段超過 8 個字（視為改寫而非誤辨）。
   - 僅差標點符號、空白或英文大小寫。
   - 誤辨詞已是詞庫中的正確詞或保護詞。
5. 支援反向學習：使用者還原了系統修正（誤傷）時，建議將「含上下文的原文」加入保護詞。
6. 單次最多回傳 5 組建議。
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal, Sequence

from app.postprocess.lexicon import LexiconData

# 規格常數
MAX_MERGE_GAP = 2
MAX_DIFF_LENGTH = 8
MIN_CONTEXT_LENGTH = 2
MAX_SUGGESTIONS = 5

# 判斷字串是否包含英文字母
_HAS_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")


@dataclass(frozen=True)
class RevertedSpan:
    """使用者在確認畫面手動點選還原的單筆修正資訊。"""

    from_text: str
    to: str
    start: int


@dataclass(frozen=True)
class Suggestion:
    """單筆學習建議。"""

    kind: Literal["correction", "protect"]
    wrong: str | None = None
    right: str | None = None
    phrase: str | None = None


def _is_punct_or_space(ch: str) -> bool:
    """判斷單一字元是否為空白、標點或符號。"""
    if ch.isspace():
        return True
    category = unicodedata.category(ch)
    return category.startswith(("P", "S", "Z", "C"))


def _strip_edge_punct(a_seg: str, b_seg: str) -> tuple[str, str]:
    """修剪差異段兩端共同出現或單獨出現的標點與空白。"""
    a_clean = a_seg.strip()
    b_clean = b_seg.strip()

    while a_clean and _is_punct_or_space(a_clean[0]):
        a_clean = a_clean[1:]
    while a_clean and _is_punct_or_space(a_clean[-1]):
        a_clean = a_clean[:-1]
    while b_clean and _is_punct_or_space(b_clean[0]):
        b_clean = b_clean[1:]
    while b_clean and _is_punct_or_space(b_clean[-1]):
        b_clean = b_clean[:-1]

    return a_clean, b_clean


def _normalize_for_noise_check(text: str) -> str:
    """移除所有標點符號與空白並轉小寫，用於判斷是否僅差標點、空白或大小寫。"""
    return "".join(ch.lower() for ch in text if not _is_punct_or_space(ch))


def _is_known_term_or_protect(word: str, lexicon: LexiconData | None) -> bool:
    """檢查候選誤辨詞是否已存在於詞庫的正確詞或保護詞中。"""
    if lexicon is None:
        return False

    if word in lexicon.all_terms or word in lexicon.all_protect:
        return True

    if _HAS_ASCII_LETTER_RE.search(word):
        lower_word = word.lower()
        for existing in lexicon.all_terms:
            if existing.lower() == lower_word:
                return True
        for existing in lexicon.all_protect:
            if existing.lower() == lower_word:
                return True

    return False


def _merge_opcodes(
    opcodes: Sequence[tuple[str, int, int, int, int]],
) -> list[tuple[int, int, int, int, bool]]:
    """將相鄰且間隔 <= MAX_MERGE_GAP 個字的差異區塊合併。

    回傳清單元素為：(i1, i2, j1, j2, has_replace)，其中 has_replace 記錄是否含替換操作。
    """
    merged: list[list[int | bool]] = []

    for idx, (tag, i1, i2, j1, j2) in enumerate(opcodes):
        if tag == "equal":
            continue

        # 檢查與上一個差異段之間的間隔是否 <= MAX_MERGE_GAP
        if merged:
            prev_i2 = int(merged[-1][1])
            prev_j2 = int(merged[-1][3])
            gap_a = i1 - prev_i2
            gap_b = j1 - prev_j2
            # 確保中間只有一個 equal 段且兩邊間隔都 <= MAX_MERGE_GAP（且不跨越標點空白）
            if gap_a == gap_b and 0 <= gap_a <= MAX_MERGE_GAP:
                # 確認中間 equal 段不含換行或句讀分隔（由外部字串檢查更準確，此處先合併）
                merged[-1][1] = i2
                merged[-1][3] = j2
                if tag == "replace":
                    merged[-1][4] = True
                continue

        merged.append([i1, i2, j1, j2, tag == "replace"])

    return [
        (int(m[0]), int(m[1]), int(m[2]), int(m[3]), bool(m[4]))
        for m in merged
    ]


def _extend_short_span(
    original: str,
    edited: str,
    i1: int,
    i2: int,
    j1: int,
    j2: int,
) -> tuple[int, int, int, int]:
    """當差異段不足 MIN_CONTEXT_LENGTH 字時，往前後延伸相鄰的相同文字以補齊上下文。"""
    # 優先向右延伸（例如「我吃壓腿」→「我吃鴨腿」延伸成「壓腿」→「鴨腿」）
    while (i2 - i1 < MIN_CONTEXT_LENGTH or j2 - j1 < MIN_CONTEXT_LENGTH) and (
        i2 < len(original)
        and j2 < len(edited)
        and original[i2] == edited[j2]
        and not _is_punct_or_space(original[i2])
    ):
        i2 += 1
        j2 += 1

    # 若向右無法湊足，再向左延伸（例如「看天玉」→「看天鈺」延伸成「天玉」→「天鈺」）
    while (i2 - i1 < MIN_CONTEXT_LENGTH or j2 - j1 < MIN_CONTEXT_LENGTH) and (
        i1 > 0
        and j1 > 0
        and original[i1 - 1] == edited[j1 - 1]
        and not _is_punct_or_space(original[i1 - 1])
    ):
        i1 -= 1
        j1 -= 1

    return i1, i2, j1, j2


def _extract_protect_phrase(edited: str, reverted: RevertedSpan) -> str | None:
    """依據使用者還原的區段，擷取包含上下文的原文作為建議保護詞。

    例如還原「叫我主管」中的「叫我主」→「教我煮」後，edited 內已變回「叫我主管來一下」，
    向右延伸 1 個相鄰漢字即可得出「叫我主管」。
    """
    needle = reverted.from_text.strip()
    if not needle:
        return None

    # 在 edited 中尋找最接近 reverted.start 的還原原文位置
    pos = edited.find(needle, max(0, reverted.start - 4))
    if pos == -1:
        pos = edited.find(needle)
    if pos == -1:
        return None

    start = pos
    end = pos + len(needle)

    # 先嘗試往右延伸 1 個非標點字（涵蓋如「叫我主」+「管」→「叫我主管」）
    extended = False
    if end < len(edited) and not _is_punct_or_space(edited[end]):
        end += 1
        extended = True
    # 若右邊沒有上下文（位於句尾或標點前），改往左延伸 1 個非標點字
    elif start > 0 and not _is_punct_or_space(edited[start - 1]):
        start -= 1
        extended = True

    phrase = edited[start:end].strip()
    # 若單純只有原本的詞也能當保護詞（但有上下文更佳）
    if not phrase or len(phrase) > 20:
        return needle if (not extended and len(needle) <= 20) else None
    return phrase


def generate_suggestions(
    original: str,
    edited: str,
    lexicon: LexiconData | None = None,
    reverted: Sequence[RevertedSpan] = (),
) -> list[Suggestion]:
    """比對辨識結果與使用者修改後文字，產生詞庫學習與保護詞建議清單（最多 5 組）。"""
    suggestions: list[Suggestion] = []
    seen_corrections: set[tuple[str, str]] = set()
    seen_protects: set[str] = set()
    covered_reverted_pairs: set[tuple[str, str]] = set()

    # 1. 優先處理反向學習（使用者點選還原系統修正 → 建議加入保護詞）
    for rev in reverted:
        if len(suggestions) >= MAX_SUGGESTIONS:
            break
        covered_reverted_pairs.add((rev.to, rev.from_text))
        phrase = _extract_protect_phrase(edited, rev)
        if not phrase:
            continue
        if lexicon is not None and phrase in lexicon.all_protect:
            continue
        if phrase in seen_protects:
            continue
        seen_protects.add(phrase)
        suggestions.append(
            Suggestion(
                kind="protect",
                phrase=phrase,
                wrong=rev.from_text,
                right=rev.to,
            )
        )

    if len(suggestions) >= MAX_SUGGESTIONS or original == edited:
        return suggestions[:MAX_SUGGESTIONS]

    # 2. 使用 SequenceMatcher 以字為單位比對差異
    matcher = difflib.SequenceMatcher(a=original, b=edited, autojunk=False)
    opcodes = matcher.get_opcodes()

    # 合併中間僅隔 <= 2 個非標點字元的相鄰差異
    merged_blocks: list[list[int | bool]] = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            continue

        if merged_blocks:
            prev_i2 = int(merged_blocks[-1][1])
            prev_j2 = int(merged_blocks[-1][3])
            gap_a = original[prev_i2:i1]
            gap_b = edited[prev_j2:j1]
            if (
                gap_a == gap_b
                and 0 <= len(gap_a) <= MAX_MERGE_GAP
                and not any(_is_punct_or_space(ch) for ch in gap_a)
            ):
                merged_blocks[-1][1] = i2
                merged_blocks[-1][3] = j2
                if tag == "replace":
                    merged_blocks[-1][4] = True
                continue

        merged_blocks.append([i1, i2, j1, j2, tag == "replace"])

    for block in merged_blocks:
        if len(suggestions) >= MAX_SUGGESTIONS:
            break

        i1, i2, j1, j2 = int(block[0]), int(block[1]), int(block[2]), int(block[3])
        raw_orig = original[i1:i2]
        raw_edit = edited[j1:j2]

        # 規則：只有新增或刪除（其中一邊為空），沒有替換 → 不建議
        if not raw_orig or not raw_edit:
            continue

        # 過濾只差標點、空白或英文大小寫
        if _normalize_for_noise_check(raw_orig) == _normalize_for_noise_check(raw_edit):
            continue

        # 差異段過短（例如只有 1 個字）時，往前後延伸至至少 2 個字
        ext_i1, ext_i2, ext_j1, ext_j2 = _extend_short_span(
            original, edited, i1, i2, j1, j2
        )
        wrong_seg, right_seg = _strip_edge_punct(
            original[ext_i1:ext_i2], edited[ext_j1:ext_j2]
        )

        if not wrong_seg or not right_seg or wrong_seg == right_seg:
            continue

        # 再次檢查延伸修剪後是否仍為純標點／空白／大小寫差異
        if _normalize_for_noise_check(wrong_seg) == _normalize_for_noise_check(right_seg):
            continue

        # 規則：單一差異段超過 8 個字視為改寫，不建議
        if len(wrong_seg) > MAX_DIFF_LENGTH or len(right_seg) > MAX_DIFF_LENGTH:
            continue

        # 若此修改剛好是使用者剛才點選「還原」造成的，已轉成保護詞建議，不重複建議誤辨對照
        if (wrong_seg, right_seg) in covered_reverted_pairs:
            continue
        if any(
            rev_to in wrong_seg and rev_from in right_seg
            for rev_to, rev_from in covered_reverted_pairs
        ):
            continue

        # 規則：誤辨詞其實是詞庫裡的正確詞或保護詞 → 不建議
        if _is_known_term_or_protect(wrong_seg, lexicon):
            continue

        pair = (wrong_seg, right_seg)
        if pair in seen_corrections:
            continue
        seen_corrections.add(pair)

        suggestions.append(
            Suggestion(
                kind="correction",
                wrong=wrong_seg,
                right=right_seg,
            )
        )

    return suggestions[:MAX_SUGGESTIONS]
