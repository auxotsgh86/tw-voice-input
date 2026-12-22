"""拼音同音自動修正步驟（PhoneticStep）。

功能與保護機制：
1. 啟動時使用 pypinyin 將詞庫中所有 2 個字以上的中文正確詞建立拼音索引，確保單句推論在 10ms 內。
2. 預設比對聲調（ignore_tone=False），避免正常詞彙遭同音異調誤傷；亦可透過設定改為忽略聲調。
3. 支援多音字（heteronym=True），視窗內任一讀音組合符合即命中。
4. 常用詞保護：啟動時載入一次 jieba 詞典（dict.txt，MIT 授權），待替換的視窗文字轉簡體後若詞頻
   >= common_word_min_freq（預設 10）則不替換，避免「隔離、極限、邊疆、擊退、京城、棉線」等正常詞被改壞。
5. 其餘保護機制：
   - 保護詞與詞庫裡既有正確詞所在區段不替換。
   - 前一步驟（LexiconStep）已修正或鎖定的區段不再動。
   - 可透過設定限定生效分類（預設股票、料理、日常、其他全部生效）。
   - 同一視窗同時命中多個不同正確詞時不替換，並寫入 log（僅記位置與候選數，不記文字）。
"""

from __future__ import annotations

import functools
import itertools
import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Sequence

import jieba
import opencc
from pypinyin import Style, pinyin

from app.postprocess.base import Correction, StepResult, TextSpan
from app.postprocess.lexicon import LexiconData

logger = logging.getLogger(__name__)

# 判斷單字是否為 CJK 統一表意文字（中文漢字）
_CJK_CHAR_RE = re.compile(r"^[\u4e00-\u9fff]$")
_ALL_CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")

# 單一詞彙多音字笛卡兒積的組合上限，避免極端長詞造成組合爆炸
_MAX_HETERONYM_COMBINATIONS = 64


@functools.lru_cache(maxsize=1)
def load_jieba_word_freqs() -> dict[str, int]:
    """載入 jieba 內建詞典（dict.txt，MIT 授權）的詞頻表，整個行程僅載入一次。"""
    dict_path = Path(jieba.__file__).resolve().parent / "dict.txt"
    freqs: dict[str, int] = {}
    with dict_path.open("r", encoding="utf-8") as fp:
        for raw_line in fp:
            parts = raw_line.strip().split()
            if len(parts) < 2:
                continue
            word = parts[0]
            try:
                freq = int(parts[1])
            except ValueError:
                continue
            # 若同一詞有多筆詞性，保留最高詞頻
            if freq > freqs.get(word, 0):
                freqs[word] = freq

    logger.info("常用詞詞頻表載入完成：source=jieba_dict entries=%d", len(freqs))
    return freqs


@functools.lru_cache(maxsize=1)
def _get_t2s_converter() -> opencc.OpenCC:
    """取得繁轉簡 OpenCC 轉換器單例（用於查詢 jieba 簡體詞典）。"""
    return opencc.OpenCC("t2s")


def _is_pure_cjk(word: str) -> bool:
    """回傳字串是否完全由中文漢字組成。"""
    return bool(_ALL_CJK_RE.match(word))


def _dedup_readings(raw_readings: Sequence[str]) -> tuple[str, ...]:
    """去除單字讀音清單中的重複項並保留順序。"""
    seen: list[str] = []
    for r in raw_readings:
        cleaned = r.strip().lower()
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    return tuple(seen)


def _limited_product(
    char_readings: Sequence[tuple[str, ...]],
    limit: int = _MAX_HETERONYM_COMBINATIONS,
) -> list[tuple[str, ...]]:
    """安全產生各字讀音的笛卡兒積，限制最大組合數以確保執行期延遲可控。"""
    results: list[tuple[str, ...]] = []
    for combo in itertools.product(*char_readings):
        results.append(combo)
        if len(results) >= limit:
            break
    return results


class PhoneticStep:
    """基於 pypinyin 的滑動視窗同音自動修正步驟（含 jieba 常用詞詞頻保護）。"""

    def __init__(
        self,
        lexicon: LexiconData,
        ignore_tone: bool = False,
        enabled_categories: Sequence[str] | None = None,
        common_word_min_freq: int = 10,
        common_word_freqs: Mapping[str, int] | None = None,
    ) -> None:
        self._lexicon = lexicon
        self._ignore_tone = ignore_tone
        self._style = Style.NORMAL if ignore_tone else Style.TONE3
        self._enabled_categories: frozenset[str] | None = (
            frozenset(enabled_categories) if enabled_categories else None
        )
        self._common_word_min_freq: int = max(0, common_word_min_freq)

        # 僅於啟用常用詞保護時於啟動階段載入一次詞典（跨熱重載共用快取）
        if self._common_word_min_freq > 0:
            self._common_word_freqs: Mapping[str, int] = (
                common_word_freqs if common_word_freqs is not None else load_jieba_word_freqs()
            )
            self._t2s: opencc.OpenCC | None = _get_t2s_converter()
        else:
            self._common_word_freqs = {}
            self._t2s = None

        # 依字數分桶的拼音索引：{字數: {拼音序列元組: [正確詞, ...]}}
        self._index_by_length: dict[int, dict[tuple[str, ...], list[str]]] = {}
        self._lengths_desc: tuple[int, ...] = ()

        # 用於快速標記保護詞與所有正確詞所在區段的單一 regex
        self._protected_phrase_pattern: re.Pattern[str] | None = None

        # 單字拼音快取，加速重複執行與長句處理
        self._char_cache: dict[str, tuple[str, ...]] = {}

        self._build_index()

    @property
    def name(self) -> str:
        """回傳步驟名稱。"""
        return "phonetic"

    def _get_word_freq(self, text: str) -> int:
        """查詢繁體片段轉簡體後在 jieba 詞典中的詞頻；未啟用常用詞保護時回傳 0。"""
        if self._common_word_min_freq <= 0 or self._t2s is None or not text:
            return 0
        simplified = self._t2s.convert(text)
        return self._common_word_freqs.get(simplified, 0)

    def _is_common_word(self, window_text: str) -> tuple[bool, int]:
        """檢查視窗文字轉簡體後是否為 jieba 詞典中的常用詞（詞頻 >= 門檻）。"""
        freq = self._get_word_freq(window_text)
        return freq >= self._common_word_min_freq and self._common_word_min_freq > 0, freq

    def _has_common_word_boundary(
        self,
        chars: Sequence[str],
        start: int,
        end: int,
    ) -> tuple[bool, str, int]:
        """詞邊界檢查：若視窗首字與前一字、或末字與後一字組成常用詞，代表跨詞切分，應避免替換。

        若相鄰字與更外側字已組成詞頻更高的既有常用詞（例如「一碗｜面線糊」中「一碗」1097 > 「碗面」25），
        則視為該相鄰字屬於外側詞彙，不誤擋正常邊界。
        """
        if self._common_word_min_freq <= 0 or self._t2s is None:
            return False, "", 0

        n = len(chars)

        # 左邊界：chars[start - 1] + chars[start]
        if start > 0 and _CJK_CHAR_RE.match(chars[start - 1]):
            left_cross_freq = self._get_word_freq(chars[start - 1] + chars[start])
            if left_cross_freq >= self._common_word_min_freq:
                left_outer_freq = (
                    self._get_word_freq(chars[start - 2] + chars[start - 1])
                    if start >= 2 and _CJK_CHAR_RE.match(chars[start - 2])
                    else 0
                )
                if left_cross_freq >= left_outer_freq:
                    return True, "left", left_cross_freq

        # 右邊界：chars[end - 1] + chars[end]
        if end < n and _CJK_CHAR_RE.match(chars[end]):
            right_cross_freq = self._get_word_freq(chars[end - 1] + chars[end])
            if right_cross_freq >= self._common_word_min_freq:
                right_outer_freq = (
                    self._get_word_freq(chars[end] + chars[end + 1])
                    if end + 1 < n and _CJK_CHAR_RE.match(chars[end + 1])
                    else 0
                )
                if right_cross_freq >= right_outer_freq:
                    return True, "right", right_cross_freq

        return False, "", 0

    def _get_char_readings(self, ch: str) -> tuple[str, ...]:
        """取得單一漢字的所有可能讀音（具記憶體快取）。"""
        cached = self._char_cache.get(ch)
        if cached is not None:
            return cached
        raw = pinyin(ch, style=self._style, heteronym=True, strict=False)
        readings = _dedup_readings(raw[0]) if raw else ()
        self._char_cache[ch] = readings
        return readings

    def _build_index(self) -> None:
        """於啟動時建立正確詞的拼音索引與保護區段比對器。"""
        # 1. 建立保護區段比對器：包含所有保護詞 + 詞庫內所有正確詞
        protected_phrases: set[str] = set(self._lexicon.all_protect)
        protected_phrases.update(self._lexicon.all_terms)
        if protected_phrases:
            sorted_phrases = sorted(protected_phrases, key=len, reverse=True)
            self._protected_phrase_pattern = re.compile(
                "|".join(re.escape(p) for p in sorted_phrases)
            )

        # 2. 篩選符合分類、2 個字以上且為純中文的正確詞建立拼音索引
        selected_terms: list[str] = []
        seen_terms: set[str] = set()
        for category, terms in self._lexicon.terms_by_category.items():
            if self._enabled_categories is not None and category not in self._enabled_categories:
                continue
            for term in terms:
                if len(term) < 2 or not _is_pure_cjk(term):
                    continue
                if term not in seen_terms:
                    seen_terms.add(term)
                    selected_terms.append(term)

        for term in selected_terms:
            word_readings = pinyin(term, style=self._style, heteronym=True, strict=False)
            if len(word_readings) != len(term):
                continue

            per_char: list[tuple[str, ...]] = []
            valid = True
            for ch, w_reads in zip(term, word_readings):
                deduped = _dedup_readings(w_reads)
                if not deduped:
                    valid = False
                    break
                per_char.append(deduped)
                # 順便暖機單字快取
                if ch not in self._char_cache:
                    self._get_char_readings(ch)

            if not valid:
                continue

            length = len(term)
            bucket = self._index_by_length.setdefault(length, {})
            for combo in _limited_product(per_char):
                candidates = bucket.setdefault(combo, [])
                if term not in candidates:
                    candidates.append(term)

        self._lengths_desc = tuple(sorted(self._index_by_length.keys(), reverse=True))

    def _build_protected_mask(
        self,
        text: str,
        locked_spans: Sequence[TextSpan],
    ) -> list[bool]:
        """建立字元級保護遮罩，標記所有不可被同音修正改動的位置。"""
        n = len(text)
        mask = [False] * n

        # 1. 上游步驟（例如 LexiconStep）已修正或鎖定的區段
        for start, end in locked_spans:
            clamped_start = max(0, start)
            clamped_end = min(n, end)
            for idx in range(clamped_start, clamped_end):
                mask[idx] = True

        # 2. 保護詞與詞庫裡其他正確詞所在區段
        if self._protected_phrase_pattern is not None:
            for match in self._protected_phrase_pattern.finditer(text):
                m_start, m_end = match.span()
                for idx in range(m_start, m_end):
                    mask[idx] = True

        return mask

    def process(
        self,
        text: str,
        locked_spans: Sequence[TextSpan] = (),
    ) -> StepResult:
        """以滑動視窗比對拼音並執行安全的同音自動修正。"""
        if not text or not self._lengths_desc:
            return StepResult(text=text)

        n = len(text)
        protected = self._build_protected_mask(text, locked_spans)

        # 預先計算句中每個漢字的讀音集合，非漢字記為 None
        char_readings: list[tuple[str, ...] | None] = [
            self._get_char_readings(ch) if _CJK_CHAR_RE.match(ch) else None
            for ch in text
        ]

        chars = list(text)
        corrections: list[Correction] = []
        new_protected_spans: list[TextSpan] = []

        i = 0
        while i < n:
            if protected[i] or char_readings[i] is None:
                i += 1
                continue

            matched_advance = 0
            for length in self._lengths_desc:
                end = i + length
                if end > n:
                    continue

                # 視窗內只要任一字受保護或非漢字，便跳過此長度
                if any(protected[pos] or char_readings[pos] is None for pos in range(i, end)):
                    continue

                window_readings = [char_readings[pos] for pos in range(i, end)]
                safe_readings: list[tuple[str, ...]] = [
                    r for r in window_readings if r is not None
                ]
                bucket = self._index_by_length[length]

                matched_terms: set[str] = set()
                for combo in _limited_product(safe_readings):
                    terms = bucket.get(combo)
                    if terms:
                        matched_terms.update(terms)

                if not matched_terms:
                    continue

                window_text = "".join(chars[i:end])
                if len(matched_terms) > 1:
                    # 嚴格遵守規格：多候選不替換，且 log 不記錄實際文字或候選詞內容
                    logger.info(
                        "同音視窗命中多個正確詞，依安全原則略過替換：start=%d window_len=%d candidate_count=%d",
                        i,
                        length,
                        len(matched_terms),
                    )
                    break

                target = next(iter(matched_terms))
                if target != window_text:
                    # 常用詞保護：若原視窗文字在 jieba 詞典中詞頻達到門檻，不替換以免誤傷正常詞
                    is_common, freq = self._is_common_word(window_text)
                    if is_common:
                        logger.debug(
                            "同音視窗命中常用詞，已保護略過替換：start=%d window_len=%d freq=%d",
                            i,
                            length,
                            freq,
                        )
                        continue

                    # 詞邊界保護：首字與前一字、或末字與後一字組成常用詞時不跨詞替換
                    is_boundary, side, b_freq = self._has_common_word_boundary(chars, i, end)
                    if is_boundary:
                        logger.debug(
                            "同音視窗命中常用詞邊界，已保護略過替換：start=%d window_len=%d side=%s freq=%d",
                            i,
                            length,
                            side,
                            b_freq,
                        )
                        continue

                    chars[i:end] = list(target)
                    corrections.append(
                        Correction(
                            from_text=window_text,
                            to=target,
                            step=self.name,
                            start=i,
                        )
                    )
                    for pos in range(i, end):
                        protected[pos] = True
                    new_protected_spans.append((i, end))
                    matched_advance = length
                    break

            i += matched_advance if matched_advance > 0 else 1

        return StepResult(
            text="".join(chars),
            corrections=corrections,
            protected_spans=new_protected_spans,
        )
