"""共用拼音索引模組（PhoneticIndex）。

職責：
1. 於建置 Pipeline 時一次性將詞庫中 2 個字以上的純中文正確詞建立拼音索引，
   供 PhoneticStep 與未來第二階段上下文打分步驟共用，避免各步驟重複建表。
2. 同時維護「比對聲調（TONE3）」與「忽略聲調（NORMAL）」兩組索引，
   查詢時回傳**所有**同音候選詞（不在此處過濾多候選，是否保守略過交由各步驟決定）。
3. 隨詞庫熱重載一起重建並原子切換。
"""

from __future__ import annotations

import itertools
import re
from typing import Sequence

from pypinyin import Style, pinyin

from app.postprocess.lexicon import LexiconData

# 判斷單字或整詞是否為 CJK 統一表意文字（中文漢字）
_CJK_CHAR_RE = re.compile(r"^[\u4e00-\u9fff]$")
_ALL_CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")

# 單詞多音字笛卡兒積組合上限，避免極端長詞造成組合爆炸
_MAX_HETERONYM_COMBINATIONS = 64


def is_cjk_char(ch: str) -> bool:
    """回傳單一字元是否為中文漢字。"""
    return bool(_CJK_CHAR_RE.match(ch))


def is_pure_cjk(word: str) -> bool:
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


def limited_reading_product(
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


class PhoneticIndex:
    """不可變的共用拼音索引，查詢時回傳所有符合的同音正確詞。"""

    def __init__(
        self,
        lexicon: LexiconData,
        ignore_tone: bool = False,
        enabled_categories: Sequence[str] | None = None,
    ) -> None:
        self._default_ignore_tone: bool = ignore_tone
        self._enabled_categories: frozenset[str] | None = (
            frozenset(enabled_categories) if enabled_categories else None
        )

        # 分別維護「比對聲調（TONE3）」與「忽略聲調（NORMAL）」的分長度雜湊表
        self._tone_index: dict[int, dict[tuple[str, ...], tuple[str, ...]]] = {}
        self._toneless_index: dict[int, dict[tuple[str, ...], tuple[str, ...]]] = {}
        self._lengths_desc: tuple[int, ...] = ()
        self._term_count: int = 0

        # 單字拼音快取（依風格分桶）
        self._char_cache_tone: dict[str, tuple[str, ...]] = {}
        self._char_cache_toneless: dict[str, tuple[str, ...]] = {}

        self._build(lexicon)

    @property
    def default_ignore_tone(self) -> bool:
        """回傳建置索引時的預設是否忽略聲調設定。"""
        return self._default_ignore_tone

    @property
    def lengths_desc(self) -> tuple[int, ...]:
        """回傳已建索引的所有詞長（由長到短排序）。"""
        return self._lengths_desc

    @property
    def term_count(self) -> int:
        """回傳納入索引的純中文正確詞總數。"""
        return self._term_count

    def get_char_readings(
        self,
        ch: str,
        *,
        ignore_tone: bool | None = None,
    ) -> tuple[str, ...]:
        """取得單一漢字的所有可能讀音（具記憶體快取）。"""
        use_toneless = self._default_ignore_tone if ignore_tone is None else ignore_tone
        cache = self._char_cache_toneless if use_toneless else self._char_cache_tone
        cached = cache.get(ch)
        if cached is not None:
            return cached

        style = Style.NORMAL if use_toneless else Style.TONE3
        raw = pinyin(ch, style=style, heteronym=True, strict=False)
        readings = _dedup_readings(raw[0]) if raw else ()
        cache[ch] = readings
        return readings

    def _build_bucket_for_style(
        self,
        terms: Sequence[str],
        style: Style,
        char_cache: dict[str, tuple[str, ...]],
    ) -> dict[int, dict[tuple[str, ...], tuple[str, ...]]]:
        """針對單一拼音風格建立 {字數: {拼音元組: (正確詞, ...)}} 索引。"""
        mutable_index: dict[int, dict[tuple[str, ...], list[str]]] = {}

        for term in terms:
            word_readings = pinyin(term, style=style, heteronym=True, strict=False)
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
                if ch not in char_cache:
                    single_raw = pinyin(ch, style=style, heteronym=True, strict=False)
                    char_cache[ch] = _dedup_readings(single_raw[0]) if single_raw else ()

            if not valid:
                continue

            bucket = mutable_index.setdefault(len(term), {})
            for combo in limited_reading_product(per_char):
                candidates = bucket.setdefault(combo, [])
                if term not in candidates:
                    candidates.append(term)

        # 轉為不可變 tuple，避免呼叫端意外修改索引內容
        return {
            length: {combo: tuple(items) for combo, items in bucket.items()}
            for length, bucket in mutable_index.items()
        }

    def _build(self, lexicon: LexiconData) -> None:
        """從詞庫篩選符合分類且 >= 2 字的純中文正確詞建立雙模式索引。"""
        selected_terms: list[str] = []
        seen_terms: set[str] = set()
        for category, terms in lexicon.terms_by_category.items():
            if self._enabled_categories is not None and category not in self._enabled_categories:
                continue
            for term in terms:
                if len(term) < 2 or not is_pure_cjk(term):
                    continue
                if term not in seen_terms:
                    seen_terms.add(term)
                    selected_terms.append(term)

        self._term_count = len(selected_terms)
        self._tone_index = self._build_bucket_for_style(
            selected_terms, Style.TONE3, self._char_cache_tone
        )
        self._toneless_index = self._build_bucket_for_style(
            selected_terms, Style.NORMAL, self._char_cache_toneless
        )
        all_lengths = set(self._tone_index.keys()) | set(self._toneless_index.keys())
        self._lengths_desc = tuple(sorted(all_lengths, reverse=True))

    def lookup_readings(
        self,
        char_readings: Sequence[tuple[str, ...]],
        *,
        ignore_tone: bool | None = None,
    ) -> tuple[str, ...]:
        """依據預先算好的逐字讀音序列查詢所有同音候選詞（保留插入順序且去重）。"""
        length = len(char_readings)
        if length < 2:
            return ()

        use_toneless = self._default_ignore_tone if ignore_tone is None else ignore_tone
        index = self._toneless_index if use_toneless else self._tone_index
        bucket = index.get(length)
        if not bucket:
            return ()

        matched: list[str] = []
        seen: set[str] = set()
        for combo in limited_reading_product(char_readings):
            candidates = bucket.get(combo)
            if not candidates:
                continue
            for term in candidates:
                if term not in seen:
                    seen.add(term)
                    matched.append(term)
        return tuple(matched)

    def lookup(
        self,
        text: str,
        *,
        ignore_tone: bool | None = None,
    ) -> tuple[str, ...]:
        """查詢指定純中文片段的所有同音正確詞候選（供 PhoneticStep 與未來上下文步驟共用）。"""
        if len(text) < 2 or not is_pure_cjk(text):
            return ()
        readings = [self.get_char_readings(ch, ignore_tone=ignore_tone) for ch in text]
        if any(not r for r in readings):
            return ()
        return self.lookup_readings(readings, ignore_tone=ignore_tone)
