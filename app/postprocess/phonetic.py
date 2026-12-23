"""拼音同音自動修正步驟（PhoneticStep）。

功能與保護機制：
1. 直接共用 Pipeline 於建置時一次性建立的 PhoneticIndex，不重複建索引。
2. 預設比對聲調（ignore_tone=False），避免正常詞彙遭同音異調誤傷；亦可透過設定改為忽略聲調。
3. 常用詞與詞邊界保護：啟動時載入一次 jieba 詞典（dict.txt，MIT 授權），待替換的視窗文字
   或跨詞邊界轉簡體後若詞頻 >= common_word_min_freq（預設 10）則不替換。
4. 嚴格維持安全原則：索引回傳所有同音候選詞，當同一視窗命中超過一個候選詞時由本步驟決定
   不替換（寧可不改也不改錯），並記錄位置與候選數至 log（不記錄文字內容）。
"""

from __future__ import annotations

import functools
import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Sequence

import jieba
import opencc

from app.postprocess.base import Correction, StepContext, StepResult, TextSpan
from app.postprocess.lexicon import LexiconData
from app.postprocess.phonetic_index import PhoneticIndex, is_cjk_char

logger = logging.getLogger(__name__)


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
            if freq > freqs.get(word, 0):
                freqs[word] = freq

    logger.info("常用詞詞頻表載入完成：source=jieba_dict entries=%d", len(freqs))
    return freqs


@functools.lru_cache(maxsize=1)
def _get_t2s_converter() -> opencc.OpenCC:
    """取得繁轉簡 OpenCC 轉換器單例（用於查詢 jieba 簡體詞典）。"""
    return opencc.OpenCC("t2s")


class PhoneticStep:
    """基於共用 PhoneticIndex 的滑動視窗同音自動修正步驟（含 jieba 常用詞與詞邊界保護）。"""

    def __init__(
        self,
        lexicon: LexiconData,
        ignore_tone: bool = False,
        enabled_categories: Sequence[str] | None = None,
        common_word_min_freq: int = 10,
        common_word_freqs: Mapping[str, int] | None = None,
        phonetic_index: PhoneticIndex | None = None,
    ) -> None:
        self._lexicon = lexicon
        self._ignore_tone = ignore_tone
        self._enabled_categories: tuple[str, ...] | None = (
            tuple(enabled_categories) if enabled_categories else None
        )
        self._common_word_min_freq: int = max(0, common_word_min_freq)

        # 若外部（例如 build_pipeline）已注入共用索引則直接使用；
        # 單獨實例化做單元測試時，待首次 process() 且 context 未提供索引時再延遲建置。
        self._injected_index: PhoneticIndex | None = phonetic_index
        self._fallback_index: PhoneticIndex | None = None

        # 僅於啟用常用詞保護時於啟動階段載入一次詞典（跨熱重載共用快取）
        if self._common_word_min_freq > 0:
            self._common_word_freqs: Mapping[str, int] = (
                common_word_freqs if common_word_freqs is not None else load_jieba_word_freqs()
            )
            self._t2s: opencc.OpenCC | None = _get_t2s_converter()
        else:
            self._common_word_freqs = {}
            self._t2s = None

        # 用於快速標記保護詞與所有正確詞所在區段的單一 regex
        self._protected_phrase_pattern: re.Pattern[str] | None = None
        self._build_protected_pattern()

    @property
    def name(self) -> str:
        """回傳步驟名稱。"""
        return "phonetic"

    def _build_protected_pattern(self) -> None:
        """編譯保護詞與所有既有正確詞的快速比對 regex。"""
        protected_phrases: set[str] = set(self._lexicon.all_protect)
        protected_phrases.update(self._lexicon.all_terms)
        if protected_phrases:
            sorted_phrases = sorted(protected_phrases, key=len, reverse=True)
            self._protected_phrase_pattern = re.compile(
                "|".join(re.escape(p) for p in sorted_phrases)
            )

    def _resolve_index(self, context: StepContext) -> PhoneticIndex:
        """優先使用 context 傳入的共用拼音索引，其次使用建構注入或延遲建立的備援索引。"""
        if context.phonetic_index is not None:
            return context.phonetic_index
        if self._injected_index is not None:
            return self._injected_index
        if self._fallback_index is None:
            self._fallback_index = PhoneticIndex(
                lexicon=context.lexicon,
                ignore_tone=self._ignore_tone,
                enabled_categories=self._enabled_categories,
            )
        return self._fallback_index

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
        if start > 0 and is_cjk_char(chars[start - 1]):
            left_cross_freq = self._get_word_freq(chars[start - 1] + chars[start])
            if left_cross_freq >= self._common_word_min_freq:
                left_outer_freq = (
                    self._get_word_freq(chars[start - 2] + chars[start - 1])
                    if start >= 2 and is_cjk_char(chars[start - 2])
                    else 0
                )
                if left_cross_freq >= left_outer_freq:
                    return True, "left", left_cross_freq

        # 右邊界：chars[end - 1] + chars[end]
        if end < n and is_cjk_char(chars[end]):
            right_cross_freq = self._get_word_freq(chars[end - 1] + chars[end])
            if right_cross_freq >= self._common_word_min_freq:
                right_outer_freq = (
                    self._get_word_freq(chars[end] + chars[end + 1])
                    if end + 1 < n and is_cjk_char(chars[end + 1])
                    else 0
                )
                if right_cross_freq >= right_outer_freq:
                    return True, "right", right_cross_freq

        return False, "", 0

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

    def process(self, context: StepContext) -> StepResult:
        """以滑動視窗查詢共用拼音索引並執行安全的同音自動修正。"""
        text = context.text
        if not text:
            return StepResult(text=text)

        index = self._resolve_index(context)
        if not index.lengths_desc:
            return StepResult(text=text)

        n = len(text)
        protected = self._build_protected_mask(text, context.locked_spans)

        # 預先透過共用索引取得句中每個漢字的讀音集合，非漢字記為 None
        char_readings: list[tuple[str, ...] | None] = [
            index.get_char_readings(ch, ignore_tone=self._ignore_tone)
            if is_cjk_char(ch)
            else None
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
            for length in index.lengths_desc:
                end = i + length
                if end > n:
                    continue

                # 視窗內只要任一字受保護或非漢字，便跳過此長度
                if any(protected[pos] or char_readings[pos] is None for pos in range(i, end)):
                    continue

                safe_readings: list[tuple[str, ...]] = [
                    r for r in char_readings[i:end] if r is not None
                ]
                matched_terms = index.lookup_readings(
                    safe_readings,
                    ignore_tone=self._ignore_tone,
                )

                if not matched_terms:
                    continue

                window_text = "".join(chars[i:end])
                if len(matched_terms) > 1:
                    # 安全原則留在 PhoneticStep：多候選不替換，log 不記文字或候選詞內容
                    logger.info(
                        "同音視窗命中多個正確詞，依安全原則略過替換：start=%d window_len=%d candidate_count=%d",
                        i,
                        length,
                        len(matched_terms),
                    )
                    break

                target = matched_terms[0]
                if target != window_text:
                    # 常用詞保護：原視窗文字在 jieba 詞典中詞頻達到門檻時不替換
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
