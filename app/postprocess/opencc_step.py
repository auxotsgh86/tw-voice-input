"""OpenCC 繁體轉換步驟（s2twp：簡體轉繁體並套用台灣用語）。

此步驟固定排在詞庫與同音修正之前，確保後續詞庫皆以繁體撰寫，
且不會發生詞庫修正後的詞彙被 OpenCC 再次改寫的情況。
"""

from __future__ import annotations

from typing import Sequence

import opencc

from app.postprocess.base import StepResult, TextSpan


class OpenCCStep:
    """使用 PyPI `opencc` 套件將簡體文字轉為台灣繁體用語的後處理步驟。"""

    def __init__(self, config_name: str = "s2twp") -> None:
        self._config_name = config_name
        self._converter = opencc.OpenCC(config_name)

    @property
    def name(self) -> str:
        """回傳步驟名稱。"""
        return "opencc"

    def process(
        self,
        text: str,
        locked_spans: Sequence[TextSpan] = (),
    ) -> StepResult:
        """執行繁簡與台灣用語轉換。

        OpenCC 轉換屬於基礎字形正規化，不計入詞庫修正高亮清單（corrections 留空），
        轉換結果由 Pipeline 保存於 step_outputs["opencc"] 作為 API 的 traditional_text。
        """
        if not text:
            return StepResult(text="")
        converted = self._converter.convert(text)
        return StepResult(text=converted)
