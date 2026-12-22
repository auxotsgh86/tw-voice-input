"""後處理管線核心抽象介面與執行引擎。

設計重點：
1. 定義統一的 PostProcessor Protocol，未來加入 LLMRefineStep 或 ChiaKeyStep 時
   只需實作此介面並於設定註冊，既有管線程式無需修改。
2. 保留每一個步驟的中間輸出文字（step_outputs），供 API 回傳 traditional_text 等欄位。
3. 透過 locked_spans 傳遞前步驟已修正或受保護的區段，避免後續步驟覆蓋既有修正。
4. 任一步驟拋出例外時記錄 log（不記錄文字內容）、跳過該步並沿用前一步結果，
   同時將說明寫入 warnings，不讓整個辨識請求失敗。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol, Sequence

logger = logging.getLogger(__name__)

# 文字區段座標（起始索引含、結束索引不含）
TextSpan = tuple[int, int]


@dataclass(frozen=True)
class Correction:
    """單筆文字修正紀錄。"""

    from_text: str
    to: str
    step: str
    start: int

    def to_dict(self) -> dict[str, str | int]:
        """轉換為符合 API 規格（含 `from` 鍵名）的字典。"""
        return {
            "from": self.from_text,
            "to": self.to,
            "step": self.step,
            "start": self.start,
        }


@dataclass
class StepResult:
    """單一後處理步驟的執行結果。"""

    text: str
    corrections: list[Correction] = field(default_factory=list)
    protected_spans: list[TextSpan] = field(default_factory=list)


@dataclass
class PipelineResult:
    """整條後處理管線的完整執行結果。"""

    raw_text: str
    traditional_text: str
    corrected_text: str
    corrections: list[Correction]
    step_outputs: dict[str, str]
    warnings: list[str]


class PostProcessor(Protocol):
    """所有後處理步驟均須遵守的介面協定。"""

    @property
    def name(self) -> str:
        """回傳步驟唯一識別名稱（例如 opencc、lexicon、phonetic）。"""
        ...

    def process(
        self,
        text: str,
        locked_spans: Sequence[TextSpan] = (),
    ) -> StepResult:
        """對輸入文字執行單步後處理並回傳 StepResult。"""
        ...


def _merge_spans(spans: Sequence[TextSpan]) -> list[TextSpan]:
    """將重疊或相鄰的文字保護區段合併，維持排序與精簡。"""
    valid = sorted((s, e) for s, e in spans if e > s)
    if not valid:
        return []
    merged: list[TextSpan] = [valid[0]]
    for start, end in valid[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


class Pipeline:
    """依序執行多組 PostProcessor 的後處理管線。"""

    def __init__(self, steps: Sequence[PostProcessor]) -> None:
        self._steps: tuple[PostProcessor, ...] = tuple(steps)

    @property
    def step_names(self) -> tuple[str, ...]:
        """回傳目前管線內所有步驟的名稱順序。"""
        return tuple(step.name for step in self._steps)

    def run(self, raw_text: str) -> PipelineResult:
        """依序執行所有步驟，回傳包含中間結果、修正紀錄與警告的 PipelineResult。"""
        current_text = raw_text
        locked_spans: list[TextSpan] = []
        all_corrections: list[Correction] = []
        step_outputs: dict[str, str] = {}
        warnings: list[str] = []

        for step in self._steps:
            try:
                result = step.process(current_text, locked_spans=locked_spans)
            except Exception as exc:  # noqa: BLE001 — 規格要求任何步驟例外都必須容錯跳過
                # 嚴格遵守隱私規範：log 只記錄步驟名、文字長度與例外類別，不記錄文字內容
                logger.warning(
                    "後處理步驟執行失敗，已跳過並沿用前一步結果：step=%s text_len=%d error=%s",
                    step.name,
                    len(current_text),
                    type(exc).__name__,
                )
                warnings.append(f"後處理步驟「{step.name}」執行異常已跳過，已沿用前一步文字。")
                step_outputs[step.name] = current_text
                continue

            current_text = result.text
            step_outputs[step.name] = current_text
            if result.corrections:
                all_corrections.extend(result.corrections)
            if result.protected_spans:
                locked_spans = _merge_spans([*locked_spans, *result.protected_spans])

        # 若管線中有執行 opencc 步驟，取其中間輸出作為 traditional_text；否則沿用原文
        traditional_text = step_outputs.get("opencc", raw_text)

        return PipelineResult(
            raw_text=raw_text,
            traditional_text=traditional_text,
            corrected_text=current_text,
            corrections=all_corrections,
            step_outputs=step_outputs,
            warnings=warnings,
        )
