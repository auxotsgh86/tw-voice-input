"""API 請求與回應的 Pydantic 資料模型定義。

嚴格對齊規格第 5 節的所有欄位名稱、型別與驗證上限。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ErrorDetail(BaseModel):
    """錯誤回應內層物件。"""

    code: str
    message: str


class ErrorResponse(BaseModel):
    """所有 API 錯誤的標準回應格式。"""

    error: ErrorDetail


class CorrectionItem(BaseModel):
    """單筆文字修正紀錄。

    JSON 欄位使用規格指定的 `from`，Python 內部屬性以 `from_text` 避開保留字。
    """

    model_config = ConfigDict(populate_by_name=True)

    from_text: str = Field(alias="from")
    to: str
    step: str
    start: int = Field(ge=0)


class TimingMs(BaseModel):
    """辨識請求各階段耗時（毫秒）。"""

    convert: int = Field(ge=0)
    inference: int = Field(ge=0)
    postprocess: int = Field(ge=0)
    total: int = Field(ge=0)


class TranscribeResponse(BaseModel):
    """POST /api/transcribe 成功回應模型。"""

    raw_text: str
    traditional_text: str
    corrected_text: str
    corrections: list[CorrectionItem]
    language: str
    audio_duration_sec: float = Field(ge=0.0)
    timing_ms: TimingMs
    warnings: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """GET /health 健康檢查回應模型。"""

    status: Literal["ok", "degraded"]
    ffmpeg: bool
    model_loaded: bool
    model: str


class RevertedCorrectionInput(BaseModel):
    """前端回報使用者手動還原的單筆修正資訊，用於產生保護詞建議。"""

    model_config = ConfigDict(populate_by_name=True)

    from_text: str = Field(alias="from", min_length=1, max_length=50)
    to: str = Field(min_length=1, max_length=50)
    start: int = Field(ge=0)


class SuggestRequest(BaseModel):
    """POST /api/lexicon/suggest 請求模型。

    original 與 edited 依規格各限制最多 500 字；
    reverted 為選填，供前端傳遞使用者點選還原的修正紀錄以產生保護詞建議。
    """

    original: str = Field(max_length=500)
    edited: str = Field(max_length=500)
    reverted: list[RevertedCorrectionInput] = Field(default_factory=list, max_length=20)


class SuggestionItem(BaseModel):
    """單筆詞庫學習建議。

    - kind == "correction"：使用 wrong 與 right 欄位。
    - kind == "protect"：使用 phrase 欄位（包含上下文的原文），亦可附上 wrong/right 供顯示參考。
    """

    kind: Literal["correction", "protect"]
    wrong: str | None = None
    right: str | None = None
    phrase: str | None = None


class SuggestResponse(BaseModel):
    """POST /api/lexicon/suggest 回應模型。"""

    suggestions: list[SuggestionItem]


class LexiconEntryCreate(BaseModel):
    """POST /api/lexicon/entries 新增使用者詞庫項目請求模型。"""

    type: Literal["correction", "term", "protect"]
    wrong: str | None = None
    right: str | None = None
    term: str | None = None
    category: Literal["stock", "cooking", "daily", "other"] | None = None
    phrase: str | None = None


class LexiconEntryItem(BaseModel):
    """單筆使用者新增的詞庫項目（含系統產生的唯一 id）。"""

    id: str
    type: Literal["correction", "term", "protect"]
    wrong: str | None = None
    right: str | None = None
    term: str | None = None
    category: str | None = None
    phrase: str | None = None
    created_at: str


class LexiconEntryListResponse(BaseModel):
    """GET /api/lexicon/entries 回應模型。"""

    entries: list[LexiconEntryItem]


class LexiconReloadResponse(BaseModel):
    """POST /api/lexicon/reload 成功回應模型。"""

    status: Literal["reloaded"]
    terms_count: int = Field(ge=0)
    corrections_count: int = Field(ge=0)
    protect_count: int = Field(ge=0)
