"""統一錯誤碼、HTTP 狀態碼與繁體中文錯誤訊息定義模組。

所有 API 錯誤回應均遵守統一格式：
    {"error": {"code": "<ERROR_CODE>", "message": "<給使用者看的中文訊息>"}}
"""

from __future__ import annotations

from enum import StrEnum


class ErrorCode(StrEnum):
    """系統定義的標準錯誤碼列舉。"""

    # 語音上傳與辨識錯誤碼
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
    EMPTY_AUDIO = "EMPTY_AUDIO"
    CONVERT_FAILED = "CONVERT_FAILED"
    MODEL_NOT_READY = "MODEL_NOT_READY"
    INTERNAL_ERROR = "INTERNAL_ERROR"

    # 詞庫管理與學習相關錯誤碼
    INVALID_ENTRY = "INVALID_ENTRY"
    LEXICON_CONFLICT = "LEXICON_CONFLICT"
    ENTRY_NOT_FOUND = "ENTRY_NOT_FOUND"
    LEXICON_WRITE_FAILED = "LEXICON_WRITE_FAILED"
    LEXICON_RELOAD_FAILED = "LEXICON_RELOAD_FAILED"


# 各錯誤碼對應的預設 HTTP 狀態碼與使用者友善繁體中文訊息
ERROR_DEFAULTS: dict[ErrorCode, tuple[int, str]] = {
    ErrorCode.FILE_TOO_LARGE: (413, "音檔超過大小上限，請縮短錄音時間後再試。"),
    ErrorCode.UNSUPPORTED_FORMAT: (
        415,
        "不支援此音訊格式，請使用瀏覽器內建錄音功能或上傳常見音訊檔。",
    ),
    ErrorCode.EMPTY_AUDIO: (422, "沒有偵測到有效音訊或錄音時間太短，請再錄一次。"),
    ErrorCode.CONVERT_FAILED: (422, "音訊轉檔失敗或逾時，請重新錄音或檢查音檔是否損毀。"),
    ErrorCode.MODEL_NOT_READY: (
        503,
        "語音辨識模型尚未就緒，請稍後再試或檢查伺服器模型狀態。",
    ),
    ErrorCode.INTERNAL_ERROR: (500, "伺服器發生未預期的錯誤，請稍後再試。"),
    ErrorCode.INVALID_ENTRY: (422, "詞庫項目格式不正確，請檢查欄位內容。"),
    ErrorCode.LEXICON_CONFLICT: (409, "此項目與既有詞庫衝突，請修改後再試。"),
    ErrorCode.ENTRY_NOT_FOUND: (404, "找不到指定的詞庫項目，可能已被刪除。"),
    ErrorCode.LEXICON_WRITE_FAILED: (500, "寫入使用者詞庫失敗，原本的詞庫內容未受影響。"),
    ErrorCode.LEXICON_RELOAD_FAILED: (422, "重新載入詞庫失敗，仍維持原本生效的詞庫設定。"),
}


class AppError(Exception):
    """應用程式可預期的業務錯誤例外。

    由 FastAPI 全域例外處理器攔截，轉換為標準 JSON 錯誤格式，不暴露內部堆疊。
    """

    def __init__(
        self,
        code: ErrorCode,
        message: str | None = None,
        status_code: int | None = None,
    ) -> None:
        default_status, default_message = ERROR_DEFAULTS[code]
        self.code: ErrorCode = code
        self.status_code: int = status_code if status_code is not None else default_status
        self.message: str = message if message is not None else default_message
        super().__init__(self.message)

    def to_payload(self) -> dict[str, dict[str, str]]:
        """轉換為統一的錯誤回應字典格式。"""
        return {
            "error": {
                "code": self.code.value,
                "message": self.message,
            }
        }
