"""使用者詞庫（lexicon/user_lexicon.yaml）安全讀寫管理模組。

安全與可靠性設計：
1. 寫入路徑於初始化時鎖定為固定絕對路徑，完全不受任何 HTTP 請求參數影響。
2. 所有寫入前皆嚴格驗證：長度 1–20 字、不可含換行或控制字元、誤辨與正確詞不可相同、
   誤辨詞不可為既有正確詞或保護詞，並檢查是否與手動詞庫或使用者詞庫既有項目衝突。
3. 透過 asyncio.Lock 序列保護所有寫入與刪除，避免併發寫檔造成損毀。
4. 寫入前先備份為 user_lexicon.yaml.bak，再寫入同目錄暫存檔並 fsync + os.replace 原子替換。
5. 所有 log 絕不記錄詞庫文字內容，僅記錄動作、項目編號、型別、總筆數與錯誤碼。
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from app.errors import AppError, ErrorCode
from app.postprocess.lexicon import LexiconData, load_lexicon
from app.schemas import LexiconEntryCreate, LexiconEntryItem

logger = logging.getLogger(__name__)

# 欄位長度與字元安全限制
MIN_FIELD_LEN = 1
MAX_FIELD_LEN = 20
VALID_CATEGORIES: frozenset[str] = frozenset({"stock", "cooking", "daily", "other"})
_HAS_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")


def _norm_key(text: str) -> str:
    """詞彙比對正規化鍵值（含英文字母不分大小寫）。"""
    return text.lower() if _HAS_ASCII_LETTER_RE.search(text) else text


def _validate_entry_text(raw: str | None, field_label: str) -> str:
    """驗證詞庫文字欄位：必填、無換行或控制字元、去頭尾空白後長度介於 1–20 字。"""
    if raw is None or not isinstance(raw, str):
        raise AppError(
            ErrorCode.INVALID_ENTRY,
            f"欄位「{field_label}」為必填，請輸入 1 到 {MAX_FIELD_LEN} 個字。",
        )

    # 先檢查換行與控制字元（包含 \r、\n、\t 及 ASCII 0x00–0x1F、0x7F）
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise AppError(
            ErrorCode.INVALID_ENTRY,
            f"欄位「{field_label}」不可包含換行或控制字元。",
        )

    cleaned = raw.strip()
    if len(cleaned) < MIN_FIELD_LEN or len(cleaned) > MAX_FIELD_LEN:
        raise AppError(
            ErrorCode.INVALID_ENTRY,
            f"欄位「{field_label}」長度必須介於 {MIN_FIELD_LEN} 到 {MAX_FIELD_LEN} 個字。",
        )
    return cleaned


class UserLexiconStore:
    """負責 lexicon/user_lexicon.yaml 的驗證、衝突檢查、備份與原子寫入。"""

    def __init__(self, manual_lexicon_path: Path, user_lexicon_path: Path) -> None:
        # 強制解析為固定絕對路徑，不接受外部動態更改
        self._manual_path: Path = manual_lexicon_path.resolve()
        self._user_path: Path = user_lexicon_path.resolve()
        self._backup_path: Path = self._user_path.with_name(f"{self._user_path.name}.bak")
        self._lock = asyncio.Lock()

    @property
    def user_path(self) -> Path:
        """回傳使用者詞庫固定檔案路徑。"""
        return self._user_path

    @property
    def backup_path(self) -> Path:
        """回傳使用者詞庫備份檔案路徑（.bak）。"""
        return self._backup_path

    @property
    def lock(self) -> asyncio.Lock:
        """回傳寫入保護鎖，供 PipelineHolder 協調原子更新與熱重載。"""
        return self._lock

    def _read_entries_sync(self) -> list[dict[str, Any]]:
        """同步讀取 user_lexicon.yaml；檔案不存在時回傳空清單。"""
        if not self._user_path.is_file():
            return []
        try:
            raw = yaml.safe_load(self._user_path.read_text(encoding="utf-8"))
        except (yaml.YAMLError, OSError) as exc:
            logger.error("讀取使用者詞庫失敗：error=%s", type(exc).__name__)
            raise AppError(
                ErrorCode.LEXICON_WRITE_FAILED,
                "讀取使用者詞庫檔案失敗，請檢查檔案權限或改用 .bak 備份還原。",
            ) from exc

        if raw is None:
            return []
        if not isinstance(raw, dict) or not isinstance(raw.get("entries", []), list):
            raise AppError(
                ErrorCode.LEXICON_WRITE_FAILED,
                "使用者詞庫檔案結構異常，請改用 .bak 備份還原。",
            )

        entries: list[dict[str, Any]] = []
        for item in raw.get("entries", []):
            if isinstance(item, dict):
                entries.append(dict(item))
        return entries

    def _atomic_write_sync(self, entries: list[dict[str, Any]]) -> None:
        """執行備份與原子寫入：先備份 .bak，再寫同目錄暫存檔並 os.replace。"""
        parent = self._user_path.parent
        tmp_path: Path | None = None
        try:
            parent.mkdir(parents=True, exist_ok=True)

            # 寫入前先保留上一版備份（user_lexicon.yaml.bak）
            if self._user_path.is_file():
                shutil.copy2(self._user_path, self._backup_path)

            payload = {"entries": entries}
            header = (
                "# 此檔案由語音辨識 App 自動維護，請透過設定頁「我新增的詞」管理。\n"
                "# 每次寫入前會自動備份上一版至 user_lexicon.yaml.bak。\n"
            )
            yaml_body = yaml.safe_dump(
                payload,
                allow_unicode=True,
                sort_keys=False,
                default_flow_style=False,
            )

            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=parent,
                prefix=f"{self._user_path.name}.tmp.",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(header)
                tmp_file.write(yaml_body)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())

            os.replace(tmp_path, self._user_path)
            tmp_path = None
        except OSError as exc:
            logger.error("原子寫入使用者詞庫失敗：error=%s", type(exc).__name__)
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise AppError(ErrorCode.LEXICON_WRITE_FAILED) from exc

    def _load_merged_snapshot_sync(self) -> LexiconData:
        """載入目前主詞庫與使用者詞庫的合併快照，供衝突檢查使用。"""
        return load_lexicon(self._manual_path, self._user_path)

    def _check_conflicts(
        self,
        entry_type: str,
        cleaned_fields: dict[str, str],
        existing_user_entries: list[dict[str, Any]],
        merged: LexiconData,
    ) -> None:
        """檢查待新增項目是否與既有手動詞庫或使用者詞庫衝突，衝突時說明是與哪一筆衝突。"""
        all_term_keys = {_norm_key(t): t for t in merged.all_terms}
        all_protect_keys = {_norm_key(p): p for p in merged.all_protect}
        all_corr_keys = {_norm_key(r.wrong): (r.wrong, r.right) for r in merged.corrections}

        if entry_type == "correction":
            wrong = cleaned_fields["wrong"]
            w_key = _norm_key(wrong)

            if w_key in all_term_keys:
                conflict_term = all_term_keys[w_key]
                raise AppError(
                    ErrorCode.LEXICON_CONFLICT,
                    f"誤辨詞不可為既有正確詞，與現有正確詞「{conflict_term}」衝突。",
                )
            if w_key in all_protect_keys:
                conflict_prot = all_protect_keys[w_key]
                raise AppError(
                    ErrorCode.LEXICON_CONFLICT,
                    f"誤辨詞不可為既有保護詞，與現有保護詞「{conflict_prot}」衝突。",
                )
            if w_key in all_corr_keys:
                old_wrong, old_right = all_corr_keys[w_key]
                raise AppError(
                    ErrorCode.LEXICON_CONFLICT,
                    f"與既有誤辨對照「{old_wrong} → {old_right}」衝突。",
                )

        elif entry_type == "term":
            term = cleaned_fields["term"]
            t_key = _norm_key(term)

            if t_key in all_term_keys:
                conflict_term = all_term_keys[t_key]
                raise AppError(
                    ErrorCode.LEXICON_CONFLICT,
                    f"此正確詞已存在於詞庫中，與既有正確詞「{conflict_term}」重複。",
                )
            if t_key in all_corr_keys:
                old_wrong, old_right = all_corr_keys[t_key]
                raise AppError(
                    ErrorCode.LEXICON_CONFLICT,
                    f"此正確詞與既有誤辨對照「{old_wrong} → {old_right}」的誤辨詞衝突。",
                )

        elif entry_type == "protect":
            phrase = cleaned_fields["phrase"]
            p_key = _norm_key(phrase)

            if p_key in all_protect_keys:
                conflict_prot = all_protect_keys[p_key]
                raise AppError(
                    ErrorCode.LEXICON_CONFLICT,
                    f"此保護詞已存在，與既有保護詞「{conflict_prot}」重複。",
                )

            # 亦檢查使用者詞庫既有保護詞（確保重複檢核一致）
            for item in existing_user_entries:
                if item.get("type") == "protect" and _norm_key(str(item.get("phrase", ""))) == p_key:
                    raise AppError(
                        ErrorCode.LEXICON_CONFLICT,
                        f"此保護詞已存在，與既有保護詞「{item.get('phrase')}」重複。",
                    )

    def _to_schema(self, raw: dict[str, Any]) -> LexiconEntryItem:
        """將內部字典項目轉為 API 回應模型。"""
        return LexiconEntryItem(
            id=str(raw.get("id", "")),
            type=raw["type"],
            wrong=raw.get("wrong"),
            right=raw.get("right"),
            term=raw.get("term"),
            category=raw.get("category"),
            phrase=raw.get("phrase"),
            created_at=str(raw.get("created_at", "")),
        )

    async def list_entries(self) -> list[LexiconEntryItem]:
        """列出所有由 App 新增的詞庫項目（不含 lexicon.yaml）。"""
        async with self._lock:
            entries = self._read_entries_sync()
        return [self._to_schema(item) for item in entries]

    async def add_entry(self, payload: LexiconEntryCreate) -> LexiconEntryItem:
        """驗證、檢查衝突並原子寫入一筆新項目（在內部取得寫入鎖）。"""
        async with self._lock:
            return self.add_entry_unlocked(payload)

    def add_entry_unlocked(self, payload: LexiconEntryCreate) -> LexiconEntryItem:
        """在呼叫端已持有 self.lock 的前提下執行驗證與原子寫入。"""
        cleaned: dict[str, str] = {}

        if payload.type == "correction":
            wrong = _validate_entry_text(payload.wrong, "誤辨詞")
            right = _validate_entry_text(payload.right, "正確詞")
            if wrong == right:
                raise AppError(
                    ErrorCode.INVALID_ENTRY,
                    "誤辨詞與正確詞不可相同，請重新確認。",
                )
            cleaned = {"wrong": wrong, "right": right}

        elif payload.type == "term":
            term = _validate_entry_text(payload.term, "正確詞")
            category = payload.category or "other"
            if category not in VALID_CATEGORIES:
                raise AppError(
                    ErrorCode.INVALID_ENTRY,
                    "分類不正確，請選擇 stock、cooking、daily 或 other。",
                )
            cleaned = {"term": term, "category": category}

        elif payload.type == "protect":
            phrase = _validate_entry_text(payload.phrase, "保護詞")
            cleaned = {"phrase": phrase}

        else:
            raise AppError(
                ErrorCode.INVALID_ENTRY,
                "不支援的詞庫項目類型，僅支援 correction、term、protect。",
            )

        existing_entries = self._read_entries_sync()
        merged = self._load_merged_snapshot_sync()
        self._check_conflicts(payload.type, cleaned, existing_entries, merged)

        new_entry: dict[str, Any] = {
            "id": uuid.uuid4().hex[:12],
            "type": payload.type,
            **cleaned,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        updated_entries = [*existing_entries, new_entry]
        self._atomic_write_sync(updated_entries)

        # 嚴格遵守隱私原則：log 僅記 id、類型與筆數，不記錄任何詞彙內容
        logger.info(
            "已新增使用者詞庫項目：id=%s type=%s total_entries=%d",
            new_entry["id"],
            new_entry["type"],
            len(updated_entries),
        )
        return self._to_schema(new_entry)

    async def delete_entry(self, entry_id: str) -> None:
        """依 id 刪除一筆使用者詞庫項目並原子寫回（在內部取得寫入鎖）。"""
        async with self._lock:
            self.delete_entry_unlocked(entry_id)

    def delete_entry_unlocked(self, entry_id: str) -> None:
        """在呼叫端已持有 self.lock 的前提下刪除項目並原子寫回。"""
        cleaned_id = entry_id.strip()
        if not cleaned_id:
            raise AppError(ErrorCode.ENTRY_NOT_FOUND)

        existing_entries = self._read_entries_sync()
        remaining = [item for item in existing_entries if str(item.get("id")) != cleaned_id]
        if len(remaining) == len(existing_entries):
            raise AppError(ErrorCode.ENTRY_NOT_FOUND)

        self._atomic_write_sync(remaining)
        logger.info(
            "已刪除使用者詞庫項目：id=%s total_entries=%d",
            cleaned_id,
            len(remaining),
        )
