"""後處理管線持有與熱重載管理器（PipelineHolder）。

設計重點：
1. 持有目前生效中的 (Pipeline, LexiconData) 參考，供所有 /api/transcribe 請求無鎖讀取。
2. 新增／刪除使用者詞庫項目或呼叫 reload 時，先完整建置新的 Pipeline 與詞庫索引，
   確認無誤後才以單一參考替換方式切換；進行中的請求會繼續使用原本的舊 Pipeline。
3. 服務必須以單一 worker（uvicorn --workers 1）執行，以確保記憶體內詞庫狀態單一且同步。
"""

from __future__ import annotations

import logging
import shutil

from app.config import AppConfig
from app.errors import AppError, ErrorCode
from app.lexicon_store import UserLexiconStore
from app.postprocess import LexiconData, LexiconFormatError, Pipeline, build_pipeline
from app.schemas import LexiconEntryCreate, LexiconEntryItem

logger = logging.getLogger(__name__)


class PipelineHolder:
    """負責持有與原子熱重載後處理管線的管理器。"""

    def __init__(self, config: AppConfig, store: UserLexiconStore) -> None:
        self._config = config
        self._store = store
        pipeline, lexicon = build_pipeline(config)
        self._pipeline: Pipeline = pipeline
        self._lexicon: LexiconData = lexicon
        logger.info(
            "後處理管線初始化完成：steps=%d terms=%d corrections=%d protect=%d",
            len(pipeline.step_names),
            lexicon.terms_count,
            lexicon.corrections_count,
            lexicon.protect_count,
        )

    @property
    def pipeline(self) -> Pipeline:
        """取得目前生效中的 Pipeline 參考。"""
        return self._pipeline

    @property
    def lexicon(self) -> LexiconData:
        """取得目前生效中的合併詞庫快照參考。"""
        return self._lexicon

    @property
    def phonetic_index(self):
        """取得目前生效中的共用拼音索引參考（隨熱重載與詞庫同步切換）。"""
        return self._pipeline.phonetic_index

    def _rebuild_and_swap_sync(self) -> LexiconData:
        """建立全新 Pipeline（含新詞庫與新共用拼音索引）後再原子替換參考。"""
        new_pipeline, new_lexicon = build_pipeline(self._config)
        old_pipeline = self._pipeline
        # 建好新的才替換參考，正在執行的請求仍安全持有舊參考
        self._pipeline = new_pipeline
        self._lexicon = new_lexicon
        old_pipeline.close()
        logger.info(
            "後處理管線熱重載完成：terms=%d corrections=%d protect=%d",
            new_lexicon.terms_count,
            new_lexicon.corrections_count,
            new_lexicon.protect_count,
        )
        return new_lexicon

    async def reload(self) -> LexiconData:
        """重新讀取 lexicon.yaml 與 user_lexicon.yaml 並熱重載 Pipeline。"""
        async with self._store.lock:
            try:
                return self._rebuild_and_swap_sync()
            except (LexiconFormatError, ValueError) as exc:
                logger.warning("手動重載詞庫失敗：error=%s", type(exc).__name__)
                raise AppError(ErrorCode.LEXICON_RELOAD_FAILED, str(exc)) from exc

    async def add_entry_and_reload(self, payload: LexiconEntryCreate) -> LexiconEntryItem:
        """新增一筆使用者詞庫項目並立即熱重載 Pipeline。

        若寫入後建置新 Pipeline 發生異常，會自動還原備份並維持原本生效的詞庫與管線。
        """
        async with self._store.lock:
            had_existing_file = self._store.user_path.is_file()
            created = self._store.add_entry_unlocked(payload)
            try:
                self._rebuild_and_swap_sync()
            except Exception as exc:  # noqa: BLE001 — 需確保異常時回復原檔案
                logger.error("新增詞庫後重載管線失敗，正在還原檔案：error=%s", type(exc).__name__)
                self._rollback_user_file(had_existing_file)
                raise AppError(ErrorCode.LEXICON_WRITE_FAILED) from exc
            return created

    async def delete_entry_and_reload(self, entry_id: str) -> None:
        """刪除一筆使用者詞庫項目並立即熱重載 Pipeline。"""
        async with self._store.lock:
            had_existing_file = self._store.user_path.is_file()
            self._store.delete_entry_unlocked(entry_id)
            try:
                self._rebuild_and_swap_sync()
            except Exception as exc:  # noqa: BLE001 — 需確保異常時回復原檔案
                logger.error("刪除詞庫後重載管線失敗，正在還原檔案：error=%s", type(exc).__name__)
                self._rollback_user_file(had_existing_file)
                raise AppError(ErrorCode.LEXICON_WRITE_FAILED) from exc

    def _rollback_user_file(self, had_existing_file: bool) -> None:
        """在極端重載失敗情況下，以 .bak 還原 user_lexicon.yaml。"""
        try:
            if had_existing_file and self._store.backup_path.is_file():
                shutil.copy2(self._store.backup_path, self._store.user_path)
            elif not had_existing_file:
                self._store.user_path.unlink(missing_ok=True)
        except OSError:
            logger.error("回滾使用者詞庫備份失敗")
