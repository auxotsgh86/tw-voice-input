"""FastAPI 應用程式組裝模組。

職責：
1. 透過 lifespan 於啟動時載入一次 SenseVoice 模型與後處理管線（模型失敗仍啟動並回報 degraded）。
2. 提供 /health、/api/transcribe、/api/lexicon/* 完整 API 路由與統一繁體中文錯誤處理。
3. 預設不啟用 CORS（前端與 API 同源）；僅於環境變數 ALLOWED_ORIGINS 設定白名單時啟用。
4. 同源提供前端 PWA 靜態檔案。
5. 所有日誌嚴格遵守隱私規範：不記錄辨識文字、使用者編輯文字或詞庫詞彙內容，僅記錄長度、耗時與錯誤碼。
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Request, Response, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.asr import ASREngine, ASRRunner, SherpaSenseVoiceEngine
from app.audio import is_ffmpeg_available, prepare_uploaded_audio
from app.config import AppConfig, load_config
from app.errors import AppError, ErrorCode
from app.lexicon_store import UserLexiconStore
from app.pipeline_holder import PipelineHolder
from app.schemas import (
    CorrectionItem,
    HealthResponse,
    LexiconEntryCreate,
    LexiconEntryItem,
    LexiconEntryListResponse,
    LexiconReloadResponse,
    SuggestionItem,
    SuggestRequest,
    SuggestResponse,
    TimingMs,
    TranscribeResponse,
)
from app.suggest import RevertedSpan, generate_suggestions

logger = logging.getLogger(__name__)


def _configure_logging(level_name: str) -> None:
    """設定應用程式日誌層級與精簡格式。"""
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def create_app(
    config: AppConfig | None = None,
    asr_engine: ASREngine | None = None,
) -> FastAPI:
    """建立並組裝 FastAPI 應用程式實例。

    參數：
        config: 應用程式設定，未提供時由環境變數載入。
        asr_engine: 選填的外部 ASR 引擎（供測試注入假引擎，不需載入真實 ONNX 模型）。
    """
    app_config = config or load_config()
    _configure_logging(app_config.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        """服務啟動時載入模型與詞庫管線，關閉時釋放資源。"""
        store = UserLexiconStore(
            manual_lexicon_path=app_config.lexicon_path,
            user_lexicon_path=app_config.user_lexicon_path,
        )
        holder = PipelineHolder(config=app_config, store=store)

        if asr_engine is not None:
            engine: ASREngine = asr_engine
        else:
            real_engine = SherpaSenseVoiceEngine(
                model_path=app_config.model_file,
                tokens_path=app_config.tokens_file,
                model_name=app_config.model_label,
                language=app_config.asr_language,
                use_itn=app_config.asr_use_itn,
                num_threads=app_config.asr_num_threads,
            )
            real_engine.load()
            engine = real_engine

        runner = ASRRunner(engine=engine, max_concurrency=app_config.asr_max_concurrency)

        application.state.config = app_config
        application.state.store = store
        application.state.pipeline_holder = holder
        application.state.asr_runner = runner

        logger.info(
            "服務初始化完成：ffmpeg=%s model_loaded=%s host=%s port=%d",
            is_ffmpeg_available(),
            runner.is_ready,
            app_config.host,
            app_config.port,
        )
        yield
        holder.pipeline.close()
        logger.info("語音辨識服務已關閉")

    application = FastAPI(
        title="中文語音辨識前置工具",
        version="0.1.0",
        lifespan=lifespan,
    )

    # 預設不開放 CORS；僅當設定白名單（已於 config.py 驗證不含 '*'）時掛載
    if app_config.allowed_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=list(app_config.allowed_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Content-Type"],
        )

    # --- 統一例外處理器 ---

    @application.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        """將可預期的業務例外轉為統一 JSON 錯誤格式。"""
        return JSONResponse(status_code=exc.status_code, content=exc.to_payload())

    @application.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, _exc: RequestValidationError
    ) -> JSONResponse:
        """將 FastAPI / Pydantic 請求驗證錯誤轉為統一繁體中文錯誤格式。"""
        if request.url.path == "/api/transcribe":
            err = AppError(
                ErrorCode.EMPTY_AUDIO,
                "缺少上傳的音訊檔案（欄位名稱需為 audio）。",
            )
        else:
            err = AppError(
                ErrorCode.INVALID_ENTRY,
                "請求欄位格式或長度不符規定，請檢查後重試。",
            )
        logger.warning(
            "請求驗證失敗：path=%s code=%s",
            request.url.path,
            err.code.value,
        )
        return JSONResponse(status_code=err.status_code, content=err.to_payload())

    @application.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        """攔截未預期例外：只記日誌（不含堆疊給前端，亦不含請求內容），回傳標準 500。"""
        logger.error(
            "伺服器未預期錯誤：path=%s error=%s",
            request.url.path,
            type(exc).__name__,
        )
        err = AppError(ErrorCode.INTERNAL_ERROR)
        return JSONResponse(status_code=err.status_code, content=err.to_payload())

    # --- API 路由 ---

    @application.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        """系統健康檢查：任一關鍵相依異常時回傳 degraded，HTTP 維持 200 方便監控判讀。"""
        runner: ASRRunner = request.app.state.asr_runner
        ffmpeg_ok = is_ffmpeg_available()
        model_ok = runner.is_ready
        overall = "ok" if (ffmpeg_ok and model_ok) else "degraded"
        return HealthResponse(
            status=overall,
            ffmpeg=ffmpeg_ok,
            model_loaded=model_ok,
            model=runner.model_name,
        )

    @application.post(
        "/api/transcribe",
        response_model=TranscribeResponse,
        response_model_by_alias=True,
    )
    async def transcribe(
        request: Request,
        audio: UploadFile = File(...),
    ) -> TranscribeResponse:
        """接收手機錄音、轉為 16kHz WAV、執行 SenseVoice 推論與後處理管線。"""
        total_start = time.perf_counter()
        cfg: AppConfig = request.app.state.config
        runner: ASRRunner = request.app.state.asr_runner
        holder: PipelineHolder = request.app.state.pipeline_holder

        if not runner.is_ready:
            raise AppError(ErrorCode.MODEL_NOT_READY)

        # 1. 驗證、串流寫檔、ffmpeg 轉檔與自動清理暫存目錄
        prepared = await prepare_uploaded_audio(
            upload=audio,
            max_upload_bytes=cfg.max_upload_bytes,
            ffmpeg_timeout_sec=cfg.ffmpeg_timeout_sec,
            min_audio_duration_sec=cfg.min_audio_duration_sec,
        )

        # 2. SenseVoice CPU 推論（受 Semaphore 限流並於 thread pool 執行）
        asr_result, inference_ms = await runner.transcribe(
            samples=prepared.samples,
            sample_rate=prepared.sample_rate,
        )

        # 3. 取得目前生效中的 Pipeline 參考並以非同步執行後處理（有設逾時的步驟不阻塞 event loop）
        pp_start = time.perf_counter()
        pipeline = holder.pipeline
        pp_result = await pipeline.run_async(asr_result.text)
        postprocess_ms = int((time.perf_counter() - pp_start) * 1000)
        total_ms = int((time.perf_counter() - total_start) * 1000)

        # 嚴格遵守隱私原則：log 不得記錄辨識文字內容，僅記錄長度、修正數與耗時
        logger.info(
            "辨識請求完成：duration_sec=%.2f raw_len=%d corrected_len=%d "
            "corrections=%d warnings=%d total_ms=%d",
            prepared.duration_sec,
            len(pp_result.raw_text),
            len(pp_result.corrected_text),
            len(pp_result.corrections),
            len(pp_result.warnings),
            total_ms,
        )

        return TranscribeResponse(
            raw_text=pp_result.raw_text,
            traditional_text=pp_result.traditional_text,
            corrected_text=pp_result.corrected_text,
            corrections=[
                CorrectionItem(
                    from_text=c.from_text,
                    to=c.to,
                    step=c.step,
                    start=c.start,
                )
                for c in pp_result.corrections
            ],
            language=asr_result.language,
            audio_duration_sec=prepared.duration_sec,
            timing_ms=TimingMs(
                convert=prepared.convert_ms,
                inference=inference_ms,
                postprocess=postprocess_ms,
                total=total_ms,
            ),
            warnings=pp_result.warnings,
        )

    @application.post("/api/lexicon/suggest", response_model=SuggestResponse)
    async def suggest_lexicon(
        request: Request,
        payload: SuggestRequest,
    ) -> SuggestResponse:
        """比對辨識結果與使用者修改後版本，產生詞庫與保護詞學習建議。"""
        start_ts = time.perf_counter()
        holder: PipelineHolder = request.app.state.pipeline_holder

        reverted_spans = [
            RevertedSpan(from_text=r.from_text, to=r.to, start=r.start)
            for r in payload.reverted
        ]
        items = generate_suggestions(
            original=payload.original,
            edited=payload.edited,
            lexicon=holder.lexicon,
            reverted=reverted_spans,
        )
        elapsed_ms = int((time.perf_counter() - start_ts) * 1000)

        # 嚴格遵守隱私原則：僅記錄輸入長度、建議筆數與耗時，不記錄文字內容
        logger.info(
            "詞庫建議計算完成：orig_len=%d edited_len=%d reverted=%d suggestions=%d ms=%d",
            len(payload.original),
            len(payload.edited),
            len(reverted_spans),
            len(items),
            elapsed_ms,
        )
        return SuggestResponse(
            suggestions=[
                SuggestionItem(
                    kind=item.kind,
                    wrong=item.wrong,
                    right=item.right,
                    phrase=item.phrase,
                )
                for item in items
            ]
        )

    @application.get("/api/lexicon/entries", response_model=LexiconEntryListResponse)
    async def list_lexicon_entries(request: Request) -> LexiconEntryListResponse:
        """列出由 App 新增至 user_lexicon.yaml 的所有項目。"""
        store: UserLexiconStore = request.app.state.store
        entries = await store.list_entries()
        return LexiconEntryListResponse(entries=entries)

    @application.post(
        "/api/lexicon/entries",
        response_model=LexiconEntryItem,
        status_code=status.HTTP_201_CREATED,
    )
    async def create_lexicon_entry(
        request: Request,
        payload: LexiconEntryCreate,
    ) -> LexiconEntryItem:
        """新增一筆詞庫項目至 user_lexicon.yaml 並立即熱重載生效。"""
        holder: PipelineHolder = request.app.state.pipeline_holder
        return await holder.add_entry_and_reload(payload)

    @application.delete(
        "/api/lexicon/entries/{entry_id}",
        status_code=status.HTTP_204_NO_CONTENT,
    )
    async def delete_lexicon_entry(request: Request, entry_id: str) -> Response:
        """刪除指定 id 的使用者詞庫項目並立即熱重載生效。"""
        holder: PipelineHolder = request.app.state.pipeline_holder
        await holder.delete_entry_and_reload(entry_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @application.post("/api/lexicon/reload", response_model=LexiconReloadResponse)
    async def reload_lexicon(request: Request) -> LexiconReloadResponse:
        """手動編輯 lexicon.yaml 後呼叫此端點即可熱重載詞庫，不需重載 ONNX 模型。"""
        holder: PipelineHolder = request.app.state.pipeline_holder
        lexicon = await holder.reload()
        return LexiconReloadResponse(
            status="reloaded",
            terms_count=lexicon.terms_count,
            corrections_count=lexicon.corrections_count,
            protect_count=lexicon.protect_count,
        )

    # --- 靜態檔掛載（與 API 同源，必須放在所有 API 路由之後） ---
    if app_config.static_dir.is_dir():
        application.mount(
            "/static",
            StaticFiles(directory=str(app_config.static_dir)),
            name="static_assets",
        )
        application.mount(
            "/",
            StaticFiles(directory=str(app_config.static_dir), html=True),
            name="pwa_root",
        )

    return application


# 供 uvicorn app.main:app 直接啟動的預設實例
app = create_app()
