"""語音辨識引擎抽象介面與 SenseVoice（sherpa-onnx）實作模組。

設計重點：
1. 定義 ASREngine Protocol，測試時可注入假引擎，無需下載真實模型也能完整測試 API。
2. SherpaSenseVoiceEngine 使用 sherpa-onnx + INT8 量化模型，純 CPU 推論，開啟 use_itn=True。
3. 模型載入失敗時不拋出未捕捉例外導致整個服務無法啟動，而是保持 is_ready=False，
   讓 /health 回報 degraded、/api/transcribe 回報 MODEL_NOT_READY（503）。
4. ASRRunner 透過 asyncio.Semaphore 限制同時推論數，並以 asyncio.to_thread 在 thread pool 執行。
5. 所有 log 絕不記錄辨識出的文字內容，只記錄耗時、語言代碼與錯誤狀態。
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from app.errors import AppError, ErrorCode

logger = logging.getLogger(__name__)

# SenseVoice 語言標記格式（例如 "<|zh|>"）
_LANG_TAG_RE = re.compile(r"^<\|\s*([a-zA-Z0-9_-]+)\s*\|>$")


@dataclass(frozen=True)
class ASRResult:
    """語音辨識原始輸出結果。"""

    text: str
    language: str


class ASREngine(Protocol):
    """語音辨識引擎介面協定。"""

    @property
    def is_ready(self) -> bool:
        """回傳模型是否已成功載入且可供推論。"""
        ...

    @property
    def model_name(self) -> str:
        """回傳供 /health 顯示的模型名稱。"""
        ...

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> ASRResult:
        """對 16kHz 單聲道 float32 音訊波形執行離線辨識。"""
        ...


def _clean_language_tag(raw_lang: str | None, fallback: str) -> str:
    """正規化 SenseVoice 回傳的語言代碼（去除 <|...|> 包裝）。"""
    if not raw_lang:
        return fallback or "zh"
    cleaned = raw_lang.strip()
    match = _LANG_TAG_RE.match(cleaned)
    if match:
        return match.group(1).lower()
    return cleaned.lower() or fallback or "zh"


class SherpaSenseVoiceEngine:
    """基於 sherpa-onnx 的 SenseVoice-Small INT8 離線辨識引擎。"""

    def __init__(
        self,
        model_path: Path,
        tokens_path: Path,
        model_name: str = "sense-voice-int8-2024-07-17",
        language: str = "zh",
        use_itn: bool = True,
        num_threads: int = 2,
    ) -> None:
        self._model_path = model_path
        self._tokens_path = tokens_path
        self._model_name = model_name
        self._language = language
        self._use_itn = use_itn
        self._num_threads = num_threads
        self._recognizer: Any | None = None

    @property
    def is_ready(self) -> bool:
        """回傳 ONNX 推論器是否已載入完成。"""
        return self._recognizer is not None

    @property
    def model_name(self) -> str:
        """回傳模型識別名稱。"""
        return self._model_name

    def load(self) -> bool:
        """載入 SenseVoice INT8 模型與 tokens.txt，回傳是否成功。

        若模型檔案尚未下載或載入失敗，僅記錄錯誤並回傳 False，
        讓服務進入 degraded 狀態而不中斷啟動。
        """
        if not self._model_path.is_file() or not self._tokens_path.is_file():
            logger.warning(
                "找不到 SenseVoice 模型檔，服務將以 degraded 狀態啟動（請執行 scripts/download_model.sh）"
            )
            self._recognizer = None
            return False

        start_ts = time.perf_counter()
        try:
            import sherpa_onnx

            self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(self._model_path),
                tokens=str(self._tokens_path),
                num_threads=self._num_threads,
                sample_rate=16000,
                feature_dim=80,
                decoding_method="greedy_search",
                provider="cpu",
                language=self._language,
                use_itn=self._use_itn,
                debug=False,
            )
        except Exception as exc:  # noqa: BLE001 — 模型載入任何失敗都應降級而非讓程序崩潰
            logger.error("載入 SenseVoice 模型失敗：error=%s", type(exc).__name__)
            self._recognizer = None
            return False

        load_ms = int((time.perf_counter() - start_ts) * 1000)
        logger.info(
            "SenseVoice 模型載入成功：model=%s language=%s use_itn=%s threads=%d load_ms=%d",
            self._model_name,
            self._language or "auto",
            self._use_itn,
            self._num_threads,
            load_ms,
        )
        return True

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> ASRResult:
        """使用已載入的 sherpa-onnx 辨識器同步執行單次離線辨識。"""
        if self._recognizer is None:
            raise AppError(ErrorCode.MODEL_NOT_READY)

        mono = np.ascontiguousarray(samples, dtype=np.float32)
        if mono.ndim > 1:
            mono = mono[:, 0]

        stream = self._recognizer.create_stream()
        stream.accept_waveform(sample_rate, mono)
        self._recognizer.decode_stream(stream)

        result_obj = stream.result
        raw_text = str(getattr(result_obj, "text", "") or "").strip()
        raw_lang = getattr(result_obj, "lang", "") or ""
        language = _clean_language_tag(raw_lang, fallback=self._language or "zh")
        return ASRResult(text=raw_text, language=language)


class ASRRunner:
    """以 Semaphore 限流並將推論派送至 thread pool 執行的非同步包裝器。"""

    def __init__(self, engine: ASREngine, max_concurrency: int = 2) -> None:
        self._engine = engine
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))

    @property
    def engine(self) -> ASREngine:
        """回傳底層 ASR 引擎參考。"""
        return self._engine

    @property
    def is_ready(self) -> bool:
        """回傳底層引擎是否已就緒。"""
        return self._engine.is_ready

    @property
    def model_name(self) -> str:
        """回傳模型識別名稱。"""
        return self._engine.model_name

    async def transcribe(self, samples: np.ndarray, sample_rate: int) -> tuple[ASRResult, int]:
        """在 Semaphore 控管下於背景執行緒執行推論，回傳 (ASRResult, inference_ms)。"""
        if not self._engine.is_ready:
            raise AppError(ErrorCode.MODEL_NOT_READY)

        async with self._semaphore:
            start_ts = time.perf_counter()
            result = await asyncio.to_thread(self._engine.transcribe, samples, sample_rate)
            inference_ms = int((time.perf_counter() - start_ts) * 1000)

        # 嚴格遵守隱私原則：log 僅記輸出字數、語言代碼與耗時，不記錄辨識內容
        logger.info(
            "ASR 推論完成：text_len=%d language=%s inference_ms=%d",
            len(result.text),
            result.language,
            inference_ms,
        )
        return result, inference_ms
