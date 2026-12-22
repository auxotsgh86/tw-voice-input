"""音訊上傳驗證、串流寫檔、ffmpeg 轉檔與暫存清理模組。

安全與隱私重點（對齊規格第 3、5、7 節）：
1. 副檔名與 MIME 雙白名單檢查（容忍帶參數的 MIME，如 audio/webm;codecs=opus）。
2. 上傳檔邊讀邊計算大小，超過上限立即中止回傳 FILE_TOO_LARGE（413），不一次讀進記憶體。
3. 所有暫存檔皆存放於 tempfile.TemporaryDirectory，檔名由程式產生（絕不使用使用者檔名），
   請求結束時無論成功或失敗均立即刪除整個暫存目錄。
4. 以 asyncio.create_subprocess_exec（參數陣列、不經過 shell）呼叫 ffmpeg，附帶逾時保護。
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf

from app.errors import AppError, ErrorCode

logger = logging.getLogger(__name__)

# 允許的副檔名白名單（不含小數點，小寫）
ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {"webm", "mp4", "m4a", "ogg", "wav", "aac", "mp3", "mpeg"}
)

# 允許的 MIME 類型白名單（已去除分號後參數，小寫）
ALLOWED_MIMES: frozenset[str] = frozenset(
    {
        "audio/webm",
        "video/webm",
        "audio/mp4",
        "video/mp4",
        "audio/x-m4a",
        "audio/m4a",
        "audio/ogg",
        "application/ogg",
        "audio/wav",
        "audio/x-wav",
        "audio/wave",
        "audio/aac",
        "audio/x-aac",
        "audio/mpeg",
        "audio/mp3",
    }
)

# MIME 對應的安全預設副檔名（用於產生暫存輸入檔名）
_MIME_TO_EXT: dict[str, str] = {
    "audio/webm": "webm",
    "video/webm": "webm",
    "audio/mp4": "mp4",
    "video/mp4": "mp4",
    "audio/x-m4a": "m4a",
    "audio/m4a": "m4a",
    "audio/ogg": "ogg",
    "application/ogg": "ogg",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/aac": "aac",
    "audio/x-aac": "aac",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
}

# 串流讀取區塊大小（64 KB）
STREAM_CHUNK_SIZE = 64 * 1024

# SenseVoice 規定取樣率（16kHz）
TARGET_SAMPLE_RATE = 16000


class AsyncReadableUpload(Protocol):
    """與 FastAPI UploadFile 相容的最小非同步讀取介面，便於測試注入。"""

    filename: str | None
    content_type: str | None

    async def read(self, size: int = -1) -> bytes: ...


@dataclass(frozen=True)
class PreparedAudio:
    """轉檔完成並載入記憶體的標準 16kHz 單聲道浮點音訊。"""

    samples: np.ndarray
    sample_rate: int
    duration_sec: float
    convert_ms: int


def is_ffmpeg_available() -> bool:
    """檢查系統 PATH 是否可執行 ffmpeg。"""
    return shutil.which("ffmpeg") is not None


def normalize_mime(content_type: str | None) -> str:
    """去除 MIME 參數（例如 ';codecs=opus'）並轉為小寫。"""
    if not content_type:
        return ""
    return content_type.split(";", 1)[0].strip().lower()


def validate_audio_metadata(filename: str | None, content_type: str | None) -> str:
    """驗證上傳檔案的副檔名與 MIME 白名單，通過時回傳安全的暫存副檔名。

    規則：
    - 若提供副檔名，必須在 ALLOWED_EXTENSIONS 白名單內。
    - 若提供 MIME，去除參數後必須在 ALLOWED_MIMES 白名單內。
    - 兩者不可同時缺失。
    """
    ext = ""
    if filename:
        suffix = Path(filename).suffix.lower().lstrip(".")
        if suffix:
            if suffix not in ALLOWED_EXTENSIONS:
                raise AppError(
                    ErrorCode.UNSUPPORTED_FORMAT,
                    f"不支援副檔名「.{suffix}」，請使用瀏覽器錄音或上傳常見音訊格式。",
                )
            ext = suffix

    base_mime = normalize_mime(content_type)
    if base_mime:
        if base_mime not in ALLOWED_MIMES:
            raise AppError(
                ErrorCode.UNSUPPORTED_FORMAT,
                f"不支援此音訊格式（{base_mime}），請確認錄音設定或改用支援格式。",
            )

    if not ext and not base_mime:
        raise AppError(
            ErrorCode.UNSUPPORTED_FORMAT,
            "無法辨識音訊格式（缺少副檔名與 MIME 資訊）。",
        )

    return ext or _MIME_TO_EXT.get(base_mime, "bin")


async def convert_file_to_wav16k(
    input_path: Path,
    output_path: Path,
    timeout_sec: float = 30.0,
) -> None:
    """透過 ffmpeg 將任意支援的音檔轉為 16kHz、單聲道、16-bit PCM WAV。

    嚴格使用參數陣列呼叫，絕不經過 shell，並強制套用轉檔逾時。
    """
    if not is_ffmpeg_available():
        logger.error("系統找不到 ffmpeg 執行檔，無法轉檔")
        raise AppError(
            ErrorCode.CONVERT_FAILED,
            "伺服器尚未安裝 ffmpeg，無法進行音訊轉檔。",
        )

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        logger.error("啟動 ffmpeg 失敗：error=%s", type(exc).__name__)
        raise AppError(ErrorCode.CONVERT_FAILED) from exc

    try:
        _, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
    except TimeoutError as exc:
        logger.warning("ffmpeg 轉檔逾時：timeout_sec=%.1f", timeout_sec)
        try:
            proc.kill()
            await proc.wait()
        except ProcessLookupError:
            pass
        raise AppError(
            ErrorCode.CONVERT_FAILED,
            "音訊轉檔逾時，請縮短錄音長度後再試。",
        ) from exc

    if proc.returncode != 0 or not output_path.is_file():
        logger.warning("ffmpeg 轉檔失敗：exit_code=%s", proc.returncode)
        raise AppError(ErrorCode.CONVERT_FAILED)


def load_wav_samples(
    wav_path: Path,
    min_duration_sec: float = 0.3,
) -> tuple[np.ndarray, int, float]:
    """讀取轉檔後的 WAV 為 1D float32 陣列，並檢查是否過短或為空。"""
    try:
        samples, sample_rate = sf.read(wav_path, dtype="float32", always_2d=False)
    except Exception as exc:  # noqa: BLE001 — 任何解碼損毀皆視為轉檔失敗
        logger.warning("讀取轉檔後 WAV 失敗：error=%s", type(exc).__name__)
        raise AppError(ErrorCode.CONVERT_FAILED) from exc

    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr[:, 0]
    arr = np.ascontiguousarray(arr, dtype=np.float32)

    if sample_rate <= 0 or arr.size == 0:
        raise AppError(ErrorCode.EMPTY_AUDIO)

    duration_sec = float(arr.size) / float(sample_rate)
    if duration_sec < min_duration_sec:
        raise AppError(
            ErrorCode.EMPTY_AUDIO,
            f"錄音時間太短（{duration_sec:.2f} 秒），請至少錄製 {min_duration_sec:.1f} 秒以上。",
        )

    return arr, int(sample_rate), round(duration_sec, 3)


async def prepare_uploaded_audio(
    upload: AsyncReadableUpload,
    max_upload_bytes: int,
    ffmpeg_timeout_sec: float = 30.0,
    min_audio_duration_sec: float = 0.3,
    temp_root: Path | None = None,
) -> PreparedAudio:
    """驗證、串流落地、轉檔並載入上傳音訊，結束後無論成敗一律立即刪除暫存目錄。"""
    safe_ext = validate_audio_metadata(upload.filename, upload.content_type)
    start_ts = time.perf_counter()

    tmp_dir_obj = tempfile.TemporaryDirectory(
        prefix="tw_voice_",
        dir=str(temp_root) if temp_root is not None else None,
    )
    try:
        tmp_dir = Path(tmp_dir_obj.name)
        # 暫存檔名完全由程式產生，絕不使用使用者上傳的原始檔名
        input_path = tmp_dir / f"upload.{safe_ext}"
        output_path = tmp_dir / "converted.wav"

        # 邊讀邊計算大小，超過上限立即中止，不把整個大檔先讀進記憶體
        total_bytes = 0
        with input_path.open("wb") as out_fp:
            while True:
                chunk = await upload.read(STREAM_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_upload_bytes:
                    max_mb = max_upload_bytes // (1024 * 1024)
                    logger.warning(
                        "上傳音檔超過上限已中止：bytes=%d limit=%d",
                        total_bytes,
                        max_upload_bytes,
                    )
                    raise AppError(
                        ErrorCode.FILE_TOO_LARGE,
                        f"音檔超過大小上限（{max_mb} MB），請縮短錄音後再試。",
                    )
                out_fp.write(chunk)

        if total_bytes == 0:
            raise AppError(ErrorCode.EMPTY_AUDIO)

        await convert_file_to_wav16k(
            input_path=input_path,
            output_path=output_path,
            timeout_sec=ffmpeg_timeout_sec,
        )
        samples, sample_rate, duration_sec = load_wav_samples(
            wav_path=output_path,
            min_duration_sec=min_audio_duration_sec,
        )
        convert_ms = int((time.perf_counter() - start_ts) * 1000)

        logger.info(
            "音訊轉檔完成：upload_bytes=%d duration_sec=%.2f convert_ms=%d",
            total_bytes,
            duration_sec,
            convert_ms,
        )
        return PreparedAudio(
            samples=samples,
            sample_rate=sample_rate,
            duration_sec=duration_sec,
            convert_ms=convert_ms,
        )
    finally:
        # 規格第 3 與第 7 節：無論成功或失敗，立即刪除整個暫存目錄（原始檔＋WAV）
        tmp_dir_obj.cleanup()
