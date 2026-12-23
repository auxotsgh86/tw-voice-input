"""音訊驗證、ffmpeg 轉檔與暫存目錄清理單元測試（tests/test_audio.py）。"""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

import pytest
import soundfile as sf

from app.audio import (
    TARGET_SAMPLE_RATE,
    convert_file_to_wav16k,
    prepare_uploaded_audio,
    validate_audio_metadata,
)
from app.errors import AppError, ErrorCode


class _FakeUploadFile:
    """模擬 FastAPI UploadFile 的串流讀取測試替身。"""

    def __init__(self, data: bytes, filename: str | None, content_type: str | None) -> None:
        self._data = data
        self._offset = 0
        self.filename = filename
        self.content_type = content_type

    async def read(self, size: int = -1) -> bytes:
        if self._offset >= len(self._data):
            return b""
        if size < 0:
            chunk = self._data[self._offset :]
            self._offset = len(self._data)
            return chunk
        chunk = self._data[self._offset : self._offset + size]
        self._offset += len(chunk)
        return chunk


def _generate_test_audio(path: Path, codec_args: list[str], duration: float = 0.6) -> Path:
    """使用 ffmpeg 即時產生指定格式的測試音檔（44.1kHz 立體聲，驗證會被轉成 16kHz 單聲道）。"""
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=44100:duration={duration}",
            "-ac",
            "2",
            *codec_args,
            str(path),
        ],
        check=True,
    )
    return path


@pytest.mark.parametrize(
    ("filename", "mime", "codec_args"),
    [
        ("rec.webm", "audio/webm;codecs=opus", ["-c:a", "libopus"]),
        ("rec.mp4", "audio/mp4", ["-c:a", "aac"]),
        ("rec.ogg", "audio/ogg;codecs=opus", ["-c:a", "libopus"]),
    ],
)
def test_convert_formats_to_16k_mono_pcm16_and_cleanup_temp(
    tmp_path: Path,
    filename: str,
    mime: str,
    codec_args: list[str],
) -> None:
    """驗證 webm/opus、mp4/aac、ogg 均可轉成 16kHz/mono/s16 WAV，且完成後暫存目錄已刪除。"""
    src_file = _generate_test_audio(tmp_path / filename, codec_args, duration=0.6)
    out_wav = tmp_path / f"{filename}.wav"

    # 直接檢查轉出的 WAV 編碼格式確實為 PCM_16、16kHz、單聲道
    asyncio.run(convert_file_to_wav16k(src_file, out_wav, timeout_sec=15.0))
    info = sf.info(out_wav)
    assert info.samplerate == TARGET_SAMPLE_RATE
    assert info.channels == 1
    assert info.subtype == "PCM_16"

    # 測試完整上傳流程並驗證暫存目錄在成功後立刻刪除
    temp_root = tmp_path / "scratch"
    temp_root.mkdir()
    upload = _FakeUploadFile(src_file.read_bytes(), filename=filename, content_type=mime)

    prepared = asyncio.run(
        prepare_uploaded_audio(
            upload=upload,
            max_upload_bytes=25 * 1024 * 1024,
            ffmpeg_timeout_sec=15.0,
            min_audio_duration_sec=0.3,
            temp_root=temp_root,
        )
    )
    assert prepared.sample_rate == TARGET_SAMPLE_RATE
    assert prepared.samples.ndim == 1
    assert prepared.duration_sec >= 0.4
    assert list(temp_root.iterdir()) == []


def test_format_and_size_validation() -> None:
    """驗證副檔名、MIME 白名單（含帶參數寫法）與檔案大小上限檢查。"""
    assert validate_audio_metadata("voice.webm", "audio/webm;codecs=opus") == "webm"
    assert validate_audio_metadata("voice.m4a", "audio/mp4") == "m4a"
    assert validate_audio_metadata(None, "audio/ogg; codecs=opus") == "ogg"

    # 不允許的副檔名
    with pytest.raises(AppError) as exc1:
        validate_audio_metadata("evil.exe", "audio/webm")
    assert exc1.value.code == ErrorCode.UNSUPPORTED_FORMAT
    assert exc1.value.status_code == 415

    # 不允許的 MIME
    with pytest.raises(AppError) as exc2:
        validate_audio_metadata("voice.webm", "text/plain")
    assert exc2.value.code == ErrorCode.UNSUPPORTED_FORMAT
    assert exc2.value.status_code == 415


def test_size_limit_aborts_and_cleans_up_temp(tmp_path: Path) -> None:
    """驗證超過大小上限立即回傳 FILE_TOO_LARGE (413) 且不殘留暫存目錄。"""
    temp_root = tmp_path / "scratch"
    temp_root.mkdir()

    # 上限設為 1024 bytes，送入 4096 bytes 應立即中止
    upload = _FakeUploadFile(b"0" * 4096, filename="big.webm", content_type="audio/webm")
    with pytest.raises(AppError) as exc_info:
        asyncio.run(
            prepare_uploaded_audio(
                upload=upload,
                max_upload_bytes=1024,
                temp_root=temp_root,
            )
        )
    assert exc_info.value.code == ErrorCode.FILE_TOO_LARGE
    assert exc_info.value.status_code == 413
    assert list(temp_root.iterdir()) == []


def test_corrupted_audio_fails_and_cleans_up_temp(tmp_path: Path) -> None:
    """驗證損毀音檔轉檔失敗回傳 CONVERT_FAILED (422) 且暫存目錄仍被徹底刪除。"""
    temp_root = tmp_path / "scratch"
    temp_root.mkdir()

    upload = _FakeUploadFile(
        b"not-a-valid-audio-stream-content",
        filename="broken.webm",
        content_type="audio/webm",
    )
    with pytest.raises(AppError) as exc_info:
        asyncio.run(
            prepare_uploaded_audio(
                upload=upload,
                max_upload_bytes=1024 * 1024,
                ffmpeg_timeout_sec=10.0,
                temp_root=temp_root,
            )
        )
    assert exc_info.value.code == ErrorCode.CONVERT_FAILED
    assert exc_info.value.status_code == 422
    assert list(temp_root.iterdir()) == []


def test_too_short_audio_returns_empty_audio(tmp_path: Path) -> None:
    """驗證過短音訊（< 0.3 秒）回傳 EMPTY_AUDIO (422) 且刪除暫存目錄。"""
    temp_root = tmp_path / "scratch"
    temp_root.mkdir()
    short_wav = _generate_test_audio(tmp_path / "short.wav", ["-c:a", "pcm_s16le"], duration=0.1)

    upload = _FakeUploadFile(short_wav.read_bytes(), filename="short.wav", content_type="audio/wav")
    with pytest.raises(AppError) as exc_info:
        asyncio.run(
            prepare_uploaded_audio(
                upload=upload,
                max_upload_bytes=1024 * 1024,
                min_audio_duration_sec=0.3,
                temp_root=temp_root,
            )
        )
    assert exc_info.value.code == ErrorCode.EMPTY_AUDIO
    assert exc_info.value.status_code == 422
    assert list(temp_root.iterdir()) == []
