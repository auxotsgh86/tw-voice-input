"""pytest 共用測試設定、假 ASR 引擎與測試音檔產生器。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

# 確保直接執行 `pytest` 時能正確匯入專案根目錄下的 app 套件
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.asr import ASRResult  # noqa: E402
from app.config import AppConfig, load_config  # noqa: E402


class FakeASREngine:
    """供 API 測試注入的假 ASR 引擎，不需下載真實模型即可驗證完整請求流程。"""

    def __init__(
        self,
        text: str = "我想吃章鱼鸭，面线不要加零酸盐",
        language: str = "zh",
        ready: bool = True,
        model_name: str = "fake-sense-voice-int8",
    ) -> None:
        self.text = text
        self.language = language
        self._ready = ready
        self._model_name = model_name
        self.call_count = 0

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def model_name(self) -> str:
        return self._model_name

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> ASRResult:
        assert sample_rate == 16000
        assert samples.ndim == 1 and samples.size > 0
        self.call_count += 1
        return ASRResult(text=self.text, language=self.language)


@pytest.fixture()
def sample_wav_bytes(tmp_path: Path) -> bytes:
    """以 ffmpeg 即時產生 0.6 秒測試 WAV 音檔位元組。"""
    wav_path = tmp_path / "sample.wav"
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
            "sine=frequency=440:sample_rate=16000:duration=0.6",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ],
        check=True,
    )
    return wav_path.read_bytes()


@pytest.fixture()
def isolated_config(tmp_path: Path) -> AppConfig:
    """建立使用隔離暫存 user_lexicon.yaml 的測試設定，不污染專案真實詞庫。"""
    base = load_config(load_dotenv=False)
    return AppConfig(
        host=base.host,
        port=base.port,
        allowed_origins=(),
        model_dir=tmp_path / "models",
        asr_language="zh",
        asr_use_itn=True,
        asr_num_threads=1,
        asr_max_concurrency=2,
        max_upload_mb=25,
        ffmpeg_timeout_sec=15.0,
        min_audio_duration_sec=0.3,
        lexicon_path=base.lexicon_path,
        user_lexicon_path=tmp_path / "user_lexicon.yaml",
        pipeline_steps=("opencc", "lexicon", "phonetic"),
        phonetic_ignore_tone=False,
        phonetic_common_word_min_freq=10,
        phonetic_categories=("stock", "cooking", "daily", "other"),
        static_dir=base.static_dir,
        log_level="INFO",
    )
