"""應用程式設定管理模組。

負責從環境變數（以及專案根目錄選用的 .env 檔案）讀取並驗證所有系統設定。
設計原則：
1. 網路預設僅綁定 127.0.0.1，且不開放任何 CORS 跨來源存取。
2. 所有路徑均解析為絕對路徑，確保詞庫寫入路徑固定不受請求參數影響。
3. 針對不合法設定在啟動階段即早失敗並回報明確的繁體中文說明。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# 支援的 SenseVoice 語言參數值
VALID_ASR_LANGUAGES: frozenset[str] = frozenset({"zh", "auto", "en", "ja", "ko", "yue", ""})

# 合法的日誌層級名稱
VALID_LOG_LEVELS: frozenset[str] = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})

# 專案根目錄（app/config.py 的上一層再上一層）
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


def _load_dotenv_if_present(dotenv_path: Path) -> None:
    """若專案根目錄存在 .env 檔案，將尚未設定的環境變數載入至 os.environ。

    使用內建實作以免額外增加第三方依賴；已存在於行程環境的變數優先，不會被覆蓋。
    """
    if not dotenv_path.is_file():
        return

    try:
        content = dotenv_path.read_text(encoding="utf-8")
    except OSError:
        return

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        # 移除成對單引號或雙引號
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def _parse_bool(raw: str, env_name: str) -> bool:
    """解析布林環境變數值，若無法辨識則拋出中文 ValueError。"""
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"環境變數 {env_name} 的布林值格式不正確：{raw!r}（請使用 true 或 false）")


def _parse_positive_int(raw: str, env_name: str, minimum: int = 1) -> int:
    """解析整數環境變數並檢查下限。"""
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"環境變數 {env_name} 必須為整數，目前為：{raw!r}") from exc
    if value < minimum:
        raise ValueError(f"環境變數 {env_name} 不可小於 {minimum}，目前為：{value}")
    return value


def _parse_non_negative_float(raw: str, env_name: str, minimum: float = 0.0) -> float:
    """解析浮點數環境變數並檢查下限。"""
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"環境變數 {env_name} 必須為數字，目前為：{raw!r}") from exc
    if value < minimum:
        raise ValueError(f"環境變數 {env_name} 不可小於 {minimum}，目前為：{value}")
    return value


def _parse_csv(raw: str) -> tuple[str, ...]:
    """將逗號分隔字串切分為去除空白後的非空元組。"""
    if not raw.strip():
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _resolve_path(raw: str, base_dir: Path) -> Path:
    """將相對路徑解析為相對於專案根目錄的絕對路徑。"""
    path = Path(raw.strip())
    if path.is_absolute():
        return path.resolve()
    return (base_dir / path).resolve()


def _parse_step_timeouts_ms(raw: str) -> dict[str, int]:
    """解析 PIPELINE_STEP_TIMEOUTS_MS（格式如 'context:1500,chiakey:800'）。"""
    result: dict[str, int] = {}
    if not raw.strip():
        return result
    for entry in raw.split(","):
        item = entry.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(
                f"環境變數 PIPELINE_STEP_TIMEOUTS_MS 格式不正確：{item!r}（應為「步驟名:毫秒數」）"
            )
        step_name, ms_str = item.split(":", 1)
        step_name = step_name.strip()
        if not step_name:
            raise ValueError("環境變數 PIPELINE_STEP_TIMEOUTS_MS 包含空的步驟名稱")
        ms_val = _parse_positive_int(
            ms_str, f"PIPELINE_STEP_TIMEOUTS_MS({step_name})", minimum=1
        )
        result[step_name] = ms_val
    return result


@dataclass(frozen=True)
class AppConfig:
    """應用程式執行期不可變設定物件。"""

    # 網路與來源設定
    host: str
    port: int
    allowed_origins: tuple[str, ...]

    # 模型與推論設定
    model_dir: Path
    asr_language: str
    asr_use_itn: bool
    asr_num_threads: int
    asr_max_concurrency: int

    # 音訊限制與轉檔設定
    max_upload_mb: int
    ffmpeg_timeout_sec: float
    min_audio_duration_sec: float

    # 詞庫與後處理管線設定
    lexicon_path: Path
    user_lexicon_path: Path
    pipeline_steps: tuple[str, ...]
    phonetic_ignore_tone: bool
    phonetic_common_word_min_freq: int
    phonetic_categories: tuple[str, ...]

    # 靜態檔路徑與日誌層級
    static_dir: Path
    log_level: str

    # 後處理步驟逾時（毫秒）與背景執行併發上限（具預設值以保持既有建構相容）
    pipeline_step_timeouts_ms: tuple[tuple[str, int], ...] = ()
    pipeline_max_timeout_concurrency: int = 2

    @property
    def step_timeouts_map(self) -> dict[str, int]:
        """以字典形式回傳各步驟逾時設定（毫秒）。"""
        return dict(self.pipeline_step_timeouts_ms)

    @property
    def max_upload_bytes(self) -> int:
        """回傳單次上傳檔案大小上限（位元組）。"""
        return self.max_upload_mb * 1024 * 1024

    @property
    def model_file(self) -> Path:
        """回傳 SenseVoice INT8 ONNX 模型檔案完整路徑。"""
        return self.model_dir / "model.int8.onnx"

    @property
    def tokens_file(self) -> Path:
        """回傳 SenseVoice 詞表 tokens.txt 完整路徑。"""
        return self.model_dir / "tokens.txt"

    @property
    def model_label(self) -> str:
        """回傳供 /health 顯示的模型識別名稱。"""
        dir_name = self.model_dir.name
        if "2024-07-17" in dir_name:
            return "sense-voice-int8-2024-07-17"
        return dir_name or "sense-voice-int8"


def load_config(base_dir: Path | None = None, load_dotenv: bool = True) -> AppConfig:
    """從環境變數讀取並驗證應用程式設定。

    參數：
        base_dir: 用於解析相對路徑的基準目錄，預設為專案根目錄。
        load_dotenv: 是否自動載入專案根目錄的 .env 檔案（單元測試可設為 False）。
    """
    root = (base_dir or PROJECT_ROOT).resolve()
    if load_dotenv:
        _load_dotenv_if_present(root / ".env")

    host = os.environ.get("HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = _parse_positive_int(os.environ.get("PORT", "8000"), "PORT", minimum=1)
    if port > 65535:
        raise ValueError(f"環境變數 PORT 不可大於 65535，目前為：{port}")

    # CORS 白名單：嚴格禁止萬用字元 *
    allowed_origins = _parse_csv(os.environ.get("ALLOWED_ORIGINS", ""))
    for origin in allowed_origins:
        if origin == "*" or "*" in origin:
            raise ValueError("基於安全限制，ALLOWED_ORIGINS 禁止使用萬用字元 '*'")

    model_dir = _resolve_path(
        os.environ.get(
            "MODEL_DIR",
            "models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        ),
        root,
    )

    asr_language = os.environ.get("ASR_LANGUAGE", "zh").strip().lower()
    if asr_language not in VALID_ASR_LANGUAGES:
        allowed_str = ", ".join(sorted(lang for lang in VALID_ASR_LANGUAGES if lang))
        raise ValueError(
            f"環境變數 ASR_LANGUAGE 不支援 {asr_language!r}，可用值：{allowed_str}"
        )

    asr_use_itn = _parse_bool(os.environ.get("ASR_USE_ITN", "true"), "ASR_USE_ITN")

    # 4 核心機器預設：2 執行緒 × 2 Semaphore 併發 = 4 核心，避免執行緒競爭並保留系統餘裕
    asr_num_threads = _parse_positive_int(
        os.environ.get("ASR_NUM_THREADS", "2"), "ASR_NUM_THREADS", minimum=1
    )
    asr_max_concurrency = _parse_positive_int(
        os.environ.get("ASR_MAX_CONCURRENCY", "2"), "ASR_MAX_CONCURRENCY", minimum=1
    )

    max_upload_mb = _parse_positive_int(
        os.environ.get("MAX_UPLOAD_MB", "25"), "MAX_UPLOAD_MB", minimum=1
    )
    ffmpeg_timeout_sec = _parse_non_negative_float(
        os.environ.get("FFMPEG_TIMEOUT_SEC", "30"), "FFMPEG_TIMEOUT_SEC", minimum=1.0
    )
    min_audio_duration_sec = _parse_non_negative_float(
        os.environ.get("MIN_AUDIO_DURATION_SEC", "0.3"),
        "MIN_AUDIO_DURATION_SEC",
        minimum=0.0,
    )

    lexicon_path = _resolve_path(
        os.environ.get("LEXICON_PATH", "lexicon/lexicon.yaml"), root
    )
    user_lexicon_path = _resolve_path(
        os.environ.get("USER_LEXICON_PATH", "lexicon/user_lexicon.yaml"), root
    )

    pipeline_steps = _parse_csv(
        os.environ.get("PIPELINE_STEPS", "opencc,lexicon,phonetic")
    )
    if not pipeline_steps:
        pipeline_steps = ("opencc", "lexicon", "phonetic")

    step_timeouts_dict = _parse_step_timeouts_ms(
        os.environ.get("PIPELINE_STEP_TIMEOUTS_MS", "")
    )
    pipeline_max_timeout_concurrency = _parse_positive_int(
        os.environ.get("PIPELINE_MAX_TIMEOUT_CONCURRENCY", "2"),
        "PIPELINE_MAX_TIMEOUT_CONCURRENCY",
        minimum=1,
    )

    phonetic_ignore_tone = _parse_bool(
        os.environ.get("PHONETIC_IGNORE_TONE", "false"), "PHONETIC_IGNORE_TONE"
    )
    phonetic_common_word_min_freq = _parse_positive_int(
        os.environ.get("PHONETIC_COMMON_WORD_MIN_FREQ", "10"),
        "PHONETIC_COMMON_WORD_MIN_FREQ",
        minimum=0,
    )
    phonetic_categories = _parse_csv(
        os.environ.get("PHONETIC_CATEGORIES", "stock,cooking,daily,other")
    )

    static_dir = _resolve_path(os.environ.get("STATIC_DIR", "static"), root)

    log_level = os.environ.get("LOG_LEVEL", "INFO").strip().upper()
    if log_level not in VALID_LOG_LEVELS:
        raise ValueError(
            f"環境變數 LOG_LEVEL 不支援 {log_level!r}，可用值：DEBUG、INFO、WARNING、ERROR"
        )

    return AppConfig(
        host=host,
        port=port,
        allowed_origins=allowed_origins,
        model_dir=model_dir,
        asr_language=asr_language,
        asr_use_itn=asr_use_itn,
        asr_num_threads=asr_num_threads,
        asr_max_concurrency=asr_max_concurrency,
        max_upload_mb=max_upload_mb,
        ffmpeg_timeout_sec=ffmpeg_timeout_sec,
        min_audio_duration_sec=min_audio_duration_sec,
        lexicon_path=lexicon_path,
        user_lexicon_path=user_lexicon_path,
        pipeline_steps=pipeline_steps,
        phonetic_ignore_tone=phonetic_ignore_tone,
        phonetic_common_word_min_freq=phonetic_common_word_min_freq,
        phonetic_categories=phonetic_categories,
        static_dir=static_dir,
        log_level=log_level,
        pipeline_step_timeouts_ms=tuple(step_timeouts_dict.items()),
        pipeline_max_timeout_concurrency=pipeline_max_timeout_concurrency,
    )
