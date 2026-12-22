#!/usr/bin/env bash
# ==============================================================================
# 手動驗收腳本：使用真實 SenseVoice 模型對單一音檔執行辨識並印出完整 JSON
#
# 用法：
#   ./scripts/try_transcribe.sh <音檔路徑>
#   ./scripts/try_transcribe.sh <音檔路徑> --lang zh
#   ./scripts/try_transcribe.sh <音檔路徑> --lang auto
#
# 說明：
# - 透過 --lang 參數可輕鬆用同一段錄音對照 zh 與 auto 對中英夾雜詞（如 foodpanda、Uber Eats）
#   的辨識效果，不需要啟動背景伺服器。
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  echo "用法：$0 <音檔路徑> [--lang zh|auto]" >&2
  echo "範例：" >&2
  echo "  $0 sample.m4a --lang zh" >&2
  echo "  $0 sample.m4a --lang auto" >&2
  exit 1
}

if [[ $# -lt 1 ]]; then
  usage
fi

AUDIO_FILE=""
LANG_OVERRIDE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --lang|-l)
      if [[ $# -lt 2 ]]; then
        echo "錯誤：--lang 需要指定語言參數（例如 zh 或 auto）。" >&2
        usage
      fi
      LANG_OVERRIDE="$2"
      shift 2
      ;;
    -h|--help)
      usage
      ;;
    -*)
      echo "錯誤：未知參數 $1" >&2
      usage
      ;;
    *)
      if [[ -z "${AUDIO_FILE}" ]]; then
        AUDIO_FILE="$1"
      else
        echo "錯誤：一次僅支援傳入一個音檔路徑。" >&2
        usage
      fi
      shift
      ;;
  esac
done

if [[ -z "${AUDIO_FILE}" ]]; then
  usage
fi

if [[ ! -f "${AUDIO_FILE}" ]]; then
  echo "錯誤：找不到音檔「${AUDIO_FILE}」。" >&2
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "錯誤：系統尚未安裝 ffmpeg，請先執行 sudo apt-get install -y ffmpeg。" >&2
  exit 1
fi

# 優先使用專案 .venv，若無則退回系統 PATH 中的 python3
PYTHON_BIN="python3"
if [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
  PYTHON_BIN="${PROJECT_ROOT}/.venv/bin/python"
fi

if [[ -n "${LANG_OVERRIDE}" ]]; then
  export ASR_LANGUAGE="${LANG_OVERRIDE}"
fi

cd "${PROJECT_ROOT}"
exec "${PYTHON_BIN}" - "${AUDIO_FILE}" <<'PYEOF'
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

from app.asr import SherpaSenseVoiceEngine
from app.audio import convert_file_to_wav16k, load_wav_samples
from app.config import load_config
from app.postprocess import build_pipeline


async def main() -> None:
    audio_path = Path(sys.argv[1]).resolve()
    config = load_config()

    if not config.model_file.is_file() or not config.tokens_file.is_file():
        print(
            json.dumps(
                {
                    "error": {
                        "code": "MODEL_NOT_READY",
                        "message": "找不到 SenseVoice 模型檔，請先執行 ./scripts/download_model.sh",
                    }
                },
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        sys.exit(1)

    total_start = time.perf_counter()

    # 1. ffmpeg 轉為 16kHz 單聲道 16-bit PCM WAV（完成後自動刪除暫存目錄）
    convert_start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="tw_voice_try_") as tmp_dir:
        wav_path = Path(tmp_dir) / "converted.wav"
        await convert_file_to_wav16k(
            input_path=audio_path,
            output_path=wav_path,
            timeout_sec=config.ffmpeg_timeout_sec,
        )
        samples, sample_rate, duration_sec = load_wav_samples(
            wav_path=wav_path,
            min_duration_sec=config.min_audio_duration_sec,
        )
    convert_ms = int((time.perf_counter() - convert_start) * 1000)

    # 2. 載入真實 SenseVoice INT8 模型並執行推論
    engine = SherpaSenseVoiceEngine(
        model_path=config.model_file,
        tokens_path=config.tokens_file,
        model_name=config.model_label,
        language=config.asr_language,
        use_itn=config.asr_use_itn,
        num_threads=config.asr_num_threads,
    )
    if not engine.load():
        sys.exit(1)

    inf_start = time.perf_counter()
    asr_result = engine.transcribe(samples, sample_rate)
    inference_ms = int((time.perf_counter() - inf_start) * 1000)

    # 3. 執行後處理管線
    pp_start = time.perf_counter()
    pipeline, _ = build_pipeline(config)
    pp_result = pipeline.run(asr_result.text)
    postprocess_ms = int((time.perf_counter() - pp_start) * 1000)
    total_ms = int((time.perf_counter() - total_start) * 1000)

    output = {
        "raw_text": pp_result.raw_text,
        "traditional_text": pp_result.traditional_text,
        "corrected_text": pp_result.corrected_text,
        "corrections": [c.to_dict() for c in pp_result.corrections],
        "language": asr_result.language,
        "requested_language": config.asr_language,
        "audio_duration_sec": duration_sec,
        "timing_ms": {
            "convert": convert_ms,
            "inference": inference_ms,
            "postprocess": postprocess_ms,
            "total": total_ms,
        },
        "warnings": pp_result.warnings,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


asyncio.run(main())
PYEOF
