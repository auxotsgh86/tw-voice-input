#!/usr/bin/env bash
# ==============================================================================
# 一鍵啟動腳本（run.sh）
#
# 功能：
# 1. 載入專案根目錄的 .env（若存在）。
# 2. 檢查 ffmpeg、Python 虛擬環境（.venv）與 SenseVoice 模型檔。
# 3. 預設只綁定 127.0.0.1:8000，並固定使用 --workers 1 啟動 uvicorn。
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# 若存在 .env，讀取設定（不覆蓋外部已顯式傳入的環境變數）
if [[ -f "${SCRIPT_DIR}/.env" ]]; then
  while IFS='=' read -r key val; do
    [[ -z "${key}" || "${key}" =~ ^[[:space:]]*# ]] && continue
    key="$(echo "${key}" | xargs)"
    val="$(echo "${val}" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' -e 's/^"//' -e 's/"$//' -e "s/^'//" -e "s/'$//")"
    if [[ -n "${key}" && -z "${!key+x}" ]]; then
      export "${key}=${val}"
    fi
  done < "${SCRIPT_DIR}/.env"
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MODEL_DIR="${MODEL_DIR:-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17}"

# 1. 檢查 ffmpeg
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "錯誤：找不到 ffmpeg，無法進行手機音訊轉檔。" >&2
  echo "解法（Ubuntu）：請執行 sudo apt-get update && sudo apt-get install -y ffmpeg" >&2
  exit 1
fi

# 2. 檢查虛擬環境與 uvicorn
UVICORN_BIN=""
if [[ -x "${SCRIPT_DIR}/.venv/bin/uvicorn" ]]; then
  UVICORN_BIN="${SCRIPT_DIR}/.venv/bin/uvicorn"
elif command -v uvicorn >/dev/null 2>&1; then
  UVICORN_BIN="$(command -v uvicorn)"
  echo "提示：未偵測到專案 .venv，改用環境中的 uvicorn（${UVICORN_BIN}）。"
else
  echo "錯誤：找不到 uvicorn，請先建立虛擬環境並安裝依賴：" >&2
  echo "  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

# 3. 檢查模型檔（缺少時仍允許啟動服務，讓 /health 回報 degraded 供排查）
if [[ ! -s "${MODEL_DIR}/model.int8.onnx" || ! -s "${MODEL_DIR}/tokens.txt" ]]; then
  echo "警告：找不到 SenseVoice 模型檔（${MODEL_DIR}），服務將以 degraded 狀態啟動。" >&2
  echo "請執行 ./scripts/download_model.sh 下載模型後重新啟動服務。" >&2
fi

# 4. 安全提醒：預設只綁定 127.0.0.1
if [[ "${HOST}" != "127.0.0.1" && "${HOST}" != "localhost" ]]; then
  echo "安全警告：HOST 目前設為 ${HOST}（非 127.0.0.1）。本服務詞庫寫入 API 無登入驗證，請勿對網際網路公開！" >&2
fi

echo "正在啟動中文語音辨識前置工具：http://${HOST}:${PORT}（單一 worker）"

# 嚴格固定 --workers 1 的原因：
# 本服務支援「確認畫面加入詞庫後立即熱重載 Pipeline」，詞庫與索引存在行程記憶體中。
# 若啟動多個 worker，各 worker 記憶體中的詞庫會不同步，導致部分請求仍套用舊詞庫。
exec "${UVICORN_BIN}" app.main:app \
  --host "${HOST}" \
  --port "${PORT}" \
  --workers 1
