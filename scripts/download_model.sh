#!/usr/bin/env bash
# ==============================================================================
# 下載並精簡 SenseVoice-Small INT8 模型（sherpa-onnx）
#
# 功能：
# 1. 下載官方發布的 tar.bz2 壓縮檔（約 1 GB，支援斷點續傳 curl -C -）。
# 2. 解壓後只保留 model.int8.onnx 與 tokens.txt，刪除 FP32 模型與壓縮檔節省空間。
# 3. 檢查兩個必要檔案是否完整存在。
#
# 用法：
#   ./scripts/download_model.sh           # 若模型已存在則略過
#   ./scripts/download_model.sh --force   # 強制重新下載並覆蓋
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL_NAME="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
ARCHIVE_NAME="${MODEL_NAME}.tar.bz2"
DOWNLOAD_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/${ARCHIVE_NAME}"

MODELS_DIR="${PROJECT_ROOT}/models"
TARGET_DIR="${MODELS_DIR}/${MODEL_NAME}"
ARCHIVE_PATH="${MODELS_DIR}/${ARCHIVE_NAME}"

FORCE=0
if [[ "${1:-}" == "--force" ]]; then
  FORCE=1
fi

# 1. 檢查必要系統工具
for tool in curl tar bzip2; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    echo "錯誤：找不到必要工具「${tool}」。" >&2
    echo "解法（Ubuntu）：請執行 sudo apt-get update && sudo apt-get install -y curl tar bzip2" >&2
    exit 1
  fi
done

mkdir -p "${MODELS_DIR}"

# 2. 檢查是否已下載完成
if [[ "${FORCE}" -eq 0 && -s "${TARGET_DIR}/model.int8.onnx" && -s "${TARGET_DIR}/tokens.txt" ]]; then
  echo "模型檔案已存在且完整，略過下載："
  ls -lh "${TARGET_DIR}/model.int8.onnx" "${TARGET_DIR}/tokens.txt"
  exit 0
fi

# 3. 下載壓縮檔（支援斷點續傳）
echo "開始下載 SenseVoice-Small 模型（約 1 GB，支援斷點續傳）..."
echo "來源：${DOWNLOAD_URL}"
if ! curl -fL -C - --retry 3 --retry-delay 3 --progress-bar -o "${ARCHIVE_PATH}" "${DOWNLOAD_URL}"; then
  echo "" >&2
  echo "錯誤：模型下載中斷或失敗。" >&2
  echo "解法 1（自動續傳）：直接重新執行 ./scripts/download_model.sh，腳本會從中斷處續傳。" >&2
  echo "解法 2（手動下載）：在其他環境下載 ${ARCHIVE_NAME} 後放到 ${ARCHIVE_PATH}，再重新執行本腳本。" >&2
  exit 1
fi

# 4. 僅解壓需要的兩個檔案（model.int8.onnx 與 tokens.txt）至暫存目錄
echo "下載完成，正在解壓縮並僅保留 model.int8.onnx 與 tokens.txt..."
TMP_EXTRACT="$(mktemp -d "${MODELS_DIR}/.extract.XXXXXX")"
cleanup() {
  rm -rf "${TMP_EXTRACT}"
}
trap cleanup EXIT

if ! tar -xjf "${ARCHIVE_PATH}" -C "${TMP_EXTRACT}" \
  "${MODEL_NAME}/model.int8.onnx" \
  "${MODEL_NAME}/tokens.txt"; then
  echo "錯誤：解壓縮失敗，壓縮檔可能不完整或已損毀。" >&2
  echo "解法：刪除損毀檔案後重新下載：rm -f '${ARCHIVE_PATH}' && ./scripts/download_model.sh" >&2
  exit 1
fi

# 5. 原子置換目標資料夾並刪除原始 1GB 壓縮檔
rm -rf "${TARGET_DIR}"
mkdir -p "${TARGET_DIR}"
mv "${TMP_EXTRACT}/${MODEL_NAME}/model.int8.onnx" "${TARGET_DIR}/model.int8.onnx"
mv "${TMP_EXTRACT}/${MODEL_NAME}/tokens.txt" "${TARGET_DIR}/tokens.txt"
rm -f "${ARCHIVE_PATH}"

# 6. 最終完整性確認
if [[ ! -s "${TARGET_DIR}/model.int8.onnx" || ! -s "${TARGET_DIR}/tokens.txt" ]]; then
  echo "錯誤：解壓後的模型檔不完整，請使用 --force 重新下載。" >&2
  exit 1
fi

echo "模型準備完成！已移除 FP32 模型與壓縮檔，目前保留："
ls -lh "${TARGET_DIR}/model.int8.onnx" "${TARGET_DIR}/tokens.txt"
