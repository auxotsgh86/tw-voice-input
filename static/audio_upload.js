/**
 * 前端音檔上傳預檢查工具（static/audio_upload.js）
 *
 * 與後端 app/audio.py 白名單對齊，在真正上傳前先攔截過大或明顯不支援的檔案，
 * 避免無麥克風環境選錯檔案時浪費上傳時間。
 */

export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;

export const ALLOWED_AUDIO_EXTENSIONS = new Set([
  "webm",
  "mp4",
  "m4a",
  "ogg",
  "wav",
  "aac",
  "mp3",
  "mpeg",
]);

export const ALLOWED_AUDIO_MIMES = new Set([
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
]);

/** 取得小寫副檔名（不含小數點）；無副檔名時回傳空字串 */
export function extractExtension(filename) {
  if (!filename || typeof filename !== "string") return "";
  const base = filename.split(/[\\/]/).pop() || "";
  const dotIdx = base.lastIndexOf(".");
  if (dotIdx <= 0 || dotIdx === base.length - 1) return "";
  return base.slice(dotIdx + 1).toLowerCase();
}

/** 去除 MIME 分號後參數（如 ";codecs=opus"）並轉小寫 */
export function normalizeMime(mime) {
  if (!mime || typeof mime !== "string") return "";
  return mime.split(";")[0].trim().toLowerCase();
}

/**
 * 檢查使用者選擇的音檔是否符合上傳條件。
 *
 * 回傳：
 * - `{ ok: true, filename: string, mime: string }`
 * - `{ ok: false, message: string }`（給使用者看的繁體中文提示）
 */
export function validateUploadedAudioFile(file, maxBytes = MAX_UPLOAD_BYTES) {
  if (!file) {
    return { ok: false, message: "請先選擇一個音訊檔案。" };
  }

  const size = typeof file.size === "number" ? file.size : 0;
  if (size <= 0) {
    return { ok: false, message: "選擇的音檔是空的，請確認檔案內容後再試。" };
  }
  if (size > maxBytes) {
    const maxMb = Math.round(maxBytes / (1024 * 1024));
    return {
      ok: false,
      message: `音檔超過 ${maxMb} MB 上限，請縮短錄音或壓縮後再上傳。`,
    };
  }

  const filename = typeof file.name === "string" ? file.name.trim() : "";
  const ext = extractExtension(filename);
  const baseMime = normalizeMime(file.type);

  if (ext && !ALLOWED_AUDIO_EXTENSIONS.has(ext)) {
    return {
      ok: false,
      message: `不支援此檔案格式（.${ext}），請選擇 m4a、mp3、wav、webm、ogg、mp4 或 aac 音檔。`,
    };
  }

  // 部分 Windows 瀏覽器對 m4a 等檔案會給空 MIME，有合法副檔名時放行交由後端轉檔
  if (baseMime && !ALLOWED_AUDIO_MIMES.has(baseMime)) {
    return {
      ok: false,
      message: `不支援此音訊 MIME 類型（${baseMime}），請改用常見音訊格式。`,
    };
  }

  if (!ext && !baseMime) {
    return {
      ok: false,
      message: "無法辨識此檔案的音訊格式，請確認檔名包含副檔名（例如 .m4a、.mp3、.wav）。",
    };
  }

  return {
    ok: true,
    filename: filename || `upload.${ext || "webm"}`,
    mime: file.type || "",
  };
}
