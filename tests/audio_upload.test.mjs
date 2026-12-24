/**
 * 前端音檔上傳預檢查單元測試（tests/audio_upload.test.mjs）
 *
 * 執行指令：node --test tests/audio_upload.test.mjs
 */

import assert from "node:assert/strict";
import test from "node:test";

import { MAX_UPLOAD_BYTES, validateUploadedAudioFile } from "../static/audio_upload.js";

test("接受常見音訊格式（包含帶參數 MIME 與 Windows 常見空 MIME）", () => {
  const m4aWin = validateUploadedAudioFile({ name: "測試錄音.m4a", type: "", size: 12000 });
  assert.equal(m4aWin.ok, true);
  assert.equal(m4aWin.filename, "測試錄音.m4a");

  const webmOpus = validateUploadedAudioFile({
    name: "voice.webm",
    type: "audio/webm;codecs=opus",
    size: 4096,
  });
  assert.equal(webmOpus.ok, true);

  const mp3 = validateUploadedAudioFile({ name: "clip.MP3", type: "audio/mpeg", size: 8192 });
  assert.equal(mp3.ok, true);
});

test("拒絕空檔與超過 25 MB 的檔案", () => {
  const emptyRes = validateUploadedAudioFile({ name: "empty.wav", type: "audio/wav", size: 0 });
  assert.equal(emptyRes.ok, false);
  assert.match(emptyRes.message, /空的/);

  const bigRes = validateUploadedAudioFile({
    name: "long.wav",
    type: "audio/wav",
    size: MAX_UPLOAD_BYTES + 1,
  });
  assert.equal(bigRes.ok, false);
  assert.match(bigRes.message, /25 MB/);
});

test("拒絕不在白名單的副檔名、MIME 或無法辨識格式", () => {
  const badExt = validateUploadedAudioFile({ name: "note.txt", type: "text/plain", size: 100 });
  assert.equal(badExt.ok, false);
  assert.match(badExt.message, /\.txt/);

  const badMime = validateUploadedAudioFile({ name: "audio", type: "application/pdf", size: 100 });
  assert.equal(badMime.ok, false);
  assert.match(badMime.message, /MIME/);

  const unknown = validateUploadedAudioFile({ name: "noext", type: "", size: 100 });
  assert.equal(unknown.ok, false);
  assert.match(unknown.message, /無法辨識/);
});
