/**
 * 中文語音輸入前置工具主程式（static/app.js）
 *
 * 負責：
 * 1. HTTPS 安全環境檢查、Service Worker 註冊與 /health 狀態檢查。
 * 2. MediaRecorder 單鍵開始／停止錄音（上限 60 秒自動停止並送出辨識）。
 * 3. 辨識結果確認區：大字編輯、醒目標示已修正詞（點擊還原原文）、詳細資訊折疊。
 * 4. 「先複製到剪貼簿，再開啟目標網址」的保底送出機制，且不阻擋送出直接背景學習詞庫。
 * 5. 最近 20 筆本機歷史紀錄與完整繁體中文錯誤處理（絕不白畫面）。
 */

import { validateUploadedAudioFile } from "./audio_upload.js";
import { copyWithExecCommand } from "./clipboard.js";
import { initLearnController } from "./learn.js";
import {
  fetchAgents,
  getEffectiveSettings,
  getMicPermissionGuide,
  getPreferredMimeOrder,
  initSettingsController,
} from "./settings.js";

const HISTORY_STORAGE_KEY = "tw_voice_history_v1";
const MAX_HISTORY_ITEMS = 20;
const MAX_RECORD_SECONDS = 60;
const UPLOAD_TIMEOUT_MS = 60000;

/** 依錄音 MIME 決定安全副檔名 */
function mimeToExt(mime) {
  const lower = (mime || "").toLowerCase();
  if (lower.includes("mp4") || lower.includes("m4a")) return "mp4";
  if (lower.includes("ogg")) return "ogg";
  if (lower.includes("wav")) return "wav";
  return "webm";
}

function formatTimer(sec) {
  const m = String(Math.floor(sec / 60)).padStart(2, "0");
  const s = String(sec % 60).padStart(2, "0");
  return `${m}:${s} / 01:00`;
}

/** 應用程式主入口 */
async function bootstrap() {
  // DOM 參考
  const healthBadge = document.getElementById("health-badge");
  const insecureBanner = document.getElementById("insecure-banner");
  const statusBanner = document.getElementById("status-banner");
  const statusMessage = document.getElementById("status-message");
  const statusGuide = document.getElementById("status-guide");
  const statusActions = document.getElementById("status-actions");
  const btnRetryUpload = document.getElementById("btn-retry-upload");

  const recordStateLabel = document.getElementById("record-state-label");
  const recordTimer = document.getElementById("record-timer");
  const btnRecord = document.getElementById("btn-record");
  const btnRecordText = document.getElementById("btn-record-text");
  const audioFileInput = document.getElementById("audio-file-input");
  const btnUploadAudio = document.getElementById("btn-upload-audio");

  const resultSection = document.getElementById("result-section");
  const resultMeta = document.getElementById("result-meta");
  const highlightBox = document.getElementById("highlight-box");
  const highlightPreview = document.getElementById("highlight-preview");
  const resultText = document.getElementById("result-text");
  const btnSendAgent = document.getElementById("btn-send-agent");
  const tempAgentSelect = document.getElementById("temp-agent-select");
  const btnCopy = document.getElementById("btn-copy");
  const btnRerecord = document.getElementById("btn-rerecord");

  const detailRaw = document.getElementById("detail-raw");
  const detailTrad = document.getElementById("detail-trad");
  const detailCorrections = document.getElementById("detail-corrections");
  const detailWarningsRow = document.getElementById("detail-warnings-row");
  const detailWarnings = document.getElementById("detail-warnings");
  const detailTiming = document.getElementById("detail-timing");

  const historyEmpty = document.getElementById("history-empty");
  const historyList = document.getElementById("history-list");
  const btnClearHistory = document.getElementById("btn-clear-history");
  const toastEl = document.getElementById("toast");

  // 應用程式狀態
  let settings = getEffectiveSettings();
  const agents = await fetchAgents();
  let mediaRecorder = null;
  let mediaStream = null;
  let recordedChunks = [];
  let isRecording = false;
  let isUploading = false;
  let timerIntervalId = null;
  let elapsedSeconds = 0;

  // 保留最近一次錄音，網路失敗或逾時時可直接重送不必重錄
  let lastAudioPayload = null;

  // 目前辨識結果狀態（供高亮還原與詞庫學習比對使用）
  let currentResult = null;
  let revertedIndexSet = new Set();

  let toastTimerId = null;
  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.remove("hidden");
    if (toastTimerId) clearTimeout(toastTimerId);
    toastTimerId = setTimeout(() => {
      toastEl.classList.add("hidden");
    }, 2600);
  }

  function showStatus(message, { level = "info", guide = "", allowRetry = false } = {}) {
    statusBanner.className = `alert-banner alert-${level}`;
    statusMessage.textContent = message;
    if (guide) {
      statusGuide.textContent = guide;
      statusGuide.classList.remove("hidden");
    } else {
      statusGuide.classList.add("hidden");
    }
    statusActions.classList.toggle("hidden", !allowRetry);
    statusBanner.classList.remove("hidden");
  }

  function clearStatus() {
    statusBanner.classList.add("hidden");
    statusActions.classList.add("hidden");
    statusGuide.classList.add("hidden");
  }

  // 1. 檢查是否為安全環境（HTTPS 或 localhost）
  if (!window.isSecureContext) {
    insecureBanner.classList.remove("hidden");
  }

  // 2. 註冊 Service Worker（僅快取靜態資源）
  if ("serviceWorker" in navigator && window.isSecureContext) {
    navigator.serviceWorker.register("/sw.js").catch(() => {
      // SW 註冊失敗不影響主功能
    });
  }

  // 3. 檢查後端健康狀態
  async function checkHealth() {
    try {
      const resp = await fetch("/health", { cache: "no-store" });
      if (!resp.ok) throw new Error("HTTP error");
      const data = await resp.json();
      if (data.status === "ok") {
        healthBadge.textContent = "服務正常";
        healthBadge.className = "health-badge health-ok";
      } else {
        healthBadge.textContent = data.model_loaded ? "ffmpeg 異常" : "模型未就緒";
        healthBadge.className = "health-badge health-degraded";
      }
    } catch {
      healthBadge.textContent = "無法連線";
      healthBadge.className = "health-badge health-error";
    }
  }
  checkHealth();

  // 4. 初始化 agent 下拉與送出按鈕文字
  function populateTempAgentSelect() {
    tempAgentSelect.innerHTML = "";
    for (const agent of agents) {
      const opt = document.createElement("option");
      opt.value = agent.id;
      opt.textContent = agent.name;
      tempAgentSelect.appendChild(opt);
    }
    const valid = agents.some((a) => a.id === settings.defaultAgentId);
    tempAgentSelect.value = valid ? settings.defaultAgentId : agents[0].id;
    updateSendButtonLabel();
  }

  function getSelectedAgent() {
    return agents.find((a) => a.id === tempAgentSelect.value) || agents[0];
  }

  function updateSendButtonLabel() {
    const agent = getSelectedAgent();
    if (!agent || agent.id === "copy") {
      btnSendAgent.textContent = "複製到剪貼簿";
    } else {
      btnSendAgent.textContent = `送到 ${agent.name}`;
    }
  }

  tempAgentSelect.addEventListener("change", updateSendButtonLabel);
  populateTempAgentSelect();

  // 5. 初始化設定與詞庫學習控制器
  let settingsCtrl = null;
  const learnCtrl = initLearnController({
    showToast,
    onEntrySaved: () => {
      settingsCtrl?.refreshUserEntries();
    },
  });

  settingsCtrl = initSettingsController({
    agents,
    showToast,
    onSettingsChanged: (nextSettings) => {
      settings = nextSettings;
      populateTempAgentSelect();
    },
  });

  // 6. 剪貼簿複製（失敗時自動全選文字提示手動複製）
  function showManualCopyWarning(fallbackInputEl) {
    const message = fallbackInputEl
      ? "無法自動寫入剪貼簿，已為您全選文字，請長按或按下 Ctrl+C 手動複製。"
      : "無法自動寫入剪貼簿，請長按該筆紀錄的文字手動複製。";
    showStatus(message, { level: "warning" });
  }

  async function copyToClipboard(text, fallbackInputEl = null) {
    if (navigator.clipboard && window.isSecureContext) {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch {
        // 交由下方降級方案處理
      }
    }

    if (copyWithExecCommand(text, fallbackInputEl)) {
      return true;
    }

    showManualCopyWarning(fallbackInputEl);
    return false;
  }

  // 7. 歷史紀錄管理（localStorage 最近 20 筆）
  function loadHistory() {
    try {
      const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function saveHistoryItem(text) {
    const clean = text.trim();
    if (!clean) return;
    const list = loadHistory().filter((item) => item.text !== clean);
    list.unshift({
      text: clean,
      time: new Date().toLocaleTimeString("zh-TW", {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      }),
    });
    localStorage.setItem(
      HISTORY_STORAGE_KEY,
      JSON.stringify(list.slice(0, MAX_HISTORY_ITEMS))
    );
    renderHistory();
  }

  function renderHistory() {
    const list = loadHistory();
    historyList.innerHTML = "";
    historyEmpty.classList.toggle("hidden", list.length > 0);
    btnClearHistory.classList.toggle("hidden", list.length === 0);

    for (const item of list) {
      const li = document.createElement("li");
      li.className = "history-item";

      const p = document.createElement("p");
      p.className = "history-text";
      p.textContent = item.text;

      const footer = document.createElement("div");
      footer.className = "history-footer";

      const timeEl = document.createElement("span");
      timeEl.className = "history-time";
      timeEl.textContent = item.time || "";

      const actions = document.createElement("div");
      actions.className = "history-actions";

      const btnHistCopy = document.createElement("button");
      btnHistCopy.type = "button";
      btnHistCopy.className = "btn btn-outline btn-sm";
      btnHistCopy.textContent = "複製";
      btnHistCopy.addEventListener("click", async () => {
        const ok = await copyToClipboard(item.text);
        if (ok) showToast("已複製到剪貼簿");
      });

      const btnHistSend = document.createElement("button");
      btnHistSend.type = "button";
      btnHistSend.className = "btn btn-secondary btn-sm";
      btnHistSend.textContent = "重新送出";
      btnHistSend.addEventListener("click", () => {
        sendTextToAgent(item.text, getSelectedAgent(), { skipLearn: true });
      });

      actions.append(btnHistCopy, btnHistSend);
      footer.append(timeEl, actions);
      li.append(p, footer);
      historyList.appendChild(li);
    }
  }

  btnClearHistory.addEventListener("click", () => {
    localStorage.removeItem(HISTORY_STORAGE_KEY);
    renderHistory();
    showToast("已清除全部歷史紀錄");
  });

  renderHistory();

  // 8. 確認畫面：高亮修正詞與點擊還原原文
  function renderHighlightPreview() {
    if (!currentResult || !currentResult.corrections || currentResult.corrections.length === 0) {
      highlightBox.classList.add("hidden");
      highlightPreview.innerHTML = "";
      return;
    }

    const baseText = currentResult.corrected_text;
    const sorted = currentResult.corrections
      .map((corr, idx) => ({ ...corr, _idx: idx }))
      .sort((a, b) => a.start - b.start);

    highlightPreview.innerHTML = "";
    let cursor = 0;

    for (const corr of sorted) {
      const start = corr.start;
      const end = start + corr.to.length;
      if (start < cursor || end > baseText.length) continue;

      if (start > cursor) {
        highlightPreview.appendChild(
          document.createTextNode(baseText.slice(cursor, start))
        );
      }

      const isReverted = revertedIndexSet.has(corr._idx);
      const btn = document.createElement("button");
      btn.type = "button";
      const stepClass =
        corr.step === "phonetic" ? "corr-mark-phonetic" : "corr-mark-lexicon";
      btn.className = `corr-mark ${isReverted ? "corr-mark-reverted" : stepClass}`;
      btn.textContent = isReverted ? corr.from : corr.to;
      btn.title = isReverted
        ? `已還原為原文「${corr.from}」，再點一下可恢復修正「${corr.to}」`
        : `原本辨識為「${corr.from}」，點一下還原為原文`;

      btn.addEventListener("click", () => {
        toggleRevertCorrection(corr);
      });

      highlightPreview.appendChild(btn);
      cursor = end;
    }

    if (cursor < baseText.length) {
      highlightPreview.appendChild(document.createTextNode(baseText.slice(cursor)));
    }
    highlightBox.classList.remove("hidden");
  }

  /** 點擊標示詞：還原成修正前原文（或再次恢復修正），同步更新文字框 */
  function toggleRevertCorrection(corr) {
    const isCurrentlyReverted = revertedIndexSet.has(corr._idx);
    const currentText = resultText.value;

    if (!isCurrentlyReverted) {
      // 將文字框中對應位置的 corr.to 還原回 corr.from
      const replaced = replaceNearest(currentText, corr.to, corr.from, corr.start);
      resultText.value = replaced;
      revertedIndexSet.add(corr._idx);
      showToast(`已還原為「${corr.from}」（送出後可加入保護詞）`);
    } else {
      const restored = replaceNearest(currentText, corr.from, corr.to, corr.start);
      resultText.value = restored;
      revertedIndexSet.delete(corr._idx);
      showToast(`已恢復修正為「${corr.to}」`);
    }

    renderHighlightPreview();
  }

  function replaceNearest(text, target, replacement, approxPos) {
    // 優先找最接近 approxPos 的出現位置
    let bestIdx = -1;
    let bestDist = Infinity;
    let searchFrom = 0;
    while (searchFrom <= text.length) {
      const idx = text.indexOf(target, searchFrom);
      if (idx === -1) break;
      const dist = Math.abs(idx - approxPos);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = idx;
      }
      searchFrom = idx + 1;
    }
    if (bestIdx === -1) return text;
    return text.slice(0, bestIdx) + replacement + text.slice(bestIdx + target.length);
  }

  /** 顯示後端辨識結果（絕不自動送出，固定進入確認編輯畫面） */
  function renderTranscribeResult(data) {
    currentResult = data;
    revertedIndexSet = new Set();

    resultText.value = data.corrected_text || "";
    resultMeta.textContent = `${data.audio_duration_sec} 秒・${data.timing_ms?.total ?? 0} ms`;
    renderHighlightPreview();

    // 填入詳細折疊面板
    detailRaw.textContent = data.raw_text || "（空）";
    detailTrad.textContent = data.traditional_text || "（空）";

    detailCorrections.innerHTML = "";
    if (Array.isArray(data.corrections) && data.corrections.length > 0) {
      for (const c of data.corrections) {
        const li = document.createElement("li");
        const stepName = c.step === "phonetic" ? "同音修正" : "詞庫對照";
        li.textContent = `「${c.from}」→「${c.to}」（${stepName}，位置 ${c.start}）`;
        detailCorrections.appendChild(li);
      }
    } else {
      const li = document.createElement("li");
      li.textContent = "本次無詞庫或同音修正";
      detailCorrections.appendChild(li);
    }

    if (Array.isArray(data.warnings) && data.warnings.length > 0) {
      detailWarnings.innerHTML = "";
      for (const w of data.warnings) {
        const li = document.createElement("li");
        li.textContent = w;
        detailWarnings.appendChild(li);
      }
      detailWarningsRow.classList.remove("hidden");
    } else {
      detailWarningsRow.classList.add("hidden");
    }

    const t = data.timing_ms || {};
    detailTiming.textContent = `轉檔 ${t.convert ?? 0}ms / 推論 ${t.inference ?? 0}ms / 後處理 ${t.postprocess ?? 0}ms / 總計 ${t.total ?? 0}ms`;

    resultSection.classList.remove("hidden");
    resultSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  /** 整理本次被還原的修正紀錄，供詞庫學習 API 產生保護詞建議 */
  function collectRevertedList() {
    if (!currentResult || !Array.isArray(currentResult.corrections)) return [];
    const list = [];
    for (const idx of revertedIndexSet) {
      const c = currentResult.corrections[idx];
      if (c) {
        list.push({ from: c.from, to: c.to, start: c.start });
      }
    }
    return list;
  }

  /**
   * 送出文字至選定 agent：
   * 在使用者 click 手勢內同步觸發剪貼簿寫入（不 await）與開啟目標網址，
   * 避免 iOS Safari 因 await 非同步後手勢過期而擋掉開窗；並在背景觸發詞庫學習建議。
   * fallbackInputEl 只在文字就是來自該輸入框時才傳入；歷史紀錄不傳，以免複製到輸入框的內容。
   */
  function sendTextToAgent(text, agent, { skipLearn = false, fallbackInputEl = null } = {}) {
    const clean = text.trim();
    if (!clean) {
      showToast("目前沒有可送出的文字");
      return;
    }

    saveHistoryItem(clean);
    const opensExternal = Boolean(agent && agent.url);

    // 1. 同步發起剪貼簿寫入（不 await，維持 iOS Safari 使用者手勢有效）
    let copyPromise;
    if (navigator.clipboard && window.isSecureContext) {
      copyPromise = navigator.clipboard.writeText(clean).then(
        () => true,
        () => copyWithExecCommand(clean, fallbackInputEl)
      );
    } else {
      copyPromise = Promise.resolve(copyWithExecCommand(clean, fallbackInputEl));
    }

    // 2. 立即於同一個 click 同步執行緒內開啟目標網址（若為「只複製」則不開窗）
    if (opensExternal) {
      let targetUrl = agent.url;
      if (agent.prefill && targetUrl.includes("{text}")) {
        targetUrl = targetUrl.replace("{text}", encodeURIComponent(clean));
      }
      showToast(`已複製文字，正在開啟 ${agent.name}…`);
      // 注意：window.open 傳入 "noopener" 依 HTML 標準一定回傳 null，
      // 故改為開啟後手動清除 popup.opener，僅在開窗真的被阻擋時才退回同分頁跳轉。
      const popup = window.open(targetUrl, "_blank");
      if (popup) {
        popup.opener = null;
      } else {
        window.location.href = targetUrl;
      }
      copyPromise.then((ok) => {
        if (!ok) showManualCopyWarning(fallbackInputEl);
      });
    } else {
      copyPromise.then((ok) => {
        if (ok) {
          showToast("已複製到剪貼簿");
        } else {
          showManualCopyWarning(fallbackInputEl);
        }
      });
    }

    // 3. 送出後再於背景處理詞庫建議（絕不擋住送出動作）
    if (!skipLearn && currentResult) {
      const reverted = collectRevertedList();
      learnCtrl.queueLearningCheck({
        original: currentResult.corrected_text || "",
        edited: clean,
        reverted,
        waitForReturn: opensExternal,
      });
    }
  }

  btnSendAgent.addEventListener("click", () => {
    sendTextToAgent(resultText.value, getSelectedAgent(), { fallbackInputEl: resultText });
  });

  btnCopy.addEventListener("click", async () => {
    const clean = resultText.value.trim();
    if (!clean) {
      showToast("目前沒有可複製的文字");
      return;
    }
    const ok = await copyToClipboard(clean, resultText);
    saveHistoryItem(clean);
    if (ok) showToast("已複製到剪貼簿");

    if (currentResult) {
      const reverted = collectRevertedList();
      learnCtrl.queueLearningCheck({
        original: currentResult.corrected_text || "",
        edited: clean,
        reverted,
        waitForReturn: false,
      });
    }
  });

  btnRerecord.addEventListener("click", () => {
    currentResult = null;
    revertedIndexSet = new Set();
    resultText.value = "";
    resultSection.classList.add("hidden");
    clearStatus();
    startRecording();
  });

  // 9. 音訊上傳與辨識（錄音與檔案上傳共用，附網路逾時與重送機制）
  async function uploadAndTranscribe(payload) {
    if (!payload || isUploading) return;
    isUploading = true;
    btnRecord.disabled = true;
    btnUploadAudio.disabled = true;
    btnRetryUpload.disabled = true;
    recordStateLabel.textContent = "辨識處理中，請稍候…";
    btnRecordText.textContent = "辨識中…";
    clearStatus();

    const formData = new FormData();
    formData.append("audio", payload.blob, payload.filename);

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), UPLOAD_TIMEOUT_MS);

    try {
      const resp = await fetch("/api/transcribe", {
        method: "POST",
        body: formData,
        signal: controller.signal,
      });

      const data = await resp.json().catch(() => null);
      if (!resp.ok) {
        const msg = data?.error?.message || `伺服器回傳錯誤（HTTP ${resp.status}），請稍後再試。`;
        showStatus(msg, { level: "danger", allowRetry: resp.status >= 500 });
        return;
      }

      clearStatus();
      renderTranscribeResult(data);
    } catch (err) {
      const isAbort = err && err.name === "AbortError";
      const msg = isAbort
        ? "連線逾時，請確認 Tailscale 是否已連線以及伺服器運作正常。"
        : "網路連線失敗，請檢查連線狀態後重送。";
      showStatus(msg, { level: "danger", allowRetry: true });
    } finally {
      clearTimeout(timeoutId);
      isUploading = false;
      btnRecord.disabled = false;
      btnUploadAudio.disabled = false;
      btnRetryUpload.disabled = false;
      recordStateLabel.textContent = "準備就緒，點一下開始錄音";
      btnRecordText.textContent = "點一下開始錄音";
    }
  }

  btnRetryUpload.addEventListener("click", () => {
    if (lastAudioPayload) {
      uploadAndTranscribe(lastAudioPayload);
    }
  });

  // 9.5 選擇既有音檔上傳辨識（免麥克風測試模式）
  btnUploadAudio.addEventListener("click", () => {
    if (isRecording || isUploading) return;
    audioFileInput.click();
  });

  audioFileInput.addEventListener("change", () => {
    const file = audioFileInput.files && audioFileInput.files[0];
    // 清空 input 值，方便使用者修改詞庫後重新上傳同一個測試檔
    audioFileInput.value = "";
    if (!file || isRecording || isUploading) return;

    const checked = validateUploadedAudioFile(file);
    if (!checked.ok) {
      showStatus(checked.message, { level: "warning" });
      return;
    }

    lastAudioPayload = {
      blob: file,
      filename: checked.filename,
      mime: checked.mime,
    };
    uploadAndTranscribe(lastAudioPayload);
  });

  // 10. 麥克風錄音（點一下開始，再點一下停止並自動送出，最長 60 秒）
  function pickSupportedMimeType() {
    if (typeof MediaRecorder === "undefined" || typeof MediaRecorder.isTypeSupported !== "function") {
      return "";
    }
    const candidates = getPreferredMimeOrder(settings.device);
    for (const mime of candidates) {
      if (MediaRecorder.isTypeSupported(mime)) {
        return mime;
      }
    }
    return "";
  }

  function cleanupStream() {
    if (timerIntervalId) {
      clearInterval(timerIntervalId);
      timerIntervalId = null;
    }
    if (mediaStream) {
      for (const track of mediaStream.getTracks()) {
        track.stop();
      }
      mediaStream = null;
    }
  }

  async function startRecording() {
    if (isRecording || isUploading) return;
    clearStatus();

    if (!window.isSecureContext) {
      showStatus("目前不是 HTTPS 安全連線，無法啟動麥克風。請改用 Tailscale HTTPS 網址開啟。", {
        level: "danger",
      });
      return;
    }

    if (
      !navigator.mediaDevices ||
      typeof navigator.mediaDevices.getUserMedia !== "function" ||
      typeof MediaRecorder === "undefined"
    ) {
      showStatus("此瀏覽器不支援網頁錄音功能（MediaRecorder），請更新瀏覽器或改用最新 Safari / Chrome。", {
        level: "danger",
      });
      return;
    }

    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
      const name = err?.name || "";
      if (name === "NotAllowedError" || name === "PermissionDeniedError") {
        showStatus("麥克風權限被拒絕，無法開始錄音。", {
          level: "danger",
          guide: getMicPermissionGuide(settings.device),
        });
      } else if (name === "NotFoundError") {
        showStatus("找不到可用的麥克風裝置，請確認手機麥克風狀態。", { level: "danger" });
      } else {
        showStatus("無法開啟麥克風，請確認沒有其他 App 正在佔用麥克風後重試。", {
          level: "danger",
        });
      }
      cleanupStream();
      return;
    }

    const chosenMime = pickSupportedMimeType();
    recordedChunks = [];

    try {
      mediaRecorder = chosenMime
        ? new MediaRecorder(mediaStream, { mimeType: chosenMime })
        : new MediaRecorder(mediaStream);
    } catch {
      // 若指定 MIME 在特定瀏覽器仍建構失敗，退回瀏覽器預設錄音格式
      mediaRecorder = new MediaRecorder(mediaStream);
    }

    const actualMime = mediaRecorder.mimeType || chosenMime || "audio/webm";

    mediaRecorder.addEventListener("dataavailable", (event) => {
      if (event.data && event.data.size > 0) {
        recordedChunks.push(event.data);
      }
    });

    mediaRecorder.addEventListener("stop", () => {
      cleanupStream();
      isRecording = false;
      btnRecord.classList.remove("is-recording");
      btnRecord.setAttribute("aria-pressed", "false");

      const blob = new Blob(recordedChunks, { type: actualMime });
      recordedChunks = [];

      if (!blob.size) {
        btnUploadAudio.disabled = false;
        showStatus("沒有錄到音訊資料，請再試一次。", { level: "warning" });
        recordStateLabel.textContent = "準備就緒，點一下開始錄音";
        btnRecordText.textContent = "點一下開始錄音";
        return;
      }

      const ext = mimeToExt(actualMime);
      lastAudioPayload = {
        blob,
        filename: `recording.${ext}`,
        mime: actualMime,
      };
      // 停止後自動送出辨識（辨識完進入確認畫面，絕不自動送到 agent）
      uploadAndTranscribe(lastAudioPayload);
    });

    mediaRecorder.start();
    isRecording = true;
    btnUploadAudio.disabled = true;
    elapsedSeconds = 0;
    recordTimer.textContent = formatTimer(0);
    recordStateLabel.textContent = "錄音中… 講完請再點一下停止";
    btnRecordText.textContent = "停止並送出辨識";
    btnRecord.classList.add("is-recording");
    btnRecord.setAttribute("aria-pressed", "true");

    timerIntervalId = setInterval(() => {
      elapsedSeconds += 1;
      recordTimer.textContent = formatTimer(elapsedSeconds);
      if (elapsedSeconds >= MAX_RECORD_SECONDS) {
        showToast("已達 60 秒錄音上限，自動送出辨識");
        stopRecording();
      }
    }, 1000);
  }

  function stopRecording() {
    if (!isRecording || !mediaRecorder) return;
    if (mediaRecorder.state !== "inactive") {
      mediaRecorder.stop();
    }
  }

  btnRecord.addEventListener("click", () => {
    if (isRecording) {
      stopRecording();
    } else {
      startRecording();
    }
  });
}

// 全域錯誤防線：確保任何未預期例外都顯示中文訊息，絕不出現白畫面
window.addEventListener("error", () => {
  const banner = document.getElementById("status-banner");
  const msg = document.getElementById("status-message");
  if (banner && msg) {
    banner.className = "alert-banner alert-danger";
    msg.textContent = "頁面發生未預期錯誤，請重新整理網頁後再試。";
    banner.classList.remove("hidden");
  }
});

bootstrap();
