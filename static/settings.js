/**
 * 首次設定、裝置偵測、設定存取與「我新增的詞」管理模組（static/settings.js）
 */

const SETTINGS_STORAGE_KEY = "tw_voice_settings_v1";

/** 讀取 agents.json 失敗時的保守備援清單 */
const FALLBACK_AGENTS = [
  { id: "claude", name: "Claude", url: "https://claude.ai/new?q={text}", prefill: true, note: "" },
  { id: "chatgpt", name: "ChatGPT", url: "https://chatgpt.com/?q={text}", prefill: true, note: "" },
  { id: "gemini", name: "Gemini", url: "https://gemini.google.com/app", prefill: false, note: "" },
  { id: "perplexity", name: "Perplexity", url: "https://www.perplexity.ai/search?q={text}", prefill: true, note: "" },
  { id: "line", name: "LINE", url: "https://line.me/R/share?text={text}", prefill: true, note: "" },
  { id: "copy", name: "只複製", url: null, prefill: false, note: "" },
];

/** 分類代碼對應顯示名稱 */
const CATEGORY_LABELS = {
  stock: "股票",
  cooking: "料理",
  daily: "日常",
  other: "其他",
};

/** 依瀏覽器 User-Agent 自動判斷預設裝置（iOS 或 Android） */
export function detectDevice() {
  const ua = navigator.userAgent || "";
  const isIOS =
    /iPhone|iPad|iPod/i.test(ua) ||
    (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  return isIOS ? "ios" : "android";
}

/** 依裝置設定回傳錄音 MIME 優先順序（實際仍以 MediaRecorder.isTypeSupported 為準） */
export function getPreferredMimeOrder(device) {
  if (device === "ios") {
    return [
      "audio/mp4",
      "audio/mp4;codecs=mp4a.40.2",
      "audio/webm;codecs=opus",
      "audio/webm",
      "audio/ogg;codecs=opus",
    ];
  }
  return [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/mp4",
    "audio/ogg;codecs=opus",
  ];
}

/** 依裝置回傳麥克風權限被拒時的對應排除教學 */
export function getMicPermissionGuide(device) {
  if (device === "ios") {
    return "iPhone / iPad 設定路徑：開啟系統「設定」→「Safari」→「麥克風」改為「允許」或「詢問」，再重新整理本頁。";
  }
  return "Android Chrome 設定路徑：點一下網址列左側的「鎖頭／設定圖示」→「權限」→ 開啟「麥克風」，再重新整理本頁。";
}

/** 依裝置回傳設定頁提示說明 */
function getDeviceSettingsNote(device) {
  if (device === "ios") {
    return "iPhone / iPad 將優先使用 audio/mp4 錄音格式（實際仍依瀏覽器支援自動切換），權限教學亦會對應 Safari。";
  }
  return "Android 將優先使用 audio/webm;codecs=opus 錄音格式（實際仍依瀏覽器支援自動切換），權限教學亦會對應 Chrome。";
}

/** 從 localStorage 讀取使用者設定；尚未設定過時回傳 null */
export function loadSavedSettings() {
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return null;
    return {
      device: parsed.device === "ios" ? "ios" : "android",
      defaultAgentId: typeof parsed.defaultAgentId === "string" ? parsed.defaultAgentId : "claude",
    };
  } catch {
    return null;
  }
}

/** 取得目前生效設定（尚未設定時以自動偵測值補齊） */
export function getEffectiveSettings() {
  const saved = loadSavedSettings();
  if (saved) return saved;
  return {
    device: detectDevice(),
    defaultAgentId: "claude",
  };
}

/** 儲存使用者設定至 localStorage */
export function saveSettings(settings) {
  localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(settings));
}

/** 載入 static/agents.json 清單 */
export async function fetchAgents() {
  try {
    const resp = await fetch("/agents.json", { cache: "no-store" });
    if (!resp.ok) return FALLBACK_AGENTS;
    const list = await resp.json();
    if (Array.isArray(list) && list.length > 0) {
      return list;
    }
    return FALLBACK_AGENTS;
  } catch {
    return FALLBACK_AGENTS;
  }
}

/**
 * 初始化設定視窗與「我新增的詞」管理清單。
 */
export function initSettingsController({ agents, onSettingsChanged, showToast }) {
  const modal = document.getElementById("settings-modal");
  const btnOpen = document.getElementById("btn-open-settings");
  const btnClose = document.getElementById("btn-close-settings");
  const btnSave = document.getElementById("btn-save-settings");
  const btnRefresh = document.getElementById("btn-refresh-entries");
  const firstRunIntro = document.getElementById("first-run-intro");
  const deviceNote = document.getElementById("device-settings-note");
  const agentSelect = document.getElementById("default-agent-select");
  const agentNote = document.getElementById("agent-note");
  const entriesStatus = document.getElementById("user-entries-status");
  const entriesList = document.getElementById("user-entries-list");
  const deviceRadios = Array.from(document.querySelectorAll('input[name="device-type"]'));

  // 填入 agent 下拉選單
  agentSelect.innerHTML = "";
  for (const agent of agents) {
    const opt = document.createElement("option");
    opt.value = agent.id;
    opt.textContent = agent.name;
    agentSelect.appendChild(opt);
  }

  function updateNotes() {
    const selectedDevice =
      deviceRadios.find((r) => r.checked)?.value || detectDevice();
    deviceNote.textContent = getDeviceSettingsNote(selectedDevice);

    const chosen = agents.find((a) => a.id === agentSelect.value);
    agentNote.textContent = chosen?.note || "";
  }

  for (const radio of deviceRadios) {
    radio.addEventListener("change", updateNotes);
  }
  agentSelect.addEventListener("change", updateNotes);

  /** 載入並渲染「我新增的詞」（user_lexicon.yaml） */
  async function loadUserEntries() {
    entriesStatus.textContent = "載入中…";
    entriesStatus.classList.remove("hidden");
    entriesList.innerHTML = "";

    try {
      const resp = await fetch("/api/lexicon/entries");
      if (!resp.ok) {
        const err = await resp.json().catch(() => null);
        entriesStatus.textContent =
          err?.error?.message || "無法讀取使用者詞庫清單。";
        return;
      }
      const data = await resp.json();
      const entries = Array.isArray(data.entries) ? data.entries : [];
      if (entries.length === 0) {
        entriesStatus.textContent = "尚未透過 App 新增任何詞庫項目。";
        return;
      }

      entriesStatus.classList.add("hidden");
      for (const entry of entries) {
        const li = document.createElement("li");
        li.className = "user-entry-item";

        const info = document.createElement("div");
        info.className = "user-entry-info";

        const badge = document.createElement("span");
        badge.className = "user-entry-badge";
        const textSpan = document.createElement("span");
        textSpan.className = "user-entry-text";

        if (entry.type === "correction") {
          badge.textContent = "誤辨對照";
          textSpan.textContent = `${entry.wrong} → ${entry.right}`;
        } else if (entry.type === "term") {
          const catLabel = CATEGORY_LABELS[entry.category] || entry.category || "其他";
          badge.textContent = `正確詞（${catLabel}）`;
          textSpan.textContent = entry.term || "";
        } else {
          badge.textContent = "保護詞";
          textSpan.textContent = entry.phrase || "";
        }

        info.appendChild(badge);
        info.appendChild(textSpan);

        const btnDel = document.createElement("button");
        btnDel.type = "button";
        btnDel.className = "btn btn-danger-outline btn-sm";
        btnDel.textContent = "刪除";
        btnDel.addEventListener("click", async () => {
          btnDel.disabled = true;
          try {
            const delResp = await fetch(
              `/api/lexicon/entries/${encodeURIComponent(entry.id)}`,
              { method: "DELETE" }
            );
            if (delResp.status === 204) {
              showToast("已刪除詞庫項目並立即生效");
              await loadUserEntries();
            } else {
              const err = await delResp.json().catch(() => null);
              showToast(err?.error?.message || "刪除失敗，請稍後再試");
              btnDel.disabled = false;
            }
          } catch {
            showToast("無法連線至伺服器，請確認 Tailscale 連線狀態");
            btnDel.disabled = false;
          }
        });

        li.appendChild(info);
        li.appendChild(btnDel);
        entriesList.appendChild(li);
      }
    } catch {
      entriesStatus.textContent = "連線失敗，無法讀取「我新增的詞」。";
    }
  }

  function openModal({ isFirstRun = false } = {}) {
    const current = getEffectiveSettings();
    for (const radio of deviceRadios) {
      radio.checked = radio.value === current.device;
    }
    const hasAgent = agents.some((a) => a.id === current.defaultAgentId);
    agentSelect.value = hasAgent ? current.defaultAgentId : agents[0].id;
    firstRunIntro.classList.toggle("hidden", !isFirstRun);
    btnClose.classList.toggle("hidden", isFirstRun);
    updateNotes();
    modal.classList.remove("hidden");
    loadUserEntries();
  }

  function closeModal() {
    // 若使用者尚未完成首次設定，先以當前預選值儲存以免每次開頁都卡住
    if (!loadSavedSettings()) {
      const current = {
        device: deviceRadios.find((r) => r.checked)?.value || detectDevice(),
        defaultAgentId: agentSelect.value || agents[0].id,
      };
      saveSettings(current);
      onSettingsChanged(current);
    }
    modal.classList.add("hidden");
  }

  btnOpen.addEventListener("click", () => openModal({ isFirstRun: false }));
  btnClose.addEventListener("click", closeModal);
  btnRefresh.addEventListener("click", loadUserEntries);

  modal.addEventListener("click", (event) => {
    if (event.target === modal && loadSavedSettings()) {
      closeModal();
    }
  });

  btnSave.addEventListener("click", () => {
    const nextSettings = {
      device: deviceRadios.find((r) => r.checked)?.value || detectDevice(),
      defaultAgentId: agentSelect.value || agents[0].id,
    };
    saveSettings(nextSettings);
    onSettingsChanged(nextSettings);
    modal.classList.add("hidden");
    showToast("設定已儲存");
  });

  // 第一次開啟自動顯示首次設定
  if (!loadSavedSettings()) {
    openModal({ isFirstRun: true });
  }

  return {
    openModal,
    refreshUserEntries: loadUserEntries,
  };
}
