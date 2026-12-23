/**
 * 從使用者修改學習：加入詞庫／保護詞提示卡片模組（static/learn.js）
 *
 * 運作原則（對齊規格第 4.6 節）：
 * 1. 送出或複製後背景呼叫 POST /api/lexicon/suggest，絕不擋住或延遲送出動作。
 * 2. 待處理建議先存入 localStorage；若使用者送出後跳去其他 App，
 *    會在偵測到 visibilitychange（回到頁面）時才顯示「加入詞庫？」卡片。
 * 3. 每筆建議皆支援：修改欄位後加入誤辨對照、只加入正確詞並選分類、加入保護詞、
 *    略過、不再提示這組修改（記在 localStorage）。
 */

const PENDING_KEY = "tw_voice_pending_suggestions_v1";
const IGNORED_KEY = "tw_voice_ignored_suggestions_v1";

/** 產生建議的唯一識別鍵，供「不再提示」與去重使用 */
function suggestionKey(item) {
  if (item.kind === "protect") {
    return `protect:${item.phrase || ""}`;
  }
  return `correction:${item.wrong || ""}=>${item.right || ""}`;
}

function loadJsonArray(key) {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveJsonArray(key, arr) {
  localStorage.setItem(key, JSON.stringify(arr));
}

function loadPending() {
  return loadJsonArray(PENDING_KEY);
}

function savePending(items) {
  saveJsonArray(PENDING_KEY, items);
}

function loadIgnoredSet() {
  return new Set(loadJsonArray(IGNORED_KEY));
}

function addIgnoredKey(key) {
  const set = loadIgnoredSet();
  set.add(key);
  saveJsonArray(IGNORED_KEY, Array.from(set));
}

/**
 * 初始化學習卡片控制器。
 */
export function initLearnController({ showToast, onEntrySaved }) {
  const card = document.getElementById("learn-card");
  const listEl = document.getElementById("learn-list");
  const btnClose = document.getElementById("btn-close-learn");

  /** 渲染目前待處理的學習建議清單 */
  function renderPendingCard() {
    const ignored = loadIgnoredSet();
    const pending = loadPending().filter((item) => !ignored.has(suggestionKey(item)));
    savePending(pending);

    if (pending.length === 0) {
      card.classList.add("hidden");
      listEl.innerHTML = "";
      return;
    }

    listEl.innerHTML = "";
    for (const item of pending) {
      listEl.appendChild(buildSuggestionNode(item));
    }
    card.classList.remove("hidden");
  }

  /** 從待處理佇列移除單筆並重繪 */
  function removeSuggestion(targetItem) {
    const targetKey = suggestionKey(targetItem);
    const next = loadPending().filter((item) => suggestionKey(item) !== targetKey);
    savePending(next);
    renderPendingCard();
  }

  /** 建立單筆建議卡片 DOM */
  function buildSuggestionNode(item) {
    const wrap = document.createElement("div");
    wrap.className = "learn-item";

    const feedback = document.createElement("div");
    feedback.className = "learn-feedback hidden";

    function showError(msg) {
      feedback.textContent = msg;
      feedback.classList.remove("hidden");
    }

    async function submitEntry(payload, triggerBtn, successMsg) {
      feedback.classList.add("hidden");
      triggerBtn.disabled = true;
      try {
        const resp = await fetch("/api/lexicon/entries", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (resp.status === 201) {
          removeSuggestion(item);
          showToast(successMsg);
          if (typeof onEntrySaved === "function") {
            onEntrySaved();
          }
          return;
        }
        const err = await resp.json().catch(() => null);
        showError(err?.error?.message || "加入詞庫失敗，請檢查欄位後再試。");
        triggerBtn.disabled = false;
      } catch {
        showError("無法連線至伺服器，請確認 Tailscale 連線狀態。");
        triggerBtn.disabled = false;
      }
    }

    if (item.kind === "protect") {
      // 反向學習：還原修正（誤傷）→ 建議加入保護詞
      const prompt = document.createElement("p");
      prompt.className = "learn-item-prompt";
      prompt.textContent = `您剛才還原了修正，要把「${item.phrase}」加入保護詞嗎？`;

      const inputRow = document.createElement("div");
      inputRow.className = "learn-inputs";
      const phraseInput = document.createElement("input");
      phraseInput.type = "text";
      phraseInput.className = "learn-input";
      phraseInput.maxLength = 20;
      phraseInput.value = item.phrase || "";
      phraseInput.setAttribute("aria-label", "保護詞內容");
      inputRow.appendChild(phraseInput);

      const actions = document.createElement("div");
      actions.className = "learn-actions";

      const btnAddProtect = document.createElement("button");
      btnAddProtect.type = "button";
      btnAddProtect.className = "btn btn-primary btn-sm";
      btnAddProtect.textContent = "加入保護詞";
      btnAddProtect.addEventListener("click", () => {
        submitEntry(
          { type: "protect", phrase: phraseInput.value.trim() },
          btnAddProtect,
          "已加入保護詞並立即生效"
        );
      });

      const btnSkip = document.createElement("button");
      btnSkip.type = "button";
      btnSkip.className = "btn btn-outline btn-sm";
      btnSkip.textContent = "略過";
      btnSkip.addEventListener("click", () => removeSuggestion(item));

      const btnNever = document.createElement("button");
      btnNever.type = "button";
      btnNever.className = "btn btn-text btn-sm";
      btnNever.textContent = "不再提示";
      btnNever.addEventListener("click", () => {
        addIgnoredKey(suggestionKey(item));
        removeSuggestion(item);
      });

      actions.append(btnAddProtect, btnSkip, btnNever);
      wrap.append(prompt, inputRow, actions, feedback);
      return wrap;
    }

    // 一般修改建議：誤辨對照 或 加入正確詞清單
    const prompt = document.createElement("p");
    prompt.className = "learn-item-prompt";
    prompt.textContent = "要記住這組修正嗎？（可先調整字詞範圍再存）";

    const inputRow = document.createElement("div");
    inputRow.className = "learn-inputs";

    const wrongInput = document.createElement("input");
    wrongInput.type = "text";
    wrongInput.className = "learn-input";
    wrongInput.maxLength = 20;
    wrongInput.value = item.wrong || "";
    wrongInput.placeholder = "誤辨詞";
    wrongInput.setAttribute("aria-label", "誤辨詞");

    const arrow = document.createElement("span");
    arrow.className = "learn-arrow";
    arrow.textContent = "→";

    const rightInput = document.createElement("input");
    rightInput.type = "text";
    rightInput.className = "learn-input";
    rightInput.maxLength = 20;
    rightInput.value = item.right || "";
    rightInput.placeholder = "正確詞";
    rightInput.setAttribute("aria-label", "正確詞");

    inputRow.append(wrongInput, arrow, rightInput);

    const actions = document.createElement("div");
    actions.className = "learn-actions";

    const btnAddCorr = document.createElement("button");
    btnAddCorr.type = "button";
    btnAddCorr.className = "btn btn-primary btn-sm";
    btnAddCorr.textContent = "加入誤辨對照";
    btnAddCorr.addEventListener("click", () => {
      submitEntry(
        {
          type: "correction",
          wrong: wrongInput.value.trim(),
          right: rightInput.value.trim(),
        },
        btnAddCorr,
        "已加入誤辨對照並立即生效"
      );
    });

    const catSelect = document.createElement("select");
    catSelect.className = "learn-category-select";
    catSelect.setAttribute("aria-label", "正確詞分類");
    for (const [val, label] of [
      ["stock", "股票"],
      ["cooking", "料理"],
      ["daily", "日常"],
      ["other", "其他"],
    ]) {
      const opt = document.createElement("option");
      opt.value = val;
      opt.textContent = label;
      catSelect.appendChild(opt);
    }

    const btnAddTerm = document.createElement("button");
    btnAddTerm.type = "button";
    btnAddTerm.className = "btn btn-secondary btn-sm";
    btnAddTerm.textContent = "只加正確詞";
    btnAddTerm.addEventListener("click", () => {
      submitEntry(
        {
          type: "term",
          term: rightInput.value.trim(),
          category: catSelect.value,
        },
        btnAddTerm,
        "已加入正確詞並立即生效"
      );
    });

    const btnSkip = document.createElement("button");
    btnSkip.type = "button";
    btnSkip.className = "btn btn-outline btn-sm";
    btnSkip.textContent = "略過";
    btnSkip.addEventListener("click", () => removeSuggestion(item));

    const btnNever = document.createElement("button");
    btnNever.type = "button";
    btnNever.className = "btn btn-text btn-sm";
    btnNever.textContent = "不再提示這組修改";
    btnNever.addEventListener("click", () => {
      addIgnoredKey(suggestionKey(item));
      removeSuggestion(item);
    });

    actions.append(btnAddCorr, catSelect, btnAddTerm, btnSkip, btnNever);
    wrap.append(prompt, inputRow, actions, feedback);
    return wrap;
  }

  /**
   * 背景請求後端差異比對並將建議加入待處理佇列。
   * 若使用者跳去其他 App（頁面隱藏），待 visibilitychange 回到頁面時再顯示。
   */
  async function queueLearningCheck({ original, edited, reverted = [], waitForReturn = false }) {
    const cleanOrig = (original || "").slice(0, 500);
    const cleanEdited = (edited || "").slice(0, 500);
    if (cleanOrig === cleanEdited && reverted.length === 0) {
      return;
    }

    try {
      const resp = await fetch("/api/lexicon/suggest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          original: cleanOrig,
          edited: cleanEdited,
          reverted,
        }),
      });
      if (!resp.ok) return;
      const data = await resp.json();
      const incoming = Array.isArray(data.suggestions) ? data.suggestions : [];
      if (incoming.length === 0) return;

      const ignored = loadIgnoredSet();
      const existing = loadPending();
      const existingKeys = new Set(existing.map(suggestionKey));
      let changed = false;

      for (const item of incoming) {
        const key = suggestionKey(item);
        if (ignored.has(key) || existingKeys.has(key)) continue;
        existing.push(item);
        existingKeys.add(key);
        changed = true;
      }

      if (!changed) return;
      savePending(existing.slice(0, 5));

      // 若是「只複製」留在本頁則立即顯示；若是跳往外部 App，頁面還在前景時亦可待回到頁面時顯示
      if (!waitForReturn && document.visibilityState === "visible") {
        renderPendingCard();
      }
    } catch {
      // 詞庫建議屬增強功能，網路失敗時靜默略過不干擾主流程
    }
  }

  // 偵測使用者從外部 App（Claude/ChatGPT/LINE…）切回本頁面時顯示待處理建議卡片
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") {
      renderPendingCard();
    }
  });

  // 一鍵關閉卡片（清空待處理佇列，不加入永久忽略）
  btnClose.addEventListener("click", () => {
    savePending([]);
    renderPendingCard();
  });

  // 初始載入若 localStorage 已有待處理建議則呈現
  if (document.visibilityState === "visible") {
    renderPendingCard();
  }

  return {
    queueLearningCheck,
    renderPendingCard,
  };
}
