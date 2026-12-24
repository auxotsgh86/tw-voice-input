# 中文語音辨識前置工具（tw-voice-input）

專為台灣繁體中文語音輸入設計的本機語音辨識前置工具原型，目標是大幅改善手機語音輸入在繁體中文、台灣用語、股票代號與料理專有名詞上的辨識率。

**使用流程**：手機瀏覽器 PWA 錄音 → 透過 Tailscale 私有網路 HTTPS 送到自己的伺服器（SenseVoice-Small INT8 純 CPU 推論）→ OpenCC `s2twp`＋詞庫對照＋拼音同音自動修正 → 手機確認／微調 → 一鍵複製並送到 Claude、ChatGPT、Gemini、Perplexity 或 LINE。

---

## 目錄

0. [技術選型與辨識機制](#0-技術選型與辨識機制)
1. [系統依賴安裝（Ubuntu 24.04）](#1-系統依賴安裝ubuntu-2404)
2. [Python 虛擬環境建立與依賴安裝](#2-python-虛擬環境建立與依賴安裝)
3. [下載 SenseVoice-Small INT8 模型](#3-下載-sensevoice-small-int8-模型)
4. [啟動服務與 systemd 常駐設定](#4-啟動服務與-systemd-常駐設定)
5. [安全前提與網路綁定風險說明](#5-安全前提與網路綁定風險說明)
6. [手機透過 Tailscale Serve 以 HTTPS 連入](#6-手機透過-tailscale-serve-以-https-連入)
7. [加到手機主畫面（PWA）](#7-加到手機主畫面pwa)
8. [如何管理與擴充詞庫](#8-如何管理與擴充詞庫)
9. [備份與還原詞庫](#9-備份與還原詞庫)
10. [如何新增或修改 agent](#10-如何新增或修改-agent)
11. [自動化測試與手動驗收](#11-自動化測試與手動驗收)
12. [常見問題排除](#12-常見問題排除)

---

## 0. 技術選型與辨識機制

本專案的核心設計思路是：**「輕量高速的純 CPU 聲學辨識」＋「可精準控制且會邊用邊學的三段式文字後處理管線」**。

### 技術選型理由

| 層級 | 選型 | 選擇原因與設計取捨 |
|---|---|---|
| **語音辨識模型** | **SenseVoice-Small**（FunASR 生態，234M） | 針對中／英／日／韓／粵大量訓練，對台灣日常口語與中英夾雜表現穩定，較不易出現 Whisper 常見的靜音幻覺。屬於非自回歸 **CTC 架構**，純 CPU 推論速度遠快於自回歸模型；因 CTC 不支援熱詞加權，故將專有名詞修正收斂至可控的後處理管線。 |
| **推論引擎** | **`sherpa-onnx` + INT8 量化模型** | 直接呼叫 ONNX Runtime C++ 核心，免裝龐大的 PyTorch；`model.int8.onnx`（約 228 MB）啟動快、常駐記憶體僅約 500–700 MB，適合 4 核心無 GPU 伺服器。開啟 `use_itn=True` 做數字正規化，語言預設 `zh`（可切換 `auto` 對照中英夾雜效果）。 |
| **音訊前處理** | **`ffmpeg`** | 吸收 iOS Safari（`audio/mp4`）與 Android Chrome（`audio/webm;codecs=opus`）的錄音格式差異，統一轉為 SenseVoice 規定的 `16kHz / 單聲道 / 16-bit PCM WAV`。 |
| **繁體與用語轉換** | **OpenCC `s2twp`** | 使用 PyPI `opencc` 套件將簡體輸出轉為台灣繁體與慣用語，且固定排在詞庫前執行，確保詞庫只需維護繁體也不會被二次改寫。 |
| **拼音同音比對與常用詞保護** | **`pypinyin` + `jieba`（`dict.txt`，MIT）** | 預設比對聲調（`PHONETIC_IGNORE_TONE=false`，可於設定改為忽略聲調）並支援多音字（`heteronym=True`）；啟動時載入一次 `jieba` 詞典詞頻表，待替換詞轉簡體後若詞頻 ≥ `PHONETIC_COMMON_WORD_MIN_FREQ`（預設 `10`）即視為正常常用詞不替換，避免誤傷日常詞彙。 |
| **後端與前端** | **FastAPI（`--workers 1`）＋ 原生單頁 PWA** | 非同步處理上傳與子程序，單一 worker 確保記憶體內詞庫熱重載即時同步；前端無框架無建置工具，與 API 同源並預設關閉 CORS，透過 `tailscale serve` 提供私有網路 HTTPS。 |

### 辨識流程與實作細節（五階段）

```text
手機 PWA 錄音 ──(HTTPS via tailscale serve)──▶ POST /api/transcribe
  ├─ 1. 音訊驗證與轉檔（app/audio.py）
  ├─ 2. 限流非阻塞推論（app/asr.py）
  ├─ 3. 三段式後處理管線（app/postprocess/）：OpenCCStep → LexiconStep → PhoneticStep
  ├─ 4. 確認編輯與差異學習（app/suggest.py + static/learn.js）
  └─ 5. 安全寫入與原子熱重載（app/lexicon_store.py + app/pipeline_holder.py）
```

1. **階段 1 — 音訊安全驗證、串流落地與轉檔（`app/audio.py`）**
   - 嚴格檢查副檔名與去除參數後的 MIME 白名單（容忍如 `audio/webm;codecs=opus`）。
   - 上傳檔以 64 KB chunk **邊讀邊計數**寫入 `tempfile.TemporaryDirectory`（檔名由程式產生，絕不沿用使用者檔名），超過上限立刻中止回傳 `413 FILE_TOO_LARGE`。
   - 以 `asyncio.create_subprocess_exec`（參數陣列、不經過 shell）呼叫 `ffmpeg` 轉成 `16kHz / 單聲道 / pcm_s16le WAV` 並套用逾時保護；讀入後檢查音訊長度（`< 0.3` 秒回 `EMPTY_AUDIO`）。無論成敗，`finally` 都會立即刪除整個暫存目錄。

2. **階段 2 — 限流與非阻塞 CPU 推論（`app/asr.py`）**
   - 模型在 FastAPI `lifespan` 啟動時載入一次；若載入失敗服務照樣啟動，但 `/health` 回報 `degraded`、`/api/transcribe` 回 `503 MODEL_NOT_READY`。
   - 透過 `ASRRunner` 以 `asyncio.Semaphore` 控制同時推論數並用 `asyncio.to_thread` 丟至背景 thread pool，不阻塞 event loop。
   - 定義 `ASREngine` Protocol 抽象介面，測試可注入假引擎驗證完整 API 而不需下載真實模型。

3. **階段 3 — 三段式後處理管線（`app/postprocess/`）**
   - **`OpenCCStep(s2twp)`**：先完成簡轉繁與台灣用語正規化，結果保留為 API 的 `traditional_text`。
   - **`LexiconStep`**：合併載入 `lexicon/lexicon.yaml`（只讀）與 `lexicon/user_lexicon.yaml`（衝突以主詞庫為準）。將所有**保護詞、誤辨詞與英文正確詞**依長度由長到短編譯為**單一 regex 並單次掃描**——可避免連鎖替換（A→B→C）、讓長保護詞擋住短誤辨詞（如「叫我主管」擋住「叫我主」），並對英文詞套用不分大小寫與前後字詞邊界保護。
   - **`PhoneticStep`**：啟動時對所有 **≥ 2 字的純中文正確詞**建立分長度拼音索引（預設比對聲調），單句處理時間遠低於 `10ms`。具四重防誤傷保護：
     1. **常用詞與詞邊界保護**：待替換視窗文字轉簡體後，若在啟動時載入一次的 `jieba` 詞典中詞頻 ≥ `PHONETIC_COMMON_WORD_MIN_FREQ`（預設 `10`），或視窗首／末字與相鄰字組成跨詞常用詞（例如「主持、煮飯、樣子、平面」），直接略過不替換。
     2. 保護詞（如「平面線、地面線、表面線、天雨、越線」）與既有正確詞所在字元直接遮罩不替換。
     3. 上游 `LexiconStep` 已修正或鎖定的區段透過 `locked_spans` 傳遞，不再覆蓋。
     4. 同一滑動視窗命中多個不同正確詞（同音歧義）時**不替換**，寧可不改也不改錯。
   - **容錯與第二階段架構預留**：
     - 每個步驟接收唯讀 `StepContext`（完整句子、詞庫、已鎖定區段、共用 `PhoneticIndex`）；`PhoneticIndex` 每次建置管線只建一份並隨詞庫熱重載同步切換，查詢回傳所有同音候選詞。
     - 支援透過 `PIPELINE_STEP_TIMEOUTS_MS` 為個別步驟設定逾時（毫秒，現有三步驟預設不設逾時），有設逾時的步驟於有界背景執行緒池執行不阻塞 event loop，逾時或發生例外皆跳過並寫入 `warnings`、遲到結果直接丟棄。
     - 若步驟改變文字長度，管線會自動換算先前 `locked_spans` 與修正偏移量，確保後續步驟仍準確保護原文字。未來插入第二階段上下文打分步驟或 `ChiaKeyStep` 時，只需實作 `PostProcessor` 並註冊至 `STEP_FACTORIES`，既有管線無需修改。

4. **階段 4 — 確認編輯、差異學習與反向保護（`app/suggest.py` + `static/learn.js`）**
   - 辨識完成一律先進確認畫面並高亮標示 `corrections`，點一下標示詞即可還原成原文。
   - 送出或複製採「先複製到剪貼簿，再開啟目標網址」且不阻擋送出；背景呼叫 `POST /api/lexicon/suggest`，使用 `difflib.SequenceMatcher` 逐字比對（合併間隔 ≤ 2 字、單字延伸上下文至至少 2 字、過濾純增刪／超過 8 字改寫／僅標點空白大小寫差異）。
   - 若使用者還原了誤改詞，反向產生「將含上下文原文加入保護詞」的建議；待處理建議存於 `localStorage`，從外部 App 切回頁面觸發 `visibilitychange` 時再顯示卡片。

5. **階段 5 — 安全寫入與原子熱重載（`app/lexicon_store.py` + `app/pipeline_holder.py`）**
   - `UserLexiconStore` 鎖定固定寫入路徑 `lexicon/user_lexicon.yaml`，在 `asyncio.Lock` 保護下驗證欄位（1–20 字、無控制字元、無衝突）、先備份 `.bak`、寫同目錄暫存檔並以 `os.replace` 原子取代。
   - `PipelineHolder` 先建置好新的 `Pipeline` 與拼音索引才替換記憶體參考，進行中的請求不受影響，下一次辨識立即套用新詞庫。

---

## 1. 系統依賴安裝（Ubuntu 24.04）

本專案使用 `ffmpeg` 統一將 iOS Safari（`mp4/m4a`）與 Android Chrome（`webm/opus`）錄出的音訊轉為 `16kHz / 單聲道 / 16-bit PCM WAV`，並需 `libsndfile1` 供 `soundfile` 讀取音訊。

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg libsndfile1 curl tar bzip2 python3.12-venv
```

確認安裝成功：

```bash
ffmpeg -version | head -n 1
python3 --version
```

---

## 2. Python 虛擬環境建立與依賴安裝

在專案根目錄建立 `.venv` 並安裝固定版本套件：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

若需要執行 `pytest` 單元與整合測試，改安裝開發依賴：

```bash
pip install -r requirements-dev.txt
```

複製環境變數範例檔（可先維持預設值即可運作）：

```bash
cp .env.example .env
```

### CPU 執行緒與併發數建議（4 核心伺服器）

在預設的 Ubuntu 24.04、4 核心 CPU（無 GPU）環境中，預設設定為：

- `ASR_NUM_THREADS=2`（單次 ONNX 推論使用的 CPU 執行緒數）
- `ASR_MAX_CONCURRENCY=2`（`asyncio.Semaphore` 允許同時推論的上限）

**搭配理由**：`2 執行緒 × 2 併發 = 4 核心`，剛好不會造成執行緒過度競爭（oversubscription），即使短時間內收到重送或兩支手機同時送出請求也能穩定運作，同時保留系統餘裕給 `ffmpeg` 轉檔與 `uvicorn`。若您為純單人使用、追求最低單次推論延遲，可於 `.env` 改設為 `ASR_NUM_THREADS=4` 搭配 `ASR_MAX_CONCURRENCY=1`。

---

## 3. 下載 SenseVoice-Small INT8 模型

執行下載腳本（會從 GitHub Releases 下載約 1 GB 的 `tar.bz2`，解壓後**只保留 `model.int8.onnx` 與 `tokens.txt`**，自動刪除 FP32 模型與壓縮檔）：

```bash
./scripts/download_model.sh
```

### 下載中斷或失敗時的處理方式

1. **自動續傳**：腳本內部已加上 `curl -C -`，若下載中途斷線，直接重新執行 `./scripts/download_model.sh` 即會從中斷位置續傳。
2. **強制重下**：若壓縮檔已損毀，執行 `./scripts/download_model.sh --force` 會重新下載。
3. **手動下載**：若伺服器連線 GitHub 較慢，可在其他電腦下載：
   ```text
   https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2
   ```
   上傳至伺服器的 `models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2` 後，再執行 `./scripts/download_model.sh` 完成解壓與精簡；或直接手動解壓出兩個檔案放到 `models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/`：
   ```bash
   mkdir -p models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17
   tar -xjf models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2 \
     -C models \
     sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/model.int8.onnx \
     sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/tokens.txt
   ```

---

## 4. 啟動服務與 systemd 常駐設定

### 手動一鍵啟動

```bash
./run.sh
```

`run.sh` 會依序檢查 `ffmpeg`、虛擬環境與模型檔，並以 `--host 127.0.0.1 --port 8000 --workers 1` 啟動 `uvicorn`。

> **為什麼必須固定 `--workers 1`？**  
> 本服務支援在確認畫面「加入詞庫」後不重啟服務立即熱重載 Pipeline。若啟動多個 worker，各個行程記憶體中的詞庫狀態會不同步，導致部分請求仍使用舊詞庫。

啟動後可在伺服器本機驗證健康檢查：

```bash
curl -s http://127.0.0.1:8000/health
```

正常應回傳：

```json
{"status":"ok","ffmpeg":true,"model_loaded":true,"model":"sense-voice-int8-2024-07-17"}
```

### systemd 常駐服務範例（選讀）

將下列內容存為 `/etc/systemd/system/tw-voice-input.service`（請把 `<你的使用者名稱>` 與 `<專案絕對路徑>` 換成 `twstockvm` 上的實際值）：

```ini
[Unit]
Description=TW Voice Input ASR Preprocessor (SenseVoice-Small)
After=network-online.target tailscaled.service
Wants=network-online.target

[Service]
Type=simple
User=<你的使用者名稱>
WorkingDirectory=<專案絕對路徑>
ExecStart=<專案絕對路徑>/run.sh
Restart=on-failure
RestartSec=3
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
```

啟用並啟動常駐服務：

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now tw-voice-input
sudo systemctl status tw-voice-input
```

查看日誌（系統日誌僅記錄音檔大小、長度、耗時與錯誤碼，不記錄任何辨識文字或詞庫內容）：

```bash
journalctl -u tw-voice-input -f
```

---

## 5. 安全前提與網路綁定風險說明

- **預設僅綁定 `127.0.0.1`**：本服務的詞庫寫入／刪除／重載 API（`/api/lexicon/*`）**沒有登入驗證機制**，完全仰賴「只監聽本機回環位址 `127.0.0.1`，並只透過 Tailscale 私有網路提供存取」作為安全邊界。
- **切勿對外公開**：**只要把服務改成對外公開（例如綁定 `0.0.0.0` 且開放防火牆，或誤用 `tailscale funnel`），網際網路上任何人都可以使用您的語音辨識算力並任意修改／刪除您的詞庫。**
- 若您確定只在受信任的內網環境下需要修改綁定位址，可在 `.env` 調整 `HOST=`（仍強烈建議維持 `127.0.0.1` 搭配 `tailscale serve`）。
- **CORS 預設關閉**：前端與 API 同源，預設不開放任何跨來源存取；若確實需要跨來源，請在 `.env` 設定 `ALLOWED_ORIGINS=https://your-origin`（逗號分隔白名單，程式會明確拒絕 `*`）。
- **音訊與日誌隱私**：每次請求的上傳檔與轉出 WAV 皆存於暫存目錄並在 `finally` 中立即刪除；所有後端日誌均不記錄辨識內容與詞庫詞彙。

---

## 6. 手機透過 Tailscale Serve 以 HTTPS 連入

> **重要提醒：絕對不要用 `http://100.x.y.z:8000` 給手機連線！**  
> 現代手機瀏覽器（iOS Safari、Android Chrome）基於安全規範，**只允許在 HTTPS 或 `localhost` 的安全環境下呼叫 `getUserMedia`（麥克風）與剪貼簿 API**。使用 `http://100.x.y.z:8000` 會拿不到麥克風權限，頁面開啟時也會直接跳出 HTTPS 警告橫幅。

### 設定步驟（依據 Tailscale 官方 CLI 文件語法）

1. **在 Tailscale 管理後台啟用 MagicDNS 與 HTTPS Certificates**：
   - 登入 [Tailscale Admin Console](https://login.tailscale.com/admin/dns) → **DNS** 頁面。
   - 開啟 **MagicDNS**。
   - 捲動到底部開啟 **HTTPS Certificates**。
2. **在伺服器（`twstockvm`）啟動 Tailscale Serve 背景代理**：
   ```bash
   sudo tailscale serve --bg 8000
   ```
   - 加上 `--bg` 會寫入持久設定，重開機或重啟 Tailscale 後會自動恢復。
   - 若不想每次加 `sudo`，可執行一次 `sudo tailscale set --operator=$USER`。
   - 第一次執行時若尚未授權 tailnet 使用 Serve，終端會印出一個 `login.tailscale.com` 網址，用瀏覽器開啟並核准即可。
3. **確認代理狀態**：
   ```bash
   tailscale serve status
   ```
   看到 `https://<機器名>.<tailnet>.ts.net (tailnet only)` 代理到 `http://127.0.0.1:8000` 即代表成功（請確認顯示 `tailnet only`，不要誤用公開到網際網路的 `tailscale funnel`）。
4. **手機連線**：
   - 在 iPhone 或 Android 安裝官方 **Tailscale App** 並登入同一個 tailnet。
   - 開啟手機瀏覽器（iOS 用 Safari、Android 用 Chrome），前往：
     ```text
     https://<機器名>.<tailnet>.ts.net
     ```
   - 首次載入時 Tailscale 會向 Let's Encrypt 簽發憑證，可能需要等候數秒，之後便會快取憑證。
5. **停用 Tailscale Serve 的方式**：
   - 僅停用 HTTPS 443 代理：
     ```bash
     sudo tailscale serve --https=443 off
     ```
   - 一次清除此節點所有 Serve 設定：
     ```bash
     sudo tailscale serve reset
     ```

---

## 7. 加到手機主畫面（PWA）

加入主畫面後，可以像原生 App 一樣一鍵全螢幕開啟，免去輸入網址的麻煩。

### iPhone / iPad（Safari）

1. 使用 **Safari** 開啟 `https://<機器名>.<tailnet>.ts.net`。
2. 點擊畫面底部的 **分享按鈕**（方框加向上箭頭）。
3. 往下滑選擇 **「加入主畫面」**。
4. 確認名稱（預設為「語音輸入」），點選右上角 **「新增」**。

### Android（Chrome）

1. 使用 **Chrome** 開啟 `https://<機器名>.<tailnet>.ts.net`。
2. 點擊網址列右上角的 **「⋮」選單**。
3. 點選 **「加到主畫面」**（或 **「安裝應用程式」**）。
4. 依提示點擊 **「安裝」** 即可。

---

## 8. 如何管理與擴充詞庫

本專案採用雙詞庫分工設計：

| 檔案 | 維護方式 | 生效時機 | 是否納入版控 |
|---|---|---|---|
| `lexicon/lexicon.yaml` | 手動編輯（程式只讀不寫，完整保留註解排版） | 呼叫 `POST /api/lexicon/reload` 或重啟服務 | 是 |
| `lexicon/user_lexicon.yaml` | 從手機確認畫面「加入詞庫？」卡片自動寫入，設定頁「我新增的詞」可刪除 | 寫入／刪除後**立即熱重載生效** | 否（已列於 `.gitignore`） |

若兩個檔案出現同一誤辨詞對應不同正確詞，一律以 **`lexicon/lexicon.yaml` 為準**。

### 三種詞庫設定各自什麼時候用？

1. **正確詞（`terms`）— 交給 `PhoneticStep` 同音修正**
   - **適用情境**：2 個字以上的專有名詞，常被辨識成各種同音／近音字（例如加入「天鈺」，就能自動修正「天玉」「添鈺」；加入「麵線」，就能把 OpenCC 轉出的「面線」修回「麵線」）。
   - **英文詞**：像 `foodpanda`、`Uber Eats` 加入 `terms` 後，`LexiconStep` 也會自動正規化大小寫（遵守英文單字邊界）。
2. **明確誤辨對照（`corrections`）— 交給 `LexiconStep` 精準替換**
   - **適用情境**：讀音差異較大、同音比對抓不到的固定誤辨（例如「章魚鴨 → 薑母鴨」、「福芬達 → foodpanda」、「綿線狐 → 麵線糊」），或是特定短詞需要額外搭配 `protect`。
3. **保護詞（`protect`）— 任何步驟都不得改動**
   - **適用情境**：用來擋住誤傷的長詞（例如「叫我主管」保護不被「叫我主 → 教我煮」誤改；「平面線、地面線、表面線」保護不被「面線 → 麵線」誤改）。

### 如何找出誤傷並立即修正？

1. 在確認畫面中，所有被改過的詞都會以醒目底色與底線標示（黃底為詞庫對照、藍底為同音修正），也可展開下方「詳細」查看 `corrections` 清單（含 `from`、`to`、`step`、`start`）。
2. 若發現某個詞被誤改，**直接點一下該標示詞**即可還原成原文。
3. 送出或複製後，系統會跳出反向學習提示：**「要把『{包含上下文的原文}』加入保護詞嗎？」**，確認加入後下次即不會再誤傷。

### 手動編輯 `lexicon/lexicon.yaml` 後立即重載

改完 `lexicon/lexicon.yaml` 後，不需重啟服務重載 ONNX 模型，直接在伺服器本機呼叫：

```bash
curl -s -X POST http://127.0.0.1:8000/api/lexicon/reload
```

若 YAML 格式有誤，API 會回傳明確的繁體中文錯誤（指出檔名、第幾筆、哪個欄位），且原本生效中的管線不會中斷。

---

## 9. 備份與還原詞庫

因為 `lexicon/user_lexicon.yaml` 記錄您個人日常累積的新增詞條，依設計**不納入 git 版控**，建議定期備份並在需要時還原。

### 定期備份（建議）

```bash
mkdir -p ~/backups/tw-voice-input
cp lexicon/user_lexicon.yaml ~/backups/tw-voice-input/user_lexicon.$(date +%Y%m%d).yaml
```

若您同時有客製化 `lexicon/lexicon.yaml`，也可一併複製備份。

### 使用自動備份檔（`.bak`）還原

每次 App 寫入或刪除 `lexicon/user_lexicon.yaml` 之前，系統都會自動保留上一版至 `lexicon/user_lexicon.yaml.bak`。若檔案意外損毀：

```bash
# 1. 檢查備份檔內容是否完整
ls -lh lexicon/user_lexicon.yaml*

# 2. 用 .bak 覆蓋還原
cp lexicon/user_lexicon.yaml.bak lexicon/user_lexicon.yaml

# 3. 立即熱重載使詞庫生效（或重啟服務）
curl -s -X POST http://127.0.0.1:8000/api/lexicon/reload
```

---

## 10. 如何新增或修改 agent

編輯 `static/agents.json` 即可（無需修改任何程式碼）：

```json
{
  "id": "my-agent",
  "name": "顯示名稱",
  "url": "https://example.com/?q={text}",
  "prefill": true,
  "note": "依據官方文件或連結參數慣例說明"
}
```

- `{text}` 會自動以 `encodeURIComponent` 編碼後帶入；若該平台不支援 URL 預填，請設 `"prefill": false` 並填首頁網址。
- 所有 agent 的送出行為皆為**「先複製到剪貼簿，再開啟網址」**，即使手機 App 未吃進 `?q=` 參數，也能直接長按貼上。
- 目前 Claude、ChatGPT、Perplexity 的 `?q=` URL 參數為依據公開文件與社群慣例整理，**手機 App 是否實際吃進 `?q=` 參數建議以您手機實機驗收結果為準**；若任一平台不適用，只需將對應項目的 `"prefill"` 改為 `false` 即可。

---

## 11. 自動化測試與手動驗收

### 執行完整 pytest 測試套件

```bash
source .venv/bin/activate
pytest -v
```

涵蓋詞庫驗證與保護詞、同音修正與效能（<10ms）、管線串接與例外容錯、差異建議、使用者詞庫原子寫入與備份、ffmpeg 多格式轉檔與暫存目錄清理、以及 FastAPI 端到端熱重載測試。

前端模組測試（剪貼簿降級複製與音檔上傳預檢查，需要 Node.js 22.7 以上，不必安裝套件）：

```bash
node --test tests/clipboard.test.mjs tests/audio_upload.test.mjs
```

### 免麥克風測試：透過網頁直接上傳音檔

如果測試裝置沒有麥克風，開啟網頁（本機 `http://127.0.0.1:8000` 或 Tailscale HTTPS）後，可直接點擊錄音按鈕下方的 **「選擇音檔上傳辨識」**，挑選 `m4a`、`mp3`、`wav`、`webm`、`ogg`、`mp4` 或 `aac` 音檔（上限 25 MB，建議 30 秒內短錄音效果最佳），即可完整測試辨識、高亮修正、點擊還原與加入詞庫流程。

### 使用真實模型手動驗收單一音檔（支援 `zh` / `auto` 對照）

使用 `scripts/try_transcribe.sh` 對同一段包含英文詞（例如 `foodpanda`、`Uber Eats`）的錄音分別測試 `zh` 與 `auto`：

```bash
# 以預設中文模式（zh）辨識
./scripts/try_transcribe.sh /path/to/test.m4a --lang zh

# 以自動偵測模式（auto）辨識對照中英夾雜結果
./scripts/try_transcribe.sh /path/to/test.m4a --lang auto
```

腳本會輸出完整的 JSON 結果（包含 `raw_text`、`traditional_text`、`corrected_text`、`corrections`、`timing_ms`）。確認哪個語言模式對您的口音與中英夾雜效果較好後，可於 `.env` 調整 `ASR_LANGUAGE`。

### 手機實機驗收清單

- [ ] 透過 Tailscale HTTPS（`https://<機器名>.<tailnet>.ts.net`）開啟 PWA，完成首次設定（裝置與預設 agent）且可正常錄音辨識。
- [ ] **iOS 上送到 agent 會開啟 App**（確認 Safari 未阻擋同步觸發的開窗／跳轉，且文字已同步複製到剪貼簿）。
- [ ] 實測各 agent（Claude、ChatGPT、Perplexity、LINE）於手機 App 是否實際吃進 `?q=` / `?text=` 預填參數；若某平台未支援，將 `static/agents.json` 中對應的 `prefill` 設為 `false`。
- [ ] 驗證確認畫面手動修改文字後送出，切回頁面會出現「加入詞庫？」卡片；點選還原修正後會出現「加入保護詞？」提示。

---

## 12. 常見問題排除

### 1. iOS / Android 麥克風權限問題
- **開網頁就無法錄音**：先確認網址是 `https://<機器名>.<tailnet>.ts.net`（HTTPS），而非 `http://100.x.y.z:8000`。
- **iOS Safari 權限被拒**：前往手機「設定」→「Safari」→「麥克風」改為「允許」或「詢問」，再重新整理頁面。
- **Android Chrome 權限被拒**：點擊網址列左側的「鎖頭／設定圖示」→「權限」→ 開啟「麥克風」，再重新整理頁面。

### 2. 錄音格式與轉檔失敗（`CONVERT_FAILED` / `UNSUPPORTED_FORMAT`）
- 確認伺服器已安裝 `ffmpeg`（`which ffmpeg`）且支援 `libopus` 與 `aac`（Ubuntu 預設 `ffmpeg` 套件皆已包含）。
- 檢查伺服器 `journalctl -u tw-voice-input` 是否顯示 `ffmpeg 轉檔逾時`；若錄音接近 60 秒且 CPU 繁忙，可調高 `.env` 的 `FFMPEG_TIMEOUT_SEC`（預設 30 秒）。
- 若錄音不到 0.3 秒會回傳 `EMPTY_AUDIO`，請確認點擊開始後有清楚說話再點停止。

### 3. 模型載入失敗（`MODEL_NOT_READY`）或記憶體不足
- 先呼叫 `curl -s http://127.0.0.1:8000/health` 確認 `model_loaded` 是否為 `true`。
- 確認 `models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/` 內有 `model.int8.onnx`（約 228 MB）與 `tokens.txt`；若遺失請重新執行 `./scripts/download_model.sh`。
- 確保使用的是 **INT8** 模型（`model.int8.onnx`），非未量化的 FP32 模型（約 900 MB）；純 CPU 推論 INT8 僅需約 500–700 MB 記憶體。

### 4. 辨識速度太慢，如何調整執行緒數？
- 預設設定為 `ASR_NUM_THREADS=2`、`ASR_MAX_CONCURRENCY=2`（針對 4 核心 CPU 兼顧雙請求併發）。
- 若僅您一人使用，想讓 10 秒錄音壓進 3 秒內，請在 `.env` 調整為：
  ```env
  ASR_NUM_THREADS=4
  ASR_MAX_CONCURRENCY=1
  ```
  改完後重啟服務，再用 `./scripts/try_transcribe.sh` 查看 `timing_ms.inference` 變化。

### 5. 辨識結果不是繁體，或專有名詞沒被修正怎麼檢查？
- 展開前端的「詳細」面板，依序檢查三個階段：
  1. `raw_text` → `traditional_text`：確認 OpenCC `s2twp` 是否運作正常，以及 `warnings` 是否有步驟失敗警告。
  2. `traditional_text` → `corrected_text`：檢查 `corrections` 清單。
  3. 若同音詞沒被 `PhoneticStep` 修正，確認該詞是否 ≥ 2 個字、是否屬於 `PHONETIC_CATEGORIES` 啟用的分類，或是否因為與其他正確詞同音產生歧義（系統會基於安全原則不替換，可在 log 看到 `candidate_count` 記錄；此時改加明確的誤辨對照即可）。

### 6. Tailscale 連不上時的排查方式
1. 在伺服器執行 `tailscale status` 與 `tailscale serve status`，確認本機已連線且 HTTPS 443 代理指向 `http://127.0.0.1:8000`。
2. 在伺服器本機執行 `curl -s http://127.0.0.1:8000/health`，確認 FastAPI 服務本身有正常啟動。
3. 在手機開啟 Tailscale App，確認開關為開啟狀態、登入與伺服器相同的帳號，且能看到 `twstockvm` 在線。
4. 若曾設定過 Tailscale ACL，確認手機裝置被允許存取該節點的 TCP 443 埠。
