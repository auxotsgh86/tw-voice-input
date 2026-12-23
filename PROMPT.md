# 任務：實作「中文語音辨識前置工具」原型

你是一位資深全端工程師。請依照以下規格實作一個「中文語音辨識前置工具」原型。目標是改善手機語音輸入的辨識率，尤其是繁體中文、台灣用語，以及股票與料理專有名詞。

使用流程：手機錄音 → 送到我自己的伺服器辨識 → 回傳繁體中文 → 一鍵送到我選的 agent（Claude、ChatGPT、LINE…），或複製後貼上。

---

## 0. 工作方式（請嚴格遵守）

1. **先給我專案架構與檔案清單，我確認之後才逐檔實作。**
2. 每完成一個模組，說明怎麼測試它（指令＋預期結果）。
3. 遇到模型下載、依賴衝突、`ffmpeg` 轉檔、音訊格式等問題時，要給出具體解法，不要只貼錯誤訊息。
4. 程式碼註解、README、錯誤訊息一律使用**繁體中文（台灣用語）**。
5. **不要省略任何程式碼**，要附上完整清楚的註解。設計上以優雅、強固、好維護為優先。
6. **不要加入我沒要求的功能**，例如帳號系統、付費、雲端同步、統計分析。
7. 規格裡標示「（實作時查證）」的項目，請先查證目前實際可用的做法再寫進去。查不到或不確定的，就採用文件中寫明的保守替代方案，不要猜。

---

## 1. 背景：我遇到的辨識錯誤

| 我說的 | 手機辨識成 |
|---|---|
| 教我煮 | 叫我主 |
| 鴨腿 | 壓腿 |
| 煸薑 | （辨識錯誤） |
| 薑母鴨 | 章魚鴨、江母鴨 |
| 麵線糊 | 綿線狐 |
| 磷酸鹽 | 零酸鹽 |
| foodpanda | 福芬達 |

這些錯誤大多是**同音或近音字**，而且常常**聲調不同**（例如 教/叫、麵/綿）。後處理的設計要針對這個特性。

---

## 2. 技術選型（請照這個做，不要自行替換）

| 項目 | 選擇 | 備註 |
|---|---|---|
| 語音辨識模型 | **SenseVoice-Small**（FunASR 生態，234M） | **不要換成 Whisper** |
| 推論引擎 | **`sherpa-onnx` + INT8 量化模型** | 純 CPU、啟動快、記憶體小、依賴乾淨。不使用 FunASR PyTorch 版，因為要裝 torch，啟動慢、記憶體大 |
| 模型檔 | `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17` | 下載網址：`https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2`（約 1 GB，同時含 FP32 與 INT8）。解壓後**只保留 `model.int8.onnx` 與 `tokens.txt`**，其餘刪除。開啟 ITN（`use_itn=True`），語言設為 `zh` 或 `auto`（實作時評估哪個對中英夾雜較好） |
| 音訊前處理 | `ffmpeg` | 一律轉成 16kHz、單聲道、16-bit PCM WAV（`-ar 16000 -ac 1 -c:a pcm_s16le`），吸收 iOS Safari（mp4/m4a）與 Android Chrome（webm/opus）的格式差異。要設定轉檔逾時 |
| 後端 | Python + FastAPI + uvicorn | |
| 前端 | 單頁 PWA（原生 HTML/CSS/JS，不使用框架與建置工具） | 由 FastAPI 以靜態檔提供，與 API **同源** |
| 繁體轉換 | OpenCC `s2twp` | 使用 PyPI 的 `opencc` 套件 |
| 拼音比對 | `pypinyin` | 用於同音修正步驟 |
| 部署 | 我自己的 Linux 伺服器 `twstockvm`，透過 **Tailscale 私有網路**存取，不公開到網際網路 | 預設環境：Ubuntu 24.04、Python 3.12、4 核心 CPU、無 GPU |

**已知事實（設計時要考慮）：** sherpa-onnx 的 SenseVoice 是 CTC 模型，**不支援熱詞加權**。專有名詞只能靠辨識後的後處理修正，所以第 4 節的管線是本專案的核心。

**版本參考**（2026-12 查到的 PyPI 最新版，請確認與 Python 3.12 相容後固定版本）：sherpa-onnx 2.0.4、fastapi 0.168.3、uvicorn 0.58.0、opencc 1.4.2、python-multipart 0.0.37、pyyaml 6.0.5、numpy 2.5.5、soundfile 0.14.0。

---

## 3. 系統架構

```
手機瀏覽器 (PWA)
  │ MediaRecorder 錄音（iOS → audio/mp4、Android → audio/webm;codecs=opus）
  │ HTTPS（tailscale serve 自動簽發的 *.ts.net 憑證）
  ▼
tailscale serve ──反向代理──▶ 127.0.0.1:8000  FastAPI（uvicorn）
                                 │
  POST /api/transcribe           ├─ 1. 驗證：大小 ≤ 25MB、副檔名白名單、MIME 白名單
                                 ├─ 2. 寫入 tempfile.TemporaryDirectory
                                 ├─ 3. ffmpeg 轉 16kHz/mono/s16 WAV（有逾時，失敗就回 CONVERT_FAILED）
                                 ├─ 4. sherpa-onnx 推論（丟到 thread pool 跑，用 Semaphore 限制同時推論數）
                                 ├─ 5. 後處理 Pipeline：
                                 │      OpenCCStep(s2twp) → LexiconStep → PhoneticStep
                                 │      （預留：未來插入 LLMRefineStep）
                                 └─ 6. finally：刪除整個暫存目錄（原始上傳檔＋WAV），成功失敗都刪
```

- 模型在 FastAPI 的 `lifespan` 啟動時載入一次。載入失敗時服務照樣啟動，但 `/health` 回報 `degraded`，`/api/transcribe` 回 `MODEL_NOT_READY`。
- ASR 引擎要抽象成介面（例如 `ASREngine` Protocol，提供 `transcribe(samples, sample_rate) -> ASRResult`）。這樣測試可以注入假引擎，不需要真的模型也能跑 API 測試。

---

## 4. 後處理管線（核心，請特別注意設計品質）

### 4.1 管線介面

- 定義 `PostProcessor` 介面：每一步接收文字，回傳 `StepResult`，內容包含 `text`（處理後文字）與 `corrections: list[Correction]`（改了哪些詞，每筆記錄 `from`、`to`、`step`、`start` 位置）。
- `Pipeline` 依序執行各步驟，並保留每一步的中間結果。API 的 `traditional_text` 就是取自這些中間結果。
- 各步驟由設定檔組裝（`build_pipeline(config)`）。未來要插入本機小 LLM 做語意潤飾時，只要新增一個 `PostProcessor` 實作並加進設定，**既有程式不用改**。
- 任何一步發生例外時，不能讓整個請求失敗：記錄 log，跳過這一步並沿用上一步的文字，同時在回應裡標註（例如 `warnings` 欄位）。

### 4.2 OpenCCStep

- `s2twp`：簡體轉繁體並套用台灣用語。
- 它必須排在詞庫步驟**之前**。這樣詞庫只要寫繁體，也不會發生詞庫修正好的詞被 OpenCC 再轉掉的情況。

### 4.3 LexiconStep（明確的誤辨對照）

- 詞庫分成**兩個檔案**，啟動時合併載入並驗證格式。格式錯誤時，要用中文指出是哪個檔案、第幾筆、哪個欄位有問題。
  - `lexicon/lexicon.yaml`：**我手動維護**，程式只讀不寫，以免檔案裡的註解和排版被覆蓋。
  - `lexicon/user_lexicon.yaml`：**由 App 寫入**，存放從確認畫面「加入詞庫」新增的項目（見 4.6）。檔案不存在時視為空的。
  - 兩個檔案衝突時（例如同一個誤辨詞對到不同的正確詞），以 `lexicon.yaml` 為準，並在 log 裡警告。
- **替換演算法**：把所有誤辨詞與保護詞編成**一個 regex**，依長度由長到短排列，**單次掃描**完成替換：
  - 比對到誤辨詞 → 換成正確詞。
  - 比對到保護詞 → 維持原樣（保護詞比誤辨詞長時，會先被比對到，以此擋住誤傷）。
  - 單次掃描可以避免連鎖替換（A→B 換完後，B 又被換成 C）。
- 英文詞不分大小寫比對（例如 `Foodpanda`、`FOODPANDA` 都正規化成 `foodpanda`）。英文比對要注意字詞邊界，避免改到其他英文單字的中間。
- 所有替換都要寫進 `corrections`。

### 4.4 PhoneticStep（同音自動修正）

目的：使用者只要把**正確詞**加進詞庫，「天玉」「添鈺」這類同音誤辨就能自動修成「天鈺」，不必一筆一筆窮舉誤辨對照。

- 用 `pypinyin` 把詞庫中每個正確詞（**只限 2 個字以上**）轉成拼音序列，建立索引。
- 對辨識文字做滑動視窗比對：視窗內的文字與某個正確詞**字數相同、拼音相同**，而且不是該詞本身時，就替換成該詞。
- **預設忽略聲調**（因為「教/叫」「麵/綿」這類錯誤聲調不同），但要能從設定改成比對聲調。
- 多音字：比對時視窗內每個字的可能讀音都要列入考慮（`heteronym=True`），任一組合相符就算命中。
- 保護機制：
  1. 保護詞與詞庫裡其他正確詞所在的區段不替換。已經被 LexiconStep 修正過的區段也不再動。
  2. 可以在設定檔限定只對某些分類生效（預設：股票、料理、日常全部生效）。
  3. 同一個視窗同時符合多個正確詞時，**不替換**，並記錄到 log。寧可不改，也不要改錯。
- 所有替換都要寫進 `corrections`（`step` 標示 `phonetic`），方便我檢查有沒有誤傷。
- 效能：詞庫索引在啟動時建好，單句處理時間要在 10ms 以內。

### 4.5 初始詞庫內容（`lexicon/lexicon.yaml`）

檔案開頭要用註解說明格式與新增方式。建議結構：

```yaml
# 正確詞（PhoneticStep 會用這些詞做同音比對）
terms:
  stock:   [天鈺, 視陽, 儒鴻, 精誠, 聯發科, 台積電, 月線, 季線, 乖離, 停損, 試單, 上車, 觀察中]
  cooking: [薑母鴨, 薑母雞, 鴨腿, 雞腿, 煸薑, 麻油, 米酒, 米血, 高麗菜, 麵線糊, 磷酸鹽, 蛤蜊, 教我煮]
  daily:   [foodpanda, Uber Eats, 星巴克, 路易莎, 買一送一, 內湖, 冬至, 湯圓]

# 明確的誤辨對照（LexiconStep）
corrections:
  - { wrong: 章魚鴨, right: 薑母鴨 }
  - { wrong: 江母鴨, right: 薑母鴨 }
  - { wrong: 壓腿,   right: 鴨腿 }
  - { wrong: 零酸鹽, right: 磷酸鹽 }
  - { wrong: 福芬達, right: foodpanda }
  - { wrong: 綿線狐, right: 麵線糊 }
  - wrong: 叫我主
    right: 教我煮
    protect: [叫我主管, 叫我主任, 叫我主持, 叫我主人, 叫我主動]

# 全域保護詞：任何步驟都不能改動
protect: []
```

（上面只是建議格式。如果你有更好維護的結構可以調整，但必須保留「正確詞」「誤辨對照」「保護詞」三種概念，並在架構確認階段說明理由。）

---

### 4.6 從使用者修改學習（加入詞庫提示）

目的：使用者在確認畫面手動改掉的字，就是最真實的誤辨資料。要讓詞庫**邊用邊長大**，而且新增的每一筆都經過使用者同意。

**流程**

1. 使用者在確認畫面修改文字後，按下「送到 agent」或「複製」。**送出不能被擋住或延遲**：先完成送出，再處理詞庫建議。
2. 前端把「修正後的原始結果」（`corrected_text`）和「使用者送出的版本」送到 `POST /api/lexicon/suggest`，由後端比對差異，產生建議清單。
3. 有建議時，前端顯示「加入詞庫？」卡片。因為送出後通常會跳到其他 App，卡片要能**在使用者回到頁面時才出現**：待處理的建議先存在 `localStorage`，偵測到 `visibilitychange` 時再顯示。
4. 每一筆建議都讓使用者選擇：
   - **加入誤辨對照**（例如 `叫我主 → 教我煮`）。誤辨詞和正確詞欄位都可以先修改再存。
   - **只把正確詞加入正確詞清單**，並選擇分類（股票／料理／日常／其他）。這一筆之後由 PhoneticStep 負責同音比對。
   - **略過**。
   - **不再提示這組修改**：記在 `localStorage`，以後遇到相同的修改就不再出現建議。
5. 使用者確認後，呼叫 `POST /api/lexicon/entries` 寫入 `user_lexicon.yaml`，並**立即生效**，不必重新啟動服務。

**差異比對規則（後端用 `difflib.SequenceMatcher` 實作，邏輯要寫在獨立模組裡方便測試）**

- 以字為單位比對。中間只隔 2 個字以內的相鄰差異要合併成一段，例如「叫我主」→「教我煮」要合併成一組，而不是拆成「叫→教」「主→煮」兩組。
- 差異段太短（例如只有 1 個字）時，往前後延伸到至少 2 個字，讓詞有上下文，降低誤傷。使用者可以在卡片上再調整範圍。
- **不產生建議**的情況：
  - 只有新增或刪除文字，沒有「替換」。
  - 單一差異段超過 8 個字（比較像是改寫，不是誤辨）。
  - 只差標點、空白或英文大小寫。
  - 誤辨詞其實是詞庫裡的正確詞，或是保護詞。
- 一次最多回傳 5 組建議。

**反向學習：使用者還原了修正（誤傷）**

- 使用者在確認畫面點了標示的詞、把修正還原成原文時，代表這次修正是**誤傷**。這時也要提示：「要把『{包含上下文的原文}』加入保護詞嗎？」例如還原了「叫我主管」裡的修正，就建議把「叫我主管」加入保護詞。
- 使用者確認後，用同一支 `POST /api/lexicon/entries` 寫入保護詞。

**寫入與生效（後端）**

- 寫入前要驗證：
  - 各欄位長度 1–20 字，不能有換行或控制字元。
  - 誤辨詞和正確詞不能相同。
  - 誤辨詞不能是既有的正確詞或保護詞。
  - 跟既有項目衝突時，回傳 `LEXICON_CONFLICT`，並說明是跟哪一筆衝突。
- **原子寫入**：先寫暫存檔，再用 `os.replace` 取代正式檔。寫入前先保留一份備份（`user_lexicon.yaml.bak`）。
- 寫入要用鎖（`asyncio.Lock`）保護，避免同時寫入造成檔案損毀。
- **熱重載**：寫入成功後，重新建立整條 Pipeline，再以**替換參考**的方式切換（建好新的才換掉舊的）。正在處理中的請求繼續用舊的 Pipeline，不受影響。
- 服務以**單一 worker** 執行（`run.sh` 要寫死 `--workers 1`，並在註解說明原因：多個 worker 的話，各自記憶體裡的詞庫會不同步）。
- `lexicon.yaml` 是手動編輯的，改完仍需要重新啟動。也可以另外提供 `POST /api/lexicon/reload` 讓它重新載入，二選一，請在架構確認時說明你的選擇。

**管理（避免加錯了收不回來）**

- 設定頁要有一個「我新增的詞」清單，列出 `user_lexicon.yaml` 的所有項目，每一筆都可以刪除。
- 只管理 App 寫入的項目，`lexicon.yaml` 不在這裡顯示，也不能從這裡修改。

---

## 5. 後端 API

### `POST /api/transcribe`

- multipart/form-data，欄位名稱 `audio`。
- 成功時回傳：

```json
{
  "raw_text": "我想吃章鱼鸭，面线不要加零酸盐",
  "traditional_text": "我想吃章魚鴨，麵線不要加零酸鹽",
  "corrected_text": "我想吃薑母鴨，麵線不要加磷酸鹽",
  "corrections": [
    {"from": "章魚鴨", "to": "薑母鴨", "step": "lexicon", "start": 3},
    {"from": "零酸鹽", "to": "磷酸鹽", "step": "lexicon", "start": 12}
  ],
  "language": "zh",
  "audio_duration_sec": 4.2,
  "timing_ms": {"convert": 85, "inference": 310, "postprocess": 2, "total": 402},
  "warnings": []
}
```

- 錯誤時一律回傳 `{"error": {"code": "...", "message": "給使用者看的中文訊息"}}`：

| code | HTTP | 情境 |
|---|---|---|
| `FILE_TOO_LARGE` | 413 | 超過上限（預設 25MB） |
| `UNSUPPORTED_FORMAT` | 415 | 副檔名或 MIME 不在白名單 |
| `EMPTY_AUDIO` | 422 | 沒有音訊或錄音太短（例如不到 0.3 秒） |
| `CONVERT_FAILED` | 422 | ffmpeg 轉檔失敗或逾時 |
| `MODEL_NOT_READY` | 503 | 模型沒有載入成功 |
| `INTERNAL_ERROR` | 500 | 其他未預期的錯誤（不要把 stack trace 回傳給前端，只寫進 log） |

- 副檔名與 MIME 白名單至少包含：webm、mp4、m4a、ogg、wav、aac、mpeg/mp3。MIME 要容忍帶參數的寫法（例如 `audio/webm;codecs=opus`）。
- 上傳檔要**邊讀邊計算大小**，超過上限立刻中止，不要先把整個檔案讀進記憶體。

### `GET /health`

```json
{"status": "ok", "ffmpeg": true, "model_loaded": true, "model": "sense-voice-int8-2024-07-17"}
```

只要有任何一項不正常，`status` 就是 `degraded`，HTTP 仍回 200（方便監控工具判讀）。

### 詞庫學習相關 API（見 4.6）

| 方法與路徑 | 用途 | 請求 | 回應 |
|---|---|---|---|
| `POST /api/lexicon/suggest` | 比對差異，產生建議 | `{"original": "...", "edited": "..."}`（各最多 500 字） | `{"suggestions": [{"wrong": "叫我主", "right": "教我煮", "kind": "correction"}]}`；還原修正的情況則回 `"kind": "protect"` |
| `POST /api/lexicon/entries` | 新增一筆並立即生效 | `{"type": "correction", "wrong": "叫我主", "right": "教我煮"}`，或 `{"type": "term", "term": "天鈺", "category": "stock"}`，或 `{"type": "protect", "phrase": "叫我主管"}` | 新增的項目（含系統產生的 `id`） |
| `GET /api/lexicon/entries` | 列出 App 新增過的項目 | — | `{"entries": [...]}` |
| `DELETE /api/lexicon/entries/{id}` | 刪除一筆並立即生效 | — | `204` |

新增的錯誤碼：

| code | HTTP | 情境 |
|---|---|---|
| `INVALID_ENTRY` | 422 | 欄位驗證失敗（長度、空白、控制字元、誤辨詞和正確詞相同等） |
| `LEXICON_CONFLICT` | 409 | 跟既有的詞庫項目衝突，訊息要說明是跟哪一筆衝突 |
| `ENTRY_NOT_FOUND` | 404 | 要刪除的項目不存在 |
| `LEXICON_WRITE_FAILED` | 500 | 寫檔失敗（此時原本的檔案和目前生效的詞庫都要維持不變） |

---

## 6. 前端 PWA

### 6.1 首次設定（第一次開啟時顯示，之後可從右上角齒輪重新設定）

- **裝置**：iPhone/iPad 或 Android。依 User-Agent 自動偵測並預選，使用者可以手動改。
  - 裝置設定影響三件事：錄音格式的優先順序（iOS 優先 `audio/mp4`，Android 優先 `audio/webm;codecs=opus`）、麥克風被拒時顯示的教學內容、設定頁的說明。
  - 最後實際使用的錄音格式，一律以 `MediaRecorder.isTypeSupported()` 檢查結果為準，**不能因為裝置選錯就錄不了音**。
- **送出目標 agent**：從 `static/agents.json` 讀取清單，讓使用者選一個預設目標。
- 設定存在 `localStorage`。

### 6.2 agent 清單（`static/agents.json`）

```json
[
  {"id": "claude",     "name": "Claude",     "url": "（實作時查證）", "prefill": true},
  {"id": "chatgpt",    "name": "ChatGPT",    "url": "（實作時查證）", "prefill": true},
  {"id": "gemini",     "name": "Gemini",     "url": "https://gemini.google.com/app", "prefill": false},
  {"id": "perplexity", "name": "Perplexity", "url": "（實作時查證）", "prefill": true},
  {"id": "line",       "name": "LINE",       "url": "https://line.me/R/share?text={text}", "prefill": true},
  {"id": "copy",       "name": "只複製",      "url": null}
]
```

- `{text}` 代表要帶入的文字，替換時要用 `encodeURIComponent` 編碼。
- 各 agent 的網址：請查證目前官方或實際可用的帶入文字格式（例如 Claude、ChatGPT、Perplexity 的 `?q=` 參數，以及 LINE 的 `line.me/R/share?text=`）。**查證不到或不確定的，一律設成 `prefill: false`，只開啟首頁。**
- **送出行為一律是「先複製到剪貼簿，再開啟網址」**。即使 App 沒有吃到帶入的文字，使用者也只要貼上就好，絕對不需要重打。
- 新增或修改 agent 只需要編輯這個 JSON，不必改程式。

### 6.3 主畫面

- **錄音**：點一下開始，再點一下停止，停止後**自動送出辨識**。錄音中要有明顯的狀態提示（例如計時與動畫）。錄音上限 60 秒，時間到自動停止並送出。
- **流程是「錄完 → 先確認 → 再送出」**：辨識完成後**絕對不能自動送到 agent**，一定要等使用者確認。本次不做邊講邊出字的串流辨識。
- **結果區（確認畫面）**：
  - 用大字、**可以直接編輯**的文字框顯示 `corrected_text`，錯的字點一下就能改。
  - 被詞庫或同音修正**改過的詞要醒目標示**（例如底線或底色），方便一眼檢查有沒有改錯。點一下標示的詞，可以還原成修正前的原文。
  - 下方有三個按鈕：
    - 「送到 {目前 agent}」：送出的是**文字框目前的內容**（包含使用者手動修改過的部分）。旁邊可以臨時切換這一次要送到哪個 agent，但不改變預設值。
    - 「複製」。
    - 「重錄」：清掉目前結果，重新錄音。
- 可以展開「詳細」，查看 `raw_text`、`traditional_text`、`corrections`（修正了哪些詞）與耗時。
- **加入詞庫提示**：送出或複製後，如果使用者有修改過文字，或還原過標示的修正，就依 4.6 的規則顯示「加入詞庫？」卡片。卡片不能擋住送出動作，也要能一鍵關閉。
- **歷史紀錄**：保留最近 20 筆，存在 `localStorage`。點一下就能複製或重新送出，也要能清除全部紀錄。
- 手機優先的版面，按鈕要夠大，方便單手操作。

### 6.4 錯誤處理（顯示清楚的中文訊息，絕對不能白畫面）

| 情境 | 處理方式 |
|---|---|
| 不是 HTTPS（`window.isSecureContext === false`） | 一開啟就提示要改用 `https://<機器名>.<tailnet>.ts.net` 網址，並說明原因 |
| 麥克風權限被拒 | 依裝置顯示對應教學（iOS：設定 → Safari → 麥克風；Android：Chrome 網址列鎖頭 → 權限） |
| 瀏覽器不支援 MediaRecorder | 提示更新瀏覽器或改用 Safari/Chrome |
| 網路失敗、逾時 | 提示檢查 Tailscale 是否已連線，並提供「重送」按鈕（重送時沿用剛才錄好的音訊，不用重錄） |
| 後端回傳錯誤碼 | 顯示後端提供的中文 `message` |
| 剪貼簿寫入失敗 | 改成全選文字，提示使用者手動複製 |

### 6.5 PWA

- `manifest.webmanifest` 與圖示（192、512，以及 `apple-touch-icon`）。
- `sw.js` **只快取靜態檔，絕不快取 `/api/` 與 `/health`**。

---

## 7. 安全與隱私

- 服務預設**只綁定 `127.0.0.1`**，再用 `tailscale serve` 對 Tailscale 私有網路提供 HTTPS。**不要預設 `0.0.0.0`。** README 要說明如果改成綁定其他位址會有什麼風險，以及怎麼改。
- 程式碼與前端**不能出現任何 token 或密碼**。所有設定都用環境變數，並提供 `.env.example`。
- **音訊不留存**：上傳的原始檔與 ffmpeg 轉出的 WAV，都放在 `tempfile.TemporaryDirectory` 裡，請求結束時**無論成功或失敗都要立即刪除**。log 裡**不要記錄辨識出的文字內容**，只記錄長度、耗時、錯誤碼。
- 上傳大小上限 25MB（可用環境變數調整），並驗證副檔名與 MIME。
- **寫入詞庫的 API 沒有登入機制**，只靠「服務只綁 127.0.0.1，並且只透過 Tailscale 私有網路提供」來保護。README 要明確寫出這個前提：**只要改成對外公開，任何人都能改你的詞庫**。所有寫入都要做輸入驗證，而且只能寫到 `lexicon/user_lexicon.yaml` 這一個固定路徑，路徑不能由請求參數決定。
- `user_lexicon.yaml` 只存詞，不存原始句子或錄音。
- CORS：前端與 API 同源，所以預設**不開放任何跨來源存取**。需要時可以用環境變數 `ALLOWED_ORIGINS`（逗號分隔）設定白名單，**禁止使用 `*`**。
- ffmpeg 要用參數陣列呼叫（`asyncio.create_subprocess_exec`），**不要經過 shell**。暫存檔名要由程式產生，**不要使用使用者上傳的檔名**。

---

## 8. 交付內容

### 8.1 建議的目錄結構（可以調整，但要在架構確認階段說明）

```
雲端語音辨識/
├── README.md
├── requirements.txt          # 執行期依賴，固定版本
├── requirements-dev.txt      # pytest、httpx
├── run.sh                    # 一鍵啟動：檢查 ffmpeg、模型、venv，再啟動 uvicorn（綁定 127.0.0.1）
├── .env.example
├── .gitignore                # 排除 models/、.venv/、.env、__pycache__
├── scripts/
│   └── download_model.sh     # 下載、解壓模型，只保留 int8 與 tokens，並檢查檔案
├── app/
│   ├── __init__.py
│   ├── main.py               # FastAPI 組裝：lifespan、路由、CORS、靜態檔、例外處理
│   ├── config.py             # 讀取環境變數設定
│   ├── errors.py             # 錯誤碼、中文訊息、HTTP 狀態碼
│   ├── schemas.py            # Pydantic 回應模型
│   ├── audio.py              # 上傳驗證、ffmpeg 轉檔、暫存目錄管理
│   ├── asr.py                # ASREngine 介面 + SherpaSenseVoiceEngine
│   ├── lexicon_store.py      # user_lexicon.yaml 的讀寫：驗證、衝突檢查、原子寫入、備份
│   ├── suggest.py            # 差異比對，產生加入詞庫的建議
│   ├── pipeline_holder.py    # 持有目前生效的 Pipeline，負責熱重載與切換
│   └── postprocess/
│       ├── __init__.py       # build_pipeline()
│       ├── base.py           # PostProcessor、Pipeline、StepResult、Correction
│       ├── opencc_step.py
│       ├── lexicon.py        # 詞庫載入與驗證 + LexiconStep
│       └── phonetic.py       # PhoneticStep
├── lexicon/
│   ├── lexicon.yaml          # 手動維護（程式只讀）
│   └── user_lexicon.yaml     # App 寫入（加進 .gitignore，或由使用者決定要不要納入版控）
├── static/
│   ├── index.html
│   ├── style.css
│   ├── app.js                # 錄音、上傳、結果、歷史紀錄、錯誤處理
│   ├── settings.js           # 首次設定、裝置偵測、設定存取、「我新增的詞」管理
│   ├── learn.js              # 加入詞庫提示卡片：建議取得、待處理佇列、送出新增
│   ├── agents.json
│   ├── manifest.webmanifest
│   ├── sw.js
│   └── icons/
└── tests/
    ├── conftest.py           # 假的 ASR 引擎
    ├── test_lexicon.py
    ├── test_phonetic.py
    ├── test_pipeline.py
    ├── test_suggest.py
    ├── test_lexicon_store.py
    ├── test_audio.py
    └── test_api.py
```

### 8.2 README.md 必須包含

1. 系統依賴安裝（含 `ffmpeg`，以 Ubuntu 為例）。
2. Python 虛擬環境建立與依賴安裝。
3. 模型下載（`scripts/download_model.sh`）。也要說明下載中斷或失敗時，怎麼續傳或手動下載。
4. 啟動指令（`./run.sh`）與 systemd 常駐服務範例（選讀）。
5. **手機透過 Tailscale Serve 以 HTTPS 連入的步驟**：
   - 在 Tailscale 管理後台啟用 MagicDNS 與 HTTPS Certificates。
   - 執行 `tailscale serve --bg 8000`，用 `tailscale serve status` 確認，停用方式也要寫。
   - 手機安裝 Tailscale App 並登入同一個 tailnet，然後開啟 `https://<機器名>.<tailnet>.ts.net`。
   - **明確說明不要用 `http://100.x.y.z:8000` 給手機連**：因為手機瀏覽器只允許在 HTTPS 或 localhost 下呼叫 `getUserMedia`，用 HTTP 會拿不到麥克風權限。
   - `tailscale serve` 的指令語法如果因版本而不同，請查證最新用法（實作時查證）。
6. 加到手機主畫面（iOS Safari、Android Chrome 各自的步驟）。
7. **如何新增詞庫**：三種設定各自什麼時候用（正確詞、誤辨對照、保護詞），怎麼從 `corrections` 欄位找出誤傷；手動編輯 `lexicon.yaml` 和從確認畫面「加入詞庫」有什麼差別；`user_lexicon.yaml` 損毀時怎麼用 `.bak` 還原。
8. 如何新增或修改 agent（編輯 `agents.json`）。
9. 常見問題排除：
   - iOS / Android 麥克風權限問題。
   - 錄音格式與轉檔失敗。
   - 模型載入失敗、記憶體不足。
   - 辨識很慢時怎麼調整執行緒數。
   - 辨識結果不是繁體、專有名詞沒被修正時，怎麼檢查。
   - Tailscale 連不上時的排查方式。

### 8.3 測試（pytest）

- `test_lexicon.py`：每一條誤辨對照都要測；長詞優先；不連鎖替換；英文不分大小寫且有字詞邊界；**保護詞生效**（「叫我主管來一下」不被修改，「叫我主一道菜」被修成「教我煮一道菜」）；詞庫格式錯誤時，錯誤訊息要指出是第幾筆、哪個欄位。
- `test_phonetic.py`：同音修正生效（例如「天玉守住月線」→「天鈺守住月線」）；忽略聲調的比對生效；單字詞不參與比對；正確詞本身不會被動到；一個視窗同時命中多個正確詞時不替換；保護詞生效。
- `test_pipeline.py`：OpenCC 加上詞庫的完整串接，用驗收句測試（例如輸入簡體的誤辨句，輸出正確的繁體）；某一步拋出例外時，管線會跳過該步並寫入 `warnings`。
- `test_audio.py`：用 ffmpeg 即時產生測試音檔（webm/opus、mp4/aac、ogg），測試轉檔結果是 16kHz/mono/s16；副檔名、MIME、大小驗證；**轉檔成功與失敗後，暫存目錄都已刪除**。
- `test_suggest.py`：「叫我主」→「教我煮」合併成一組建議；只差標點或大小寫時不建議；只新增或刪除文字時不建議；超過 8 個字的改寫不建議；單字差異會往前後延伸；誤辨詞是正確詞或保護詞時不建議；最多 5 組。
- `test_lexicon_store.py`：新增、刪除、衝突偵測、各種驗證錯誤；寫入失敗時原本的檔案不變；備份檔有產生；檔案不存在時視為空的。
- `test_api.py`：`/health` 正常與 degraded 兩種情況；`/api/transcribe` 使用假引擎跑完整流程；各種錯誤碼的格式；**新增一筆誤辨對照後，下一次 `/api/transcribe` 馬上套用這筆修正**（熱重載）；刪除之後不再套用。
- 另外提供一個**手動驗收腳本**（例如 `scripts/try_transcribe.sh <音檔>`），用真的模型對單一音檔做辨識，並印出完整的 JSON。

---

## 9. 驗收標準

1. 手機透過 Tailscale Serve（HTTPS）開啟網頁，完成首次設定（選裝置、選 agent）之後，能錄音、自動送出、看到繁體中文結果、一鍵複製，以及一鍵送到選定的 agent（包含 LINE）。
2. iOS Safari 與 Android Chrome 錄出的音訊格式，都能正確轉檔與辨識。
3. 說「我想吃薑母鴨，麵線不要加磷酸鹽」，關鍵詞直接辨識正確，或經過詞庫修正後正確。
4. 說「天鈺守住一百八十二元，停損月線」，股票專有名詞正確（ITN 開啟時，金額可能輸出成「182元」，這是可以接受的）。
5. 說「教我煮薑母鴨」，得到正確結果；說「叫我主管過來」，**不會**被改成「教我煮管過來」。
6. 只用 CPU 就能運作。10 秒錄音的辨識時間（轉檔加推論，不含網路）目標在 **3 秒內**。
7. 錄音檔與轉檔暫存檔在請求結束後立即刪除，log 裡沒有辨識內容。
8. 所有錯誤情境都顯示中文訊息，不會出現白畫面。
9. 在確認畫面把「叫我主」改成「教我煮」並送出，回到頁面時出現「加入詞庫？」卡片；確認加入後，不必重新啟動服務，下一次說同樣的話就會自動修正。在「我新增的詞」裡刪掉這一筆後，就不再修正。
10. 在確認畫面還原一個被誤改的詞，會出現「加入保護詞？」的提示，確認之後同樣的句子不會再被改。
11. `pytest` 全部通過。

---

## 10. 本次不做（但架構要預留）

- **上下文打分修正（第二階段方向，取代原本的「本機小 LLM 語意潤飾」）**

  **要解決的問題**：規則式修正只看幾個字，分不出需要上下文才能判斷的情況。例如「天雨守住 182 元」放在股票的上下文裡，應該是「天鈺」。

  **先講清楚它的極限**：如果兩個版本都通順，例如「媽媽**叫**我煮飯」和「嬤嬤**教**我煮飯」，上下文也分不出來，只有聲音裡的聲調能分辨。這種情況**一律維持原句**，交給使用者在確認畫面修改。也因為這樣，同音修正要**比對聲調**，不能丟掉聲調資訊。

  **做法：先產生候選，再打分數。禁止讓模型自由改寫句子。**

  1. **產生候選**：找出句子裡和詞庫正確詞同音（含聲調相近）的片段，替換後產生少量候選句，原句本身也一定是候選之一。候選數量要設上限。
  2. **打分數**：用語言模型評估每個候選句的自然程度（例如句子的對數機率，或錯字校正模型的信心值）。
  3. **保守替換**：只有最佳候選的分數比原句高出一定門檻時才替換，門檻可以設定；差距不大就維持原句。所有替換照樣寫進 `corrections`（`step` 標示 `context`）。

  **打分模型的候選**（要用真實資料評估後再選）：

  | 做法 | 例子 | CPU 延遲 | 備註 |
  |---|---|---|---|
  | n-gram 語言模型 | KenLM；千秋輸入法的選字引擎也屬於這一類 | 毫秒級 | 需要準備繁體語料來訓練 |
  | 中文錯字校正模型（CSC） | MacBERT4CSC（約 1 億參數），或 pycorrector 套件 | 數十毫秒 | 最貼近「同音錯字」這個問題；多半用簡體訓練，要搭配 OpenCC 轉換 |
  | 本機小 LLM | Qwen 1.5B～3B 量化版 | 約 1～3 秒 | 最懂語意，但會吃掉大部分的延遲預算；**只能用來打分數，不能改寫** |

  **啟動條件**：先部署第一階段，透過「加入詞庫」功能累積 **SenseVoice 實際辨識錯誤**的例子（不是手機內建語音輸入的錯誤），確認剩下的錯誤大多屬於「不通順、看上下文能判斷」的類型，才開始做這一步。

  **本次要預留的架構**：
  - `PostProcessor` 介面要能支援這種步驟：它需要讀取完整句子、詞庫和前面步驟鎖定的區段，最後只修改少數片段。
  - 管線要能設定每一步的逾時。打分步驟超時就跳過，沿用前一步的結果並寫入 `warnings`，不能拖垮整個請求。
  - 詞庫的拼音索引要能讓其他步驟共用，不要每一步各自建一次。
- **千秋輸入法（ChiaKey）整句選字校正實驗**（可視為上面 n-gram 打分做法的一種實作）：ChiaKey 是 BSD-3 授權的開源注音輸入法（`github.com/chiakich/ChiaKey`），它的核心可以在 Linux 上以 CMake 編譯，並附有 `chiakey-commit` 工具（從 stdin 讀入大千鍵位，輸出整句選字結果）。未來可能做成一個選用的 `ChiaKeyStep`：誤辨文字 → 注音 → 大千鍵位 → chiakey-commit。**本次不要實作**，只要管線設計能讓它日後無痛插入。
- 帳號、付費、雲端同步、使用統計：**都不要做**。
