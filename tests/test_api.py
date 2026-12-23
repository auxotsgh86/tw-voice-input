"""FastAPI 端到端 API 與熱重載整合測試（tests/test_api.py）。"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import AppConfig
from app.main import create_app
from tests.conftest import FakeASREngine


def test_health_ok_and_degraded(isolated_config: AppConfig) -> None:
    """驗證 /health 在模型正常時回傳 ok，模型未載入時回傳 degraded（HTTP 皆為 200）。"""
    ok_app = create_app(config=isolated_config, asr_engine=FakeASREngine(ready=True))
    with TestClient(ok_app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["ffmpeg"] is True
        assert body["model_loaded"] is True
        assert body["model"] == "fake-sense-voice-int8"

    degraded_app = create_app(config=isolated_config, asr_engine=FakeASREngine(ready=False))
    with TestClient(degraded_app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["model_loaded"] is False


def test_transcribe_full_flow_and_privacy_logs(
    isolated_config: AppConfig,
    sample_wav_bytes: bytes,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """驗證 /api/transcribe 完整回應格式，且所有 log 不記錄任何辨識文字內容。"""
    fake_engine = FakeASREngine(text="我想吃章鱼鸭，面线不要加零酸盐", language="zh")
    application = create_app(config=isolated_config, asr_engine=fake_engine)

    with caplog.at_level(logging.INFO):
        with TestClient(application) as client:
            resp = client.post(
                "/api/transcribe",
                files={"audio": ("voice.wav", sample_wav_bytes, "audio/wav")},
            )

    assert resp.status_code == 200
    data = resp.json()
    assert data["raw_text"] == "我想吃章鱼鸭，面线不要加零酸盐"
    assert data["traditional_text"] == "我想吃章魚鴨，面線不要加零酸鹽"
    assert data["corrected_text"] == "我想吃薑母鴨，麵線不要加磷酸鹽"
    assert data["language"] == "zh"
    assert data["audio_duration_sec"] >= 0.4
    assert data["warnings"] == []
    assert set(data["timing_ms"].keys()) == {"convert", "inference", "postprocess", "total"}

    # 確認 corrections 使用 "from" 欄位名稱
    assert any(
        c["from"] == "章魚鴨" and c["to"] == "薑母鴨" and c["step"] == "lexicon"
        for c in data["corrections"]
    )
    assert any(
        c["from"] == "面線" and c["to"] == "麵線" and c["step"] == "phonetic"
        for c in data["corrections"]
    )

    # 隱私檢查：log 不得包含任何辨識文字
    for rec in caplog.records:
        for word in ("章鱼鸭", "章魚鴨", "薑母鴨", "零酸鹽", "磷酸鹽"):
            assert word not in rec.message


def test_transcribe_error_codes(
    isolated_config: AppConfig,
    sample_wav_bytes: bytes,
) -> None:
    """驗證 MODEL_NOT_READY、UNSUPPORTED_FORMAT、CONVERT_FAILED 等標準錯誤格式。"""
    # 1. 模型未就緒 -> 503 MODEL_NOT_READY
    degraded_app = create_app(config=isolated_config, asr_engine=FakeASREngine(ready=False))
    with TestClient(degraded_app) as client:
        r_503 = client.post(
            "/api/transcribe",
            files={"audio": ("voice.wav", sample_wav_bytes, "audio/wav")},
        )
        assert r_503.status_code == 503
        assert r_503.json()["error"]["code"] == "MODEL_NOT_READY"

    # 2. 不支援格式 -> 415 UNSUPPORTED_FORMAT；損毀音檔 -> 422 CONVERT_FAILED
    ok_app = create_app(config=isolated_config, asr_engine=FakeASREngine(ready=True))
    with TestClient(ok_app) as client:
        r_415 = client.post(
            "/api/transcribe",
            files={"audio": ("note.txt", b"hello", "text/plain")},
        )
        assert r_415.status_code == 415
        assert r_415.json()["error"]["code"] == "UNSUPPORTED_FORMAT"

        r_422 = client.post(
            "/api/transcribe",
            files={"audio": ("bad.webm", b"not-webm-data", "audio/webm")},
        )
        assert r_422.status_code == 422
        assert r_422.json()["error"]["code"] == "CONVERT_FAILED"


def test_lexicon_learning_hot_reload_and_delete(
    isolated_config: AppConfig,
    sample_wav_bytes: bytes,
) -> None:
    """端到端驗證：新增誤辨對照後下次辨識立即生效（熱重載），刪除後不再套用。"""
    fake_engine = FakeASREngine(text="今天買了一碗滷肉飯配貢丸湯", language="zh")
    application = create_app(config=isolated_config, asr_engine=fake_engine)

    with TestClient(application) as client:
        # 1. 先呼叫 /api/lexicon/suggest 取得建議
        s_resp = client.post(
            "/api/lexicon/suggest",
            json={
                "original": "今天買了一碗滷肉飯配貢丸湯",
                "edited": "今天買了一碗魯肉飯配貢丸湯",
            },
        )
        assert s_resp.status_code == 200
        suggestions = s_resp.json()["suggestions"]
        assert len(suggestions) == 1
        assert suggestions[0]["kind"] == "correction"
        assert suggestions[0]["wrong"] == "滷肉"
        assert suggestions[0]["right"] == "魯肉"

        # 2. 新增誤辨對照「滷肉 → 魯肉」
        c_resp = client.post(
            "/api/lexicon/entries",
            json={"type": "correction", "wrong": "滷肉", "right": "魯肉"},
        )
        assert c_resp.status_code == 201
        entry_id = c_resp.json()["id"]

        # 確認清單包含剛新增的項目
        list_resp = client.get("/api/lexicon/entries")
        assert list_resp.status_code == 200
        assert any(e["id"] == entry_id for e in list_resp.json()["entries"])

        # 3. 不重啟服務，立刻再次 /api/transcribe -> 必須馬上套用「滷肉 → 魯肉」
        t_after_add = client.post(
            "/api/transcribe",
            files={"audio": ("voice.wav", sample_wav_bytes, "audio/wav")},
        )
        assert t_after_add.status_code == 200
        assert t_after_add.json()["corrected_text"] == "今天買了一碗魯肉飯配貢丸湯"

        # 4. 刪除這筆項目 -> 204，下一次辨識不再套用
        d_resp = client.delete(f"/api/lexicon/entries/{entry_id}")
        assert d_resp.status_code == 204

        t_after_del = client.post(
            "/api/transcribe",
            files={"audio": ("voice.wav", sample_wav_bytes, "audio/wav")},
        )
        assert t_after_del.status_code == 200
        assert t_after_del.json()["corrected_text"] == "今天買了一碗滷肉飯配貢丸湯"


def test_manual_lexicon_reload_endpoint(
    isolated_config: AppConfig,
    tmp_path: Path,
    sample_wav_bytes: bytes,
) -> None:
    """驗證 POST /api/lexicon/reload 可在編輯手動詞庫後立即熱重載，且格式錯誤不覆蓋舊管線。"""
    custom_manual = tmp_path / "manual_lexicon.yaml"
    custom_manual.write_text(
        "terms: {}\ncorrections:\n  - { wrong: 測試舊詞, right: 測試新詞 }\nprotect: []\n",
        encoding="utf-8",
    )
    cfg = AppConfig(
        **{
            **isolated_config.__dict__,
            "lexicon_path": custom_manual,
        }
    )
    fake_engine = FakeASREngine(text="這裡有測試舊詞與第二誤詞", language="zh")
    application = create_app(config=cfg, asr_engine=fake_engine)

    with TestClient(application) as client:
        # 更新手動詞庫並呼叫 reload
        custom_manual.write_text(
            "terms: {}\n"
            "corrections:\n"
            "  - { wrong: 測試舊詞, right: 測試新詞 }\n"
            "  - { wrong: 第二誤詞, right: 第二正詞 }\n"
            "protect: []\n",
            encoding="utf-8",
        )
        r_ok = client.post("/api/lexicon/reload")
        assert r_ok.status_code == 200
        assert r_ok.json()["corrections_count"] == 2

        t_resp = client.post(
            "/api/transcribe",
            files={"audio": ("voice.wav", sample_wav_bytes, "audio/wav")},
        )
        assert t_resp.json()["corrected_text"] == "這裡有測試新詞與第二正詞"

        # 寫壞 YAML 時 reload 回 422，但原有 Pipeline 繼續正常運作
        custom_manual.write_text("corrections:\n  - wrong: 缺欄位\n", encoding="utf-8")
        r_bad = client.post("/api/lexicon/reload")
        assert r_bad.status_code == 422
        assert r_bad.json()["error"]["code"] == "LEXICON_RELOAD_FAILED"

        t_still_ok = client.post(
            "/api/transcribe",
            files={"audio": ("voice.wav", sample_wav_bytes, "audio/wav")},
        )
        assert t_still_ok.json()["corrected_text"] == "這裡有測試新詞與第二正詞"


def test_slow_step_timeout_does_not_block_health_endpoint(
    isolated_config: AppConfig,
    sample_wav_bytes: bytes,
) -> None:
    """驗證設有逾時的慢步驟在背景執行等待期間，/health 仍能正常即時回應，且逾時後跳過寫入 warnings。"""
    import asyncio
    import threading
    import time

    import httpx

    from app.postprocess import LexiconStep, OpenCCStep, Pipeline, StepContext, StepResult

    entered_slow = threading.Event()
    release_slow = threading.Event()

    class _BlockingSlowStep:
        @property
        def name(self) -> str:
            return "slow_context"

        def process(self, context: StepContext) -> StepResult:
            del context
            entered_slow.set()
            # 刻意阻塞較久，確認等待期間 event loop 仍可處理 /health
            release_slow.wait(timeout=1.5)
            return StepResult(text="逾時後才算完的結果")

    fake_engine = FakeASREngine(text="我想吃章鱼鸭", language="zh")
    application = create_app(config=isolated_config, asr_engine=fake_engine)

    async def _run_concurrent_requests() -> None:
        async with application.router.lifespan_context(application):
            holder = application.state.pipeline_holder
            lexicon = holder.lexicon
            shared_index = holder.phonetic_index
            custom_pipeline = Pipeline(
                [OpenCCStep("s2twp"), _BlockingSlowStep(), LexiconStep(lexicon)],
                lexicon=lexicon,
                phonetic_index=shared_index,
                step_timeouts_ms={"slow_context": 180},
                max_timeout_concurrency=1,
            )
            holder._pipeline = custom_pipeline  # noqa: SLF001 — 測試專用注入慢步驟管線

            transport = httpx.ASGITransport(app=application)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                transcribe_task = asyncio.create_task(
                    client.post(
                        "/api/transcribe",
                        files={"audio": ("voice.wav", sample_wav_bytes, "audio/wav")},
                    )
                )

                # 等到請求確實進入慢步驟背景執行緒後，立刻發送 /health
                for _ in range(100):
                    if entered_slow.is_set():
                        break
                    await asyncio.sleep(0.01)
                assert entered_slow.is_set(), "慢步驟未被呼叫"

                health_start = time.perf_counter()
                health_resp = await client.get("/health")
                health_elapsed = time.perf_counter() - health_start

                # /health 必須在慢步驟尚未逾時／結束前就立即回應 200
                assert health_resp.status_code == 200
                assert health_resp.json()["status"] == "ok"
                assert health_elapsed < 0.12

                transcribe_resp = await transcribe_task
                assert transcribe_resp.status_code == 200
                body = transcribe_resp.json()
                assert body["raw_text"] == "我想吃章鱼鸭"
                assert body["traditional_text"] == "我想吃章魚鴨"
                assert body["corrected_text"] == "我想吃薑母鴨"
                assert any("slow_context" in w and "逾時" in w for w in body["warnings"])
                assert set(body.keys()) == {
                    "raw_text",
                    "traditional_text",
                    "corrected_text",
                    "corrections",
                    "language",
                    "audio_duration_sec",
                    "timing_ms",
                    "warnings",
                }
            release_slow.set()
            custom_pipeline.close()

    asyncio.run(_run_concurrent_requests())

