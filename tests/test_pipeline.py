"""後處理 Pipeline 完整串接、例外容錯、逾時保護、共用索引與座標換算測試。"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import threading
import time
from pathlib import Path

import pytest

from app.config import AppConfig, load_config
from app.lexicon_store import UserLexiconStore
from app.pipeline_holder import PipelineHolder
from app.postprocess import (
    Correction,
    LexiconStep,
    OpenCCStep,
    PhoneticIndex,
    PhoneticStep,
    Pipeline,
    StepContext,
    StepResult,
    build_pipeline,
)
from app.schemas import LexiconEntryCreate


class _ExplodingStep:
    """測試用假步驟：執行時固定拋出例外，驗證管線容錯機制。"""

    @property
    def name(self) -> str:
        return "exploding_step"

    def process(self, context: StepContext) -> StepResult:
        del context
        raise RuntimeError("模擬內部故障")


class _SlowStep:
    """測試用假步驟：刻意延遲並追蹤同時執行數與遲到完成狀態。"""

    def __init__(self, delay_sec: float = 0.25, replacement: str = "遲到的結果") -> None:
        self._delay_sec = delay_sec
        self._replacement = replacement
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.finished_event = threading.Event()

    @property
    def name(self) -> str:
        return "slow_step"

    def process(self, context: StepContext) -> StepResult:
        del context
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self._delay_sec)
            return StepResult(text=self._replacement)
        finally:
            with self._lock:
                self.active -= 1
            self.finished_event.set()


class _InspectContextStep:
    """測試用假步驟：記錄收到的唯讀 StepContext 供斷言驗證。"""

    def __init__(self) -> None:
        self.captured: StepContext | None = None

    @property
    def name(self) -> str:
        return "inspect_ctx"

    def process(self, context: StepContext) -> StepResult:
        self.captured = context
        return StepResult(text=context.text)


class _LockKeywordStep:
    """測試用假步驟：鎖定指定子字串所在的區段，供後續測試座標換算。"""

    def __init__(self, keyword: str) -> None:
        self._keyword = keyword

    @property
    def name(self) -> str:
        return "lock_keyword"

    def process(self, context: StepContext) -> StepResult:
        idx = context.text.find(self._keyword)
        assert idx >= 0
        return StepResult(
            text=context.text,
            protected_spans=[(idx, idx + len(self._keyword))],
        )


class _ReplaceWordStep:
    """測試用假步驟：替換指定詞彙（可改變文字長度），驗證 locked_spans 座標換算。"""

    def __init__(self, src: str, dst: str, record_correction: bool = True) -> None:
        self._src = src
        self._dst = dst
        self._record_correction = record_correction

    @property
    def name(self) -> str:
        return "replace_word"

    def process(self, context: StepContext) -> StepResult:
        idx = context.text.find(self._src)
        assert idx >= 0
        new_text = context.text[:idx] + self._dst + context.text[idx + len(self._src) :]
        corrs = (
            [Correction(from_text=self._src, to=self._dst, step=self.name, start=idx)]
            if self._record_correction
            else []
        )
        return StepResult(
            text=new_text,
            corrections=corrs,
            protected_spans=[(idx, idx + len(self._dst))],
        )


def test_full_pipeline_acceptance_sentences() -> None:
    """驗證 OpenCC + LexiconStep + PhoneticStep 完整串接與驗收句效果。"""
    config = load_config(load_dotenv=False)
    pipeline, _ = build_pipeline(config)

    # 驗收句 1：簡體誤辨句 -> 繁體 + 詞庫(章魚鴨/零酸鹽) + 同音(面線->麵線)
    res1 = pipeline.run("我想吃章鱼鸭，面线不要加零酸盐")
    assert res1.raw_text == "我想吃章鱼鸭，面线不要加零酸盐"
    assert res1.traditional_text == "我想吃章魚鴨，面線不要加零酸鹽"
    assert res1.corrected_text == "我想吃薑母鴨，麵線不要加磷酸鹽"
    assert res1.warnings == []
    assert {(c.from_text, c.to, c.step) for c in res1.corrections} == {
        ("章魚鴨", "薑母鴨", "lexicon"),
        ("零酸鹽", "磷酸鹽", "lexicon"),
        ("面線", "麵線", "phonetic"),
    }

    # 驗收句 2：股票專有名詞（同音修正天玉->天鈺）
    res2 = pipeline.run("天玉守住182元，停损月线")
    assert res2.corrected_text == "天鈺守住182元，停損月線"

    # 驗收句 3：叫我主 vs 叫我主管（保護詞擋住 LexiconStep 與 PhoneticStep）
    res3 = pipeline.run("叫我主章鱼鸭")
    assert res3.corrected_text == "教我煮薑母鴨"

    res4 = pipeline.run("叫我主管过来")
    assert res4.corrected_text == "叫我主管過來"
    assert res4.corrections == []

    # 幾何線保護詞不被麵線同音誤改
    res5 = pipeline.run("请沿著平面线与地面线对齐")
    assert res5.corrected_text == "請沿著平面線與地面線對齊"
    assert res5.corrections == []


def test_pipeline_skips_failing_step_and_records_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """驗證某一步驟拋出例外時，管線會跳過該步、沿用上一步文字並寫入 warnings，且不記文字 log。"""
    config = load_config(load_dotenv=False)
    _, lexicon = build_pipeline(config)
    pipeline = Pipeline(
        [OpenCCStep("s2twp"), _ExplodingStep(), LexiconStep(lexicon)],
        lexicon=lexicon,
    )

    with caplog.at_level(logging.WARNING):
        res = pipeline.run("我想吃章鱼鸭")

    assert res.traditional_text == "我想吃章魚鴨"
    assert res.corrected_text == "我想吃薑母鴨"
    assert len(res.warnings) == 1
    assert "exploding_step" in res.warnings[0]
    # 確認 log 沒有記錄任何辨識文字內容
    for rec in caplog.records:
        assert "章魚鴨" not in rec.message
        assert "章鱼鸭" not in rec.message


def test_step_timeout_skips_discards_late_result_and_limits_concurrency(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """驗證慢步驟逾時後跳過、寫入 warnings、不記文字 log、丟棄遲到結果並限制背景同時執行數。"""
    config = load_config(load_dotenv=False)
    _, lexicon = build_pipeline(config)
    slow = _SlowStep(delay_sec=0.25, replacement="絕不能出現的遲到文字")

    pipeline = Pipeline(
        [OpenCCStep("s2twp"), slow, LexiconStep(lexicon)],
        lexicon=lexicon,
        step_timeouts_ms={"slow_step": 40},
        max_timeout_concurrency=1,
    )

    async def _run_case() -> None:
        t0 = time.perf_counter()
        with caplog.at_level(logging.WARNING):
            res1 = await pipeline.run_async("我想吃章鱼鸭")
        elapsed = time.perf_counter() - t0

        # 逾時應快速返回（遠小於慢步驟 0.25s），並沿用前一步文字繼續交給 LexiconStep
        assert elapsed < 0.18
        assert res1.corrected_text == "我想吃薑母鴨"
        assert any("slow_step" in w and "逾時" in w for w in res1.warnings)

        # 趁第 1 個逾時執行緒仍在背景跑時，立刻送第 2 個請求：應因併發上限為 1 直接略過不堆積
        res2 = await pipeline.run_async("我想吃章鱼鸭")
        assert res2.corrected_text == "我想吃薑母鴨"
        assert any("slow_step" in w for w in res2.warnings)

        # 等第 1 個背景執行緒真正跑完，驗證其遲到結果已丟棄、不影響已回傳結果，且同時執行數 <= 1
        assert slow.finished_event.wait(timeout=1.0)
        assert res1.corrected_text == "我想吃薑母鴨"
        assert slow.max_active == 1

    try:
        asyncio.run(_run_case())
    finally:
        pipeline.close()

    # 確認 log 沒有記錄任何辨識文字內容
    for rec in caplog.records:
        assert "章魚鴨" not in rec.message
        assert "薑母鴨" not in rec.message
        assert "遲到" not in rec.message


def test_phonetic_index_built_once_and_rebuilt_on_hot_reload(
    monkeypatch: pytest.MonkeyPatch,
    isolated_config: AppConfig,
) -> None:
    """驗證每次建立 Pipeline 只建一次 PhoneticIndex；熱重載後新加入的正確詞立即查得到。"""
    build_count = 0
    orig_init = PhoneticIndex.__init__

    def _counting_init(self: PhoneticIndex, *args: object, **kwargs: object) -> None:
        nonlocal build_count
        build_count += 1
        orig_init(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(PhoneticIndex, "__init__", _counting_init)

    # 1. 單次 build_pipeline 只建一份共用索引（不會在 PhoneticStep 重複建表）
    pipeline, _ = build_pipeline(isolated_config)
    assert build_count == 1
    assert pipeline.phonetic_index is not None
    # 跑一次管線也不應觸發額外建表
    pipeline.run("天玉守住月線")
    assert build_count == 1

    # 2. 透過 PipelineHolder 熱重載新增正確詞「創意」，新共用索引應跟著重建並查得到
    store = UserLexiconStore(
        manual_lexicon_path=isolated_config.lexicon_path,
        user_lexicon_path=isolated_config.user_lexicon_path,
    )
    holder = PipelineHolder(config=isolated_config, store=store)
    old_index = holder.phonetic_index
    assert old_index is not None
    assert "創意" not in old_index.lookup("創藝")

    asyncio.run(
        holder.add_entry_and_reload(
            LexiconEntryCreate(type="term", term="創意", category="stock")
        )
    )
    new_index = holder.phonetic_index
    assert new_index is not None
    assert new_index is not old_index
    assert "創意" in new_index.lookup("創藝")


def test_step_receives_readonly_context_with_lexicon_spans_and_index() -> None:
    """驗證步驟收到的 StepContext 為唯讀且包含完整句子、詞庫、鎖定區段與共用拼音索引。"""
    config = load_config(load_dotenv=False)
    base_pipeline, lexicon = build_pipeline(config)
    shared_index = base_pipeline.phonetic_index
    assert shared_index is not None

    inspector = _InspectContextStep()
    pipeline = Pipeline(
        [LexiconStep(lexicon), inspector],
        lexicon=lexicon,
        phonetic_index=shared_index,
    )

    pipeline.run("我想吃章魚鴨")
    ctx = inspector.captured
    assert ctx is not None
    assert ctx.text == "我想吃薑母鴨"
    assert ctx.lexicon is lexicon
    assert ctx.phonetic_index is shared_index
    assert ctx.locked_spans == ((3, 6),)
    assert ctx.text[ctx.locked_spans[0][0] : ctx.locked_spans[0][1]] == "薑母鴨"

    # 驗證 StepContext 為唯讀，不可被步驟竄改
    with pytest.raises(dataclasses.FrozenInstanceError):
        ctx.text = "竄改文字"  # type: ignore[misc]


def test_locked_spans_remapped_when_earlier_step_changes_text_length() -> None:
    """驗證前面步驟增減文字長度後，先前鎖定的區段仍精確對應到原本文字且不被後續步驟改寫。"""
    config = load_config(load_dotenv=False)
    base_pipeline, lexicon = build_pipeline(config)
    shared_index = base_pipeline.phonetic_index
    assert shared_index is not None

    # 情境 1：前面步驟「變長」（福芬達 3 字 → foodpanda 9 字，位移 +6），後方鎖定的「天玉」不可被修成「天鈺」
    inspector_grow = _InspectContextStep()
    grow_pipeline = Pipeline(
        [
            _LockKeywordStep("天玉"),
            LexiconStep(lexicon),
            inspector_grow,
            PhoneticStep(lexicon, ignore_tone=False, phonetic_index=shared_index),
        ],
        lexicon=lexicon,
        phonetic_index=shared_index,
    )
    res_grow = grow_pipeline.run("我想叫福芬達買天玉")
    assert res_grow.corrected_text == "我想叫foodpanda買天玉"
    assert inspector_grow.captured is not None
    locked_texts_grow = [
        inspector_grow.captured.text[s:e] for s, e in inspector_grow.captured.locked_spans
    ]
    assert "天玉" in locked_texts_grow

    # 情境 2：前面步驟「變短」（foodpanda 9 字 → 熊貓 2 字，位移 -7），後方鎖定的「天玉」同樣維持受保護
    inspector_shrink = _InspectContextStep()
    shrink_pipeline = Pipeline(
        [
            _LockKeywordStep("天玉"),
            _ReplaceWordStep("foodpanda", "熊貓", record_correction=True),
            inspector_shrink,
            PhoneticStep(lexicon, ignore_tone=False, phonetic_index=shared_index),
        ],
        lexicon=lexicon,
        phonetic_index=shared_index,
    )
    res_shrink = shrink_pipeline.run("幫我訂foodpanda看天玉")
    assert res_shrink.corrected_text == "幫我訂熊貓看天玉"
    assert inspector_shrink.captured is not None
    locked_texts_shrink = [
        inspector_shrink.captured.text[s:e] for s, e in inspector_shrink.captured.locked_spans
    ]
    assert "天玉" in locked_texts_shrink

    # 情境 3：步驟未回報 corrections 但改變長度（走 SequenceMatcher 保底換算），鎖定區段仍準確
    inspector_diff = _InspectContextStep()
    diff_pipeline = Pipeline(
        [
            _LockKeywordStep("天玉"),
            _ReplaceWordStep("今天", "今天早上", record_correction=False),
            inspector_diff,
            PhoneticStep(lexicon, ignore_tone=False, phonetic_index=shared_index),
        ],
        lexicon=lexicon,
        phonetic_index=shared_index,
    )
    res_diff = diff_pipeline.run("今天看天玉")
    assert res_diff.corrected_text == "今天早上看天玉"
    assert inspector_diff.captured is not None
    locked_texts_diff = [
        inspector_diff.captured.text[s:e] for s, e in inspector_diff.captured.locked_spans
    ]
    assert "天玉" in locked_texts_diff
