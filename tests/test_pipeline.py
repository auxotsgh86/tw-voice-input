"""後處理 Pipeline 完整串接與例外容錯單元測試。"""

from __future__ import annotations

import logging
from typing import Sequence

import pytest

from app.config import load_config
from app.postprocess import Pipeline, StepResult, build_pipeline
from app.postprocess.base import TextSpan


class _ExplodingStep:
    """測試用假步驟：執行時固定拋出例外，驗證管線容錯機制。"""

    @property
    def name(self) -> str:
        return "exploding_step"

    def process(self, text: str, locked_spans: Sequence[TextSpan] = ()) -> StepResult:
        del text, locked_spans
        raise RuntimeError("模擬內部故障")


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
    base_pipeline, lexicon = build_pipeline(config)
    from app.postprocess.lexicon import LexiconStep
    from app.postprocess.opencc_step import OpenCCStep

    del base_pipeline
    pipeline = Pipeline([OpenCCStep("s2twp"), _ExplodingStep(), LexiconStep(lexicon)])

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
