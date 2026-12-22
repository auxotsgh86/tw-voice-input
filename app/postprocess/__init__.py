"""後處理管線組裝工廠模組。

透過 build_pipeline(config) 依據設定檔動態組裝各個 PostProcessor。
未來若需新增本機小 LLM 語意潤飾（LLMRefineStep）或千秋輸入法選字校正（ChiaKeyStep），
只需新增對應的 PostProcessor 實作並註冊至 STEP_FACTORIES，既有程式碼無需修改。
"""

from __future__ import annotations

from collections.abc import Callable

from app.config import AppConfig
from app.postprocess.base import Correction, Pipeline, PipelineResult, PostProcessor, StepResult
from app.postprocess.lexicon import (
    CorrectionRule,
    LexiconData,
    LexiconFormatError,
    LexiconStep,
    load_lexicon,
)
from app.postprocess.opencc_step import OpenCCStep
from app.postprocess.phonetic import PhoneticStep

# 步驟工廠函式型別：(AppConfig, LexiconData) -> PostProcessor
StepFactory = Callable[[AppConfig, LexiconData], PostProcessor]


def _build_opencc_step(config: AppConfig, lexicon: LexiconData) -> PostProcessor:
    """建立 OpenCC 繁體台灣用語轉換步驟。"""
    del config, lexicon
    return OpenCCStep(config_name="s2twp")


def _build_lexicon_step(config: AppConfig, lexicon: LexiconData) -> PostProcessor:
    """建立詞庫明確誤辨對照步驟。"""
    del config
    return LexiconStep(lexicon=lexicon)


def _build_phonetic_step(config: AppConfig, lexicon: LexiconData) -> PostProcessor:
    """建立拼音同音自動修正步驟（含 jieba 常用詞詞頻保護）。"""
    return PhoneticStep(
        lexicon=lexicon,
        ignore_tone=config.phonetic_ignore_tone,
        enabled_categories=config.phonetic_categories or None,
        common_word_min_freq=config.phonetic_common_word_min_freq,
    )


# 可擴充的步驟註冊表（未來可加入 "llm_refine"、"chiakey" 等步驟）
STEP_FACTORIES: dict[str, StepFactory] = {
    "opencc": _build_opencc_step,
    "lexicon": _build_lexicon_step,
    "phonetic": _build_phonetic_step,
}


def build_pipeline(
    config: AppConfig,
    lexicon: LexiconData | None = None,
) -> tuple[Pipeline, LexiconData]:
    """依據設定組裝整條後處理管線並回傳 (Pipeline, LexiconData)。

    參數：
        config: 應用程式設定物件。
        lexicon: 選填的已載入詞庫快照；未提供時自動從設定路徑載入與合併。
    """
    loaded_lexicon = (
        lexicon
        if lexicon is not None
        else load_lexicon(config.lexicon_path, config.user_lexicon_path)
    )

    steps: list[PostProcessor] = []
    for step_name in config.pipeline_steps:
        factory = STEP_FACTORIES.get(step_name)
        if factory is None:
            available = ", ".join(sorted(STEP_FACTORIES.keys()))
            raise ValueError(
                f"未知的後處理管線步驟「{step_name}」，目前支援：{available}"
            )
        steps.append(factory(config, loaded_lexicon))

    return Pipeline(steps), loaded_lexicon


__all__ = [
    "Correction",
    "CorrectionRule",
    "LexiconData",
    "LexiconFormatError",
    "LexiconStep",
    "OpenCCStep",
    "PhoneticStep",
    "Pipeline",
    "PipelineResult",
    "PostProcessor",
    "STEP_FACTORIES",
    "StepResult",
    "build_pipeline",
    "load_lexicon",
]
