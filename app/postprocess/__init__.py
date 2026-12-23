"""後處理管線組裝工廠模組。

透過 build_pipeline(config) 依據設定檔動態組裝各個 PostProcessor，並一次性建立共用的
PhoneticIndex 交由管線與需要的步驟共用（熱重載時隨詞庫一起重建並原子切換）。
未來若需新增第二階段上下文打分步驟或千秋輸入法選字校正（ChiaKeyStep），
只需新增對應的 PostProcessor 實作並註冊至 STEP_FACTORIES，既有程式碼無需修改。
"""

from __future__ import annotations

from collections.abc import Callable

from app.config import AppConfig
from app.postprocess.base import (
    Correction,
    Pipeline,
    PipelineResult,
    PostProcessor,
    StepContext,
    StepResult,
    remap_spans,
)
from app.postprocess.lexicon import (
    CorrectionRule,
    LexiconData,
    LexiconFormatError,
    LexiconStep,
    load_lexicon,
)
from app.postprocess.opencc_step import OpenCCStep
from app.postprocess.phonetic import PhoneticStep
from app.postprocess.phonetic_index import PhoneticIndex

# 步驟工廠函式型別：(AppConfig, LexiconData, PhoneticIndex) -> PostProcessor
StepFactory = Callable[[AppConfig, LexiconData, PhoneticIndex], PostProcessor]


def _build_opencc_step(
    config: AppConfig,
    lexicon: LexiconData,
    phonetic_index: PhoneticIndex,
) -> PostProcessor:
    """建立 OpenCC 繁體台灣用語轉換步驟。"""
    del config, lexicon, phonetic_index
    return OpenCCStep(config_name="s2twp")


def _build_lexicon_step(
    config: AppConfig,
    lexicon: LexiconData,
    phonetic_index: PhoneticIndex,
) -> PostProcessor:
    """建立詞庫明確誤辨對照步驟。"""
    del config, phonetic_index
    return LexiconStep(lexicon=lexicon)


def _build_phonetic_step(
    config: AppConfig,
    lexicon: LexiconData,
    phonetic_index: PhoneticIndex,
) -> PostProcessor:
    """建立拼音同音自動修正步驟（直接注入共用 PhoneticIndex，不重複建表）。"""
    return PhoneticStep(
        lexicon=lexicon,
        ignore_tone=config.phonetic_ignore_tone,
        enabled_categories=config.phonetic_categories or None,
        common_word_min_freq=config.phonetic_common_word_min_freq,
        phonetic_index=phonetic_index,
    )


# 可擴充的步驟註冊表（未來可加入第二階段上下文打分步驟或 "chiakey" 等步驟）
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

    每次呼叫只建立一份共用 PhoneticIndex，同時交給 Pipeline 與需要的步驟共用。
    """
    loaded_lexicon = (
        lexicon
        if lexicon is not None
        else load_lexicon(config.lexicon_path, config.user_lexicon_path)
    )

    # 每次建立 Pipeline 只建一份共用拼音索引，熱重載時跟著新詞庫一起重建
    shared_phonetic_index = PhoneticIndex(
        lexicon=loaded_lexicon,
        ignore_tone=config.phonetic_ignore_tone,
        enabled_categories=config.phonetic_categories or None,
    )

    steps: list[PostProcessor] = []
    for step_name in config.pipeline_steps:
        factory = STEP_FACTORIES.get(step_name)
        if factory is None:
            available = ", ".join(sorted(STEP_FACTORIES.keys()))
            raise ValueError(
                f"未知的後處理管線步驟「{step_name}」，目前支援：{available}"
            )
        steps.append(factory(config, loaded_lexicon, shared_phonetic_index))

    pipeline = Pipeline(
        steps=steps,
        lexicon=loaded_lexicon,
        phonetic_index=shared_phonetic_index,
        step_timeouts_ms=config.step_timeouts_map,
        max_timeout_concurrency=config.pipeline_max_timeout_concurrency,
    )
    return pipeline, loaded_lexicon


__all__ = [
    "Correction",
    "CorrectionRule",
    "LexiconData",
    "LexiconFormatError",
    "LexiconStep",
    "OpenCCStep",
    "PhoneticIndex",
    "PhoneticStep",
    "Pipeline",
    "PipelineResult",
    "PostProcessor",
    "STEP_FACTORIES",
    "StepContext",
    "StepResult",
    "build_pipeline",
    "load_lexicon",
    "remap_spans",
]
