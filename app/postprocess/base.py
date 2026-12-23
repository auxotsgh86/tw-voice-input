"""後處理管線核心抽象介面與執行引擎。

設計重點：
1. 定義唯讀的 StepContext 與統一的 PostProcessor Protocol：
   每一步接收唯讀上下文（完整句子、詞庫、已鎖定區段、共用拼音索引），
   未來擴充上下文欄位或新增第二階段上下文打分步驟時，既有步驟簽名無需更動。
2. 保留每一個步驟的中間輸出文字（step_outputs），供 API 回傳 traditional_text 等欄位。
3. 透過座標換算維持 locked_spans（與既有 corrections 起始位置）在文字長度改變後仍指向正確片段。
4. 支援個別步驟設定逾時（毫秒）：
   - 預設不設逾時（opencc、lexicon、phonetic 維持原行為零額外開銷）。
   - 有設逾時的步驟於獨立背景執行緒池執行，不阻塞 FastAPI event loop。
   - 逾時後立即跳過並寫入 warnings（log 不記文字內容），遲到才算完的結果直接丟棄。
   - 以執行緒層級 Semaphore 限制同時執行數，僅在背景執行緒真正結束時歸還名額，
     避免逾時工作持續堆積占滿 CPU。
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import difflib
import logging
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from app.postprocess.lexicon import LexiconData
    from app.postprocess.phonetic_index import PhoneticIndex

logger = logging.getLogger(__name__)

# 文字區段座標（起始索引含、結束索引不含）
TextSpan = tuple[int, int]

# 文字對應分段：(old_start, old_end, new_start, new_end, is_equal)
_TextSegment = tuple[int, int, int, int, bool]


@dataclass(frozen=True)
class Correction:
    """單筆文字修正紀錄。"""

    from_text: str
    to: str
    step: str
    start: int

    def to_dict(self) -> dict[str, str | int]:
        """轉換為符合 API 規格（含 `from` 鍵名）的字典。"""
        return {
            "from": self.from_text,
            "to": self.to,
            "step": self.step,
            "start": self.start,
        }


@dataclass(frozen=True)
class StepContext:
    """傳遞給每個後處理步驟的唯讀上下文物件。

    之後新增額外上下文欄位時只需於此處補上具預設值的欄位，不必修改既有步驟簽名。
    """

    text: str
    lexicon: LexiconData
    locked_spans: tuple[TextSpan, ...] = ()
    phonetic_index: PhoneticIndex | None = None


@dataclass
class StepResult:
    """單一後處理步驟的執行結果。"""

    text: str
    corrections: list[Correction] = field(default_factory=list)
    protected_spans: list[TextSpan] = field(default_factory=list)


@dataclass
class PipelineResult:
    """整條後處理管線的完整執行結果。"""

    raw_text: str
    traditional_text: str
    corrected_text: str
    corrections: list[Correction]
    step_outputs: dict[str, str]
    warnings: list[str]


class PostProcessor(Protocol):
    """所有後處理步驟均須遵守的介面協定。"""

    @property
    def name(self) -> str:
        """回傳步驟唯一識別名稱（例如 opencc、lexicon、phonetic）。"""
        ...

    def process(self, context: StepContext) -> StepResult:
        """接收唯讀 StepContext 執行單步後處理並回傳 StepResult。"""
        ...


def _merge_spans(spans: Sequence[TextSpan]) -> tuple[TextSpan, ...]:
    """將重疊或相鄰的文字保護區段合併並轉為不可變元組。"""
    valid = sorted((s, e) for s, e in spans if e > s)
    if not valid:
        return ()
    merged: list[TextSpan] = [valid[0]]
    for start, end in valid[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return tuple(merged)


def _build_segments_from_corrections(
    old_text: str,
    new_text: str,
    corrections: Sequence[Correction],
) -> list[_TextSegment] | None:
    """嘗試直接由步驟回報的 corrections 建立精確的舊→新文字座標對應表。

    若 corrections 完全吻合 old_text → new_text 的變更，回傳分段清單；
    否則回傳 None，交由 SequenceMatcher 保底換算。
    """
    if not corrections:
        return None

    sorted_corrs = sorted(corrections, key=lambda c: c.start)
    segments: list[_TextSegment] = []
    old_cur = 0
    new_cur = 0

    for corr in sorted_corrs:
        c_new_start = corr.start
        c_new_end = c_new_start + len(corr.to)
        if c_new_start < new_cur or c_new_end > len(new_text):
            return None
        if new_text[c_new_start:c_new_end] != corr.to:
            return None

        gap_len = c_new_start - new_cur
        if old_cur + gap_len > len(old_text):
            return None
        if old_text[old_cur : old_cur + gap_len] != new_text[new_cur:c_new_start]:
            return None

        if gap_len > 0:
            segments.append((old_cur, old_cur + gap_len, new_cur, c_new_start, True))
            old_cur += gap_len
            new_cur = c_new_start

        c_old_end = old_cur + len(corr.from_text)
        if c_old_end > len(old_text) or old_text[old_cur:c_old_end] != corr.from_text:
            return None

        segments.append((old_cur, c_old_end, c_new_start, c_new_end, False))
        old_cur = c_old_end
        new_cur = c_new_end

    if old_text[old_cur:] != new_text[new_cur:]:
        return None
    if old_cur < len(old_text):
        segments.append((old_cur, len(old_text), new_cur, len(new_text), True))

    return segments


def _build_text_segments(
    old_text: str,
    new_text: str,
    corrections: Sequence[Correction],
) -> list[_TextSegment]:
    """建立從 old_text 到 new_text 的分段座標對應表（優先用 corrections，否則用 diff）。"""
    exact = _build_segments_from_corrections(old_text, new_text, corrections)
    if exact is not None:
        return exact

    matcher = difflib.SequenceMatcher(a=old_text, b=new_text, autojunk=False)
    return [
        (i1, i2, j1, j2, tag == "equal")
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
    ]


def _map_old_start(pos: int, old_len: int, new_len: int, segments: Sequence[_TextSegment]) -> int:
    """將 old_text 的區段起點索引換算至 new_text 座標。"""
    if pos <= 0:
        # 跳過起點前的純插入段（old_s == old_e == 0），讓起點落在原字元的新位置
        for old_s, old_e, new_s, _new_e, is_eq in segments:
            if old_s == 0 and old_e > 0:
                return new_s if is_eq else new_s
        return 0
    if pos >= old_len:
        return new_len

    for old_s, old_e, new_s, _new_e, is_eq in segments:
        if old_e == old_s:
            continue
        if old_s <= pos < old_e:
            return new_s + (pos - old_s) if is_eq else new_s
    return new_len


def _map_old_end(pos: int, old_len: int, new_len: int, segments: Sequence[_TextSegment]) -> int:
    """將 old_text 的區段終點索引（不含）換算至 new_text 座標。"""
    if pos <= 0:
        return 0
    if pos > old_len:
        pos = old_len

    for old_s, old_e, new_s, new_e, is_eq in segments:
        if old_e == old_s:
            continue
        if old_s < pos <= old_e:
            return new_s + (pos - old_s) if is_eq else new_e
    return new_len


def remap_spans(
    old_text: str,
    new_text: str,
    spans: Sequence[TextSpan],
    corrections: Sequence[Correction] = (),
) -> tuple[TextSpan, ...]:
    """將先前步驟鎖定的區段座標由 old_text 精確換算至 new_text（處理文字增減長度）。"""
    if not spans:
        return ()
    if old_text == new_text:
        return tuple(spans)

    segments = _build_text_segments(old_text, new_text, corrections)
    old_len = len(old_text)
    new_len = len(new_text)

    remapped: list[TextSpan] = []
    for start, end in spans:
        clamped_s = max(0, min(start, old_len))
        clamped_e = max(0, min(end, old_len))
        if clamped_e <= clamped_s:
            continue
        new_s = _map_old_start(clamped_s, old_len, new_len, segments)
        new_e = _map_old_end(clamped_e, old_len, new_len, segments)
        if new_e > new_s:
            remapped.append((new_s, new_e))
    return _merge_spans(remapped)


def _remap_previous_corrections(
    old_text: str,
    new_text: str,
    prev_corrections: Sequence[Correction],
    step_corrections: Sequence[Correction],
) -> list[Correction]:
    """若步驟改變了文字長度，同步換算先前修正紀錄的 start 偏移以對齊最終文字。"""
    if not prev_corrections or old_text == new_text:
        return list(prev_corrections)

    segments = _build_text_segments(old_text, new_text, step_corrections)
    old_len = len(old_text)
    new_len = len(new_text)

    updated: list[Correction] = []
    for corr in prev_corrections:
        new_start = _map_old_start(corr.start, old_len, new_len, segments)
        updated.append(
            Correction(
                from_text=corr.from_text,
                to=corr.to,
                step=corr.step,
                start=new_start,
            )
        )
    return updated


class Pipeline:
    """依序執行多組 PostProcessor 的後處理管線（支援步驟逾時與併發限流）。"""

    def __init__(
        self,
        steps: Sequence[PostProcessor],
        lexicon: LexiconData | None = None,
        phonetic_index: PhoneticIndex | None = None,
        step_timeouts_ms: Mapping[str, int] | None = None,
        max_timeout_concurrency: int = 2,
    ) -> None:
        from app.postprocess.lexicon import LexiconData as _LexiconData

        self._steps: tuple[PostProcessor, ...] = tuple(steps)
        self._lexicon: LexiconData = (
            lexicon
            if lexicon is not None
            else _LexiconData(terms_by_category={}, corrections=(), global_protect=())
        )
        self._phonetic_index: PhoneticIndex | None = phonetic_index
        self._step_timeouts_ms: dict[str, int] = {
            k: int(v) for k, v in (step_timeouts_ms or {}).items() if int(v) > 0
        }
        self._max_timeout_concurrency: int = max(1, max_timeout_concurrency)

        # 僅在實際有設定逾時的步驟時才使用背景執行緒池與執行緒級 Semaphore
        self._timeout_semaphore = threading.Semaphore(self._max_timeout_concurrency)
        self._executor_lock = threading.Lock()
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None

    @property
    def step_names(self) -> tuple[str, ...]:
        """回傳目前管線內所有步驟的名稱順序。"""
        return tuple(step.name for step in self._steps)

    @property
    def lexicon(self) -> LexiconData:
        """回傳管線持有的合併詞庫快照。"""
        return self._lexicon

    @property
    def phonetic_index(self) -> PhoneticIndex | None:
        """回傳管線持有的共用拼音索引。"""
        return self._phonetic_index

    @property
    def step_timeouts_ms(self) -> Mapping[str, int]:
        """回傳各步驟逾時設定（毫秒）。"""
        return dict(self._step_timeouts_ms)

    def _get_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        """延遲建立有界背景執行緒池，供設有逾時的步驟在 event loop 之外執行。"""
        if self._executor is None:
            with self._executor_lock:
                if self._executor is None:
                    self._executor = concurrent.futures.ThreadPoolExecutor(
                        max_workers=self._max_timeout_concurrency,
                        thread_name_prefix="pp_timeout",
                    )
        return self._executor

    def close(self) -> None:
        """非阻塞關閉背景執行緒池（熱重載切換舊管線時呼叫，不卡住正在收尾的工作）。"""
        with self._executor_lock:
            if self._executor is not None:
                self._executor.shutdown(wait=False, cancel_futures=False)
                self._executor = None

    def _apply_step_result(
        self,
        step_name: str,
        old_text: str,
        result: StepResult,
        locked_spans: tuple[TextSpan, ...],
        all_corrections: list[Correction],
        step_outputs: dict[str, str],
    ) -> tuple[str, tuple[TextSpan, ...], list[Correction]]:
        """套用單步執行結果，並在文字長度改變時自動換算既有鎖定區段與修正位置。"""
        new_text = result.text
        step_outputs[step_name] = new_text

        remapped_prev_spans = remap_spans(old_text, new_text, locked_spans, result.corrections)
        updated_corrections = _remap_previous_corrections(
            old_text, new_text, all_corrections, result.corrections
        )
        if result.corrections:
            updated_corrections.extend(result.corrections)

        if result.protected_spans:
            next_locked = _merge_spans([*remapped_prev_spans, *result.protected_spans])
        else:
            next_locked = remapped_prev_spans

        return new_text, next_locked, updated_corrections

    def _record_step_failure(
        self,
        step_name: str,
        current_text: str,
        exc: Exception,
        step_outputs: dict[str, str],
        warnings: list[str],
    ) -> None:
        """記錄步驟異常（不記文字內容）並將警告寫入 warnings。"""
        logger.warning(
            "後處理步驟執行失敗，已跳過並沿用前一步結果：step=%s text_len=%d error=%s",
            step_name,
            len(current_text),
            type(exc).__name__,
        )
        warnings.append(f"後處理步驟「{step_name}」執行異常已跳過，已沿用前一步文字。")
        step_outputs[step_name] = current_text

    def _record_step_timeout(
        self,
        step_name: str,
        timeout_ms: int,
        current_text: str,
        step_outputs: dict[str, str],
        warnings: list[str],
        *,
        busy: bool = False,
    ) -> None:
        """記錄步驟逾時或併發已滿（不記文字內容）並將警告寫入 warnings。"""
        if busy:
            logger.warning(
                "後處理步驟同時執行數已達上限，已跳過並沿用前一步結果：step=%s timeout_ms=%d text_len=%d",
                step_name,
                timeout_ms,
                len(current_text),
            )
            warnings.append(
                f"後處理步驟「{step_name}」目前繁忙已跳過，已沿用前一步文字。"
            )
        else:
            logger.warning(
                "後處理步驟執行逾時，已跳過並沿用前一步結果：step=%s timeout_ms=%d text_len=%d",
                step_name,
                timeout_ms,
                len(current_text),
            )
            warnings.append(
                f"後處理步驟「{step_name}」執行逾時（超過 {timeout_ms} ms）已跳過，已沿用前一步文字。"
            )
        step_outputs[step_name] = current_text

    def run(self, raw_text: str) -> PipelineResult:
        """同步依序執行所有步驟，供單元測試與命令列腳本使用。"""
        current_text = raw_text
        locked_spans: tuple[TextSpan, ...] = ()
        all_corrections: list[Correction] = []
        step_outputs: dict[str, str] = {}
        warnings: list[str] = []

        for step in self._steps:
            context = StepContext(
                text=current_text,
                lexicon=self._lexicon,
                locked_spans=locked_spans,
                phonetic_index=self._phonetic_index,
            )
            timeout_ms = self._step_timeouts_ms.get(step.name)

            if timeout_ms is None:
                try:
                    result = step.process(context)
                except Exception as exc:  # noqa: BLE001 — 規格要求任何步驟例外都必須容錯跳過
                    self._record_step_failure(
                        step.name, current_text, exc, step_outputs, warnings
                    )
                    continue
            else:
                if not self._timeout_semaphore.acquire(blocking=False):
                    self._record_step_timeout(
                        step.name, timeout_ms, current_text, step_outputs, warnings, busy=True
                    )
                    continue

                def _run_with_release(
                    _step: PostProcessor = step,
                    _ctx: StepContext = context,
                ) -> StepResult:
                    try:
                        return _step.process(_ctx)
                    finally:
                        # 僅在背景工作真正完成後才釋放名額，防止逾時工作無限堆積
                        self._timeout_semaphore.release()

                try:
                    future = self._get_executor().submit(_run_with_release)
                except Exception as exc:  # noqa: BLE001
                    self._timeout_semaphore.release()
                    self._record_step_failure(
                        step.name, current_text, exc, step_outputs, warnings
                    )
                    continue

                try:
                    result = future.result(timeout=timeout_ms / 1000.0)
                except concurrent.futures.TimeoutError:
                    # 放棄遲到的未來結果，不影響本次回傳內容
                    self._record_step_timeout(
                        step.name, timeout_ms, current_text, step_outputs, warnings
                    )
                    continue
                except Exception as exc:  # noqa: BLE001
                    self._record_step_failure(
                        step.name, current_text, exc, step_outputs, warnings
                    )
                    continue

            current_text, locked_spans, all_corrections = self._apply_step_result(
                step.name,
                current_text,
                result,
                locked_spans,
                all_corrections,
                step_outputs,
            )

        traditional_text = step_outputs.get("opencc", raw_text)
        return PipelineResult(
            raw_text=raw_text,
            traditional_text=traditional_text,
            corrected_text=current_text,
            corrections=all_corrections,
            step_outputs=step_outputs,
            warnings=warnings,
        )

    async def run_async(self, raw_text: str) -> PipelineResult:
        """非同步依序執行所有步驟；有設逾時的步驟於背景執行緒池執行，絕不阻塞 event loop。"""
        current_text = raw_text
        locked_spans: tuple[TextSpan, ...] = ()
        all_corrections: list[Correction] = []
        step_outputs: dict[str, str] = {}
        warnings: list[str] = []

        loop = asyncio.get_running_loop()

        for step in self._steps:
            context = StepContext(
                text=current_text,
                lexicon=self._lexicon,
                locked_spans=locked_spans,
                phonetic_index=self._phonetic_index,
            )
            timeout_ms = self._step_timeouts_ms.get(step.name)

            if timeout_ms is None:
                try:
                    result = step.process(context)
                except Exception as exc:  # noqa: BLE001 — 規格要求任何步驟例外都必須容錯跳過
                    self._record_step_failure(
                        step.name, current_text, exc, step_outputs, warnings
                    )
                    continue
            else:
                if not self._timeout_semaphore.acquire(blocking=False):
                    self._record_step_timeout(
                        step.name, timeout_ms, current_text, step_outputs, warnings, busy=True
                    )
                    continue

                def _run_with_release(
                    _step: PostProcessor = step,
                    _ctx: StepContext = context,
                ) -> StepResult:
                    try:
                        return _step.process(_ctx)
                    finally:
                        # 僅在背景工作真正結束時歸還名額，限制同時執行的逾時工作上限
                        self._timeout_semaphore.release()

                try:
                    fut = loop.run_in_executor(self._get_executor(), _run_with_release)
                except Exception as exc:  # noqa: BLE001
                    self._timeout_semaphore.release()
                    self._record_step_failure(
                        step.name, current_text, exc, step_outputs, warnings
                    )
                    continue

                try:
                    result = await asyncio.wait_for(fut, timeout=timeout_ms / 1000.0)
                except TimeoutError:
                    # 逾時後立即跳過，背景執行緒稍後完成的結果直接丟棄，不影響本次回應
                    self._record_step_timeout(
                        step.name, timeout_ms, current_text, step_outputs, warnings
                    )
                    continue
                except Exception as exc:  # noqa: BLE001
                    self._record_step_failure(
                        step.name, current_text, exc, step_outputs, warnings
                    )
                    continue

            current_text, locked_spans, all_corrections = self._apply_step_result(
                step.name,
                current_text,
                result,
                locked_spans,
                all_corrections,
                step_outputs,
            )

        traditional_text = step_outputs.get("opencc", raw_text)
        return PipelineResult(
            raw_text=raw_text,
            traditional_text=traditional_text,
            corrected_text=current_text,
            corrections=all_corrections,
            step_outputs=step_outputs,
            warnings=warnings,
        )
