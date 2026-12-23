"""詞庫載入驗證與明確誤辨替換步驟（LexiconStep）。

功能包含：
1. 合併載入 lexicon/lexicon.yaml（手動維護，只讀）與 lexicon/user_lexicon.yaml（App 寫入，可選）。
2. 嚴格驗證 YAML 結構與欄位型別，格式錯誤時以繁體中文明確指出「檔案名稱、第幾筆、欄位名稱」。
3. 雙檔衝突時一律以 lexicon.yaml 為準，並於 log 紀錄衝突警告（不記錄實際詞彙內容）。
4. 將所有保護詞、誤辨詞與英文正規化詞彙編譯為單一 regex，依長度由長到短排序，
   以單次掃描完成替換（不連鎖替換、支援保護詞擋誤傷、英文不分大小寫且遵守字詞邊界）。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml

from app.postprocess.base import Correction, StepContext, StepResult, TextSpan

logger = logging.getLogger(__name__)

# 判斷字串是否包含 ASCII 英文字母（用於決定是否套用不分大小寫與字詞邊界）
_HAS_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
_ASCII_WORD_CHAR_RE = re.compile(r"[A-Za-z0-9_]")


class LexiconFormatError(ValueError):
    """詞庫 YAML 格式或欄位驗證失敗時拋出的例外。"""


@dataclass(frozen=True)
class CorrectionRule:
    """單筆明確誤辨對照規則。"""

    wrong: str
    right: str
    protect: tuple[str, ...] = ()


@dataclass(frozen=True)
class LexiconData:
    """合併驗證後的不可變詞庫資料快照。"""

    terms_by_category: dict[str, tuple[str, ...]]
    corrections: tuple[CorrectionRule, ...]
    global_protect: tuple[str, ...]

    @property
    def all_terms(self) -> frozenset[str]:
        """回傳所有分類的正確詞集合。"""
        result: set[str] = set()
        for terms in self.terms_by_category.values():
            result.update(terms)
        return frozenset(result)

    @property
    def all_protect(self) -> frozenset[str]:
        """回傳全域保護詞與各規則保護詞的聯集。"""
        result: set[str] = set(self.global_protect)
        for rule in self.corrections:
            result.update(rule.protect)
        return frozenset(result)

    @property
    def terms_count(self) -> int:
        """回傳正確詞總數。"""
        return len(self.all_terms)

    @property
    def corrections_count(self) -> int:
        """回傳誤辨對照總數。"""
        return len(self.corrections)

    @property
    def protect_count(self) -> int:
        """回傳保護詞總數。"""
        return len(self.all_protect)


def _normalize_key(text: str) -> str:
    """產生詞彙比對鍵值：含 ASCII 英文字母者不分大小寫。"""
    if _HAS_ASCII_LETTER_RE.search(text):
        return text.lower()
    return text


def _validate_non_empty_str(
    value: Any,
    filename: str,
    section: str,
    index: int,
    field_name: str,
) -> str:
    """驗證欄位為非空字串，失敗時拋出指明檔案、筆數與欄位的中文錯誤。"""
    if not isinstance(value, str) or not value.strip():
        raise LexiconFormatError(
            f"詞庫檔案 {filename} 格式錯誤：{section} 第 {index} 筆的「{field_name}」欄位必須為非空字串"
        )
    return value.strip()


def _parse_manual_lexicon(path: Path) -> tuple[dict[str, list[str]], list[CorrectionRule], list[str]]:
    """讀取並驗證手動維護詞庫（lexicon.yaml）。"""
    filename = path.name
    if not path.is_file():
        raise LexiconFormatError(f"找不到主要詞庫檔案：{filename}")

    try:
        raw_data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise LexiconFormatError(
            f"詞庫檔案 {filename} YAML 語法解析失敗，請檢查縮排與冒號格式"
        ) from exc
    except OSError as exc:
        raise LexiconFormatError(f"無法讀取詞庫檔案 {filename}") from exc

    if raw_data is None:
        raw_data = {}
    if not isinstance(raw_data, dict):
        raise LexiconFormatError(f"詞庫檔案 {filename} 格式錯誤：根節點必須為物件（mapping）")

    # 1. 驗證 terms
    terms_by_category: dict[str, list[str]] = {}
    raw_terms = raw_data.get("terms", {})
    if raw_terms is None:
        raw_terms = {}
    if not isinstance(raw_terms, dict):
        raise LexiconFormatError(
            f"詞庫檔案 {filename} 格式錯誤：「terms」欄位必須為分類對應清單的物件"
        )
    for category, items in raw_terms.items():
        if not isinstance(category, str) or not category.strip():
            raise LexiconFormatError(
                f"詞庫檔案 {filename} 格式錯誤：「terms」包含無效的分類名稱"
            )
        if items is None:
            items = []
        if not isinstance(items, list):
            raise LexiconFormatError(
                f"詞庫檔案 {filename} 格式錯誤：terms.{category} 欄位必須為清單（list）"
            )
        cleaned_terms: list[str] = []
        for idx, item in enumerate(items, start=1):
            term = _validate_non_empty_str(item, filename, f"terms.{category}", idx, "詞彙")
            if term not in cleaned_terms:
                cleaned_terms.append(term)
        terms_by_category[category.strip()] = cleaned_terms

    # 2. 驗證 corrections
    corrections: list[CorrectionRule] = []
    seen_wrong_keys: dict[str, str] = {}
    raw_corrections = raw_data.get("corrections", [])
    if raw_corrections is None:
        raw_corrections = []
    if not isinstance(raw_corrections, list):
        raise LexiconFormatError(
            f"詞庫檔案 {filename} 格式錯誤：「corrections」欄位必須為清單（list）"
        )
    for idx, entry in enumerate(raw_corrections, start=1):
        if not isinstance(entry, dict):
            raise LexiconFormatError(
                f"詞庫檔案 {filename} 格式錯誤：corrections 第 {idx} 筆必須為物件（包含 wrong 與 right 欄位）"
            )
        if "wrong" not in entry:
            raise LexiconFormatError(
                f"詞庫檔案 {filename} 格式錯誤：corrections 第 {idx} 筆缺少必要欄位「wrong」"
            )
        if "right" not in entry:
            raise LexiconFormatError(
                f"詞庫檔案 {filename} 格式錯誤：corrections 第 {idx} 筆缺少必要欄位「right」"
            )
        wrong = _validate_non_empty_str(entry["wrong"], filename, "corrections", idx, "wrong")
        right = _validate_non_empty_str(entry["right"], filename, "corrections", idx, "right")
        if wrong == right:
            raise LexiconFormatError(
                f"詞庫檔案 {filename} 格式錯誤：corrections 第 {idx} 筆的「wrong」與「right」不可相同"
            )

        raw_rule_protect = entry.get("protect", [])
        if raw_rule_protect is None:
            raw_rule_protect = []
        if not isinstance(raw_rule_protect, list):
            raise LexiconFormatError(
                f"詞庫檔案 {filename} 格式錯誤：corrections 第 {idx} 筆的「protect」欄位必須為清單"
            )
        rule_protect: list[str] = []
        for p_idx, p_item in enumerate(raw_rule_protect, start=1):
            p_str = _validate_non_empty_str(
                p_item, filename, f"corrections 第 {idx} 筆 protect", p_idx, "protect"
            )
            rule_protect.append(p_str)

        w_key = _normalize_key(wrong)
        if w_key in seen_wrong_keys:
            raise LexiconFormatError(
                f"詞庫檔案 {filename} 格式錯誤：corrections 第 {idx} 筆的「wrong」欄位與先前項目重複"
            )
        seen_wrong_keys[w_key] = right
        corrections.append(CorrectionRule(wrong=wrong, right=right, protect=tuple(rule_protect)))

    # 3. 驗證 protect
    global_protect: list[str] = []
    raw_protect = raw_data.get("protect", [])
    if raw_protect is None:
        raw_protect = []
    if not isinstance(raw_protect, list):
        raise LexiconFormatError(
            f"詞庫檔案 {filename} 格式錯誤：「protect」欄位必須為清單（list）"
        )
    for idx, p_item in enumerate(raw_protect, start=1):
        p_str = _validate_non_empty_str(p_item, filename, "protect", idx, "詞彙")
        if p_str not in global_protect:
            global_protect.append(p_str)

    return terms_by_category, corrections, global_protect


def _parse_user_lexicon(
    path: Path | None,
) -> tuple[dict[str, list[str]], list[CorrectionRule], list[str]]:
    """讀取並驗證 App 動態寫入的使用者詞庫（user_lexicon.yaml）。

    檔案不存在時依規格視為空詞庫。
    支援兩種結構：
    - App 寫入的標準扁平清單：`entries: [{id, type, ...}, ...]`
    - 亦相容與 lexicon.yaml 相同的 `terms / corrections / protect` 結構（便於手動匯入或測試）。
    """
    if path is None or not path.is_file():
        return {}, [], []

    filename = path.name
    try:
        raw_data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise LexiconFormatError(
            f"詞庫檔案 {filename} YAML 語法解析失敗，請檢查檔案或改以 .bak 備份還原"
        ) from exc
    except OSError as exc:
        raise LexiconFormatError(f"無法讀取詞庫檔案 {filename}") from exc

    if raw_data is None:
        return {}, [], []
    if not isinstance(raw_data, dict):
        raise LexiconFormatError(f"詞庫檔案 {filename} 格式錯誤：根節點必須為物件")

    if "entries" not in raw_data and any(
        key in raw_data for key in ("terms", "corrections", "protect")
    ):
        return _parse_manual_lexicon(path)

    raw_entries = raw_data.get("entries", [])
    if raw_entries is None:
        raw_entries = []
    if not isinstance(raw_entries, list):
        raise LexiconFormatError(
            f"詞庫檔案 {filename} 格式錯誤：「entries」欄位必須為清單（list）"
        )

    terms_by_category: dict[str, list[str]] = {}
    corrections: list[CorrectionRule] = []
    global_protect: list[str] = []

    for idx, entry in enumerate(raw_entries, start=1):
        if not isinstance(entry, dict):
            raise LexiconFormatError(
                f"詞庫檔案 {filename} 格式錯誤：entries 第 {idx} 筆必須為物件"
            )
        entry_type = _validate_non_empty_str(entry.get("type"), filename, "entries", idx, "type")
        if entry_type == "correction":
            wrong = _validate_non_empty_str(
                entry.get("wrong"), filename, "entries", idx, "wrong"
            )
            right = _validate_non_empty_str(
                entry.get("right"), filename, "entries", idx, "right"
            )
            if wrong == right:
                raise LexiconFormatError(
                    f"詞庫檔案 {filename} 格式錯誤：entries 第 {idx} 筆的「wrong」與「right」不可相同"
                )
            corrections.append(CorrectionRule(wrong=wrong, right=right))
        elif entry_type == "term":
            term = _validate_non_empty_str(entry.get("term"), filename, "entries", idx, "term")
            category = _validate_non_empty_str(
                entry.get("category", "other"), filename, "entries", idx, "category"
            )
            bucket = terms_by_category.setdefault(category, [])
            if term not in bucket:
                bucket.append(term)
        elif entry_type == "protect":
            phrase = _validate_non_empty_str(
                entry.get("phrase"), filename, "entries", idx, "phrase"
            )
            if phrase not in global_protect:
                global_protect.append(phrase)
        else:
            raise LexiconFormatError(
                f"詞庫檔案 {filename} 格式錯誤：entries 第 {idx} 筆的「type」欄位不支援（僅支援 correction、term、protect）"
            )

    return terms_by_category, corrections, global_protect


def load_lexicon(
    lexicon_path: Path,
    user_lexicon_path: Path | None = None,
) -> LexiconData:
    """載入並合併主詞庫與使用者詞庫。

    衝突規則：若 user_lexicon.yaml 與 lexicon.yaml 存在同一誤辨詞對應不同正確詞，
    一律以 lexicon.yaml 為準，並寫入警告 log（僅記筆數與索引，不記錄實際詞彙）。
    """
    manual_terms, manual_corrections, manual_protect = _parse_manual_lexicon(lexicon_path)
    user_terms, user_corrections, user_protect = _parse_user_lexicon(user_lexicon_path)

    # 合併 terms
    merged_terms: dict[str, list[str]] = {
        cat: list(items) for cat, items in manual_terms.items()
    }
    for cat, items in user_terms.items():
        bucket = merged_terms.setdefault(cat, [])
        for item in items:
            if item not in bucket:
                bucket.append(item)

    # 合併 protect
    merged_protect: list[str] = list(manual_protect)
    for phrase in user_protect:
        if phrase not in merged_protect:
            merged_protect.append(phrase)

    # 合併 corrections（以 lexicon.yaml 為準）
    merged_corrections: list[CorrectionRule] = list(manual_corrections)
    manual_wrong_map: dict[str, str] = {
        _normalize_key(rule.wrong): rule.right for rule in manual_corrections
    }
    seen_user_keys: set[str] = set()
    conflict_count = 0

    for idx, rule in enumerate(user_corrections, start=1):
        key = _normalize_key(rule.wrong)
        if key in manual_wrong_map:
            if manual_wrong_map[key] != rule.right:
                conflict_count += 1
                # 嚴格遵守隱私原則：log 不輸出實際詞彙，僅記錄檔案與第幾筆衝突
                logger.warning(
                    "詞庫合併衝突，已以主詞庫為準：source=user_lexicon entry_index=%d",
                    idx,
                )
            continue
        if key in seen_user_keys:
            continue
        seen_user_keys.add(key)
        merged_corrections.append(rule)

    if conflict_count > 0:
        logger.warning("詞庫合併完成，共略過 %d 筆與主詞庫衝突的使用者誤辨規則", conflict_count)

    return LexiconData(
        terms_by_category={cat: tuple(items) for cat, items in merged_terms.items()},
        corrections=tuple(merged_corrections),
        global_protect=tuple(merged_protect),
    )


def _build_token_regex(token: str) -> str:
    """將單一詞彙轉換為 regex 片段。

    規則：
    - 含 ASCII 英文字母時，套用不分大小寫旗標 `(?i:...)`。
    - 若開頭或結尾為 ASCII 英數／底線字元，加上負向零寬斷言作為字詞邊界，
      避免誤改其他英文單字的中間片段。
    """
    escaped = re.escape(token)
    if _HAS_ASCII_LETTER_RE.search(token):
        core = f"(?i:{escaped})"
    else:
        core = escaped

    prefix = r"(?<![A-Za-z0-9_])" if _ASCII_WORD_CHAR_RE.match(token[0]) else ""
    suffix = r"(?![A-Za-z0-9_])" if _ASCII_WORD_CHAR_RE.match(token[-1]) else ""
    return f"{prefix}{core}{suffix}"


class LexiconStep:
    """明確誤辨對照與英文詞大小寫正規化步驟（單一 regex 單次掃描）。"""

    def __init__(self, lexicon: LexiconData) -> None:
        self._lexicon = lexicon
        self._protect_keys: set[str] = set()
        self._replace_map: dict[str, str] = {}
        self._pattern: re.Pattern[str] | None = None
        self._compile()

    @property
    def name(self) -> str:
        """回傳步驟名稱。"""
        return "lexicon"

    def _compile(self) -> None:
        """將所有保護詞、誤辨詞與英文正確詞編譯為單一長詞優先的 regex。"""
        # 1. 收集所有保護詞（最高優先）
        all_protect = list(self._lexicon.all_protect)
        for phrase in all_protect:
            self._protect_keys.add(_normalize_key(phrase))

        # 2. 收集明確誤辨對照
        for rule in self._lexicon.corrections:
            key = _normalize_key(rule.wrong)
            if key not in self._protect_keys:
                self._replace_map[key] = rule.right

        # 3. 收集含英文字母的正確詞，支援大小寫正規化（例如 Foodpanda -> foodpanda）
        for term in self._lexicon.all_terms:
            if _HAS_ASCII_LETTER_RE.search(term):
                key = _normalize_key(term)
                if key not in self._protect_keys and key not in self._replace_map:
                    self._replace_map[key] = term

        # 統一收集要編入 regex 的詞條：(詞彙文字, 優先權：保護詞 0 優先於替換詞 1)
        token_entries: dict[str, tuple[str, int]] = {}
        for phrase in all_protect:
            token_entries[_normalize_key(phrase)] = (phrase, 0)
        for rule in self._lexicon.corrections:
            key = _normalize_key(rule.wrong)
            token_entries.setdefault(key, (rule.wrong, 1))
        for term in self._lexicon.all_terms:
            if _HAS_ASCII_LETTER_RE.search(term):
                key = _normalize_key(term)
                token_entries.setdefault(key, (term, 1))

        if not token_entries:
            self._pattern = None
            return

        # 依長度由長到短排序；同長度時保護詞優先於替換詞
        sorted_tokens = sorted(
            token_entries.values(),
            key=lambda item: (-len(item[0]), item[1], item[0]),
        )
        regex_parts = [_build_token_regex(tok) for tok, _ in sorted_tokens]
        self._pattern = re.compile("|".join(regex_parts))

    def process(self, context: StepContext) -> StepResult:
        """對輸入文字執行單次掃描替換，並記錄所有修正與保護區段。"""
        text = context.text
        locked_spans = context.locked_spans
        if not text or self._pattern is None:
            return StepResult(text=text)

        out_parts: list[str] = []
        corrections: list[Correction] = []
        protected_spans: list[TextSpan] = []

        last_end = 0
        out_len = 0

        for match in self._pattern.finditer(text):
            m_start, m_end = match.span()

            # 若命中的區段與上游已鎖定區段重疊，略過不改動
            if any(m_start < le and m_end > ls for ls, le in locked_spans):
                continue

            # 補上前面未命中的原文片段
            if m_start > last_end:
                prefix = text[last_end:m_start]
                out_parts.append(prefix)
                out_len += len(prefix)

            matched_text = match.group(0)
            key = _normalize_key(matched_text)

            if key in self._protect_keys:
                # 保護詞維持原樣，同時標記為受保護區段供後續 PhoneticStep 略過
                out_parts.append(matched_text)
                protected_spans.append((out_len, out_len + len(matched_text)))
                out_len += len(matched_text)
            elif key in self._replace_map:
                target = self._replace_map[key]
                out_parts.append(target)
                if matched_text != target:
                    corrections.append(
                        Correction(
                            from_text=matched_text,
                            to=target,
                            step=self.name,
                            start=out_len,
                        )
                    )
                # 無論是否實際改字，詞庫已確認此區段為正確詞，後續 PhoneticStep 不應再動
                protected_spans.append((out_len, out_len + len(target)))
                out_len += len(target)
            else:
                out_parts.append(matched_text)
                out_len += len(matched_text)

            last_end = m_end

        if last_end < len(text):
            out_parts.append(text[last_end:])

        return StepResult(
            text="".join(out_parts),
            corrections=corrections,
            protected_spans=protected_spans,
        )
