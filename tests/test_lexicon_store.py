"""UserLexiconStore 讀寫、驗證、衝突偵測、備份與容錯單元測試。"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest

from app.errors import AppError, ErrorCode
from app.lexicon_store import UserLexiconStore
from app.schemas import LexiconEntryCreate


def _create_manual_lexicon(path: Path) -> Path:
    """建立測試用主詞庫檔。"""
    path.write_text(
        "terms:\n"
        "  stock: [天鈺, 台積電]\n"
        "corrections:\n"
        "  - { wrong: 章魚鴨, right: 薑母鴨 }\n"
        "protect:\n"
        "  - 叫我主管\n",
        encoding="utf-8",
    )
    return path


def test_missing_user_lexicon_treated_as_empty(tmp_path: Path) -> None:
    """user_lexicon.yaml 不存在時視為空的。"""
    manual = _create_manual_lexicon(tmp_path / "lexicon.yaml")
    user_path = tmp_path / "user_lexicon.yaml"
    store = UserLexiconStore(manual, user_path)

    entries = asyncio.run(store.list_entries())
    assert entries == []
    assert not user_path.exists()


def test_add_list_delete_and_backup_created(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """驗證新增、列表、刪除、.bak 備份產生，且 log 不記錄詞庫文字內容。"""
    manual = _create_manual_lexicon(tmp_path / "lexicon.yaml")
    user_path = tmp_path / "user_lexicon.yaml"
    store = UserLexiconStore(manual, user_path)

    with caplog.at_level(logging.INFO):
        e1 = asyncio.run(
            store.add_entry(
                LexiconEntryCreate(type="correction", wrong="天玉", right="天鈺")
            )
        )
        e2 = asyncio.run(
            store.add_entry(
                LexiconEntryCreate(type="term", term="聯詠", category="stock")
            )
        )
        e3 = asyncio.run(
            store.add_entry(LexiconEntryCreate(type="protect", phrase="天玉街"))
        )

    assert user_path.is_file()
    # 第二次以後寫入前會產生備份檔
    assert store.backup_path.is_file()

    listed = asyncio.run(store.list_entries())
    assert [item.id for item in listed] == [e1.id, e2.id, e3.id]

    # 刪除其中一筆
    asyncio.run(store.delete_entry(e2.id))
    after_del = asyncio.run(store.list_entries())
    assert [item.id for item in after_del] == [e1.id, e3.id]

    # 刪除不存在的 id 回傳 ENTRY_NOT_FOUND (404)
    with pytest.raises(AppError) as exc_not_found:
        asyncio.run(store.delete_entry("nonexistent"))
    assert exc_not_found.value.code == ErrorCode.ENTRY_NOT_FOUND
    assert exc_not_found.value.status_code == 404

    # 隱私檢查：log 不得包含任何詞彙內容
    for rec in caplog.records:
        for secret_word in ("天玉", "天鈺", "聯詠", "天玉街"):
            assert secret_word not in rec.message


def test_validation_errors(tmp_path: Path) -> None:
    """驗證各種欄位格式錯誤均回傳 INVALID_ENTRY (422)。"""
    manual = _create_manual_lexicon(tmp_path / "lexicon.yaml")
    store = UserLexiconStore(manual, tmp_path / "user_lexicon.yaml")

    bad_payloads = [
        # 空白字串
        LexiconEntryCreate(type="correction", wrong="   ", right="天鈺"),
        # 超過 20 字
        LexiconEntryCreate(type="correction", wrong="一" * 21, right="天鈺"),
        # 含換行與控制字元
        LexiconEntryCreate(type="correction", wrong="叫我\n主", right="教我煮"),
        LexiconEntryCreate(type="protect", phrase="保護\x00詞"),
        # 誤辨詞與正確詞相同
        LexiconEntryCreate(type="correction", wrong="天鈺", right="天鈺"),
        # 缺少必要欄位
        LexiconEntryCreate(type="term", term=None, category="stock"),
    ]
    for payload in bad_payloads:
        with pytest.raises(AppError) as exc_info:
            asyncio.run(store.add_entry(payload))
        assert exc_info.value.code == ErrorCode.INVALID_ENTRY
        assert exc_info.value.status_code == 422


def test_conflict_detection_explains_existing_entry(tmp_path: Path) -> None:
    """驗證與既有項目衝突時回傳 LEXICON_CONFLICT (409) 且訊息說明衝突對象。"""
    manual = _create_manual_lexicon(tmp_path / "lexicon.yaml")
    store = UserLexiconStore(manual, tmp_path / "user_lexicon.yaml")

    # 與既有誤辨對照衝突
    with pytest.raises(AppError) as exc1:
        asyncio.run(
            store.add_entry(
                LexiconEntryCreate(type="correction", wrong="章魚鴨", right="別的詞")
            )
        )
    assert exc1.value.code == ErrorCode.LEXICON_CONFLICT
    assert exc1.value.status_code == 409
    assert "章魚鴨" in exc1.value.message

    # 誤辨詞是既有正確詞
    with pytest.raises(AppError) as exc2:
        asyncio.run(
            store.add_entry(
                LexiconEntryCreate(type="correction", wrong="台積電", right="聯發科")
            )
        )
    assert exc2.value.code == ErrorCode.LEXICON_CONFLICT
    assert "台積電" in exc2.value.message

    # 誤辨詞是既有保護詞
    with pytest.raises(AppError) as exc3:
        asyncio.run(
            store.add_entry(
                LexiconEntryCreate(type="correction", wrong="叫我主管", right="教我煮管")
            )
        )
    assert exc3.value.code == ErrorCode.LEXICON_CONFLICT
    assert "叫我主管" in exc3.value.message


def test_write_failure_keeps_original_file_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """驗證原子寫入失敗時，原本的 user_lexicon.yaml 內容完全維持不變。"""
    manual = _create_manual_lexicon(tmp_path / "lexicon.yaml")
    user_path = tmp_path / "user_lexicon.yaml"
    store = UserLexiconStore(manual, user_path)

    asyncio.run(
        store.add_entry(
            LexiconEntryCreate(type="correction", wrong="舊誤辨", right="舊正確")
        )
    )
    original_content = user_path.read_text(encoding="utf-8")

    # 模擬 os.replace 寫入失敗
    def _fail_replace(src: object, dst: object) -> None:
        del src, dst
        raise OSError("模擬磁碟已滿")

    monkeypatch.setattr("app.lexicon_store.os.replace", _fail_replace)

    with pytest.raises(AppError) as exc_info:
        asyncio.run(
            store.add_entry(
                LexiconEntryCreate(type="correction", wrong="新誤辨", right="新正確")
            )
        )
    assert exc_info.value.code == ErrorCode.LEXICON_WRITE_FAILED
    assert exc_info.value.status_code == 500
    assert user_path.read_text(encoding="utf-8") == original_content
    # 確認沒有殘留暫存檔
    assert list(tmp_path.glob("user_lexicon.yaml.tmp.*")) == []
