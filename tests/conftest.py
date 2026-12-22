"""pytest 共用測試設定與專案根目錄路徑載入。"""

from __future__ import annotations

import sys
from pathlib import Path

# 確保直接執行 `pytest` 時能正確匯入專案根目錄下的 app 套件
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
