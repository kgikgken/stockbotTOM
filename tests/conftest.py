"""テスト共通: リポジトリ直下を import できるようにし、yfinance が無い環境では空の代わりを置く。

テストはネットワークを使わない（yfinance・LINE・JPX には触らない）。
"""
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if "yfinance" not in sys.modules:
    try:
        import yfinance  # noqa: F401
    except Exception:
        sys.modules["yfinance"] = types.ModuleType("yfinance")
