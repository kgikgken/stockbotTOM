"""本人の記録を読む（data は bnf/records/*.csv）。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DIR = Path(__file__).resolve().parent / "records"


def holds() -> pd.DataFrame:
    """持ち越しの一覧（1行 = 1銘柄）。date は買って持ち越した日。"""
    return pd.read_csv(DIR / "holds.csv", dtype={"code": str}, parse_dates=["date"], comment="#")


def pnl() -> pd.DataFrame:
    """本人が書き込んだ毎日の損益（万円）と資産（万円）。"""
    return pd.read_csv(DIR / "pnl.csv", parse_dates=["date"], comment="#")
