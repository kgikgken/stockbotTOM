"""IR BANK（https://irbank.net/）の一括 CSV の形を見るだけ（列名・件数・欠け方・見本）。株価も成績も使わない。"""
import io
import sys
import time

import pandas as pd
import requests

KINDS = ("fy-balance-sheet", "fy-cash-flow-statement", "fy-profit-and-loss", "fy-stock-dividend")
UA = {"User-Agent": "stockbotTOM personal research (https://github.com/kgikgken/stockbotTOM)"}


def get(year: int, kind: str) -> str:
    u = f"https://f.irbank.net/files/00{year:02d}/{kind}.csv"
    r = requests.get(u, headers=UA, timeout=60)
    print(u, r.status_code, r.headers.get("content-type"), len(r.content))
    r.raise_for_status()
    time.sleep(3)
    return r.content.decode("utf-8-sig", errors="replace")


for year in (18, 24):
    for kind in KINDS:
        text = get(year, kind)
        lines = text.splitlines()
        print("  先頭3行:", *[x[:200] for x in lines[:3]], sep="\n    ")
        k = next(i for i, x in enumerate(lines[:5]) if x.split(",")[0].strip('"') in ("コード", "証券コード", "code"))
        d = pd.read_csv(io.StringIO("\n".join(lines[k:])), dtype=str)
        print("  行", len(d), "銘柄", d.iloc[:, 0].nunique(), "列", list(d.columns))
        print("  欠け（- か空）%:", {c: round(float(d[c].isin(["-", "", "--"]).mean() + d[c].isna().mean()) * 100, 1) for c in d.columns})
        print("  年度の多い順:", d.iloc[:, 1].value_counts().head(6).to_dict())
        print(d[d.iloc[:, 0].isin(["7203", "8118", "9432", "8306"])].to_string())
sys.exit(0)
