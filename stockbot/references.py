"""参照データの更新: 銘柄リスト（JPX の上場銘柄一覧、7日ごと）と決算発表予定日（毎回）。

取れなかったときは前のファイルをそのまま使う（日報は止めない）。いつ更新したかは
data/reference/updated.json に残す。
"""
from __future__ import annotations

import json
from datetime import date, timedelta

import pandas as pd

from . import jpx
from .config import ROOT, path

META = ROOT / "data" / "reference" / "updated.json"
UNIVERSE_EVERY_DAYS = 7
UNIVERSE_MIN_ROWS = 3000       # これより少なければ取り違え（ページの形が変わった等）とみなして使わない
EARNINGS_KEEP_DAYS = 30        # 発表が終わった予定をどれだけ残すか


def load_meta() -> dict:
    try:
        return json.loads(META.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_meta(meta: dict) -> None:
    META.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def _write_csv(df: pd.DataFrame, p) -> None:
    df.to_csv(p, index=False, encoding="utf-8", lineterminator="\n")


def refresh(today: date, log=print, fetch_universe=None, fetch_earnings=None) -> dict:
    """戻り値: {"universe": "...", "earnings": "..."}（記録とログ用の短い説明）"""
    fetch_universe = fetch_universe or jpx.fetch_universe
    fetch_earnings = fetch_earnings or jpx.fetch_earnings
    meta = load_meta()
    out = {}

    # 銘柄リスト
    last = meta.get("universe")
    due = last is None or (today - date.fromisoformat(last)).days >= UNIVERSE_EVERY_DAYS
    if due:
        try:
            uni = fetch_universe()
            if len(uni) >= UNIVERSE_MIN_ROWS:
                old = pd.read_csv(path("universe"), dtype=str)
                added = sorted(set(uni["ticker"]) - set(old["ticker"]))
                removed = sorted(set(old["ticker"]) - set(uni["ticker"]))
                _write_csv(uni, path("universe"))
                meta["universe"] = today.isoformat()
                out["universe"] = f"更新 {len(uni)} 銘柄（追加 {len(added)}・削除 {len(removed)}）"
            else:
                out["universe"] = f"取れた行が少ない（{len(uni)}）ので前のまま"
        except Exception as e:
            out["universe"] = f"取得に失敗したので前のまま: {e!r}"[:200]
    else:
        out["universe"] = f"前回 {last} に更新済み"

    # 決算発表予定日
    try:
        new = fetch_earnings()
        p = path("earnings")
        old = pd.read_csv(p, dtype=str) if p.exists() else None
        keep_from = (today - timedelta(days=EARNINGS_KEEP_DAYS)).isoformat()
        merged = jpx.merge_earnings(old, new, keep_from)
        _write_csv(merged, p)
        meta["earnings"] = today.isoformat()
        out["earnings"] = f"{len(new)} 件取得、{len(merged)} 件を保存"
    except Exception as e:
        out["earnings"] = f"取得に失敗したので前のまま: {e!r}"[:200]

    save_meta(meta)
    for k, v in out.items():
        log(f"references: {k} {v}")
    return out
