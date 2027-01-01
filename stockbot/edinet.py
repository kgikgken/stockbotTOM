"""金融庁 EDINET の有価証券報告書を取って、決算の数字を読む。

API（Version 2）の説明: https://disclosure2dl.edinet-fsa.go.jp/guide/static/disclosure/WZEK0110.html
キーは環境変数 EDINET_API_KEY（GitHub の Secret）。**キーや、キーの入った URL は、どこにも出さない。**
読むのは type=5 の CSV（XBRL を表にしたもの。UTF-16・タブ区切り）。1行が「要素ID・項目名・コンテキストID・…・値」。
"""
from __future__ import annotations

import csv
import io
import re
import sys
import time
import zipfile

import requests

BASE = "https://api.edinet-fsa.go.jp/api/v2"
CONTEXT = re.compile(r"^(CurrentYear|Prior[1-4]Year)(Instant|Duration)(_NonConsolidatedMember)?$")
NON = "_NonConsolidatedMember"
DEI = ("SecurityCodeDEI", "AccountingStandardsDEI", "WhetherConsolidatedFinancialStatementsArePreparedDEI",
       "CurrentFiscalYearStartDateDEI", "CurrentFiscalYearEndDateDEI", "TypeOfCurrentPeriodDEI", "AmendmentFlagDEI")
MAX_VALUE = 40                                # これより長い値は文章なので捨てる

Row = tuple[str, str, str, str]               # 要素名（接頭辞なし）・項目名・コンテキスト・値


class EdinetError(RuntimeError):
    pass


class Client:
    def __init__(self, key: str, pause: float = 0.6, log=print, session=None, sleep=time.sleep):
        if not key:
            raise EdinetError("EDINET_API_KEY が無い（GitHub の Secret に入れる）")
        self._key, self.pause, self.log, self.sleep = key, pause, log, sleep
        self.http = session or requests.Session()

    def _get(self, path: str, params: dict) -> bytes:
        last = ""
        for k in range(6):
            try:
                r = self.http.get(BASE + path, params={**params, "Subscription-Key": self._key}, timeout=90)
            except requests.RequestException as e:
                last = type(e).__name__               # 文面には URL（キー入り）が入るので、種類だけ
                self.sleep(5 * (k + 1))
                continue
            self.sleep(self.pause)
            if r.status_code == 200:
                if r.content[:1] == b"{" and re.search(rb'"StatusCode"\s*:\s*40[13]', r.content[:300]):
                    raise EdinetError("EDINET に断られた（キーが違うか、まだ有効になっていない）")
                return r.content
            last = f"HTTP {r.status_code}"
            if r.status_code in (400, 401, 403, 404):
                raise EdinetError(f"{path}: {last}")
            self.sleep(60 * (k + 1) if r.status_code == 429 else 10 * (k + 1))
        raise EdinetError(f"{path}: 6回失敗（{last}）")

    def listing(self, day: str) -> list[dict]:
        """その日に出た書類の一覧。"""
        import json

        d = json.loads(self._get("/documents.json", {"date": day, "type": 2}))
        return d.get("results") or []

    def rows(self, doc_id: str) -> list[Row]:
        return rows_from_zip(self._get(f"/documents/{doc_id}", {"type": 5}))


def annual(results: list[dict]) -> list[dict]:
    """上場会社の有価証券報告書（訂正・取り下げは除く）だけ。"""
    out = []
    for r in results:
        if (r.get("docTypeCode") == "120" and r.get("ordinanceCode") == "010" and r.get("formCode") == "030000"
                and r.get("secCode") and str(r.get("withdrawalStatus", "0")) == "0" and str(r.get("csvFlag", "0")) == "1"
                and r.get("periodStart") and r.get("periodEnd")):
            out.append({"doc": r["docID"], "ticker": str(r["secCode"])[:4] + ".T", "fy_start": r["periodStart"],
                        "fy_end": r["periodEnd"], "submitted": str(r.get("submitDateTime") or "")[:10]})
    return out


def rows_from_zip(data: bytes) -> list[Row]:
    """CSV（ZIP）から、当期〜4期前の数字と、書類の基本情報だけを取り出す。文章は捨てる。"""
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise EdinetError("CSV の ZIP が開けない") from e
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    out: list[Row] = []
    names = [n for n in z.namelist() if re.search(r"(^|/)jpcrp[^/]*\.csv$", n)]
    for n in sorted(names):
        text = z.read(n).decode("utf-16", errors="replace")
        for r in csv.reader(io.StringIO(text), delimiter="\t"):
            if len(r) < 9:
                continue
            name, label, ctx, value = r[0].split(":")[-1], r[1], r[2], r[-1].strip()
            if len(value) > MAX_VALUE:
                continue
            if ctx == "FilingDateInstant":
                if name in DEI:
                    out.append((name, label, ctx, value))
            elif CONTEXT.match(ctx) and number(value) is not None:
                out.append((name, label, ctx, value))
    if _consolidated(out):                            # 連結がある会社の単体は、経営指標（発行済株式数など）だけ残す
        out = [r for r in out if not r[2].endswith(NON) or r[0].endswith("SummaryOfBusinessResults")]
    return out


def number(s: str) -> float | None:
    s = s.strip().replace(",", "")
    if not s or s in ("－", "-", "―", "—"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _consolidated(rows: list[Row]) -> bool:
    return any(n == "WhetherConsolidatedFinancialStatementsArePreparedDEI" and v.lower() == "true" for n, _, _, v in rows)


# ==========================================
# 決算の数字を読む
# ==========================================

S = "SummaryOfBusinessResults"                # 主要な経営指標等の推移（5期分）
ASSETS = ("Assets", "AssetsIFRS", "TotalAssets" + S, "TotalAssetsIFRS" + S)
ASSETS_5 = ("TotalAssets" + S, "TotalAssetsIFRS" + S)
NET_INCOME = ("ProfitLossAttributableToOwnersOfParent", "ProfitLossAttributableToOwnersOfParentIFRS",
              "ProfitLossAttributableToOwnersOfParent" + S, "ProfitLossAttributableToOwnersOfParentIFRS" + S,
              "ProfitLoss", "NetIncomeLoss" + S)
CFO = ("NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesIFRS",
       "NetCashProvidedByUsedInOperatingActivities" + S, "CashFlowsFromUsedInOperatingActivitiesIFRS" + S)
SALES = ("NetSales" + S, "RevenueIFRS" + S, "Revenue2IFRS" + S, "NetSalesIFRS" + S, "OperatingRevenue1" + S, "OperatingRevenue2" + S,
         "GrossOperatingRevenue" + S, "NetSales", "RevenueIFRS", "Revenue2IFRS", "NetSalesIFRS", "OperatingRevenue1", "OperatingRevenue2")
SALES_LABEL = re.compile(r"^(売上高|売上収益|営業収益|営業収入|純売上高|事業収益|完成工事高|総売上高|売上及び営業収入|収益)")
GROSS = ("GrossProfit", "GrossProfitIFRS")
GROSS_LABEL = re.compile(r"^(売上総利益|営業総利益|売上総損失|完成工事総利益|差引売上総利益)")
COST = ("CostOfSales", "CostOfSalesIFRS")
OPERATING = ("OperatingIncome", "OperatingProfitLossIFRS", "OperatingIncomeLoss" + S, "OperatingProfitLossIFRS" + S)
CURRENT_ASSETS = ("CurrentAssets", "CurrentAssetsIFRS")
CURRENT_LIABILITIES = ("CurrentLiabilities", "TotalCurrentLiabilitiesIFRS", "CurrentLiabilitiesIFRS")
LIABILITIES = ("Liabilities", "LiabilitiesIFRS")
FIXED = ("PropertyPlantAndEquipment", "PropertyPlantAndEquipmentIFRS")
SECURITIES = ("InvestmentSecurities",)
CASH = ("CashAndDeposits", "CashAndCashEquivalentsIFRS", "CashAndCashEquivalents" + S)
OWNERS_IFRS = ("EquityAttributableToOwnersOfParentIFRS", "EquityAttributableToOwnersOfParentIFRS" + S)
BPS_LABEL = re.compile(r"^[1１]株当たり(純資産額|親会社(の)?所有者(に)?帰属(する)?持分)")
ISSUED = ("TotalNumberOfIssuedShares" + S,)
LONG_DEBT = ("BondsPayable", "LongTermLoansPayable", "ConvertibleBondTypeBondsWithSubscriptionRightsToShares",
             "BondsWithSubscriptionRightsToSharesNCL", "LongTermLoansPayableToSubsidiariesAndAffiliates",
             "LongTermLoansPayableToShareholdersDirectorsOrEmployees")
LONG_DEBT_IFRS = re.compile(r"(Bond|Borrowing|Loan|InterestBearing|LongTermDebt).*NCLIFRS$")
SHORT_DEBT = ("ShortTermLoansPayable", "CurrentPortionOfLongTermLoansPayable", "CurrentPortionOfBonds", "CommercialPapersLiabilities",
              "CurrentPortionOfConvertibleBondTypeBondsWithSubscriptionRightsToShares")
SHORT_DEBT_IFRS = re.compile(r"(Bond|Borrowing|Loan|InterestBearing|CommercialPaper).*(?<!N)CLIFRS$")
ISSUE_LABEL = re.compile(r"株式の発行による収入")
NOT_ISSUE = re.compile(r"非支配|少数株主|子会社|優先")


def fields(rows: list[Row]) -> dict:
    """1通の報告書から、判定に使う数字。無いものは None。0＝当期、1＝前期、2＝前々期。"""
    v: dict[tuple[str, str], float] = {}
    label: dict[str, str] = {}
    meta: dict[str, str] = {}
    for name, lab, ctx, val in rows:
        if ctx == "FilingDateInstant":
            meta.setdefault(name, val)
            continue
        x = number(val)
        if x is not None:
            v.setdefault((name, ctx), x)
            label.setdefault(name, lab)
    cons = meta.get("WhetherConsolidatedFinancialStatementsArePreparedDEI", "").lower() == "true"
    suf = "" if cons else NON
    year = ("CurrentYear", "Prior1Year", "Prior2Year")

    def at(name: str, t: int, kind: str) -> float | None:
        return v.get((name, f"{year[t]}{kind}{suf}"))

    def first(names, t: int, kind: str) -> float | None:
        return next((x for x in (at(n, t, kind) for n in names) if x is not None), None)

    def same(names, kind: str, n_years: int = 2) -> list[float | None]:
        """同じ要素で必要な年がそろうもの（年によって定義が変わらないように）。"""
        for n in names:
            got = [at(n, t, kind) for t in range(n_years)]
            if all(x is not None for x in got):
                return got
        return [None] * n_years

    def by_label(pat, only_summary: bool = False) -> list[str]:
        return [n for n, lab in label.items() if pat.search(lab) and (not only_summary or n.endswith(S))]

    def total(names, t: int) -> float:
        return sum(x for x in (at(n, t, "Instant") for n in names) if x is not None)

    d: dict = {"std": meta.get("AccountingStandardsDEI"), "cons": cons, "sec": meta.get("SecurityCodeDEI"),
               "fy_end_doc": meta.get("CurrentFiscalYearEndDateDEI")}
    a = same(ASSETS_5, "Instant", 3)
    d["a0"], d["a1"], d["a2"] = a if a[0] is not None else (*same(ASSETS, "Instant"), None)
    d["ni0"], d["ni1"] = same(NET_INCOME, "Duration")
    d["cfo0"] = first(CFO, 0, "Duration")
    d["s0"], d["s1"] = same(SALES, "Duration")
    if d["s0"] is None:
        d["s0"], d["s1"] = same(by_label(SALES_LABEL, True) + by_label(SALES_LABEL), "Duration")
    d["gp0"], d["gp1"] = same(GROSS, "Duration")
    if d["gp0"] is None:
        d["gp0"], d["gp1"] = same(by_label(GROSS_LABEL), "Duration")
    if d["gp0"] is None and d["s0"] is not None:
        c = same(COST, "Duration")
        if c[0] is not None:
            d["gp0"], d["gp1"] = d["s0"] - abs(c[0]), d["s1"] - abs(c[1])    # IFRS では費用をマイナスで書く会社がある
    d["op0"], d["op1"] = same(OPERATING, "Duration")
    d["ca0"], d["ca1"] = same(CURRENT_ASSETS, "Instant")
    d["cl0"], d["cl1"] = same(CURRENT_LIABILITIES, "Instant")
    debt = [n for n in label if n in LONG_DEBT or LONG_DEBT_IFRS.search(n)]
    d["ltd0"], d["ltd1"] = (total(debt, 0), total(debt, 1)) if d["cl0"] is not None else (None, None)
    short = [n for n in label if n in SHORT_DEBT or SHORT_DEBT_IFRS.search(n)]
    d["debt0"] = d["ltd0"] + total(short, 0) if d["ltd0"] is not None else None
    sold = [at(n, 0, "Duration") for n in by_label(ISSUE_LABEL) if not NOT_ISSUE.search(label[n])]
    d["issue"] = max([x for x in sold if x is not None], default=0.0) if d["cfo0"] is not None else None
    if str(d["std"]).upper().startswith("IFRS"):
        d["eq0"] = first(OWNERS_IFRS, 0, "Instant")
    else:
        na = first(("NetAssets",), 0, "Instant")
        d["eq0"] = None if na is None else na - total(("NonControllingInterests", "SubscriptionRightsToShares"), 0)
    d["bps0"] = next((x for x in (at(n, 0, "Instant") for n in by_label(BPS_LABEL, True)) if x is not None), None)
    d["shares"] = next((v[k] for k in ((ISSUED[0], "CurrentYearInstant" + NON), (ISSUED[0], "CurrentYearInstant")) if k in v), None)
    d["liab0"] = first(LIABILITIES, 0, "Instant")
    d["ppe0"] = first(FIXED, 0, "Instant")
    d["inv0"] = first(SECURITIES, 0, "Instant")
    d["cash0"] = first(CASH, 0, "Instant")
    return d


ITEMS = ("f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9")


def fscore(d: dict) -> dict:
    """ピオトロスキの9項目（1＝良い、0＝そうでない）。1つでも計算できなければ f は None。"""
    def ok(*names) -> bool:
        return all(d.get(n) is not None and d[n] == d[n] for n in names)

    out: dict = {k: None for k in ITEMS}
    if not ok("a0", "a1", "a2") or min(d["a0"], d["a1"], d["a2"]) <= 0:
        return {**out, "f": None}
    if ok("ni0", "ni1"):
        out["f1"] = int(d["ni0"] / d["a1"] > 0)
        out["f3"] = int(d["ni0"] / d["a1"] > d["ni1"] / d["a2"])
    if ok("cfo0"):
        out["f2"] = int(d["cfo0"] > 0)
    if ok("cfo0", "ni0"):
        out["f4"] = int(d["cfo0"] > d["ni0"])
    if ok("ltd0", "ltd1"):
        out["f5"] = int(d["ltd0"] / ((d["a0"] + d["a1"]) / 2) < d["ltd1"] / ((d["a1"] + d["a2"]) / 2))
    if ok("ca0", "ca1", "cl0", "cl1") and d["cl0"] > 0 and d["cl1"] > 0:
        out["f6"] = int(d["ca0"] / d["cl0"] > d["ca1"] / d["cl1"])
    if ok("issue"):
        out["f7"] = int(d["issue"] <= 0)
    if ok("s0", "s1") and d["s0"] > 0 and d["s1"] > 0:
        out["f9"] = int(d["s0"] / d["a1"] > d["s1"] / d["a2"])
        m = ("gp0", "gp1") if ok("gp0", "gp1") else ("op0", "op1")
        if ok(*m):
            out["f8"] = int(d[m[0]] / d["s0"] > d[m[1]] / d["s1"])
    out["f"] = None if any(out[k] is None for k in ITEMS) else sum(out[k] for k in ITEMS)
    return out
