"""「憑依」がどれだけ本人に近いかを見るテスト。問題（場面）と答えを、当時の日足と本人の記録から作る。

    python -m bnf.study quiz PX.npz OUTDIR     … 問題 bnf_test_questions.md と答え bnf_test_answers.json
    python -m bnf.quiz score ANSWERS.json REPLY.json

使うのは、指示文（bnf/prompt.md）に例として入れていない日だけ。銘柄名・日付・指数の水準は伏せる。
"""
from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from . import records, rule, scene
from .features import market

PICK_DAYS = (("2004-04-14", 2), ("2005-03-02", 1))      # (日, 何問に分けるか)
SIZE = 40                                                # 1問の候補の数
CHOICES = {"A": "新しく大きく買って、持ち越す", "B": "少しだけ買う（打診）", "C": "買わない・見送る", "D": "持っている株を全部売る",
           "E": "持っている株をそのまま持ち越す"}


def _day(b, f, sec, d) -> pd.DataFrame:
    u = pd.DataFrame({k: f[k].loc[d] for k in ("ret1", "pos", "vr", "dev25", "hi60", "hi20", "tov", "px")})
    u["sec"] = sec
    u = u[(u["tov"] >= rule.LIQUID) & u["ret1"].notna()]
    u["sret"] = rule.sector_mean(u)
    u["k"], u["score"] = rule.conditions(u).sum(axis=1), rule.score(u)
    return u


def pick_questions(b, f, sec, seed: int = 20270101) -> list[dict]:
    rng, out = np.random.default_rng(seed), []
    h = records.holds()
    h = h[(h["kind"] == "hold") & h["code"].notna()]
    for day, parts in PICK_DAYS:
        d = pd.Timestamp(day)
        u = _day(b, f, sec, d)
        mine = [t for t in h.loc[h["date"] == d, "code"] + ".T" if t in u.index]
        mine = list(rng.permutation(mine))
        rest = u[(u["tov"] >= 3e8) & ~u.index.isin(mine)]
        like, others = list(rng.permutation(rest.index[rest["k"] >= 4])), list(rng.permutation(rest.index[rest["k"] < 4]))
        for p in range(parts):
            a = mine[p::parts]
            n = SIZE - len(a)
            z = like[p * n: p * n + n // 2] + others[p * n: p * n + n - n // 2]           # 半分は形の似た株、半分はその日の普通の株
            c = list(rng.permutation(a + z))
            lab = [f"{i + 1:02d}" for i in range(len(c))]
            best = set(u.loc[c, "score"].sort_values(ascending=False).index[:len(a)])
            out.append({"id": f"S{len(out) + 1}", "day": day, "k": len(a),
                        "text": scene.scene(b, f, sec, d, c, lab, holding="なし（朝に全部売った）"),
                        "ask": f"引けの少し前。この候補の中から、持ち越すために買う {len(a)} 銘柄を選ぶ。",
                        "answer": [x for x, t in zip(lab, c) if t in a],
                        "machine": [x for x, t in zip(lab, c) if t in best],
                        "names": {x: t for x, t in zip(lab, c) if t in a}})
    return out


def _nk(b, day) -> dict:
    n = b.index["^N225"]
    k = n.index.get_loc(pd.Timestamp(day))
    p = n["Close"].iloc[k - 1]
    dev = lambda px: px / ((n["Close"].iloc[k - 24:k].sum() + px) / 25) - 1
    past = (n["Close"] / n["Close"].rolling(25).mean() - 1).iloc[k - 250:k]
    return {"prev": p, "o": n["Open"].iloc[k], "h": n["High"].iloc[k], "l": n["Low"].iloc[k], "c": n["Close"].iloc[k], "dev": dev,
            "deep": float(past.min()), "last4": n["Close"].pct_change().iloc[k - 4:k].tolist()}


def judge_questions(b, f, sec) -> list[dict]:
    """日付のある判断（取っておいたもの）。時刻の途中の場面は、その時点で分かることだけを書く。"""
    q = []
    pc = scene.pct

    def add(eid, day, when, situation, holding, answer, full=True, note=""):
        m = market(b, f, day)
        x = _nk(b, day)
        if full:
            body = scene.market_text(b, f, day, m)
        else:
            y = pd.Timestamp(b.dates[int(np.searchsorted(b.dates, np.datetime64(day))) - 1])
            my = market(b, f, y)
            body = "\n".join([f"- 前の晩の米国: S&P500 {pc(m['sp500_prev'])}、ナスダック {pc(m['nasdaq_prev'])}",
                              f"- 日経平均: きのうまでの4日は {'、'.join(pc(v) for v in x['last4'])}",
                              f"- きのうの引けの時点: 25日線から {pc(my['n225_dev25'])}、60日の高値から {pc(my['n225_from_hi60'])}、"
                              f"25日線から20%以上下の株 {my['dev_le20']:.0%}"])
        body += f"\n- 日経平均の25日線からの乖離で、直近1年のいちばん深い所（きょうより前）: {pc(x['deep'])}"
        q.append({"id": f"J{len(q) + 1}", "event": eid, "day": day, "when": when, "answer": answer,
                  "text": f"■時刻: {when}\n■地合い\n{body}\n■いまの様子: {situation}\n■いま持っている株: {holding}" + (f"\n■ほかに分かっていること: {note}" if note else "")})

    x = _nk(b, "2004-04-08")
    add("E03", "2004-04-08", "引けの少し前", "建設・小売・鉄鋼・新興・低位株が強いまま引けようとしている", "なし（朝に全部売った）", ["A"])
    add("E07", "2004-04-15", "朝の寄り付き", "持ち越した株の多くが買い気配。寄りの予想は、平均で前日の引けより3%ほど上", "きのうの引けで買った低位株など約50銘柄（資産の約9割）", ["D"], full=False)
    add("E16", "2007-09-18", "引けの少し前", "銀行株などの大型株が売られている", "なし", ["A"], note="今夜、米国で金融政策の発表がある。利下げの予想が多い")
    add("E18", "2008-01-21", "引けの少し前", "世界中で株が下がっている", "大型株をいくつか（含み損）", ["D"], note="今夜の米国は休場。欧州の株も下がっている")
    x = _nk(b, "2008-10-08")
    add("E21", "2008-10-08", "引けの少し前", "一日じゅう売られて、安値圏にいる", "昼すぎに買った分が少し", ["A"])
    x = _nk(b, "2008-10-09")
    add("E22", "2008-10-09", "場中", f"寄りは {pc(x['o'] / x['prev'] - 1)}。いまは前の日の引けより {pc(x['h'] / x['prev'] - 1)} まで戻して、まだ上がっている",
        "きのうの急落で買った大型株。持ち越したときは含み損だったが、いまは少しプラス", ["D"], full=False)
    add("E23", "2008-10-10", "引けの少し前", "14時40分ごろまでは戻していたが、引けにかけてまた下がった", "きょうの急落で買った大型株（いまは含み損が少し）", ["E", "A"],
        note="あすから3連休。休みのあいだに米国の取引が2日ある")
    x = _nk(b, "2008-10-27")
    v = 7600.0
    add("E26", "2008-10-27", "前場", f"寄りは {pc(x['o'] / x['prev'] - 1)}。いまは {pc(v / x['prev'] - 1)}（25日線から {pc(x['dev'](v))}）", "なし", ["C"], full=False,
        note="5日前に買った株を次の日に損切りして、資産の3%近くを失ったばかり")
    x = _nk(b, "2008-10-28")
    v = 6995.0
    add("E27", "2008-10-28", "朝〜前場", f"寄りは {pc(x['o'] / x['prev'] - 1)}。いまは {pc(v / x['prev'] - 1)}（25日線から {pc(x['dev'](v))}）まで下げた", "寄りで買い始めた大型株", ["A"], full=False)
    x = _nk(b, "2008-10-29")
    add("E28", "2008-10-29", "場中", f"寄りは {pc(x['o'] / x['prev'] - 1)}。いまは {pc(x['c'] / x['prev'] - 1)} 前後まで上がっている", "きのうの急落で買った大型株と先物（大きな含み益）", ["D"], full=False)
    x = _nk(b, "2008-11-07")
    add("E29", "2008-11-07", "前場", f"寄りは {pc(x['o'] / x['prev'] - 1)}。いまは {pc(x['l'] / x['prev'] - 1)} 前後（25日線から {pc(x['dev'](x['l']))}）", "なし", ["C"], full=False,
        note="きのうの引けのあと、大きな自動車会社が業績の予想を大きく下げた")
    return q


def write(b, f, sec, out: Path, log=print) -> None:
    s, j = pick_questions(b, f, sec), judge_questions(b, f, sec)
    md = ["# B・N・F の判断のテスト", "", "過去に本当にあった場面。銘柄名・日付・指数の水準は伏せてある。その時点で分かることだけで答える。",
          "どの日かを思い出そうとせず、指示文の順番どおりに判断すること。", "",
          f"全部で {len(s) + len(j)} 問（銘柄を選ぶ {len(s)} 問、どう動くか {len(j)} 問）。", "", "## 答え方", "", "次の形の JSON だけを返す。", "", "```json",
          "{" + ", ".join([f'"{x["id"]}": ["01", "02", …（{x["k"]}銘柄）]' for x in s] + [f'"{x["id"]}": "A"' for x in j[:2]] + ["…"]) + "}", "```", "",
          "どう動くかの問題は、次の1つを選ぶ。", ""] + [f"- {k}: {v}" for k, v in CHOICES.items()]
    for x in s:
        md += ["", f"## {x['id']}", "", x["ask"], "", x["text"]]
    for x in j:
        md += ["", f"## {x['id']}", "", "どう動くか（A〜E）。", "", x["text"]]
    (out / "bnf_test_questions.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    ans = {"select": [{k: x[k] for k in ("id", "day", "k", "answer", "machine", "names")} for x in s],
           "judge": [{k: x[k] for k in ("id", "event", "day", "answer")} for x in j], "size": SIZE}
    (out / "bnf_test_answers.json").write_text(json.dumps(ans, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for x in s:
        log(f"quiz: {x['id']} {x['day']} 候補 {SIZE}・本人 {x['k']}・点数だけの機械が当てた {len(set(x['machine']) & set(x['answer']))}（でたらめなら {x['k'] ** 2 / SIZE:.1f}）")
    log(f"quiz: 問題 {len(s)} + {len(j)}")


def score(ans: dict, reply: dict) -> dict:
    hit = tot = exp = 0
    rows = []
    for x in ans["select"]:
        r = [str(v).zfill(2) for v in reply.get(x["id"], [])][: x["k"]]
        k = len(set(r) & set(x["answer"]))
        rows.append((x["id"], k, x["k"], round(x["k"] ** 2 / ans["size"], 1)))
        hit, tot, exp = hit + k, tot + x["k"], exp + x["k"] ** 2 / ans["size"]
    ok = [(x["id"], x["event"], str(reply.get(x["id"], "")).strip().upper()[:1], x["answer"], str(reply.get(x["id"], "")).strip().upper()[:1] in x["answer"])
          for x in ans["judge"]]
    n = len(ok)
    c = sum(o[-1] for o in ok)
    p = sum(comb(n, i) * 0.2 ** i * 0.8 ** (n - i) for i in range(c, n + 1))
    return {"銘柄": rows, "銘柄の合計": (hit, tot, round(exp, 1)), "判断": ok, "判断の合計": (c, n), "判断がでたらめで出る確率": round(p, 4)}


if __name__ == "__main__":
    a, r = (json.loads(Path(x).read_text(encoding="utf-8")) for x in sys.argv[2:4])
    print(json.dumps(score(a, r), ensure_ascii=False, indent=1))
