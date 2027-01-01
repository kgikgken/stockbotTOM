"""適時開示の一覧（非公式の TDnet WEB-API）で、どこまで取れるかを見る（成績は計算しない）。"""
import json
import time
import urllib.parse
import urllib.request
from collections import Counter

BASE = "https://webapi.yanoshin.jp/webapi/tdnet/list/"
UA = {"User-Agent": "stockbotTOM research (personal, low rate)"}


def get(key, **q):
    url = BASE + key + ".json2" + ("?" + urllib.parse.urlencode(q) if q else "")
    t0 = time.time()
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        body = r.read()
    d = json.loads(body)
    items = [x.get("Tdnet", x) for x in d.get("items", [])]
    print(f"{key} {q} -> total_count={d.get('total_count')} items={len(items)} {len(body)/1e6:.2f}MB {time.time()-t0:.1f}s", flush=True)
    time.sleep(2)
    return items


day = get("20180510", limit=10000)
print("1件の中身:", json.dumps(day[0], ensure_ascii=False))
kw = [x for x in day if "自己株式" in x["title"]]
print("この日の自己株式:", len(kw), "増配:", sum("増配" in x["title"] for x in day), "上方修正:", sum("上方修正" in x["title"] for x in day), "配当予想:", sum("配当予想" in x["title"] for x in day))
k2 = get("20180510", keyword="自己株式", limit=10000)
print("keyword での件数:", len(k2), "題名に含まない:", sum("自己株式" not in x["title"] for x in k2))
m = get("20180501-20180531", keyword="自己株式", limit=10000)
print("最初と最後:", m[0]["pubdate"], m[-1]["pubdate"])
m2 = get("20180501-20180531", keyword="増配", limit=10000)
print(Counter(x["pubdate"][:10] for x in m).most_common(5))
for key in ("20180104", "20190808", "20200515", "20211105", "20230512", "20241108", "20251107"):
    d = get(key, limit=10000)
    print(key, "自己株式", sum("自己株式" in x["title"] for x in d), "増配", sum("増配" in x["title"] for x in d))
for x in (kw[0], m[0], d[0]):
    u = x.get("document_url") or ""
    try:
        with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60) as r:
            head = r.read(5)
            print("文書", x["pubdate"], r.status, r.headers.get("Content-Type"), head, r.geturl()[:120])
    except Exception as e:
        print("文書", x["pubdate"], repr(e)[:160], u[:140])
    time.sleep(2)
