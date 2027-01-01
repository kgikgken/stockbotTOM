"""EDINET API に GitHub から届くか（キーなし。「キーが違う」と返れば届いている）と、IR BANK の制限が解けたかを、1回ずつ見る。"""
import requests

UA = {"User-Agent": "stockbotTOM personal research (https://github.com/kgikgken/stockbotTOM)"}
for name, u in (("EDINET", "https://api.edinet-fsa.go.jp/api/v2/documents.json?date=2024-06-25&type=1"),
                ("IRBANK", "https://f.irbank.net/files/0018/fy-balance-sheet.csv")):
    try:
        r = requests.get(u, headers=UA, timeout=60, allow_redirects=False)
        print("==", name, r.status_code, r.headers.get("content-type"), len(r.content))
        print(r.content[:400].decode("utf-8", errors="replace"))
    except Exception as e:
        print("==", name, "届かない", repr(e)[:300])
