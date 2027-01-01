"""IR BANK の応答の中身をそのまま見る（1回だけ）。"""
import requests

UA = {"User-Agent": "stockbotTOM personal research (https://github.com/kgikgken/stockbotTOM)"}
r = requests.get("https://f.irbank.net/files/0018/fy-balance-sheet.csv", headers=UA, timeout=60, allow_redirects=False)
print("status", r.status_code)
print("headers", dict(r.headers))
print("body:\n" + r.text)
r = requests.get("https://irbank.net/robots.txt", headers=UA, timeout=60)
print("robots", r.status_code, "\n" + r.text[:3000])
