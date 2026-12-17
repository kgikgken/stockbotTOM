"""LINE への送信。

WORKER_URL があれば Cloudflare の Worker（stockbot-worker）に1通ずつ送る（LINE のトークンは Worker 側）。
無ければ LINE_TOKEN で一斉送信（2025-11 版の送り方）。どちらも無ければ画面に出すだけ。
"""
from __future__ import annotations

import os
import time

import requests

RETRIES = 2          # 送れなかった1通を取り直す回数
RETRY_WAIT = 5.0     # 取り直すまでの秒数


def _post(url: str, headers: dict, payload: dict, timeout: int) -> tuple[int, str]:
    """1回送る。戻り値: (HTTP ステータス。例外なら 0, 応答の先頭)"""
    last = (0, "")
    for attempt in range(RETRIES + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            last = (resp.status_code, resp.text[:300])
            # 送れた、または取り直しても変わらない誤り（429 と 5xx 以外の 4xx）なら終わり
            if resp.status_code == 200 or (400 <= resp.status_code < 500 and resp.status_code != 429):
                return last
        except Exception as e:
            last = (0, repr(e)[:300])
        if attempt < RETRIES:
            time.sleep(RETRY_WAIT)
    return last


def send_line(messages: list[str]) -> dict:
    """送る。戻り値: {"via": "worker"|"broadcast"|"stdout", "codes": [...], "ok": bool}"""
    worker = os.getenv("WORKER_URL", "").strip()
    if worker:
        headers = {"Content-Type": "application/json"}
        auth = os.getenv("WORKER_AUTH_TOKEN", "").strip()
        if auth:
            headers["Authorization"] = f"Bearer {auth}"
        codes = []
        for i, m in enumerate(messages, 1):
            code, text = _post(worker, headers, {"text": m}, timeout=30)
            codes.append(code)
            print(f"LINE status (message {i}):", code)
            if code != 200:
                print("LINE response:", text)
        return {"via": "worker", "codes": codes, "ok": all(c == 200 for c in codes)}

    token = os.getenv("LINE_TOKEN")
    if not token:
        print("LINE_TOKEN 未設定のため標準出力へ出力します。")
        for i, m in enumerate(messages, 1):
            print(f"\n===== MESSAGE {i} =====")
            print(m)
        return {"via": "stdout", "codes": [], "ok": False}

    url = "https://api.line.me/v2/bot/message/broadcast"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }
    # broadcast は 1 回に 5 通までなので、5 通ずつに分けて送る
    codes = []
    for start in range(0, len(messages), 5):
        payload = {
            "messages": [{"type": "text", "text": m} for m in messages[start:start + 5]]
        }
        code, text = _post(url, headers, payload, timeout=10)
        codes.append(code)
        print("LINE status:", code)
        if code != 200:
            print("LINE response:", text)
    return {"via": "broadcast", "codes": codes, "ok": all(c == 200 for c in codes)}
