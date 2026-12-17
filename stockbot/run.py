"""実行の入口（python main.py）。"""
from __future__ import annotations

import os

from .notify import send_line
from .pipeline import build_report


def write_debug_files(messages: list[str]) -> None:
    # ローカル/Actionsデバッグ用: ファイルにも書き出し
    try:
        with open("line_message.txt", "w", encoding="utf-8") as f:
            for i, m in enumerate(messages, 1):
                f.write(f"===== MESSAGE {i} =====\n")
                f.write(m)
                f.write("\n\n")
        # X用だけ別ファイル
        with open("x_posts.txt", "w", encoding="utf-8") as f:
            f.write(messages[4])
    except Exception:
        pass


def main() -> int:
    report = build_report()
    messages = report.messages
    write_debug_files(messages)

    # お試し実行（DRY_RUN=1）: LINE には送らず、文面を表示するだけ
    if os.getenv("DRY_RUN", "").strip() not in ("", "0"):
        print("DRY_RUN のため LINE には送りません。")
        for i, m in enumerate(messages, 1):
            print(f"\n===== MESSAGE {i} =====")
            print(m)
        return 0

    send_line(messages)
    return 0
