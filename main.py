"""stockbotTOM の入口。GitHub Actions から `python main.py` で動く。中身は stockbot/ にある。"""
import sys

from stockbot.run import main

if __name__ == "__main__":
    sys.exit(main())
