"""答え合わせのまとめを表示する: python -m stockbot.outcomes"""
import pandas as pd

from .config import path
from .record import summarize


def main() -> None:
    p = path("outcomes")
    df = pd.read_csv(p, dtype=str).fillna("") if p.exists() else None
    print(summarize(df))


if __name__ == "__main__":
    main()
