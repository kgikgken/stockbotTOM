"""設定（リポジトリ直下の config.toml）を読む。"""
from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.toml"


def load(path: Path = CONFIG_PATH) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


CFG = load()


def path(key: str) -> Path:
    """[paths] の値をリポジトリ直下からの絶対パスにする。"""
    return ROOT / CFG["paths"][key]
