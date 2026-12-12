"""Format checks of the stage outputs (docs/STRATEGY.md §4).

JSON Schema 2020-12 (``prompts/*.schema.json``) plus cross-stage checks. The
outputs themselves are never modified.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Iterable, Optional

SCHEMA_FILES = {
    "stage1": "stage1_market.schema.json",
    "stage2": "stage2_materials.schema.json",
    "stage3": "stage3_strategy.schema.json",
}
MAX_ERRORS = 30


def load_schema(prompts_dir: Path, stage: str) -> dict:
    """Schema of a stage (§4)."""
    return json.loads((prompts_dir / SCHEMA_FILES[stage]).read_text(encoding="utf-8"))


def schema_errors(obj: object, schema: dict) -> list[str]:
    """Readable JSON Schema errors, path first (§4)."""
    from jsonschema import Draft202012Validator  # lazy import

    validator = Draft202012Validator(schema)
    errs = sorted(validator.iter_errors(obj), key=lambda e: list(map(str, e.absolute_path)))
    out = []
    for e in errs[:MAX_ERRORS]:
        path = "/".join(str(p) for p in e.absolute_path) or "(root)"
        out.append(f"{path}: {e.message}"[:300])
    return out


def _date_error(obj: dict, target: date) -> list[str]:
    d = obj.get("date")
    return [] if d == target.isoformat() else [f"date が対象の営業日と違う: {d} != {target.isoformat()}"]


def check_stage1(obj: dict, target: date) -> tuple[list[str], list[str]]:
    """Stage-1 extra checks: date, no duplicated overnight item (§4)."""
    errors = _date_error(obj, target)
    items = [o.get("item") for o in obj.get("overnight") or [] if isinstance(o, dict)]
    dup = sorted({x for x in items if items.count(x) > 1})
    if dup:
        errors.append(f"overnight の項目が重複: {', '.join(map(str, dup))}")
    return errors, []


def check_stage2(obj: dict, target: date,
                 listed_codes: Optional[set[str]] = None) -> tuple[list[str], list[str]]:
    """Stage-2 extra checks: date, unique ids; unknown codes are warnings (§4)."""
    errors = _date_error(obj, target)
    warnings: list[str] = []
    ids = [m.get("id") for m in obj.get("materials") or [] if isinstance(m, dict)]
    dup = sorted({x for x in ids if ids.count(x) > 1})
    if dup:
        errors.append(f"materials の id が重複: {', '.join(map(str, dup))}")
    if listed_codes:
        for m in obj.get("materials") or []:
            code = str(m.get("code", ""))
            if code and code not in listed_codes:
                warnings.append(f"上場銘柄の一覧にないコード: {code} {m.get('name', '')}")
    return errors, warnings


def check_stage3(obj: dict, target: date, s1: Optional[dict],
                 s2: Optional[dict]) -> tuple[list[str], list[str]]:
    """Stage-3 extra checks: picks come from stage-2 materials, ids exist (§4)."""
    errors = _date_error(obj, target)
    picks = [p for p in obj.get("picks") or [] if isinstance(p, dict)]
    if s2 is None:
        if picks:
            errors.append("②の出力がないのに picks がある")
        return errors, []
    mats = {m.get("id"): m for m in s2.get("materials") or [] if isinstance(m, dict)}
    codes = {str(m.get("code")) for m in mats.values()}
    themes = {t.get("id") for t in (s1 or {}).get("themes") or [] if isinstance(t, dict)}
    for p in picks:
        code = str(p.get("code"))
        if code not in codes:
            errors.append(f"picks の {code} が②の materials にない")
        for mid in p.get("material_ids") or []:
            if mid not in mats:
                errors.append(f"picks の {code} の material_ids {mid} が②にない")
            elif str(mats[mid].get("code")) != code:
                errors.append(f"picks の {code} の material_ids {mid} は別の銘柄の材料")
        tid = p.get("theme_id")
        if tid is not None and tid not in themes:
            errors.append(f"picks の {code} の theme_id {tid} が①にない")
    return errors, []


def validate_stage(stage: str, obj: Optional[dict], target: date, prompts_dir: Path, *,
                   s1: Optional[dict] = None, s2: Optional[dict] = None,
                   listed_codes: Optional[set[str]] = None) -> dict:
    """Schema plus extra checks. Returns {"ok", "errors", "warnings"} (§4)."""
    if obj is None:
        return {"ok": False, "errors": ["JSONとして読めない"], "warnings": []}
    errors = schema_errors(obj, load_schema(prompts_dir, stage))
    warnings: list[str] = []
    if isinstance(obj, dict):
        if stage == "stage1":
            e, w = check_stage1(obj, target)
        elif stage == "stage2":
            e, w = check_stage2(obj, target, listed_codes)
        else:
            e, w = check_stage3(obj, target, s1, s2)
        errors += e
        warnings += w
    return {"ok": not errors, "errors": errors[:MAX_ERRORS], "warnings": warnings[:MAX_ERRORS]}


def listed_code_set(rows: Iterable[dict]) -> set[str]:
    """Codes of ``listed_latest.csv`` rows (§4)."""
    return {str(r.get("code", "")).strip() for r in rows if r.get("code")}
