"""Morning strategy: the run (research job) and the publish job (docs/STRATEGY.md §1, §8, §10).

``run``     §1 steps 1-6: holidays, inputs, stage 1 and 2 in parallel, stock data,
            stage 3, arithmetic check, reviewer. Writes ``data/strategy/<target>/``.
            Claude runs only here, with WebSearch/WebFetch only (§2).
``publish`` §1 step 7 minus the git commit (done by the workflow): eval log and
            the LINE text through the unchanged ``notify.line_send.push_text``.

DRYRUN (``STRATEGY_DRYRUN=1``): Claude is not called; the outputs come from
``tests/fixtures/strategy/`` and everything is written under ``data-dryrun/``.
"""
from __future__ import annotations

import json
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Optional

from . import check as check_mod
from . import inputs as inp
from . import judge as judge_mod
from . import message as msg
from . import stockdata as sd
from . import validate as val
from .runner import ClaudeCall, StageOutcome, call_stage, run_claude

PROMPT_FILES = {"stage1": "stage1_market.md", "stage2": "stage2_materials.md",
                "stage3": "stage3_strategy.md", "judge": "judge.md"}
STAGE_LABELS = {"stage1": "①", "stage2": "②", "stage3": "③", "judge": "審査", "crash": "途中"}
MIN_STAGE_SEC = 120  # do not start a stage with less time than this left (§10)
DISCLOSURE_TEXT = "（なし。手順1のとおり、自分で一覧を確認する）"


def _flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class StrategyEnv:
    """Settings read from the environment (§2, §3, §10)."""

    dryrun: bool = False
    data_dir: Path = Path("data")
    prompts_dir: Path = Path("prompts")
    reference_dir: Path = Path("data/reference")
    universe_csv: Path = Path("data/universe/latest.csv")
    store_dir: Path = Path("data/store")
    fixtures_dir: Path = Path("tests/fixtures/strategy")
    judge: str = "daily"
    force: bool = False
    models: dict = field(default_factory=dict)
    budget_raw: str = ""
    timeout_sec: int = 40 * 60
    total_sec: int = 135 * 60
    max_turns: int = 150
    cli: str = "claude"
    use_json_schema: bool = False
    target_override: str = ""
    now_override: str = ""
    research_result: str = ""
    run_started: str = ""

    @classmethod
    def from_env(cls) -> "StrategyEnv":
        dryrun = _flag("STRATEGY_DRYRUN") or _flag("SCREEN_DRYRUN")
        data_dir = Path(os.getenv("DATA_DIR") or ("data-dryrun" if dryrun else "data"))
        return cls(
            dryrun=dryrun,
            data_dir=data_dir,
            prompts_dir=Path(os.getenv("STRATEGY_PROMPTS_DIR", "prompts")),
            reference_dir=Path(os.getenv("STRATEGY_REFERENCE_DIR", "data/reference")),
            universe_csv=Path(os.getenv("STRATEGY_UNIVERSE_CSV", "data/universe/latest.csv")),
            store_dir=Path(os.getenv("STRATEGY_STORE_DIR", "data/store")),
            fixtures_dir=Path(os.getenv("STRATEGY_FIXTURES_DIR", "tests/fixtures/strategy")),
            judge=(os.getenv("STRATEGY_JUDGE") or "daily").strip().lower(),
            force=_flag("STRATEGY_FORCE"),
            models={k: os.getenv(f"STRATEGY_MODEL_{k.upper()}", "").strip() or None
                    for k in ("s1", "s2", "s3", "judge")},
            budget_raw=os.getenv("STRATEGY_BUDGET", ""),
            timeout_sec=int(float(os.getenv("STRATEGY_TIMEOUT_MIN") or 40) * 60),
            total_sec=int(float(os.getenv("STRATEGY_TOTAL_MIN") or 135) * 60),
            max_turns=int(os.getenv("STRATEGY_MAX_TURNS") or 150),
            cli=os.getenv("STRATEGY_CLI", "claude"),
            use_json_schema=_flag("STRATEGY_USE_JSON_SCHEMA"),
            target_override=os.getenv("STRATEGY_TARGET_DATE", "").strip(),
            now_override=os.getenv("STRATEGY_NOW", "").strip(),
            research_result=os.getenv("STRATEGY_RESEARCH_RESULT", "").strip(),
            run_started=os.getenv("STRATEGY_RUN_STARTED", "").strip(),
        )

    @property
    def strategy_dir(self) -> Path:
        return self.data_dir / "strategy"

    def now(self) -> datetime:
        if self.now_override:
            t = datetime.fromisoformat(self.now_override)
            return t if t.tzinfo else t.replace(tzinfo=inp.JST)
        return inp.now_jst()


def _write_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def _read_json(path: Path) -> Optional[dict]:
    try:
        v = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return v if isinstance(v, dict) else None


def _github_output(**kv: str) -> None:
    path = os.getenv("GITHUB_OUTPUT")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as fh:
        for k, v in kv.items():
            fh.write(f"{k}={v}\n")


def detect_stage(prompt: str) -> str:
    """Which prompt this is, from its first line (DRYRUN fixtures)."""
    first = prompt.lstrip().splitlines()[0] if prompt.strip() else ""
    for key, marker in (("stage1", "調査①"), ("stage2", "調査②"), ("stage3", "統合③"),
                        ("judge", "審査役")):
        if marker in first:
            return key
    return "unknown"


def fixture_caller(fixtures_dir: Path, target: date, as_of: date) -> Callable[..., ClaudeCall]:
    """Fake Claude for DRYRUN: canned answers with the dates filled in (§12 T-S8)."""
    def call(prompt: str, **_kw: object) -> ClaudeCall:
        stage = detect_stage(prompt)
        path = fixtures_dir / ("judge.txt" if stage == "judge" else f"{stage}.json")
        if not path.exists():
            return ClaudeCall(ok=False, error=f"DRYRUN の出力がない: {path}")
        text = (path.read_text(encoding="utf-8")
                .replace("__TARGET__", target.isoformat()).replace("__ASOF__", as_of.isoformat()))
        return ClaudeCall(ok=True, text=text, session_id=f"dryrun-{stage}", meta={"dryrun": True})
    return call


class Run:
    """One morning run (§1)."""

    def __init__(self, env: StrategyEnv, log: Callable[[str], None] = print,
                 caller: Optional[Callable[..., ClaudeCall]] = None) -> None:
        self.env, self.log = env, log
        self.now = env.now()
        self.holidays = inp.load_holidays(env.reference_dir / "tse_holidays.csv")
        self.target = (date.fromisoformat(env.target_override) if env.target_override
                       else inp.target_date(self.now, self.holidays))
        self.as_of = inp.previous_business_day(self.target, self.holidays)
        self.out = env.strategy_dir / self.target.isoformat()
        self.prompts = {k: (env.prompts_dir / f).read_text(encoding="utf-8")
                        for k, f in PROMPT_FILES.items()}
        self.versions = {k: inp.prompt_version(t) for k, t in self.prompts.items()}
        self.caller = caller or (fixture_caller(env.fixtures_dir, self.target, self.as_of)
                                 if env.dryrun else run_claude)
        self.deadline = time.monotonic() + env.total_sec
        self.meta: dict = {"target": self.target.isoformat(), "as_of": self.as_of.isoformat(),
                           "started": self.now.isoformat(timespec="seconds"),
                           "dryrun": env.dryrun, "versions": self.versions,
                           "models": env.models, "stages": {}}

    # ---- helpers ----
    def _remaining(self) -> int:
        return int(self.deadline - time.monotonic())

    def _kwargs(self, stage: str) -> dict:
        kw: dict = {"model": self.env.models.get(stage.replace("stage", "s")),
                    "timeout_sec": max(60, min(self.env.timeout_sec, self._remaining())),
                    "max_turns": self.env.max_turns, "cli": self.env.cli}
        if self.env.use_json_schema and stage in val.SCHEMA_FILES:
            kw["json_schema"] = (self.env.prompts_dir / val.SCHEMA_FILES[stage]).read_text(encoding="utf-8")
        if self.env.dryrun:
            kw = {}
        return kw

    def _stage(self, stage: str, prompt: str, ctx: dict) -> StageOutcome:
        if self._remaining() < MIN_STAGE_SEC:
            outcome = StageOutcome(None, ["時間切れ（全体の締切）"], [])
            self.meta["stages"][stage] = outcome.meta()
            self.log(f"[strategy] {STAGE_LABELS[stage]} 全体の締切のため動かさない")
            return outcome
        self.log(f"[strategy] {STAGE_LABELS[stage]} 開始")

        def validate(obj: Optional[dict]) -> list[str]:
            r = val.validate_stage(stage, obj, self.target, self.env.prompts_dir, **ctx)
            return r["errors"]

        outcome = call_stage(prompt, validate, call=self.caller, **self._kwargs(stage))
        self._save_stage(stage, outcome, ctx)
        self.log(f"[strategy] {STAGE_LABELS[stage]} {'OK' if outcome.ok else 'NG'}"
                 f"{'' if outcome.ok else ': ' + '; '.join(outcome.errors[:3])}")
        return outcome

    def _save_stage(self, stage: str, outcome: StageOutcome, ctx: dict) -> None:
        stage_meta = outcome.meta()
        if outcome.data is not None:
            r = val.validate_stage(stage, outcome.data, self.target, self.env.prompts_dir, **ctx)
            stage_meta["warnings"] = r["warnings"]
            name = f"{stage}.json" if outcome.ok else f"{stage}_invalid.json"
            _write_json(self.out / name, outcome.data)
        elif outcome.calls and outcome.calls[-1].text:
            (self.out / f"{stage}_raw.txt").write_text(outcome.calls[-1].text, encoding="utf-8")
        self.meta["stages"][stage] = stage_meta

    @staticmethod
    def _as_input(outcome: Optional[StageOutcome], label: str) -> str:
        if outcome is not None and outcome.ok:
            return json.dumps(outcome.data, ensure_ascii=False, indent=1)
        reason = "実行されなかった" if outcome is None else (outcome.errors[0] if outcome.errors else "失敗")
        return f"（出力なし：{label}の{reason}）"

    # ---- steps ----
    def sector_data(self) -> Optional[str]:
        if self.env.dryrun:
            p = self.env.fixtures_dir / "sector_data.txt"
            return p.read_text(encoding="utf-8").replace("__ASOF__", self.as_of.isoformat()) if p.exists() else None
        try:
            universe = sd.load_csv(self.env.universe_csv)
            return sd.build_sector_data(universe, self.ohlcv(), self.as_of)
        except Exception as e:  # sector data is optional (§3)
            self.log(f"[strategy] 業種別データを作れない: {type(e).__name__}: {e}")
            return None

    _ohlcv_cache: Optional[dict] = None

    def ohlcv(self) -> dict:
        if self._ohlcv_cache is None:
            self._ohlcv_cache = sd.load_store(self.env.store_dir, self.env.data_dir / "daily")
            self.log(f"[strategy] 保存データ {len(self._ohlcv_cache)} 本")
        return self._ohlcv_cache

    def stock_data(self, codes: list[str]) -> dict:
        if self.env.dryrun:
            p = self.env.fixtures_dir / "stock_data.json"
            raw = p.read_text(encoding="utf-8").replace("__ASOF__", self.as_of.isoformat()) if p.exists() else "{}"
            data = json.loads(raw)
            return {c: data[c] for c in codes if c in data}
        listed = sd.load_csv(self.env.reference_dir / "listed_latest.csv")
        earnings = sd.load_csv(self.env.reference_dir / "earnings_schedule.csv")
        return sd.build_stock_data(codes, ohlcv=self.ohlcv(), as_of=self.as_of, target=self.target,
                                   listed=listed, earnings=earnings,
                                   fetch_missing=sd.fetch_missing_yf,
                                   fetch_ath=lambda tk: sd.all_time_high_yf(tk, self.as_of))

    def execute(self) -> int:
        today = self.now.astimezone(inp.JST).date()
        if not self.env.force and not inp.is_business_day(today, self.holidays):
            self.log(f"[strategy] {today.isoformat()} は休業日のため何もしない")
            _github_output(skipped="1")
            return 0
        self.out.mkdir(parents=True, exist_ok=True)
        _github_output(skipped="0", target=self.target.isoformat(), outdir=str(self.out),
                       started=self.meta["started"])
        self.log(f"[strategy] 対象の営業日 {self.target} / 前営業日 {self.as_of} / 出力 {self.out}")
        try:
            self._body()
        except Exception as e:  # keep what was done and say where it stopped (§1)
            traceback.print_exc()
            self.meta["stages"]["crash"] = {"ok": False, "errors": [f"{type(e).__name__}: {e}"[:300]]}
        self.meta["finished"] = inp.now_jst().isoformat(timespec="seconds")
        _write_json(self.out / "meta.json", self.meta)
        failed = [s for s, m in self.meta["stages"].items() if not m.get("ok")]
        self.log(f"[strategy] 終了。止まった段: {', '.join(failed) or 'なし'}")
        return 1 if failed else 0

    def _body(self) -> None:
        """§1 steps 2-6."""
        holdings = inp.load_holdings(self.env.strategy_dir / "holdings.csv")
        sector = self.sector_data()
        if sector:
            (self.out / "sector_data.txt").write_text(sector + "\n", encoding="utf-8")
        self.meta["sector_data"] = bool(sector)
        now_text = inp.format_now(self.now)
        p1 = inp.fill(self.prompts["stage1"], {
            "NOW": now_text, "TARGET_DATE": self.target.isoformat(),
            "SECTOR_DATA": sector or inp.EMPTY_TEXT,
            "RECENT_THEMES": inp.recent_themes(self.env.strategy_dir, self.target)})
        p2 = inp.fill(self.prompts["stage2"], {
            "NOW": now_text, "TARGET_DATE": self.target.isoformat(),
            "DISCLOSURE_LIST": DISCLOSURE_TEXT, "HOLDINGS_CODES": inp.holdings_codes(holdings)})
        listed_codes = val.listed_code_set(
            sd.load_csv(self.env.reference_dir / "listed_latest.csv").to_dict("records"))

        with ThreadPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(self._stage, "stage1", p1, {})
            f2 = ex.submit(self._stage, "stage2", p2, {"listed_codes": listed_codes})
            o1, o2 = f1.result(), f2.result()

        codes = [str(m.get("code")) for m in (o2.data or {}).get("materials") or []] if o2.ok else []
        codes += [h["code"] for h in holdings]
        stock = self.stock_data(codes)
        _write_json(self.out / "stock_data.json", stock)
        self.meta["stock_data"] = {"codes": len(stock),
                                   "missing": sorted(c for c, r in stock.items() if r.get("error"))}

        p3 = inp.fill(self.prompts["stage3"], {
            "NOW": now_text, "TARGET_DATE": self.target.isoformat(),
            "STAGE1_JSON": self._as_input(o1, "①"), "STAGE2_JSON": self._as_input(o2, "②"),
            "STOCK_DATA": sd.stock_data_text(stock), "HOLDINGS": inp.holdings_text(holdings),
            "BUDGET_PER_STOCK": inp.budget_text(self.env.budget_raw)})
        o3 = self._stage("stage3", p3, {"s1": o1.data if o1.ok else None,
                                         "s2": o2.data if o2.ok else None})

        if o3.ok:
            chk = check_mod.check_picks(o3.data, stock, target=self.target, holidays=self.holidays,
                                        budget_yen=inp.budget_yen(self.env.budget_raw))
            _write_json(self.out / "check.json", chk)
            self.meta["check"] = {k: chk[k] for k in ("mismatch_count", "violation_count", "unchecked_count")}
            self.log(f"[strategy] 検算 違い {chk['mismatch_count']}件 / 選ばないはず {chk['violation_count']}件")

        if self.env.judge == "off":
            self.meta["stages"]["judge"] = {"ok": True, "skipped": True}
        elif not o3.ok:
            self.meta["stages"]["judge"] = {"ok": False, "skipped": True, "errors": ["③がないため審査しない"]}
        else:
            self.run_judge(o1, o2, o3)

    def run_judge(self, o1: StageOutcome, o2: StageOutcome, o3: StageOutcome) -> None:
        prompt = judge_mod.build_prompt(
            self.prompts["judge"], self.prompts["stage3"],
            self._as_input(o1, "①"), self._as_input(o2, "②"), self._as_input(o3, "③"))
        if self._remaining() < MIN_STAGE_SEC:
            self.meta["stages"]["judge"] = {"ok": False, "errors": ["時間切れ（全体の締切）"]}
            return
        self.log("[strategy] 審査 開始")
        call = self.caller(prompt, **({} if self.env.dryrun else {
            "model": self.env.models.get("judge"),
            "timeout_sec": max(60, min(self.env.timeout_sec, self._remaining())),
            "max_turns": self.env.max_turns, "cli": self.env.cli}))
        stage_meta: dict = {"calls": [dict(call.meta, ok=call.ok, error=call.error)]}
        if call.ok:
            (self.out / "judge.md").write_text(call.text, encoding="utf-8")
            summary, errors = judge_mod.parse_summary(call.text)
            if summary is not None:
                # only a valid summary reaches LINE and the eval log (§7)
                _write_json(self.out / ("judge.json" if not errors else "judge_invalid.json"), summary)
            stage_meta.update(ok=not errors, errors=errors)
        else:
            stage_meta.update(ok=False, errors=[call.error or "審査に失敗"])
        self.meta["stages"]["judge"] = stage_meta
        self.log(f"[strategy] 審査 {'OK' if stage_meta['ok'] else 'NG'}")


def run_from_env(log: Callable[[str], None] = print) -> int:
    """``cli strategy-run`` (§10 research job)."""
    return Run(StrategyEnv.from_env(), log).execute()


def failures_from_meta(meta: Optional[dict], research_result: str) -> list[str]:
    """Stages that stopped, for the LINE text (§8.2)."""
    if meta is None:
        return [f"調べる仕事の結果がない（{research_result or '不明'}）"]
    out = []
    for stage, label in STAGE_LABELS.items():
        st = (meta.get("stages") or {}).get(stage)
        if st and not st.get("ok"):
            first = (st.get("errors") or ["失敗"])[0]
            out.append(f"{label}（{str(first)[:60]}）")
    return out


def publish(env: StrategyEnv, log: Callable[[str], None] = print,
            push: Optional[Callable[[str], dict]] = None) -> int:
    """``cli strategy-publish`` (§8, §10 publish job). The commit is done by the workflow."""
    holidays = inp.load_holidays(env.reference_dir / "tse_holidays.csv")
    target = (date.fromisoformat(env.target_override) if env.target_override
              else inp.target_date(env.now(), holidays))
    out = env.strategy_dir / target.isoformat()
    meta = _read_json(out / "meta.json")
    # Only this run's outputs: an older run of the same day may sit in the repository
    if meta is not None and env.run_started and meta.get("started") != env.run_started:
        log(f"[strategy] meta.json は別の実行のもの（{meta.get('started')}）なので使わない")
        meta = None
    if meta is not None and not env.run_started and env.research_result not in ("", "success"):
        meta = None
    s3 = _read_json(out / "stage3.json") if meta is not None else None
    chk = _read_json(out / "check.json") if meta is not None else None
    jdg = _read_json(out / "judge.json") if meta is not None else None
    failures = failures_from_meta(meta, env.research_result)
    flagged = check_mod.flagged_codes(chk)
    unchecked = check_mod.unchecked_codes(chk)
    if meta is not None:
        judge_mod.append_eval_log(env.strategy_dir / "eval_log.csv", {
            "date": target.isoformat(),
            "v_s1": meta["versions"].get("stage1"), "v_s2": meta["versions"].get("stage2"),
            "v_s3": meta["versions"].get("stage3"), "v_judge": meta["versions"].get("judge"),
            "verdict": (jdg or {}).get("verdict"), "total": (jdg or {}).get("total"),
            "cutoff": (jdg or {}).get("cutoff"), "scores": (jdg or {}).get("scores"),
            "facts_checked": (jdg or {}).get("facts_checked"),
            "facts_wrong": (jdg or {}).get("facts_wrong"),
            "facts_unverified": (jdg or {}).get("facts_unverified"),
            "check_mismatches": (chk or {}).get("mismatch_count"),
            "check_violations": (chk or {}).get("violation_count"),
            "picks": len((s3 or {}).get("picks") or []),
            "failed_stages": [f.split("（")[0] for f in failures],
            "run_started": meta.get("started")})
    text = msg.build_message(target, s3, chk, jdg, failures, flagged, unchecked)
    log(text)
    if env.dryrun:
        log("[strategy] DRYRUN のため送信しない")
        return 0
    if push is None:
        from stockbot.notify.line_send import push_text  # unchanged LINE route (§0)

        push = push_text
    try:
        res = push(text)
    except Exception as e:  # make a failed push visible (red job), the commit still runs
        log(f"[strategy] LINE の送信に失敗: {type(e).__name__}: {e}")
        return 1
    log(f"[strategy] LINE: {res}")
    return 0 if res.get("sent") or res.get("status") is None else 1


def publish_from_env(log: Callable[[str], None] = print) -> int:
    """Entry point for ``cli strategy-publish``."""
    return publish(StrategyEnv.from_env(), log)
