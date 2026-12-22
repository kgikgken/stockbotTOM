"""右肩上がりの足切り（stockbot/trend_quality.py と screen.apply_trend_quality）。"""
import numpy as np
import pandas as pd

from stockbot import screen
from stockbot import trend_quality as tq

S = tq.settings({"mode": "filter", "tier": "standard"})


def series(log_steps, start=1000.0, seed=0, noise=0.004, end="2026-12-11"):
    r = np.random.default_rng(seed)
    steps = np.asarray(log_steps, dtype=float) + r.normal(0, noise, len(log_steps))
    c = start * np.exp(np.cumsum(steps))
    return pd.Series(c, index=pd.bdate_range(end=end, periods=len(c)))


def clean_up(n=300, rate=0.35):
    return np.full(n, np.log(1 + rate) / 245)


def test_clean_uptrend_passes_all_tiers():
    m = tq.evaluate(series(clean_up(rate=0.40)), s=S)
    assert m["ok"] and m["pass"] == {"loose": True, "standard": True, "strict": True}
    assert 0.2 < m["annual"] < 0.6 and m["r2"] > 0.9 and m["max_dd"] < 0.1 and 0.05 < m["recent_share"] < 0.5


def test_recent_pullback_is_left_out_of_the_shape():
    steps = clean_up()
    steps[-8:] = np.log(0.99)                      # 直近8本で約 −8% の押し
    m = tq.evaluate(series(steps), s=S)
    assert m["pass"]["standard"]                  # 傾き・R²は10本前までで測るので、押しで落ちない
    assert m["max_dd"] > 0.05                     # 最大下落は今日まで測る


def test_flat_then_spike_fails_on_recent_share():
    steps = np.r_[np.zeros(230), np.full(70, np.log(1.35) / 60)]
    m = tq.evaluate(series(steps), s=S)
    assert not m["pass"]["standard"] and any("直近集中" in w for w in m["why"])


def test_crash_and_v_recovery_fails_on_drawdown():
    steps = np.r_[np.full(80, 0.002), np.full(40, np.log(0.65) / 40), np.full(180, np.log(1.9) / 180)]
    m = tq.evaluate(series(steps), s=S)
    assert not m["pass"]["loose"] and any("最大下落" in w for w in m["why"])


def test_choppy_series_fails_on_r2():
    steps = np.tile(np.r_[np.full(15, 0.008), np.full(15, -0.0065)], 10)
    m = tq.evaluate(series(steps, noise=0.002), s=S)
    assert not m["pass"]["standard"] and any("R²" in w for w in m["why"])


def test_short_history_and_data_errors():
    m = tq.evaluate(series(clean_up(n=200)), s=S)
    assert not m["ok"] and m["why"] == ["日足が240本ない"] and m["pass"]["loose"] is False
    s = series(clean_up())
    s.iloc[-50:] = s.iloc[-50:] * 2.2              # 1日で +120%（分割の反映もれなど）
    m = tq.evaluate(s, s=S)
    assert not m["pass"]["loose"] and "1日で±50%超の動き" in m["why"]
    assert tq.evaluate(None, s=S)["why"] == ["日足が取れない"]


def test_ma_rules():
    falling = series(np.r_[np.full(150, 0.004), np.full(150, -0.0005)], noise=0.001)
    m = tq.measure(falling, s=S)
    assert m["ma75_up"] is False and tq._ma_ok(m, "none") and not tq._ma_ok(m, "ma75_up")
    up = tq.measure(series(clean_up(), noise=0.001), s=S)
    assert tq._ma_ok(up, "ma75_200_up") and tq._ma_ok(up, "perfect")


def test_drawdown_against_topix():
    idx = pd.bdate_range(end="2026-12-11", periods=300)
    mkt = np.r_[np.full(150, 0.001), np.full(30, np.log(0.75) / 30), np.full(120, np.log(1.3) / 120)]
    topix = pd.Series(2000 * np.exp(np.cumsum(mkt)), index=idx)
    stock = pd.Series(topix.to_numpy() * np.exp(np.cumsum(np.full(300, 0.0008))), index=idx)  # 全体より少し強い
    s_price = tq.settings({"drawdown_basis": "price"})
    s_topix = tq.settings({"drawdown_basis": "topix"})
    assert tq.measure(stock, topix, s_price)["max_dd"] > 0.2
    m = tq.measure(stock, topix, s_topix)
    assert m["dd_basis"] == "topix" and m["max_dd"] < 0.02
    assert tq.measure(stock, None, s_topix)["dd_basis"] == "price"     # 1306.T が無ければ株価で


def _row(t, cls, rank):
    return {"ticker": t, "name": t, "class": cls, "final_rank": rank}


def test_apply_filters_before_the_top_and_records(monkeypatch):
    good = series(clean_up(rate=0.40)).to_frame("Close")
    bad = series(np.r_[np.zeros(230), np.full(70, np.log(1.35) / 60)]).to_frame("Close")
    frames = {"1111.T": good, "2222.T": bad, "3333.T": good}
    monkeypatch.setattr(tq, "settings", lambda overrides=None: S)
    monkeypatch.setattr(screen.shintenchi, "fetch_daily", lambda tickers, period="1y", min_rows=80: {t: frames[t] for t in tickers})
    core = [_row("1111.T", "core", 70), _row("2222.T", "core", 80)]
    watch = [_row("3333.T", "watch", 60)]
    c, w, info = screen.apply_trend_quality(core, watch, cutoff=None, log=lambda m: None)
    assert [r["ticker"] for r in c] == ["1111.T"] and [r["ticker"] for r in w] == ["3333.T"]
    assert info["removed_core"] == 1 and info["removed"][0]["ticker"] == "2222.T" and info["passed"] == 2
    assert c[0]["tq"]["pass"]["standard"] and not info["skipped"]
    from stockbot.report import core_section, watch_section
    assert "※右肩上がりの条件で1銘柄を外した" in core_section([], info)
    assert not any(x.startswith("※") for x in watch_section([], info))


def test_apply_takes_a_day_off_when_daily_bars_are_missing(monkeypatch):
    bad = series(np.r_[np.zeros(230), np.full(70, np.log(1.35) / 60)]).to_frame("Close")
    monkeypatch.setattr(tq, "settings", lambda overrides=None: S)
    monkeypatch.setattr(screen.shintenchi, "fetch_daily", lambda tickers, period="1y", min_rows=80: {"2222.T": bad})
    core = [_row(t, "core", 70) for t in ("1111.T", "2222.T", "3333.T")]
    c, w, info = screen.apply_trend_quality(core, [], cutoff=None, log=lambda m: None)
    assert info["skipped"] and len(c) == 3 and info["removed"] == []     # 1/3 しか取れない → 外さない


def test_log_and_mark_do_not_remove(monkeypatch):
    bad = series(np.r_[np.zeros(230), np.full(70, np.log(1.35) / 60)]).to_frame("Close")
    monkeypatch.setattr(screen.shintenchi, "fetch_daily", lambda tickers, period="1y", min_rows=80: {"2222.T": bad})
    for mode in ("log", "mark"):
        monkeypatch.setattr(tq, "settings", lambda overrides=None, m=mode: {**S, "mode": m})
        c, w, info = screen.apply_trend_quality([_row("2222.T", "core", 70)], [], cutoff=None, log=lambda m: None)
        assert len(c) == 1 and info["removed"] == []
        assert ("tq_line" in c[0]) == (mode == "mark")
        if mode == "mark":
            assert c[0]["tq_line"].startswith("   右肩上がり: ") and c[0]["tq_line"].endswith("標準×")


def test_a_newly_listed_candidate_is_not_counted_as_missing(monkeypatch):
    """上場して日が浅い候補は「取れなかった」に数えない（足切りを休ませず、「240本ない」で外す）。"""
    import shintenchi.scan

    good = series(clean_up(rate=0.40))
    young = series(clean_up(n=76))
    raw = {"1111.T": good, "2222.T": young}

    def fake_download(part, **kw):
        assert kw["period"] == "2y"
        cols = {}
        for t in part:
            c = raw[t]
            for f in ("Open", "High", "Low", "Close"):
                cols[(t, f)] = c
            cols[(t, "Volume")] = pd.Series(1e6, index=c.index)
        return pd.DataFrame(cols)

    monkeypatch.setattr(__import__("yfinance"), "download", fake_download, raising=False)
    monkeypatch.setattr(shintenchi.scan.time, "sleep", lambda s: None)
    monkeypatch.setattr(tq, "settings", lambda overrides=None: S)
    c, w, info = screen.apply_trend_quality([_row("1111.T", "core", 70)], [_row("2222.T", "watch", 60)],
                                            cutoff=None, log=lambda m: None)
    assert not info["skipped"] and info["fetched"] == 2
    assert [r["ticker"] for r in c] == ["1111.T"] and w == []
    assert info["removed"] == [{"ticker": "2222.T", "name": "2222.T", "class": "watch", "why": ["日足が240本ない"]}]
