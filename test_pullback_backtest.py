"""
Tests for `pullback_backtest.py` — Post-26W 2-3 Candle Small Pullback Engine.

Verifies:
  1. Zero-drift reuse of `strategy.build_weekly_bars`, `build_snapshot`, and
     `replay_week`, plus exact zero-false-negative parity of the Stage-1
     weekly-high prefilter.
  2. Strict causality / zero look-ahead on both signal detection and trade
     execution.
  3. Exact reproduction of the WOCKPHARMA 2026-12-01 -> 2026-12-04 (3rd candle
     turn @ 2403.30) setup and Candle-2 vs Candle-3 behavior.
  4. Gap-aware conservative fill semantics (`stop_gap`, `target_gap`,
     `both_stop`, `breakeven_at_r` next-bar causality, `time` stop, `active`
     censoring, and 0.22% round-trip cost deduction).
  5. Isolation from live Telegram and state files.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pullback_backtest as pb
from config import Strategy

ROOT = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- #
#  Synthetic Fixture Builders
# --------------------------------------------------------------------------- #
def build_trending_base(
    start: date = date(2024, 1, 1),
    upto: date = date(2026, 11, 27),
    start_px: float = 1400.0,
    end_px: float = 2250.0,
    cap_high: float = 2422.30,
    vol: float = 800_000.0,
) -> list[dict]:
    """
    Smooth rising weekday base with positive EMA20 > EMA50, rising EMA50,
    RSI > 60, MACD hist > 0, capped strictly at `cap_high` so a cross above
    `cap_high` is a genuine 26W & 52W breakout under the full 13-row gate.
    """
    days: list[date] = []
    cur = start
    while cur <= upto:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)

    rows: list[dict] = []
    n = len(days)
    for i, d in enumerate(days):
        # Gentle upward drift with small weekly oscillation so RSI gains & losses both exist
        frac = i / max(n - 1, 1)
        wave = 18.0 * np.sin(i * 0.35)
        close = min(start_px + (end_px - start_px) * (frac ** 0.85) + wave, cap_high - 30.0)
        open_px = close - 8.0
        high_px = min(close + 48.0, cap_high - 5.0)
        low_px = close - 48.0
        # Plant the exact 26W ceiling ~10 weeks before `upto`
        if i == n - 45:
            high_px = cap_high
        rows.append({
            "datetime": pd.Timestamp(d),
            "open": float(open_px),
            "high": float(high_px),
            "low": float(low_px),
            "close": float(close),
            "volume": float(vol),
        })
    return rows


def make_wockpharma_fixture(include_continuation: bool = True) -> pd.DataFrame:
    rows = build_trending_base(
        start=date(2024, 1, 1),
        upto=date(2026, 11, 27),
        start_px=1300.0,
        end_px=2244.4,
        cap_high=2422.30,
        vol=830_000.0,
    )
    # Exact WOCKPHARMA daily candles around the 2026-12-01 breakout
    tail = [
        # Mon 2026-11-30: pre-breakout approach
        {"datetime": pd.Timestamp("2026-11-30"), "open": 2260.0, "high": 2314.5, "low": 2232.4, "close": 2304.1, "volume": 862_569.0},
        # Tue 2026-12-01 (T+0): 26W & 52W breakout above 2422.30 on 3.0M volume
        {"datetime": pd.Timestamp("2026-12-01"), "open": 2315.0, "high": 2465.0, "low": 2305.1, "close": 2445.2, "volume": 3_000_411.0},
        # Wed 2026-12-02 (T+1): Pullback candle 1 — red, volume dries up (-76%)
        {"datetime": pd.Timestamp("2026-12-02"), "open": 2438.0, "high": 2460.0, "low": 2380.7, "close": 2385.0, "volume": 708_854.0},
        # Thu 2026-12-03 (T+2): Pullback candle 2 — red, volume dries up (-83%)
        {"datetime": pd.Timestamp("2026-12-03"), "open": 2395.1, "high": 2400.0, "low": 2345.6, "close": 2381.3, "volume": 523_618.0},
        # Fri 2026-12-04 (T+3): 3rd candle — sweeps 2345.6 PDL to 2341.0, closes green @ 2403.3 (CLV=0.903)
        {"datetime": pd.Timestamp("2026-12-04"), "open": 2379.0, "high": 2410.0, "low": 2341.0, "close": 2403.3, "volume": 549_761.0},
    ]
    if include_continuation:
        tail.extend([
            # Mon 2026-12-07 (T+4): Continuation surge (O=2464, H=2596, L=2406, C=2502.1)
            {"datetime": pd.Timestamp("2026-12-07"), "open": 2464.0, "high": 2596.0, "low": 2406.0, "close": 2502.1, "volume": 2_650_000.0},
            {"datetime": pd.Timestamp("2026-12-08"), "open": 2510.0, "high": 2680.0, "low": 2495.0, "close": 2660.0, "volume": 1_800_000.0},
        ])
    return pd.DataFrame(rows + tail)


def default_strategy() -> Strategy:
    return Strategy(strict_entry=True, drop_c09=True, use_mcap=False)


# --------------------------------------------------------------------------- #
#  1. Live Scanner Parity & Zero Look-Ahead
# --------------------------------------------------------------------------- #
def test_scanner_prefilter_is_exact_zero_false_negative():
    daily = make_wockpharma_fixture(include_continuation=True)
    scfg = default_strategy()
    fast = pb.enumerate_scanner_breakouts(
        "WOCKPHARMA", daily, scfg, date(2025, 1, 1), use_prefilter=True
    )
    full = pb.enumerate_scanner_breakouts(
        "WOCKPHARMA", daily, scfg, date(2025, 1, 1), use_prefilter=False
    )
    assert len(fast) == len(full) and len(fast) >= 1
    for a, b in zip(fast, full):
        assert a.session == b.session
        assert abs(a.level_26w - b.level_26w) < 1e-9
        assert abs(a.brk_close - b.brk_close) < 1e-9


def test_no_lookahead_between_cutoff_and_future_bars():
    scfg = default_strategy()
    params = pb.PullbackParams(
        entry_mode="turn",
        entry_bars=(2, 3),
        stop_mode="pb_low_atr",
        target_mode="rr",
        target_rr=2.0,
    )
    at_cutoff = make_wockpharma_fixture(include_continuation=False)
    with_future = make_wockpharma_fixture(include_continuation=True)

    _, tr_cut = pb.backtest_symbol_pullback("WOCKPHARMA", at_cutoff, scfg, params, date(2026, 1, 1))
    _, tr_fut = pb.backtest_symbol_pullback("WOCKPHARMA", with_future, scfg, params, date(2026, 1, 1))

    assert len(tr_cut) == 1 and len(tr_fut) == 1
    c0, f0 = tr_cut[0], tr_fut[0]
    assert c0.entry_session == f0.entry_session == "2026-12-04"
    assert c0.candle_num == f0.candle_num == 3
    assert abs(c0.entry - f0.entry) < 1e-9
    assert abs(c0.stop - f0.stop) < 1e-9
    assert abs((c0.target or 0.0) - (f0.target or 0.0)) < 1e-9
    assert c0.status == "active"
    assert f0.status == "closed" and f0.exit_reason == "target"


# --------------------------------------------------------------------------- #
#  2. Exact WOCKPHARMA 3rd-Candle Turn & Entry Mode Behavior
# --------------------------------------------------------------------------- #
def test_breakout_low_atr_buffer_is_optional_and_defaults_to_strict_hold():
    from dataclasses import replace

    daily = make_wockpharma_fixture(include_continuation=False)
    evs = pb.enumerate_scanner_breakouts("WOCKPHARMA", daily, default_strategy(), date(2026, 11, 1))
    assert len(evs) == 1
    ev = replace(evs[0], brk_low=2345.0)  # synthetic floor just above the pullback low
    feats = pb.causal_daily_features(daily)
    base = pb.PullbackParams.from_preset("v2")

    assert pb.evaluate_pullback_event(ev, feats, base) is None
    buffered = pb.PullbackParams.from_preset("v2_buffered")
    trade = pb.evaluate_pullback_event(ev, feats, buffered)
    assert trade is not None
    assert trade.entry_session == "2026-12-04"


def test_wockpharma_dec_2026_exact_3rd_candle_pullback_signal():
    daily = make_wockpharma_fixture(include_continuation=False)
    scfg = default_strategy()
    params = pb.PullbackParams(
        entry_mode="turn",
        entry_bars=(2, 3),
        require_52w=True,
        min_brk_rvol=1.5,
    )
    events, trades = pb.backtest_symbol_pullback(
        "WOCKPHARMA", daily, scfg, params, date(2026, 11, 1)
    )
    assert len(events) == 1
    assert events[0].session == "2026-12-01"
    assert abs(events[0].level_26w - 2422.30) < 1e-6

    # Skips red 2nd candle (2026-12-03) and triggers on 3rd candle (2026-12-04 @ 2403.30)
    assert len(trades) == 1
    t = trades[0]
    assert t.entry_session == "2026-12-04"
    assert t.candle_num == 3
    assert abs(t.entry - 2403.30) < 1e-6
    assert t.turn_clv > 0.90
    assert t.pb_vol_ratio < 0.25
    assert t.is_52w is True
    assert t.status == "active"


def test_entry_modes_dip_vs_turn_vs_high_break_on_wockpharma():
    daily = make_wockpharma_fixture(include_continuation=True)
    scfg = default_strategy()

    # `dip` enters at the close of the 2nd red pullback candle (2026-12-03 @ 2381.30)
    _, dip_tr = pb.backtest_symbol_pullback(
        "WOCKPHARMA", daily, scfg,
        pb.PullbackParams(entry_mode="dip", entry_bars=(2, 3)),
        date(2026, 11, 1),
    )
    assert len(dip_tr) == 1
    assert dip_tr[0].entry_session == "2026-12-03"
    assert dip_tr[0].candle_num == 2
    assert abs(dip_tr[0].entry - 2381.30) < 1e-6

    # `high_break` triggers intraday on 2026-12-04 when H=2410 breaks 2026-12-03 H=2400.0
    _, hb_tr = pb.backtest_symbol_pullback(
        "WOCKPHARMA", daily, scfg,
        pb.PullbackParams(entry_mode="high_break", entry_bars=(2, 3)),
        date(2026, 11, 1),
    )
    assert len(hb_tr) == 1
    assert hb_tr[0].entry_session == "2026-12-04"
    assert hb_tr[0].candle_num == 3
    assert abs(hb_tr[0].entry - 2400.00) < 1e-6


def test_candle_2_turn_fires_and_locks_cycle_against_duplicate_candle_3():
    rows = build_trending_base(
        start=date(2024, 1, 1),
        upto=date(2026, 11, 27),
        start_px=1300.0,
        end_px=2244.4,
        cap_high=2422.30,
        vol=830_000.0,
    )
    tail = [
        {"datetime": pd.Timestamp("2026-11-30"), "open": 2260.0, "high": 2314.5, "low": 2232.4, "close": 2304.1, "volume": 850_000.0},
        # T+0 breakout
        {"datetime": pd.Timestamp("2026-12-01"), "open": 2315.0, "high": 2465.0, "low": 2305.1, "close": 2445.2, "volume": 3_000_000.0},
        # T+1 single small red pullback bar
        {"datetime": pd.Timestamp("2026-12-02"), "open": 2440.0, "high": 2450.0, "low": 2390.0, "close": 2395.0, "volume": 600_000.0},
        # T+2 strong green turn bar (2nd candle entry!)
        {"datetime": pd.Timestamp("2026-12-03"), "open": 2392.0, "high": 2435.0, "low": 2385.0, "close": 2430.0, "volume": 650_000.0},
        # T+3 another green bar — must NOT create a second trade in the same cycle
        {"datetime": pd.Timestamp("2026-12-04"), "open": 2432.0, "high": 2460.0, "low": 2425.0, "close": 2455.0, "volume": 700_000.0},
    ]
    daily = pd.DataFrame(rows + tail)
    _, trades = pb.backtest_symbol_pullback(
        "TEST2BAR", daily, default_strategy(), pb.PullbackParams(entry_bars=(2, 3)), date(2026, 11, 1)
    )
    assert len(trades) == 1
    assert trades[0].candle_num == 2
    assert trades[0].entry_session == "2026-12-03"
    assert abs(trades[0].entry - 2430.0) < 1e-6


def test_heavy_volume_or_deep_pullback_is_rejected():
    rows = build_trending_base(
        start=date(2024, 1, 1),
        upto=date(2026, 11, 27),
        start_px=1300.0,
        end_px=2244.4,
        cap_high=2422.30,
        vol=830_000.0,
    )
    # Pullback dumps on heavy distribution volume (1.2x breakout volume)
    tail_heavy_vol = [
        {"datetime": pd.Timestamp("2026-11-30"), "open": 2260.0, "high": 2314.5, "low": 2232.4, "close": 2304.1, "volume": 850_000.0},
        {"datetime": pd.Timestamp("2026-12-01"), "open": 2315.0, "high": 2465.0, "low": 2305.1, "close": 2445.2, "volume": 2_000_000.0},
        {"datetime": pd.Timestamp("2026-12-02"), "open": 2440.0, "high": 2450.0, "low": 2390.0, "close": 2395.0, "volume": 2_500_000.0},
        {"datetime": pd.Timestamp("2026-12-03"), "open": 2392.0, "high": 2435.0, "low": 2385.0, "close": 2430.0, "volume": 650_000.0},
    ]
    _, tr = pb.backtest_symbol_pullback(
        "HEAVYVOL", pd.DataFrame(rows + tail_heavy_vol), default_strategy(),
        pb.PullbackParams(), date(2026, 11, 1),
    )
    assert tr == []

    # Pullback slices below breakout candle low (2305.1) -> structure broken
    tail_deep = [
        {"datetime": pd.Timestamp("2026-11-30"), "open": 2260.0, "high": 2314.5, "low": 2232.4, "close": 2304.1, "volume": 850_000.0},
        {"datetime": pd.Timestamp("2026-12-01"), "open": 2315.0, "high": 2465.0, "low": 2305.1, "close": 2445.2, "volume": 3_000_000.0},
        {"datetime": pd.Timestamp("2026-12-02"), "open": 2440.0, "high": 2450.0, "low": 2280.0, "close": 2395.0, "volume": 500_000.0},
        {"datetime": pd.Timestamp("2026-12-03"), "open": 2392.0, "high": 2435.0, "low": 2385.0, "close": 2430.0, "volume": 500_000.0},
    ]
    _, tr2 = pb.backtest_symbol_pullback(
        "DEEPPB", pd.DataFrame(rows + tail_deep), default_strategy(),
        pb.PullbackParams(), date(2026, 11, 1),
    )
    assert tr2 == []


# --------------------------------------------------------------------------- #
#  3. Gap-Aware Conservative Walker Unit Tests
# --------------------------------------------------------------------------- #
def _feats_from_bars(bars: list[tuple[str, float, float, float, float]]) -> dict:
    df = pd.DataFrame([
        {"datetime": pd.Timestamp(d), "open": o, "high": h, "low": l, "close": c, "volume": 1000.0}
        for d, o, h, l, c in bars
    ])
    return pb.causal_daily_features(df)


def test_walker_gap_through_target_and_stop_and_both_touched():
    params = pb.PullbackParams(time_stop_sessions=10)

    # Gap above target fills at open (better than limit)
    f_tgap = _feats_from_bars([
        ("2026-01-01", 100, 102, 98, 100),
        ("2026-01-02", 115, 118, 112, 116),
    ])
    res = pb.walk_pullback_trade(f_tgap, 0, 100.0, 95.0, 110.0, params)
    assert res is not None and res["exit_reason"] == "target_gap" and res["exit_price"] == 115.0

    # Gap below stop fills at open (worse than stop)
    f_sgap = _feats_from_bars([
        ("2026-01-01", 100, 102, 98, 100),
        ("2026-01-02", 91, 96, 90, 94),
    ])
    res = pb.walk_pullback_trade(f_sgap, 0, 100.0, 95.0, 110.0, params)
    assert res is not None and res["exit_reason"] == "stop_gap" and res["exit_price"] == 91.0

    # Both stop and target touched on the same bar -> conservative stop loss
    f_both = _feats_from_bars([
        ("2026-01-01", 100, 102, 98, 100),
        ("2026-01-02", 100, 112, 94, 108),
    ])
    res = pb.walk_pullback_trade(f_both, 0, 100.0, 95.0, 110.0, params)
    assert res is not None and res["exit_reason"] == "both_stop" and res["exit_price"] == 95.0


def test_walker_breakeven_applies_only_on_subsequent_sessions():
    params = pb.PullbackParams(time_stop_sessions=10, breakeven_at_r=1.5)
    # Entry=100, Stop=90 (1R=10, +1.5R=115), Target=130.
    # Day 1 dips to 96 (above 90 stop) then hits 116 (>=115 -> arms BE for Day 2+).
    # Day 2 drops to 99 -> stops out at breakeven 100.0!
    f = _feats_from_bars([
        ("2026-01-01", 100, 102, 98, 100),
        ("2026-01-02", 100, 116, 96, 112),
        ("2026-01-05", 105, 106, 99, 101),
    ])
    res = pb.walk_pullback_trade(f, 0, 100.0, 90.0, 130.0, params)
    assert res is not None
    assert res["sessions_held"] == 2
    assert res["exit_reason"] == "stop"
    assert res["exit_price"] == 100.0


def test_walker_time_stop_and_censoring():
    params = pb.PullbackParams(time_stop_sessions=3)
    f_short = _feats_from_bars([
        ("2026-01-01", 100, 101, 99, 100),
        ("2026-01-02", 100, 102, 99, 101),
        ("2026-01-05", 101, 103, 100, 102),
    ])
    assert pb.walk_pullback_trade(f_short, 0, 100.0, 90.0, 130.0, params) is None

    f_done = _feats_from_bars([
        ("2026-01-01", 100, 101, 99, 100),
        ("2026-01-02", 100, 102, 99, 101),
        ("2026-01-05", 101, 103, 100, 102),
        ("2026-01-06", 102, 105, 101, 104),
    ])
    res = pb.walk_pullback_trade(f_done, 0, 100.0, 90.0, 130.0, params)
    assert res is not None and res["exit_reason"] == "time" and res["exit_price"] == 104.0


# --------------------------------------------------------------------------- #
#  4. Optimization Grids & PDF Report Generation Tests
# --------------------------------------------------------------------------- #
def test_optimization_fields_and_grids_and_pdf_generation(tmp_path):
    from pullback_backtest_pdf import build_pullback_pdf

    scfg = default_strategy()
    params = pb.PullbackParams(entry_mode="turn", entry_bars=(2, 3), stop_mode="pb_low_atr", target_rr=2.0)

    df_closed = make_wockpharma_fixture(include_continuation=True)
    df_active = make_wockpharma_fixture(include_continuation=False)

    evs1, tr1 = pb.backtest_symbol_pullback("WOCK_WIN", df_closed, scfg, params, date(2026, 1, 1))
    evs2, tr2 = pb.backtest_symbol_pullback("WOCK_OPEN", df_active, scfg, params, date(2026, 1, 1))

    assert len(tr1) == 1 and len(tr2) == 1
    w = tr1[0]
    assert w.status == "closed"
    assert w.tp_touched == "yes" and w.sl_touched == "no"
    assert w.tp_pct is not None and w.tp_pct > 0
    assert w.rr_planned is not None and abs(w.rr_planned - 2.0) < 1e-6
    assert w.qty >= 1 and w.invested > 0
    assert w.net_pnl is not None and w.net_pnl > 0
    assert w.mfe_r > 0

    loaded = [("WOCK_WIN", df_closed, evs1), ("WOCK_OPEN", df_active, evs2)]
    grids = pb.compute_optimization_grids(loaded, params)
    for key in ("ablation", "tp_grid", "sl_grid", "be_grid", "candle_grid"):
        assert key in grids and len(grids[key]) >= 4

    all_trades = tr1 + tr2
    csv_path = tmp_path / "trades.csv"
    pdf_direct = tmp_path / "report_direct.pdf"
    pdf_from_csv = tmp_path / "report_csv.pdf"
    pdf_bare = tmp_path / "report_bare.pdf"

    pb.export_trades_csv(
        all_trades, csv_path,
        params_meta={"entry_mode": "turn", "round_trip_cost_pct": 0.22},
        summary_meta={"n_symbols": 2, "n_events": 2},
        optimization_grids=grids,
    )
    assert csv_path.exists() and csv_path.with_suffix(".meta.json").exists()

    # 1) Direct in-memory PDF build
    build_pullback_pdf(
        pb.trades_to_dataframe(all_trades),
        pdf_direct,
        params_meta={"entry_mode": "turn"},
        summary_meta={"n_symbols": 2, "n_events": 2},
        optimization_grids=grids,
    )
    assert pdf_direct.exists() and pdf_direct.read_bytes().startswith(b"%PDF-")
    assert pdf_direct.stat().st_size > 15_000

    # 2) Standalone CSV + sidecar JSON build
    build_pullback_pdf(csv_path, pdf_from_csv)
    assert pdf_from_csv.exists() and pdf_from_csv.read_bytes().startswith(b"%PDF-")

    # 3) Bare CSV fallback (no .meta.json -> uses MFE/MAE approximate sweeps)
    bare_csv = tmp_path / "bare.csv"
    bare_csv.write_text(csv_path.read_text())
    build_pullback_pdf(bare_csv, pdf_bare)
    assert pdf_bare.exists() and pdf_bare.read_bytes().startswith(b"%PDF-")


def test_cli_generates_pdf_report_by_default(tmp_path):
    data_dir = tmp_path / "daily"
    data_dir.mkdir()
    df = make_wockpharma_fixture(include_continuation=True)
    df.rename(columns={
        "datetime": "Date", "open": "Open", "high": "High",
        "low": "Low", "close": "Close", "volume": "Volume",
    }).assign(Series="EQ").to_csv(data_dir / "wockpharma.csv", index=False)

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("strategy:\n  use_mcap: false\n  strict_entry: true\n  drop_c09: true\n")

    pdf_out = tmp_path / "auto_report.pdf"
    csv_out = tmp_path / "auto_trades.csv"
    rc = pb.main([
        "--data-dir", str(data_dir),
        "--start", "2026-01-01",
        "--workers", "1",
        "--config", str(cfg_path),
        "--pdf-out", str(pdf_out),
        "--csv-out", str(csv_out),
        "--show-trades", "5",
    ])
    assert rc == 0
    assert pdf_out.exists() and pdf_out.read_bytes().startswith(b"%PDF-")
    assert csv_out.exists()


# --------------------------------------------------------------------------- #
#  5. Repo Hygiene & Live-Rule Reuse Contract
# --------------------------------------------------------------------------- #
def test_engine_reuses_live_strategy_and_never_touches_live_state_or_telegram():
    src = (ROOT / "pullback_backtest.py").read_text()
    for fn in ("build_weekly_bars", "build_snapshot", "replay_week"):
        assert fn in src, f"pullback_backtest.py must call live strategy.{fn}"
    for forbidden in ("build_telegram", "import telegram", "AlertState",
                      "ob_precision_state.json", "strategy_alert_state.json",
                      "precision_ob_entry_state.json"):
        assert forbidden not in src, f"research backtest must not touch {forbidden}"

    wf = (ROOT / ".github" / "workflows" / "pullback_backtest.yml").read_text()
    assert "schedule:" not in wf, "research backtest workflow must be manual-only"
    assert "contents: read" in wf, "research backtest workflow must be read-only"
    assert "git push" not in wf and "git commit" not in wf
    assert 'default: "v2"' in wf, "workflow should default to V2 optimized preset"
    assert "- v2_buffered" in wf, "manual research workflow should expose the additive buffered preset"


# --------------------------------------------------------------------------- #
#  6. V2 Precision Presets, 4-Pillar Gates & Asymmetric Runner Tests
# --------------------------------------------------------------------------- #
def test_presets_are_well_formed_and_distinct():
    from dataclasses import asdict

    v2 = pb.PullbackParams.from_preset("v2")
    v2b = pb.PullbackParams.from_preset("v2_buffered")
    v2s = pb.PullbackParams.from_preset("v2_single")
    v2a = pb.PullbackParams.from_preset("v2_active")
    v1 = pb.PullbackParams.from_preset("v1")

    assert v2.preset_name == "v2"
    assert v2.entry_bars == (2, 3)
    assert v2.require_52w is True
    assert v2.min_market_breadth_pct == 42.0
    assert v2.min_turn_vol_ratio == 0.85
    assert v2.stop_mode == "tight_struct"
    assert v2.max_risk_pct == 6.5
    assert v2.close_below_pb_low_exit is True
    assert v2.stall_bars == 12
    assert v2.scale_out_weight == 0.35 and v2.scale_out_r == 1.40 and v2.post_scale_stop_r == -0.50
    assert v2.target_mode == "chandelier"
    assert v2.breakout_low_buffer_atr == 0.0

    # The new variant differs from V2 only by the tested 0.15 ATR structural tolerance.
    assert v2b.preset_name == "v2_buffered"
    assert v2b.breakout_low_buffer_atr == 0.15
    buffered_fields = asdict(v2b)
    v2_fields = asdict(v2)
    buffered_fields.update(preset_name=v2_fields["preset_name"], breakout_low_buffer_atr=0.0)
    assert buffered_fields == v2_fields

    assert v2s.scale_out_weight == 0.0 and v2s.target_mode == "chandelier"
    assert v2a.min_turn_vol_ratio < v2.min_turn_vol_ratio
    assert v2a.min_market_breadth_pct == 38.0
    assert v1.target_mode == "rr" and v1.stop_mode == "atr" and v1.scale_out_weight == 0.0


def test_market_breadth_gate_filters_weak_tape_causally():
    df_win = make_wockpharma_fixture(include_continuation=True)
    scfg = default_strategy()
    v2_params = pb.PullbackParams.from_preset("v2")

    # Explicit breadth map with weak breadth (< 48%) blocks V2 entry on 2026-12-04
    weak_breadth = {"2026-12-03": 28.0, "2026-12-04": 31.0}
    _, tr_blocked = pb.backtest_symbol_pullback(
        "WOCK_B", df_win, scfg, v2_params, date(2026, 1, 1), market_breadth_map=weak_breadth
    )
    assert tr_blocked == []

    # Constructive breadth (>= 48%) admits the same setup
    strong_breadth = {"2026-12-03": 64.0, "2026-12-04": 66.0}
    _, tr_allowed = pb.backtest_symbol_pullback(
        "WOCK_B", df_win, scfg, v2_params, date(2026, 1, 1), market_breadth_map=strong_breadth
    )
    assert len(tr_allowed) == 1
    assert abs(tr_allowed[0].market_breadth_pct - 66.0) < 1e-6


def test_turn_volume_ratio_gate_filters_muted_turn_candles():
    df_muted = make_wockpharma_fixture(include_continuation=True)
    # Crush turn-candle volume on 2026-12-04 so turn_vol_ratio < 0.85
    mask = df_muted["datetime"] == pd.Timestamp("2026-12-04")
    df_muted.loc[mask, "volume"] = 80_000.0

    scfg = default_strategy()
    v2 = pb.PullbackParams.from_preset("v2")
    _, tr = pb.backtest_symbol_pullback("WOCK_MUTED", df_muted, scfg, v2, date(2026, 1, 1))
    assert tr == [], "muted turn-candle volume below 0.85x pullback mean must be rejected"


def test_small_loss_controls_close_below_pb_low_and_stall_exit():
    # Entry=100, Stop=94 (1R=6), PB_Low=96.5. Close below PB_Low (96.0) before +1.25R -> early small loss!
    params_pb = pb.PullbackParams(
        time_stop_sessions=20,
        close_below_pb_low_exit=True,
        target_mode="none",
    )
    f_pb = _feats_from_bars([
        ("2026-01-01", 100, 101, 99, 100),
        ("2026-01-02", 100, 103, 98, 101),
        ("2026-01-05", 99, 100, 95.5, 96.0),  # close 96.0 < pb_low 96.5 (while > hard stop 94.0)
    ])
    res_pb = pb.walk_pullback_trade(f_pb, 0, 100.0, 94.0, None, params_pb, min_pb_low=96.5)
    assert res_pb is not None
    assert res_pb["exit_reason"] == "pb_low_close"
    assert res_pb["exit_price"] == 96.0

    # Stall exit: after 4 bars with MFE < 0.60R (103.6) and close < entry & EMA20 -> stall_exit
    params_st = pb.PullbackParams(
        time_stop_sessions=20,
        stall_bars=4,
        stall_min_r=0.60,
        target_mode="none",
    )
    f_st = _feats_from_bars([
        ("2026-01-01", 100, 102, 99, 100),
        ("2026-01-02", 100, 102, 98, 99.5),
        ("2026-01-05", 99.5, 101, 98, 99.2),
        ("2026-01-06", 99.2, 101, 98, 99.0),
        ("2026-01-07", 99.0, 100, 97.5, 98.0),
    ])
    res_st = pb.walk_pullback_trade(f_st, 0, 100.0, 94.0, None, params_st)
    assert res_st is not None
    assert res_st["exit_reason"] == "stall_exit"
    assert res_st["sessions_held"] == 4


def test_two_tranche_chandelier_runner_banks_partial_and_captures_big_winner():
    params = pb.PullbackParams(
        target_mode="chandelier",
        chandelier_atr_mult=3.5,
        trail_activate_r=2.0,
        scale_out_weight=0.35,
        scale_out_r=1.40,
        post_scale_stop_r=-0.50,
        time_stop_sessions=30,
        round_trip_cost_pct=0.22,
    )

    # Case A: Touches +1.4R (108.4 on Entry=100, Stop=94, 1R=6), then pulls back to -0.50R (97.0).
    # Instead of a full -6.22% loss OR choking at 100.0 BE on a tiny dip to 98.5,
    # 35% banks +8.4% gross and 65% exits at 97.0 (-3.0% gross) -> blended POSITIVE net return!
    f_partial_save = _feats_from_bars([
        ("2026-01-01", 100, 101, 99, 100),
        ("2026-01-02", 101, 109.5, 100.5, 106.0),  # hits +1.4R (108.4) -> arms post_scale_stop=97.0
        ("2026-01-05", 104, 105.0, 98.5, 101.0),   # dips below 100 BE to 98.5, survives!
        ("2026-01-06", 99, 100.0, 96.5, 97.5),     # hits 97.0 runner stop
    ])
    res_a = pb.walk_pullback_trade(f_partial_save, 0, 100.0, 94.0, None, params)
    assert res_a is not None
    assert res_a["leg1_hit"] is True
    assert res_a["net_pct"] > 0.5, f"expected protected small winner, got {res_a['net_pct']}"

    # Case B: Super-runner rallies to +45% (145) before Chandelier stop locks in big multi-R gain!
    bars_b = [("2026-01-01", 100, 102, 98, 100)]
    px = 100.0
    for d in range(2, 18):
        px += 3.0
        bars_b.append((f"2026-01-{d:02d}", px - 2, px + 1, px - 3, px))
    # Sharp reversal bar triggering Chandelier stop
    bars_b.append(("2026-01-19", px - 1, px, px - 18, px - 16))
    f_big = _feats_from_bars(bars_b)
    res_b = pb.walk_pullback_trade(f_big, 0, 100.0, 94.0, None, params)
    assert res_b is not None
    assert res_b["leg1_hit"] is True
    assert res_b["exit_reason"] == "trail_stop"
    assert res_b["runner_pct"] > 25.0
    assert res_b["net_pct"] > 18.0


def test_cli_end_cutoff_and_pure_equity_breadth_exclude_unmapped_etfs(tmp_path):
    # 1. Verify `--end` CLI flag (used by pullback_backtest.yml PB_END) cuts off future bars cleanly
    data_dir = tmp_path / "daily"
    data_dir.mkdir()
    df_wock = make_wockpharma_fixture(include_continuation=True)
    df_wock.to_csv(data_dir / "wockpharma.csv", index=False)

    csv_before = tmp_path / "before_turn.csv"
    rc1 = pb.main([
        "--preset", "v2",
        "--data-dir", str(data_dir),
        "--start", "2026-01-01",
        "--end", "2026-12-03",
        "--csv-out", str(csv_before),
        "--no-pdf",
        "--workers", "1",
    ])
    assert rc1 == 0
    assert not csv_before.exists(), "2026-12-04 turn must not exist when --end is 2026-12-03"

    csv_on = tmp_path / "on_turn.csv"
    rc2 = pb.main([
        "--preset", "v2",
        "--data-dir", str(data_dir),
        "--start", "2026-01-01",
        "--end", "2026-12-04",
        "--csv-out", str(csv_on),
        "--no-pdf",
        "--workers", "1",
    ])
    assert rc2 == 0
    assert csv_on.exists()
    out_df = pd.read_csv(csv_on)
    assert len(out_df) == 1 and out_df.iloc[0]["status"] == "active"

    # 2. Verify `_scan_one_file` excludes unmapped ETFs from `above50` when `mcaps` is populated
    #    while keeping delisted equities (`cap is None`) in breakout enumeration
    scfg = default_strategy()
    pb._init_worker(scfg, "scanner", "2026-01-01", 26, "2024-01-01", None, {"MAPPEDEQ": 5000.0}, None)
    sym_u, _, evs_u, dts_u, abv_u = pb._scan_one_file(str(data_dir / "wockpharma.csv"))
    assert sym_u == "WOCKPHARMA"
    assert len(evs_u) >= 1, "delisted/unmapped equities must stay in event enumeration (zero survivorship bias)"
    assert abv_u is None and dts_u == [], "unmapped ETFs/tickers must not skew cross-sectional equity breadth"


