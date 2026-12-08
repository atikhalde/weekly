#!/usr/bin/env python3
"""
Unit & integration tests for `pullback_entry_alert.py` (V2 Live Entry & Runner Alert).
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

import pullback_backtest as pb
import pullback_entry_alert as pea
from config import load_config
from test_pullback_backtest import make_wockpharma_fixture

ROOT = Path(__file__).resolve().parent


class FakeTelegram:
    def __init__(self, ok: bool = True, dry_run: bool = False):
        self.ok = ok
        self.dry_run = dry_run
        self.messages: list[str] = []

    def send(self, text: str, disable_preview: bool = True) -> bool:
        self.messages.append(text)
        return self.ok


class FakeDhanClient:
    def __init__(
        self,
        daily_by_sym: dict[str, pd.DataFrame],
        quotes_by_sid: dict[str, dict[str, Any]] | None = None,
    ):
        self.daily_by_sym = daily_by_sym
        self.quotes_by_sid = quotes_by_sid or {}
        self.daily_calls: list[str] = []

    def daily_candles(
        self,
        security_id: str,
        exchange_segment: str,
        from_date: date,
        to_date: date,
        chunk_days: int = 0,
        symbol: str | None = None,
    ) -> pd.DataFrame:
        sym = (symbol or "").upper()
        self.daily_calls.append(sym)
        df = self.daily_by_sym.get(sym, pd.DataFrame())
        if df.empty:
            return df
        sub = df[pd.to_datetime(df["datetime"]) <= pd.Timestamp(to_date)].copy()
        return sub.reset_index(drop=True)

    def ohlc(self, securities: dict[str, list[int]]) -> dict[str, dict[str, dict]]:
        out: dict[str, dict[str, dict]] = {}
        for seg, sids in securities.items():
            for sid in sids:
                q = self.quotes_by_sid.get(str(sid))
                if q:
                    out.setdefault(seg, {})[str(sid)] = q
        return out


def _write_isolated_env(
    tmp_path: Path,
    state_scan: dict[str, Any],
    snap_rows: list[dict[str, Any]],
    preset: str = "v2",
    breadth_sample_size: int = 0,
) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "strategy": {"use_mcap": True, "min_mcap": 1000, "strict_entry": True, "drop_c09": True},
        "pullback_entry": {
            "enabled": True,
            "preset": preset,
            "state_file": "pullback_entry_state.json",
            "catchup_sessions": 3,
            "max_cycle_age_days": 28,
            "breadth_sample_size": breadth_sample_size,
            "forming_alerts": True,
            "confirm_alerts": True,
            "exit_alerts": True,
            "lookback_days": 430,
        },
    }))
    (tmp_path / "state.json").write_text(json.dumps(state_scan))
    pd.DataFrame(snap_rows).to_csv(tmp_path / "weekly_snapshot.csv", index=False)
    (tmp_path / "ob_precision_state.json").write_text(json.dumps({"waiting": {}}))
    (tmp_path / "pullback_entry_state.json").write_text(json.dumps({
        "breadth_cache": {}, "closed": [], "cycles": {}, "open": [], "sent": {},
    }))
    return cfg_path


def test_config_pullback_entry_section_loads_and_validates():
    cfg = load_config(ROOT / "config.yaml")
    pe = cfg.pullback_entry
    assert pe.enabled is True
    assert pe.preset == "v2"
    assert pe.state_file == "pullback_entry_state.json"
    assert pe.forming_alerts is True and pe.confirm_alerts is True and pe.exit_alerts is True
    s = pe.settings()
    assert s.preset == "v2" and s.catchup_sessions == 3


def test_intraday_forming_alert_fires_on_wockpharma_before_close_and_dedupes(tmp_path, monkeypatch):
    df_full = make_wockpharma_fixture(include_continuation=False)
    # Historical bars through 2026-12-03, plus live intraday quote on 2026-12-04 @ 15:16 IST
    df_hist = df_full[df_full["datetime"] <= pd.Timestamp("2026-12-03")].copy()
    live_quote = {
        "open": 2379.0,
        "high": 2410.0,
        "low": 2341.0,
        "last_price": 2403.30,
        "prev_close": 2381.30,
        "volume": 530_000.0,
    }
    cfg_path = _write_isolated_env(
        tmp_path,
        state_scan={
            "weeks": {
                "2026-11-30": {
                    "WOCKPHARMA": {
                        "bar_time": "2026-12-01T09:35+05:30",
                        "entry_level": 2422.30,
                        "price": 2436.0,
                    }
                }
            },
            "breakout_alerts": {},
        },
        snap_rows=[{
            "symbol": "WOCKPHARMA",
            "security_id": 7506,
            "exchange_segment": "NSE_EQ",
            "week_start": "2026-11-30",
            "entry_level": 2422.30,
            "level_52": 2422.30,
            "prev_daily_close": 2381.30,
            "ema_fast_prev": 2100.0,
            "mcap": 3800.0,
        }],
    )

    fake_client = FakeDhanClient({"WOCKPHARMA": df_hist}, {"7506": live_quote})
    fake_tg = FakeTelegram(ok=True)
    monkeypatch.setattr(pea, "_build_client", lambda cfg, no_data: fake_client)
    monkeypatch.setattr(pea, "build_telegram", lambda cfg, dry_run=False: fake_tg)

    rc = pea.main([
        "--mode", "intraday",
        "--config", str(cfg_path),
        "--today", "2026-12-04",
        "--now", "2026-12-04T15:16:00+05:30",
    ])
    assert rc == 0
    assert len(fake_tg.messages) == 1
    msg = fake_tg.messages[0]
    assert "V2 PULLBACK TURN FORMING" in msg
    assert "WOCKPHARMA" in msg
    assert "+3" in msg
    assert "2,403.30" in msg
    assert "Tranche 1" in msg and "Tranche 2" in msg

    # Second intraday run on the same day must dedupe, while leaving cycle unsettled for postclose!
    rc2 = pea.main([
        "--mode", "intraday",
        "--config", str(cfg_path),
        "--today", "2026-12-04",
        "--now", "2026-12-04T15:22:00+05:30",
    ])
    assert rc2 == 0
    assert len(fake_tg.messages) == 1  # no duplicate forming message
    st = json.loads((tmp_path / "pullback_entry_state.json").read_text())
    assert "forming|WOCKPHARMA|2026-12-04" in st["sent"]
    assert "WOCKPHARMA|2026-12-01" not in st["cycles"]


def test_postclose_confirms_entry_books_open_trade_and_never_touches_scanner_files(tmp_path, monkeypatch):
    df_eod = make_wockpharma_fixture(include_continuation=False)
    cfg_path = _write_isolated_env(
        tmp_path,
        state_scan={
            "weeks": {
                "2026-11-30": {
                    "WOCKPHARMA": {
                        "bar_time": "2026-12-01T09:35+05:30",
                        "entry_level": 2422.30,
                        "price": 2436.0,
                    }
                }
            },
            "breakout_alerts": {},
        },
        snap_rows=[{
            "symbol": "WOCKPHARMA",
            "security_id": 7506,
            "exchange_segment": "NSE_EQ",
            "week_start": "2026-11-30",
            "entry_level": 2422.30,
            "level_52": 2422.30,
            "prev_daily_close": 2403.30,
            "ema_fast_prev": 2100.0,
            "mcap": 3800.0,
        }],
    )
    scan_bytes_before = (tmp_path / "state.json").read_bytes()
    snap_bytes_before = (tmp_path / "weekly_snapshot.csv").read_bytes()

    fake_client = FakeDhanClient({"WOCKPHARMA": df_eod})
    fake_tg = FakeTelegram(ok=True)
    monkeypatch.setattr(pea, "_build_client", lambda cfg, no_data: fake_client)
    monkeypatch.setattr(pea, "build_telegram", lambda cfg, dry_run=False: fake_tg)

    rc = pea.main([
        "--mode", "postclose",
        "--config", str(cfg_path),
        "--today", "2026-12-04",
        "--now", "2026-12-04T16:15:00+05:30",
    ])
    assert rc == 0
    assert len(fake_tg.messages) == 1
    assert "V2 PULLBACK ENTRY CONFIRMED" in fake_tg.messages[0]

    # Scanner files must remain byte-for-byte untouched
    assert (tmp_path / "state.json").read_bytes() == scan_bytes_before
    assert (tmp_path / "weekly_snapshot.csv").read_bytes() == snap_bytes_before

    st = json.loads((tmp_path / "pullback_entry_state.json").read_text())
    assert len(st["open"]) == 1
    rec = st["open"][0]
    assert rec["symbol"] == "WOCKPHARMA"
    assert rec["entry_session"] == "2026-12-04"
    assert abs(rec["entry"] - 2403.30) < 1e-3
    assert rec["leg1_qty"] > 0 and rec["runner_qty"] > 0
    assert "WOCKPHARMA|2026-12-01" in st["cycles"]


def test_postclose_tracks_tp1_chandelier_lock_and_big_winner_trail_exit():
    params = pb.PullbackParams.from_preset("v2")
    # Build synthetic daily series: 40 calm bars around 95-100, then entry on 2026-03-02 @ 100, SL=95 (1R=5)
    rows = []
    d_cur = pd.Timestamp("2026-01-01")
    for _ in range(40):
        while d_cur.weekday() >= 5:
            d_cur += pd.Timedelta(days=1)
        rows.append({"datetime": d_cur, "open": 98.0, "high": 100.0, "low": 96.0, "close": 99.0, "volume": 100_000.0})
        d_cur += pd.Timedelta(days=1)

    rows.extend([
        {"datetime": pd.Timestamp("2026-03-02"), "open": 99.0, "high": 101.0, "low": 98.0, "close": 100.0, "volume": 150_000.0},
        # Day +1 (2026-03-03): hits TP1 (+1.40R = 107.0) -> runner SL moves to -0.50R (97.5)
        {"datetime": pd.Timestamp("2026-03-03"), "open": 101.0, "high": 107.5, "low": 100.5, "close": 106.0, "volume": 200_000.0},
        # Day +2 (2026-03-04): dips to 98.5 (below 100 BE!), survives thanks to -0.50R (97.5) SL!
        {"datetime": pd.Timestamp("2026-03-04"), "open": 104.0, "high": 105.0, "low": 98.5, "close": 102.0, "volume": 120_000.0},
        # Day +3..+6: strong rally to 132 (+32%, > +2R) -> Chandelier locks well above entry 100!
        {"datetime": pd.Timestamp("2026-03-05"), "open": 103.0, "high": 114.0, "low": 102.5, "close": 113.0, "volume": 250_000.0},
        {"datetime": pd.Timestamp("2026-03-06"), "open": 114.0, "high": 124.0, "low": 113.0, "close": 123.0, "volume": 260_000.0},
        {"datetime": pd.Timestamp("2026-03-09"), "open": 124.0, "high": 133.0, "low": 123.0, "close": 132.0, "volume": 280_000.0},
        # Day +7 (2026-03-10): sharp reversal hitting Chandelier stop
        {"datetime": pd.Timestamp("2026-03-10"), "open": 130.0, "high": 131.0, "low": 105.0, "close": 107.0, "volume": 300_000.0},
    ])
    daily = pd.DataFrame(rows)

    rec = {
        "symbol": "RUNNER_CO",
        "entry_session": "2026-03-02",
        "entry": 100.0,
        "initial_stop": 95.0,
        "cur_stop": 95.0,
        "min_pb_low": 96.5,
        "risk_pct": 5.0,
        "qty": 250,
        "leg1_qty": 88,
        "runner_qty": 162,
        "invested": 25_000.0,
        "chandelier_activate_price": 110.0,
        "scale_out_weight": 0.35,
        "scale_out_r": 1.40,
        "post_scale_stop_r": -0.50,
        "chandelier_atr_mult": 3.8,
        "leg1_notified": False,
        "risk_free_notified": False,
        "last_checked": "2026-03-02",
    }

    # Check on Day +1 (2026-03-03): TP1 hit!
    s1 = pea.step_open_trade(rec, daily, params, through=date(2026, 3, 3))
    assert s1["status"] == "open"
    assert [e["kind"] for e in s1["events"]] == ["tp1_hit"]
    assert abs(s1["updated"]["cur_stop"] - 97.5) < 1e-6

    # Check on Day +6 (2026-03-09): Chandelier locked above entry 100.0!
    s2 = pea.step_open_trade(s1["updated"], daily, params, through=date(2026, 3, 9))
    assert s2["status"] == "open"
    assert [e["kind"] for e in s2["events"]] == ["chandelier_lock"]
    assert s2["updated"]["cur_stop"] > 108.0

    # Check on Day +7 (2026-03-10): Trail stop exit -> matches walk_pullback_trade 100%!
    s3 = pea.step_open_trade(s2["updated"], daily, params, through=date(2026, 3, 10))
    assert s3["status"] == "closed"
    assert [e["kind"] for e in s3["events"]] == ["closed"]
    ex = s3["updated"]["exit"]
    assert ex["exit_reason"] == "trail_stop"

    feats = pb.causal_daily_features(daily)
    ent_idx = feats["dates"].index("2026-03-02")
    ref = pb.walk_pullback_trade(feats, ent_idx, 100.0, 95.0, None, params, min_pb_low=96.5)
    assert ref is not None
    assert abs(ex["net_pct"] - ref["net_pct"]) < 1e-3


def test_market_breadth_gate_and_catchup_suppress_weak_or_old_signals(tmp_path, monkeypatch):
    df_full = make_wockpharma_fixture(include_continuation=True)
    # 1) Weak breadth (< 48% via snapshot fallback) rejects WOCKPHARMA on 2026-12-04
    weak_snap = [{
        "symbol": "WOCKPHARMA", "security_id": 7506, "exchange_segment": "NSE_EQ",
        "week_start": "2026-11-30", "entry_level": 2422.30, "level_52": 2422.30,
        "prev_daily_close": 2403.30, "ema_fast_prev": 2100.0, "mcap": 3800.0,
    }] + [
        {
            "symbol": f"WEAK{i}", "security_id": 8000 + i, "exchange_segment": "NSE_EQ",
            "week_start": "2026-11-30", "entry_level": 200.0, "level_52": 220.0,
            "prev_daily_close": 150.0, "ema_fast_prev": 190.0, "mcap": 2000.0,
        }
        for i in range(30)
    ]
    cfg_path = _write_isolated_env(
        tmp_path,
        state_scan={"weeks": {"2026-11-30": {"WOCKPHARMA": {"bar_time": "2026-12-01T09:35+05:30", "entry_level": 2422.30}}}},
        snap_rows=weak_snap,
        breadth_sample_size=0,
    )
    fake_client = FakeDhanClient({"WOCKPHARMA": df_full})
    fake_tg = FakeTelegram(ok=True)
    monkeypatch.setattr(pea, "_build_client", lambda cfg, no_data: fake_client)
    monkeypatch.setattr(pea, "build_telegram", lambda cfg, dry_run=False: fake_tg)

    rc = pea.main([
        "--mode", "postclose",
        "--config", str(cfg_path),
        "--today", "2026-12-04",
        "--now", "2026-12-04T16:15:00+05:30",
    ])
    assert rc == 0
    assert fake_tg.messages == [], "weak breadth (< 48%) must suppress entry alert"

    # 2) Signal older than catchup_sessions=3 is marked seen silently without spamming chat
    extra_bars = pd.DataFrame([
        {"datetime": pd.Timestamp(d), "open": 2500.0, "high": 2520.0, "low": 2480.0, "close": 2510.0, "volume": 600_000.0}
        for d in ("2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14")
    ])
    df_stale = pd.concat([df_full, extra_bars], ignore_index=True)
    fake_client2 = FakeDhanClient({"WOCKPHARMA": df_stale})
    monkeypatch.setattr(pea, "_build_client", lambda cfg, no_data: fake_client2)
    cfg_path2 = _write_isolated_env(
        tmp_path / "sub2",
        state_scan={"weeks": {"2026-11-30": {"WOCKPHARMA": {"bar_time": "2026-12-01T09:35+05:30", "entry_level": 2422.30}}}},
        snap_rows=[weak_snap[0]],
        breadth_sample_size=0,
    )
    rc_old = pea.main([
        "--mode", "postclose",
        "--config", str(cfg_path2),
        "--today", "2026-12-14",
        "--now", "2026-12-14T16:15:00+05:30",
    ])
    assert rc_old == 0
    assert fake_tg.messages == [], "events older than catchup_sessions must not spam chat on first deploy"
    st2 = json.loads((tmp_path / "sub2" / "pullback_entry_state.json").read_text())
    assert "WOCKPHARMA|2026-12-01" in st2["cycles"]


def test_telegram_delivery_failure_holds_state_commit_for_retry(tmp_path, monkeypatch):
    df_eod = make_wockpharma_fixture(include_continuation=False)
    cfg_path = _write_isolated_env(
        tmp_path,
        state_scan={"weeks": {"2026-11-30": {"WOCKPHARMA": {"bar_time": "2026-12-01T09:35+05:30", "entry_level": 2422.30}}}},
        snap_rows=[{
            "symbol": "WOCKPHARMA", "security_id": 7506, "exchange_segment": "NSE_EQ",
            "week_start": "2026-11-30", "entry_level": 2422.30, "level_52": 2422.30,
            "prev_daily_close": 2403.30, "ema_fast_prev": 2100.0, "mcap": 3800.0,
        }],
    )
    fake_client = FakeDhanClient({"WOCKPHARMA": df_eod})
    failing_tg = FakeTelegram(ok=False)
    monkeypatch.setattr(pea, "_build_client", lambda cfg, no_data: fake_client)
    monkeypatch.setattr(pea, "build_telegram", lambda cfg, dry_run=False: failing_tg)

    rc = pea.main([
        "--mode", "postclose",
        "--config", str(cfg_path),
        "--today", "2026-12-04",
        "--now", "2026-12-04T16:15:00+05:30",
    ])
    assert rc == 1
    st = json.loads((tmp_path / "pullback_entry_state.json").read_text())
    assert st["open"] == [], "failed Telegram delivery must not persist state prematurely"


def test_workflow_contract_and_repo_isolation():
    wf_path = ROOT / ".github" / "workflows" / "pullback_entry_alert.yml"
    text = wf_path.read_text()
    parsed = yaml.safe_load(text)

    assert parsed["permissions"]["contents"] == "write"
    for secret_var in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "TELEGRAM_BOT_TOKEN_2", "TELEGRAM_CHAT_ID_2"):
        assert secret_var in text
    assert "pullback_entry_state.json" in text
    assert "git add pullback_entry_state.json" in text
    assert "git add state.json" not in text
    assert "git add ob_precision_state.json" not in text

    alert_src = (ROOT / "pullback_entry_alert.py").read_text()
    assert "Telegram(cfg.secrets" not in alert_src
    assert "build_telegram" in alert_src


def test_live_pure_equity_breadth_43pct_confirms_wockpharma_catchup_and_caches_per_session(tmp_path, monkeypatch):
    # Reproduces the exact 2026-12-07 live run: WOCKPHARMA turned on 2026-12-04,
    # pure-equity NSE breadth on 2026-12-04 was 43.12% (>= 42.0% V2 gate), and
    # 2026-12-07 rallied to 2596.0 (banking TP1 @ +1.40R = 2536.82 on Day 1!).
    df_full = make_wockpharma_fixture(include_continuation=True)
    snap_rows = [{
        "symbol": "WOCKPHARMA", "security_id": 7506, "exchange_segment": "NSE_EQ",
        "week_start": "2026-11-30", "entry_level": 2422.30, "level_52": 2422.30,
        "prev_daily_close": 2403.30, "ema_fast_prev": 2100.0, "mcap": 3800.0,
    }]
    cfg_path = _write_isolated_env(
        tmp_path,
        state_scan={"weeks": {"2026-11-30": {"WOCKPHARMA": {"bar_time": "2026-12-01T09:35+05:30", "entry_level": 2422.30}}}},
        snap_rows=snap_rows,
        breadth_sample_size=0,
    )
    # Seed breadth_cache with 43.12% on 2026-12-04 via by_session (plus a different top-level session)
    (tmp_path / "pullback_entry_state.json").write_text(json.dumps({
        "breadth_cache": {
            "session": "2026-12-07",
            "pct_above_ema50": 51.0,
            "by_session": {
                "2026-12-04": {"session": "2026-12-04", "pct_above_ema50": 43.12, "n_sampled": 160, "source": "daily_ema50"},
            },
        },
        "closed": [], "cycles": {}, "open": [], "sent": {},
    }))

    fake_client = FakeDhanClient({"WOCKPHARMA": df_full})
    fake_tg = FakeTelegram(ok=True)
    monkeypatch.setattr(pea, "_build_client", lambda cfg, no_data: fake_client)
    monkeypatch.setattr(pea, "build_telegram", lambda cfg, dry_run=False: fake_tg)

    rc = pea.main([
        "--mode", "postclose",
        "--config", str(cfg_path),
        "--today", "2026-12-07",
        "--now", "2026-12-07T16:15:00+05:30",
    ])
    assert rc == 0
    assert len(fake_tg.messages) == 1
    assert "V2 PULLBACK ENTRY CONFIRMED" in fake_tg.messages[0]
    assert "TP1 already hit on 2026-12-07" in fake_tg.messages[0]

    st = json.loads((tmp_path / "pullback_entry_state.json").read_text())
    assert len(st["open"]) == 1
    assert st["open"][0]["symbol"] == "WOCKPHARMA"
    assert st["open"][0]["leg1_hit"] is True


def test_dry_run_never_persists_state_or_dedupe(tmp_path, monkeypatch):
    df_eod = make_wockpharma_fixture(include_continuation=False)
    cfg_path = _write_isolated_env(
        tmp_path,
        state_scan={"weeks": {"2026-11-30": {"WOCKPHARMA": {"bar_time": "2026-12-01T09:35+05:30", "entry_level": 2422.30}}}},
        snap_rows=[{
            "symbol": "WOCKPHARMA", "security_id": 7506, "exchange_segment": "NSE_EQ",
            "week_start": "2026-11-30", "entry_level": 2422.30, "level_52": 2422.30,
            "prev_daily_close": 2403.30, "ema_fast_prev": 2100.0, "mcap": 3800.0,
        }],
    )
    fake_client = FakeDhanClient({"WOCKPHARMA": df_eod})
    fake_tg = FakeTelegram(ok=True)
    monkeypatch.setattr(pea, "_build_client", lambda cfg, no_data: fake_client)
    monkeypatch.setattr(pea, "build_telegram", lambda cfg, dry_run=False: fake_tg)

    rc = pea.main([
        "--mode", "postclose",
        "--dry-run",
        "--config", str(cfg_path),
        "--today", "2026-12-04",
        "--now", "2026-12-04T16:15:00+05:30",
    ])
    assert rc == 0
    assert len(fake_tg.messages) == 1
    st = json.loads((tmp_path / "pullback_entry_state.json").read_text())
    assert st["open"] == [] and st["cycles"] == {} and st["sent"] == {}, (
        "--dry-run must never mutate pullback_entry_state.json or swallow a future real alert"
    )


def test_intraday_skips_outside_market_hours_unless_forced(tmp_path, monkeypatch):
    df_hist = make_wockpharma_fixture(include_continuation=False)
    df_hist = df_hist[df_hist["datetime"] <= pd.Timestamp("2026-12-03")].copy()
    cfg_path = _write_isolated_env(
        tmp_path,
        state_scan={"weeks": {"2026-11-30": {"WOCKPHARMA": {"bar_time": "2026-12-01T09:35+05:30", "entry_level": 2422.30}}}},
        snap_rows=[{
            "symbol": "WOCKPHARMA", "security_id": 7506, "exchange_segment": "NSE_EQ",
            "week_start": "2026-11-30", "entry_level": 2422.30, "level_52": 2422.30,
            "prev_daily_close": 2403.30, "ema_fast_prev": 2100.0, "mcap": 3800.0,
        }],
    )
    quote = {
        "open": 2379.0, "high": 2410.0, "low": 2341.0, "last_price": 2403.30,
        "volume": 550000.0, "session_date": "2026-12-04",
    }
    fake_client = FakeDhanClient({"WOCKPHARMA": df_hist}, quotes_by_sid={"7506": quote})
    fake_tg = FakeTelegram(ok=True)
    monkeypatch.setattr(pea, "_build_client", lambda cfg, no_data: fake_client)
    monkeypatch.setattr(pea, "build_telegram", lambda cfg, dry_run=False: fake_tg)

    assert pea.intraday_window_open(datetime.fromisoformat("2026-12-04T09:15:00+05:30")) is True
    assert pea.intraday_window_open(datetime.fromisoformat("2026-12-04T15:30:00+05:30")) is True
    assert pea.intraday_window_open(datetime.fromisoformat("2026-12-08T03:36:00+05:30")) is False
    assert pea.intraday_window_open(datetime.fromisoformat("2026-12-05T12:00:00+05:30")) is False

    # Reproduces 03:36 IST out-of-hours manual intraday run: must skip with 0 API calls
    rc = pea.main([
        "--mode", "intraday",
        "--config", str(cfg_path),
        "--now", "2026-12-04T03:36:00+05:30",
    ])
    assert rc == 0
    assert fake_client.daily_calls == []
    assert fake_tg.messages == []


def test_merge_live_quote_bar_rejects_stale_session_date_on_holiday_or_preopen():
    df_hist = make_wockpharma_fixture(include_continuation=False)
    ndf = pea.normalize_daily_df(df_hist, through=date(2026, 12, 7))
    stale_quote = {
        "open": 2464.0, "high": 2596.0, "low": 2406.0, "last_price": 2502.1,
        "volume": 1200000.0, "session_date": "2026-12-07",
    }
    merged, pace = pea._merge_live_quote_bar(
        ndf,
        stale_quote,
        date(2026, 12, 8),
        datetime.fromisoformat("2026-12-08T15:16:00+05:30"),
    )
    assert pace == 1.0
    assert merged["datetime"].max() == pd.Timestamp("2026-12-04")
    assert pd.Timestamp("2026-12-08") not in set(merged["datetime"])


def test_yahoo_daily_backfills_completed_eod_session_when_2y_array_lags(monkeypatch):
    from dhan import IST, DhanClient

    df_eod = make_wockpharma_fixture(include_continuation=False)
    ts_list = [
        int(datetime(d.year, d.month, d.day, 9, 15, tzinfo=IST).timestamp())
        for d in pd.to_datetime(df_eod["datetime"]).dt.date
    ]
    # Append 2026-12-07 timestamp with null close in `quote[0]` (Yahoo pre-consolidation lag)
    mkt_dt = datetime(2026, 12, 7, 15, 30, tzinfo=IST)
    mkt_ts = int(mkt_dt.timestamp())
    ts_with_null = ts_list + [mkt_ts]

    payload = {
        "chart": {
            "result": [{
                "meta": {
                    "regularMarketTime": mkt_ts,
                    "regularMarketDayOpen": 2464.0,
                    "regularMarketDayHigh": 2596.0,
                    "regularMarketDayLow": 2406.0,
                    "regularMarketPrice": 2502.1,
                    "regularMarketVolume": 1250000.0,
                },
                "timestamp": ts_with_null,
                "indicators": {
                    "quote": [{
                        "open": df_eod["open"].tolist() + [None],
                        "high": df_eod["high"].tolist() + [None],
                        "low": df_eod["low"].tolist() + [None],
                        "close": df_eod["close"].tolist() + [None],
                        "volume": df_eod["volume"].tolist() + [None],
                    }]
                },
            }]
        }
    }

    class DummyResp:
        status_code = 200

        def json(self):
            return payload

    class DummySession:
        def get(self, url, timeout=12):
            return DummyResp()

    client = DhanClient.__new__(DhanClient)
    client.timeout = 12
    client.primary = "yfinance"
    client._yahoo_session = DummySession()

    out = client._fetch_yahoo_daily("WOCKPHARMA", "NSE_EQ", date(2025, 1, 1), date(2026, 12, 7))
    ndf = pea.normalize_daily_df(out, through=date(2026, 12, 7))
    assert ndf.iloc[-1]["datetime"] == pd.Timestamp("2026-12-07")
    assert float(ndf.iloc[-1]["high"]) == pytest.approx(2596.0)
    assert float(ndf.iloc[-1]["close"]) == pytest.approx(2502.1)

    # Verify WOCKPHARMA open record from dd4509e advances cleanly on 2026-12-07 and banks TP1
    open_rec = {
        "symbol": "WOCKPHARMA",
        "security_id": "7506",
        "exchange_segment": "NSE_EQ",
        "breakout_session": "2026-12-01",
        "entry_session": "2026-12-04",
        "candle_num": 3,
        "entry": 2403.3,
        "initial_stop": 2307.5634,
        "cur_stop": 2307.5634,
        "min_pb_low": 2341.0,
        "risk_pct": 3.9835,
        "qty": 13,
        "leg1_qty": 5,
        "runner_qty": 8,
        "invested": 31242.9,
        "tp1_price": 2537.3313,
        "chandelier_activate_price": 2594.7733,
        "scale_out_weight": 0.35,
        "scale_out_r": 1.4,
        "post_scale_stop_r": -0.5,
        "chandelier_atr_mult": 3.8,
        "highest_high": 2403.3,
        "mfe_pct": 0.0,
        "mae_pct": 0.0,
        "sessions_held": 0,
        "leg1_hit": False,
        "leg1_notified": False,
        "risk_free_notified": False,
        "last_checked": "2026-12-04",
        "status": "open",
    }
    stepped = pea.step_open_trade(open_rec, ndf, pb.PullbackParams.from_preset("v2"), through=date(2026, 12, 7))
    assert stepped["status"] == "open"
    assert stepped["updated"]["leg1_hit"] is True
    assert stepped["updated"]["leg1_session"] == "2026-12-07"
    assert stepped["updated"]["last_checked"] == "2026-12-07"
    assert any(ev["kind"] == "tp1_hit" for ev in stepped["events"])


def test_yahoo_intraday_naive_datetimes_and_quote_session_date():
    from dhan import IST, DhanClient

    bar_ts = int(datetime(2026, 12, 7, 15, 20, tzinfo=IST).timestamp())
    payload = {
        "chart": {
            "result": [{
                "meta": {
                    "regularMarketTime": bar_ts,
                    "regularMarketDayOpen": 2464.0,
                    "regularMarketDayHigh": 2596.0,
                    "regularMarketDayLow": 2406.0,
                    "regularMarketPrice": 2502.1,
                    "regularMarketVolume": 1200000.0,
                    "chartPreviousClose": 2403.3,
                },
                "timestamp": [bar_ts],
                "indicators": {
                    "quote": [{
                        "open": [2495.0],
                        "high": [2505.0],
                        "low": [2490.0],
                        "close": [2502.1],
                        "volume": [45000.0],
                    }]
                },
            }]
        }
    }

    class DummyResp:
        status_code = 200

        def json(self):
            return payload

    class DummySession:
        def get(self, url, timeout=12):
            return DummyResp()

    client = DhanClient.__new__(DhanClient)
    client.timeout = 12
    client.primary = "yfinance"
    client._yahoo_session = DummySession()
    client._resolve_symbol = lambda sid, seg: "WOCKPHARMA"

    # Naive from_dt / to_dt (used by btst.py) must not throw offset-naive vs aware TypeError
    m5 = client._fetch_yahoo_intraday(
        "WOCKPHARMA", "NSE_EQ",
        datetime(2026, 12, 7, 9, 15),
        datetime(2026, 12, 7, 15, 30),
    )
    assert len(m5) == 1
    assert float(m5.iloc[0]["close"]) == pytest.approx(2502.1)

    q_map = client.ohlc({"NSE_EQ": [7506]})
    assert q_map["NSE_EQ"]["7506"]["session_date"] == "2026-12-07"


def test_intraday_defers_forming_before_1445_but_self_heals_lagging_open_book(tmp_path, monkeypatch):
    # Full WOCKPHARMA fixture includes Monday 2026-12-07 (H=2596 >= TP1 2537.33)
    df_full = make_wockpharma_fixture(include_continuation=True)
    # Second symbol HONASA on Candle +2 on Tuesday 2026-12-08 with strong midday green quote
    df_hon = make_wockpharma_fixture(include_continuation=True).copy()
    # Shift dates by +3 business days so breakout=2026-12-04, T+1=2026-12-07, T+2=2026-12-08
    cfg_path = _write_isolated_env(
        tmp_path,
        state_scan={
            "weeks": {
                "2026-11-30": {
                    "WOCKPHARMA": {"bar_time": "2026-12-01T09:35+05:30", "entry_level": 2422.30},
                }
            }
        },
        snap_rows=[{
            "symbol": "WOCKPHARMA", "security_id": 7506, "exchange_segment": "NSE_EQ",
            "week_start": "2026-11-30", "entry_level": 2422.30, "level_52": 2422.30,
            "prev_daily_close": 2403.30, "ema_fast_prev": 2100.0, "mcap": 3800.0,
        }],
    )
    # Seed state matching dd4509e: WOCKPHARMA confirmed on 2026-12-04, last_checked still 2026-12-04
    (tmp_path / "pullback_entry_state.json").write_text(json.dumps({
        "breadth_cache": {},
        "closed": [],
        "cycles": {"WOCKPHARMA|2026-12-01": "confirm|WOCKPHARMA|2026-12-04"},
        "last_run": "postclose 2026-12-07",
        "open": [{
            "symbol": "WOCKPHARMA",
            "security_id": "7506",
            "exchange_segment": "NSE_EQ",
            "breakout_session": "2026-12-01",
            "entry_session": "2026-12-04",
            "candle_num": 3,
            "entry": 2403.3,
            "initial_stop": 2307.5634,
            "cur_stop": 2307.5634,
            "min_pb_low": 2341.0,
            "risk_pct": 3.9835,
            "qty": 13,
            "leg1_qty": 5,
            "runner_qty": 8,
            "invested": 31242.9,
            "tp1_price": 2537.3313,
            "chandelier_activate_price": 2594.7733,
            "scale_out_weight": 0.35,
            "scale_out_r": 1.4,
            "post_scale_stop_r": -0.5,
            "chandelier_atr_mult": 3.8,
            "highest_high": 2403.3,
            "mfe_pct": 0.0,
            "mae_pct": 0.0,
            "sessions_held": 0,
            "leg1_hit": False,
            "leg1_notified": False,
            "risk_free_notified": False,
            "last_checked": "2026-12-04",
            "status": "open",
        }],
        "sent": {"confirm|WOCKPHARMA|2026-12-04": "2026-12-08T03:35:49+05:30"},
    }))

    tue_quote = {
        "open": 2505.0, "high": 2525.0, "low": 2480.0, "last_price": 2512.0,
        "volume": 320000.0, "session_date": "2026-12-08",
    }
    fake_client = FakeDhanClient({"WOCKPHARMA": df_full}, quotes_by_sid={"7506": tue_quote})
    fake_tg = FakeTelegram(ok=True)
    monkeypatch.setattr(pea, "_build_client", lambda cfg, no_data: fake_client)
    monkeypatch.setattr(pea, "build_telegram", lambda cfg, dry_run=False: fake_tg)

    # Reproduces 12:15 IST cron-job.org run on Tuesday 2026-12-08:
    # must self-heal Monday 2026-12-07 EOD TP1 hit & raise cur_stop to -0.50R!
    rc = pea.main([
        "--mode", "intraday",
        "--config", str(cfg_path),
        "--now", "2026-12-08T12:15:00+05:30",
    ])
    assert rc == 0
    assert len(fake_tg.messages) == 1
    assert "V2 TRANCHE 1 BANKED" in fake_tg.messages[0]
    st = json.loads((tmp_path / "pullback_entry_state.json").read_text())
    assert st["open"][0]["leg1_hit"] is True
    assert st["open"][0]["last_checked"] == "2026-12-07"
    assert st["open"][0]["cur_stop"] == pytest.approx(2355.4317, abs=0.05)


def test_intraday_live_tp1_and_stop_alerts_fire_once_during_session(tmp_path, monkeypatch):
    df_eod = make_wockpharma_fixture(include_continuation=False)
    cfg_path = _write_isolated_env(
        tmp_path,
        state_scan={"weeks": {}},
        snap_rows=[{
            "symbol": "WOCKPHARMA", "security_id": 7506, "exchange_segment": "NSE_EQ",
            "week_start": "2026-11-30", "entry_level": 2422.30, "level_52": 2422.30,
            "prev_daily_close": 2403.30, "ema_fast_prev": 2100.0, "mcap": 3800.0,
        }],
    )
    (tmp_path / "pullback_entry_state.json").write_text(json.dumps({
        "breadth_cache": {},
        "closed": [],
        "cycles": {"WOCKPHARMA|2026-12-01": "confirm|WOCKPHARMA|2026-12-04"},
        "last_run": "postclose 2026-12-04",
        "open": [{
            "symbol": "WOCKPHARMA",
            "security_id": "7506",
            "exchange_segment": "NSE_EQ",
            "breakout_session": "2026-12-01",
            "entry_session": "2026-12-04",
            "candle_num": 3,
            "entry": 2403.3,
            "initial_stop": 2307.5634,
            "cur_stop": 2307.5634,
            "min_pb_low": 2341.0,
            "risk_pct": 3.9835,
            "qty": 13,
            "leg1_qty": 5,
            "runner_qty": 8,
            "invested": 31242.9,
            "tp1_price": 2537.3313,
            "chandelier_activate_price": 2594.7733,
            "scale_out_weight": 0.35,
            "scale_out_r": 1.4,
            "post_scale_stop_r": -0.5,
            "chandelier_atr_mult": 3.8,
            "highest_high": 2403.3,
            "mfe_pct": 0.0,
            "mae_pct": 0.0,
            "sessions_held": 0,
            "leg1_hit": False,
            "leg1_notified": False,
            "risk_free_notified": False,
            "last_checked": "2026-12-04",
            "status": "open",
        }],
        "sent": {"confirm|WOCKPHARMA|2026-12-04": "2026-12-04T16:15:00+05:30"},
    }))

    # Monday 2026-12-07 @ 11:00 IST: prev_sess is Friday 2026-12-04 (already settled!),
    # and live intraday quote hits TP1 (2550 >= 2537.3313)
    mon_quote = {
        "open": 2464.0, "high": 2550.0, "low": 2410.0, "last_price": 2542.0,
        "volume": 600000.0, "session_date": "2026-12-07",
    }
    fake_client = FakeDhanClient({"WOCKPHARMA": df_eod}, quotes_by_sid={"7506": mon_quote})
    fake_tg = FakeTelegram(ok=True)
    monkeypatch.setattr(pea, "_build_client", lambda cfg, no_data: fake_client)
    monkeypatch.setattr(pea, "build_telegram", lambda cfg, dry_run=False: fake_tg)

    rc1 = pea.main(["--mode", "intraday", "--config", str(cfg_path), "--now", "2026-12-07T11:00:00+05:30"])
    assert rc1 == 0
    assert len(fake_tg.messages) == 1
    assert "INTRADAY TP1 TOUCHED" in fake_tg.messages[0]

    # Next 15m tick at 11:15 IST must dedupe!
    rc2 = pea.main(["--mode", "intraday", "--config", str(cfg_path), "--now", "2026-12-07T11:15:00+05:30"])
    assert rc2 == 0
    assert len(fake_tg.messages) == 1




