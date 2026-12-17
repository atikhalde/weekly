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


def test_v2_buffered_preset_is_selectable_in_live_alert_without_changing_default(tmp_path):
    cfg_path = _write_isolated_env(tmp_path, state_scan={}, snap_rows=[], preset="v2_buffered")
    cfg = load_config(cfg_path)
    settings = pea.alert_settings(cfg)
    buffered = pb.PullbackParams.from_preset(settings.preset)
    default = pb.PullbackParams.from_preset("v2")

    assert settings.preset == "v2_buffered"
    assert buffered.breakout_low_buffer_atr == 0.15
    assert buffered.max_undercut_level_pct == default.max_undercut_level_pct == 4.0
    assert buffered.hold_breakout_low is default.hold_breakout_low is True
    assert default.breakout_low_buffer_atr == 0.0
    assert load_config(ROOT / "config.yaml").pullback_entry.preset == "v2"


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


def _make_stage1_snap_row(
    symbol: str,
    security_id: int,
    week_start: str = "2026-12-07",
    entry_level: float = 1000.0,
    level_52: float = 1000.0,
    mcap: float = 5000.0,
) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "security_id": str(security_id),
        "exchange_segment": "NSE_EQ",
        "week_start": week_start,
        "entry_level": str(entry_level),
        "level_52": str(level_52),
        "hi_short2": str(entry_level),
        "close_1": str(entry_level * 0.99),
        "ema_fast_prev": str(entry_level * 0.90),
        "ema_fast_len": "20",
        "ema_slow_prev": str(entry_level * 0.82),
        "ema_slow_len": "50",
        "ema_slow_2": str(entry_level * 0.80),
        "rsi_len": "14",
        "rsi_avg_gain": "22.0",
        "rsi_avg_loss": "8.0",
        "rsi_prev_close": str(entry_level * 0.99),
        "rsi_1": "68.0",
        "macd_fast": "12",
        "macd_slow": "26",
        "macd_signal": "9",
        "macd_ema_fast": str(entry_level * 0.92),
        "macd_ema_slow": str(entry_level * 0.86),
        "macd_sig": "25.0",
        "vol_sma_len": "10",
        "vol_sma_sum_prev": "1000000.0",
        "g_ema_fast": str(entry_level * 0.90),
        "g_ema_slow": str(entry_level * 0.82),
        "g_ema_slow_2": str(entry_level * 0.80),
        "g_rsi": "68.0",
        "g_rsi_1": "64.0",
        "g_hist": "12.0",
        "prev_daily_close": str(entry_level * 0.99),
        "prev_daily_open": str(entry_level * 0.97),
        "mcap": str(mcap),
        "logic_version": "3",
    }


def test_silent_stage1_discovery_records_breakouts_without_telegram_or_state_json_writes(tmp_path, monkeypatch):
    from dhan import IST

    state_scan_initial = {
        "weeks": {
            "2026-12-07": {
                "MONALREADY": {"bar_time": "2026-12-07T09:45+05:30", "price": 1015.0},
            }
        },
        "breakout_alerts": {
            "MONALREADY": {"bar_time": "2026-12-07T09:45+05:30", "price": 1015.0, "entry_level": 1000.0},
            "LOCKED26W": {"bar_time": "2026-10-15T10:00+05:30", "price": 1020.0, "entry_level": 1000.0},
        },
        "updated_at": "2026-12-07T09:30:53",
    }
    snap_rows = [
        _make_stage1_snap_row("FRESHBRK", 9001, entry_level=1000.0, level_52=1000.0, mcap=6500.0),
        _make_stage1_snap_row("MONALREADY", 9002, entry_level=1000.0, level_52=1000.0, mcap=8000.0),
        _make_stage1_snap_row("LOCKED26W", 9003, entry_level=1000.0, level_52=1000.0, mcap=7000.0),
        _make_stage1_snap_row("SMALLCAP", 9004, entry_level=1000.0, level_52=1000.0, mcap=450.0),
    ]
    cfg_path = _write_isolated_env(tmp_path, state_scan=state_scan_initial, snap_rows=snap_rows)
    pd.DataFrame([
        {"symbol": "FRESHBRK", "mcap_cr": 6500.0},
        {"symbol": "MONALREADY", "mcap_cr": 8000.0},
        {"symbol": "LOCKED26W", "mcap_cr": 7000.0},
        {"symbol": "SMALLCAP", "mcap_cr": 450.0},
    ]).to_csv(tmp_path / "mcap.csv", index=False)

    state_before_bytes = (tmp_path / "state.json").read_text()

    # FRESHBRK crosses above 1000.0 at 10:15 IST on 2026-12-08 (1012.0), then pulls back
    # to 996.0 by 15:30 IST -> day high (1015.0) > 1000.0 still catches it cleanly!
    bars_5m_by_sym = {
        "FRESHBRK": pd.DataFrame([
            {"datetime": datetime(2026, 12, 7, 9, 15, tzinfo=IST), "open": 988.0, "high": 994.0, "low": 985.0, "close": 992.0, "volume": 60000.0},
            {"datetime": datetime(2026, 12, 8, 9, 15, tzinfo=IST), "open": 993.0, "high": 998.0, "low": 991.0, "close": 997.0, "volume": 70000.0},
            {"datetime": datetime(2026, 12, 8, 10, 15, tzinfo=IST), "open": 998.0, "high": 1015.0, "low": 997.0, "close": 1012.0, "volume": 250000.0},
            {"datetime": datetime(2026, 12, 8, 15, 25, tzinfo=IST), "open": 1001.0, "high": 1002.0, "low": 995.0, "close": 996.0, "volume": 45000.0},
        ]),
        "LOCKED26W": pd.DataFrame([
            {"datetime": datetime(2026, 12, 8, 9, 15, tzinfo=IST), "open": 995.0, "high": 999.0, "low": 994.0, "close": 998.0, "volume": 50000.0},
            {"datetime": datetime(2026, 12, 8, 10, 15, tzinfo=IST), "open": 998.0, "high": 1020.0, "low": 998.0, "close": 1016.0, "volume": 200000.0},
        ]),
    }

    class Stage1FakeClient(FakeDhanClient):
        def __init__(self):
            super().__init__(
                daily_by_sym={},
                quotes_by_sid={
                    "9001": {"open": 993.0, "high": 1015.0, "low": 991.0, "last_price": 996.0, "volume": 365000.0, "session_date": "2026-12-08"},
                    "9003": {"open": 995.0, "high": 1020.0, "low": 994.0, "last_price": 1016.0, "volume": 250000.0, "session_date": "2026-12-08"},
                    "9004": {"open": 995.0, "high": 1030.0, "low": 995.0, "last_price": 1025.0, "volume": 100000.0, "session_date": "2026-12-08"},
                },
            )
            self.ohlc_sids_requested: list[int] = []

        def ohlc(self, securities):
            for sids in securities.values():
                self.ohlc_sids_requested.extend(sids)
            return super().ohlc(securities)

        def intraday_candles(self, security_id, exchange_segment, from_dt, to_dt, interval=5, symbol=None):
            return bars_5m_by_sym.get(str(symbol or "").upper(), pd.DataFrame())

    fake_client = Stage1FakeClient()
    fake_tg = FakeTelegram(ok=True)
    monkeypatch.setattr(pea, "_build_client", lambda cfg, no_data: fake_client)
    monkeypatch.setattr(pea, "build_telegram", lambda cfg, dry_run=False: fake_tg)

    rc = pea.main([
        "--mode", "postclose",
        "--config", str(cfg_path),
        "--today", "2026-12-08",
        "--now", "2026-12-08T16:15:00+05:30",
    ])
    assert rc == 0

    # 1. ZERO raw breakout Telegram messages sent!
    assert fake_tg.messages == []
    # 2. state.json is untouched (100% read-only)
    assert (tmp_path / "state.json").read_text() == state_before_bytes
    # 3. SMALLCAP (450 Cr < 950 Cr) and MONALREADY (already alerted) were dropped BEFORE ohlc!
    assert 9004 not in fake_client.ohlc_sids_requested
    assert 9002 not in fake_client.ohlc_sids_requested

    # 4. FRESHBRK recorded in pullback_entry_state.json; LOCKED26W suppressed by 26w lock
    own = json.loads((tmp_path / "pullback_entry_state.json").read_text())
    assert "FRESHBRK|2026-12-08" in own["stage1_breakouts"]
    assert "LOCKED26W|2026-12-08" not in own["stage1_breakouts"]
    assert own["stage1_scan"]["completed_session"] == "2026-12-08"

    snap_lookup, _ = pea._load_snapshot_lookup(tmp_path / "weekly_snapshot.csv", tmp_path / "mcap.csv")
    cycles = pea.discover_cycles(
        tmp_path / "state.json", snap_lookup, tmp_path / "ob_precision_state.json",
        as_of=date(2026, 12, 8), max_cycle_age_days=14, own_state=own,
    )
    syms = {(c["symbol"], c["breakout_session"]) for c in cycles}
    assert ("FRESHBRK", "2026-12-08") in syms
    assert ("MONALREADY", "2026-12-07") in syms


def test_intraday_self_heals_missing_prior_session_stage1_when_scan_yml_disabled(tmp_path, monkeypatch):
    from dhan import IST

    snap_rows = [
        _make_stage1_snap_row("TUEBRK", 9101, entry_level=500.0, level_52=500.0, mcap=4200.0),
    ]
    cfg_path = _write_isolated_env(tmp_path, state_scan={"weeks": {}}, snap_rows=snap_rows)
    pd.DataFrame([{"symbol": "TUEBRK", "mcap_cr": 4200.0}]).to_csv(tmp_path / "mcap.csv", index=False)

    bars_5m = pd.DataFrame([
        {"datetime": datetime(2026, 12, 8, 9, 15, tzinfo=IST), "open": 495.0, "high": 498.0, "low": 494.0, "close": 497.0, "volume": 50000.0},
        {"datetime": datetime(2026, 12, 8, 11, 0, tzinfo=IST), "open": 498.0, "high": 508.0, "low": 497.5, "close": 506.0, "volume": 180000.0},
    ])

    class CatchupStage1Client(FakeDhanClient):
        def __init__(self):
            super().__init__(
                daily_by_sym={},
                quotes_by_sid={
                    "9101": {"open": 504.0, "high": 507.0, "low": 501.0, "last_price": 503.0, "volume": 90000.0, "session_date": "2026-12-09"},
                },
            )
            self.intraday_calls = 0

        def intraday_candles(self, security_id, exchange_segment, from_dt, to_dt, interval=5, symbol=None):
            self.intraday_calls += 1
            return bars_5m[bars_5m["datetime"] <= to_dt].reset_index(drop=True)

    fake_client = CatchupStage1Client()
    fake_tg = FakeTelegram(ok=True)
    monkeypatch.setattr(pea, "_build_client", lambda cfg, no_data: fake_client)
    monkeypatch.setattr(pea, "build_telegram", lambda cfg, dry_run=False: fake_tg)

    # Wednesday 2026-12-09 @ 09:30 IST: Tuesday 2026-12-08 Stage-1 wasn't scanned yet -> auto-catches up!
    rc1 = pea.main(["--mode", "intraday", "--config", str(cfg_path), "--now", "2026-12-09T09:30:00+05:30"])
    assert rc1 == 0
    assert fake_tg.messages == []
    own = json.loads((tmp_path / "pullback_entry_state.json").read_text())
    assert "TUEBRK|2026-12-08" in own["stage1_breakouts"]
    assert own["stage1_scan"]["completed_session"] == "2026-12-08"
    assert fake_client.intraday_calls == 1

    # Next 15m tick at 09:45 IST sees completed_session == 2026-12-08 and does 0 redundant Stage-1 scans
    rc2 = pea.main(["--mode", "intraday", "--config", str(cfg_path), "--now", "2026-12-09T09:45:00+05:30"])
    assert rc2 == 0
    assert fake_client.intraday_calls == 1


def test_btst_reads_silent_stage1_breakouts_when_scan_yml_disabled():
    btst_src = (ROOT / "btst.py").read_text()
    assert 'cfg.paths.get("pullback_state")' in btst_src
    assert '"stage1_breakouts"' in btst_src


def test_stage1_silent_discovery_exact_parity_and_spike_pullback_vs_scan_py(tmp_path):
    """
    Head-to-head equivalence check between `scan.py` (5-minute Intraday Scan)
    and `pullback_entry_alert.discover_stage1_breakouts` across 6 edge cases:
      1. MORNING_BRK  : standard morning cross (10:05 IST) -> exact match
      2. BELL_BRK     : late closing-bell cross (15:25 IST) -> exact match
      3. DEFER_BRK    : crosses Monday with failed gate (below week_open -> c01=False),
                        then triggers deferred on Wednesday when c01 turns True -> exact match
      4. SPIKE_FADE   : crosses at 10:20 IST (506 > 500) then fades to 488 by 15:30 IST ->
                        caught by continuous 5m scan AND caught by EOD silent Stage-1
                        (even though a single 15:30 ltp-only prefilter would miss 488 <= 500!)
      5. REARMED_GAP  : prior 26W lock expired before Monday; Friday closed at 510 (> 500)
                        and Monday opened at 512 -> NOT a fresh cross -> suppressed in both
      6. REARMED_FRESH: prior 26W lock expired before Monday; Friday closed at 495 (< 500)
                        and Monday crossed to 507 -> fresh cross -> caught in both
    """
    import scan as scan_mod
    from config import load_config
    from dhan import IST
    from state import AlertState

    snap_rows = [
        _make_stage1_snap_row("MORNING_BRK", 8001, entry_level=500.0, level_52=500.0, mcap=5000.0),
        _make_stage1_snap_row("BELL_BRK", 8002, entry_level=500.0, level_52=500.0, mcap=5000.0),
        _make_stage1_snap_row("DEFER_BRK", 8003, entry_level=500.0, level_52=500.0, mcap=5000.0),
        _make_stage1_snap_row("SPIKE_FADE", 8004, entry_level=500.0, level_52=500.0, mcap=5000.0),
        _make_stage1_snap_row("REARMED_GAP", 8005, entry_level=500.0, level_52=500.0, mcap=5000.0),
        _make_stage1_snap_row("REARMED_FRESH", 8006, entry_level=500.0, level_52=500.0, mcap=5000.0),
    ]
    prior_locks = {
        # Expired ~27 weeks before 2026-12-07 -> eligible_after < week_monday -> seed_previous_close=True
        "REARMED_GAP": {"bar_time": "2026-05-15T11:00+05:30", "price": 460.0, "entry_level": 450.0},
        "REARMED_FRESH": {"bar_time": "2026-05-15T11:00+05:30", "price": 460.0, "entry_level": 450.0},
    }
    cfg_path = _write_isolated_env(
        tmp_path,
        state_scan={"weeks": {}, "breakout_alerts": prior_locks},
        snap_rows=snap_rows,
    )
    pd.DataFrame([{"symbol": r["symbol"], "mcap_cr": 5000.0} for r in snap_rows]).to_csv(
        tmp_path / "mcap.csv", index=False
    )

    bars_by_sid = {
        # 1. Standard morning cross on Wed 2026-12-09 10:05 IST
        "8001": pd.DataFrame([
            {"datetime": datetime(2026, 12, 7, 9, 15, tzinfo=IST), "open": 490.0, "high": 495.0, "low": 489.0, "close": 494.0, "volume": 60000.0},
            {"datetime": datetime(2026, 12, 9, 10, 5, tzinfo=IST), "open": 498.0, "high": 509.0, "low": 497.0, "close": 507.5, "volume": 200000.0},
        ]),
        # 2. Late closing-bell cross on Wed 2026-12-09 15:25 IST
        "8002": pd.DataFrame([
            {"datetime": datetime(2026, 12, 7, 9, 15, tzinfo=IST), "open": 492.0, "high": 496.0, "low": 491.0, "close": 495.0, "volume": 60000.0},
            {"datetime": datetime(2026, 12, 9, 15, 25, tzinfo=IST), "open": 499.0, "high": 505.0, "low": 498.5, "close": 504.25, "volume": 220000.0},
        ]),
        # 3. Deferred breakout: week_open=508 (gapped up then dipped to 496, crossed 500 at 503 < week_open 508 -> c01 False on Mon;
        #    on Wed rallies to 512 > week_open 508 while still > 500 -> trig_defer fires!)
        "8003": pd.DataFrame([
            {"datetime": datetime(2026, 12, 7, 9, 15, tzinfo=IST), "open": 508.0, "high": 508.5, "low": 494.0, "close": 496.0, "volume": 80000.0},
            {"datetime": datetime(2026, 12, 7, 11, 0, tzinfo=IST), "open": 496.0, "high": 504.0, "low": 495.5, "close": 503.0, "volume": 90000.0},
            {"datetime": datetime(2026, 12, 9, 11, 15, tzinfo=IST), "open": 504.0, "high": 514.0, "low": 503.5, "close": 512.0, "volume": 210000.0},
        ]),
        # 4. Intraday spike at 10:20 IST (506 > 500) followed by pullback to 488 by 15:25 IST
        "8004": pd.DataFrame([
            {"datetime": datetime(2026, 12, 9, 9, 15, tzinfo=IST), "open": 495.0, "high": 498.0, "low": 494.0, "close": 497.0, "volume": 50000.0},
            {"datetime": datetime(2026, 12, 9, 10, 20, tzinfo=IST), "open": 498.0, "high": 509.0, "low": 497.5, "close": 506.0, "volume": 190000.0},
            {"datetime": datetime(2026, 12, 9, 15, 25, tzinfo=IST), "open": 494.0, "high": 495.0, "low": 487.0, "close": 488.0, "volume": 70000.0},
        ]),
        # 5. Re-armed symbol already above 500 on prior Friday (510) -> Monday 512 is NOT a fresh cross
        "8005": pd.DataFrame([
            {"datetime": datetime(2026, 12, 4, 15, 25, tzinfo=IST), "open": 508.0, "high": 512.0, "low": 507.0, "close": 510.0, "volume": 90000.0},
            {"datetime": datetime(2026, 12, 7, 9, 15, tzinfo=IST), "open": 511.0, "high": 515.0, "low": 510.0, "close": 512.0, "volume": 150000.0},
        ]),
        # 6. Re-armed symbol below 500 on prior Friday (495) -> Monday 507 IS a fresh cross
        "8006": pd.DataFrame([
            {"datetime": datetime(2026, 12, 4, 15, 25, tzinfo=IST), "open": 493.0, "high": 496.0, "low": 492.0, "close": 495.0, "volume": 90000.0},
            {"datetime": datetime(2026, 12, 7, 9, 15, tzinfo=IST), "open": 496.0, "high": 509.0, "low": 495.5, "close": 507.0, "volume": 180000.0},
        ]),
    }

    # Quotes at Wed 2026-12-09 EOD (note SPIKE_FADE has last_price=488 <= 500, but high=509 > 500!)
    eod_quotes = {
        "8001": {"open": 498.0, "high": 509.0, "low": 497.0, "last_price": 507.5, "volume": 200000.0, "session_date": "2026-12-09"},
        "8002": {"open": 499.0, "high": 505.0, "low": 498.5, "last_price": 504.25, "volume": 220000.0, "session_date": "2026-12-09"},
        "8003": {"open": 504.0, "high": 514.0, "low": 503.5, "last_price": 512.0, "volume": 210000.0, "session_date": "2026-12-09"},
        "8004": {"open": 495.0, "high": 509.0, "low": 487.0, "last_price": 488.0, "volume": 310000.0, "session_date": "2026-12-09"},
        "8005": {"open": 511.0, "high": 515.0, "low": 510.0, "last_price": 512.0, "volume": 150000.0, "session_date": "2026-12-09"},
        "8006": {"open": 505.0, "high": 509.0, "low": 504.0, "last_price": 507.0, "volume": 180000.0, "session_date": "2026-12-09"},
    }

    class ParityClient(FakeDhanClient):
        def __init__(self):
            super().__init__(daily_by_sym={}, quotes_by_sid=eod_quotes)
            self.sim_to_dt = None

        def intraday_candles(self, security_id, exchange_segment, from_dt, to_dt, interval=5, symbol=None):
            df = bars_by_sid.get(str(security_id), pd.DataFrame())
            if df.empty:
                return df
            eff_to = self.sim_to_dt if self.sim_to_dt is not None else to_dt
            return df[(df["datetime"] >= from_dt) & (df["datetime"] <= eff_to)].reset_index(drop=True)

    cfg = load_config(str(cfg_path))
    client = ParityClient()

    # A) Reference: run scan.py's exact scan_symbol across every tick of the week
    ref_state = AlertState(tmp_path / "ref_scan_state.json")
    ref_state._data["breakout_alerts"] = json.loads(json.dumps(prior_locks))
    week_dt = pd.Timestamp("2026-12-07")
    scan_snaps = scan_mod.load_snapshots(cfg, "2026-12-07")
    ref_found = {}
    for tick in [
        datetime(2026, 12, 7, 9, 20, tzinfo=IST),
        datetime(2026, 12, 7, 11, 5, tzinfo=IST),
        datetime(2026, 12, 9, 10, 10, tzinfo=IST),
        datetime(2026, 12, 9, 10, 25, tzinfo=IST),
        datetime(2026, 12, 9, 11, 20, tzinfo=IST),
        datetime(2026, 12, 9, 15, 30, tzinfo=IST),
    ]:
        client.sim_to_dt = tick
        for s in scan_snaps:
            if ref_state.already_alerted("2026-12-07", s.symbol):
                continue
            elig = ref_state.breakout_lock_until(s.symbol, weeks=26)
            _, res = scan_mod.scan_symbol(client, s, cfg, week_dt, eligible_after=elig)
            if res and res.signals:
                sig = res.signals[0]
                if not ref_state.breakout_cooldown_active(sig.symbol, sig.bar_time, 26):
                    ref_state.mark("2026-12-07", sig.symbol, sig.bar_time, sig.price)
                    ref_state.mark_breakout_alert(sig.symbol, sig.bar_time, sig.price, sig.entry_level)
                    ref_found[sig.symbol] = (sig.bar_time.isoformat(timespec="minutes"), round(sig.price, 4))
    client.sim_to_dt = None

    # B) Silent Stage-1 discovery in pullback_entry_alert.py (single EOD pass on Wed 2026-12-09)
    own = {}
    added = pea.discover_stage1_breakouts(
        cfg, client, own,
        through_date=date(2026, 12, 9),
        now_ist=datetime(2026, 12, 9, 15, 45, tzinfo=IST),
        session_complete=True,
    )
    silent_found = {r["symbol"]: (r["bar_time"], r["price"]) for r in added}

    expected = {
        "REARMED_FRESH": ("2026-12-07T09:15+05:30", 507.0),
        "MORNING_BRK": ("2026-12-09T10:05+05:30", 507.5),
        "SPIKE_FADE": ("2026-12-09T10:20+05:30", 506.0),
        "DEFER_BRK": ("2026-12-09T11:15+05:30", 512.0),
        "BELL_BRK": ("2026-12-09T15:25+05:30", 504.25),
    }
    assert ref_found == expected
    assert silent_found == expected
    assert "REARMED_GAP" not in silent_found


def test_stage1_next_morning_gap_down_catchup_and_transient_error_retry(tmp_path):
    """
    Verifies two critical anti-miss safeguards:
      1. If Wednesday's EOD run is missed and Thursday 09:30 IST catches up Wednesday
         while the stock gapped down -8% below entry_level on Thursday morning,
         `_prefilter_stage1` widens headroom (0.85) because `through_date < now_ist.date()`
         and still catches Wednesday's breakout!
      2. If a live-quoted candidate hits a transient 5m fetch error on the first postclose
         attempt, `completed_session` is NOT stamped so the next postclose tick retries
         automatically and captures the breakout!
    """
    from config import load_config
    from dhan import IST

    snap_rows = [
        _make_stage1_snap_row("WED_GAPDOWN", 8101, entry_level=1000.0, level_52=1000.0, mcap=6000.0),
    ]
    cfg_path = _write_isolated_env(tmp_path, state_scan={"weeks": {}}, snap_rows=snap_rows)
    pd.DataFrame([{"symbol": "WED_GAPDOWN", "mcap_cr": 6000.0}]).to_csv(tmp_path / "mcap.csv", index=False)

    wed_bars = pd.DataFrame([
        {"datetime": datetime(2026, 12, 9, 9, 15, tzinfo=IST), "open": 990.0, "high": 996.0, "low": 988.0, "close": 994.0, "volume": 50000.0},
        {"datetime": datetime(2026, 12, 9, 14, 10, tzinfo=IST), "open": 995.0, "high": 1018.0, "low": 994.0, "close": 1012.0, "volume": 180000.0},
    ])

    class FlakyThenOkClient(FakeDhanClient):
        def __init__(self, quotes):
            super().__init__(daily_by_sym={}, quotes_by_sid=quotes)
            self.fail_next = True

        def intraday_candles(self, security_id, exchange_segment, from_dt, to_dt, interval=5, symbol=None):
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("simulated transient Yahoo 429")
            return wed_bars[(wed_bars["datetime"] >= from_dt) & (wed_bars["datetime"] <= to_dt)].reset_index(drop=True)

    cfg = load_config(str(cfg_path))

    # Case A: Transient error on Wed 15:31 IST -> holds completed_session -> retries at 15:45 IST and catches it!
    wed_client = FlakyThenOkClient({
        "8101": {"open": 990.0, "high": 1018.0, "low": 988.0, "last_price": 1008.0, "volume": 230000.0, "session_date": "2026-12-09"},
    })
    own_a = {}
    added_1 = pea.discover_stage1_breakouts(
        cfg, wed_client, own_a,
        through_date=date(2026, 12, 9),
        now_ist=datetime(2026, 12, 9, 15, 31, tzinfo=IST),
        session_complete=True,
    )
    assert added_1 == []
    assert own_a["stage1_scan"].get("completed_session") != "2026-12-09"
    assert own_a["stage1_scan"].get("pending_retry_errors") == 1

    added_2 = pea.discover_stage1_breakouts(
        cfg, wed_client, own_a,
        through_date=date(2026, 12, 9),
        now_ist=datetime(2026, 12, 9, 15, 45, tzinfo=IST),
        session_complete=True,
    )
    assert len(added_2) == 1
    assert added_2[0]["symbol"] == "WED_GAPDOWN"
    assert own_a["stage1_scan"]["completed_session"] == "2026-12-09"
    assert "pending_retry_errors" not in own_a["stage1_scan"]

    # Case B: Tuesday was completed ("2026-12-08"), Wednesday was skipped, and Thursday morning
    # 09:30 IST catches up Wednesday while Thursday morning quote gapped down to 920 (-8% vs 1000)!
    thu_client = FlakyThenOkClient({
        "8101": {"open": 925.0, "high": 928.0, "low": 915.0, "last_price": 920.0, "volume": 40000.0, "session_date": "2026-12-10"},
    })
    thu_client.fail_next = False
    own_b = {"stage1_scan": {"week": "2026-12-07", "completed_session": "2026-12-08"}}
    added_b = pea.discover_stage1_breakouts(
        cfg, thu_client, own_b,
        through_date=date(2026, 12, 9),
        now_ist=datetime(2026, 12, 10, 9, 30, tzinfo=IST),
        session_complete=True,
    )
    assert len(added_b) == 1
    assert added_b[0]["symbol"] == "WED_GAPDOWN"
    assert added_b[0]["breakout_session"] == "2026-12-09"


def test_stage1_self_contained_security_id_poll_interval_and_stale_snapshot_flag(tmp_path, monkeypatch, capsys):
    from config import load_config
    from dhan import IST

    # 1. Self-contained security_id survives weekly_snapshot.csv rotation
    cfg_path = _write_isolated_env(tmp_path, state_scan={"weeks": {}}, snap_rows=[])
    own_rot = {
        "stage1_breakouts": {
            "FRIBRK|2026-12-04": {
                "symbol": "FRIBRK",
                "security_id": "778899",
                "exchange_segment": "NSE_EQ",
                "week": "2026-11-30",
                "breakout_session": "2026-12-04",
                "bar_time": "2026-12-04T14:35+05:30",
                "price": 615.0,
                "entry_level": 600.0,
                "level_52": 600.0,
            }
        }
    }
    cycles = pea.discover_cycles(
        tmp_path / "state.json", {}, tmp_path / "ob_precision_state.json",
        as_of=date(2026, 12, 9), max_cycle_age_days=14, own_state=own_rot,
    )
    assert len(cycles) == 1
    assert cycles[0]["symbol"] == "FRIBRK"
    assert cycles[0]["security_id"] == "778899"
    assert cycles[0]["recorded_level_26w"] == 600.0

    # 2. Stale snapshot records stale_snapshot_week and digest surfaces it loudly
    cfg = load_config(str(cfg_path))
    dummy_client = FakeDhanClient(daily_by_sym={}, quotes_by_sid={})
    dummy_client.intraday_candles = lambda *a, **k: pd.DataFrame()
    own_stale = {}
    pea.discover_stage1_breakouts(
        cfg, dummy_client, own_stale,
        through_date=date(2026, 12, 9),
        now_ist=datetime(2026, 12, 9, 15, 45, tzinfo=IST),
        session_complete=True,
    )
    assert own_stale["stage1_scan"]["stale_snapshot_week"] == "2026-12-07"
    (tmp_path / "pullback_entry_state.json").write_text(json.dumps(own_stale))
    assert pea.main(["--mode", "digest", "--config", str(cfg_path), "--dry-run"]) == 0
    out_txt = capsys.readouterr().out
    assert "STALE_SNAPSHOT(2026-12-07)" in out_txt

    # 3. Valid snapshot clears stale_snapshot_week and honors stage1_poll_minutes
    pd.DataFrame([_make_stage1_snap_row("POLLSYM", 8202, entry_level=500.0, level_52=500.0, mcap=5000.0)]).to_csv(
        tmp_path / "weekly_snapshot.csv", index=False
    )
    pd.DataFrame([{"symbol": "POLLSYM", "mcap_cr": 5000.0}]).to_csv(tmp_path / "mcap.csv", index=False)
    import yaml
    cfg_data = yaml.safe_load(cfg_path.read_text())
    cfg_data.setdefault("pullback_entry", {})["forming_after_ist"] = "14:00"
    cfg_data["pullback_entry"]["stage1_poll_minutes"] = 45
    cfg_path.write_text(yaml.safe_dump(cfg_data))

    poll_calls = {"n": 0}

    class PollClient(FakeDhanClient):
        def __init__(self):
            super().__init__(
                daily_by_sym={},
                quotes_by_sid={"8202": {"open": 495.0, "high": 506.0, "low": 494.0, "last_price": 505.0, "volume": 100000.0, "session_date": "2026-12-09"}},
            )

        def intraday_candles(self, security_id, exchange_segment, from_dt, to_dt, interval=5, symbol=None):
            poll_calls["n"] += 1
            return pd.DataFrame([
                {"datetime": datetime(2026, 12, 9, 9, 15, tzinfo=IST), "open": 495.0, "high": 498.0, "low": 494.0, "close": 497.0, "volume": 50000.0},
            ])

    pclient = PollClient()
    monkeypatch.setattr(pea, "_build_client", lambda c, nd: pclient)
    monkeypatch.setattr(pea, "build_telegram", lambda c, dry_run=False: FakeTelegram(ok=True))
    (tmp_path / "pullback_entry_state.json").write_text(json.dumps({
        "stage1_scan": {"week": "2026-12-07", "completed_session": "2026-12-08", "stale_snapshot_week": "2026-12-07"}
    }))

    # 14:05 IST -> first intraday poll runs and clears stale_snapshot_week
    assert pea.main(["--mode", "intraday", "--config", str(cfg_path), "--now", "2026-12-09T14:05:00+05:30"]) == 0
    assert poll_calls["n"] == 1
    st_after = json.loads((tmp_path / "pullback_entry_state.json").read_text())
    assert "stale_snapshot_week" not in st_after["stage1_scan"]

    # 14:25 IST (+20m < 45m) -> skipped
    assert pea.main(["--mode", "intraday", "--config", str(cfg_path), "--now", "2026-12-09T14:25:00+05:30"]) == 0
    assert poll_calls["n"] == 1

    # 14:55 IST (+50m >= 45m) -> stage1_poll_minutes triggers second poll!
    assert pea.main(["--mode", "intraday", "--config", str(cfg_path), "--now", "2026-12-09T14:55:00+05:30"]) == 0
    assert poll_calls["n"] == 2








