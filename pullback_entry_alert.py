#!/usr/bin/env python3
"""
Post-26W Breakout · 2-3 Candle Pullback Turn Entry & Runner Alert (V2 Precision).

Live Stage-2 execution companion to `pullback_backtest.py --preset v2`.
An optional `v2_buffered` preset adds a 0.15×ATR14 tolerance below the
breakout-bar low while leaving every other V2 rule unchanged. The config default
remains `v2`. Watches fresh Stage-1 26W breakouts recorded by `scan.py` (`state.json`) and
fires real-time actionable alerts when a stock prints a qualifying 2nd- or
3rd-candle buyer-rejection turn setup — with ZERO bar hindsight — then tracks
every open trade through Tranche-1 (+1.40R), -0.50R runner protection,
Chandelier 3.8x ATR trailing stops, and small-loss invalidations.

V2 PRECISION RULE (`PullbackParams.from_preset("v2")`)
------------------------------------------------------
  1. Stage-1 Anchor : Fresh 26W momentum breakout from `state.json`
  2. Timing         : Strictly Candle +2 or Candle +3 off the breakout bar
  3. 4-Pillar Gate  :
       - True 52W High alignment (`level_26w >= 0.985 * level_52w` or `brk_close > level_52w`)
       - Causal NSE Market Breadth (`% Pure-Equity Universe > Daily EMA50 >= 42%`)
       - Goldilocks ATR% volatility (`ATR14 / Entry` in `[2.3%, 5.5%]`)
       - Dry pullback (`depth <= 1.8x ATR14`, `undercut >= -4%`, `PB_Vol <= 0.85x Brk_Vol`)
         followed by a green Turn Candle (`Close > Open`, `CLV >= 0.60`,
         `Turn_Vol >= 0.85x mean(PB_Vol)`)
  4. Small-Loss SL  : `TightStruct = max(Entry - 1.75*ATR14, PB_Low - 0.35*ATR14)`
                      (floored at `0.90*ATR14`, `max_risk_pct <= 6.5%`), plus
                      early `Close < PB_Low` exit (pre `+1.25R`) & `12d` stall exit
  5. Big-Winner Exit:
       - Tranche 1 (`35%` qty): Scale out at `+1.40R`, move `65%` runner SL to `-0.50R`
       - Tranche 2 (`65%` qty): Uncapped `Chandelier High - 3.8*ATR14` after `+2.0R` (`120d` cap)

  Audited Backtest (2021-2026, 3,798 NSE symbols, 0.22% cost, n=93 closed):
      60.2% win · +5.63% net/trade · +1.24R · PF 4.06 · avg loss -4.66% ·
      worst loss -6.67% · >=+25% big winners: 14.0% · 5-slot MaxDD -7.0%

OPERATING MODES
---------------
  --mode intraday   ~15:16 IST (before the 15:30 IST close): 1 bulk quote call
                    for active recent breakouts; sends `⚡ V2 PULLBACK TURN FORMING`
                    while today's turn candle close is still fillable in real time.
  --mode postclose  ~16:15 IST (after close): confirms EOD entries into
                    `pullback_entry_state.json`, sends `✅ V2 PULLBACK ENTRY CONFIRMED`,
                    and walks all open trades for `🎯 TP1 (+1.4R)`, `🔒 Chandelier`,
                    and `🏁 / 🛑 Exit` alerts.
  --mode explain    Prints the bar-by-bar V2 gate funnel for recent breakouts
                    (or `--symbols WOCKPHARMA,CIPLA`) with zero alerts/mutations.
  --mode digest     Prints the open V2 portfolio book & closed scorecard (no API).

ISOLATION CONTRACT
------------------
Reads `state.json`, `weekly_snapshot.csv`, `mcap.csv`, and `ob_precision_state.json`
strictly READ-ONLY. Writes ONLY `pullback_entry_state.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import load_config
from dhan import DhanClient, DhanError
from mcap import load_table as load_mcap_table
from pullback_backtest import (
    BreakoutEvent,
    PullbackParams,
    PullbackTrade,
    causal_daily_features,
    evaluate_pullback_event,
)
from state import AlertState
from strategy import LOGIC_VERSION, WeeklySnapshot, build_weekly_bars, replay_week, week_start_of
from telegram import _esc, _fmt, build_telegram

ROOT = Path(__file__).resolve().parent
STATE_SCAN = ROOT / "state.json"                  # scan.py - READ ONLY
SNAPSHOT_CSV = ROOT / "weekly_snapshot.csv"       # build_snapshot.py - READ ONLY
OB_STATE_IN = ROOT / "ob_precision_state.json"    # ob_tap_scan.py - READ ONLY
MCAP_CSV = ROOT / "mcap.csv"                      # mcap.py - READ ONLY
STATE_OWN = ROOT / "pullback_entry_state.json"    # OURS (only file written)

IST = ZoneInfo("Asia/Kolkata")
CLOSE_IST_MIN = 15 * 60 + 30
OPEN_IST_MIN = 9 * 60 + 15
SESSION_MINUTES = CLOSE_IST_MIN - OPEN_IST_MIN  # 375 mins

V2_BACKTEST_LINE = (
    "V2 Backtest (2021-26, n=93): 60.2% win · +5.63% net/trade · "
    "+1.24R · PF 4.06 · avg loss -4.66% · worst -6.67%"
)

log = logging.getLogger("pullback_entry_alert")


# --------------------------------------------------------------------------- #
#  Settings & Pure State Helpers
# --------------------------------------------------------------------------- #
@dataclass
class AlertSettings:
    enabled: bool = True
    preset: str = "v2"
    state_file: str = "pullback_entry_state.json"
    catchup_sessions: int = 3
    max_cycle_age_days: int = 28
    breadth_sample_size: int = 200
    forming_alerts: bool = True
    forming_after_ist: str = "14:45"
    confirm_alerts: bool = True
    exit_alerts: bool = True
    stage1_discover: bool = True
    stage1_poll_minutes: int = 45
    lookback_days: int = 430


def _parse_hhmm_min(hhmm: str, default_min: int = 14 * 60 + 45) -> int:
    try:
        h_s, m_s = str(hhmm or "").strip().split(":", 1)
        return int(h_s) * 60 + int(m_s)
    except (ValueError, TypeError):
        return default_min


def alert_settings(cfg) -> AlertSettings:
    raw = getattr(cfg, "pullback_entry", None)
    if raw is None:
        return AlertSettings()
    known = set(AlertSettings.__dataclass_fields__)
    return AlertSettings(**{k: getattr(raw, k) for k in known if hasattr(raw, k)})


def as_date(v: Any) -> date | None:
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    try:
        return date.fromisoformat(str(v or "")[:10])
    except ValueError:
        return None


def session_date(now: datetime | None = None) -> date:
    """Most recent COMPLETED NSE session as of `now` (IST)."""
    now = now or datetime.now(IST)
    d = now.date()
    if now.hour * 60 + now.minute < CLOSE_IST_MIN:
        d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def load_json(path: Path) -> dict[str, Any]:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def save_state(st: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


_VOLATILE = ("last_run_at",)


def _book_changed(before: dict[str, Any], after: dict[str, Any]) -> bool:
    def _stable(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in (d or {}).items() if k not in _VOLATILE}
    return _stable(before) != _stable(after)


def _sent(st: dict[str, Any], key: str) -> bool:
    return key in st.setdefault("sent", {})


def _mark(st: dict[str, Any], key: str, now_iso: str | None = None) -> None:
    st.setdefault("sent", {})[key] = now_iso or datetime.now(IST).isoformat(timespec="seconds")


def _cycle_key(sym: str, brk_session: str) -> str:
    return f"{sym}|{str(brk_session)[:10]}"


def _cycle_handled(st: dict[str, Any], ckey: str) -> bool:
    marked = (st.get("cycles") or {}).get(ckey)
    return bool(marked) and marked in st.get("sent", {})


def _mark_cycle(st: dict[str, Any], ckey: str, sent_key: str, now_iso: str | None = None) -> None:
    _mark(st, sent_key, now_iso=now_iso)
    st.setdefault("cycles", {})[ckey] = sent_key


def _send_alerts(tg, messages: list[str]) -> bool:
    all_sent = True
    for idx, msg in enumerate(messages, start=1):
        try:
            ok = tg.send(msg)
        except Exception as exc:  # noqa: BLE001
            log.error("Telegram send %d/%d raised: %s", idx, len(messages), exc)
            all_sent = False
            continue
        if not ok:
            log.error("Telegram did not confirm alert %d/%d", idx, len(messages))
            all_sent = False
    return all_sent


# --------------------------------------------------------------------------- #
#  Position Sizing & Trade Plan Formatting
# --------------------------------------------------------------------------- #
@dataclass
class V2OrderPlan:
    symbol: str
    breakout_session: str
    entry_session: str
    candle_num: int
    level_26w: float
    level_52w: float
    entry: float
    stop: float
    min_pb_low: float
    atr14: float
    atr_pct: float
    turn_clv: float
    turn_vol_ratio: float
    pb_vol_ratio: float
    pb_depth_atr: float
    brk_rvol: float
    market_breadth_pct: float
    capital: float
    risk_pct_budget: float
    params: PullbackParams

    @property
    def risk_per_share(self) -> float:
        return max(self.entry - self.stop, 1e-9)

    @property
    def stop_risk_pct(self) -> float:
        return self.risk_per_share / max(self.entry, 1e-9) * 100.0

    @property
    def total_qty(self) -> int:
        risk_rupees = self.capital * (self.risk_pct_budget / 100.0)
        r_qty = int(math.floor(risk_rupees / self.risk_per_share))
        c_qty = int(math.floor((self.capital * 1.5) / max(self.entry, 1e-9)))
        q = min(r_qty, c_qty) if r_qty > 0 and c_qty > 0 else max(c_qty, 1)
        return max(q, 1)

    @property
    def leg1_qty(self) -> int:
        w1 = float(self.params.scale_out_weight)
        if w1 <= 0.0 or self.total_qty < 2:
            return 0
        return max(1, min(self.total_qty - 1, int(round(self.total_qty * w1))))

    @property
    def runner_qty(self) -> int:
        return self.total_qty - self.leg1_qty

    @property
    def invested(self) -> float:
        return float(self.total_qty) * self.entry

    @property
    def tp1_price(self) -> float | None:
        if self.params.scale_out_weight <= 0.0:
            return None
        return self.entry + float(self.params.scale_out_r) * self.risk_per_share

    @property
    def post_tp1_runner_stop(self) -> float:
        return max(
            self.stop,
            self.entry + float(self.params.post_scale_stop_r) * self.risk_per_share,
        )

    @property
    def chandelier_activate_price(self) -> float:
        return self.entry + float(self.params.trail_activate_r) * self.risk_per_share


def plan_from_trade(
    tr: PullbackTrade,
    min_pb_low: float,
    params: PullbackParams,
    capital: float,
    risk_pct_budget: float,
) -> V2OrderPlan:
    return V2OrderPlan(
        symbol=tr.symbol,
        breakout_session=tr.breakout_session,
        entry_session=tr.entry_session,
        candle_num=tr.candle_num,
        level_26w=tr.level_26w,
        level_52w=tr.level_52w,
        entry=tr.entry,
        stop=tr.stop,
        min_pb_low=min_pb_low,
        atr14=tr.atr14,
        atr_pct=tr.atr_pct,
        turn_clv=tr.turn_clv,
        turn_vol_ratio=tr.turn_vol_ratio,
        pb_vol_ratio=tr.pb_vol_ratio,
        pb_depth_atr=tr.pb_depth_atr,
        brk_rvol=tr.brk_rvol,
        market_breadth_pct=tr.market_breadth_pct,
        capital=capital,
        risk_pct_budget=risk_pct_budget,
        params=params,
    )


def format_entry_alert(
    plan: V2OrderPlan,
    *,
    kind: str,  # "forming" | "confirmed"
    raw_vol_ratio: float | None = None,
    catchup_note: str = "",
) -> str:
    if kind == "forming":
        header = (
            f"⚡ <b>V2 PULLBACK TURN FORMING — {_esc(plan.symbol)}</b> "
            f"(Candle <b>+{plan.candle_num}</b>)"
        )
        sub = (
            f"26W breakout <b>{_esc(plan.breakout_session)}</b> (level {_fmt(plan.level_26w)}) "
            f"· fillable now before <b>15:30 IST close</b>"
        )
    else:
        header = (
            f"✅ <b>V2 PULLBACK ENTRY CONFIRMED — {_esc(plan.symbol)}</b> "
            f"(Candle <b>+{plan.candle_num}</b>)"
        )
        sub = (
            f"26W breakout <b>{_esc(plan.breakout_session)}</b> (level {_fmt(plan.level_26w)}, "
            f"52W {_fmt(plan.level_52w)}) · entry session <b>{_esc(plan.entry_session)}</b>"
        )

    tp1 = plan.tp1_price
    if tp1 is not None and plan.leg1_qty > 0:
        tp1_pct = (tp1 / plan.entry - 1.0) * 100.0
        r_sl = plan.post_tp1_runner_stop
        r_sl_pct = (r_sl / plan.entry - 1.0) * 100.0
        exit_block = (
            f"🎯 <b>Tranche 1 ({plan.leg1_qty} sh · {int(round(plan.params.scale_out_weight*100))}%):</b> "
            f"<b>{_fmt(tp1)}</b> ({tp1_pct:+.2f}% · +{plan.params.scale_out_r:.2f}R)\n"
            f"   ↳ On TP1 hit: move {plan.runner_qty} sh runner SL to "
            f"<b>{_fmt(r_sl)}</b> ({r_sl_pct:+.2f}% · {plan.params.post_scale_stop_r:+.2f}R, never 0R BE)\n"
            f"🚀 <b>Tranche 2 ({plan.runner_qty} sh runner):</b> Uncapped Chandelier "
            f"<code>High − {plan.params.chandelier_atr_mult:.1f}×ATR</code> "
            f"(activates @ <b>{_fmt(plan.chandelier_activate_price)}</b> / +{plan.params.trail_activate_r:.1f}R · "
            f"{plan.params.time_stop_sessions}d cap)"
        )
    elif plan.params.target_mode == "chandelier":
        exit_block = (
            f"🚀 <b>Exit ({plan.total_qty} sh):</b> Uncapped Chandelier "
            f"<code>High − {plan.params.chandelier_atr_mult:.1f}×ATR</code> "
            f"(activates @ <b>{_fmt(plan.chandelier_activate_price)}</b> / +{plan.params.trail_activate_r:.1f}R · "
            f"{plan.params.time_stop_sessions}d cap)"
        )
    else:
        tgt = plan.entry + float(plan.params.target_rr) * plan.risk_per_share
        exit_block = (
            f"🎯 <b>Target ({plan.params.target_rr:.1f}R):</b> <b>{_fmt(tgt)}</b> "
            f"({(tgt/plan.entry - 1)*100:+.2f}%)"
        )

    tv_txt = f"{plan.turn_vol_ratio:.2f}x"
    if raw_vol_ratio is not None and abs(raw_vol_ratio - plan.turn_vol_ratio) > 0.02:
        tv_txt = f"{plan.turn_vol_ratio:.2f}x pace ({raw_vol_ratio:.2f}x raw)"

    lines = [
        header,
        sub,
        (
            f"▶ <b>Entry:</b> <b>{_fmt(plan.entry)}</b> · "
            f"<b>Qty:</b> <b>{plan.total_qty}</b> sh (₹{_fmt(plan.invested, 0)} @ "
            f"{plan.risk_pct_budget:.2f}% risk)"
        ),
        (
            f"⛔ <b>Smart SL:</b> <b>{_fmt(plan.stop)}</b> "
            f"(<b>-{plan.stop_risk_pct:.2f}%</b> · ₹{_fmt(plan.total_qty * plan.risk_per_share, 0)}) · "
            f"PB-Low close guard {_fmt(plan.min_pb_low)} · {plan.params.stall_bars}d stall guard"
        ),
        exit_block,
        (
            f"📊 <b>4-Pillar Check:</b> CLV <b>{plan.turn_clv:.2f}</b> · "
            f"TurnVol <b>{tv_txt}</b> · PBVol <b>{plan.pb_vol_ratio:.2f}x</b> · "
            f"Depth <b>{plan.pb_depth_atr:.2f} ATR</b> · ATR% <b>{plan.atr_pct:.2f}%</b> · "
            f"Breadth <b>{plan.market_breadth_pct:.1f}%</b>"
        ),
    ]
    if catchup_note:
        lines.append(f"ℹ️ <i>{_esc(catchup_note)}</i>")
    if kind == "forming":
        lines.append("<i>Pre-close forming check; EOD confirmation & book tracking follow at 16:15 IST.</i>")
    lines.append(f"<i>{_esc(V2_BACKTEST_LINE)}</i>")
    return "\n".join(lines)


def format_tp1_alert(rec: dict[str, Any], tp1_session: str) -> str:
    sym = rec["symbol"]
    ent = float(rec["entry"])
    tp1 = float(rec["leg1_price"])
    new_sl = float(rec["cur_stop"])
    act_px = float(rec["chandelier_activate_price"])
    l1_ret = (tp1 / ent - 1.0) * 100.0
    sl_ret = (new_sl / ent - 1.0) * 100.0
    return (
        f"🎯 <b>V2 TRANCHE 1 BANKED — {_esc(sym)}</b> (+{rec.get('scale_out_r', 1.4):.2f}R)\n"
        f"Session <b>{_esc(tp1_session)}</b> touched TP1 <b>{_fmt(tp1)}</b> ({l1_ret:+.2f}%) "
        f"on <b>{rec.get('leg1_qty', 0)}</b> sh ({int(round(float(rec.get('scale_out_weight', 0.35))*100))}%).\n"
        f"🛡 <b>Action — Raise {rec.get('runner_qty', 0)} sh Runner SL to:</b> "
        f"<b>{_fmt(new_sl)}</b> ({sl_ret:+.2f}% · {float(rec.get('post_scale_stop_r', -0.5)):+.2f}R)\n"
        f"🚀 Chandelier <code>High − {float(rec.get('chandelier_atr_mult', 3.8)):.1f}×ATR</code> "
        f"activates above <b>{_fmt(act_px)}</b>."
    )


def format_chandelier_lock_alert(rec: dict[str, Any], lock_session: str) -> str:
    sym = rec["symbol"]
    ent = float(rec["entry"])
    cur_sl = float(rec["cur_stop"])
    hi = float(rec["highest_high"])
    locked_pct = (cur_sl / ent - 1.0) * 100.0
    return (
        f"🔒 <b>V2 RUNNER RISK-FREE — {_esc(sym)}</b>\n"
        f"Session <b>{_esc(lock_session)}</b> pushed peak to <b>{_fmt(hi)}</b> "
        f"({(hi/ent - 1)*100:+.1f}%).\n"
        f"📈 <b>Chandelier Trail Stop raised above entry to:</b> "
        f"<b>{_fmt(cur_sl)}</b> ({locked_pct:+.2f}% locked on runner)."
    )


def format_exit_alert(rec: dict[str, Any], outcome: dict[str, Any]) -> str:
    sym = rec["symbol"]
    net_pct = float(outcome["net_pct"])
    r_mult = float(outcome["r_multiple"])
    net_pnl = float(outcome["net_pnl"])
    run_pct = float(outcome["runner_net_pct"])
    reason = str(outcome["exit_reason"])
    icon = "🏁" if net_pct > 0 else "🛑"
    tag = "WINNER CLOSED" if net_pct > 0 else "SMALL-LOSS EXIT"
    leg1_note = (
        f"Tranche 1 banked @ {_fmt(float(outcome['leg1_price']))} + "
        if outcome.get("leg1_hit") and outcome.get("leg1_price")
        else ""
    )
    return (
        f"{icon} <b>V2 {tag} — {_esc(sym)}</b> (<code>{_esc(reason)}</code>)\n"
        f"Entry <b>{_fmt(float(rec['entry']))}</b> ({_esc(rec['entry_session'])}) → "
        f"Exit <b>{_fmt(float(outcome['runner_exit_price']))}</b> ({_esc(outcome['exit_session'])}, "
        f"{int(outcome['sessions_held'])} sessions)\n"
        f"💰 <b>Blended Net:</b> <b>{net_pct:+.2f}%</b> (<b>{r_mult:+.2f}R</b> · "
        f"₹{net_pnl:+,.0f}) · {leg1_note}Runner <b>{run_pct:+.2f}%</b> · "
        f"Peak MFE {float(outcome['mfe_pct']):+.1f}%"
    )


def format_intraday_tp1_alert(rec: dict[str, Any], quote: dict[str, Any], today_iso: str) -> str:
    sym = rec["symbol"]
    ent = float(rec["entry"])
    init_sl = float(rec["initial_stop"])
    r_dist = max(ent - init_sl, 1e-9)
    tp1 = float(rec["tp1_price"])
    post_r = float(rec.get("post_scale_stop_r", -0.5))
    new_sl = max(init_sl, ent + post_r * r_dist)
    ltp = float(quote.get("last_price") or tp1)
    day_hi = max(float(quote.get("high") or tp1), ltp)
    l1_ret = (tp1 / ent - 1.0) * 100.0
    sl_ret = (new_sl / ent - 1.0) * 100.0
    return (
        f"⚡ <b>V2 INTRADAY TP1 TOUCHED — {_esc(sym)}</b> (+{float(rec.get('scale_out_r', 1.4)):.2f}R)\n"
        f"Live session <b>{_esc(today_iso)}</b> reached <b>{_fmt(day_hi)}</b> (LTP <b>{_fmt(ltp)}</b>), "
        f"clearing TP1 <b>{_fmt(tp1)}</b> ({l1_ret:+.2f}%) on <b>{rec.get('leg1_qty', 0)}</b> sh "
        f"({int(round(float(rec.get('scale_out_weight', 0.35))*100))}%).\n"
        f"🛡 <b>Action — Raise {rec.get('runner_qty', 0)} sh Runner SL to:</b> "
        f"<b>{_fmt(new_sl)}</b> ({sl_ret:+.2f}% · {post_r:+.2f}R)\n"
        f"<i>Official EOD book update & runner trail settle at 16:15 IST.</i>"
    )


def format_intraday_stop_alert(rec: dict[str, Any], quote: dict[str, Any], today_iso: str) -> str:
    sym = rec["symbol"]
    ent = float(rec["entry"])
    cur_sl = float(rec["cur_stop"])
    ltp = float(quote.get("last_price") or cur_sl)
    day_lo = min(float(quote.get("low") or ltp), ltp)
    sl_ret = (cur_sl / ent - 1.0) * 100.0
    stage = "Runner SL" if rec.get("leg1_hit") else "Initial Smart SL"
    return (
        f"⚠️ <b>V2 INTRADAY STOP BREACHED — {_esc(sym)}</b>\n"
        f"Live session <b>{_esc(today_iso)}</b> low <b>{_fmt(day_lo)}</b> (LTP <b>{_fmt(ltp)}</b>) "
        f"traded at/below {stage} <b>{_fmt(cur_sl)}</b> ({sl_ret:+.2f}% vs entry {_fmt(ent)}).\n"
        f"<i>Official EOD close & blended P&L settle at 16:15 IST.</i>"
    )


# --------------------------------------------------------------------------- #
#  Incremental Open-Trade Bar Walker (100% Parity with walk_pullback_trade)
# --------------------------------------------------------------------------- #
def step_open_trade(
    rec: dict[str, Any],
    daily: pd.DataFrame,
    params: PullbackParams,
    through: date,
) -> dict[str, Any]:
    """
    Replay an open trade from `entry_session` through `through` (inclusive).
    Returns updated state dict with `status` ("open" | "closed"), milestone flags,
    and `events` emitted strictly after `rec.get("last_checked")`!
    """
    feats = causal_daily_features(daily)
    dates = feats["dates"]
    o, h, l, c = feats["o"], feats["h"], feats["l"], feats["c"]
    atr14 = feats["atr14"]
    ema10 = feats["ema10"]
    ema20 = feats["ema20"]
    ema30 = feats["ema30"]

    ent_s = str(rec["entry_session"])[:10]
    through_s = through.isoformat()
    idxs = [idx for idx, d in enumerate(dates) if d == ent_s]
    if not idxs:
        return {"status": "open", "updated": dict(rec), "events": []}
    entry_idx = idxs[0]

    entry_px = float(rec["entry"])
    stop_px = float(rec["initial_stop"])
    min_pb_low = rec.get("min_pb_low")
    min_pb_low_f = float(min_pb_low) if min_pb_low is not None else None
    risk_pct = float(rec["risk_pct"])
    invested = float(rec.get("invested") or (float(rec.get("qty", 1)) * entry_px))
    r_dist = max(entry_px - stop_px, 1e-9)

    w1 = float(params.scale_out_weight) if 0.0 < float(params.scale_out_weight) < 1.0 else 0.0
    tp1_px = entry_px + float(params.scale_out_r) * r_dist
    target_px = (
        entry_px + float(params.target_rr) * r_dist
        if params.target_mode == "rr"
        else None
    )

    prev_checked = str(rec.get("last_checked") or ent_s)[:10]
    prev_leg1_notified = bool(rec.get("leg1_notified", False))
    prev_rf_notified = bool(rec.get("risk_free_notified", False))

    cur_stop = stop_px
    highest_h = entry_px
    mfe = 0.0
    mae = 0.0
    leg1_done = (w1 <= 0.0)
    leg1_px: float | None = None
    leg1_session: str | None = None
    rf_session: str | None = None
    step_count = 0

    def _close_payload(exit_i: int, held: int, leg2_px: float, reason: str) -> dict[str, Any]:
        if w1 > 0.0 and leg1_px is not None:
            l1_ret = (leg1_px / entry_px - 1.0) * 100.0
            l2_ret = (leg2_px / entry_px - 1.0) * 100.0
            gross_pct = w1 * l1_ret + (1.0 - w1) * l2_ret
            eff_px = entry_px * (1.0 + gross_pct / 100.0)
            run_net = l2_ret - params.round_trip_cost_pct
        else:
            gross_pct = (leg2_px / entry_px - 1.0) * 100.0
            eff_px = leg2_px
            run_net = gross_pct - params.round_trip_cost_pct
        net_pct = gross_pct - params.round_trip_cost_pct
        r_mult = net_pct / risk_pct if risk_pct > 0 else 0.0
        return {
            "exit_session": dates[exit_i],
            "exit_price": round(eff_px, 4),
            "runner_exit_price": round(leg2_px, 4),
            "exit_reason": reason,
            "sessions_held": held,
            "gross_pct": round(gross_pct, 4),
            "net_pct": round(net_pct, 4),
            "runner_net_pct": round(run_net, 4),
            "r_multiple": round(r_mult, 4),
            "net_pnl": round(invested * net_pct / 100.0, 2),
            "mfe_pct": round(mfe, 4),
            "mae_pct": round(mae, 4),
            "leg1_hit": bool(w1 > 0.0 and leg1_px is not None),
            "leg1_price": round(leg1_px, 4) if leg1_px is not None else None,
            "leg1_session": leg1_session,
        }

    max_i = min(len(c), entry_idx + 1 + params.time_stop_sessions)
    for step, i in enumerate(range(entry_idx + 1, max_i), start=1):
        if dates[i] > through_s:
            break
        step_count = step
        oi, hi, li, ci = float(o[i]), float(h[i]), float(l[i]), float(c[i])
        mfe = max(mfe, (hi / entry_px - 1.0) * 100.0)
        mae = min(mae, (li / entry_px - 1.0) * 100.0)
        trailed = (cur_stop > entry_px + 1e-9) or (w1 > 0.0 and leg1_done)

        outcome: dict[str, Any] | None = None
        if not leg1_done:
            if oi <= cur_stop:
                outcome = _close_payload(i, step, oi, "stop_gap")
            else:
                hit_stop = li <= cur_stop
                hit_tp1 = hi >= tp1_px
                if hit_stop and hit_tp1:
                    outcome = _close_payload(i, step, cur_stop, "both_stop")
                elif hit_stop:
                    outcome = _close_payload(i, step, cur_stop, "stop")
                elif hit_tp1:
                    leg1_px = oi if oi >= tp1_px else tp1_px
                    leg1_done = True
                    leg1_session = dates[i]
                    new_stop = max(cur_stop, entry_px + float(params.post_scale_stop_r) * r_dist)
                    if target_px is not None and oi >= target_px:
                        outcome = _close_payload(i, step, oi, "target_gap")
                    elif ci <= new_stop:
                        outcome = _close_payload(i, step, ci, "trail_stop")
                    else:
                        cur_stop = new_stop
        else:
            if oi <= cur_stop:
                outcome = _close_payload(i, step, oi, "trail_stop" if trailed else "stop_gap")
            elif target_px is not None and oi >= target_px:
                outcome = _close_payload(i, step, oi, "target_gap")
            else:
                hit_stop = li <= cur_stop
                hit_tgt = target_px is not None and hi >= target_px
                if hit_stop and hit_tgt:
                    outcome = _close_payload(i, step, cur_stop, "trail_stop" if trailed else "both_stop")
                elif hit_stop:
                    outcome = _close_payload(i, step, cur_stop, "trail_stop" if trailed else "stop")
                elif hit_tgt:
                    outcome = _close_payload(i, step, float(target_px), "target")

        if outcome is not None:
            closed_rec = dict(rec)
            closed_rec.update({
                "status": "closed",
                "last_checked": dates[i],
                "exit": outcome,
            })
            ev_list = [{"kind": "closed", "session": dates[i], "outcome": outcome}] if dates[i] > prev_checked or ent_s == prev_checked else []
            return {"status": "closed", "updated": closed_rec, "events": ev_list}

        highest_h = max(highest_h, hi)
        max_mfe_r = (highest_h - entry_px) / r_dist

        if params.close_below_pb_low_exit and min_pb_low_f is not None and max_mfe_r < 1.25 and ci < min_pb_low_f:
            outcome = _close_payload(i, step, ci, "pb_low_close")
        elif (
            params.stall_bars > 0
            and step >= params.stall_bars
            and max_mfe_r < params.stall_min_r
            and ci < entry_px
            and ci < float(ema20[i])
        ):
            outcome = _close_payload(i, step, ci, "stall_exit")
        elif params.target_mode == "trail_ema10" and step >= 2 and ci < float(ema10[i]):
            outcome = _close_payload(i, step, ci, "trail_close")
        elif params.target_mode == "trail_ema30" and max_mfe_r >= params.trail_activate_r and ci < float(ema30[i]):
            outcome = _close_payload(i, step, ci, "trail_close")

        if outcome is not None:
            closed_rec = dict(rec)
            closed_rec.update({
                "status": "closed",
                "last_checked": dates[i],
                "exit": outcome,
            })
            ev_list = [{"kind": "closed", "session": dates[i], "outcome": outcome}] if dates[i] > prev_checked or ent_s == prev_checked else []
            return {"status": "closed", "updated": closed_rec, "events": ev_list}

        if params.target_mode == "chandelier" and max_mfe_r >= params.trail_activate_r:
            cand_stop = highest_h - float(params.chandelier_atr_mult) * float(atr14[i])
            if cand_stop > cur_stop:
                cur_stop = cand_stop
                if cur_stop > entry_px + 1e-6 and rf_session is None:
                    rf_session = dates[i]

        if params.breakeven_at_r > 0.0 and hi >= entry_px + params.breakeven_at_r * r_dist:
            cur_stop = max(cur_stop, entry_px)

        if step == params.time_stop_sessions:
            outcome = _close_payload(i, step, ci, "time")
            closed_rec = dict(rec)
            closed_rec.update({
                "status": "closed",
                "last_checked": dates[i],
                "exit": outcome,
            })
            ev_list = [{"kind": "closed", "session": dates[i], "outcome": outcome}]
            return {"status": "closed", "updated": closed_rec, "events": ev_list}

    updated = dict(rec)
    has_leg1 = bool(w1 > 0.0 and leg1_px is not None)
    has_rf = bool(cur_stop > entry_px + 1e-6 and rf_session is not None)
    last_bar_s = dates[min(entry_idx + step_count, len(dates) - 1)]
    events: list[dict[str, Any]] = []

    if has_leg1 and not prev_leg1_notified:
        events.append({"kind": "tp1_hit", "session": leg1_session or last_bar_s})
    if has_rf and not prev_rf_notified:
        events.append({"kind": "chandelier_lock", "session": rf_session or last_bar_s})

    updated.update({
        "status": "open",
        "cur_stop": round(cur_stop, 4),
        "highest_high": round(highest_h, 4),
        "mfe_pct": round(mfe, 4),
        "mae_pct": round(mae, 4),
        "sessions_held": step_count,
        "leg1_hit": has_leg1,
        "leg1_price": round(leg1_px, 4) if leg1_px is not None else None,
        "leg1_session": leg1_session,
        "leg1_notified": prev_leg1_notified or has_leg1,
        "risk_free_notified": prev_rf_notified or has_rf,
        "last_checked": last_bar_s,
    })
    return {"status": "open", "updated": updated, "events": events}


# --------------------------------------------------------------------------- #
#  Stage-1 Cycle Discovery & Daily Bar -> BreakoutEvent Construction
# --------------------------------------------------------------------------- #
def _load_snapshot_lookup(snap_path: Path, mcap_path: Path) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    lookup: dict[str, dict[str, Any]] = {}
    snap_df = pd.DataFrame()
    if snap_path.exists():
        try:
            snap_df = pd.read_csv(snap_path)
            for _, r in snap_df.iterrows():
                sym = str(r.get("symbol") or "").strip().upper()
                if not sym:
                    continue
                lookup[sym] = {
                    "security_id": str(int(r["security_id"])) if pd.notna(r.get("security_id")) else "",
                    "exchange_segment": str(r.get("exchange_segment") or "NSE_EQ"),
                    "entry_level": float(r["entry_level"]) if pd.notna(r.get("entry_level")) else None,
                    "level_52": float(r["level_52"]) if pd.notna(r.get("level_52")) else None,
                    "mcap": float(r["mcap"]) if pd.notna(r.get("mcap")) else None,
                    "week_start": str(r.get("week_start") or "")[:10],
                }
        except Exception as exc:  # noqa: BLE001
            log.warning("could not read snapshot %s: %s", snap_path.name, exc)

    if mcap_path.exists():
        try:
            mdf = pd.read_csv(mcap_path)
            for _, r in mdf.iterrows():
                sym = str(r.get("symbol") or "").strip().upper()
                if sym in lookup and lookup[sym].get("mcap") is None and pd.notna(r.get("mcap_cr")):
                    lookup[sym]["mcap"] = float(r["mcap_cr"])
        except Exception:  # noqa: BLE001
            pass
    return lookup, snap_df


STAGE1_QUOTE_BATCH = 1000


def _has_usable_stage1_snapshot(cfg, week: str) -> bool:
    snap_path = cfg.paths["snapshot"]
    if not snap_path.exists():
        return False
    try:
        df = pd.read_csv(snap_path, dtype=str, usecols=["week_start", "logic_version"])
    except Exception:  # noqa: BLE001
        return False
    for _, row in df.iterrows():
        raw_lv = str(row.get("logic_version", "")).strip()
        try:
            lv = int(float(raw_lv)) if raw_lv not in ("", "nan") else None
        except ValueError:
            lv = None
        if lv == LOGIC_VERSION and str(row.get("week_start", "")).strip() == week:
            return True
    return False


def _load_stage1_snapshots(
    cfg, week: str, symbols_filter: set[str] | None = None
) -> list[WeeklySnapshot]:
    """Load current-week `WeeklySnapshot` rows (`LOGIC_VERSION`) + live `mcap.csv`."""
    snap_path = cfg.paths["snapshot"]
    if not snap_path.exists():
        return []
    try:
        df = pd.read_csv(snap_path, dtype=str)
    except Exception as exc:  # noqa: BLE001
        log.warning("stage1: could not read %s: %s", snap_path.name, exc)
        return []

    snaps: list[WeeklySnapshot] = []
    for row in df.to_dict("records"):
        raw_lv = str(row.get("logic_version", "")).strip()
        try:
            row_lv = int(float(raw_lv)) if raw_lv not in ("", "nan") else None
        except ValueError:
            row_lv = None
        if row_lv != LOGIC_VERSION or str(row.get("week_start", "")).strip() != week:
            continue
        sym = str(row.get("symbol") or "").strip().upper()
        if symbols_filter and sym not in symbols_filter:
            continue
        try:
            snaps.append(WeeklySnapshot.from_row(row))
        except (KeyError, ValueError):
            continue

    if not snaps:
        if len(df) >= 100 and not symbols_filter:
            log.warning(
                "stage1: no usable rows in %s for week %s at logic_version %d "
                "(run Weekly Snapshot workflow to refresh)",
                snap_path.name, week, LOGIC_VERSION,
            )
        return []

    if getattr(cfg.strategy, "use_mcap", False):
        caps = load_mcap_table(cfg.paths["mcap"])
        if caps:
            for s in snaps:
                cap = caps.get(s.symbol.upper())
                if cap is not None:
                    s.mcap = cap
    return snaps


def _stage1_already_recorded(
    sym: str, week: str, scan_state: AlertState, own: dict[str, Any]
) -> bool:
    sym_u = sym.strip().upper()
    if scan_state.already_alerted(week, sym_u):
        return True
    for rec in (own.get("stage1_breakouts") or {}).values():
        if (
            isinstance(rec, dict)
            and str(rec.get("symbol") or "").strip().upper() == sym_u
            and str(rec.get("week") or "")[:10] == week
        ):
            return True
    return False


def _stage1_lock_until(
    sym: str, scan_state: AlertState, own: dict[str, Any], cooldown_weeks: int
) -> datetime | None:
    if int(cooldown_weeks or 0) <= 0:
        return None
    sym_u = sym.strip().upper()
    candidates: list[datetime] = []
    for rec in (
        scan_state.breakout_record(sym_u),
        (own.get("stage1_locks") or {}).get(sym_u),
    ):
        if not isinstance(rec, dict):
            continue
        try:
            candidates.append(datetime.fromisoformat(str(rec.get("bar_time") or "")))
        except ValueError:
            continue
    if not candidates:
        return None
    latest = max(candidates, key=lambda dt: dt.astimezone(IST) if dt.tzinfo else dt.replace(tzinfo=IST))
    return latest + timedelta(weeks=int(cooldown_weeks))


def _stage1_cooldown_active(
    sym: str, at: datetime, scan_state: AlertState, own: dict[str, Any], cooldown_weeks: int
) -> bool:
    until = _stage1_lock_until(sym, scan_state, own, cooldown_weeks)
    if until is None:
        return False
    if at.tzinfo is None and until.tzinfo is not None:
        at = at.replace(tzinfo=until.tzinfo)
    elif at.tzinfo is not None and until.tzinfo is None:
        until = until.replace(tzinfo=at.tzinfo)
    return at < until


def _prefilter_stage1(
    client,
    snaps: list[WeeklySnapshot],
    cfg,
    through_date: date,
    now_ist: datetime,
    missed_prior_days: bool = False,
) -> list[WeeklySnapshot]:
    """
    Lossless Stage-1 prefilter:
      1. Drop symbols whose resolved `mcap` is strictly below `c12`'s floor
         (week-constant, so they can never pass `evaluate_bar`).
      2. Fetch bulk `ohlc` quotes and check `max(high, last_price)` against
         `level * headroom`, catching intraday 26W crosses even when price
         pulled back before the 15:30 IST close. When catching up a prior
         session (`through_date < now_ist.date()` or a quote dated on another
         session), widens `headroom` to `0.85` so prior-day breakouts that
         pulled back are never dropped before 5m replay.
    """
    local_snaps = snaps
    if getattr(cfg.strategy, "use_mcap", False):
        floor_mcap = float(cfg.strategy.min_mcap) * (
            1.0 - float(getattr(cfg.strategy, "mcap_margin_pct", 0.0)) / 100.0
        )
        local_snaps = [
            s for s in snaps
            if s.mcap is None or float(s.mcap) >= floor_mcap
        ]

    if not getattr(cfg.runtime, "prefilter", True) or not local_snaps:
        return local_snaps, {s.symbol.upper() for s in local_snaps}

    by_seg: dict[str, list[int]] = {}
    index: dict[tuple[str, str], WeeklySnapshot] = {}
    passthrough: list[WeeklySnapshot] = []
    for s in local_snaps:
        sid_s = str(s.security_id).strip()
        if sid_s.isdigit():
            by_seg.setdefault(s.exchange_segment, []).append(int(sid_s))
            index[(s.exchange_segment, sid_s)] = s
        else:
            passthrough.append(s)

    quotes: dict[str, dict[str, dict[str, Any]]] = {}
    for seg, ids in by_seg.items():
        for i in range(0, len(ids), STAGE1_QUOTE_BATCH):
            chunk = ids[i : i + STAGE1_QUOTE_BATCH]
            try:
                if hasattr(client, "ohlc"):
                    part = client.ohlc({seg: chunk})
                    for s_k, m in (part or {}).items():
                        quotes.setdefault(s_k, {}).update(m)
                elif hasattr(client, "ltp"):
                    part_ltp = client.ltp({seg: chunk})
                    for s_k, m_ltp in (part_ltp or {}).items():
                        for k_id, v_px in (m_ltp or {}).items():
                            quotes.setdefault(s_k, {})[str(k_id)] = {
                                "last_price": float(v_px), "high": float(v_px),
                            }
            except Exception as exc:  # noqa: BLE001
                log.warning("stage1 quote batch failed (%s) - failing open: %s", seg, str(exc)[:140])
                for sid in chunk:
                    quotes.setdefault(seg, {})[str(sid)] = {
                        "last_price": float("inf"), "high": float("inf"),
                    }

    base_hr = 1.0 - float(getattr(cfg.runtime, "prefilter_headroom_pct", 0.0)) / 100.0
    trig_mode = str(getattr(cfg.strategy, "trigger_level", "entry") or "entry").lower()
    through_iso = through_date.isoformat()
    is_hist_catchup = through_date < now_ist.date() or missed_prior_days

    keep: list[WeeklySnapshot] = list(passthrough)
    live_quoted: set[str] = set()
    for (seg, sid), snap in index.items():
        q = (quotes.get(seg) or {}).get(sid)
        if not q:
            keep.append(snap)
            continue
        px_ref = max(float(q.get("high") or 0.0), float(q.get("last_price") or 0.0))
        if px_ref <= 0 or math.isinf(px_ref):
            keep.append(snap)
            if math.isinf(px_ref):
                live_quoted.add(snap.symbol.upper())
            continue
        q_sess = str(q.get("session_date") or "")[:10]
        headroom = (
            min(base_hr, 0.85)
            if (is_hist_catchup or (q_sess and q_sess != through_iso))
            else base_hr
        )
        lvl_ref = float(snap.hi_short2 if trig_mode == "hi_short2" else snap.entry_level)
        if px_ref <= float(cfg.strategy.min_price) * headroom:
            continue
        if px_ref <= lvl_ref * headroom:
            continue
        if getattr(cfg.strategy, "req52", False) and px_ref <= float(snap.level_52) * headroom:
            continue
        live_quoted.add(snap.symbol.upper())
        keep.append(snap)
    return keep, live_quoted


def _scan_stage1_symbol(
    client,
    snap: WeeklySnapshot,
    cfg,
    week_start_dt: pd.Timestamp,
    through_dt: datetime,
    eligible_after: datetime | None = None,
):
    """Replay this week's 5m candles through exact Pine logic (`strategy.replay_week`)."""
    from_dt = datetime.combine(week_start_dt.date(), dtime(9, 0)).replace(tzinfo=IST)
    seed_previous_close = False
    if eligible_after is not None:
        cutoff = pd.Timestamp(eligible_after)
        cutoff = cutoff.tz_localize(IST) if cutoff.tzinfo is None else cutoff.tz_convert(IST)
        open_hm = str(getattr(cfg.runtime, "market_open", "09:15") or "09:15").split(":")
        session_open = datetime.combine(
            week_start_dt.date(), dtime(int(open_hm[0]), int(open_hm[1]))
        ).replace(tzinfo=IST)
        seed_previous_close = cutoff <= pd.Timestamp(session_open)

    fetch_from = from_dt - timedelta(days=7) if seed_previous_close else from_dt
    bars = client.intraday_candles(
        snap.security_id, snap.exchange_segment,
        fetch_from, through_dt,
        interval=getattr(cfg.runtime, "bar_interval_min", 5),
        symbol=snap.symbol,
    )
    if bars is None or bars.empty:
        return snap, None

    bar_times = pd.to_datetime(bars["datetime"])
    if getattr(bar_times.dt, "tz", None) is None:
        bar_times = bar_times.dt.tz_localize(IST)
    else:
        bar_times = bar_times.dt.tz_convert(IST)

    previous_close = None
    if seed_previous_close:
        prior = bars[bar_times < pd.Timestamp(from_dt)]
        if not prior.empty:
            previous_close = float(prior.iloc[-1]["close"])

    bars = bars[(bar_times >= pd.Timestamp(from_dt)) & (bar_times <= pd.Timestamp(through_dt))].reset_index(drop=True)
    if bars.empty:
        return snap, None
    return snap, replay_week(
        snap, cfg.strategy, bars,
        eligible_after=eligible_after,
        previous_close=previous_close,
    )


def discover_stage1_breakouts(
    cfg,
    client,
    own: dict[str, Any],
    through_date: date,
    now_ist: datetime,
    session_complete: bool,
    symbols_filter: set[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Silently discover fresh current-week Stage-1 26W momentum breakouts directly
    from `weekly_snapshot.csv` + 5m bars (`strategy.replay_week`) and record
    them inside `own['stage1_breakouts']` — zero Stage-1 Telegram alerts and
    zero writes to `state.json`.
    """
    if client is None or not hasattr(client, "intraday_candles"):
        return []

    week_dt = week_start_of(through_date)
    week = str(week_dt.date())
    snaps = _load_stage1_snapshots(cfg, week, symbols_filter=symbols_filter)
    if not snaps:
        if not symbols_filter:
            log.error(
                "stage1: STALE SNAPSHOT - 0 usable rows for week %s (logic_version=%d); run Weekly Snapshot workflow",
                week, LOGIC_VERSION,
            )
            s1_stale = dict(own.get("stage1_scan") or {})
            s1_stale["stale_snapshot_week"] = week
            s1_stale["last_scanned_at"] = now_ist.isoformat(timespec="seconds")
            own["stage1_scan"] = s1_stale
        return []

    scan_state = AlertState(cfg.paths["state"])  # strictly READ-ONLY (never .save())
    own.setdefault("stage1_breakouts", {})
    own.setdefault("stage1_locks", {})

    if getattr(cfg.strategy, "one_per_week", True):
        snaps = [s for s in snaps if not _stage1_already_recorded(s.symbol, week, scan_state, own)]

    prev_in_week = through_date - timedelta(days=1)
    while prev_in_week.weekday() >= 5:
        prev_in_week -= timedelta(days=1)
    s1_meta = dict(own.get("stage1_scan") or {})
    prev_done = str(s1_meta.get("completed_session") or "")[:10]
    missed_prior = (
        prev_in_week >= week_dt.date()
        and prev_done < prev_in_week.isoformat()
        and str(scan_state._data.get("updated_at") or "")[:10] < prev_in_week.isoformat()
    )

    candidates, live_quoted = _prefilter_stage1(
        client, snaps, cfg,
        through_date=through_date, now_ist=now_ist, missed_prior_days=missed_prior,
    )
    through_dt = (
        min(now_ist + timedelta(minutes=5), datetime.combine(through_date, dtime(15, 35), tzinfo=IST))
        if through_date == now_ist.date() and not session_complete
        else datetime.combine(through_date, dtime(15, 35), tzinfo=IST)
    )

    cooldown_w = int(getattr(cfg.runtime, "breakout_cooldown_weeks", 26) or 26)
    max_w = max(int(getattr(cfg.runtime, "max_workers", 3) or 3), 1)
    snap_by_sym = {s.symbol.upper(): s for s in candidates}

    found_sigs = []
    live_cand_errors = 0
    with ThreadPoolExecutor(max_workers=max_w) as pool:
        futs = {
            pool.submit(
                _scan_stage1_symbol, client, snap, cfg, week_dt, through_dt,
                _stage1_lock_until(snap.symbol, scan_state, own, cooldown_w),
            ): snap
            for snap in candidates
        }
        for fut in as_completed(futs):
            snap = futs[fut]
            try:
                _, res = fut.result()
            except Exception as exc:  # noqa: BLE001
                if snap.symbol.upper() in live_quoted:
                    live_cand_errors += 1
                log.warning("stage1 %s: %s", snap.symbol, str(exc)[:140])
                continue
            if not res or not res.signals:
                continue
            for sig in res.signals:
                found_sigs.append(sig)

    found_sigs.sort(key=lambda s: (s.bar_time, s.symbol))
    added: list[dict[str, Any]] = []
    for sig in found_sigs:
        sym_u = sig.symbol.strip().upper()
        if getattr(cfg.strategy, "one_per_week", True) and _stage1_already_recorded(sym_u, week, scan_state, own):
            continue
        if _stage1_cooldown_active(sym_u, sig.bar_time, scan_state, own, cooldown_w):
            continue
        b_dt_s = sig.bar_time.astimezone(IST).date().isoformat() if sig.bar_time.tzinfo else str(sig.bar_time)[:10]
        snap_ref = snap_by_sym.get(sym_u)
        rec = {
            "symbol": sym_u,
            "security_id": str(sig.security_id or (snap_ref.security_id if snap_ref else "")),
            "exchange_segment": str(sig.exchange_segment or (snap_ref.exchange_segment if snap_ref else "NSE_EQ")),
            "week": week,
            "breakout_session": b_dt_s,
            "bar_time": sig.bar_time.isoformat(timespec="minutes"),
            "price": round(float(sig.price), 4),
            "entry_level": round(float(sig.entry_level), 4),
            "level_52": round(float(sig.level_52), 4),
        }
        own["stage1_breakouts"][f"{sym_u}|{b_dt_s}"] = rec
        own["stage1_locks"][sym_u] = {
            "bar_time": sig.bar_time.isoformat(timespec="minutes"),
            "price": round(float(sig.price), 4),
            "entry_level": round(float(sig.entry_level), 4),
        }
        added.append(rec)

    if not symbols_filter:
        s1_meta.pop("stale_snapshot_week", None)
        s1_meta["week"] = week
        s1_meta["last_scanned_at"] = now_ist.isoformat(timespec="seconds")
        if live_cand_errors > 0:
            log.warning(
                "stage1: %d live-quoted candidate(s) hit 5m fetch errors on %s - holding session stamp for automatic retry",
                live_cand_errors, through_date.isoformat(),
            )
            s1_meta["pending_retry_errors"] = live_cand_errors
        else:
            s1_meta.pop("pending_retry_errors", None)
            if session_complete:
                s1_meta["completed_session"] = through_date.isoformat()
            else:
                s1_meta["intraday_session"] = through_date.isoformat()
        # Prune self-discovered records older than 8 weeks while keeping 26w locks in stage1_locks
        cutoff_keep = (through_date - timedelta(days=56)).isoformat()
        own["stage1_breakouts"] = {
            k: v for k, v in (own.get("stage1_breakouts") or {}).items()
            if isinstance(v, dict) and str(v.get("breakout_session") or "")[:10] >= cutoff_keep
        }
        own["stage1_scan"] = s1_meta

    log.info(
        "stage1 silent discovery (%s, candidates=%d/%d): +%d new 26W breakout(s)%s",
        through_date.isoformat(), len(candidates), len(snaps), len(added),
        f" [{', '.join(r['symbol'] for r in added)}]" if added else "",
    )
    return added


def discover_cycles(
    state_scan_path: Path,
    snap_lookup: dict[str, dict[str, Any]],
    ob_state_path: Path,
    as_of: date,
    max_cycle_age_days: int = 28,
    symbols_filter: set[str] | None = None,
    own_state: dict[str, Any] | Path | None = None,
) -> list[dict[str, Any]]:
    """
    Collect Stage-1 26W breakouts from `state.json` AND self-discovered
    `own_state['stage1_breakouts']` (plus metadata from `weekly_snapshot.csv`
    and `ob_precision_state.json`) within `max_cycle_age_days`.
    """
    scan_st = load_json(state_scan_path)
    ob_st = load_json(ob_state_path) if ob_state_path.exists() else {}
    own_dict = load_json(own_state) if isinstance(own_state, Path) else (own_state or {})
    waiting = ob_st.get("waiting") or {}

    raw_cycles: dict[tuple[str, str], dict[str, Any]] = {}

    for _wk, wk_map in (scan_st.get("weeks") or {}).items():
        if not isinstance(wk_map, dict):
            continue
        for sym_raw, info in wk_map.items():
            sym = str(sym_raw).strip().upper()
            if not sym or not isinstance(info, dict):
                continue
            b_dt = str(info.get("bar_time") or "")[:10]
            if len(b_dt) == 10:
                raw_cycles[(sym, b_dt)] = dict(info)

    for sym_raw, info in (scan_st.get("breakout_alerts") or {}).items():
        sym = str(sym_raw).strip().upper()
        if not sym or not isinstance(info, dict):
            continue
        b_dt = str(info.get("bar_time") or "")[:10]
        if len(b_dt) == 10 and (sym, b_dt) not in raw_cycles:
            raw_cycles[(sym, b_dt)] = dict(info)

    for _ck, info in (own_dict.get("stage1_breakouts") or {}).items():
        if not isinstance(info, dict):
            continue
        sym = str(info.get("symbol") or "").strip().upper()
        b_dt = str(info.get("breakout_session") or info.get("bar_time") or "")[:10]
        if sym and len(b_dt) == 10 and (sym, b_dt) not in raw_cycles:
            raw_cycles[(sym, b_dt)] = dict(info)

    cutoff_d = as_of - timedelta(days=max_cycle_age_days)
    out: list[dict[str, Any]] = []
    for (sym, b_dt_s), info in sorted(raw_cycles.items()):
        if symbols_filter and sym not in symbols_filter:
            continue
        b_d = as_date(b_dt_s)
        if b_d is None or b_d < cutoff_d or b_d > as_of:
            continue

        snap_info = snap_lookup.get(sym) or {}
        w_info = waiting.get(sym) or {}
        sec_id = str(info.get("security_id") or snap_info.get("security_id") or w_info.get("security_id") or "")
        seg = str(info.get("exchange_segment") or snap_info.get("exchange_segment") or w_info.get("exchange_segment") or "NSE_EQ")

        lvl_26 = info.get("entry_level")
        if lvl_26 is None and str(w_info.get("breakout_bar") or "")[:10] == b_dt_s:
            lvl_26 = w_info.get("level_26w")
        if lvl_26 is None:
            b_monday = (b_d - timedelta(days=b_d.weekday())).isoformat()
            if snap_info.get("week_start") == b_monday:
                lvl_26 = snap_info.get("entry_level")

        out.append({
            "symbol": sym,
            "breakout_session": b_dt_s,
            "security_id": sec_id,
            "exchange_segment": seg,
            "recorded_level_26w": float(lvl_26) if lvl_26 is not None else None,
            "mcap_cr": snap_info.get("mcap"),
        })
    return out


def normalize_daily_df(df: pd.DataFrame, through: date | None = None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])
    out = df.copy()
    dts = pd.to_datetime(out["datetime"])
    if getattr(dts.dt, "tz", None) is not None:
        dts = dts.dt.tz_convert(IST).dt.tz_localize(None)
    out["datetime"] = dts.dt.normalize()
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = (
        out.dropna(subset=["datetime", "open", "high", "low", "close"])
        .sort_values("datetime")
        .drop_duplicates(subset=["datetime"], keep="last")
    )
    if through is not None:
        out = out[out["datetime"] <= pd.Timestamp(through)]
    return out.reset_index(drop=True)


def build_breakout_event(
    cycle: dict[str, Any],
    daily_norm: pd.DataFrame,
    len_short: int = 26,
    len_long: int = 52,
) -> tuple[BreakoutEvent | None, float | None]:
    """
    Construct a `BreakoutEvent` on `daily_norm` matching `pullback_backtest.py`
    semantics, plus the cycle's `min_pb_low` helper when available.
    """
    if daily_norm.empty or len(daily_norm) < 25:
        return None, None
    b_dt = pd.Timestamp(cycle["breakout_session"])
    matches = daily_norm.index[daily_norm["datetime"] == b_dt].tolist()
    if not matches:
        return None, None
    i0 = int(matches[0])

    # Pre-breakout weekly 26W & 52W highs strictly before breakout week's Monday
    b_monday = b_dt - pd.Timedelta(days=b_dt.weekday())
    wb = build_weekly_bars(daily_norm)
    prior_wb = wb[wb["week_start"] < b_monday] if not wb.empty else pd.DataFrame()

    hi_26 = float(prior_wb["high"].tail(len_short).max()) if len(prior_wb) >= 4 else 0.0
    hi_52 = float(prior_wb["high"].tail(len_long).max()) if len(prior_wb) >= 4 else hi_26

    rec_lvl = cycle.get("recorded_level_26w")
    lvl_26 = float(rec_lvl) if rec_lvl and float(rec_lvl) > 0 else hi_26
    if lvl_26 <= 0:
        return None, None
    lvl_52 = max(hi_52, lvl_26)

    row0 = daily_norm.iloc[i0]
    brk_o = float(row0["open"])
    brk_h = float(row0["high"])
    brk_l = float(row0["low"])
    brk_c = float(row0["close"])
    brk_v = float(row0["volume"] or 0.0)

    feats = causal_daily_features(daily_norm)
    atr_i0 = float(feats["atr14"][i0])
    v20_raw = float(feats["vol20"][i0])
    v20_i0 = v20_raw if math.isfinite(v20_raw) and v20_raw > 0 else max(brk_v, 1.0)
    brk_rvol = brk_v / max(v20_i0, 1.0)

    ev = BreakoutEvent(
        symbol=cycle["symbol"],
        idx=i0,
        session=b_dt.strftime("%Y-%m-%d"),
        level_26w=lvl_26,
        level_52w=lvl_52,
        trigger="scanner",
        brk_open=brk_o,
        brk_high=brk_h,
        brk_low=brk_l,
        brk_close=brk_c,
        brk_volume=brk_v,
        atr14=atr_i0,
        vol_sma20=v20_i0,
        brk_rvol=brk_rvol,
        mcap_cr=cycle.get("mcap_cr"),
    )
    return ev, None


def compute_min_pb_low_for_trade(daily_norm: pd.DataFrame, ev: BreakoutEvent, tr: PullbackTrade) -> float:
    dates = daily_norm["datetime"].dt.strftime("%Y-%m-%d").tolist()
    ent_idxs = [idx for idx, d in enumerate(dates) if d == tr.entry_session]
    if not ent_idxs:
        return tr.stop
    k = ent_idxs[0]
    peak_i = ev.idx + int(tr.peak_offset)
    lows = daily_norm["low"].to_numpy(dtype=float)[peak_i + 1: k + 1]
    return float(np.min(lows)) if len(lows) > 0 else float(daily_norm["low"].iloc[k])


# --------------------------------------------------------------------------- #
#  Causal Live NSE Market Breadth (% > Daily EMA50)
# --------------------------------------------------------------------------- #
def resolve_market_breadth(
    client: DhanClient | None,
    snap_df: pd.DataFrame,
    own: dict[str, Any],
    target_date: date,
    sample_size: int = 200,
    min_mcap: float = 950.0,
) -> float:
    """
    Compute causal `% of mcap-eligible pure-equity NSE universe with Close > Daily EMA50`
    on `target_date`. Cached per session in `own['breadth_cache']`.
    """
    t_iso = target_date.isoformat()
    cached = own.get("breadth_cache") or {}
    by_sess = cached.get("by_session") if isinstance(cached.get("by_session"), dict) else {}
    if t_iso in by_sess and by_sess[t_iso].get("pct_above_ema50") is not None:
        return float(by_sess[t_iso]["pct_above_ema50"])
    if cached.get("session") == t_iso and cached.get("pct_above_ema50") is not None:
        return float(cached["pct_above_ema50"])

    if snap_df is None or snap_df.empty:
        return 100.0

    elig = snap_df[snap_df["mcap"].isna() | (pd.to_numeric(snap_df["mcap"], errors="coerce") >= min_mcap)].copy()
    if len(elig) < 20:
        return 100.0

    elig = elig.sort_values("mcap", ascending=False, na_position="last").reset_index(drop=True)

    if client is not None and sample_size > 0:
        idx_grid = np.linspace(0, len(elig) - 1, min(sample_size, len(elig)), dtype=int)
        sample_rows = elig.iloc[np.unique(idx_grid)]
        # 260 calendar days (~180 trading bars = 3.6x EMA50 span) gives exact EMA50 convergence
        # in the same single daily_candles payload per sampled stock.
        from_d = target_date - timedelta(days=260)

        def _check_one(r_dict: dict[str, Any]) -> int | None:
            sym = str(r_dict.get("symbol") or "").strip()
            sid = str(int(r_dict["security_id"])) if pd.notna(r_dict.get("security_id")) else ""
            seg = str(r_dict.get("exchange_segment") or "NSE_EQ")
            try:
                df = client.daily_candles(sid, seg, from_d, target_date, symbol=sym)
                ndf = normalize_daily_df(df, through=target_date)
                if len(ndf) < 35:
                    return None
                s = ndf["close"].astype(float)
                e50 = s.ewm(span=50, adjust=False).mean()
                return 1 if float(s.iloc[-1]) > float(e50.iloc[-1]) else 0
            except Exception:  # noqa: BLE001
                return None

        records = sample_rows.to_dict(orient="records")
        with ThreadPoolExecutor(max_workers=min(16, max(1, len(records)))) as pool:
            flags = [x for x in pool.map(_check_one, records) if x is not None]

        if len(flags) >= 25:
            pct = float(sum(flags)) / float(len(flags)) * 100.0
            entry_meta = {
                "session": t_iso,
                "pct_above_ema50": round(pct, 2),
                "n_sampled": len(flags),
                "source": "daily_ema50",
            }
            new_by_sess = dict(by_sess)
            new_by_sess[t_iso] = entry_meta
            # Keep only the 15 most recent session breadth entries so state stays tiny
            trimmed = {k: new_by_sess[k] for k in sorted(new_by_sess)[-15:]}
            own["breadth_cache"] = {
                **entry_meta,
                "by_session": trimmed,
            }
            return pct

    # Offline / snapshot fallback
    c_col = pd.to_numeric(elig.get("prev_daily_close"), errors="coerce")
    e_col = pd.to_numeric(elig.get("ema_fast_prev"), errors="coerce")
    valid = c_col.notna() & e_col.notna() & (e_col > 0)
    if int(valid.sum()) >= 20:
        pct = float((c_col[valid] > e_col[valid]).mean() * 100.0)
        return pct
    return 100.0


# --------------------------------------------------------------------------- #
#  Operating Passes: Intraday, Postclose, Explain, Digest
# --------------------------------------------------------------------------- #
def _build_client(cfg, no_data: bool) -> DhanClient | None:
    if no_data:
        return None
    try:
        return DhanClient(
            cfg.secrets.dhan_client_id,
            cfg.secrets.dhan_access_token,
            data_rate=cfg.runtime.data_rate_per_sec,
            quote_rate=cfg.runtime.quote_rate_per_sec,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("market data client unavailable (%s)", exc)
        return None


def intraday_window_open(now_ist: datetime) -> bool:
    """True during NSE regular cash trading hours (Mon-Fri 09:15-15:35 IST)."""
    if now_ist.weekday() >= 5:
        return False
    mins = now_ist.hour * 60 + now_ist.minute
    return OPEN_IST_MIN <= mins <= (CLOSE_IST_MIN + 5)


def _merge_live_quote_bar(
    daily_norm: pd.DataFrame,
    quote: dict[str, Any],
    today: date,
    now_ist: datetime,
) -> tuple[pd.DataFrame, float]:
    """
    Merge/append today's developing OHLCV quote onto historical daily bars
    and return `(merged_df, pace_multiplier)` where `pace_multiplier` adjusts
    developing volume conservatively near the 15:15-15:30 IST close.

    Never clones a stale prior-session quote onto `today` when the quote feed
    reports a `session_date` other than `today` (e.g., pre-open or NSE holiday).
    """
    q_date = as_date(quote.get("session_date"))
    if q_date is not None and q_date != today:
        return daily_norm.copy(), 1.0

    px = float(quote.get("last_price") or 0.0)
    if px <= 0:
        return daily_norm.copy(), 1.0
    op = float(quote.get("open") or px)
    hi = max(float(quote.get("high") or px), px, op)
    lo_raw = float(quote.get("low") or px)
    lo = min(lo_raw if lo_raw > 0 else px, px, op)
    vol_raw = float(quote.get("volume") or 0.0)

    mins_now = now_ist.hour * 60 + now_ist.minute
    elapsed = max(min(mins_now - OPEN_IST_MIN, SESSION_MINUTES), 60)
    frac = elapsed / float(SESSION_MINUTES)
    # Conservative pace projection capped at 1.18x so thin morning bars can't inflate
    pace_mult = min(1.0 / max(frac, 0.85), 1.18) if mins_now < CLOSE_IST_MIN else 1.0
    vol_adj = vol_raw * pace_mult

    base = daily_norm[daily_norm["datetime"] < pd.Timestamp(today)].copy()
    live_row = pd.DataFrame([{
        "datetime": pd.Timestamp(today),
        "open": op,
        "high": hi,
        "low": lo,
        "close": px,
        "volume": vol_adj,
    }])
    merged = pd.concat([base, live_row], ignore_index=True)
    return merged, pace_mult


def run_intraday(cfg, args, tg, state_path: Path) -> int:
    settings = alert_settings(cfg)
    now_ist = datetime.fromisoformat(args.now) if getattr(args, "now", None) else datetime.now(IST)
    if now_ist.tzinfo is None:
        now_ist = now_ist.replace(tzinfo=IST)

    if not getattr(args, "force", False) and not getattr(args, "today", None) and not intraday_window_open(now_ist):
        log.info(
            "intraday: NSE cash market closed (%s) - skipping forming scan "
            "(run --mode postclose for EOD confirmation/exits, or --force to override)",
            now_ist.strftime("%a %H:%M IST"),
        )
        return 0

    today = as_date(args.today) or now_ist.date()
    today_iso = today.isoformat()

    own = load_json(state_path)
    own.setdefault("sent", {})
    own.setdefault("cycles", {})
    own.setdefault("open", [])
    own.setdefault("closed", [])

    # Self-healing EOD catch-up: if a prior completed session (strictly < today)
    # has not yet been stepped on an open position or if yesterday's postclose
    # slot was skipped, settle completed prior bars before monitoring today.
    prev_sess = session_date(datetime(today.year, today.month, today.day, 9, 0, tzinfo=IST))
    prev_iso = prev_sess.isoformat()
    if prev_sess < today:
        has_lagging_open = any(
            str(r.get("last_checked") or "")[:10] < prev_iso
            for r in (own.get("open") or [])
        )
        last_run_s = str(own.get("last_run") or "")
        has_missed_postclose = (
            bool(last_run_s)
            and last_run_s.startswith("postclose ")
            and last_run_s.split(" ", 1)[1][:10] < prev_iso
        )
        s1_done_prev = str((own.get("stage1_scan") or {}).get("completed_session") or "")[:10]
        week_mon_prev = week_start_of(prev_sess).date().isoformat()
        has_unscanned_prev_stage1 = (
            bool(settings.stage1_discover)
            and not bool(getattr(args, "no_data", False))
            and prev_iso >= week_mon_prev
            and s1_done_prev < prev_iso
            and _has_usable_stage1_snapshot(cfg, week_mon_prev)
        )
        if has_lagging_open or has_missed_postclose or has_unscanned_prev_stage1:
            log.info(
                "intraday: prior completed session %s not yet settled - running EOD catch-up first",
                prev_iso,
            )
            catchup_args = SimpleNamespace(**{**vars(args), "today": prev_iso})
            rc_catch = run_postclose(cfg, catchup_args, tg, state_path)
            if rc_catch != 0:
                return rc_catch
            if not args.dry_run:
                own = load_json(state_path)
                own.setdefault("sent", {})
                own.setdefault("cycles", {})
                own.setdefault("open", [])
                own.setdefault("closed", [])

    before = json.loads(json.dumps(own))
    snap_lookup, snap_df = _load_snapshot_lookup(cfg.paths["snapshot"], cfg.paths["mcap"])
    sym_filter = {s.strip().upper() for s in args.symbols.split(",") if s.strip()} if args.symbols else None

    open_recs = [
        r for r in (own.get("open") or [])
        if not sym_filter or str(r.get("symbol") or "").upper() in sym_filter
    ]
    if not settings.forming_alerts and not settings.stage1_discover and (not settings.exit_alerts or not open_recs):
        log.info("pullback_entry.forming_alerts is false - skipping intraday pass")
        return 0

    cycles = discover_cycles(
        cfg.paths["state"], snap_lookup, cfg.paths["ob_state"],
        as_of=today, max_cycle_age_days=settings.max_cycle_age_days,
        symbols_filter=sym_filter, own_state=own,
    )
    active_cycles = [
        c for c in cycles
        if c["breakout_session"] < today_iso
        and not _cycle_handled(own, _cycle_key(c["symbol"], c["breakout_session"]))
        and not _sent(own, f"forming|{c['symbol']}|{today_iso}")
    ]

    forming_min = _parse_hhmm_min(settings.forming_after_ist)
    in_forming_window = bool(settings.forming_alerts) and (
        bool(getattr(args, "force", False))
        or (now_ist.hour * 60 + now_ist.minute >= forming_min)
    )
    s1_meta_today = own.get("stage1_scan") or {}
    poll_due = False
    if int(getattr(settings, "stage1_poll_minutes", 0) or 0) > 0 and s1_meta_today.get("last_scanned_at"):
        try:
            last_s1_dt = datetime.fromisoformat(str(s1_meta_today["last_scanned_at"]))
            if last_s1_dt.tzinfo is None:
                last_s1_dt = last_s1_dt.replace(tzinfo=IST)
            poll_due = (now_ist - last_s1_dt).total_seconds() >= int(settings.stage1_poll_minutes) * 60
        except ValueError:
            poll_due = False

    need_intraday_stage1 = (
        bool(settings.stage1_discover)
        and (in_forming_window or bool(getattr(args, "force", False)))
        and (
            bool(getattr(args, "force", False))
            or (
                str(s1_meta_today.get("completed_session") or "")[:10] != today_iso
                and (
                    str(s1_meta_today.get("intraday_session") or "")[:10] != today_iso
                    or poll_due
                )
            )
        )
        and _has_usable_stage1_snapshot(cfg, week_start_of(today).date().isoformat())
    )

    if not open_recs and not need_intraday_stage1 and (not in_forming_window or not active_cycles):
        if settings.forming_alerts and not in_forming_window:
            log.info(
                "intraday (%s): 0 open positions; %d active Stage-1 breakout(s) queued for >= %s IST pre-close forming window",
                now_ist.strftime("%H:%M IST"), len(active_cycles), settings.forming_after_ist,
            )
        else:
            log.info("intraday: 0 unsettled recent breakout cycles eligible on %s", today_iso)
        return 0

    client = _build_client(cfg, args.no_data)
    if client is None:
        return 0

    if need_intraday_stage1 and hasattr(client, "intraday_candles"):
        discover_stage1_breakouts(
            cfg, client, own, through_date=today, now_ist=now_ist,
            session_complete=False, symbols_filter=sym_filter,
        )

    # 1. Single bulk OHLC quote batch covering open positions + (if in pre-close window) active cycles
    sec_batches: dict[str, list[int]] = {}
    for r in open_recs:
        s_info = snap_lookup.get(str(r.get("symbol") or "").upper()) or {}
        sid_r = str(r.get("security_id") or s_info.get("security_id") or "")
        seg_r = str(r.get("exchange_segment") or s_info.get("exchange_segment") or "NSE_EQ")
        if sid_r.isdigit():
            sec_batches.setdefault(seg_r, []).append(int(sid_r))
    if in_forming_window:
        for c in active_cycles:
            if c["security_id"].isdigit() and int(c["security_id"]) not in sec_batches.get(c["exchange_segment"], []):
                sec_batches.setdefault(c["exchange_segment"], []).append(int(c["security_id"]))
    quotes_by_seg = client.ohlc(sec_batches) if sec_batches else {}

    # 2. Live Intraday Monitor for Open Positions (`own['open']`)
    live_msgs: list[str] = []
    live_keys: list[str] = []
    for rec in open_recs:
        sym = str(rec["symbol"]).upper()
        s_info = snap_lookup.get(sym) or {}
        sid = str(rec.get("security_id") or s_info.get("security_id") or "")
        seg = str(rec.get("exchange_segment") or s_info.get("exchange_segment") or "NSE_EQ")
        q = (quotes_by_seg.get(seg) or {}).get(sid)
        if not q and hasattr(client, "_fetch_yahoo_quote"):
            q = client._fetch_yahoo_quote(sym, seg)
        if not q:
            continue
        q_date = as_date(q.get("session_date"))
        if q_date is not None and q_date != today:
            continue
        ltp = float(q.get("last_price") or 0.0)
        if ltp <= 0:
            continue
        q_hi = max(float(q.get("high") or ltp), ltp)
        q_lo_raw = float(q.get("low") or ltp)
        q_lo = min(q_lo_raw if q_lo_raw > 0 else ltp, ltp)
        ent = float(rec["entry"])
        cur_sl = float(rec["cur_stop"])
        tp1_v = float(rec["tp1_price"]) if rec.get("tp1_price") else None
        st_lbl = "TP1_BANKED" if rec.get("leg1_hit") else (f"TP1@{tp1_v:.2f}" if tp1_v else "OPEN")
        log.info(
            "intraday open %s: LTP=%.2f (%+.2f%% vs %.2f) | Day H/L=%.2f/%.2f | cur_SL=%.2f | %s",
            sym, ltp, (ltp / ent - 1.0) * 100.0, ent, q_hi, q_lo, cur_sl, st_lbl,
        )
        if not settings.exit_alerts:
            continue
        ent_s = str(rec["entry_session"])[:10]
        if (
            not rec.get("leg1_hit")
            and tp1_v is not None
            and q_hi >= tp1_v
            and not _sent(own, f"tp1|{sym}|{ent_s}")
            and not _sent(own, f"tp1_live|{sym}|{ent_s}")
        ):
            live_msgs.append(format_intraday_tp1_alert(rec, q, today_iso))
            live_keys.append(f"tp1_live|{sym}|{ent_s}")
        if (
            q_lo <= cur_sl
            and not _sent(own, f"exit|{sym}|{ent_s}")
            and not _sent(own, f"sl_live|{sym}|{ent_s}|{today_iso}")
        ):
            live_msgs.append(format_intraday_stop_alert(rec, q, today_iso))
            live_keys.append(f"sl_live|{sym}|{ent_s}|{today_iso}")

    if not in_forming_window:
        if live_msgs and _send_alerts(tg, live_msgs) and not args.dry_run:
            now_iso = now_ist.isoformat(timespec="seconds")
            for k in live_keys:
                _mark(own, k, now_iso=now_iso)
            own["last_run"] = f"intraday {today_iso}"
            own["last_run_at"] = now_iso
            if _book_changed(before, own):
                save_state(own, state_path)
        log.info(
            "intraday (%s): monitored %d open position(s); %d active Stage-1 breakout(s) queued for >= %s IST pre-close forming window",
            now_ist.strftime("%H:%M IST"), len(open_recs), len(active_cycles), settings.forming_after_ist,
        )
        return 0

    # 3. Pre-Close Turn Forming Scan (`>= forming_after_ist`)
    params = PullbackParams.from_preset(settings.preset)
    params_no_breadth = PullbackParams(**{**params.__dict__, "min_market_breadth_pct": 0.0})
    from_d = today - timedelta(days=settings.lookback_days)

    prelim_hits: list[tuple[dict[str, Any], PullbackTrade, float, float]] = []
    for c in active_cycles:
        sym = c["symbol"]
        seg = c["exchange_segment"]
        sid = c["security_id"]
        q = (quotes_by_seg.get(seg) or {}).get(sid)
        if not q and hasattr(client, "_fetch_yahoo_quote"):
            q = client._fetch_yahoo_quote(sym, seg)
        if not q or float(q.get("last_price") or 0.0) <= 0:
            continue

        try:
            hist_df = client.daily_candles(sid, seg, from_d, today, symbol=sym)
        except Exception as exc:  # noqa: BLE001
            log.warning("%s: daily fetch failed (%s)", sym, exc)
            continue
        ndf = normalize_daily_df(hist_df, through=today)
        merged_df, pace_mult = _merge_live_quote_bar(ndf, q, today, now_ist)

        ev, _ = build_breakout_event(c, merged_df, cfg.strategy.len_short, cfg.strategy.len_long)
        if ev is None:
            continue
        feats = causal_daily_features(merged_df)
        tr = evaluate_pullback_event(ev, feats, params_no_breadth, capital=args.capital)
        if tr is None or tr.entry_session != today_iso:
            continue

        min_pb_low = compute_min_pb_low_for_trade(merged_df, ev, tr)
        raw_tvr = tr.turn_vol_ratio / max(pace_mult, 1.0)
        prelim_hits.append((c, tr, min_pb_low, raw_tvr))

    forming_msgs: list[str] = []
    forming_keys: list[str] = []
    if not prelim_hits:
        log.info("intraday: scanned %d active recent breakouts - 0 forming V2 turns today", len(active_cycles))
    else:
        breadth_pct = (
            resolve_market_breadth(
                client, snap_df, own, today,
                sample_size=settings.breadth_sample_size,
                min_mcap=cfg.strategy.min_mcap * (1.0 - cfg.strategy.mcap_margin_pct / 100.0),
            )
            if params.min_market_breadth_pct > 0
            else 100.0
        )
        if breadth_pct < params.min_market_breadth_pct:
            log.info(
                "intraday: %d symbol(s) formed turn candle but NSE breadth %.1f%% < %.1f%% gate",
                len(prelim_hits), breadth_pct, params.min_market_breadth_pct,
            )
        else:
            for _c, tr, min_pb_low, raw_tvr in prelim_hits:
                tr.market_breadth_pct = breadth_pct
                plan = plan_from_trade(tr, min_pb_low, params, args.capital, args.risk_pct)
                forming_msgs.append(format_entry_alert(plan, kind="forming", raw_vol_ratio=raw_tvr))
                forming_keys.append(f"forming|{tr.symbol}|{today_iso}")

    all_msgs = live_msgs + forming_msgs
    all_keys = live_keys + forming_keys
    if all_msgs:
        if not _send_alerts(tg, all_msgs):
            log.error("intraday: Telegram delivery failed - holding state commit for retry")
            return 1
        if not args.dry_run:
            now_iso = now_ist.isoformat(timespec="seconds")
            for k in all_keys:
                _mark(own, k, now_iso=now_iso)

    if not args.dry_run and _book_changed(before, own):
        own["last_run"] = f"intraday {today_iso}"
        own["last_run_at"] = now_ist.isoformat(timespec="seconds")
        save_state(own, state_path)
    return 0


def run_postclose(cfg, args, tg, state_path: Path) -> int:
    settings = alert_settings(cfg)
    now_ist = datetime.fromisoformat(args.now) if getattr(args, "now", None) else datetime.now(IST)
    if now_ist.tzinfo is None:
        now_ist = now_ist.replace(tzinfo=IST)
    as_of = as_date(args.today) or session_date(now_ist)
    as_of_iso = as_of.isoformat()

    own = load_json(state_path)
    before = json.loads(json.dumps(own))
    own.setdefault("sent", {})
    own.setdefault("cycles", {})
    own.setdefault("open", [])
    own.setdefault("closed", [])

    client = _build_client(cfg, args.no_data)
    params = PullbackParams.from_preset(settings.preset)
    params_no_breadth = PullbackParams(**{**params.__dict__, "min_market_breadth_pct": 0.0})
    from_d = as_of - timedelta(days=settings.lookback_days)

    snap_lookup, snap_df = _load_snapshot_lookup(cfg.paths["snapshot"], cfg.paths["mcap"])
    sym_filter = {s.strip().upper() for s in args.symbols.split(",") if s.strip()} if args.symbols else None

    msgs: list[str] = []
    daily_cache: dict[str, pd.DataFrame] = {}

    def _get_daily(sym: str, sid: str, seg: str) -> pd.DataFrame:
        if sym in daily_cache:
            return daily_cache[sym]
        if client is None:
            return pd.DataFrame()
        try:
            raw = client.daily_candles(sid, seg, from_d, as_of, symbol=sym)
            ndf = normalize_daily_df(raw, through=as_of)
            if (
                not ndf.empty
                and ndf["datetime"].iloc[-1].date() < as_of
                and 0 <= (now_ist.date() - as_of).days <= 5
                and hasattr(client, "intraday_candles")
            ):
                m5 = client.intraday_candles(
                    sid, seg,
                    datetime(as_of.year, as_of.month, as_of.day, 9, 15, tzinfo=IST),
                    datetime(as_of.year, as_of.month, as_of.day, 15, 35, tzinfo=IST),
                    interval=5, symbol=sym,
                )
                if m5 is not None and not m5.empty:
                    m5_dts = pd.to_datetime(m5["datetime"])
                    if getattr(m5_dts.dt, "tz", None) is not None:
                        m5_dts = m5_dts.dt.tz_convert(IST).dt.tz_localize(None)
                    m5_day = m5[m5_dts.dt.date == as_of].sort_values("datetime")
                    if not m5_day.empty and float(m5_day["volume"].sum()) > 0:
                        extra = pd.DataFrame([{
                            "datetime": pd.Timestamp(as_of),
                            "open": float(m5_day.iloc[0]["open"]),
                            "high": float(m5_day["high"].max()),
                            "low": float(m5_day["low"].min()),
                            "close": float(m5_day.iloc[-1]["close"]),
                            "volume": float(m5_day["volume"].sum()),
                        }])
                        ndf = normalize_daily_df(pd.concat([ndf, extra], ignore_index=True), through=as_of)
        except Exception as exc:  # noqa: BLE001
            log.warning("%s: daily fetch failed (%s)", sym, exc)
            ndf = pd.DataFrame()
        daily_cache[sym] = ndf
        return ndf

    # ---- STEP 1: Walk existing open trades in `own['open']` ----
    still_open: list[dict[str, Any]] = []
    for rec in own.get("open", []):
        sym = str(rec["symbol"]).upper()
        if sym_filter and sym not in sym_filter:
            still_open.append(rec)
            continue
        s_info = snap_lookup.get(sym) or {}
        sid = str(rec.get("security_id") or s_info.get("security_id") or "")
        seg = str(rec.get("exchange_segment") or s_info.get("exchange_segment") or "NSE_EQ")
        ndf = _get_daily(sym, sid, seg)
        if ndf.empty:
            still_open.append(rec)
            continue

        stepped = step_open_trade(rec, ndf, params, through=as_of)
        upd = stepped["updated"]
        for ev_item in stepped["events"]:
            if not settings.exit_alerts:
                continue
            ekind = ev_item["kind"]
            esess = ev_item["session"]
            if ekind == "tp1_hit":
                skey = f"tp1|{sym}|{rec['entry_session']}"
                if not _sent(own, skey):
                    msgs.append(format_tp1_alert(upd, esess))
                    _mark(own, skey, now_iso=now_ist.isoformat(timespec="seconds"))
            elif ekind == "chandelier_lock":
                skey = f"lock|{sym}|{rec['entry_session']}"
                if not _sent(own, skey):
                    msgs.append(format_chandelier_lock_alert(upd, esess))
                    _mark(own, skey, now_iso=now_ist.isoformat(timespec="seconds"))
            elif ekind == "closed":
                skey = f"exit|{sym}|{rec['entry_session']}"
                if not _sent(own, skey):
                    msgs.append(format_exit_alert(upd, ev_item["outcome"]))
                    _mark(own, skey, now_iso=now_ist.isoformat(timespec="seconds"))

        if stepped["status"] == "closed":
            own["closed"].append(upd)
        else:
            still_open.append(upd)
    own["open"] = still_open

    # ---- STEP 1b: Silent Stage-1 26W breakout discovery (no scan.yml needed) ----
    s1_done = str((own.get("stage1_scan") or {}).get("completed_session") or "")[:10]
    if (
        settings.stage1_discover
        and client is not None
        and hasattr(client, "intraday_candles")
        and (bool(getattr(args, "force", False)) or s1_done != as_of_iso)
    ):
        discover_stage1_breakouts(
            cfg, client, own, through_date=as_of, now_ist=now_ist,
            session_complete=True, symbols_filter=sym_filter,
        )

    # ---- STEP 2: Evaluate recent Stage-1 26W breakouts for new entries ----
    cycles = discover_cycles(
        cfg.paths["state"], snap_lookup, cfg.paths["ob_state"],
        as_of=as_of, max_cycle_age_days=settings.max_cycle_age_days,
        symbols_filter=sym_filter, own_state=own,
    )
    max_window_bars = max(params.entry_bars) + params.max_impulse_bars

    candidate_entries: list[tuple[dict[str, Any], pd.DataFrame, BreakoutEvent, PullbackTrade, int]] = []
    for c in cycles:
        sym = c["symbol"]
        ckey = _cycle_key(sym, c["breakout_session"])
        if _cycle_handled(own, ckey):
            continue
        ndf = _get_daily(sym, c["security_id"], c["exchange_segment"])
        if ndf.empty:
            continue
        ev, _ = build_breakout_event(c, ndf, cfg.strategy.len_short, cfg.strategy.len_long)
        if ev is None:
            continue

        bars_since_brk = (len(ndf) - 1) - ev.idx
        if bars_since_brk < min(params.entry_bars):
            continue  # Still in Candle +0 or +1 - wait for Candle +2/+3!

        feats = causal_daily_features(ndf)
        tr = evaluate_pullback_event(ev, feats, params_no_breadth, capital=args.capital)
        if tr is None:
            if bars_since_brk >= max_window_bars:
                # Past Candle +3 with no valid turn -> mark cycle permanently settled!
                _mark_cycle(own, ckey, f"expired|{ckey}", now_iso=now_ist.isoformat(timespec="seconds"))
            continue

        # Compute signal age in real trading bars on `ndf`
        dates_list = feats["dates"]
        ent_idx = dates_list.index(tr.entry_session)
        sig_age = (len(ndf) - 1) - ent_idx
        if sig_age > settings.catchup_sessions:
            # First-run safety: older than catchup_sessions -> mark silently, never spam
            _mark_cycle(own, ckey, f"stale|{sym}|{tr.entry_session}", now_iso=now_ist.isoformat(timespec="seconds"))
            continue

        candidate_entries.append((c, ndf, ev, tr, sig_age))

    if candidate_entries:
        # Compute breadth for each unique entry_session date among candidates
        breadth_by_session: dict[str, float] = {}
        for _c, _ndf, _ev, tr, _age in candidate_entries:
            es = tr.entry_session
            if es not in breadth_by_session:
                ed = as_date(es) or as_of
                breadth_by_session[es] = (
                    resolve_market_breadth(
                        client, snap_df, own, ed,
                        sample_size=settings.breadth_sample_size,
                        min_mcap=cfg.strategy.min_mcap * (1.0 - cfg.strategy.mcap_margin_pct / 100.0),
                    )
                    if params.min_market_breadth_pct > 0
                    else 100.0
                )

        open_ids = {(r["symbol"], r["entry_session"]) for r in own["open"]}
        for c, ndf, ev, tr, sig_age in candidate_entries:
            sym = c["symbol"]
            ckey = _cycle_key(sym, c["breakout_session"])
            b_pct = breadth_by_session[tr.entry_session]
            if b_pct < params.min_market_breadth_pct:
                _mark_cycle(own, ckey, f"breadth_reject|{sym}|{tr.entry_session}", now_iso=now_ist.isoformat(timespec="seconds"))
                continue

            tr.market_breadth_pct = b_pct
            min_pb_low = compute_min_pb_low_for_trade(ndf, ev, tr)
            plan = plan_from_trade(tr, min_pb_low, params, args.capital, args.risk_pct)

            base_rec: dict[str, Any] = {
                "symbol": sym,
                "security_id": c["security_id"],
                "exchange_segment": c["exchange_segment"],
                "breakout_session": tr.breakout_session,
                "entry_session": tr.entry_session,
                "candle_num": tr.candle_num,
                "level_26w": round(tr.level_26w, 4),
                "level_52w": round(tr.level_52w, 4),
                "entry": round(plan.entry, 4),
                "initial_stop": round(plan.stop, 4),
                "cur_stop": round(plan.stop, 4),
                "min_pb_low": round(min_pb_low, 4),
                "risk_pct": round(plan.stop_risk_pct, 4),
                "qty": plan.total_qty,
                "leg1_qty": plan.leg1_qty,
                "runner_qty": plan.runner_qty,
                "invested": round(plan.invested, 2),
                "tp1_price": round(plan.tp1_price, 4) if plan.tp1_price is not None else None,
                "chandelier_activate_price": round(plan.chandelier_activate_price, 4),
                "scale_out_weight": params.scale_out_weight,
                "scale_out_r": params.scale_out_r,
                "post_scale_stop_r": params.post_scale_stop_r,
                "chandelier_atr_mult": params.chandelier_atr_mult,
                "highest_high": round(plan.entry, 4),
                "mfe_pct": 0.0,
                "mae_pct": 0.0,
                "sessions_held": 0,
                "leg1_hit": False,
                "leg1_notified": False,
                "risk_free_notified": False,
                "last_checked": tr.entry_session,
                "status": "open",
            }

            note = ""
            if sig_age > 0:
                # Late catch-up: walk bars through `as_of` first so we never quote a dead trade
                walked = step_open_trade(base_rec, ndf, params, through=as_of)
                upd_rec = walked["updated"]
                if walked["status"] == "closed":
                    ex = upd_rec["exit"]
                    note = (
                        f"Catch-up ({sig_age}d after entry): already resolved via "
                        f"{ex['exit_reason']} on {ex['exit_session']} ({ex['net_pct']:+.2f}%)"
                    )
                    own["closed"].append(upd_rec)
                else:
                    if upd_rec.get("leg1_hit"):
                        note = (
                            f"Catch-up ({sig_age}d after entry): TP1 already hit on "
                            f"{upd_rec.get('leg1_session')}; active runner SL = {upd_rec['cur_stop']:.2f}"
                        )
                    else:
                        note = f"Catch-up ({sig_age}d after entry): still open (held {upd_rec['sessions_held']}d)"
                    if (sym, tr.entry_session) not in open_ids:
                        own["open"].append(upd_rec)
                        open_ids.add((sym, tr.entry_session))
            else:
                if (sym, tr.entry_session) not in open_ids:
                    own["open"].append(base_rec)
                    open_ids.add((sym, tr.entry_session))

            conf_key = f"confirm|{sym}|{tr.entry_session}"
            if settings.confirm_alerts and not _sent(own, conf_key):
                msgs.append(format_entry_alert(plan, kind="confirmed", catchup_note=note))
            _mark_cycle(own, ckey, conf_key, now_iso=now_ist.isoformat(timespec="seconds"))

    if msgs:
        if not _send_alerts(tg, msgs):
            log.error("postclose: Telegram delivery failed - holding state commit for retry")
            return 1

    if args.dry_run:
        log.info("postclose: dry-run complete - state not persisted")
        return 0

    own["last_run"] = f"postclose {as_of_iso}"
    own["last_run_at"] = now_ist.isoformat(timespec="seconds")
    if _book_changed(before, own):
        save_state(own, state_path)
    return 0


def run_explain(cfg, args, _tg, state_path: Path) -> int:
    settings = alert_settings(cfg)
    as_of = as_date(args.today) or session_date()
    own = load_json(state_path)
    snap_lookup, snap_df = _load_snapshot_lookup(cfg.paths["snapshot"], cfg.paths["mcap"])
    sym_filter = {s.strip().upper() for s in args.symbols.split(",") if s.strip()} if args.symbols else None
    cycles = discover_cycles(
        cfg.paths["state"], snap_lookup, cfg.paths["ob_state"],
        as_of=as_of, max_cycle_age_days=max(settings.max_cycle_age_days, 45),
        symbols_filter=sym_filter, own_state=own,
    )
    print(f"=== V2 PULLBACK ENTRY EXPLAIN (preset={settings.preset}, as_of={as_of}, cycles={len(cycles)}) ===")
    if not cycles:
        return 0

    client = _build_client(cfg, args.no_data)
    if client is None:
        print("No market data client (--no-data).")
        return 0

    params = PullbackParams.from_preset(settings.preset)
    breadth_pct = resolve_market_breadth(
        client, snap_df, dict(own), as_of,
        sample_size=min(settings.breadth_sample_size, 80),
        min_mcap=cfg.strategy.min_mcap * (1.0 - cfg.strategy.mcap_margin_pct / 100.0),
    )
    print(f"Live NSE Market Breadth (% > EMA50): {breadth_pct:.1f}% (gate >= {params.min_market_breadth_pct:.1f}%)\n")

    from_d = as_of - timedelta(days=settings.lookback_days)
    for c in cycles:
        sym = c["symbol"]
        ndf = normalize_daily_df(
            client.daily_candles(c["security_id"], c["exchange_segment"], from_d, as_of, symbol=sym),
            through=as_of,
        )
        ev, _ = build_breakout_event(c, ndf, cfg.strategy.len_short, cfg.strategy.len_long)
        if ev is None:
            print(f"[{sym}] breakout={c['breakout_session']}: insufficient daily bars")
            continue
        feats = causal_daily_features(ndf)
        b_map = {d: breadth_pct for d in feats["dates"]}
        lines: list[str] = []
        tr = evaluate_pullback_event(
            ev, feats, params, explain_log=lines, capital=args.capital, market_breadth_map=b_map
        )
        status = f"QUALIFIED @ {tr.entry_session} (Rs {tr.entry:.2f})" if tr else "no trigger"
        print(f"[{sym}] brk={ev.session} 26W={ev.level_26w:.2f} 52W={ev.level_52w:.2f} -> {status}")
        for ln in lines:
            print(f"  {ln}")
    return 0


def run_digest(cfg, _args, _tg, state_path: Path) -> int:
    own = load_json(state_path)
    open_list = own.get("open") or []
    closed_list = own.get("closed") or []
    b_cache = own.get("breadth_cache") or {}
    s1 = own.get("stage1_scan") or {}
    scan_upd = str((load_json(cfg.paths["state"]).get("updated_at") or ""))[:10]
    s1_sess = s1.get("completed_session") or s1.get("intraday_session") or scan_upd or "-"
    if s1.get("stale_snapshot_week"):
        s1_sess = f"STALE_SNAPSHOT({s1['stale_snapshot_week']})"
    print(
        f"V2 Pullback Entry Book — Open: {len(open_list)} | Closed: {len(closed_list)} | "
        f"Stage-1 Feeder: {s1_sess} ({len(own.get('stage1_breakouts') or {})} silent) | "
        f"Breadth Cache: {b_cache.get('pct_above_ema50', '-')}% ({b_cache.get('session', '-')})"
    )
    for r in open_list:
        tp1_flag = "TP1=YES" if r.get("leg1_hit") else f"TP1@{r.get('tp1_price') or '-'}"
        print(
            f"  OPEN   {r['symbol']:12s} entry={r['entry']:8.2f} ({r['entry_session']}, +{r['candle_num']}) | "
            f"cur_SL={r['cur_stop']:8.2f} | {tp1_flag} | MFE={r.get('mfe_pct', 0):+5.1f}% | "
            f"held={r.get('sessions_held', 0)}d"
        )
    for r in closed_list[-10:]:
        ex = r.get("exit") or {}
        print(
            f"  CLOSED {r['symbol']:12s} {ex.get('exit_reason', '?'):12s} on {ex.get('exit_session', '?')} | "
            f"net={float(ex.get('net_pct', 0)):+6.2f}% ({float(ex.get('r_multiple', 0)):+5.2f}R, "
            f"Rs {float(ex.get('net_pnl', 0)):+,.0f})"
        )
    return 0


# --------------------------------------------------------------------------- #
#  CLI Entrypoint
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--mode", choices=("postclose", "intraday", "explain", "digest"), default="postclose")
    ap.add_argument("--config", default=None, help="Optional path to config.yaml")
    ap.add_argument("--today", default=None, help="Override session date YYYY-MM-DD")
    ap.add_argument("--now", default=None, help="Override current IST timestamp ISO-8601")
    ap.add_argument("--symbols", default=None, help="Comma-separated symbol subset")
    ap.add_argument(
        "--capital", type=float,
        default=float(os.environ.get("STRATEGY_CAPITAL", "100000")),
        help="Reference capital in Rs (default STRATEGY_CAPITAL=100000)",
    )
    ap.add_argument(
        "--risk-pct", type=float,
        default=float(os.environ.get("STRATEGY_RISK_PCT", "1.25")),
        help="Portfolio risk %% per trade (default STRATEGY_RISK_PCT=1.25)",
    )
    ap.add_argument("--no-data", action="store_true", help="Skip market-data API calls")
    ap.add_argument("--dry-run", action="store_true", help="Log Telegram alerts without sending")
    ap.add_argument("--force", action="store_true", help="Run intraday scan even outside NSE market hours")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = load_config(args.config)
    settings = alert_settings(cfg)
    if not settings.enabled and args.mode in ("postclose", "intraday"):
        log.info("pullback_entry.enabled is false - nothing to do")
        return 0

    state_path = cfg.paths.get("pullback_state") or (
        Path(settings.state_file) if os.path.isabs(settings.state_file) else ROOT / settings.state_file
    )

    if args.dry_run:
        cfg.runtime.dry_run = True
    tg = build_telegram(cfg, dry_run=cfg.runtime.dry_run)
    if args.mode in ("postclose", "intraday") and getattr(tg, "dry_run", False) and not cfg.runtime.dry_run:
        log.error(
            "Telegram credentials are not configured for live delivery; "
            "pass --dry-run or configure TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID."
        )
        return 2

    if args.mode == "intraday":
        return run_intraday(cfg, args, tg, state_path)
    if args.mode == "explain":
        return run_explain(cfg, args, tg, state_path)
    if args.mode == "digest":
        return run_digest(cfg, args, tg, state_path)
    return run_postclose(cfg, args, tg, state_path)


if __name__ == "__main__":
    sys.exit(main())
