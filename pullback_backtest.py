#!/usr/bin/env python3
"""
Post-26W Breakout 2-3 Candle Small Pullback Backtest Engine.

Tests and measures the post-breakout continuation setup:
  1. A stock triggers a 26-week breakout under the live scanner's frozen weekly
     snapshot & 13-condition momentum gate (`strategy.build_snapshot` +
     `strategy.replay_week`, with the 26-week cycle lock), or under raw 26W
     weekly-close crosses (`--breakout-mode raw26w`).
  2. Immediately after the breakout (or optional 1-bar follow-through peak),
     price makes a shallow, low-volume 2-3 candle pullback that holds breakout
     structure near the 26W level.
  3. Entry triggers on the 2nd or 3rd candle after the breakout peak (`k in {2, 3}`):
       - `turn`       (default): 1-2 pullback candles followed on candle 2 or 3
                      by a bullish rejection/turn candle (`close > open`,
                      `CLV >= min_turn_clv`, dry pullback volume). Captures
                      setups such as WOCKPHARMA (breakout 2026-12-01 @ 2422.30,
                      2 red pullback bars Dec 2-3, bullish PDL-sweep turn bar on
                      3rd candle 2026-12-04 @ 2403.30 before Dec 7 rally to 2596).
       - `dip`        (control): enters blindly at the close of the 2nd or 3rd
                      consecutive pullback candle without waiting for a turn.
       - `high_break` (intraday stop-entry): enters on candle 2 or 3 when intraday
                      high breaks above the prior pullback candle's high.

POINT-IN-TIME & LIVE-RULE DISCIPLINE
------------------------------------
* Reuses `strategy.build_weekly_bars`, `strategy.build_snapshot`, and
  `strategy.replay_week` directly — never re-implements the weekly indicator
  maths or the 13-condition scanner gate.
* Uses an exact Stage-1 weekly-high prefilter (`week_high > entry_level`) before
  constructing snapshots, cutting runtime ~20x with zero signal difference.
* ATR(14) and Volume SMA(20) are strictly causal.
* Exits use a gap-aware, conservative bar walker (`walk_pullback_trade`):
  gaps through stop/target fill at the session open; a bar touching both stop
  and target resolves conservatively as a stop-loss; round-trip cost (0.22%)
  is deducted from every trade.
* Setup signals landing near the end of the dataset (where the exit has not yet
  resolved) are reported separately as ACTIVE / CENSORED setups rather than
  silently dropped or peeked ahead.

USAGE
-----
    python pullback_backtest.py --data-dir /tmp/eod2_data/daily
    python pullback_backtest.py --data-dir /tmp/eod2_data/daily --compare-matrix
    python pullback_backtest.py --data-dir /tmp/eod2_data/daily --explain WOCKPHARMA
    python pullback_backtest.py --source yahoo --symbols WOCKPHARMA,DRREDDY,CIPLA
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import Strategy, load_config
from mcap import load_table as load_mcap_table
from pullback_backtest_pdf import DEFAULT_CAPITAL, build_pullback_pdf
from strategy import build_snapshot, build_weekly_bars, replay_week, week_start_of

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("pullback_backtest")

HORIZONS = (1, 3, 5, 10, 20)


# --------------------------------------------------------------------------- #
#  Parameters & Data Structures
# --------------------------------------------------------------------------- #
@dataclass
class PullbackParams:
    """Configurable rules for the 2-3 candle post-26W-breakout pullback engine."""
    breakout_mode: str = "scanner"          # "scanner" (live scan.py gate) | "raw26w"
    entry_mode: str = "turn"                # "turn" | "dip" | "high_break"
    entry_bars: tuple[int, ...] = (2, 3)    # allowed candle offsets after peak (2nd or 3rd candle)
    max_impulse_bars: int = 0               # 0 = anchor to T+0 breakout candle; 1..2 = allow green extension

    # Pullback geometry & volume contraction
    hold_breakout_low: bool = True          # pullback low must stay >= breakout bar low
    max_pullback_atr: float = 1.6           # max (peak_high - min_pb_low) / ATR14
    max_undercut_level_pct: float = 4.0     # allow low up to X% below 26W level (absorbs PDL sweeps)
    max_pb_vol_ratio: float = 0.80          # avg pullback volume / breakout volume

    # Turn candle quality (used by entry_mode == "turn")
    require_green_turn: bool = True         # close[k] > open[k]
    min_turn_clv: float = 0.60              # (close - low) / (high - low) on turn bar
    require_reclaim_prev_close: bool = False
    max_chase_above_peak_pct: float = 3.0   # skip if turn close already > peak_high * (1 + X%)

    # Optional breakout-day conviction filters
    require_52w: bool = False               # require breakout near/above 52W high (within 2%)
    min_brk_rvol: float = 0.0               # min breakout day volume / 20d avg volume
    max_brk_ext_pct: float = 100.0          # cap overextended climax breakouts above 26W level

    # Risk / Exit structure
    stop_mode: str = "atr"                  # "atr" | "pb_low_atr" | "brk_low" | "pb_low" | "level_26w"
    stop_atr_mult: float = 2.0              # used when stop_mode == "atr" (entry - mult * ATR14)
    pb_low_atr_buffer: float = 0.5          # used when stop_mode == "pb_low_atr" (min_pb_low - buf * ATR14)
    level_stop_buffer_pct: float = 3.0      # used when stop_mode == "level_26w"
    max_risk_pct: float = 15.0              # skip setups with stop wider than X%

    target_mode: str = "rr"                 # "rr" | "swing_high" | "pct" | "trail_ema10" | "none"
    target_rr: float = 3.0                  # R-multiple target when target_mode == "rr"
    target_pct: float = 10.0                # % target when target_mode == "pct"
    breakeven_at_r: float = 0.0             # >0 moves stop to entry starting session AFTER +X*R reached
    time_stop_sessions: int = 90            # max trading sessions held
    round_trip_cost_pct: float = 0.22       # realistic NSE equity delivery round-trip cost


@dataclass
class BreakoutEvent:
    symbol: str
    idx: int
    session: str
    level_26w: float
    level_52w: float
    trigger: str
    brk_open: float
    brk_high: float
    brk_low: float
    brk_close: float
    brk_volume: float
    atr14: float
    vol_sma20: float
    brk_rvol: float
    mcap_cr: float | None = None


@dataclass
class PullbackTrade:
    symbol: str
    breakout_session: str
    entry_session: str
    candle_num: int                         # 2 = 2nd candle, 3 = 3rd candle after peak
    peak_offset: int
    entry_mode: str
    level_26w: float
    level_52w: float
    entry: float
    stop: float
    target: float | None
    risk_pct: float
    rr_planned: float | None
    pb_depth_pct: float
    pb_depth_atr: float
    pb_vol_ratio: float
    turn_clv: float
    brk_rvol: float
    is_52w: bool
    status: str                             # "closed" | "active" (open/censored at dataset end)
    exit_session: str | None = None
    exit_price: float | None = None
    exit_reason: str | None = None          # "target" | "target_gap" | "stop" | "stop_gap" | "both_stop" | "trail_close" | "time"
    sessions_held: int = 0
    gross_pct: float | None = None
    net_pct: float | None = None
    r_multiple: float | None = None
    mfe_pct: float = 0.0
    mae_pct: float = 0.0
    tp_pct: float | None = None
    vs_26w_low_pct: float = 0.0
    brk_day_ret: float = 0.0
    brk_close_pos: float = 0.0
    brk_ext_pct: float = 0.0
    turn_day_ret: float = 0.0
    atr14: float = 0.0
    atr_pct: float = 0.0
    mcap_cr: float | None = None
    capital: float = DEFAULT_CAPITAL
    qty: int = 0
    invested: float = 0.0
    gross_pnl: float | None = None
    net_pnl: float | None = None
    mfe_r: float = 0.0
    mae_r: float = 0.0
    sl_touched: str = "no"
    tp_touched: str = "no"
    fwd: dict[int, float] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
#  Causal Series Helpers (ATR14, VolSMA20, EMA10)
# --------------------------------------------------------------------------- #
def causal_daily_features(daily: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute strictly causal arrays (value at i uses only bars <= i, or < i for vol20)."""
    o = daily["open"].to_numpy(dtype=float)
    h = daily["high"].to_numpy(dtype=float)
    l = daily["low"].to_numpy(dtype=float)
    c = daily["close"].to_numpy(dtype=float)
    v = daily["volume"].to_numpy(dtype=float)
    n = len(c)
    tr = np.empty(n, dtype=float)
    if n:
        tr[0] = h[0] - l[0]
        if n > 1:
            tr[1:] = np.maximum(
                h[1:] - l[1:],
                np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])),
            )
    # Wilder's RMA(14) seeded by simple mean of first 14 bars where available
    atr14 = pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy(dtype=float)
    vol20 = pd.Series(v).rolling(20, min_periods=5).mean().shift(1).to_numpy(dtype=float)
    ema10 = pd.Series(c).ewm(span=10, adjust=False).mean().to_numpy(dtype=float)
    dates = [pd.Timestamp(ts).strftime("%Y-%m-%d") for ts in daily["datetime"]]
    return {
        "o": o, "h": h, "l": l, "c": c, "v": v,
        "atr14": atr14, "vol20": vol20, "ema10": ema10, "dates": dates,
    }


# --------------------------------------------------------------------------- #
#  Stage 1: Enumerate 26W Breakouts (Live Scanner Gate vs Raw 26W Cross)
# --------------------------------------------------------------------------- #
def enumerate_scanner_breakouts(
    symbol: str,
    daily: pd.DataFrame,
    strategy_cfg: Strategy,
    start_date: date,
    cooldown_weeks: int = 26,
    mcap: float | None = None,
    use_prefilter: bool = True,
) -> list[BreakoutEvent]:
    """
    Point-in-time replay of `scan.py` + `strategy.py` on daily candles.

    Uses `build_snapshot` (closed weekly bars strictly before each week) and
    `replay_week` (exact 13-condition evaluation + 26-week lockout). When
    `use_prefilter=True`, skips weeks whose weekly high never pierced the frozen
    trigger level — an exact zero-false-negative prefilter matching Stage 1 of
    `scan.py`.
    """
    if daily.empty:
        return []
    if strategy_cfg.use_mcap and mcap is not None:
        margin = 1.0 - float(getattr(strategy_cfg, "mcap_margin_pct", 0.0) or 0.0) / 100.0
        if not (mcap > strategy_cfg.min_mcap * margin):
            return []

    weekly = build_weekly_bars(daily)
    n_wk = len(weekly)
    need = max(
        strategy_cfg.len_long + 1,
        strategy_cfg.len_short + 2,
        strategy_cfg.ema_slow_len + strategy_cfg.ema_slow_back + 1,
        strategy_cfg.macd_slow + strategy_cfg.macd_sig,
        strategy_cfg.rsi_len + 3,
        strategy_cfg.vol_sma_len,
    )
    if n_wk <= need:
        return []

    feats = causal_daily_features(daily)
    d_ts = pd.to_datetime(daily["datetime"]).dt.tz_localize(None).dt.normalize()
    date_to_idx = {d_ts.iloc[i]: i for i in range(len(daily))}

    w_starts = weekly["week_start"].to_numpy()
    w_highs = weekly["high"].to_numpy(dtype=float)
    w_closes = weekly["close"].to_numpy(dtype=float)

    # Warm up cooldown locks starting 1 year before `start_date` so first cycle is genuine
    warmup_wk = week_start_of(start_date - timedelta(weeks=max(cooldown_weeks + 4, 30)))
    start_ts = pd.Timestamp(start_date)
    len_short = strategy_cfg.len_short
    trigger_kind = str(getattr(strategy_cfg, "trigger_level", "entry") or "entry").lower()

    events: list[BreakoutEvent] = []
    lock_until: pd.Timestamp | None = None

    for k in range(need, n_wk):
        wk = pd.Timestamp(w_starts[k])
        if wk < warmup_wk:
            continue

        if use_prefilter:
            lvl = (
                float(w_highs[k - len_short - 1:k - 1].max())
                if trigger_kind == "hi_short2"
                else float(w_highs[k - len_short:k].max())
            )
            if w_highs[k] <= lvl:
                continue
            if strategy_cfg.require_c11 and w_highs[k] <= strategy_cfg.min_price:
                continue
            if strategy_cfg.require_c03:
                hi_short2 = float(w_highs[k - len_short - 1:k - 1].max())
                if w_closes[k - 1] > hi_short2:
                    continue

        hist = daily[d_ts < wk]
        if hist.empty:
            continue
        snap = build_snapshot(symbol, "0", "NSE_EQ", hist, strategy_cfg, wk, mcap=mcap)
        if snap is None:
            continue

        wk_bars = daily[(d_ts >= wk) & (d_ts < wk + pd.Timedelta(days=7))]
        if wk_bars.empty:
            continue

        prev_close = float(hist.iloc[-1]["close"]) if lock_until is not None else None
        res = replay_week(
            snap, strategy_cfg, wk_bars,
            eligible_after=lock_until,
            previous_close=prev_close,
        )
        for sig in res.signals:
            sig_ts = pd.Timestamp(sig.bar_time)
            if sig_ts.tzinfo is not None:
                sig_ts = sig_ts.tz_localize(None)
            sig_day = sig_ts.normalize()
            if lock_until is not None and sig_day < lock_until:
                continue
            if cooldown_weeks > 0:
                lock_until = sig_day + pd.Timedelta(weeks=cooldown_weeks)
            if sig_day < start_ts:
                continue
            idx = date_to_idx.get(sig_day)
            if idx is None:
                continue
            v0 = feats["v"][idx]
            v20 = feats["vol20"][idx]
            rvol = v0 / v20 if (not np.isnan(v20) and v20 > 0) else 1.0
            events.append(BreakoutEvent(
                symbol=symbol,
                idx=idx,
                session=feats["dates"][idx],
                level_26w=float(sig.entry_level),
                level_52w=float(sig.level_52),
                trigger=sig.trigger,
                brk_open=float(feats["o"][idx]),
                brk_high=float(feats["h"][idx]),
                brk_low=float(feats["l"][idx]),
                brk_close=float(feats["c"][idx]),
                brk_volume=float(v0),
                atr14=float(feats["atr14"][idx]),
                vol_sma20=float(v20) if not np.isnan(v20) else float(v0),
                brk_rvol=float(rvol),
                mcap_cr=float(mcap) if mcap is not None else None,
            ))
    return events


def enumerate_raw26w_breakouts(
    symbol: str,
    daily: pd.DataFrame,
    strategy_cfg: Strategy,
    start_date: date,
    cooldown_weeks: int = 26,
    mcap: float | None = None,
) -> list[BreakoutEvent]:
    """
    Pure 26-week cross enumeration (without EMA/RSI/MACD gate), matching
    `ob_tap_scan.derive_26w_breakout` / `precision_ob_backtest.cycles`.
    """
    if daily.empty:
        return []
    if strategy_cfg.use_mcap and mcap is not None:
        margin = 1.0 - float(getattr(strategy_cfg, "mcap_margin_pct", 0.0) or 0.0) / 100.0
        if not (mcap > strategy_cfg.min_mcap * margin):
            return []

    weekly = build_weekly_bars(daily)
    len_short = strategy_cfg.len_short
    len_long = strategy_cfg.len_long
    if len(weekly) <= max(len_short, len_long):
        return []

    feats = causal_daily_features(daily)
    d_ts = pd.to_datetime(daily["datetime"]).dt.tz_localize(None).dt.normalize()
    w_starts = weekly["week_start"].to_numpy()
    w_highs = weekly["high"].to_numpy(dtype=float)
    w_closes = weekly["close"].to_numpy(dtype=float)
    start_ts = pd.Timestamp(start_date)

    events: list[BreakoutEvent] = []
    locked_from: int | None = None
    for k in range(max(len_short, len_long), len(weekly)):
        level_26 = float(w_highs[k - len_short:k].max())
        level_52 = float(w_highs[k - len_long:k].max())
        if level_26 <= 0 or w_closes[k] <= level_26:
            continue
        if locked_from is not None and k < locked_from + cooldown_weeks:
            continue
        locked_from = k
        wk = pd.Timestamp(w_starts[k])
        wk_indices = daily.index[(d_ts >= wk) & (d_ts < wk + pd.Timedelta(days=7))]
        cross_idx = next(
            (int(i) for i in wk_indices if feats["c"][int(i)] > level_26),
            None,
        )
        if cross_idx is None:
            continue
        if d_ts.iloc[cross_idx] < start_ts:
            continue
        if strategy_cfg.require_c11 and feats["c"][cross_idx] <= strategy_cfg.min_price:
            continue
        v0 = feats["v"][cross_idx]
        v20 = feats["vol20"][cross_idx]
        rvol = v0 / v20 if (not np.isnan(v20) and v20 > 0) else 1.0
        events.append(BreakoutEvent(
            symbol=symbol,
            idx=cross_idx,
            session=feats["dates"][cross_idx],
            level_26w=level_26,
            level_52w=level_52,
            trigger="raw26w",
            brk_open=float(feats["o"][cross_idx]),
            brk_high=float(feats["h"][cross_idx]),
            brk_low=float(feats["l"][cross_idx]),
            brk_close=float(feats["c"][cross_idx]),
            brk_volume=float(v0),
            atr14=float(feats["atr14"][cross_idx]),
            vol_sma20=float(v20) if not np.isnan(v20) else float(v0),
            brk_rvol=float(rvol),
            mcap_cr=float(mcap) if mcap is not None else None,
        ))
    return events


# --------------------------------------------------------------------------- #
#  Stage 2: 2nd / 3rd Candle Small Pullback Detector & Gap-Aware Walker
# --------------------------------------------------------------------------- #
def compute_stop(
    params: PullbackParams,
    entry_px: float,
    min_pb_low: float,
    brk_low: float,
    level_26w: float,
    atr_ref: float,
) -> float:
    mode = params.stop_mode
    if mode == "atr":
        return entry_px - params.stop_atr_mult * atr_ref
    if mode == "pb_low_atr":
        return min_pb_low - params.pb_low_atr_buffer * atr_ref
    if mode == "brk_low":
        return brk_low
    if mode == "pb_low":
        return min_pb_low * 0.995
    if mode == "level_26w":
        return level_26w * (1.0 - params.level_stop_buffer_pct / 100.0)
    raise ValueError(f"Unknown stop_mode: {mode}")


def compute_target(
    params: PullbackParams,
    entry_px: float,
    stop_px: float,
    swing_high: float,
) -> float | None:
    mode = params.target_mode
    risk = entry_px - stop_px
    if mode == "rr":
        return entry_px + params.target_rr * risk
    if mode == "swing_high":
        return swing_high if swing_high > entry_px else (entry_px + params.target_rr * risk)
    if mode == "pct":
        return entry_px * (1.0 + params.target_pct / 100.0)
    if mode in ("trail_ema10", "none"):
        return None
    raise ValueError(f"Unknown target_mode: {mode}")


def walk_pullback_trade(
    feats: dict[str, np.ndarray],
    entry_idx: int,
    entry_px: float,
    stop_px: float,
    target_px: float | None,
    params: PullbackParams,
) -> dict[str, Any] | None:
    """
    Walk bars strictly AFTER `entry_idx` (`entry_idx + 1` onwards).

    Fill priority (identical to `precision_ob_entry.resolve_bar`):
      1. Open gaps at/below stop   -> fills at open (`stop_gap`)
      2. Open gaps at/above target -> fills at open (`target_gap`)
      3. Both stop & target touched in the same session -> conservative loss at stop (`both_stop`)
      4. Low <= stop               -> fills at stop (`stop`)
      5. High >= target            -> fills at target (`target`)
      6. Optional EMA10 close trail (`trail_ema10` mode, after >= 2 sessions)
      7. Time stop at `time_stop_sessions` close (`time`)

    Returns None when the dataset ends before any exit triggers (`active` / censored).
    """
    o, h, l, c = feats["o"], feats["h"], feats["l"], feats["c"]
    ema10, dates = feats["ema10"], feats["dates"]
    n = len(c)
    if entry_idx + 1 >= n:
        return None

    mfe = 0.0
    mae = 0.0
    cur_stop = stop_px
    r_dist = entry_px - stop_px
    max_i = min(n, entry_idx + 1 + params.time_stop_sessions)

    for step, i in enumerate(range(entry_idx + 1, max_i), start=1):
        oi, hi, li, ci = float(o[i]), float(h[i]), float(l[i]), float(c[i])
        mfe = max(mfe, (hi / entry_px - 1.0) * 100.0)
        mae = min(mae, (li / entry_px - 1.0) * 100.0)

        if oi <= cur_stop:
            return {"exit_idx": i, "exit_session": dates[i], "exit_price": oi,
                    "exit_reason": "stop_gap", "sessions_held": step, "mfe": mfe, "mae": mae}
        if target_px is not None and oi >= target_px:
            return {"exit_idx": i, "exit_session": dates[i], "exit_price": oi,
                    "exit_reason": "target_gap", "sessions_held": step, "mfe": mfe, "mae": mae}

        hit_stop = li <= cur_stop
        hit_tgt = target_px is not None and hi >= target_px
        if hit_stop and hit_tgt:
            return {"exit_idx": i, "exit_session": dates[i], "exit_price": cur_stop,
                    "exit_reason": "both_stop", "sessions_held": step, "mfe": mfe, "mae": mae}
        if hit_stop:
            return {"exit_idx": i, "exit_session": dates[i], "exit_price": cur_stop,
                    "exit_reason": "stop", "sessions_held": step, "mfe": mfe, "mae": mae}
        if hit_tgt:
            return {"exit_idx": i, "exit_session": dates[i], "exit_price": target_px,
                    "exit_reason": "target", "sessions_held": step, "mfe": mfe, "mae": mae}
        if params.target_mode == "trail_ema10" and step >= 2 and ci < float(ema10[i]):
            return {"exit_idx": i, "exit_session": dates[i], "exit_price": ci,
                    "exit_reason": "trail_close", "sessions_held": step, "mfe": mfe, "mae": mae}
        if params.breakeven_at_r > 0.0 and r_dist > 0.0 and hi >= entry_px + params.breakeven_at_r * r_dist:
            cur_stop = max(cur_stop, entry_px)

    last_i = max_i - 1
    held = last_i - entry_idx
    if held < params.time_stop_sessions and last_i == n - 1:
        return None
    return {"exit_idx": last_i, "exit_session": dates[last_i], "exit_price": float(c[last_i]),
            "exit_reason": "time", "sessions_held": held, "mfe": mfe, "mae": mae}


def evaluate_pullback_event(
    ev: BreakoutEvent,
    feats: dict[str, np.ndarray],
    params: PullbackParams,
    explain_log: list[str] | None = None,
    capital: float = DEFAULT_CAPITAL,
) -> PullbackTrade | None:
    """
    Evaluate one 26W breakout cycle for a qualifying 2nd or 3rd candle small
    pullback entry. At most ONE trade is taken per 26W breakout cycle.
    """
    o, h, l, c, v, atr, dates = (
        feats["o"], feats["h"], feats["l"], feats["c"],
        feats["v"], feats["atr14"], feats["dates"],
    )
    n = len(c)
    i0 = ev.idx

    def note(msg: str) -> None:
        if explain_log is not None:
            explain_log.append(msg)

    is_52w = ev.brk_close > ev.level_52w or ev.level_26w >= ev.level_52w * 0.98
    if params.require_52w and not is_52w:
        note(f"[{ev.session}] REJECT breakout: 26W={ev.level_26w:.2f} below 52W={ev.level_52w:.2f}")
        return None

    # Optional 1..2 bar initial impulse peak extension before pullback starts
    peak_i = i0
    for step in range(1, params.max_impulse_bars + 1):
        j = i0 + step
        if j >= n:
            break
        if c[j] > c[j - 1] and h[j] >= h[j - 1] and c[j] >= o[j]:
            peak_i = j
        else:
            break

    v20 = ev.vol_sma20 if ev.vol_sma20 > 0 else max(ev.brk_volume, 1.0)
    peak_vol = max(float(v[i0]), float(v[peak_i]), 1.0)
    brk_rvol = peak_vol / v20
    if brk_rvol < params.min_brk_rvol:
        note(f"[{ev.session}] REJECT breakout: RVOL {brk_rvol:.2f}x < {params.min_brk_rvol:.2f}x")
        return None

    brk_ext = (float(c[peak_i]) / ev.level_26w - 1.0) * 100.0
    if brk_ext > params.max_brk_ext_pct:
        note(f"[{ev.session}] REJECT breakout: extended +{brk_ext:.1f}% > {params.max_brk_ext_pct:.1f}%")
        return None

    atr_ref = max(float(atr[peak_i]), 1e-6)
    peak_high = float(max(h[i0:peak_i + 1]))
    peak_close = float(c[peak_i])

    is_pb_bar = lambda j: (c[j] < o[j]) or (c[j] < c[j - 1])  # noqa: E731

    for candle_num in sorted(params.entry_bars):
        if candle_num < 1:
            continue
        k = peak_i + candle_num
        if k >= n:
            note(f"  candle +{candle_num}: pending (bar not yet in data)")
            continue

        if params.entry_mode in ("turn", "high_break"):
            pb_indices = list(range(peak_i + 1, k))
            if not pb_indices:
                continue
            if not all(is_pb_bar(j) for j in pb_indices):
                note(f"  candle +{candle_num} ({dates[k]}): skip — prior bar(s) not all pullback candles")
                continue
            if min(float(c[j]) for j in pb_indices) >= peak_close:
                note(f"  candle +{candle_num} ({dates[k]}): skip — no close pullback below peak {peak_close:.2f}")
                continue
        elif params.entry_mode == "dip":
            pb_indices = list(range(peak_i + 1, k + 1))
            if not all(is_pb_bar(j) for j in pb_indices):
                note(f"  candle +{candle_num} ({dates[k]}): skip — bar +{candle_num} is not a pullback candle")
                continue
            if float(c[k]) >= peak_close:
                continue
        else:
            raise ValueError(f"Unknown entry_mode: {params.entry_mode}")

        # Check pullback structure & depth through bar k (or k-1 before intraday stop trigger)
        depth_end = (k - 1) if params.entry_mode == "high_break" else k
        min_pb_low = float(min(l[peak_i + 1:depth_end + 1]))
        if params.entry_mode == "high_break":
            # Ensure intraday low on trigger bar also holds structure before/with entry
            min_pb_low_full = float(min(l[peak_i + 1:k + 1]))
        else:
            min_pb_low_full = min_pb_low

        if params.hold_breakout_low and min_pb_low_full < ev.brk_low:
            note(f"  candle +{candle_num} ({dates[k]}): REJECT — low {min_pb_low_full:.2f} broke breakout low {ev.brk_low:.2f}")
            continue

        vs_lvl_pct = (min_pb_low_full / ev.level_26w - 1.0) * 100.0
        if vs_lvl_pct < -params.max_undercut_level_pct:
            note(f"  candle +{candle_num} ({dates[k]}): REJECT — low {vs_lvl_pct:+.2f}% vs 26W level (< -{params.max_undercut_level_pct:.1f}%)")
            continue

        pb_depth_atr = (peak_high - min_pb_low_full) / atr_ref
        if pb_depth_atr > params.max_pullback_atr:
            note(f"  candle +{candle_num} ({dates[k]}): REJECT — pullback depth {pb_depth_atr:.2f} ATR > {params.max_pullback_atr:.2f} ATR")
            continue

        pb_vol_ratio = float(np.mean([v[j] for j in pb_indices])) / peak_vol
        if pb_vol_ratio > params.max_pb_vol_ratio:
            note(f"  candle +{candle_num} ({dates[k]}): REJECT — pullback vol ratio {pb_vol_ratio:.2f}x > {params.max_pb_vol_ratio:.2f}x")
            continue

        rng_k = max(float(h[k] - l[k]), 1e-9)
        clv_k = float(c[k] - l[k]) / rng_k

        # Entry mode trigger evaluation on bar k
        if params.entry_mode == "turn":
            if params.require_green_turn and not (c[k] > o[k]):
                note(f"  candle +{candle_num} ({dates[k]}): wait — red candle (O={o[k]:.2f}, C={c[k]:.2f}), no turn yet")
                continue
            if clv_k < params.min_turn_clv:
                note(f"  candle +{candle_num} ({dates[k]}): wait — CLV {clv_k:.2f} < {params.min_turn_clv:.2f}")
                continue
            if params.require_reclaim_prev_close and not (c[k] > c[k - 1]):
                note(f"  candle +{candle_num} ({dates[k]}): wait — close {c[k]:.2f} <= prev close {c[k-1]:.2f}")
                continue
            if c[k] > peak_high * (1.0 + params.max_chase_above_peak_pct / 100.0):
                note(f"  candle +{candle_num} ({dates[k]}): REJECT — close {c[k]:.2f} chased > +{params.max_chase_above_peak_pct:.1f}% above peak")
                continue
            entry_px = float(c[k])
        elif params.entry_mode == "dip":
            entry_px = float(c[k])
        else:  # high_break
            trig_px = float(h[k - 1])
            if float(h[k]) <= trig_px:
                note(f"  candle +{candle_num} ({dates[k]}): wait — high {h[k]:.2f} did not break prior high {trig_px:.2f}")
                continue
            entry_px = max(float(o[k]), trig_px)

        swing_high = float(max(h[i0:k + 1]))
        stop_px = compute_stop(params, entry_px, min_pb_low_full, ev.brk_low, ev.level_26w, atr_ref)
        if stop_px >= entry_px * 0.995:
            note(f"  candle +{candle_num} ({dates[k]}): REJECT — invalid stop {stop_px:.2f} >= entry {entry_px:.2f}")
            continue
        risk_pct = (entry_px - stop_px) / entry_px * 100.0
        if risk_pct > params.max_risk_pct:
            note(f"  candle +{candle_num} ({dates[k]}): REJECT — risk {risk_pct:.2f}% > max {params.max_risk_pct:.1f}%")
            continue

        target_px = compute_target(params, entry_px, stop_px, swing_high)
        tp_pct = ((target_px / entry_px - 1.0) * 100.0) if target_px is not None else None
        rr_planned = ((target_px - entry_px) / (entry_px - stop_px)) if target_px is not None else None
        pb_depth_pct = (peak_high - min_pb_low_full) / peak_high * 100.0

        prev_brk_c = float(c[i0 - 1]) if i0 > 0 else ev.brk_open
        brk_day_ret = (ev.brk_close / max(prev_brk_c, 1e-9) - 1.0) * 100.0
        brk_close_pos = (ev.brk_close - ev.brk_low) / max(ev.brk_high - ev.brk_low, 1e-9)
        turn_day_ret = (float(c[k]) / max(float(c[k - 1]), 1e-9) - 1.0) * 100.0 if k > 0 else 0.0
        atr_pct = atr_ref / max(entry_px, 1e-9) * 100.0
        qty = max(1, int(capital // max(entry_px, 1e-9)))
        invested = float(qty) * entry_px

        fwd: dict[int, float] = {}
        for hz in HORIZONS:
            if k + hz < n:
                fwd[hz] = (float(c[k + hz]) / entry_px - 1.0) * 100.0 - params.round_trip_cost_pct

        walk = walk_pullback_trade(feats, k, entry_px, stop_px, target_px, params)
        note(
            f"  candle +{candle_num} ({dates[k]}): ENTRY ({params.entry_mode}) @ {entry_px:.2f} | "
            f"SL={stop_px:.2f} (-{risk_pct:.2f}%) | "
            f"Tgt={f'{target_px:.2f}' if target_px else 'trail/time'} | "
            f"CLV={clv_k:.2f} | PB_Vol={pb_vol_ratio:.2f}x"
        )

        if walk is None:
            mfe_open = max([0.0] + [(float(h[j]) / entry_px - 1.0) * 100.0 for j in range(k + 1, n)])
            mae_open = min([0.0] + [(float(l[j]) / entry_px - 1.0) * 100.0 for j in range(k + 1, n)])
            return PullbackTrade(
                symbol=ev.symbol,
                breakout_session=ev.session,
                entry_session=dates[k],
                candle_num=candle_num,
                peak_offset=peak_i - i0,
                entry_mode=params.entry_mode,
                level_26w=ev.level_26w,
                level_52w=ev.level_52w,
                entry=entry_px,
                stop=stop_px,
                target=target_px,
                risk_pct=risk_pct,
                rr_planned=rr_planned,
                pb_depth_pct=pb_depth_pct,
                pb_depth_atr=pb_depth_atr,
                pb_vol_ratio=pb_vol_ratio,
                turn_clv=clv_k,
                brk_rvol=brk_rvol,
                is_52w=is_52w,
                status="active",
                sessions_held=max(0, n - 1 - k),
                mfe_pct=mfe_open,
                mae_pct=mae_open,
                tp_pct=tp_pct,
                vs_26w_low_pct=vs_lvl_pct,
                brk_day_ret=brk_day_ret,
                brk_close_pos=brk_close_pos,
                brk_ext_pct=brk_ext,
                turn_day_ret=turn_day_ret,
                atr14=atr_ref,
                atr_pct=atr_pct,
                mcap_cr=ev.mcap_cr,
                capital=capital,
                qty=qty,
                invested=invested,
                mfe_r=mfe_open / risk_pct if risk_pct > 0 else 0.0,
                mae_r=mae_open / risk_pct if risk_pct > 0 else 0.0,
                sl_touched="no",
                tp_touched="no",
                fwd=fwd,
            )

        gross = (walk["exit_price"] / entry_px - 1.0) * 100.0
        net = gross - params.round_trip_cost_pct
        ex_reason = str(walk["exit_reason"])
        return PullbackTrade(
            symbol=ev.symbol,
            breakout_session=ev.session,
            entry_session=dates[k],
            candle_num=candle_num,
            peak_offset=peak_i - i0,
            entry_mode=params.entry_mode,
            level_26w=ev.level_26w,
            level_52w=ev.level_52w,
            entry=entry_px,
            stop=stop_px,
            target=target_px,
            risk_pct=risk_pct,
            rr_planned=rr_planned,
            pb_depth_pct=pb_depth_pct,
            pb_depth_atr=pb_depth_atr,
            pb_vol_ratio=pb_vol_ratio,
            turn_clv=clv_k,
            brk_rvol=brk_rvol,
            is_52w=is_52w,
            status="closed",
            exit_session=walk["exit_session"],
            exit_price=walk["exit_price"],
            exit_reason=ex_reason,
            sessions_held=walk["sessions_held"],
            gross_pct=gross,
            net_pct=net,
            r_multiple=net / risk_pct if risk_pct > 0 else 0.0,
            mfe_pct=walk["mfe"],
            mae_pct=walk["mae"],
            tp_pct=tp_pct,
            vs_26w_low_pct=vs_lvl_pct,
            brk_day_ret=brk_day_ret,
            brk_close_pos=brk_close_pos,
            brk_ext_pct=brk_ext,
            turn_day_ret=turn_day_ret,
            atr14=atr_ref,
            atr_pct=atr_pct,
            mcap_cr=ev.mcap_cr,
            capital=capital,
            qty=qty,
            invested=invested,
            gross_pnl=invested * gross / 100.0,
            net_pnl=invested * net / 100.0,
            mfe_r=walk["mfe"] / risk_pct if risk_pct > 0 else 0.0,
            mae_r=walk["mae"] / risk_pct if risk_pct > 0 else 0.0,
            sl_touched="yes" if ex_reason in ("stop", "stop_gap", "both_stop") else "no",
            tp_touched="yes" if ex_reason in ("target", "target_gap") else "no",
            fwd=fwd,
        )
    return None


def backtest_symbol_pullback(
    symbol: str,
    daily: pd.DataFrame,
    strategy_cfg: Strategy,
    params: PullbackParams,
    start_date: date,
    cooldown_weeks: int = 26,
    mcap: float | None = None,
    capital: float = DEFAULT_CAPITAL,
) -> tuple[list[BreakoutEvent], list[PullbackTrade]]:
    """Run Stage 1 (26W breakout) + Stage 2 (2nd/3rd candle pullback) for one symbol."""
    if daily.empty:
        return [], []
    if params.breakout_mode == "scanner":
        events = enumerate_scanner_breakouts(
            symbol, daily, strategy_cfg, start_date,
            cooldown_weeks=cooldown_weeks, mcap=mcap,
        )
    elif params.breakout_mode == "raw26w":
        events = enumerate_raw26w_breakouts(
            symbol, daily, strategy_cfg, start_date,
            cooldown_weeks=cooldown_weeks, mcap=mcap,
        )
    else:
        raise ValueError(f"Unknown breakout_mode: {params.breakout_mode}")

    if not events:
        return [], []
    feats = causal_daily_features(daily)
    trades: list[PullbackTrade] = []
    for ev in events:
        tr = evaluate_pullback_event(ev, feats, params, capital=capital)
        if tr is not None:
            trades.append(tr)
    return events, trades


# --------------------------------------------------------------------------- #
#  Data Loaders (eod2 / bhavcopy CSVs & Yahoo Finance)
# --------------------------------------------------------------------------- #
def norm_key(sym: str) -> str:
    return re.sub(r"[^a-z0-9]", "", sym.lower())


def load_daily_csv(path: Path, since: str = "2019-06-01",
                   allowed_series: tuple[str, ...] | None = ("EQ", "BE")) -> pd.DataFrame | None:
    """Read either eod2 CSV (`Date,Open,High,Low,Close,Volume,Series`) or
    bhavcopy cache CSV (`datetime,open,high,low,close,volume`)."""
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    if df.empty:
        return None

    cols = {c.strip().lower(): c for c in df.columns}
    if "series" in cols and allowed_series is not None:
        last_series = str(df[cols["series"]].iloc[-1]).strip().upper()
        if last_series not in allowed_series:
            return None

    date_col = cols.get("date") or cols.get("datetime")
    if not date_col:
        return None
    req = ("open", "high", "low", "close")
    if not all(k in cols for k in req):
        return None

    out = pd.DataFrame({
        "datetime": pd.to_datetime(df[date_col].astype(str).str.slice(0, 10), errors="coerce"),
        "open": pd.to_numeric(df[cols["open"]], errors="coerce"),
        "high": pd.to_numeric(df[cols["high"]], errors="coerce"),
        "low": pd.to_numeric(df[cols["low"]], errors="coerce"),
        "close": pd.to_numeric(df[cols["close"]], errors="coerce"),
        "volume": pd.to_numeric(df[cols["volume"]], errors="coerce").fillna(0.0)
        if "volume" in cols else 0.0,
    }).dropna(subset=["datetime", "open", "high", "low", "close"])

    out = out[(out["high"] > 0) & (out["close"] > 0)]
    if since:
        out = out[out["datetime"] >= pd.Timestamp(since)]
    out = out.sort_values("datetime").drop_duplicates(subset=["datetime"], keep="last").reset_index(drop=True)
    return out if len(out) >= 260 else None


def load_yahoo_daily(symbol: str, years: int = 6) -> pd.DataFrame:
    import yfinance as yf
    ticker = symbol if "." in symbol else f"{symbol}.NS"
    hist = yf.Ticker(ticker).history(period=f"{max(years + 2, 4)}y", interval="1d", auto_adjust=True)
    if hist is None or hist.empty:
        return pd.DataFrame()
    hist = hist.reset_index()
    dt_col = "Date" if "Date" in hist.columns else hist.columns[0]
    df = pd.DataFrame({
        "datetime": pd.to_datetime(hist[dt_col]).dt.tz_localize(None).dt.normalize(),
        "open": hist["Open"].astype(float),
        "high": hist["High"].astype(float),
        "low": hist["Low"].astype(float),
        "close": hist["Close"].astype(float),
        "volume": hist["Volume"].fillna(0.0).astype(float),
    }).dropna().sort_values("datetime").reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
#  Multiprocessing Worker for Universe Scans
# --------------------------------------------------------------------------- #
_WORKER_CTX: dict[str, Any] = {}


def _init_worker(strategy_cfg: Strategy, params: PullbackParams, start_iso: str,
                 cooldown_weeks: int, since_iso: str,
                 series: tuple[str, ...] | None, mcaps: dict[str, float],
                 capital: float = DEFAULT_CAPITAL) -> None:
    _WORKER_CTX["strategy_cfg"] = strategy_cfg
    _WORKER_CTX["params"] = params
    _WORKER_CTX["start_date"] = date.fromisoformat(start_iso)
    _WORKER_CTX["cooldown_weeks"] = cooldown_weeks
    _WORKER_CTX["since_iso"] = since_iso
    _WORKER_CTX["series"] = series
    _WORKER_CTX["mcaps"] = mcaps
    _WORKER_CTX["capital"] = capital


def _scan_one_file(path_str: str) -> tuple[str, list[BreakoutEvent], list[PullbackTrade]]:
    path = Path(path_str)
    sym = path.stem.upper()
    strategy_cfg: Strategy = _WORKER_CTX["strategy_cfg"]
    mcaps: dict[str, float] = _WORKER_CTX["mcaps"]
    cap = mcaps.get(sym)
    if strategy_cfg.use_mcap and cap is not None:
        margin = 1.0 - float(getattr(strategy_cfg, "mcap_margin_pct", 0.0) or 0.0) / 100.0
        if not (cap > strategy_cfg.min_mcap * margin):
            return sym, [], []
    daily = load_daily_csv(path, since=_WORKER_CTX["since_iso"], allowed_series=_WORKER_CTX["series"])
    if daily is None:
        return sym, [], []
    events, trades = backtest_symbol_pullback(
        sym, daily, strategy_cfg, _WORKER_CTX["params"],
        _WORKER_CTX["start_date"], cooldown_weeks=_WORKER_CTX["cooldown_weeks"],
        mcap=cap, capital=float(_WORKER_CTX.get("capital", DEFAULT_CAPITAL)),
    )
    return sym, events, trades


# --------------------------------------------------------------------------- #
#  Analytics & Reporting
# --------------------------------------------------------------------------- #
def compute_metrics(trades: list[PullbackTrade]) -> dict[str, Any]:
    closed = [t for t in trades if t.status == "closed" and t.net_pct is not None]
    active = [t for t in trades if t.status == "active"]
    if not closed:
        return {"n_closed": 0, "n_active": len(active)}

    nets = [float(t.net_pct) for t in closed]
    grosses = [float(t.gross_pct) for t in closed if t.gross_pct is not None]
    rs = [float(t.r_multiple) for t in closed if t.r_multiple is not None]
    wins = [t for t in closed if (t.net_pct or 0.0) > 0.0]
    losses = [t for t in closed if (t.net_pct or 0.0) <= 0.0]

    gross_win_sum = sum(t.net_pct for t in wins if t.net_pct is not None)
    gross_loss_sum = abs(sum(t.net_pct for t in losses if t.net_pct is not None))
    pf = gross_win_sum / gross_loss_sum if gross_loss_sum > 0 else float("inf")

    by_year: dict[int, dict[str, Any]] = {}
    for t in closed:
        yr = int(t.entry_session[:4])
        by_year.setdefault(yr, []).append(t)
    year_stats = {}
    for yr in sorted(by_year):
        yt = by_year[yr]
        yn = [float(x.net_pct) for x in yt]
        yw = sum(1 for v in yn if v > 0)
        year_stats[yr] = {
            "n": len(yn),
            "win_rate": yw / len(yn) * 100.0,
            "expectancy": statistics.fmean(yn),
            "expectancy_r": statistics.fmean(float(x.r_multiple) for x in yt if x.r_multiple is not None),
        }

    is_nets = [float(t.net_pct) for t in closed if int(t.entry_session[:4]) <= 2023]
    oos_nets = [float(t.net_pct) for t in closed if int(t.entry_session[:4]) >= 2024]

    by_candle: dict[int, dict[str, Any]] = {}
    for k_num in sorted({t.candle_num for t in closed}):
        sub = [t for t in closed if t.candle_num == k_num]
        sn = [float(x.net_pct) for x in sub]
        by_candle[k_num] = {
            "n": len(sn),
            "win_rate": sum(1 for v in sn if v > 0) / len(sn) * 100.0,
            "expectancy": statistics.fmean(sn),
            "expectancy_r": statistics.fmean(float(x.r_multiple) for x in sub if x.r_multiple is not None),
        }

    fwd_stats = {}
    for hz in HORIZONS:
        vals = [t.fwd[hz] for t in trades if hz in t.fwd]
        if vals:
            fwd_stats[hz] = {
                "n": len(vals),
                "win_rate": sum(1 for v in vals if v > 0) / len(vals) * 100.0,
                "mean_net": statistics.fmean(vals),
                "median_net": statistics.median(vals),
            }

    reasons: dict[str, int] = {}
    for t in closed:
        r = t.exit_reason or "unknown"
        reasons[r] = reasons.get(r, 0) + 1

    return {
        "n_closed": len(closed),
        "n_active": len(active),
        "win_rate": len(wins) / len(closed) * 100.0,
        "avg_win_net": statistics.fmean(float(t.net_pct) for t in wins) if wins else 0.0,
        "avg_loss_net": statistics.fmean(float(t.net_pct) for t in losses) if losses else 0.0,
        "expectancy_net": statistics.fmean(nets),
        "expectancy_gross": statistics.fmean(grosses) if grosses else 0.0,
        "median_net": statistics.median(nets),
        "expectancy_r": statistics.fmean(rs) if rs else 0.0,
        "profit_factor": pf,
        "best_net": max(nets),
        "worst_net": min(nets),
        "median_sessions": statistics.median(t.sessions_held for t in closed),
        "avg_mfe": statistics.fmean(t.mfe_pct for t in closed),
        "avg_mae": statistics.fmean(t.mae_pct for t in closed),
        "avg_risk_pct": statistics.fmean(t.risk_pct for t in closed),
        "is_expectancy": statistics.fmean(is_nets) if is_nets else None,
        "is_n": len(is_nets),
        "oos_expectancy": statistics.fmean(oos_nets) if oos_nets else None,
        "oos_n": len(oos_nets),
        "by_year": year_stats,
        "by_candle": by_candle,
        "fwd": fwd_stats,
        "reasons": reasons,
    }


def print_report(
    params: PullbackParams,
    n_symbols: int,
    n_events: int,
    trades: list[PullbackTrade],
    show_trades: int = 20,
) -> None:
    m = compute_metrics(trades)
    print(f"\n{'=' * 88}")
    print("  POST-26W BREAKOUT · 2-3 CANDLE SMALL PULLBACK BACKTEST REPORT")
    print(f"{'=' * 88}")
    print(
        f"  Breakout gate : {params.breakout_mode} | Entry mode: {params.entry_mode} "
        f"(candles {list(params.entry_bars)}, impulse_ext<={params.max_impulse_bars})"
    )
    print(
        f"  Pullback rule : depth<={params.max_pullback_atr}xATR, undercut_26W>=-{params.max_undercut_level_pct}%, "
        f"vol_ratio<={params.max_pb_vol_ratio}x, hold_brk_low={params.hold_breakout_low}"
    )
    if params.entry_mode == "turn":
        print(
            f"  Turn filter   : green={params.require_green_turn}, CLV>={params.min_turn_clv:.2f}, "
            f"52W_only={params.require_52w}, min_brk_rvol={params.min_brk_rvol:.1f}x"
        )
    print(
        f"  Exit & Costs  : stop={params.stop_mode} (ATR*{params.stop_atr_mult}) | "
        f"target={params.target_mode} ({params.target_rr}R) | "
        f"time_stop={params.time_stop_sessions}d | cost={params.round_trip_cost_pct:.2f}%"
    )
    print("-" * 88)
    print(f"  Symbols scanned              : {n_symbols:,}")
    print(f"  26W breakout cycles          : {n_events:,}")
    print(
        f"  Qualifying 2-3 bar pullbacks : {len(trades):,} "
        f"({len(trades) / n_events * 100:.1f}% of breakouts)"
        if n_events else f"  Qualifying 2-3 bar pullbacks : {len(trades):,}"
    )
    print(f"    .. Resolved (closed)       : {m['n_closed']:,}")
    print(f"    .. Active / open at cutoff : {m['n_active']:,}")

    if m["n_closed"] > 0:
        pf_txt = f"{m['profit_factor']:.2f}" if math.isfinite(m["profit_factor"]) else "inf"
        print(f"\n  HEADLINE PERFORMANCE (n = {m['n_closed']:,}, net of {params.round_trip_cost_pct:.2f}% cost)")
        print(f"    Win rate         : {m['win_rate']:.1f}%")
        print(f"    Avg win / loss   : {m['avg_win_net']:+.2f}%  /  {m['avg_loss_net']:+.2f}%")
        print(f"    Expectancy (net) : {m['expectancy_net']:+.2f}% per trade  ({m['expectancy_r']:+.2f}R)")
        print(f"    Median net       : {m['median_net']:+.2f}%  |  Avg risk (1R): {m['avg_risk_pct']:.2f}%")
        print(f"    Profit factor    : {pf_txt}  |  Median hold: {m['median_sessions']:.0f} sessions")
        print(f"    Best / Worst     : {m['best_net']:+.2f}%  /  {m['worst_net']:+.2f}%")
        print(f"    Avg MFE / MAE    : {m['avg_mfe']:+.2f}%  /  {m['avg_mae']:+.2f}%")
        if m["is_expectancy"] is not None and m["oos_expectancy"] is not None:
            print(
                f"    IS (<=2023)      : {m['is_expectancy']:+.2f}% (n={m['is_n']})  |  "
                f"OOS (>=2024): {m['oos_expectancy']:+.2f}% (n={m['oos_n']})"
            )

        print("\n  BY PULLBACK CANDLE NUMBER")
        for k_num, cs in m["by_candle"].items():
            print(
                f"    Candle +{k_num} : n={cs['n']:<4d}  win={cs['win_rate']:5.1f}%  "
                f"exp={cs['expectancy']:+6.2f}%  ({cs['expectancy_r']:+5.2f}R)"
            )

        print("\n  YEAR-BY-YEAR STABILITY")
        for yr, ys in m["by_year"].items():
            print(
                f"    {yr} : n={ys['n']:<4d}  win={ys['win_rate']:5.1f}%  "
                f"exp={ys['expectancy']:+6.2f}%  ({ys['expectancy_r']:+5.2f}R)"
            )

        if m["fwd"]:
            print("\n  FIXED-HORIZON FORWARD RETURNS (exit-agnostic signal check, net)")
            for hz, fs in m["fwd"].items():
                print(
                    f"    +{hz:>2d}d : n={fs['n']:<4d}  win={fs['win_rate']:5.1f}%  "
                    f"mean={fs['mean_net']:+6.2f}%  median={fs['median_net']:+6.2f}%"
                )

        print("\n  EXIT REASONS:", ", ".join(f"{k}={v}" for k, v in sorted(m["reasons"].items())))

    active = [t for t in trades if t.status == "active"]
    if active:
        print(f"\n  ACTIVE / RECENT SETUPS AT DATASET CUTOFF ({len(active)}):")
        for t in sorted(active, key=lambda x: (x.entry_session, x.symbol))[-15:]:
            tgt_s = f"{t.target:.2f}" if t.target else "trail"
            print(
                f"    {t.symbol:<12s} brk={t.breakout_session}  entry={t.entry_session} (candle +{t.candle_num})  "
                f"px={t.entry:8.2f}  SL={t.stop:8.2f} (-{t.risk_pct:.1f}%)  Tgt={tgt_s:>8s}  CLV={t.turn_clv:.2f}"
            )

    closed = sorted(
        [t for t in trades if t.status == "closed"],
        key=lambda x: (x.entry_session, x.symbol),
    )
    if show_trades > 0 and closed:
        tail = closed[-show_trades:]
        print(f"\n  RECENT CLOSED TRADES (last {len(tail)} of {len(closed)}):")
        print(
            f"  {'Symbol':<12s}{'Breakout':<12s}{'EntryDate':<12s}{'Bar':>4s}"
            f"{'Entry':>9s}{'Stop':>9s}{'Exit':>9s}{'Reason':>11s}{'Net%':>8s}{'R':>7s}"
        )
        print("  " + "-" * 93)
        for t in tail:
            print(
                f"  {t.symbol:<12s}{t.breakout_session:<12s}{t.entry_session:<12s}"
                f"  +{t.candle_num:<1d}{t.entry:9.2f}{t.stop:9.2f}"
                f"{(t.exit_price or 0.0):9.2f}{(t.exit_reason or ''):>11s}"
                f"{(t.net_pct or 0.0):+7.2f}%{(t.r_multiple or 0.0):+6.2f}R"
            )
    print(f"{'=' * 88}\n")


def run_explain_symbol(
    symbol: str,
    daily: pd.DataFrame,
    strategy_cfg: Strategy,
    params: PullbackParams,
    start_date: date,
    cooldown_weeks: int,
    mcap: float | None,
) -> None:
    events = (
        enumerate_scanner_breakouts(symbol, daily, strategy_cfg, start_date, cooldown_weeks, mcap)
        if params.breakout_mode == "scanner"
        else enumerate_raw26w_breakouts(symbol, daily, strategy_cfg, start_date, cooldown_weeks, mcap)
    )
    feats = causal_daily_features(daily)
    print(f"\n{'=' * 84}")
    print(f"  EXPLAIN: {symbol}  ({len(events)} 26W breakout cycle(s) since {start_date})")
    print(f"{'=' * 84}")
    for ev in events:
        print(
            f"\n  Cycle {ev.session} | 26W={ev.level_26w:.2f} | 52W={ev.level_52w:.2f} | "
            f"Brk OHLC=({ev.brk_open:.1f}, {ev.brk_high:.1f}, {ev.brk_low:.1f}, {ev.brk_close:.1f}) | "
            f"RVOL={ev.brk_rvol:.2f}x | ATR14={ev.atr14:.2f}"
        )
        for step in range(0, min(6, len(daily) - ev.idx)):
            j = ev.idx + step
            rng = max(feats["h"][j] - feats["l"][j], 1e-9)
            clv = (feats["c"][j] - feats["l"][j]) / rng
            tag = "GRN" if feats["c"][j] >= feats["o"][j] else "RED"
            v_rat = feats["v"][j] / max(ev.brk_volume, 1.0)
            print(
                f"    T+{step} {feats['dates'][j]} {tag} "
                f"O={feats['o'][j]:8.2f} H={feats['h'][j]:8.2f} "
                f"L={feats['l'][j]:8.2f} C={feats['c'][j]:8.2f} "
                f"CLV={clv:.2f} V/V0={v_rat:.2f}"
            )
        notes: list[str] = []
        tr = evaluate_pullback_event(ev, feats, params, explain_log=notes)
        for line in notes:
            print(f"    -> {line}")
        if tr is not None:
            if tr.status == "active":
                tgt_txt = f"{tr.target:.2f}" if tr.target is not None else "trail"
                print(
                    f"    => ACTIVE SIGNAL on {tr.entry_session} (candle +{tr.candle_num}) @ {tr.entry:.2f} | "
                    f"SL={tr.stop:.2f} (-{tr.risk_pct:.2f}%) | Tgt={tgt_txt}"
                )
            else:
                print(
                    f"    => TRADE RESOLVED on {tr.exit_session} ({tr.exit_reason}) @ {tr.exit_price:.2f} | "
                    f"Net={tr.net_pct:+.2f}% ({tr.r_multiple:+.2f}R) in {tr.sessions_held}d"
                )


def trades_to_dataframe(trades: list[PullbackTrade]) -> pd.DataFrame:
    """Convert PullbackTrade objects into a flat DataFrame (with forward horizon columns)."""
    rows_out: list[dict[str, Any]] = []
    for t in trades:
        d = asdict(t)
        fwd = d.pop("fwd", {})
        for hz in HORIZONS:
            d[f"fwd_{hz}d_net_pct"] = fwd.get(hz)
        rows_out.append(d)
    return pd.DataFrame(rows_out)


def export_trades_csv(
    trades: list[PullbackTrade],
    out_path: Path,
    params_meta: dict[str, Any] | None = None,
    summary_meta: dict[str, Any] | None = None,
    optimization_grids: dict[str, list[dict[str, Any]]] | None = None,
) -> Path:
    """Write full trade register CSV and a JSON sidecar so standalone PDF builds preserve exact grids."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = trades_to_dataframe(trades)
    df.to_csv(out_path, index=False)
    if params_meta is not None or optimization_grids is not None:
        meta_path = out_path.with_suffix(".meta.json")
        payload = {
            "params": params_meta or {},
            "summary": summary_meta or {},
            "optimization_grids": optimization_grids or {},
        }
        meta_path.write_text(json.dumps(payload, indent=2, default=str))
    return out_path


def _ablation_configs(base_params: PullbackParams) -> list[tuple[str, PullbackParams]]:
    clean_base = {
        **asdict(base_params),
        "require_52w": False,
        "min_brk_rvol": 0.0,
        "target_mode": "rr",
        "target_rr": 3.0,
        "breakeven_at_r": 0.0,
    }
    return [
        (
            "1. Blind Dip Close (k=2,3) | SL=PB_Low | 3R",
            PullbackParams(**{**clean_base, "entry_mode": "dip", "stop_mode": "pb_low"}),
        ),
        (
            "2. Intraday PrevHigh Break (k=2,3) | SL=PB_Low-0.5ATR | 3R",
            PullbackParams(**{**clean_base, "entry_mode": "high_break", "stop_mode": "pb_low_atr"}),
        ),
        (
            "3. Turn Candle (k=2,3) | SL=PB_Low-0.5ATR | 3R",
            PullbackParams(**{**clean_base, "entry_mode": "turn", "stop_mode": "pb_low_atr"}),
        ),
        (
            "4. Turn Candle (k=2,3) | SL=Breakout Bar Low | 3R",
            PullbackParams(**{**clean_base, "entry_mode": "turn", "stop_mode": "brk_low"}),
        ),
        (
            "5. Turn Candle (k=2,3) | SL=Entry-2.0*ATR | 3R [Base]",
            PullbackParams(**{**clean_base, "entry_mode": "turn", "stop_mode": "atr", "stop_atr_mult": 2.0}),
        ),
        (
            "6. Turn (k=2,3) + BrkRVOL>=1.5 | SL=Entry-2ATR | 3R",
            PullbackParams(**{**clean_base, "entry_mode": "turn", "min_brk_rvol": 1.5, "stop_mode": "atr", "stop_atr_mult": 2.0}),
        ),
        (
            "7. Turn (k=2,3) + 52W High | SL=Entry-2ATR | 3R",
            PullbackParams(**{**clean_base, "entry_mode": "turn", "require_52w": True, "stop_mode": "atr", "stop_atr_mult": 2.0}),
        ),
        (
            "8. Turn (k=2,3) + 52W + BrkRVOL>=1.5 | SL=Entry-2ATR | 3R",
            PullbackParams(**{**clean_base, "entry_mode": "turn", "require_52w": True, "min_brk_rvol": 1.5, "stop_mode": "atr", "stop_atr_mult": 2.0}),
        ),
        (
            "9. Turn (k=2,3) + 52W + BrkRVOL>=2.0 | SL=Entry-2ATR | 3R",
            PullbackParams(**{**clean_base, "entry_mode": "turn", "require_52w": True, "min_brk_rvol": 2.0, "stop_mode": "atr", "stop_atr_mult": 2.0}),
        ),
    ]


def _grid_summary_row(label: str, trades: list[PullbackTrade]) -> dict[str, Any]:
    m = compute_metrics(trades)
    closed = [t for t in trades if t.status == "closed" and t.net_pct is not None]
    if not closed or m["n_closed"] == 0:
        return {"label": label, "n_closed": 0, "n_active": m.get("n_active", 0)}
    aw = float(m["avg_win_net"])
    al = abs(float(m["avg_loss_net"]))
    payoff = aw / al if al > 0 else (float("inf") if aw > 0 else 0.0)
    be_wr = (1.0 / (1.0 + payoff) * 100.0) if (math.isfinite(payoff) and payoff > 0) else (0.0 if math.isinf(payoff) else 100.0)
    win_r = float(m["win_rate"])
    tp_hits = sum(1 for t in closed if t.tp_touched == "yes")
    sl_hits = sum(1 for t in closed if t.sl_touched == "yes")
    tps = [float(t.tp_pct) for t in closed if t.tp_pct is not None]
    return {
        "label": label,
        "n_closed": int(m["n_closed"]),
        "n_active": int(m["n_active"]),
        "win_rate": win_r,
        "be_win_rate": be_wr,
        "edge_pts": win_r - be_wr,
        "expectancy_net": float(m["expectancy_net"]),
        "expectancy_r": float(m["expectancy_r"]),
        "median_net": float(m["median_net"]),
        "avg_win": aw,
        "avg_loss": float(m["avg_loss_net"]),
        "payoff": payoff,
        "profit_factor": float(m["profit_factor"]),
        "tp_hit_pct": tp_hits / len(closed) * 100.0,
        "sl_hit_pct": sl_hits / len(closed) * 100.0,
        "avg_risk_pct": float(m["avg_risk_pct"]),
        "avg_tp_pct": statistics.fmean(tps) if tps else None,
        "median_hold": float(m["median_sessions"]),
        "is_exp": m["is_expectancy"],
        "oos_exp": m["oos_expectancy"],
    }


def compute_optimization_grids(
    events_by_sym: list[tuple[str, pd.DataFrame, list[BreakoutEvent]]],
    base_params: PullbackParams,
    capital: float = DEFAULT_CAPITAL,
) -> dict[str, list[dict[str, Any]]]:
    """
    Run exact bar-by-bar walk simulations across Ablation, Take-Profit (TP),
    Stop-Loss (SL), Breakeven, and Candle-Timing grids on the same BreakoutEvents.
    """
    if not events_by_sym:
        return {}

    feats_cache = {sym: causal_daily_features(df) for sym, df, _ in events_by_sym}
    base_d = asdict(base_params)

    def _eval_cfg(lbl: str, p: PullbackParams) -> dict[str, Any]:
        trs: list[PullbackTrade] = []
        for sym, _, evs in events_by_sym:
            feats = feats_cache[sym]
            for ev in evs:
                t = evaluate_pullback_event(ev, feats, p, capital=capital)
                if t is not None:
                    trs.append(t)
        return _grid_summary_row(lbl, trs)

    ablation_rows = [_eval_cfg(lbl, p) for lbl, p in _ablation_configs(base_params)]

    tp_specs: list[tuple[str, PullbackParams]] = [
        *(
            (f"TP = {rr:.1f}R (RR Target)", PullbackParams(**{**base_d, "target_mode": "rr", "target_rr": rr}))
            for rr in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
        ),
        *(
            (f"TP = +{pct:.0f}% Fixed", PullbackParams(**{**base_d, "target_mode": "pct", "target_pct": pct}))
            for pct in (6.0, 10.0, 15.0, 20.0, 25.0)
        ),
        ("TP = Prior Swing High", PullbackParams(**{**base_d, "target_mode": "swing_high"})),
        ("TP = EMA10 Close Trail", PullbackParams(**{**base_d, "target_mode": "trail_ema10"})),
        ("TP = None (Time Stop Hold)", PullbackParams(**{**base_d, "target_mode": "none"})),
    ]
    tp_rows = [_eval_cfg(lbl, p) for lbl, p in tp_specs]

    sl_specs: list[tuple[str, PullbackParams]] = [
        *(
            (f"SL = Entry - {m:.1f}x ATR14", PullbackParams(**{**base_d, "stop_mode": "atr", "stop_atr_mult": m}))
            for m in (1.0, 1.5, 2.0, 2.5, 3.0)
        ),
        ("SL = Pullback Low (-0.5%)", PullbackParams(**{**base_d, "stop_mode": "pb_low"})),
        ("SL = Pullback Low - 0.5x ATR", PullbackParams(**{**base_d, "stop_mode": "pb_low_atr", "pb_low_atr_buffer": 0.5})),
        ("SL = Pullback Low - 1.0x ATR", PullbackParams(**{**base_d, "stop_mode": "pb_low_atr", "pb_low_atr_buffer": 1.0})),
        ("SL = Breakout Candle Low", PullbackParams(**{**base_d, "stop_mode": "brk_low"})),
        ("SL = 26W Level - 3.0%", PullbackParams(**{**base_d, "stop_mode": "level_26w", "level_stop_buffer_pct": 3.0})),
    ]
    sl_rows = [_eval_cfg(lbl, p) for lbl, p in sl_specs]

    be_specs: list[tuple[str, PullbackParams]] = [
        ("No Breakeven (Fixed SL)", PullbackParams(**{**base_d, "breakeven_at_r": 0.0})),
        ("Move SL to Entry @ +1.0R", PullbackParams(**{**base_d, "breakeven_at_r": 1.0})),
        ("Move SL to Entry @ +1.5R", PullbackParams(**{**base_d, "breakeven_at_r": 1.5})),
        ("Move SL to Entry @ +2.0R", PullbackParams(**{**base_d, "breakeven_at_r": 2.0})),
        ("Move SL to Entry @ +2.5R", PullbackParams(**{**base_d, "breakeven_at_r": 2.5})),
    ]
    be_rows = [_eval_cfg(lbl, p) for lbl, p in be_specs]

    candle_specs: list[tuple[str, PullbackParams]] = [
        ("Candle +2 Only (1st PB + Turn)", PullbackParams(**{**base_d, "entry_bars": (2,), "max_impulse_bars": 0})),
        ("Candle +3 Only (2 PB + Turn)", PullbackParams(**{**base_d, "entry_bars": (3,), "max_impulse_bars": 0})),
        ("Candles +2, +3 (Default)", PullbackParams(**{**base_d, "entry_bars": (2, 3), "max_impulse_bars": 0})),
        ("Candles +2, +3, +4", PullbackParams(**{**base_d, "entry_bars": (2, 3, 4), "max_impulse_bars": 0})),
        ("Candles +2, +3 (Impulse Ext <= 1d)", PullbackParams(**{**base_d, "entry_bars": (2, 3), "max_impulse_bars": 1})),
    ]
    candle_rows = [_eval_cfg(lbl, p) for lbl, p in candle_specs]

    return {
        "ablation": ablation_rows,
        "tp_grid": tp_rows,
        "sl_grid": sl_rows,
        "be_grid": be_rows,
        "candle_grid": candle_rows,
    }


def run_comparison_matrix(
    events_by_sym: list[tuple[str, pd.DataFrame, list[BreakoutEvent]]],
    base_params: PullbackParams,
) -> list[dict[str, Any]]:
    """Evaluate key Entry x Stop x Conviction variants on the exact same breakout cycles."""
    configs = _ablation_configs(base_params)

    print(f"\n{'=' * 108}")
    print("  ABLATION MATRIX (SAME 26W BREAKOUT CYCLES, NET OF 0.22% COST, GAP-AWARE CONSERVATIVE FILLS)")
    print(f"{'=' * 108}")
    print(f"  {'Variant':<56s}{'N':>5s}{'Win%':>7s}{'Exp%':>8s}{'ExpR':>7s}{'PF':>6s}{'IS<=23':>9s}{'OOS>=24':>9s}")
    print("  " + "-" * 104)

    feats_cache = {sym: causal_daily_features(df) for sym, df, _ in events_by_sym}
    out_rows: list[dict[str, Any]] = []
    for label, p in configs:
        trs: list[PullbackTrade] = []
        for sym, _, evs in events_by_sym:
            feats = feats_cache[sym]
            for ev in evs:
                t = evaluate_pullback_event(ev, feats, p)
                if t is not None:
                    trs.append(t)
        row = _grid_summary_row(label, trs)
        out_rows.append(row)
        if row["n_closed"] == 0:
            print(f"  {label:<56s}{0:>5d}")
            continue
        pf_s = f"{row['profit_factor']:.2f}" if math.isfinite(row["profit_factor"]) else "inf"
        is_s = f"{row['is_exp']:+.2f}%" if row["is_exp"] is not None else "n/a"
        oos_s = f"{row['oos_exp']:+.2f}%" if row["oos_exp"] is not None else "n/a"
        print(
            f"  {label:<56s}{row['n_closed']:>5d}{row['win_rate']:>6.1f}%"
            f"{row['expectancy_net']:>+7.2f}%{row['expectancy_r']:>+6.2f}R"
            f"{pf_s:>6s}{is_s:>9s}{oos_s:>9s}"
        )
    print(f"{'=' * 108}\n")
    return out_rows


# --------------------------------------------------------------------------- #
#  CLI Entry Point
# --------------------------------------------------------------------------- #
def parse_int_tuple(raw: str) -> tuple[int, ...]:
    vals = tuple(int(x.strip()) for x in raw.split(",") if x.strip())
    return vals or (2, 3)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--data-dir", default=None,
                    help="Directory of per-symbol daily CSVs (e.g. eod2_data/daily or btst_data)")
    ap.add_argument("--source", choices=["csv", "yahoo"], default="csv",
                    help="Data source when --data-dir is omitted (yahoo fetches .NS symbols)")
    ap.add_argument("--symbols", default="",
                    help="Comma-separated symbol subset (e.g. WOCKPHARMA,CIPLA)")
    ap.add_argument("--explain", default="",
                    help="Comma-separated symbols to print bar-by-bar cycle & pullback diagnostics")
    ap.add_argument("--limit", type=int, default=0, help="Cap number of CSV files replayed")
    ap.add_argument("--start", default="2021-01-01", help="First breakout session date (YYYY-MM-DD)")
    ap.add_argument("--warmup-days", type=int, default=600,
                    help="History loaded before --start for 52W/EMA50/MACD warmup")
    ap.add_argument("--series", default="EQ,BE", help="Allowed NSE series in eod2 CSVs")
    ap.add_argument("--workers", type=int, default=0, help="Worker processes (0 = CPU count)")

    # Strategy & Pullback parameters
    ap.add_argument("--breakout-mode", choices=["scanner", "raw26w"], default="scanner")
    ap.add_argument("--entry-mode", choices=["turn", "dip", "high_break"], default="turn")
    ap.add_argument("--entry-bars", default="2,3",
                    help="Comma-separated candle numbers after breakout peak (default: 2,3)")
    ap.add_argument("--max-impulse-bars", type=int, default=0)
    ap.add_argument("--max-pullback-atr", type=float, default=1.6)
    ap.add_argument("--max-undercut-pct", type=float, default=4.0)
    ap.add_argument("--max-vol-ratio", type=float, default=0.80)
    ap.add_argument("--min-clv", type=float, default=0.60)
    ap.add_argument("--require-52w", action="store_true")
    ap.add_argument("--min-brk-rvol", type=float, default=0.0)
    ap.add_argument("--stop-mode", choices=["atr", "pb_low_atr", "brk_low", "pb_low", "level_26w"],
                    default="atr")
    ap.add_argument("--stop-atr-mult", type=float, default=2.0)
    ap.add_argument("--target-mode", choices=["rr", "swing_high", "pct", "trail_ema10", "none"],
                    default="rr")
    ap.add_argument("--target-rr", type=float, default=3.0)
    ap.add_argument("--breakeven-at-r", type=float, default=0.0,
                    help="Move stop to entry on sessions after +X*R is reached (0 = disabled)")
    ap.add_argument("--time-stop", type=int, default=90)
    ap.add_argument("--cost-pct", type=float, default=0.22)
    ap.add_argument("--capital", type=float, default=DEFAULT_CAPITAL,
                    help="Reference capital per trade in Rs for P&L sizing (default: 100000)")

    ap.add_argument("--show-trades", type=int, default=20)
    ap.add_argument("--compare-matrix", action="store_true",
                    help="Run side-by-side ablation table across entry, stop & conviction modes")
    ap.add_argument("--csv-out", default=None,
                    help="Optional path to export full trade list as CSV")
    ap.add_argument("--pdf-out", default="pullback_backtest_report.pdf",
                    help="Output path for the comprehensive optimization PDF report "
                         "(default: pullback_backtest_report.pdf)")
    ap.add_argument("--no-pdf", action="store_true",
                    help="Skip automatic PDF report generation")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    mcaps = load_mcap_table(cfg.paths["mcap"]) if cfg.paths["mcap"].exists() else {}

    params = PullbackParams(
        breakout_mode=args.breakout_mode,
        entry_mode=args.entry_mode,
        entry_bars=parse_int_tuple(args.entry_bars),
        max_impulse_bars=args.max_impulse_bars,
        max_pullback_atr=args.max_pullback_atr,
        max_undercut_level_pct=args.max_undercut_pct,
        max_pb_vol_ratio=args.max_vol_ratio,
        min_turn_clv=args.min_clv,
        require_52w=args.require_52w,
        min_brk_rvol=args.min_brk_rvol,
        stop_mode=args.stop_mode,
        stop_atr_mult=args.stop_atr_mult,
        target_mode=args.target_mode,
        target_rr=args.target_rr,
        breakeven_at_r=args.breakeven_at_r,
        time_stop_sessions=args.time_stop,
        round_trip_cost_pct=args.cost_pct,
    )

    start_date = date.fromisoformat(args.start)
    since_iso = (start_date - timedelta(days=args.warmup_days)).isoformat()
    series = tuple(s.strip().upper() for s in args.series.split(",") if s.strip()) or None
    cooldown = cfg.runtime.breakout_cooldown_weeks

    explain_syms = [s.strip().upper() for s in args.explain.split(",") if s.strip()]
    want_syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]

    # Single-symbol / --explain mode
    if explain_syms and args.data_dir:
        data_dir = Path(args.data_dir)
        by_norm = {norm_key(p.stem): p for p in data_dir.glob("*.csv")}
        for sym in explain_syms:
            p = by_norm.get(norm_key(sym))
            if p is None:
                print(f"{sym}: CSV not found in {data_dir}")
                continue
            daily = load_daily_csv(p, since=since_iso, allowed_series=series)
            if daily is None:
                print(f"{sym}: insufficient history")
                continue
            run_explain_symbol(sym, daily, cfg.strategy, params, start_date, cooldown, mcaps.get(sym))
        if not want_syms and not args.compare_matrix:
            return 0

    if args.source == "yahoo" or (not args.data_dir and (want_syms or explain_syms)):
        targets = want_syms or explain_syms
        if not targets:
            print("Provide --data-dir <dir> or --source yahoo --symbols SYM1,SYM2", file=sys.stderr)
            return 2
        all_events: list[BreakoutEvent] = []
        all_trades: list[PullbackTrade] = []
        loaded: list[tuple[str, pd.DataFrame, list[BreakoutEvent]]] = []
        for sym in targets:
            daily = load_yahoo_daily(sym)
            if daily.empty:
                print(f"{sym}: no Yahoo data")
                continue
            if sym in explain_syms:
                run_explain_symbol(sym, daily, cfg.strategy, params, start_date, cooldown, mcaps.get(sym))
            evs, trs = backtest_symbol_pullback(
                sym, daily, cfg.strategy, params, start_date, cooldown,
                mcap=mcaps.get(sym), capital=args.capital,
            )
            all_events.extend(evs)
            all_trades.extend(trs)
            if evs:
                loaded.append((sym, daily, evs))
        print_report(params, len(loaded), len(all_events), all_trades, show_trades=args.show_trades)
        if args.compare_matrix and loaded:
            run_comparison_matrix(loaded, params)
        opt_grids = compute_optimization_grids(loaded, params, capital=args.capital) if loaded else {}
        summary_meta = {"n_symbols": len(loaded), "n_events": len(all_events)}
        if args.csv_out and all_trades:
            export_trades_csv(all_trades, Path(args.csv_out), asdict(params), summary_meta, opt_grids)
            print(f"Wrote {len(all_trades)} trades -> {args.csv_out}")
        if not args.no_pdf and args.pdf_out and all_trades:
            pdf_path = build_pullback_pdf(
                trades_to_dataframe(all_trades),
                args.pdf_out,
                params_meta=asdict(params),
                summary_meta=summary_meta,
                optimization_grids=opt_grids,
                capital=args.capital,
            )
            print(f"Generated PDF report -> {pdf_path}")
        return 0

    if not args.data_dir:
        print("Provide --data-dir <eod2_data/daily> or --source yahoo --symbols ...", file=sys.stderr)
        return 2

    data_dir = Path(args.data_dir)
    paths = sorted(data_dir.glob("*.csv"))
    if want_syms:
        want_keys = {norm_key(s) for s in want_syms}
        paths = [p for p in paths if norm_key(p.stem) in want_keys]
    if args.limit > 0:
        paths = paths[:args.limit]

    all_events = []
    all_trades = []
    n_used = 0

    workers = args.workers or None
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(
            cfg.strategy, params, start_date.isoformat(), cooldown,
            since_iso, series, mcaps, args.capital,
        ),
    ) as pool:
        for sym, evs, trs in pool.map(_scan_one_file, [str(p) for p in paths], chunksize=32):
            if evs or trs:
                n_used += 1
            all_events.extend(evs)
            all_trades.extend(trs)

    print_report(params, len(paths), len(all_events), all_trades, show_trades=args.show_trades)

    loaded = []
    need_loaded = bool(args.compare_matrix or (not args.no_pdf and args.pdf_out) or args.csv_out)
    if need_loaded and all_events:
        by_norm = {norm_key(p.stem): p for p in paths}
        evs_by_sym: dict[str, list[BreakoutEvent]] = {}
        for ev in all_events:
            evs_by_sym.setdefault(ev.symbol, []).append(ev)
        for sym, evs in evs_by_sym.items():
            p = by_norm.get(norm_key(sym))
            if p is not None:
                df = load_daily_csv(p, since=since_iso, allowed_series=series)
                if df is not None:
                    loaded.append((sym, df, evs))

    if args.compare_matrix and loaded:
        run_comparison_matrix(loaded, params)

    opt_grids = compute_optimization_grids(loaded, params, capital=args.capital) if loaded else {}
    summary_meta = {"n_symbols": len(paths), "n_events": len(all_events)}

    if args.csv_out and all_trades:
        out_path = export_trades_csv(all_trades, Path(args.csv_out), asdict(params), summary_meta, opt_grids)
        print(f"Wrote {len(all_trades)} trades -> {out_path}")

    if not args.no_pdf and args.pdf_out and all_trades:
        pdf_path = build_pullback_pdf(
            trades_to_dataframe(all_trades),
            args.pdf_out,
            params_meta=asdict(params),
            summary_meta=summary_meta,
            optimization_grids=opt_grids,
            capital=args.capital,
        )
        print(f"Generated PDF report -> {pdf_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
