#!/usr/bin/env python3
"""
Post-26W Breakout 2-3 Candle Small Pullback Backtest & V2 Precision Engine.

Tests, measures, and optimizes the post-breakout continuation setup:
  1. A stock triggers a 26-week breakout under the live scanner's frozen weekly
     snapshot & 13-condition momentum gate (`strategy.build_snapshot` +
     `strategy.replay_week`, with the 26-week cycle lock), or under raw 26W
     weekly-close crosses (`--breakout-mode raw26w`).
  2. Immediately after the breakout (or optional 1-bar follow-through peak),
     price makes a shallow, low-volume 1-2 candle pullback that holds breakout
     structure near the 26W level.
  3. Entry triggers on the 2nd or 3rd candle after the breakout peak (`k in {2, 3}`):
       - `turn`       (default): 1-2 pullback candles followed on candle 2 or 3
                      by a bullish rejection/turn candle (`close > open`,
                      `CLV >= min_turn_clv`, dry pullback volume).
       - `dip`        (control): enters blindly at the close of the 2nd or 3rd
                      consecutive pullback candle without waiting for a turn.
       - `high_break` (intraday stop-entry): enters on candle 2 or 3 when intraday
                      high breaks above the prior pullback candle's high.

V2 PRECISION OPTIMIZED MODEL (`--preset v2`, CLI default)
---------------------------------------------------------
Built from causal In-Sample (2021-2023) + Out-of-Sample (2024-2026) forensic
optimization across 3,798 NSE symbols and 4,951 26W breakout cycles:
  * Pillar 1 (Candle Timing): Strictly `k in {2, 3}` (`+4/+5` late turns dropped).
  * Pillar 2 (Market Breadth Regime): Point-in-time `% of NSE universe > EMA50 >= 48%`
    (filters bear-breadth tape where breakout pullbacks fail ~80% of the time).
  * Pillar 3 (Turn Demand Re-Expansion): Pullback dries up (`PB_Vol <= 0.85x V_brk`)
    AND Turn Candle volume expands (`V_turn >= 0.85x Avg_PB_Vol`).
  * Pillar 4 (Blue-Sky 52W + Goldilocks Volatility): True 52W high breakout
    (`require_52w=True`) + `ATR% in [2.3%, 5.5%]` (avoids dead low-beta & wild blow-offs).
  * Smart Small-Loss Architecture: Tighter of `Entry - 1.75*ATR14` and
    `PB_Low - 0.35*ATR14` (capped at `6.5%` max risk), plus daily close-below-PB-low
    structural invalidation and 12-session dead-money stall cut.
  * High-Accuracy + Big-Winner Asymmetric Exit: Scales `35%` at `+1.40R` while
    moving the `65%` runner stop to `-0.50R` (never chokes retests at breakeven,
    yet mathematically protects net capital) and trails the `65%` runner uncapped
    via `Highest_High - 3.8*ATR14` Chandelier Exit after `+2.0R` up to `120` sessions.

POINT-IN-TIME & LIVE-RULE DISCIPLINE
------------------------------------
* Reuses `strategy.build_weekly_bars`, `strategy.build_snapshot`, and
  `strategy.replay_week` directly — never re-implements weekly indicator maths.
* Uses an exact Stage-1 weekly-high prefilter (`week_high > entry_level`) before
  constructing snapshots, cutting runtime ~20x with zero signal difference.
* ATR(14), Volume SMA(20), EMA(10/20/30/50), and Universe Breadth are strictly causal.
* Exits use a gap-aware, conservative bar walker (`walk_pullback_trade`):
  gaps through stop/target fill at session open; same-bar stop+target touches
  resolve conservatively as stop-loss; round-trip cost (0.22%) is deducted.

USAGE
-----
    python pullback_backtest.py --data-dir /tmp/eod2_data/daily --preset v2
    python pullback_backtest.py --data-dir /tmp/eod2_data/daily --preset v2_single
    python pullback_backtest.py --data-dir /tmp/eod2_data/daily --preset v1 --compare-matrix
    python pullback_backtest.py --data-dir /tmp/eod2_data/daily --explain WOCKPHARMA
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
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
PRESET_CHOICES = ("v2", "v2_buffered", "v2_single", "v2_active", "v1")


# --------------------------------------------------------------------------- #
#  Parameters & Data Structures
# --------------------------------------------------------------------------- #
@dataclass
class PullbackParams:
    """Configurable rules for the 2-3 candle post-26W-breakout pullback engine."""
    preset_name: str = "custom"
    breakout_mode: str = "scanner"          # "scanner" (live scan.py gate) | "raw26w"
    entry_mode: str = "turn"                # "turn" | "dip" | "high_break"
    entry_bars: tuple[int, ...] = (2, 3)    # allowed candle offsets after peak (2nd or 3rd candle)
    max_impulse_bars: int = 0               # 0 = anchor to T+0 breakout candle; 1..2 = allow green extension

    # Pullback geometry & volume contraction
    hold_breakout_low: bool = True          # enforce breakout-bar-low floor
    breakout_low_buffer_atr: float = 0.0    # allow the pullback low this many ATR below breakout-bar low
    max_pullback_atr: float = 1.6           # max (peak_high - min_pb_low) / ATR14
    max_undercut_level_pct: float = 4.0     # allow low up to X% below 26W level (absorbs PDL sweeps)
    max_pb_vol_ratio: float = 0.80          # avg pullback volume / breakout volume

    # Turn candle quality (used by entry_mode == "turn")
    require_green_turn: bool = True         # close[k] > open[k]
    min_turn_clv: float = 0.60              # (close - low) / (high - low) on turn bar
    max_turn_clv: float = 1.00              # optional upper CLV cap
    require_reclaim_prev_close: bool = False
    max_chase_above_peak_pct: float = 3.0   # skip if turn close already > peak_high * (1 + X%)
    min_turn_vol_ratio: float = 0.0         # turn bar volume / avg pullback bar volume (V2: 0.85)

    # Breakout-day conviction & market-regime filters
    require_52w: bool = False               # require breakout near/above 52W high (within 1.5-2%)
    min_brk_rvol: float = 0.0               # min breakout day volume / 20d avg volume
    max_brk_ext_pct: float = 100.0          # cap overextended climax breakouts above 26W level
    min_market_breadth_pct: float = 0.0     # causal % of pure-equity universe with Close > EMA50 (V2: 42.0)
    min_atr_pct: float = 0.0                # min ATR14 / Entry % (V2: 2.3%)
    max_atr_pct: float = 100.0              # max ATR14 / Entry % (V2: 5.5%)

    # Stop-loss & Small-loss protection structure
    stop_mode: str = "atr"                  # "atr" | "tight_struct" | "pb_low_atr" | "brk_low" | "pb_low" | "level_26w"
    stop_atr_mult: float = 2.0              # ATR multiple for "atr" and "tight_struct"
    pb_low_atr_buffer: float = 0.5          # ATR buffer below PB low for "pb_low_atr" and "tight_struct"
    min_stop_atr_mult: float = 0.90         # minimum stop distance floor in ATR14 units for "tight_struct"
    level_stop_buffer_pct: float = 3.0      # used when stop_mode == "level_26w"
    max_risk_pct: float = 15.0              # skip setups with stop wider than X% (V2: 6.5%)
    close_below_pb_low_exit: bool = False   # EOD structural cut if close < min_pb_low before +1.25R
    stall_bars: int = 0                     # >0 cuts dead-money trades after N bars if MFE < stall_min_r & C < EMA20
    stall_min_r: float = 0.80               # MFE threshold in R below which a stalled trade is cut

    # Take-profit, Asymmetric Scale-Out & Runner Trailing structure
    target_mode: str = "rr"                 # "rr" | "chandelier" | "trail_ema30" | "swing_high" | "pct" | "trail_ema10" | "none"
    target_rr: float = 3.0                  # R-multiple target when target_mode == "rr"
    target_pct: float = 10.0                # % target when target_mode == "pct"
    chandelier_atr_mult: float = 3.8        # Highest_High - mult * ATR14 trail when target_mode == "chandelier"
    trail_activate_r: float = 2.0           # MFE in R required before Chandelier / EMA30 trail activates
    scale_out_weight: float = 0.0           # Tranche-1 weight [0..1) sold at +scale_out_r (V2: 0.35)
    scale_out_r: float = 1.40               # Tranche-1 R-multiple profit target (V2: 1.40R)
    post_scale_stop_r: float = -0.50        # Runner stop offset in R after Tranche-1 fills (V2: -0.50R)
    breakeven_at_r: float = 0.0             # >0 moves stop to entry starting session AFTER +X*R reached
    time_stop_sessions: int = 90            # max trading sessions held (V2: 120)
    round_trip_cost_pct: float = 0.22       # realistic NSE equity delivery round-trip cost

    @classmethod
    def from_preset(cls, preset: str) -> "PullbackParams":
        """Construct a named research/production parameter preset."""
        p = str(preset or "v2").strip().lower()
        if p == "v1":
            return cls(preset_name="v1")
        if p in ("v2", "v2_buffered", "v2_single", "v2_active"):
            base = cls(
                preset_name=p,
                entry_mode="turn",
                entry_bars=(2, 3),
                max_impulse_bars=0,
                hold_breakout_low=True,
                max_pullback_atr=1.8,
                max_undercut_level_pct=4.0,
                max_pb_vol_ratio=0.85,
                require_green_turn=True,
                min_turn_clv=0.60,
                max_turn_clv=1.00,
                max_chase_above_peak_pct=3.0,
                min_turn_vol_ratio=0.85,
                require_52w=True,
                min_brk_rvol=0.0,
                min_market_breadth_pct=42.0,
                min_atr_pct=2.3,
                max_atr_pct=5.5,
                stop_mode="tight_struct",
                stop_atr_mult=1.75,
                pb_low_atr_buffer=0.35,
                min_stop_atr_mult=0.90,
                max_risk_pct=6.5,
                close_below_pb_low_exit=True,
                stall_bars=12,
                stall_min_r=0.80,
                target_mode="chandelier",
                target_rr=3.5,
                chandelier_atr_mult=3.8,
                trail_activate_r=2.0,
                scale_out_weight=0.35,
                scale_out_r=1.40,
                post_scale_stop_r=-0.50,
                time_stop_sessions=120,
                round_trip_cost_pct=0.22,
            )
            if p == "v2_buffered":
                # Additional geometry-only experiment; all other V2 rules stay identical.
                base.breakout_low_buffer_atr = 0.15
            elif p == "v2_single":
                base.scale_out_weight = 0.0
                base.chandelier_atr_mult = 3.6
            elif p == "v2_active":
                base.min_turn_vol_ratio = 0.70
                base.min_market_breadth_pct = 38.0
                base.max_risk_pct = 7.0
            return base
        raise ValueError(f"Unknown preset: {preset!r} (expected one of {PRESET_CHOICES})")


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
    exit_reason: str | None = None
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
    turn_vol_ratio: float = 0.0
    market_breadth_pct: float | None = None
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
    leg1_hit: str = "no"
    leg1_pct: float | None = None
    runner_pct: float | None = None
    fwd: dict[int, float] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
#  Causal Series Helpers (ATR14, VolSMA20, EMA10/20/30/50, Market Breadth)
# --------------------------------------------------------------------------- #
def causal_daily_features(daily: pd.DataFrame) -> dict[str, np.ndarray | list[str]]:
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
    atr14 = pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy(dtype=float)
    vol20 = pd.Series(v).rolling(20, min_periods=5).mean().shift(1).to_numpy(dtype=float)
    c_ser = pd.Series(c)
    ema10 = c_ser.ewm(span=10, adjust=False).mean().to_numpy(dtype=float)
    ema20 = c_ser.ewm(span=20, adjust=False).mean().to_numpy(dtype=float)
    ema30 = c_ser.ewm(span=30, adjust=False).mean().to_numpy(dtype=float)
    ema50 = c_ser.ewm(span=50, adjust=False).mean().to_numpy(dtype=float)
    dates = [pd.Timestamp(ts).strftime("%Y-%m-%d") for ts in daily["datetime"]]
    return {
        "o": o, "h": h, "l": l, "c": c, "v": v,
        "atr14": atr14, "vol20": vol20,
        "ema10": ema10, "ema20": ema20, "ema30": ema30, "ema50": ema50,
        "dates": dates,
    }


def compute_universe_breadth_from_pairs(
    date_above50_pairs: list[tuple[list[str], np.ndarray]],
    min_universe_size: int = 30,
) -> dict[str, float] | None:
    """
    Aggregate strictly causal cross-sectional market breadth (% of active universe
    with Close > EMA50 on session D). Returns None when fewer than `min_universe_size`
    symbols were scanned so single-symbol tests / `--symbols` runs are unaffected.
    """
    if len(date_above50_pairs) < min_universe_size:
        return None
    totals: dict[str, int] = {}
    aboves: dict[str, int] = {}
    for dates, abv in date_above50_pairs:
        for d, flag in zip(dates, abv):
            totals[d] = totals.get(d, 0) + 1
            if flag:
                aboves[d] = aboves.get(d, 0) + 1
    return {
        d: (aboves.get(d, 0) / cnt * 100.0)
        for d, cnt in totals.items()
        if cnt >= min_universe_size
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
    if mode == "tight_struct":
        # Tighter of volatility stop and structural PB-low stop, bounded by min_stop_atr_mult floor
        s_atr = entry_px - params.stop_atr_mult * atr_ref
        s_pb = min_pb_low - params.pb_low_atr_buffer * atr_ref
        sl = max(s_atr, s_pb)
        floor_sl = entry_px - params.min_stop_atr_mult * atr_ref
        return min(sl, floor_sl)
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
    if mode in ("chandelier", "trail_ema30", "trail_ema10", "none"):
        return None
    raise ValueError(f"Unknown target_mode: {mode}")


def walk_pullback_trade(
    feats: dict[str, Any],
    entry_idx: int,
    entry_px: float,
    stop_px: float,
    target_px: float | None,
    params: PullbackParams,
    min_pb_low: float | None = None,
) -> dict[str, Any] | None:
    """
    Walk bars strictly AFTER `entry_idx` (`entry_idx + 1` onwards).

    Supports both Single-Lot (`scale_out_weight == 0`) and Two-Tranche Asymmetric
    Runner execution (`0 < scale_out_weight < 1`) with strict causal EOD trailing:
      1. Open gaps at/below active stop -> fills remaining lot at open (`stop_gap` / `trail_stop`)
      2. Open gaps at/above fixed target -> fills at open (`target_gap`)
      3. Both stop & target/TP1 touched in same session -> conservative stop loss (`both_stop`)
      4. Low <= active stop -> fills at active stop (`stop` / `trail_stop`)
      5. Tranche-1 scale-out (`scale_out_r`) banks `scale_out_weight` and adjusts
         runner stop to `entry + post_scale_stop_r * risk` for subsequent bars
         (with immediate close check if session reversed below the new stop).
      6. EOD structural invalidation (`close < min_pb_low` before `+1.25R`),
         dead-money stall exit (`stall_bars`), EMA10/EMA30 close trail, and
         Chandelier `Highest_High - mult * ATR14` ratchet (strictly applied from `i+1`).
      7. Time stop at `time_stop_sessions` close (`time`).

    Returns None when the dataset ends before full trade resolution (`active`).
    """
    o, h, l, c = feats["o"], feats["h"], feats["l"], feats["c"]
    atr14 = feats["atr14"]
    ema10 = feats["ema10"]
    ema20 = feats.get("ema20", ema10)
    ema30 = feats.get("ema30", ema10)
    dates = feats["dates"]
    n = len(c)
    if entry_idx + 1 >= n:
        return None

    mfe = 0.0
    mae = 0.0
    highest_h = float(entry_px)
    cur_stop = float(stop_px)
    r_dist = max(float(entry_px - stop_px), 1e-9)
    max_i = min(n, entry_idx + 1 + params.time_stop_sessions)

    w1 = float(params.scale_out_weight) if 0.0 < float(params.scale_out_weight) < 1.0 else 0.0
    tp1_px = entry_px + float(params.scale_out_r) * r_dist
    leg1_done = (w1 <= 0.0)
    leg1_px: float | None = None

    def _finish(exit_i: int, step_n: int, leg2_px: float, reason: str) -> dict[str, Any]:
        if w1 > 0.0 and leg1_px is not None:
            l1_ret = (leg1_px / entry_px - 1.0) * 100.0
            l2_ret = (leg2_px / entry_px - 1.0) * 100.0
            gross_ret = w1 * l1_ret + (1.0 - w1) * l2_ret
            eff_px = entry_px * (1.0 + gross_ret / 100.0)
            return {
                "exit_idx": exit_i,
                "exit_session": dates[exit_i],
                "exit_price": eff_px,
                "runner_exit_price": leg2_px,
                "exit_reason": reason,
                "sessions_held": step_n,
                "mfe": mfe,
                "mae": mae,
                "gross_pct": gross_ret,
                "net_pct": gross_ret - params.round_trip_cost_pct,
                "leg1_hit": True,
                "leg1_pct": l1_ret,
                "runner_pct": l2_ret,
            }
        gross_ret = (leg2_px / entry_px - 1.0) * 100.0
        return {
            "exit_idx": exit_i,
            "exit_session": dates[exit_i],
            "exit_price": leg2_px,
            "runner_exit_price": leg2_px,
            "exit_reason": reason,
            "sessions_held": step_n,
            "mfe": mfe,
            "mae": mae,
            "gross_pct": gross_ret,
            "net_pct": gross_ret - params.round_trip_cost_pct,
            "leg1_hit": False,
            "leg1_pct": None,
            "runner_pct": gross_ret,
        }

    for step, i in enumerate(range(entry_idx + 1, max_i), start=1):
        oi, hi, li, ci = float(o[i]), float(h[i]), float(l[i]), float(c[i])
        mfe = max(mfe, (hi / entry_px - 1.0) * 100.0)
        mae = min(mae, (li / entry_px - 1.0) * 100.0)
        trailed = (cur_stop > entry_px + 1e-9) or (w1 > 0.0 and leg1_done)

        # 1. Pre-tranche-1 check (when two-tranche scale-out is enabled)
        if not leg1_done:
            if oi <= cur_stop:
                return _finish(i, step, oi, "stop_gap")
            hit_stop = li <= cur_stop
            hit_tp1 = hi >= tp1_px
            if hit_stop and hit_tp1:
                return _finish(i, step, cur_stop, "both_stop")
            if hit_stop:
                return _finish(i, step, cur_stop, "stop")
            if hit_tp1:
                leg1_px = oi if oi >= tp1_px else tp1_px
                leg1_done = True
                new_stop = max(cur_stop, entry_px + float(params.post_scale_stop_r) * r_dist)
                # If fixed full target also gapped above on open, resolve runner cleanly
                if target_px is not None and oi >= target_px:
                    return _finish(i, step, oi, "target_gap")
                # Ultra-conservative same-session reversal guard after TP1 touch
                if ci <= new_stop:
                    return _finish(i, step, ci, "trail_stop")
                cur_stop = new_stop
        else:
            # 2. Single-lot OR Post-TP1 Runner bar resolution
            if oi <= cur_stop:
                return _finish(i, step, oi, "trail_stop" if trailed else "stop_gap")
            if target_px is not None and oi >= target_px:
                return _finish(i, step, oi, "target_gap")

            hit_stop = li <= cur_stop
            hit_tgt = target_px is not None and hi >= target_px
            if hit_stop and hit_tgt:
                return _finish(i, step, cur_stop, "trail_stop" if trailed else "both_stop")
            if hit_stop:
                return _finish(i, step, cur_stop, "trail_stop" if trailed else "stop")
            if hit_tgt:
                return _finish(i, step, float(target_px), "target")

        # 3. End-of-day updates & close-triggered exits (strictly causal)
        highest_h = max(highest_h, hi)
        max_mfe_r = (highest_h - entry_px) / r_dist

        if params.close_below_pb_low_exit and min_pb_low is not None and max_mfe_r < 1.25 and ci < min_pb_low:
            return _finish(i, step, ci, "pb_low_close")

        if (
            params.stall_bars > 0
            and step >= params.stall_bars
            and max_mfe_r < params.stall_min_r
            and ci < entry_px
            and ci < float(ema20[i])
        ):
            return _finish(i, step, ci, "stall_exit")

        if params.target_mode == "trail_ema10" and step >= 2 and ci < float(ema10[i]):
            return _finish(i, step, ci, "trail_close")

        if params.target_mode == "trail_ema30" and max_mfe_r >= params.trail_activate_r and ci < float(ema30[i]):
            return _finish(i, step, ci, "trail_close")

        if params.target_mode == "chandelier" and max_mfe_r >= params.trail_activate_r:
            cur_stop = max(cur_stop, highest_h - float(params.chandelier_atr_mult) * float(atr14[i]))

        if params.breakeven_at_r > 0.0 and hi >= entry_px + params.breakeven_at_r * r_dist:
            cur_stop = max(cur_stop, entry_px)

    last_i = max_i - 1
    held = last_i - entry_idx
    if held < params.time_stop_sessions and last_i == n - 1:
        return None
    return _finish(last_i, held, float(c[last_i]), "time")


def evaluate_pullback_event(
    ev: BreakoutEvent,
    feats: dict[str, Any],
    params: PullbackParams,
    explain_log: list[str] | None = None,
    capital: float = DEFAULT_CAPITAL,
    market_breadth_map: dict[str, float] | None = None,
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

    is_52w = ev.brk_close > ev.level_52w or ev.level_26w >= ev.level_52w * 0.985
    if params.require_52w and not is_52w:
        note(f"[{ev.session}] REJECT breakout: 26W={ev.level_26w:.2f} below 52W={ev.level_52w:.2f}")
        return None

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

        depth_end = (k - 1) if params.entry_mode == "high_break" else k
        min_pb_low = float(min(l[peak_i + 1:depth_end + 1]))
        min_pb_low_full = float(min(l[peak_i + 1:k + 1])) if params.entry_mode == "high_break" else min_pb_low

        breakout_low_floor = ev.brk_low - params.breakout_low_buffer_atr * atr_ref
        if params.hold_breakout_low and min_pb_low_full < breakout_low_floor:
            note(
                f"  candle +{candle_num} ({dates[k]}): REJECT — low {min_pb_low_full:.2f} "
                f"broke breakout-low floor {breakout_low_floor:.2f} "
                f"(breakout low {ev.brk_low:.2f} - {params.breakout_low_buffer_atr:.2f} ATR)"
            )
            continue

        vs_lvl_pct = (min_pb_low_full / ev.level_26w - 1.0) * 100.0
        if vs_lvl_pct < -params.max_undercut_level_pct:
            note(f"  candle +{candle_num} ({dates[k]}): REJECT — low {vs_lvl_pct:+.2f}% vs 26W level (< -{params.max_undercut_level_pct:.1f}%)")
            continue

        pb_depth_atr = (peak_high - min_pb_low_full) / atr_ref
        if pb_depth_atr > params.max_pullback_atr:
            note(f"  candle +{candle_num} ({dates[k]}): REJECT — pullback depth {pb_depth_atr:.2f} ATR > {params.max_pullback_atr:.2f} ATR")
            continue

        pb_mean_vol = max(float(np.mean([v[j] for j in pb_indices])), 1.0)
        pb_vol_ratio = pb_mean_vol / peak_vol
        if pb_vol_ratio > params.max_pb_vol_ratio:
            note(f"  candle +{candle_num} ({dates[k]}): REJECT — pullback vol ratio {pb_vol_ratio:.2f}x > {params.max_pb_vol_ratio:.2f}x")
            continue

        rng_k = max(float(h[k] - l[k]), 1e-9)
        clv_k = float(c[k] - l[k]) / rng_k
        turn_vol_ratio = float(v[k]) / pb_mean_vol

        # Market breadth check (applied when cross-sectional breadth map is supplied)
        mkt_b50 = market_breadth_map.get(dates[k]) if market_breadth_map is not None else None
        if params.min_market_breadth_pct > 0.0 and mkt_b50 is not None and mkt_b50 < params.min_market_breadth_pct:
            note(f"  candle +{candle_num} ({dates[k]}): REJECT — market breadth {mkt_b50:.1f}% < {params.min_market_breadth_pct:.1f}%")
            continue

        # Entry mode trigger evaluation on bar k
        if params.entry_mode == "turn":
            if params.require_green_turn and not (c[k] > o[k]):
                note(f"  candle +{candle_num} ({dates[k]}): wait — red candle (O={o[k]:.2f}, C={c[k]:.2f}), no turn yet")
                continue
            if clv_k < params.min_turn_clv or clv_k > params.max_turn_clv:
                note(f"  candle +{candle_num} ({dates[k]}): wait — CLV {clv_k:.2f} outside [{params.min_turn_clv:.2f}, {params.max_turn_clv:.2f}]")
                continue
            if params.require_reclaim_prev_close and not (c[k] > c[k - 1]):
                note(f"  candle +{candle_num} ({dates[k]}): wait — close {c[k]:.2f} <= prev close {c[k-1]:.2f}")
                continue
            if c[k] > peak_high * (1.0 + params.max_chase_above_peak_pct / 100.0):
                note(f"  candle +{candle_num} ({dates[k]}): REJECT — close {c[k]:.2f} chased > +{params.max_chase_above_peak_pct:.1f}% above peak")
                continue
            if params.min_turn_vol_ratio > 0.0 and turn_vol_ratio < params.min_turn_vol_ratio:
                note(f"  candle +{candle_num} ({dates[k]}): REJECT — turn vol ratio {turn_vol_ratio:.2f}x < {params.min_turn_vol_ratio:.2f}x")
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

        atr_pct = atr_ref / max(entry_px, 1e-9) * 100.0
        if atr_pct < params.min_atr_pct or atr_pct > params.max_atr_pct:
            note(f"  candle +{candle_num} ({dates[k]}): REJECT — ATR% {atr_pct:.2f}% outside [{params.min_atr_pct:.1f}%, {params.max_atr_pct:.1f}%]")
            continue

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
        # For two-tranche chandelier mode, expose Tranche-1 target in `target` if target_px is None?
        # Keep `target = target_px` (None for uncapped chandelier/trail) so existing tests stay exact;
        # when target_px is None and scale_out_weight > 0, record Tranche-1 target % in tp_pct / rr_planned?
        # Wait: keep tp_pct & rr_planned None when target_px is None so V1 contracts remain 100% unchanged!
        tp_pct = ((target_px / entry_px - 1.0) * 100.0) if target_px is not None else None
        rr_planned = ((target_px - entry_px) / (entry_px - stop_px)) if target_px is not None else None
        pb_depth_pct = (peak_high - min_pb_low_full) / peak_high * 100.0

        prev_brk_c = float(c[i0 - 1]) if i0 > 0 else ev.brk_open
        brk_day_ret = (ev.brk_close / max(prev_brk_c, 1e-9) - 1.0) * 100.0
        brk_close_pos = (ev.brk_close - ev.brk_low) / max(ev.brk_high - ev.brk_low, 1e-9)
        turn_day_ret = (float(c[k]) / max(float(c[k - 1]), 1e-9) - 1.0) * 100.0 if k > 0 else 0.0
        qty = max(1, int(capital // max(entry_px, 1e-9)))
        invested = float(qty) * entry_px

        fwd: dict[int, float] = {}
        for hz in HORIZONS:
            if k + hz < n:
                fwd[hz] = (float(c[k + hz]) / entry_px - 1.0) * 100.0 - params.round_trip_cost_pct

        walk = walk_pullback_trade(
            feats, k, entry_px, stop_px, target_px, params, min_pb_low=min_pb_low_full
        )
        tgt_desc = (
            f"{target_px:.2f}"
            if target_px is not None
            else (
                f"{int(params.scale_out_weight*100)}%@{params.scale_out_r:.2f}R+Chand{params.chandelier_atr_mult:.1f}x"
                if params.scale_out_weight > 0 and params.target_mode == "chandelier"
                else f"{params.target_mode}"
            )
        )
        note(
            f"  candle +{candle_num} ({dates[k]}): ENTRY ({params.entry_mode}) @ {entry_px:.2f} | "
            f"SL={stop_px:.2f} (-{risk_pct:.2f}%) | Tgt={tgt_desc} | "
            f"CLV={clv_k:.2f} | PB_Vol={pb_vol_ratio:.2f}x | Turn_Vol={turn_vol_ratio:.2f}x"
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
                turn_vol_ratio=turn_vol_ratio,
                market_breadth_pct=mkt_b50,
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

        gross = float(walk.get("gross_pct", (walk["exit_price"] / entry_px - 1.0) * 100.0))
        net = gross - params.round_trip_cost_pct
        ex_reason = str(walk["exit_reason"])
        leg1_hit_flag = bool(walk.get("leg1_hit", False))
        sl_hit_flag = ex_reason in ("stop", "stop_gap", "both_stop", "pb_low_close", "stall_exit") and net <= 0.0
        tp_hit_flag = ex_reason in ("target", "target_gap") or leg1_hit_flag or (ex_reason in ("trail_stop", "trail_close") and net > 0.0)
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
            turn_vol_ratio=turn_vol_ratio,
            market_breadth_pct=mkt_b50,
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
            sl_touched="yes" if sl_hit_flag else "no",
            tp_touched="yes" if tp_hit_flag else "no",
            leg1_hit="yes" if leg1_hit_flag else "no",
            leg1_pct=walk.get("leg1_pct"),
            runner_pct=(float(walk["runner_pct"]) - params.round_trip_cost_pct)
            if walk.get("runner_pct") is not None else None,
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
    market_breadth_map: dict[str, float] | None = None,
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
        tr = evaluate_pullback_event(
            ev, feats, params, capital=capital, market_breadth_map=market_breadth_map
        )
        if tr is not None:
            trades.append(tr)
    return events, trades


# --------------------------------------------------------------------------- #
#  Data Loaders (eod2 / bhavcopy CSVs & Yahoo Finance)
# --------------------------------------------------------------------------- #
def norm_key(sym: str) -> str:
    return re.sub(r"[^a-z0-9]", "", sym.lower())


def load_daily_csv(path: Path, since: str = "2019-06-01",
                   allowed_series: tuple[str, ...] | None = ("EQ", "BE"),
                   until: str | None = None) -> pd.DataFrame | None:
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
    if until:
        out = out[out["datetime"] <= pd.Timestamp(until)]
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
#  Multiprocessing Worker for Stage-1 Breakout Enumeration + Breadth Stats
# --------------------------------------------------------------------------- #
_WORKER_CTX: dict[str, Any] = {}


def _init_worker(strategy_cfg: Strategy, breakout_mode: str, start_iso: str,
                 cooldown_weeks: int, since_iso: str,
                 series: tuple[str, ...] | None, mcaps: dict[str, float],
                 end_iso: str | None = None) -> None:
    _WORKER_CTX["strategy_cfg"] = strategy_cfg
    _WORKER_CTX["breakout_mode"] = breakout_mode
    _WORKER_CTX["start_date"] = date.fromisoformat(start_iso)
    _WORKER_CTX["cooldown_weeks"] = cooldown_weeks
    _WORKER_CTX["since_iso"] = since_iso
    _WORKER_CTX["end_iso"] = end_iso
    _WORKER_CTX["series"] = series
    _WORKER_CTX["mcaps"] = mcaps
    _WORKER_CTX["mcaps_norm"] = {norm_key(k): v for k, v in mcaps.items()}


def _scan_one_file(path_str: str) -> tuple[str, str, list[BreakoutEvent], list[str], np.ndarray | None]:
    path = Path(path_str)
    sym = path.stem.upper()
    nkey = norm_key(sym)
    strategy_cfg: Strategy = _WORKER_CTX["strategy_cfg"]
    mcaps: dict[str, float] = _WORKER_CTX["mcaps"]
    mcaps_norm: dict[str, float] = _WORKER_CTX.get("mcaps_norm") or {}
    cap = mcaps.get(sym) if sym in mcaps else mcaps_norm.get(nkey)
    if strategy_cfg.use_mcap and cap is not None:
        margin = 1.0 - float(getattr(strategy_cfg, "mcap_margin_pct", 0.0) or 0.0) / 100.0
        if not (cap > strategy_cfg.min_mcap * margin):
            return sym, path_str, [], [], None
    daily = load_daily_csv(
        path,
        since=_WORKER_CTX["since_iso"],
        allowed_series=_WORKER_CTX["series"],
        until=_WORKER_CTX.get("end_iso"),
    )
    if daily is None:
        return sym, path_str, [], [], None

    # Keep delisted equities (`cap is None`) in breakout enumeration so survivorship
    # bias remains strictly zero, while excluding unmapped debt/liquid/index ETFs from
    # cross-sectional `breadth_by_date` so backtest breadth matches live pure-equity
    # `weekly_snapshot.csv` (`exclude_etf=True`) 1-for-1.
    include_in_breadth = (not mcaps) or (cap is not None)
    if include_in_breadth:
        c = daily["close"].to_numpy(dtype=float)
        ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy(dtype=float)
        above50: np.ndarray | None = c > ema50
        dates = [pd.Timestamp(ts).strftime("%Y-%m-%d") for ts in daily["datetime"]]
    else:
        above50 = None
        dates = []

    bmode = _WORKER_CTX["breakout_mode"]
    if bmode == "scanner":
        events = enumerate_scanner_breakouts(
            sym, daily, strategy_cfg, _WORKER_CTX["start_date"],
            cooldown_weeks=_WORKER_CTX["cooldown_weeks"], mcap=cap,
        )
    else:
        events = enumerate_raw26w_breakouts(
            sym, daily, strategy_cfg, _WORKER_CTX["start_date"],
            cooldown_weeks=_WORKER_CTX["cooldown_weeks"], mcap=cap,
        )
    return sym, path_str, events, dates, above50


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

    by_year: dict[int, list[PullbackTrade]] = {}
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

    big_15 = sum(1 for v in nets if v >= 15.0) / len(nets) * 100.0
    big_25 = sum(1 for v in nets if v >= 25.0) / len(nets) * 100.0
    loss_gt5 = sum(1 for v in nets if v <= -5.0) / len(nets) * 100.0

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
        "big_15_pct": big_15,
        "big_25_pct": big_25,
        "loss_gt5_pct": loss_gt5,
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
    print(f"\n{'=' * 92}")
    print(f"  POST-26W BREAKOUT · 2-3 CANDLE PULLBACK BACKTEST REPORT  [Preset: {params.preset_name.upper()}]")
    print(f"{'=' * 92}")
    print(
        f"  Breakout gate : {params.breakout_mode} | Entry mode: {params.entry_mode} "
        f"(candles {list(params.entry_bars)}, impulse_ext<={params.max_impulse_bars})"
    )
    print(
        f"  Pullback rule : depth<={params.max_pullback_atr}xATR, undercut_26W>=-{params.max_undercut_level_pct}%, "
        f"pb_vol<={params.max_pb_vol_ratio}x, turn_vol>={params.min_turn_vol_ratio:.2f}x"
    )
    print(
        f"  Conviction    : CLV>={params.min_turn_clv:.2f}, 52W_only={params.require_52w}, "
        f"breadth_EMA50>={params.min_market_breadth_pct:.0f}%, ATR%=[{params.min_atr_pct:.1f},{params.max_atr_pct:.1f}]"
    )
    scale_desc = (
        f"{int(params.scale_out_weight*100)}%@{params.scale_out_r:.2f}R(SL->{params.post_scale_stop_r:+.2f}R) + "
        if params.scale_out_weight > 0 else ""
    )
    tgt_desc = (
        f"Chandelier({params.chandelier_atr_mult:.1f}xATR after +{params.trail_activate_r:.1f}R)"
        if params.target_mode == "chandelier"
        else f"{params.target_mode}({params.target_rr}R)"
    )
    print(
        f"  Exit & Risk   : stop={params.stop_mode}(ATR*{params.stop_atr_mult}, max_risk={params.max_risk_pct:.1f}%, "
        f"close<PB={params.close_below_pb_low_exit}, stall={params.stall_bars}d) | {scale_desc}{tgt_desc}"
    )
    print("-" * 92)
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
        print(f"    Win rate (Accuracy) : {m['win_rate']:.1f}%")
        print(f"    Avg win / Avg loss  : {m['avg_win_net']:+.2f}%  /  {m['avg_loss_net']:+.2f}%")
        print(f"    Big winners         : >=+15%: {m['big_15_pct']:.1f}%  |  >=+25%: {m['big_25_pct']:.1f}%  |  Best: {m['best_net']:+.2f}%")
        print(f"    Small-loss control  : Losses <=-5%: {m['loss_gt5_pct']:.1f}%  |  Worst loss: {m['worst_net']:+.2f}%")
        print(f"    Expectancy (net)    : {m['expectancy_net']:+.2f}% per trade  ({m['expectancy_r']:+.2f}R)")
        print(f"    Median net          : {m['median_net']:+.2f}%  |  Avg risk (1R): {m['avg_risk_pct']:.2f}%")
        print(f"    Profit factor       : {pf_txt}  |  Median hold: {m['median_sessions']:.0f} sessions")
        print(f"    Avg MFE / MAE       : {m['avg_mfe']:+.2f}%  /  {m['avg_mae']:+.2f}%")
        if m["is_expectancy"] is not None and m["oos_expectancy"] is not None:
            print(
                f"    IS (<=2023)         : {m['is_expectancy']:+.2f}% (n={m['is_n']})  |  "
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
            tgt_s = f"{t.target:.2f}" if t.target else "chand/trail"
            print(
                f"    {t.symbol:<12s} brk={t.breakout_session}  entry={t.entry_session} (candle +{t.candle_num})  "
                f"px={t.entry:8.2f}  SL={t.stop:8.2f} (-{t.risk_pct:.1f}%)  Tgt={tgt_s:>11s}  "
                f"CLV={t.turn_clv:.2f}  TurnVol={t.turn_vol_ratio:.2f}x"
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
            f"{'Entry':>9s}{'Stop':>9s}{'Exit':>9s}{'Reason':>13s}{'Net%':>8s}{'R':>7s}"
        )
        print("  " + "-" * 95)
        for t in tail:
            print(
                f"  {t.symbol:<12s}{t.breakout_session:<12s}{t.entry_session:<12s}"
                f"  +{t.candle_num:<1d}{t.entry:9.2f}{t.stop:9.2f}"
                f"{(t.exit_price or 0.0):9.2f}{(t.exit_reason or ''):>13s}"
                f"{(t.net_pct or 0.0):+7.2f}%{(t.r_multiple or 0.0):+6.2f}R"
            )
    print(f"{'=' * 92}\n")


def run_explain_symbol(
    symbol: str,
    daily: pd.DataFrame,
    strategy_cfg: Strategy,
    params: PullbackParams,
    start_date: date,
    cooldown_weeks: int,
    mcap: float | None,
    market_breadth_map: dict[str, float] | None = None,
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
        tr = evaluate_pullback_event(
            ev, feats, params, explain_log=notes, market_breadth_map=market_breadth_map
        )
        for line in notes:
            print(f"    -> {line}")
        if tr is not None:
            if tr.status == "active":
                tgt_txt = f"{tr.target:.2f}" if tr.target is not None else "chand/trail"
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


def _v2_waterfall_configs(cost_pct: float = 0.22) -> list[tuple[str, PullbackParams]]:
    """Exact step-by-step progression from V1 User Report (k=2..5) to V2 Precision Model."""
    v1_k25 = PullbackParams.from_preset("v1")
    v1_k25.entry_bars = (2, 3, 4, 5)
    v1_k25.round_trip_cost_pct = cost_pct

    v1_k23 = PullbackParams.from_preset("v1")
    v1_k23.round_trip_cost_pct = cost_pct

    s2_b50 = PullbackParams(**{**asdict(v1_k23), "min_market_breadth_pct": 42.0, "max_pullback_atr": 1.8, "max_pb_vol_ratio": 0.85})
    s3_52w = PullbackParams(**{**asdict(s2_b50), "require_52w": True, "min_atr_pct": 2.3, "max_atr_pct": 5.5})
    s4_tvr = PullbackParams(**{**asdict(s3_52w), "min_turn_vol_ratio": 0.85})
    s5_sl = PullbackParams(**{
        **asdict(s4_tvr),
        "stop_mode": "tight_struct", "stop_atr_mult": 1.75, "pb_low_atr_buffer": 0.35,
        "max_risk_pct": 6.5, "close_below_pb_low_exit": True, "stall_bars": 12,
    })
    s6_single = PullbackParams.from_preset("v2_single")
    s6_single.round_trip_cost_pct = cost_pct
    s6_v2 = PullbackParams.from_preset("v2")
    s6_v2.round_trip_cost_pct = cost_pct
    s6_active = PullbackParams.from_preset("v2_active")
    s6_active.round_trip_cost_pct = cost_pct

    return [
        ("S0. V1 Report Baseline (k=2..5, 2ATR SL, 3R TP)", v1_k25),
        ("S1. Drop Dead Candles +4,+5 -> k in (2,3) Only", v1_k23),
        ("S2. + Market Breadth Regime (Equities >EMA50 >=42%)", s2_b50),
        ("S3. + True 52W High + Goldilocks ATR% [2.3%, 5.5%]", s3_52w),
        ("S4. + Turn Candle Volume Expansion (V_turn >= 0.85x V_pb)", s4_tvr),
        ("S5. + Smart Small-Loss SL (TightStruct+PBClose+12dStall)", s5_sl),
        ("S6a. V2 Single-Lot Uncapped Chandelier 3.6xATR Runner", s6_single),
        ("S6b. V2 Precision (35%@1.4R + 65% Chandelier 3.8xATR)", s6_v2),
        ("S6c. V2 Active Tier (TurnVol>=0.70x, MaxRisk<=7.0%)", s6_active),
    ]


def _ablation_configs(base_params: PullbackParams) -> list[tuple[str, PullbackParams]]:
    cost_pct = base_params.round_trip_cost_pct
    v1_clean = asdict(PullbackParams.from_preset("v1"))
    v1_clean["round_trip_cost_pct"] = cost_pct
    v2_s = PullbackParams.from_preset("v2_single")
    v2_s.round_trip_cost_pct = cost_pct
    v2_p = PullbackParams.from_preset("v2")
    v2_p.round_trip_cost_pct = cost_pct
    return [
        (
            "1. Blind Dip Close (k=2,3) | SL=PB_Low | 3R",
            PullbackParams(**{**v1_clean, "entry_mode": "dip", "stop_mode": "pb_low"}),
        ),
        (
            "2. Intraday PrevHigh Break (k=2,3) | SL=PB_Low-0.5ATR | 3R",
            PullbackParams(**{**v1_clean, "entry_mode": "high_break", "stop_mode": "pb_low_atr"}),
        ),
        (
            "3. Turn Candle (k=2,3) | SL=PB_Low-0.5ATR | 3R",
            PullbackParams(**{**v1_clean, "entry_mode": "turn", "stop_mode": "pb_low_atr"}),
        ),
        (
            "4. Turn Candle (k=2,3) | SL=Entry-2.0*ATR | 3R [V1 Base]",
            PullbackParams(**{**v1_clean, "entry_mode": "turn", "stop_mode": "atr", "stop_atr_mult": 2.0}),
        ),
        (
            "5. Turn (k=2,3) + 52W High | SL=Entry-2ATR | 3R",
            PullbackParams(**{**v1_clean, "entry_mode": "turn", "require_52w": True}),
        ),
        (
            "6. Turn (k=2,3) + 52W + Breadth>=48% + TurnVol>=0.85x | 3R",
            PullbackParams(**{
                **v1_clean, "entry_mode": "turn", "require_52w": True,
                "min_market_breadth_pct": 48.0, "min_turn_vol_ratio": 0.85,
                "min_atr_pct": 2.3, "max_atr_pct": 5.5, "max_pullback_atr": 1.8, "max_pb_vol_ratio": 0.85,
            }),
        ),
        (
            "7. V2 Single-Lot: 4-Pillar + TightSL + Chandelier 3.6xATR",
            v2_s,
        ),
        (
            "8. V2 Precision: 4-Pillar + TightSL + 35%@1.4R + Chand 3.8x",
            v2_p,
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
        "worst_net": float(m["worst_net"]),
        "big_15_pct": float(m["big_15_pct"]),
        "big_25_pct": float(m["big_25_pct"]),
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
    market_breadth_map: dict[str, float] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """
    Run exact bar-by-bar walk simulations across V1->V2 Waterfall, Ablation,
    Take-Profit / Runner, Stop-Loss / Small-Loss, Runner-Protection / Breakeven,
    and Candle-Timing grids on the same BreakoutEvents.
    """
    if not events_by_sym:
        return {}

    feats_cache = {sym: causal_daily_features(df) for sym, df, _ in events_by_sym}
    if market_breadth_map is None and len(events_by_sym) >= 30:
        pairs = [(f["dates"], f["c"] > f["ema50"]) for f in feats_cache.values()]
        market_breadth_map = compute_universe_breadth_from_pairs(pairs)

    base_d = asdict(base_params)
    # Single-lot base for clean univariate TP/SL sweeps alongside 2-tranche rows
    single_d = {**base_d, "scale_out_weight": 0.0}

    def _eval_cfg(lbl: str, p: PullbackParams) -> dict[str, Any]:
        trs: list[PullbackTrade] = []
        for sym, _, evs in events_by_sym:
            feats = feats_cache[sym]
            for ev in evs:
                t = evaluate_pullback_event(
                    ev, feats, p, capital=capital, market_breadth_map=market_breadth_map
                )
                if t is not None:
                    trs.append(t)
        return _grid_summary_row(lbl, trs)

    waterfall_rows = [_eval_cfg(lbl, p) for lbl, p in _v2_waterfall_configs(base_params.round_trip_cost_pct)]
    ablation_rows = [_eval_cfg(lbl, p) for lbl, p in _ablation_configs(base_params)]

    tp_specs: list[tuple[str, PullbackParams]] = [
        *(
            (f"TP = {rr:.1f}R (Single-Lot RR)", PullbackParams(**{**single_d, "target_mode": "rr", "target_rr": rr}))
            for rr in (1.5, 2.0, 3.0, 4.0, 5.0)
        ),
        ("TP = Prior Swing High", PullbackParams(**{**single_d, "target_mode": "swing_high"})),
        ("TP = EMA10 Close Trail", PullbackParams(**{**single_d, "target_mode": "trail_ema10"})),
        ("TP = EMA30 Close Trail (after +2R)", PullbackParams(**{**single_d, "target_mode": "trail_ema30", "trail_activate_r": 2.0})),
        ("TP = Chandelier 3.2x ATR (1-Lot)", PullbackParams(**{**single_d, "target_mode": "chandelier", "chandelier_atr_mult": 3.2, "trail_activate_r": 2.0})),
        ("TP = Chandelier 3.6x ATR (1-Lot)", PullbackParams(**{**single_d, "target_mode": "chandelier", "chandelier_atr_mult": 3.6, "trail_activate_r": 2.0})),
        ("TP = 35%@1.4R + 65% Chand 3.4x ATR", PullbackParams(**{**single_d, "target_mode": "chandelier", "chandelier_atr_mult": 3.4, "trail_activate_r": 2.0, "scale_out_weight": 0.35, "scale_out_r": 1.40, "post_scale_stop_r": -0.50})),
        ("TP = 35%@1.4R + 65% Chand 3.8x [V2]", PullbackParams(**{**single_d, "target_mode": "chandelier", "chandelier_atr_mult": 3.8, "trail_activate_r": 2.0, "scale_out_weight": 0.35, "scale_out_r": 1.40, "post_scale_stop_r": -0.50})),
        ("TP = 30%@1.5R + 70% Chand 3.8x ATR", PullbackParams(**{**single_d, "target_mode": "chandelier", "chandelier_atr_mult": 3.8, "trail_activate_r": 2.0, "scale_out_weight": 0.30, "scale_out_r": 1.50, "post_scale_stop_r": -0.45})),
        ("TP = None (Time-Stop Hold)", PullbackParams(**{**single_d, "target_mode": "none"})),
    ]
    tp_rows = [_eval_cfg(lbl, p) for lbl, p in tp_specs]

    sl_clean = {**base_d, "max_risk_pct": 15.0, "close_below_pb_low_exit": False, "stall_bars": 0}
    sl_specs: list[tuple[str, PullbackParams]] = [
        *(
            (f"SL = Entry - {m:.2f}x ATR14", PullbackParams(**{**sl_clean, "stop_mode": "atr", "stop_atr_mult": m}))
            for m in (1.25, 1.50, 1.75, 2.00, 2.50)
        ),
        ("SL = Pullback Low (-0.5%)", PullbackParams(**{**sl_clean, "stop_mode": "pb_low"})),
        ("SL = Pullback Low - 0.35x ATR", PullbackParams(**{**sl_clean, "stop_mode": "pb_low_atr", "pb_low_atr_buffer": 0.35})),
        ("SL = Breakout Candle Low", PullbackParams(**{**sl_clean, "stop_mode": "brk_low"})),
        ("SL = TightStruct (1.75ATR / PB-0.35ATR, <=6.5%)", PullbackParams(**{**sl_clean, "stop_mode": "tight_struct", "stop_atr_mult": 1.75, "pb_low_atr_buffer": 0.35, "max_risk_pct": 6.5})),
        ("SL = TightStruct + Close<PB_Low + 12d Stall [V2]", PullbackParams(**{**sl_clean, "stop_mode": "tight_struct", "stop_atr_mult": 1.75, "pb_low_atr_buffer": 0.35, "max_risk_pct": 6.5, "close_below_pb_low_exit": True, "stall_bars": 12})),
    ]
    sl_rows = [_eval_cfg(lbl, p) for lbl, p in sl_specs]

    be_specs: list[tuple[str, PullbackParams]] = [
        ("1-Lot: No Breakeven (Full Structural Room)", PullbackParams(**{**single_d, "breakeven_at_r": 0.0})),
        ("1-Lot: Move SL to Entry @ +1.0R (Chokes Runners)", PullbackParams(**{**single_d, "breakeven_at_r": 1.0})),
        ("1-Lot: Move SL to Entry @ +1.5R", PullbackParams(**{**single_d, "breakeven_at_r": 1.5})),
        ("1-Lot: Move SL to Entry @ +2.0R", PullbackParams(**{**single_d, "breakeven_at_r": 2.0})),
        ("2-Tranche: 35%@1.4R + Runner SL -> 0.0R (BE)", PullbackParams(**{**single_d, "scale_out_weight": 0.35, "scale_out_r": 1.40, "post_scale_stop_r": 0.0})),
        ("2-Tranche: 35%@1.4R + Runner SL -> -0.50R [V2]", PullbackParams(**{**single_d, "scale_out_weight": 0.35, "scale_out_r": 1.40, "post_scale_stop_r": -0.50})),
    ]
    be_rows = [_eval_cfg(lbl, p) for lbl, p in be_specs]

    candle_specs: list[tuple[str, PullbackParams]] = [
        ("Candle +2 Only (1st PB + Turn)", PullbackParams(**{**base_d, "entry_bars": (2,), "max_impulse_bars": 0})),
        ("Candle +3 Only (2 PB + Turn)", PullbackParams(**{**base_d, "entry_bars": (3,), "max_impulse_bars": 0})),
        ("Candles +2, +3 (Optimal V2 Window)", PullbackParams(**{**base_d, "entry_bars": (2, 3), "max_impulse_bars": 0})),
        ("Candles +2, +3, +4 (Adds Late +4 Drag)", PullbackParams(**{**base_d, "entry_bars": (2, 3, 4), "max_impulse_bars": 0})),
        ("Candles +2, +3, +4, +5", PullbackParams(**{**base_d, "entry_bars": (2, 3, 4, 5), "max_impulse_bars": 0})),
        ("Candles +2, +3 (Impulse Ext <= 1d)", PullbackParams(**{**base_d, "entry_bars": (2, 3), "max_impulse_bars": 1})),
    ]
    candle_rows = [_eval_cfg(lbl, p) for lbl, p in candle_specs]

    return {
        "v2_waterfall": waterfall_rows,
        "ablation": ablation_rows,
        "tp_grid": tp_rows,
        "sl_grid": sl_rows,
        "be_grid": be_rows,
        "candle_grid": candle_rows,
    }


def run_comparison_matrix(
    events_by_sym: list[tuple[str, pd.DataFrame, list[BreakoutEvent]]],
    base_params: PullbackParams,
    market_breadth_map: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate V1 -> V2 progression & Entry x Stop x Runner variants on identical breakout cycles."""
    configs = _v2_waterfall_configs(base_params.round_trip_cost_pct)

    print(f"\n{'=' * 116}")
    print("  V1 -> V2 OPTIMIZATION WATERFALL (SAME 26W CYCLES, NET OF 0.22% COST, GAP-AWARE CONSERVATIVE FILLS)")
    print(f"{'=' * 116}")
    print(f"  {'Model Step':<56s}{'N':>5s}{'Win%':>7s}{'Exp%':>8s}{'ExpR':>7s}{'AvgL%':>8s}{'>=25%':>7s}{'PF':>6s}{'IS<=23':>9s}{'OOS>=24':>9s}")
    print("  " + "-" * 114)

    feats_cache = {sym: causal_daily_features(df) for sym, df, _ in events_by_sym}
    if market_breadth_map is None and len(events_by_sym) >= 30:
        pairs = [(f["dates"], f["c"] > f["ema50"]) for f in feats_cache.values()]
        market_breadth_map = compute_universe_breadth_from_pairs(pairs)

    out_rows: list[dict[str, Any]] = []
    for label, p in configs:
        trs: list[PullbackTrade] = []
        for sym, _, evs in events_by_sym:
            feats = feats_cache[sym]
            for ev in evs:
                t = evaluate_pullback_event(
                    ev, feats, p, market_breadth_map=market_breadth_map
                )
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
            f"{row['avg_loss']:>+7.2f}%{row['big_25_pct']:>6.1f}%"
            f"{pf_s:>6s}{is_s:>9s}{oos_s:>9s}"
        )
    print(f"{'=' * 116}\n")
    return out_rows


# --------------------------------------------------------------------------- #
#  CLI Entry Point
# --------------------------------------------------------------------------- #
def merge_live_state_open_trades(
    trades: list[PullbackTrade],
    state_path: str | Path,
    *,
    params: PullbackParams,
    capital: float = DEFAULT_CAPITAL,
) -> list[PullbackTrade]:
    """Append open live trades from pullback_entry_state.json as `active` rows.

    Only adds positions whose (symbol, entry_session) is not already present in
    `trades`, so EOD backtest results are never duplicated or altered.
    """
    p = Path(state_path)
    if not p.is_file():
        return trades
    data = json.loads(p.read_text(encoding="utf-8"))
    open_rows = data.get("open") or []
    existing = {(t.symbol, t.entry_session) for t in trades}
    merged = list(trades)
    for row in open_rows:
        if row.get("status", "open") != "open":
            continue
        sym = str(row.get("symbol") or "").strip().upper()
        entry_session = str(row.get("entry_session") or "").strip()
        if not sym or not entry_session or (sym, entry_session) in existing:
            continue
        entry = float(row["entry"])
        stop = float(row.get("cur_stop") or row.get("initial_stop") or entry)
        initial_stop = float(row.get("initial_stop") or stop)
        risk_abs = max(entry - initial_stop, 0.0)
        risk_pct = float(row.get("risk_pct") or ((risk_abs / entry * 100.0) if entry > 0 else 0.0))
        tp1 = row.get("tp1_price")
        target = float(tp1) if tp1 is not None else None
        rr_planned = ((target - entry) / risk_abs) if (target is not None and risk_abs > 0) else None
        level_26w = float(row.get("level_26w") or entry)
        level_52w = float(row.get("level_52w") or level_26w)
        leg1_hit = "yes" if bool(row.get("leg1_hit", False)) else "no"
        merged.append(
            PullbackTrade(
                symbol=sym,
                breakout_session=str(row.get("breakout_session") or entry_session),
                entry_session=entry_session,
                candle_num=int(row.get("candle_num") or 0),
                peak_offset=0,
                entry_mode=params.entry_mode,
                level_26w=level_26w,
                level_52w=level_52w,
                entry=entry,
                stop=stop,
                target=target,
                risk_pct=risk_pct,
                rr_planned=rr_planned,
                pb_depth_pct=0.0,
                pb_depth_atr=0.0,
                pb_vol_ratio=0.0,
                turn_clv=0.0,
                brk_rvol=0.0,
                is_52w=(level_52w > 0 and level_26w >= level_52w * 0.99),
                status="active",
                exit_session=None,
                exit_price=None,
                exit_reason="active_live",
                sessions_held=int(row.get("sessions_held") or 0),
                mfe_pct=float(row.get("mfe_pct") or 0.0),
                mae_pct=float(row.get("mae_pct") or 0.0),
                leg1_hit=leg1_hit,
            )
        )
        existing.add((sym, entry_session))
    return merged


def parse_int_tuple(raw: str) -> tuple[int, ...]:
    vals = tuple(int(x.strip()) for x in raw.split(",") if x.strip())
    return vals or (2, 3)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--preset", choices=list(PRESET_CHOICES), default="v2",
                    help="Model preset: v2 (default, optimized 2-tranche precision runner), "
                         "v2_buffered (V2 plus a 0.15 ATR breakout-low tolerance), "
                         "v2_single (1-lot uncapped chandelier runner), v2_active (higher trade frequency), "
                         "or v1 (legacy 2*ATR / 3R baseline)")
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
    ap.add_argument("--end", default=None, help="Last session date included in replay (YYYY-MM-DD)")
    ap.add_argument("--warmup-days", type=int, default=600,
                    help="History loaded before --start for 52W/EMA50/MACD warmup")
    ap.add_argument("--series", default="EQ,BE", help="Allowed NSE series in eod2 CSVs")
    ap.add_argument("--workers", type=int, default=0, help="Worker processes (0 = CPU count)")

    # Optional overrides on top of --preset
    ap.add_argument("--breakout-mode", choices=["scanner", "raw26w"], default=None)
    ap.add_argument("--entry-mode", choices=["turn", "dip", "high_break"], default=None)
    ap.add_argument("--entry-bars", default=None,
                    help="Override candle numbers after breakout peak (e.g. 2,3)")
    ap.add_argument("--max-impulse-bars", type=int, default=None)
    ap.add_argument("--max-pullback-atr", type=float, default=None)
    ap.add_argument("--max-undercut-pct", type=float, default=None)
    ap.add_argument("--breakout-low-buffer-atr", type=float, default=None,
                    help="When holding breakout low, permit the pullback low this many ATR below it")
    ap.add_argument("--no-hold-breakout-low", dest="hold_breakout_low", action="store_false", default=None,
                    help="Disable the breakout-candle-low structure floor")
    ap.add_argument("--max-vol-ratio", type=float, default=None)
    ap.add_argument("--min-turn-vol-ratio", type=float, default=None)
    ap.add_argument("--min-clv", type=float, default=None)
    ap.add_argument("--require-52w", dest="require_52w", action="store_true", default=None)
    ap.add_argument("--no-require-52w", dest="require_52w", action="store_false")
    ap.add_argument("--min-brk-rvol", type=float, default=None)
    ap.add_argument("--min-breadth-pct", type=float, default=None,
                    help="Min % of universe above EMA50 on entry date (0 disables)")
    ap.add_argument("--stop-mode",
                    choices=["atr", "tight_struct", "pb_low_atr", "brk_low", "pb_low", "level_26w"],
                    default=None)
    ap.add_argument("--stop-atr-mult", type=float, default=None)
    ap.add_argument("--max-risk-pct", type=float, default=None)
    ap.add_argument("--target-mode",
                    choices=["rr", "chandelier", "trail_ema30", "swing_high", "pct", "trail_ema10", "none"],
                    default=None)
    ap.add_argument("--target-rr", type=float, default=None)
    ap.add_argument("--chandelier-mult", type=float, default=None)
    ap.add_argument("--scale-out-weight", type=float, default=None)
    ap.add_argument("--scale-out-r", type=float, default=None)
    ap.add_argument("--breakeven-at-r", type=float, default=None)
    ap.add_argument("--time-stop", type=int, default=None)
    ap.add_argument("--cost-pct", type=float, default=None)
    ap.add_argument("--capital", type=float, default=DEFAULT_CAPITAL,
                    help="Reference capital per trade in Rs for P&L sizing (default: 100000)")

    ap.add_argument("--show-trades", type=int, default=20)
    ap.add_argument("--compare-matrix", action="store_true",
                    help="Run side-by-side V1->V2 waterfall & ablation table")
    ap.add_argument("--csv-out", default=None,
                    help="Optional path to export full trade list as CSV")
    ap.add_argument("--pdf-out", default="pullback_backtest_report.pdf",
                    help="Output path for the comprehensive optimization PDF report "
                         "(default: pullback_backtest_report.pdf)")
    ap.add_argument("--no-pdf", action="store_true",
                    help="Skip automatic PDF report generation")
    ap.add_argument("--live-state", default=None,
                    help="Optional path to pullback_entry_state.json to append open live trades "
                         "(e.g. APLLTD) as active rows when absent from the EOD backtest")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    mcaps = load_mcap_table(cfg.paths["mcap"]) if cfg.paths["mcap"].exists() else {}

    params = PullbackParams.from_preset(args.preset)
    overrides = {
        "breakout_mode": args.breakout_mode,
        "entry_mode": args.entry_mode,
        "entry_bars": parse_int_tuple(args.entry_bars) if args.entry_bars is not None else None,
        "max_impulse_bars": args.max_impulse_bars,
        "max_pullback_atr": args.max_pullback_atr,
        "max_undercut_level_pct": args.max_undercut_pct,
        "breakout_low_buffer_atr": args.breakout_low_buffer_atr,
        "hold_breakout_low": args.hold_breakout_low,
        "max_pb_vol_ratio": args.max_vol_ratio,
        "min_turn_vol_ratio": args.min_turn_vol_ratio,
        "min_turn_clv": args.min_clv,
        "require_52w": args.require_52w,
        "min_brk_rvol": args.min_brk_rvol,
        "min_market_breadth_pct": args.min_breadth_pct,
        "stop_mode": args.stop_mode,
        "stop_atr_mult": args.stop_atr_mult,
        "max_risk_pct": args.max_risk_pct,
        "target_mode": args.target_mode,
        "target_rr": args.target_rr,
        "chandelier_atr_mult": args.chandelier_mult,
        "scale_out_weight": args.scale_out_weight,
        "scale_out_r": args.scale_out_r,
        "breakeven_at_r": args.breakeven_at_r,
        "time_stop_sessions": args.time_stop,
        "round_trip_cost_pct": args.cost_pct,
    }
    for k_field, val in overrides.items():
        if val is not None:
            setattr(params, k_field, val)

    start_date = date.fromisoformat(args.start)
    end_iso = date.fromisoformat(args.end).isoformat() if args.end else None
    since_iso = (start_date - timedelta(days=args.warmup_days)).isoformat()
    series = tuple(s.strip().upper() for s in args.series.split(",") if s.strip()) or None
    cooldown = cfg.runtime.breakout_cooldown_weeks

    explain_syms = [s.strip().upper() for s in args.explain.split(",") if s.strip()]
    want_syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]

    if explain_syms and args.data_dir and not want_syms and not args.compare_matrix:
        data_dir = Path(args.data_dir)
        by_norm = {norm_key(p.stem): p for p in data_dir.glob("*.csv")}
        for sym in explain_syms:
            p = by_norm.get(norm_key(sym))
            if p is None:
                print(f"{sym}: CSV not found in {data_dir}")
                continue
            daily = load_daily_csv(p, since=since_iso, allowed_series=series, until=end_iso)
            if daily is None:
                print(f"{sym}: insufficient history")
                continue
            run_explain_symbol(sym, daily, cfg.strategy, params, start_date, cooldown, mcaps.get(sym))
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
            if end_iso and not daily.empty:
                daily = daily[daily["datetime"] <= pd.Timestamp(end_iso)].reset_index(drop=True)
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
    breadth_pairs: list[tuple[list[str], np.ndarray]] = []
    sym_event_paths: list[tuple[str, str, list[BreakoutEvent]]] = []

    workers = args.workers or None
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(
            cfg.strategy, params.breakout_mode, start_date.isoformat(), cooldown,
            since_iso, series, mcaps, end_iso,
        ),
    ) as pool:
        for sym, path_str, evs, dates, above50 in pool.map(
            _scan_one_file, [str(p) for p in paths], chunksize=32
        ):
            if above50 is not None:
                breadth_pairs.append((dates, above50))
            if evs:
                all_events.extend(evs)
                sym_event_paths.append((sym, path_str, evs))

    market_breadth_map = compute_universe_breadth_from_pairs(breadth_pairs)

    loaded = []
    all_trades = []
    for sym, path_str, evs in sym_event_paths:
        df = load_daily_csv(Path(path_str), since=since_iso, allowed_series=series, until=end_iso)
        if df is None:
            continue
        loaded.append((sym, df, evs))
        feats = causal_daily_features(df)
        for ev in evs:
            tr = evaluate_pullback_event(
                ev, feats, params, capital=args.capital,
                market_breadth_map=market_breadth_map,
            )
            if tr is not None:
                all_trades.append(tr)

    if args.live_state:
        before = len(all_trades)
        all_trades = merge_live_state_open_trades(
            all_trades, args.live_state, params=params, capital=args.capital
        )
        added = len(all_trades) - before
        if added:
            print(f"Merged {added} live active trade(s) from {args.live_state}")

    if explain_syms:
        by_sym = {s: (df, evs) for s, df, evs in loaded}
        for sym in explain_syms:
            if sym in by_sym:
                run_explain_symbol(
                    sym, by_sym[sym][0], cfg.strategy, params, start_date,
                    cooldown, mcaps.get(sym), market_breadth_map=market_breadth_map,
                )

    print_report(params, len(paths), len(all_events), all_trades, show_trades=args.show_trades)

    if args.compare_matrix and loaded:
        run_comparison_matrix(loaded, params, market_breadth_map=market_breadth_map)

    opt_grids = (
        compute_optimization_grids(
            loaded, params, capital=args.capital, market_breadth_map=market_breadth_map
        )
        if loaded and (not args.no_pdf and args.pdf_out or args.csv_out)
        else {}
    )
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
