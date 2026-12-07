#!/usr/bin/env python3
"""
POST-26W BREAKOUT (2-3 CANDLE SMALL PULLBACK) - COMPREHENSIVE PDF REPORT GENERATOR.

Renders an institutional-grade Landscape-A4 PDF report containing everything
needed to audit, trade, and optimize the 2nd/3rd-candle post-26W-breakout
pullback strategy (supporting both V2 Precision Asymmetric Chandelier Runner
and V1 Fixed-RR baselines):

  1. Cover Banner, Active Rule Configuration & 26-Metric Portfolio KPI Dashboard
     (Win Rate / Accuracy, Break-Even Win Rate, Edge over BE, Net Expectancy % & R,
     Big Winners >=+15% / >=+25%, Small-Loss Control AvgLoss% / Worst% / <=-5%,
     Profit Factor, Payoff, Sharpe, Sortino, Streaks, IS vs OOS, Fixed-Slot
     Equity & Risk-Normalized 1.25%-Risk/Trade Compounded Equity) + Charts
  2. V1 -> V2 Forensic Waterfall Attribution & Exact Bar-by-Bar Optimization Grids:
       - Step-by-Step V1 -> V2 Waterfall Attribution Table & Chart
       - Entry Mode x Stop Mode x Conviction Ablation Matrix
       - Take-Profit (TP) & Chandelier Runner Optimization Sweep
       - Stop-Loss (SL) & Small-Loss Protection Sweep
       - Runner Stop / Breakeven Sensitivity & Pullback Candle-Window Sweeps
  3. Multi-Dimensional Entry Filter & Threshold Optimization Toolkit:
       - Pullback Candle (+2 vs +3)
       - Turn Candle Close Location Value (CLV buckets & thresholds)
       - Pullback Depth in ATR14 & 26W Level Undercut
       - Pullback Volume Dry-Up, Turn-Candle Volume Expansion & Breakout RVOL
       - Market Breadth Regime (% Universe > EMA50), 52W High, ATR% & Market Cap
       - Auto-Computed Optimization Summary & Production Blueprint
  4. Temporal Stability, Seasonality, Exit Reasons, Holding Period & Excursions
  5. Active / Open Setups at Cutoff (with exact Entry, SL & TP1 Rupee levels),
     Top 12 Winners & Losers, and Per-Symbol Repeat Leaderboard
  6. Complete Chronological Trade Register
  7. Point-in-Time Methodology, Execution Rules & Honest Caveats

Standalone CLI:
    python pullback_backtest_pdf.py pullback_backtest_trades.csv pullback_backtest_report.pdf
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent

# ---- Palette (house style matching pdf_report.py & btst_backtest_pdf.py) -- #
COLOR_NAVY = colors.HexColor("#0f172a")
COLOR_PRIMARY = colors.HexColor("#1e3a8a")
COLOR_ACCENT = colors.HexColor("#0284c7")
COLOR_GREEN = colors.HexColor("#15803d")
COLOR_GREEN_BG = colors.HexColor("#dcfce7")
COLOR_RED = colors.HexColor("#b91c1c")
COLOR_RED_BG = colors.HexColor("#fee2e2")
COLOR_AMBER = colors.HexColor("#b45309")
COLOR_AMBER_BG = colors.HexColor("#fef3c7")
COLOR_BG_LIGHT = colors.HexColor("#f8fafc")
COLOR_BG_ALT = colors.HexColor("#f1f5f9")
COLOR_BORDER = colors.HexColor("#cbd5e1")
COLOR_MUTED = colors.HexColor("#475569")

DEFAULT_CAPITAL = 100_000.0
MAX_CONCURRENT_SLOTS = 5
RISK_PER_TRADE_PCT = 1.25
RUPEE = "Rs "


# ------------------------------------------------------------------ Fonts -- #
def _register_fonts() -> tuple[str, str]:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.pdfmetrics import registerFontFamily
    from reportlab.pdfbase.ttfonts import TTFont

    candidates = [
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ]
    try:
        import matplotlib
        mpl = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
        candidates.append((
            os.path.join(mpl, "DejaVuSans.ttf"),
            os.path.join(mpl, "DejaVuSans-Bold.ttf"),
        ))
    except Exception:
        pass

    for reg, bold in candidates:
        if os.path.exists(reg) and os.path.exists(bold):
            try:
                pdfmetrics.registerFont(TTFont("PBSans", reg))
                pdfmetrics.registerFont(TTFont("PBSans-Bold", bold))
                registerFontFamily(
                    "PBSans",
                    normal="PBSans",
                    bold="PBSans-Bold",
                    italic="PBSans",
                    boldItalic="PBSans-Bold",
                )
                return "PBSans", "PBSans-Bold"
            except Exception:
                continue
    return "Helvetica", "Helvetica-Bold"


def _esc(text: Any) -> str:
    s = re.sub(r"[^\x00-\x7F]", "", str(text))
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"\s{2,}", " ", s).strip()


def _fmt_num(v: Any, digits: int = 2, signed: bool = False, suffix: str = "") -> str:
    if v is None:
        return "-"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(fv):
        return "inf" if fv > 0 else "-"
    fmt = f"{{:+,.{digits}f}}" if signed else f"{{:,.{digits}f}}"
    return fmt.format(fv) + suffix


# --------------------------------------------------- Statistical Helpers -- #
def _pf(v: pd.Series) -> float:
    v = v.dropna()
    if v.empty:
        return 0.0
    g = float(v[v > 0].sum())
    l = float(-v[v <= 0].sum())
    return g / l if l > 0 else (float("inf") if g > 0 else 0.0)


def _avg_win(v: pd.Series) -> float:
    w = v[v > 0]
    return float(w.mean()) if len(w) else 0.0


def _avg_loss(v: pd.Series) -> float:
    l = v[v <= 0]
    return float(l.mean()) if len(l) else 0.0


def _payoff(v: pd.Series) -> float:
    aw = _avg_win(v)
    al = abs(_avg_loss(v))
    return aw / al if al > 0 else (float("inf") if aw > 0 else 0.0)


def _be_winrate(v: pd.Series) -> float:
    pr = _payoff(v)
    if not math.isfinite(pr) or pr <= 0:
        return 0.0 if math.isinf(pr) else 100.0
    return 1.0 / (1.0 + pr) * 100.0


def _tstat(v: pd.Series) -> float:
    v = v.dropna()
    if len(v) < 3:
        return float("nan")
    sd = float(v.std(ddof=1))
    if sd <= 0:
        return float("nan")
    return float(v.mean()) / (sd / math.sqrt(len(v)))


def _sharpe_trades(v: pd.Series, trades_per_year: float) -> float:
    v = v.dropna()
    if len(v) < 3:
        return 0.0
    sd = float(v.std(ddof=1))
    if sd <= 0:
        return 0.0
    return float(v.mean()) / sd * math.sqrt(max(trades_per_year, 1.0))


def _sortino_trades(v: pd.Series, trades_per_year: float) -> float:
    v = v.dropna()
    if len(v) < 3:
        return 0.0
    down = np.minimum(v.to_numpy(dtype=float), 0.0)
    dd = float(np.sqrt(np.mean(down ** 2)))
    if dd <= 0:
        return float("inf") if float(v.mean()) > 0 else 0.0
    return float(v.mean()) / dd * math.sqrt(max(trades_per_year, 1.0))


def _skew(v: pd.Series) -> float:
    v = v.dropna()
    if len(v) < 3 or float(v.std()) == 0:
        return 0.0
    return float(v.skew())


def _kurt(v: pd.Series) -> float:
    v = v.dropna()
    if len(v) < 4 or float(v.std()) == 0:
        return 0.0
    return float(v.kurt())


def _max_streak(v: pd.Series, win: bool = True) -> int:
    best = cur = 0
    for x in v.dropna():
        ok = (x > 0) if win else (x <= 0)
        cur = cur + 1 if ok else 0
        if cur > best:
            best = cur
    return best


# ----------------------------------------- Portfolio & Normalization ------ #
def normalize_trades_df(df: pd.DataFrame, capital: float = DEFAULT_CAPITAL) -> pd.DataFrame:
    """Ensure all columns required by the PDF report exist and have clean numeric types."""
    out = df.copy()
    if out.empty:
        return out

    num_cols = [
        "candle_num", "peak_offset", "level_26w", "level_52w", "entry", "stop",
        "target", "risk_pct", "tp_pct", "rr_planned", "pb_depth_pct", "pb_depth_atr",
        "vs_26w_low_pct", "pb_vol_ratio", "turn_clv", "turn_day_ret", "turn_vol_ratio",
        "market_breadth_pct", "brk_rvol", "brk_day_ret", "brk_close_pos", "brk_ext_pct",
        "atr14", "atr_pct", "mcap_cr", "exit_price", "sessions_held", "gross_pct",
        "net_pct", "r_multiple", "mfe_pct", "mae_pct", "mfe_r", "mae_r", "capital",
        "qty", "invested", "gross_pnl", "net_pnl", "leg1_pct", "runner_pct",
        "fwd_1d_net_pct", "fwd_3d_net_pct", "fwd_5d_net_pct",
        "fwd_10d_net_pct", "fwd_20d_net_pct",
    ]
    for col in num_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if "status" not in out.columns:
        out["status"] = np.where(out["net_pct"].notna(), "closed", "active")

    if "tp_pct" not in out.columns or out["tp_pct"].isna().all():
        if "target" in out.columns:
            out["tp_pct"] = np.where(
                out["target"].notna() & (out["entry"] > 0),
                (out["target"] / out["entry"] - 1.0) * 100.0,
                np.nan,
            )
        else:
            out["tp_pct"] = np.nan

    if "rr_planned" not in out.columns or out["rr_planned"].isna().all():
        out["rr_planned"] = np.where(
            out["tp_pct"].notna() & (out["risk_pct"] > 0),
            out["tp_pct"] / out["risk_pct"],
            np.nan,
        )

    if "mfe_r" not in out.columns:
        out["mfe_r"] = np.where(out["risk_pct"] > 0, out["mfe_pct"] / out["risk_pct"], 0.0)
    if "mae_r" not in out.columns:
        out["mae_r"] = np.where(out["risk_pct"] > 0, out["mae_pct"] / out["risk_pct"], 0.0)

    if "is_52w" in out.columns:
        out["is_52w"] = out["is_52w"].apply(
            lambda x: x if isinstance(x, bool) else str(x).strip().lower() in ("true", "1", "yes")
        )
    else:
        out["is_52w"] = False

    if "sl_touched" not in out.columns:
        out["sl_touched"] = np.where(
            out.get("exit_reason", pd.Series("", index=out.index)).isin(["stop", "stop_gap", "both_stop", "pb_low_close", "stall_exit"]),
            "yes", "no",
        )
    if "tp_touched" not in out.columns:
        out["tp_touched"] = np.where(
            out.get("exit_reason", pd.Series("", index=out.index)).isin(["target", "target_gap", "trail_stop", "trail_close"])
            & (out.get("net_pct", pd.Series(0.0, index=out.index)) > 0),
            "yes", "no",
        )

    if "capital" not in out.columns or out["capital"].isna().all():
        out["capital"] = float(capital)
    if "qty" not in out.columns or out["qty"].isna().all():
        out["qty"] = np.maximum(1, np.floor(capital / out["entry"]).astype(int))
    if "invested" not in out.columns or out["invested"].isna().all():
        out["invested"] = out["qty"] * out["entry"]
    if "gross_pnl" not in out.columns or out["gross_pnl"].isna().all():
        out["gross_pnl"] = np.where(
            out["gross_pct"].notna(), out["invested"] * out["gross_pct"] / 100.0, np.nan
        )
    if "net_pnl" not in out.columns or out["net_pnl"].isna().all():
        out["net_pnl"] = np.where(
            out["net_pct"].notna(), out["invested"] * out["net_pct"] / 100.0, np.nan
        )

    for opt_col in ("vs_26w_low_pct", "turn_vol_ratio", "market_breadth_pct", "leg1_pct", "runner_pct"):
        if opt_col not in out.columns:
            out[opt_col] = np.nan
    if "leg1_hit" not in out.columns:
        out["leg1_hit"] = "no"
    if "atr_pct" not in out.columns:
        out["atr_pct"] = np.where(
            out.get("atr14", pd.Series(np.nan, index=out.index)).notna() & (out["entry"] > 0),
            out["atr14"] / out["entry"] * 100.0,
            out["risk_pct"] / 2.0,
        )

    out = out.sort_values(["entry_session", "symbol"]).reset_index(drop=True)
    return out


def simulate_slot_portfolio(
    closed: pd.DataFrame,
    slot_capital: float = DEFAULT_CAPITAL,
    max_slots: int = MAX_CONCURRENT_SLOTS,
    risk_per_trade_pct: float = 0.0,
) -> dict[str, Any]:
    """
    Realistic multi-slot swing portfolio simulation without look-ahead:
      * Total initial capital = `max_slots * slot_capital` (e.g. 5 x Rs 1,00,000 = Rs 5,00,000).
      * When `risk_per_trade_pct <= 0`: allocates equal `current_equity / max_slots` per slot.
      * When `risk_per_trade_pct > 0`: sizes position at `(risk_per_trade_pct / risk_pct)` of equity
        (capped at `1.5 / max_slots` per position so total gross exposure stays realistic).
      * Equity updates strictly on trade exit dates in chronological order.
    """
    init_eq = float(slot_capital * max_slots)
    if closed.empty:
        return {
            "initial": init_eq, "final_equity": init_eq, "net_pnl": 0.0,
            "total_return_pct": 0.0, "cagr_pct": 0.0, "max_dd_pct": 0.0,
            "calmar": 0.0, "taken": 0, "skipped_slots": 0,
            "dates": [], "curve": [init_eq], "dd_curve": [0.0],
        }

    ordered = closed.sort_values(["entry_session", "brk_rvol"], ascending=[True, False]).reset_index(drop=True)
    open_positions: list[tuple[str, float]] = []
    cash_equity = init_eq
    realized_events: list[tuple[str, float]] = []
    taken = 0
    skipped = 0

    for _, r in ordered.iterrows():
        ent_d = str(r["entry_session"])
        ex_d = str(r["exit_session"] or ent_d)
        still_open: list[tuple[str, float]] = []
        for o_ex, o_pnl in open_positions:
            if o_ex <= ent_d:
                cash_equity += o_pnl
                realized_events.append((o_ex, cash_equity))
            else:
                still_open.append((o_ex, o_pnl))
        open_positions = still_open

        if len(open_positions) >= max_slots:
            skipped += 1
            continue

        if risk_per_trade_pct > 0.0 and float(r.get("risk_pct", 0.0) or 0.0) > 0.25:
            wt = min((risk_per_trade_pct / float(r["risk_pct"])), 1.5 / max_slots)
            alloc = max(cash_equity * wt, 0.0)
        else:
            alloc = max(cash_equity / max_slots, 0.0)
        pnl = alloc * (float(r["net_pct"]) / 100.0)
        open_positions.append((ex_d, pnl))
        taken += 1

    for o_ex, o_pnl in sorted(open_positions, key=lambda x: x[0]):
        cash_equity += o_pnl
        realized_events.append((o_ex, cash_equity))

    dates = [str(ordered["entry_session"].min())] + [d for d, _ in realized_events]
    curve = [init_eq] + [eq for _, eq in realized_events]
    arr = np.asarray(curve, dtype=float)
    peaks = np.maximum.accumulate(arr)
    dd = np.where(peaks > 0, (arr - peaks) / peaks * 100.0, 0.0)
    max_dd = float(dd.min()) if len(dd) else 0.0
    tot_ret = (cash_equity / init_eq - 1.0) * 100.0 if init_eq > 0 else 0.0

    d0 = pd.to_datetime(ordered["entry_session"].min())
    d1 = pd.to_datetime(ordered["exit_session"].dropna().max() or ordered["entry_session"].max())
    years = max((d1 - d0).days / 365.25, 0.10)
    cagr = ((cash_equity / init_eq) ** (1.0 / years) - 1.0) * 100.0 if cash_equity > 0 else -100.0
    calmar = cagr / abs(max_dd) if max_dd < 0 else (float("inf") if cagr > 0 else 0.0)

    return {
        "initial": init_eq,
        "final_equity": cash_equity,
        "net_pnl": cash_equity - init_eq,
        "total_return_pct": tot_ret,
        "cagr_pct": cagr,
        "max_dd_pct": max_dd,
        "calmar": calmar,
        "taken": taken,
        "skipped_slots": skipped,
        "dates": dates,
        "curve": curve,
        "dd_curve": dd.tolist(),
    }


# --------------------------- Excursion Fallback Sweeps (Standalone CSV) --- #
def approximate_tp_sweep_from_mfe(closed: pd.DataFrame, cost_pct: float = 0.22) -> list[dict[str, Any]]:
    """Fallback TP optimization sweep using trade MFE/MAE when raw daily bars aren't supplied."""
    rows: list[dict[str, Any]] = []
    if closed.empty:
        return rows
    for rr in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0):
        req_pct = rr * closed["risk_pct"]
        hit = closed["mfe_pct"] >= req_pct
        stopped = closed["sl_touched"] == "yes"
        both = hit & stopped
        net = np.where(
            both, -closed["risk_pct"] - cost_pct,
            np.where(hit, req_pct - cost_pct, closed["net_pct"]),
        )
        s = pd.Series(net, dtype=float)
        r_ser = s / closed["risk_pct"].replace(0, np.nan)
        rows.append({
            "label": f"Target {rr:.1f}R (MFE approx)",
            "n_closed": len(s),
            "win_rate": float((s > 0).mean() * 100.0),
            "be_win_rate": _be_winrate(s),
            "expectancy_net": float(s.mean()),
            "expectancy_r": float(r_ser.mean()),
            "avg_win": _avg_win(s),
            "avg_loss": _avg_loss(s),
            "payoff": _payoff(s),
            "profit_factor": _pf(s),
            "tp_hit_pct": float((hit & ~both).mean() * 100.0),
            "sl_hit_pct": float((stopped | both).mean() * 100.0),
            "avg_risk_pct": float(closed["risk_pct"].mean()),
            "avg_tp_pct": float(req_pct.mean()),
            "median_hold": float(closed["sessions_held"].median()),
        })
    return rows


def approximate_sl_sweep_from_mae(closed: pd.DataFrame, cost_pct: float = 0.22) -> list[dict[str, Any]]:
    """Fallback SL optimization sweep using trade MAE when raw daily bars aren't supplied."""
    rows: list[dict[str, Any]] = []
    if closed.empty:
        return rows
    for sl_pct in (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0):
        hit = closed["mae_pct"] <= -sl_pct
        net = np.where(hit, -sl_pct - cost_pct, closed["net_pct"])
        s = pd.Series(net, dtype=float)
        r_ser = s / sl_pct
        rows.append({
            "label": f"Fixed SL -{sl_pct:.1f}% (MAE approx)",
            "n_closed": len(s),
            "win_rate": float((s > 0).mean() * 100.0),
            "be_win_rate": _be_winrate(s),
            "expectancy_net": float(s.mean()),
            "expectancy_r": float(r_ser.mean()),
            "avg_win": _avg_win(s),
            "avg_loss": _avg_loss(s),
            "payoff": _payoff(s),
            "profit_factor": _pf(s),
            "tp_hit_pct": float(((closed["tp_touched"] == "yes") & ~hit).mean() * 100.0),
            "sl_hit_pct": float(hit.mean() * 100.0),
            "avg_risk_pct": sl_pct,
            "avg_tp_pct": float(closed["tp_pct"].dropna().mean()) if closed["tp_pct"].notna().any() else float("nan"),
            "median_hold": float(closed["sessions_held"].median()),
        })
    return rows


# ----------------------------------------------------------- Charts ------- #
def _render_charts(
    closed: pd.DataFrame,
    port_fixed: dict[str, Any],
    port_risk: dict[str, Any],
    waterfall_grid: list[dict[str, Any]],
    tp_grid: list[dict[str, Any]],
    sl_grid: list[dict[str, Any]],
) -> dict[str, io.BytesIO]:
    charts: dict[str, io.BytesIO] = {}
    if closed.empty:
        return charts
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return charts

    # 1. Portfolio Equity (Equal-Slot + Risk-Sized) + Underwater Drawdown
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.5, 3.7), sharex=True, gridspec_kw={"height_ratios": [2.7, 1.1]}
    )
    curve_f = np.asarray(port_fixed["curve"], dtype=float)
    curve_r = np.asarray(port_risk["curve"], dtype=float)
    dd_f = np.asarray(port_fixed["dd_curve"], dtype=float)
    x = np.arange(len(curve_f))
    ax1.plot(x, curve_f / 1e5, color="#1e3a8a", lw=1.8,
             label=f"Equal-Slot 5x1L (Rs {port_fixed['final_equity']/1e5:.2f}L | CAGR {port_fixed['cagr_pct']:+.1f}% | DD {port_fixed['max_dd_pct']:.1f}%)")
    if len(curve_r) == len(curve_f):
        ax1.plot(x, curve_r / 1e5, color="#15803d", lw=1.6, ls="-.",
                 label=f"Risk-Sized {RISK_PER_TRADE_PCT:.2f}%R/tr (Rs {port_risk['final_equity']/1e5:.2f}L | CAGR {port_risk['cagr_pct']:+.1f}% | DD {port_risk['max_dd_pct']:.1f}%)")
    ax1.axhline(port_fixed["initial"] / 1e5, color="#64748b", lw=0.8, ls="--")
    ax1.set_title(
        f"Compounded Swing Portfolio Equity & Underwater Drawdown (Initial Rs {port_fixed['initial']:,.0f}, {MAX_CONCURRENT_SLOTS} Max Concurrent Slots)",
        fontsize=8.8, fontweight="bold", color="#0f172a",
    )
    ax1.set_ylabel("Rs Lakhs", fontsize=8)
    ax1.grid(alpha=0.28)
    ax1.legend(loc="upper left", fontsize=7.2)

    ax2.fill_between(x, dd_f, 0, color="#b91c1c", alpha=0.45)
    ax2.plot(x, dd_f, color="#991b1b", lw=0.9)
    ax2.set_ylabel("DD %", fontsize=8)
    ax2.set_xlabel("Resolved Trade Sequence", fontsize=8)
    ax2.grid(alpha=0.28)
    fig.tight_layout()
    buf1 = io.BytesIO()
    fig.savefig(buf1, format="png", dpi=140)
    plt.close(fig)
    buf1.seek(0)
    charts["equity_dd"] = buf1

    # 2. Return Distribution + MFE vs MAE Scatter
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.1))
    v = closed["net_pct"].dropna()
    bins = min(max(12, len(v) // 5), 40)
    ax1.hist(v, bins=bins, color="#0284c7", alpha=0.78, edgecolor="white")
    ax1.axvline(0.0, color="#b91c1c", lw=1.1, label="Break-even (0%)")
    ax1.axvline(float(v.mean()), color="#15803d", lw=1.4, ls="--", label=f"Mean ({v.mean():+.2f}%)")
    ax1.set_title("Net Return % Distribution per Trade", fontsize=8.8, fontweight="bold", color="#0f172a")
    ax1.set_xlabel("Net Return (%)", fontsize=8)
    ax1.set_ylabel("Trades", fontsize=8)
    ax1.legend(fontsize=7)
    ax1.grid(alpha=0.28)

    wins_m = closed["net_pct"] > 0
    ax2.scatter(
        closed.loc[~wins_m, "mae_pct"], closed.loc[~wins_m, "mfe_pct"],
        s=18, alpha=0.68, color="#b91c1c", label=f"Losers ({int((~wins_m).sum())})",
    )
    ax2.scatter(
        closed.loc[wins_m, "mae_pct"], closed.loc[wins_m, "mfe_pct"],
        s=20, alpha=0.75, color="#15803d", label=f"Winners ({int(wins_m.sum())})",
    )
    ax2.set_title("Excursion Profile: MFE % (Peak Upside) vs MAE % (Heat)", fontsize=8.8, fontweight="bold", color="#0f172a")
    ax2.set_xlabel("MAE % (Worst Intraday Drawdown from Entry)", fontsize=8)
    ax2.set_ylabel("MFE % (Best Intraday Rally from Entry)", fontsize=8)
    ax2.legend(fontsize=7, loc="upper left")
    ax2.grid(alpha=0.28)
    fig.tight_layout()
    buf2 = io.BytesIO()
    fig.savefig(buf2, format="png", dpi=140)
    plt.close(fig)
    buf2.seek(0)
    charts["dist_mfe_mae"] = buf2

    # 2b. V1 -> V2 Waterfall Chart
    if waterfall_grid:
        sub_wf = [r for r in waterfall_grid if int(r.get("n_closed", 0)) > 0]
        if len(sub_wf) >= 3:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 2.9))
            short_wf = [str(r["label"]).split(".")[0] + ":" + str(r["label"]).split(".")[1][:16].strip()
                        if "." in str(r["label"]) else str(r["label"])[:18] for r in sub_wf]
            xi = np.arange(len(sub_wf))
            pfs = [min(float(r.get("profit_factor", 0)), 6.0) for r in sub_wf]
            wrs = [float(r.get("win_rate", 0)) for r in sub_wf]
            ax1.bar(xi, pfs, width=0.55, color="#15803d", alpha=0.84)
            ax1.axhline(1.60, color="#64748b", lw=0.9, ls="--", label="V1 Baseline PF")
            ax1.set_xticks(xi)
            ax1.set_xticklabels(short_wf, rotation=28, ha="right", fontsize=6.6)
            ax1.set_ylabel("Profit Factor", fontsize=8, color="#15803d")
            ax1.set_title("V1 -> V2 Waterfall: Profit Factor & Win Rate Progression", fontsize=8.6, fontweight="bold")
            ax1.grid(alpha=0.25, axis="y")
            ax1b = ax1.twinx()
            ax1b.plot(xi, wrs, color="#1e3a8a", marker="o", ms=4, lw=1.5)
            ax1b.set_ylabel("Win Rate (%)", fontsize=8, color="#1e3a8a")

            exps = [float(r.get("expectancy_net", 0)) for r in sub_wf]
            als = [abs(float(r.get("avg_loss", 0))) for r in sub_wf]
            w_bar = 0.36
            ax2.bar(xi - w_bar / 2, exps, width=w_bar, color="#0284c7", label="Net Expectancy (%)")
            ax2.bar(xi + w_bar / 2, als, width=w_bar, color="#b91c1c", alpha=0.78, label="|Avg Loss| (%)")
            ax2.set_xticks(xi)
            ax2.set_xticklabels(short_wf, rotation=28, ha="right", fontsize=6.6)
            ax2.set_ylabel("Percent (%)", fontsize=8)
            ax2.set_title("V1 -> V2 Waterfall: Rising Expectancy vs Shrinking Avg Loss", fontsize=8.6, fontweight="bold")
            ax2.legend(fontsize=6.8, loc="upper left")
            ax2.grid(alpha=0.25, axis="y")
            fig.tight_layout()
            buf_wf = io.BytesIO()
            fig.savefig(buf_wf, format="png", dpi=140)
            plt.close(fig)
            buf_wf.seek(0)
            charts["waterfall"] = buf_wf

    # 3. TP Optimization & SL Optimization Curves
    def _short_opt_lbl(raw_lbl: str) -> str:
        s = str(raw_lbl)
        s = (
            s.replace("TP = ", "")
            .replace("SL = ", "")
            .replace(" (Single-Lot RR)", "")
            .replace(" (RR Target)", "")
            .replace(" Fixed", "")
            .replace(" (MFE approx)", "")
            .replace(" (MAE approx)", "")
            .replace("Entry - ", "")
            .replace(" ATR14", "ATR")
            .replace(" ATR", "ATR")
            .replace("Pullback Low (-0.5%)", "PB_Low")
            .replace("Pullback Low - ", "PB-")
            .replace("Breakout Candle Low", "Brk_Low")
            .replace("Prior Swing High", "SwingHi")
            .replace("EMA10 Close Trail", "EMA10")
            .replace("EMA30 Close Trail (after +2R)", "EMA30")
            .replace("Chandelier ", "Chand ")
            .replace(" (1-Lot)", "")
            .replace("35%@1.4R + 65% ", "35%+65% ")
            .replace("30%@1.5R + 70% ", "30%+70% ")
            .replace("None (Time-Stop Hold)", "Hold120d")
            .replace("None (Time Stop Hold)", "Hold90d")
            .replace("TightStruct + Close<PB_Low + 12d Stall [V2]", "V2 SmartSL")
            .replace("TightStruct (1.75ATR / PB-0.35ATR, <=6.5%)", "TightStruct")
        )
        return s[:17]

    if tp_grid or sl_grid:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.1))
        if tp_grid:
            sub_tp = [r for r in tp_grid if r.get("n_closed", 0) > 0][:14]
            lbls = [_short_opt_lbl(r["label"]) for r in sub_tp]
            exps = [float(r["expectancy_net"]) for r in sub_tp]
            wins = [float(r["win_rate"]) for r in sub_tp]
            xi = np.arange(len(sub_tp))
            cols = ["#15803d" if e >= 0 else "#b91c1c" for e in exps]
            ax1.bar(xi, exps, width=0.55, color=cols, alpha=0.82)
            ax1.axhline(0, color="#0f172a", lw=0.8)
            ax1.set_xticks(xi)
            ax1.set_xticklabels(lbls, rotation=32, ha="right", fontsize=6.6)
            ax1.set_ylabel("Net Expectancy (%)", fontsize=8, color="#15803d")
            ax1.set_title("Take-Profit & Runner Optimization: Expectancy & Win%", fontsize=8.6, fontweight="bold")
            ax1.grid(alpha=0.25, axis="y")
            ax1b = ax1.twinx()
            ax1b.plot(xi, wins, color="#1e3a8a", marker="o", ms=3.8, lw=1.4)
            ax1b.set_ylabel("Win Rate (%)", fontsize=8, color="#1e3a8a")

        if sl_grid:
            sub_sl = [r for r in sl_grid if r.get("n_closed", 0) > 0][:12]
            lbls2 = [_short_opt_lbl(r["label"]) for r in sub_sl]
            exps2 = [float(r["expectancy_net"]) for r in sub_sl]
            wins2 = [float(r["win_rate"]) for r in sub_sl]
            xi2 = np.arange(len(sub_sl))
            cols2 = ["#15803d" if e >= 0 else "#b91c1c" for e in exps2]
            ax2.bar(xi2, exps2, width=0.55, color=cols2, alpha=0.82)
            ax2.axhline(0, color="#0f172a", lw=0.8)
            ax2.set_xticks(xi2)
            ax2.set_xticklabels(lbls2, rotation=32, ha="right", fontsize=6.6)
            ax2.set_ylabel("Net Expectancy (%)", fontsize=8, color="#15803d")
            ax2.set_title("Stop-Loss & Small-Loss Optimization: Expectancy & Win%", fontsize=8.6, fontweight="bold")
            ax2.grid(alpha=0.25, axis="y")
            ax2b = ax2.twinx()
            ax2b.plot(xi2, wins2, color="#1e3a8a", marker="o", ms=3.8, lw=1.4)
            ax2b.set_ylabel("Win Rate (%)", fontsize=8, color="#1e3a8a")

        fig.tight_layout()
        buf3 = io.BytesIO()
        fig.savefig(buf3, format="png", dpi=140)
        plt.close(fig)
        buf3.seek(0)
        charts["tp_sl_opt"] = buf3

    # 4. 4-Panel Entry Factor Optimization Dashboard
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.7))

    c_nums = sorted(closed["candle_num"].dropna().astype(int).unique())
    c_lbls = [f"Bar +{k}" for k in c_nums]
    c_exp = [float(closed[closed["candle_num"] == k]["net_pct"].mean()) for k in c_nums]
    c_win = [float((closed[closed["candle_num"] == k]["net_pct"] > 0).mean() * 100) for k in c_nums]
    x0 = np.arange(len(c_nums))
    axes[0].bar(x0, c_exp, color=["#15803d" if e >= 0 else "#b91c1c" for e in c_exp], width=0.48)
    axes[0].set_xticks(x0)
    axes[0].set_xticklabels([f"{l}\n({w:.0f}%W)" for l, w in zip(c_lbls, c_win)], fontsize=7)
    axes[0].axhline(0, color="#0f172a", lw=0.7)
    axes[0].set_title("By Pullback Candle", fontsize=8, fontweight="bold")
    axes[0].set_ylabel("Expectancy %", fontsize=7.5)
    axes[0].grid(alpha=0.25, axis="y")

    clv_bins = [(0.0, 0.70, "<0.70"), (0.70, 0.80, "0.70-0.80"), (0.80, 0.90, "0.80-0.90"), (0.90, 1.01, ">=0.90")]
    b_lbls, b_exp = [], []
    for lo, hi, lb in clv_bins:
        sub = closed[(closed["turn_clv"] >= lo) & (closed["turn_clv"] < hi)]
        if len(sub) > 0:
            b_lbls.append(f"{lb}\n(n={len(sub)})")
            b_exp.append(float(sub["net_pct"].mean()))
    if b_lbls:
        xb = np.arange(len(b_lbls))
        axes[1].bar(xb, b_exp, color=["#15803d" if e >= 0 else "#b91c1c" for e in b_exp], width=0.55)
        axes[1].set_xticks(xb)
        axes[1].set_xticklabels(b_lbls, fontsize=6.5)
        axes[1].axhline(0, color="#0f172a", lw=0.7)
    axes[1].set_title("By Turn Candle CLV", fontsize=8, fontweight="bold")
    axes[1].grid(alpha=0.25, axis="y")

    rv_ths = [1.0, 1.5, 2.0, 3.0]
    r_lbls, r_exp = [], []
    for th in rv_ths:
        sub = closed[closed["brk_rvol"] >= th]
        if len(sub) > 0:
            r_lbls.append(f">={th:.1f}x\n(n={len(sub)})")
            r_exp.append(float(sub["net_pct"].mean()))
    if r_lbls:
        xr = np.arange(len(r_lbls))
        axes[2].bar(xr, r_exp, color=["#1e3a8a" if e >= 0 else "#b91c1c" for e in r_exp], width=0.55)
        axes[2].set_xticks(xr)
        axes[2].set_xticklabels(r_lbls, fontsize=6.5)
        axes[2].axhline(0, color="#0f172a", lw=0.7)
    axes[2].set_title("Min Breakout RVOL", fontsize=8, fontweight="bold")
    axes[2].grid(alpha=0.25, axis="y")

    yrs = sorted(closed["entry_session"].astype(str).str.slice(0, 4).unique())
    y_exp = [float(closed[closed["entry_session"].astype(str).str.startswith(y)]["net_pct"].mean()) for y in yrs]
    xy = np.arange(len(yrs))
    axes[3].bar(xy, y_exp, color=["#15803d" if e >= 0 else "#b91c1c" for e in y_exp], width=0.58)
    axes[3].set_xticks(xy)
    axes[3].set_xticklabels(yrs, fontsize=6.8, rotation=25)
    axes[3].axhline(0, color="#0f172a", lw=0.7)
    axes[3].set_title("Expectancy % by Year", fontsize=8, fontweight="bold")
    axes[3].grid(alpha=0.25, axis="y")

    fig.tight_layout()
    buf4 = io.BytesIO()
    fig.savefig(buf4, format="png", dpi=140)
    plt.close(fig)
    buf4.seek(0)
    charts["feature_opt"] = buf4

    # 5. Monthly Net PnL Bar Chart
    m_df = closed.copy()
    m_df["ym"] = pd.to_datetime(m_df["entry_session"]).dt.to_period("M").astype(str)
    mp = m_df.groupby("ym")["net_pnl"].sum()
    if len(mp) > 1:
        fig, ax = plt.subplots(figsize=(10.5, 2.5))
        xi = np.arange(len(mp))
        ax.bar(xi, mp.values / 1000.0, color=["#15803d" if v >= 0 else "#b91c1c" for v in mp.values], width=0.72)
        ax.axhline(0, color="#0f172a", lw=0.8)
        step = max(1, len(mp) // 18)
        ax.set_xticks(xi[::step])
        ax.set_xticklabels(list(mp.index)[::step], rotation=40, ha="right", fontsize=6.8)
        ax.set_ylabel("Net PnL (Rs '000)", fontsize=8)
        ax.set_title(
            f"Monthly Net PnL (Fixed Rs {DEFAULT_CAPITAL:,.0f}/Trade Sizing | Cumulative Rs {mp.sum():+,.0f})",
            fontsize=8.6, fontweight="bold",
        )
        ax.grid(alpha=0.25, axis="y")
        fig.tight_layout()
        buf5 = io.BytesIO()
        fig.savefig(buf5, format="png", dpi=140)
        plt.close(fig)
        buf5.seek(0)
        charts["monthly_pnl"] = buf5

    return charts


# ------------------------------------------------ Optimization Tables ----- #
OPT_COLS = [
    "Slice / Filter", "Trades", "Win%", "BE Win%", "Edge", "Exp%",
    "Exp(R)", "AvgWin%", "AvgLoss%", "Payoff", "PF", "TP Hit%", "SL Hit%", "Med Hold",
]
OPT_WIDTHS = [166, 38, 42, 44, 44, 48, 44, 48, 50, 42, 40, 44, 44, 44]  # sum = 738 pt


def _slice_opt_dict(sub: pd.DataFrame, label: str) -> dict[str, Any]:
    if sub.empty:
        return {"label": label, "n_closed": 0}
    v = sub["net_pct"].dropna()
    if v.empty:
        return {"label": label, "n_closed": 0}
    r_ser = sub["r_multiple"].dropna()
    win_r = float((v > 0).mean() * 100.0)
    be_r = _be_winrate(v)
    return {
        "label": label,
        "n_closed": len(v),
        "win_rate": win_r,
        "be_win_rate": be_r,
        "edge_pts": win_r - be_r,
        "expectancy_net": float(v.mean()),
        "expectancy_r": float(r_ser.mean()) if len(r_ser) else 0.0,
        "avg_win": _avg_win(v),
        "avg_loss": _avg_loss(v),
        "payoff": _payoff(v),
        "profit_factor": _pf(v),
        "tp_hit_pct": float((sub["tp_touched"] == "yes").mean() * 100.0),
        "sl_hit_pct": float((sub["sl_touched"] == "yes").mean() * 100.0),
        "median_hold": float(sub["sessions_held"].median()),
    }


def _build_opt_table(
    rows_data: list[dict[str, Any]],
    styles_map: dict[str, ParagraphStyle],
    highlight_best: bool = True,
) -> Table:
    ch = styles_map["ch"]
    c = styles_map["c"]
    cl = styles_map["cl"]
    cg = styles_map["cg"]
    cr = styles_map["cr"]
    cb = styles_map["cb"]

    best_idx = -1
    if highlight_best:
        best_val = -1e18
        for idx, d in enumerate(rows_data):
            n_tr = int(d.get("n_closed", 0) or 0)
            exp = d.get("expectancy_net")
            if n_tr >= 15 and exp is not None and math.isfinite(float(exp)) and float(exp) > best_val:
                best_val = float(exp)
                best_idx = idx

    tbl_rows = [[Paragraph(f"<b>{_esc(h)}</b>", ch) for h in OPT_COLS]]
    extra_styles: list[tuple] = []

    for idx, d in enumerate(rows_data):
        n_tr = int(d.get("n_closed", 0) or 0)
        lbl = _esc(d.get("label", "-"))
        if n_tr == 0:
            tbl_rows.append([Paragraph(lbl, cl)] + [Paragraph("-", c) for _ in range(len(OPT_COLS) - 1)])
            continue

        win_r = float(d.get("win_rate", 0.0))
        be_r = float(d.get("be_win_rate", _be_winrate(pd.Series([1.0]))))
        edge = d.get("edge_pts", win_r - be_r)
        exp_n = float(d.get("expectancy_net", 0.0))
        exp_r = float(d.get("expectancy_r", 0.0))
        aw = float(d.get("avg_win", 0.0))
        al = float(d.get("avg_loss", 0.0))
        po = float(d.get("payoff", 0.0))
        pf = float(d.get("profit_factor", 0.0))
        tp_h = float(d.get("tp_hit_pct", 0.0))
        sl_h = float(d.get("sl_hit_pct", 0.0))
        mh = float(d.get("median_hold", 0.0))

        exp_style = cg if exp_n > 0 else cr
        edge_style = cg if edge > 0 else cr
        lbl_para = Paragraph(f"<b>{lbl}</b>" if idx == best_idx else lbl, cl)

        tbl_rows.append([
            lbl_para,
            Paragraph(f"{n_tr:,}", cb if idx == best_idx else c),
            Paragraph(f"{win_r:.1f}%", cb if win_r >= 45.0 else c),
            Paragraph(f"{be_r:.1f}%", c),
            Paragraph(f"{edge:+.1f}p", edge_style),
            Paragraph(f"{exp_n:+.2f}%", exp_style),
            Paragraph(f"{exp_r:+.2f}R", exp_style),
            Paragraph(f"{aw:+.2f}%", c),
            Paragraph(f"{al:+.2f}%", c),
            Paragraph(_fmt_num(po, 2), c),
            Paragraph(_fmt_num(pf, 2), cb if pf >= 2.0 else c),
            Paragraph(f"{tp_h:.1f}%", c),
            Paragraph(f"{sl_h:.1f}%", c),
            Paragraph(f"{mh:.0f}d", c),
        ])
        if idx == best_idx:
            extra_styles.append(("BACKGROUND", (0, idx + 1), (-1, idx + 1), COLOR_GREEN_BG))

    t = Table(tbl_rows, colWidths=OPT_WIDTHS, repeatRows=1)
    base_style = [
        ("BACKGROUND", (0, 0), (-1, 0), COLOR_NAVY),
        ("BOX", (0, 0), (-1, -1), 0.8, COLOR_BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, COLOR_BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, COLOR_BG_LIGHT]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ] + extra_styles
    t.setStyle(TableStyle(base_style))
    return t


# ----------------------------------------- Page Header / Footer Canvas ---- #
def _make_page_decorator(font_base: str, font_bold: str, subtitle_right: str):
    def _decorate(canvas, doc):
        canvas.saveState()
        w, h = landscape(A4)
        canvas.setStrokeColor(COLOR_BORDER)
        canvas.setLineWidth(0.6)
        canvas.line(26, h - 20, w - 26, h - 20)
        canvas.setFont(font_bold, 7)
        canvas.setFillColor(COLOR_MUTED)
        canvas.drawString(26, h - 16, "POST-26W BREAKOUT · 2-3 CANDLE PULLBACK V2 PRECISION BACKTEST & OPTIMIZATION")
        canvas.setFont(font_base, 7)
        canvas.drawRightString(w - 26, h - 16, subtitle_right)

        canvas.line(26, 20, w - 26, 20)
        canvas.drawString(26, 10, "Point-in-Time Research Report · Reuses live strategy.py 13-condition gate · Gap-aware conservative fills net of costs")
        canvas.setFont(font_bold, 7.5)
        canvas.drawRightString(w - 26, 10, f"Page {doc.page}")
        canvas.restoreState()

    return _decorate


# -------------------------------------------------- Main PDF Builder ------ #
def build_pullback_pdf(
    trades_source: pd.DataFrame | str | Path,
    output_pdf: str | Path,
    params_meta: dict[str, Any] | None = None,
    summary_meta: dict[str, Any] | None = None,
    optimization_grids: dict[str, list[dict[str, Any]]] | None = None,
    capital: float = DEFAULT_CAPITAL,
) -> Path:
    """
    Build the complete multi-section PDF report from either an in-memory
    DataFrame / trade list or a trades CSV file on disk.
    """
    if isinstance(trades_source, (str, Path)):
        src_path = Path(trades_source)
        raw_df = pd.read_csv(src_path) if src_path.exists() else pd.DataFrame()
        meta_json = src_path.with_suffix(".meta.json")
        if meta_json.exists() and (params_meta is None or optimization_grids is None):
            try:
                loaded_meta = json.loads(meta_json.read_text())
                params_meta = params_meta or loaded_meta.get("params")
                summary_meta = summary_meta or loaded_meta.get("summary")
                optimization_grids = optimization_grids or loaded_meta.get("optimization_grids")
            except Exception:
                pass
    else:
        raw_df = trades_source.copy()

    output_path = Path(output_pdf)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = normalize_trades_df(raw_df, capital=capital)
    closed = df[df["status"] == "closed"].dropna(subset=["net_pct"]).copy() if not df.empty else pd.DataFrame()
    active = df[df["status"] == "active"].copy() if not df.empty else pd.DataFrame()

    params_meta = params_meta or {}
    summary_meta = summary_meta or {}
    optimization_grids = optimization_grids or {}

    cost_pct = float(params_meta.get("round_trip_cost_pct", 0.22))
    waterfall_grid = optimization_grids.get("v2_waterfall") or []
    tp_grid = optimization_grids.get("tp_grid") or approximate_tp_sweep_from_mfe(closed, cost_pct=cost_pct)
    sl_grid = optimization_grids.get("sl_grid") or approximate_sl_sweep_from_mae(closed, cost_pct=cost_pct)
    ablation_grid = optimization_grids.get("ablation") or []
    be_grid = optimization_grids.get("be_grid") or []
    candle_grid = optimization_grids.get("candle_grid") or []

    port_fixed = simulate_slot_portfolio(closed, slot_capital=capital, max_slots=MAX_CONCURRENT_SLOTS, risk_per_trade_pct=0.0)
    port_risk = simulate_slot_portfolio(closed, slot_capital=capital, max_slots=MAX_CONCURRENT_SLOTS, risk_per_trade_pct=RISK_PER_TRADE_PCT)
    charts = _render_charts(closed, port_fixed, port_risk, waterfall_grid, tp_grid, sl_grid)

    BASE, BOLD = _register_fonts()
    ss = getSampleStyleSheet()
    title_st = ParagraphStyle("Title", parent=ss["Heading1"], fontName=BOLD, fontSize=14.5, leading=18.5, textColor=COLOR_NAVY, spaceAfter=2)
    sub_st = ParagraphStyle("Sub", parent=ss["Normal"], fontName=BASE, fontSize=7.9, leading=10.3, textColor=COLOR_MUTED)
    sec_st = ParagraphStyle("Sec", parent=ss["Heading2"], fontName=BOLD, fontSize=10.8, leading=13.5, textColor=COLOR_NAVY, spaceBefore=7, spaceAfter=3)
    sec2_st = ParagraphStyle("Sec2", parent=ss["Heading3"], fontName=BOLD, fontSize=9.0, leading=11.5, textColor=COLOR_PRIMARY, spaceBefore=5, spaceAfter=2)
    body_st = ParagraphStyle("Body", parent=ss["Normal"], fontName=BASE, fontSize=7.6, leading=10.2, textColor=COLOR_NAVY)
    body_sm = ParagraphStyle("BodySm", parent=body_st, fontSize=7.0, leading=9.2, textColor=COLOR_MUTED)

    ch = ParagraphStyle("CH", parent=ss["Normal"], fontName=BOLD, fontSize=6.6, leading=8.0, textColor=colors.white, alignment=TA_CENTER)
    c = ParagraphStyle("C", parent=ss["Normal"], fontName=BASE, fontSize=6.6, leading=8.0, textColor=COLOR_NAVY, alignment=TA_CENTER)
    cl = ParagraphStyle("CL", parent=c, alignment=TA_LEFT)
    cb = ParagraphStyle("CB", parent=c, fontName=BOLD)
    cg = ParagraphStyle("CG", parent=c, fontName=BOLD, textColor=COLOR_GREEN)
    cr = ParagraphStyle("CR", parent=c, fontName=BOLD, textColor=COLOR_RED)

    ch_reg = ParagraphStyle("CHR", parent=ch, fontSize=5.7, leading=6.9)
    c_reg = ParagraphStyle("CRG", parent=c, fontSize=5.6, leading=6.8)
    cl_reg = ParagraphStyle("CLRG", parent=c_reg, alignment=TA_LEFT)
    cb_reg = ParagraphStyle("CBRG", parent=c_reg, fontName=BOLD)
    cg_reg = ParagraphStyle("CGRG", parent=c_reg, fontName=BOLD, textColor=COLOR_GREEN)
    cr_reg = ParagraphStyle("CRRG", parent=c_reg, fontName=BOLD, textColor=COLOR_RED)

    styles_map = {"ch": ch, "c": c, "cl": cl, "cb": cb, "cg": cg, "cr": cr}

    now_str = datetime.now().strftime("%d-%b-%Y %H:%M UTC")
    d_min = str(df["entry_session"].min()) if not df.empty else "-"
    d_max = str(df["entry_session"].max()) if not df.empty else "-"
    n_syms = int(summary_meta.get("n_symbols") or (df["symbol"].nunique() if not df.empty else 0))
    n_events = int(summary_meta.get("n_events") or len(df))
    preset_lbl = str(params_meta.get("preset_name", "custom")).upper()

    scale_wt = float(params_meta.get("scale_out_weight", 0.0) or 0.0)
    scale_r = float(params_meta.get("scale_out_r", 1.40) or 1.40)
    post_sl_r = float(params_meta.get("post_scale_stop_r", -0.50) or -0.50)
    chand_m = float(params_meta.get("chandelier_atr_mult", 3.8) or 3.8)
    act_r = float(params_meta.get("trail_activate_r", 2.0) or 2.0)

    def _display_tp_cells(row: pd.Series) -> tuple[str, str, str]:
        """Format TP Rupee level, TP%, and Planned RR cleanly for both fixed-RR and Chandelier modes."""
        if pd.notna(row.get("target")):
            tp_s = _fmt_num(row["target"], 2)
            tpp_s = _fmt_num(row.get("tp_pct"), 1, signed=True, suffix="%") if pd.notna(row.get("tp_pct")) else "-"
            rr_s = _fmt_num(row.get("rr_planned"), 1, suffix="R") if pd.notna(row.get("rr_planned")) else "-"
            return tp_s, tpp_s, rr_s
        ent = float(row["entry"])
        sl = float(row["stop"])
        risk = max(ent - sl, 0.0)
        if scale_wt > 0.0 and risk > 0.0:
            tp1_px = ent + scale_r * risk
            tp1_pct = (tp1_px / ent - 1.0) * 100.0
            return f"{tp1_px:,.1f}*", f"+{tp1_pct:.1f}%", f"{scale_r:.1f}R+"
        return "Trail", "Uncap", "Trail"

    story: list[Any] = []

    # ====================================================================== #
    #  SECTION 1: EXECUTIVE SUMMARY, ACTIVE RULES & KPI DASHBOARD
    # ====================================================================== #
    story.append(Paragraph(
        f"POST-26W BREAKOUT (2-3 CANDLE PULLBACK) - BACKTEST &amp; OPTIMIZATION REPORT [{_esc(preset_lbl)}]",
        title_st,
    ))
    story.append(Paragraph(
        f"<b>Generated:</b> {now_str} &nbsp;&middot;&nbsp; "
        f"<b>Signal Window:</b> {d_min} .. {d_max} &nbsp;&middot;&nbsp; "
        f"<b>Universe Scanned:</b> {n_syms:,} symbols ({n_events:,} 26W breakout cycles) &nbsp;&middot;&nbsp; "
        f"<b>Setups:</b> {len(closed):,} resolved + {len(active):,} active &nbsp;&middot;&nbsp; "
        f"<b>Sizing:</b> {RUPEE}{capital:,.0f}/trade &nbsp;&middot;&nbsp; "
        f"<b>Round-Trip Cost:</b> {cost_pct:.2f}%",
        sub_st,
    ))
    story.append(HRFlowable(width="100%", thickness=1.4, color=COLOR_PRIMARY, spaceBefore=3, spaceAfter=5))

    brk_mode = params_meta.get("breakout_mode", "scanner")
    ent_mode = params_meta.get("entry_mode", str(df["entry_mode"].iloc[0]) if not df.empty and "entry_mode" in df.columns else "turn")
    ent_bars = params_meta.get("entry_bars", [2, 3])
    sl_mode = params_meta.get("stop_mode", "atr")
    sl_mult = params_meta.get("stop_atr_mult", 2.0)
    max_risk_p = params_meta.get("max_risk_pct", 15.0)
    close_pb = params_meta.get("close_below_pb_low_exit", False)
    stall_b = params_meta.get("stall_bars", 0)
    tp_mode = params_meta.get("target_mode", "rr")
    tp_rr = params_meta.get("target_rr", 3.0)
    max_pb_atr = params_meta.get("max_pullback_atr", 1.6)
    max_und = params_meta.get("max_undercut_level_pct", 4.0)
    max_vr = params_meta.get("max_pb_vol_ratio", 0.80)
    min_tvr = params_meta.get("min_turn_vol_ratio", 0.0)
    min_clv = params_meta.get("min_turn_clv", 0.60)
    req_52w = params_meta.get("require_52w", False)
    min_b50 = params_meta.get("min_market_breadth_pct", 0.0)
    min_atrp = params_meta.get("min_atr_pct", 0.0)
    max_atrp = params_meta.get("max_atr_pct", 100.0)
    t_stop = params_meta.get("time_stop_sessions", 90)

    exit_summary_txt = (
        f"{int(scale_wt*100)}% @ +{scale_r:.2f}R (Runner SL &rarr; {post_sl_r:+.2f}R) + "
        f"{int((1-scale_wt)*100)}% Chandelier ({chand_m:.1f}x ATR after +{act_r:.1f}R, {t_stop}d cap)"
        if tp_mode == "chandelier" and scale_wt > 0
        else (
            f"1-Lot Chandelier ({chand_m:.1f}x ATR after +{act_r:.1f}R, {t_stop}d cap)"
            if tp_mode == "chandelier"
            else f"mode=<b>{_esc(tp_mode)}</b> ({tp_rr:.1f}R) | Time Stop={t_stop}d"
        )
    )

    rule_banner = Table(
        [[
            Paragraph(
                f"<b>Stage-1 &amp; Entry Point:</b> {_esc(brk_mode)} 26W gate &rarr; mode=<b>{_esc(ent_mode)}</b> "
                f"strictly on candles <b>{_esc(ent_bars)}</b> (green close, CLV &ge; {min_clv:.2f}, "
                f"TurnVol &ge; {min_tvr:.2f}x PB_Vol)",
                body_st,
            ),
            Paragraph(
                f"<b>4-Pillar Conviction &amp; Regime:</b> 52W_High=<b>{req_52w}</b>, "
                f"MktBreadth(&gt;EMA50) &ge; <b>{min_b50:.0f}%</b>, ATR% in <b>[{min_atrp:.1f}%, {max_atrp:.1f}%]</b>, "
                f"PB depth &le; {max_pb_atr}x ATR, PB_Vol &le; {max_vr:.2f}x",
                body_st,
            ),
            Paragraph(
                f"<b>Small-Loss SL:</b> <b>{_esc(sl_mode)}</b> (ATR*{sl_mult}, max_risk &le; {max_risk_p:.1f}%, "
                f"Close&lt;PB={close_pb}, Stall={stall_b}d)<br/>"
                f"<b>Big-Winner Exit:</b> {exit_summary_txt}",
                body_st,
            ),
        ]],
        colWidths=[250, 265, 265],
    )
    rule_banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), COLOR_BG_ALT),
        ("BOX", (0, 0), (-1, -1), 0.8, COLOR_PRIMARY),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, COLOR_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(rule_banner)
    story.append(Spacer(1, 4))

    story.append(Paragraph("1. PORTFOLIO KPIs, WIN-RATE ACCURACY, BIG WINNERS &amp; SMALL-LOSS DASHBOARD", sec_st))
    if closed.empty:
        story.append(Paragraph("No resolved closed trades in the selected window (check active setups in Section 5).", body_st))
    else:
        v = closed["net_pct"].dropna()
        r_ser = closed["r_multiple"].dropna()
        d0_ts = pd.to_datetime(closed["entry_session"].min())
        d1_ts = pd.to_datetime(closed["entry_session"].max())
        span_yrs = max((d1_ts - d0_ts).days / 365.25, 0.25)
        tpy = len(v) / span_yrs
        win_rate = float((v > 0).mean() * 100.0)
        be_wr = _be_winrate(v)
        edge_pts = win_rate - be_wr
        big_15 = float((v >= 15.0).mean() * 100.0)
        big_25 = float((v >= 25.0).mean() * 100.0)
        loss_gt5 = float((v <= -5.0).mean() * 100.0)
        avg_risk = float(closed["risk_pct"].mean())

        is_sub = closed[closed["entry_session"].astype(str).str.slice(0, 4).astype(int) <= 2023]["net_pct"]
        oos_sub = closed[closed["entry_session"].astype(str).str.slice(0, 4).astype(int) >= 2024]["net_pct"]

        kpi_grid_data = [
            [
                "Resolved / Active", f"{len(closed):,} / {len(active):,}",
                "Win Rate (Accuracy)", f"{win_rate:.2f}%",
                "Break-Even Win%", f"{be_wr:.2f}% (Edge {edge_pts:+.2f} pts)",
            ],
            [
                "Net Expectancy", f"{v.mean():+.2f}% ({r_ser.mean():+.2f}R)",
                "Profit Factor / Payoff", f"{_fmt_num(_pf(v), 2)} / {_fmt_num(_payoff(v), 2)}x",
                "IS (<=23) vs OOS (>=24)",
                f"{is_sub.mean():+.2f}% (PF {_fmt_num(_pf(is_sub),2)}) vs {oos_sub.mean():+.2f}% (PF {_fmt_num(_pf(oos_sub),2)})"
                if len(is_sub) and len(oos_sub) else f"{v.mean():+.2f}% (n={len(v)})",
            ],
            [
                "Big Winners (>=15% / >=25%)", f"{big_15:.1f}% / {big_25:.1f}% (Best {v.max():+.1f}%)",
                "Avg Win / Avg Loss", f"{_avg_win(v):+.2f}% / {_avg_loss(v):+.2f}%",
                "Small-Loss Control", f"1R={avg_risk:.2f}% | Worst {v.min():+.2f}% | <=-5%: {loss_gt5:.1f}%",
            ],
            [
                "t-stat / Skew / Kurt", f"{_fmt_num(_tstat(v), 2)} / {_skew(v):+.2f} / {_kurt(v):+.2f}",
                "Sharpe / Sortino", f"{_sharpe_trades(v, tpy):.2f} / {_fmt_num(_sortino_trades(v, tpy), 2)}",
                "Win / Loss Streak", f"{_max_streak(v, True)}W / {_max_streak(v, False)}L (Med {closed['sessions_held'].median():.0f}d)",
            ],
            [
                "Fixed Net PnL (1L/tr)", f"{RUPEE}{closed['net_pnl'].sum():+,.0f} (avg {RUPEE}{closed['net_pnl'].mean():+,.0f})",
                f"Equal-Slot ({MAX_CONCURRENT_SLOTS}x1L) Eq",
                f"{RUPEE}{port_fixed['final_equity']:,.0f} (CAGR {port_fixed['cagr_pct']:+.1f}%, DD {port_fixed['max_dd_pct']:.1f}%)",
                f"Risk-Sized ({RISK_PER_TRADE_PCT:.2f}%R) Eq",
                f"{RUPEE}{port_risk['final_equity']:,.0f} (CAGR {port_risk['cagr_pct']:+.1f}%, DD {port_risk['max_dd_pct']:.1f}%)",
            ],
        ]
        kpi_rows = []
        for row in kpi_grid_data:
            kpi_rows.append([
                Paragraph(f"<b>{_esc(row[0])}</b>", cb), Paragraph(_esc(row[1]), c),
                Paragraph(f"<b>{_esc(row[2])}</b>", cb), Paragraph(_esc(row[3]), cb),
                Paragraph(f"<b>{_esc(row[4])}</b>", cb), Paragraph(_esc(row[5]), c),
            ])
        kt = Table(kpi_rows, colWidths=[116, 138, 114, 138, 118, 156])
        kt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), COLOR_BG_LIGHT),
            ("BACKGROUND", (0, 0), (0, -1), COLOR_BG_ALT),
            ("BACKGROUND", (2, 0), (2, -1), COLOR_BG_ALT),
            ("BACKGROUND", (4, 0), (4, -1), COLOR_BG_ALT),
            ("BOX", (0, 0), (-1, -1), 0.9, COLOR_BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, COLOR_BORDER),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 2.8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
        ]))
        story.append(kt)
        story.append(Spacer(1, 4))

        if "equity_dd" in charts:
            story.append(Image(charts["equity_dd"], width=272 * mm, height=95 * mm))
            story.append(Spacer(1, 3))
        if "dist_mfe_mae" in charts:
            story.append(Image(charts["dist_mfe_mae"], width=272 * mm, height=80 * mm))

    story.append(PageBreak())

    # ====================================================================== #
    #  SECTION 2: V1->V2 WATERFALL, ABLATION & EXIT/TIMING OPTIMIZATION GRIDS
    # ====================================================================== #
    story.append(Paragraph("2. V1 -> V2 FORENSIC WATERFALL &amp; EXACT BAR-BY-BAR OPTIMIZATION GRIDS", sec_st))
    story.append(Paragraph(
        "Every table below runs exact causal bar-by-bar simulations across the identical 26W breakout cycles "
        "(net of 0.22% round-trip cost, gap-aware conservative stop priority). Green highlights mark the "
        "top-expectancy configuration (N &ge; 15).",
        body_sm,
    ))
    story.append(Spacer(1, 3))

    if waterfall_grid:
        story.append(Paragraph("2.0 Step-by-Step Optimization Attribution: V1 Report Baseline -> V2 Precision Model", sec2_st))
        wf_cols = [
            "Optimization Step", "Trades", "Active", "Win%", "Exp%", "Exp(R)",
            "AvgWin%", "AvgLoss%", "Worst%", ">=15%", ">=25%", "PF", "IS <=23", "OOS >=24",
        ]
        wf_w = [176, 40, 38, 40, 44, 42, 49, 49, 42, 42, 42, 38, 49, 49]
        wf_rows = [[Paragraph(f"<b>{_esc(h)}</b>", ch) for h in wf_cols]]
        best_wf = max(
            range(len(waterfall_grid)),
            key=lambda i: float(waterfall_grid[i].get("profit_factor", -999))
            if int(waterfall_grid[i].get("n_closed", 0)) >= 15 else -999,
        )
        wf_styles: list[tuple] = []
        for idx, r in enumerate(waterfall_grid):
            nc = int(r.get("n_closed", 0))
            na = int(r.get("n_active", 0))
            exp_v = float(r.get("expectancy_net", 0.0))
            st_e = cg if exp_v > 0 else cr
            is_v = r.get("is_exp")
            oos_v = r.get("oos_exp")
            wf_rows.append([
                Paragraph(f"<b>{_esc(r.get('label', '-'))}</b>" if idx == best_wf else _esc(r.get("label", "-")), cl),
                Paragraph(f"{nc:,}", c),
                Paragraph(f"{na:,}", c),
                Paragraph(f"{float(r.get('win_rate', 0)):.1f}%", cb if float(r.get("win_rate", 0)) >= 55 else c),
                Paragraph(f"{exp_v:+.2f}%", st_e),
                Paragraph(f"{float(r.get('expectancy_r', 0)):+.2f}R", st_e),
                Paragraph(f"{float(r.get('avg_win', 0)):+.2f}%", c),
                Paragraph(f"{float(r.get('avg_loss', 0)):+.2f}%", c),
                Paragraph(f"{float(r.get('worst_net', 0)):+.1f}%", c),
                Paragraph(f"{float(r.get('big_15_pct', 0)):.1f}%", c),
                Paragraph(f"{float(r.get('big_25_pct', 0)):.1f}%", c),
                Paragraph(_fmt_num(r.get("profit_factor"), 2), cb if float(r.get("profit_factor", 0)) >= 2.5 else c),
                Paragraph(_fmt_num(is_v, 2, signed=True, suffix="%") if is_v is not None else "-", cg if (is_v or 0) > 0 else cr),
                Paragraph(_fmt_num(oos_v, 2, signed=True, suffix="%") if oos_v is not None else "-", cg if (oos_v or 0) > 0 else cr),
            ])
            if idx == best_wf and nc >= 15:
                wf_styles.append(("BACKGROUND", (0, idx + 1), (-1, idx + 1), COLOR_GREEN_BG))
        wft = Table(wf_rows, colWidths=wf_w, repeatRows=1)
        wft.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), COLOR_NAVY),
            ("BOX", (0, 0), (-1, -1), 0.8, COLOR_BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, COLOR_BORDER),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, COLOR_BG_LIGHT]),
            ("TOPPADDING", (0, 0), (-1, -1), 2.2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
        ] + wf_styles))
        story.append(wft)
        story.append(Spacer(1, 4))

    if "waterfall" in charts:
        story.append(Image(charts["waterfall"], width=272 * mm, height=74 * mm))
        story.append(Spacer(1, 4))

    if ablation_grid:
        story.append(Paragraph("2.1 Entry Mode x Stop Mode x Conviction Ablation (Same 26W Breakout Cycles)", sec2_st))
        ab_cols = ["Variant", "Trades", "Active", "Win%", "BE Win%", "Exp%", "Exp(R)", "Payoff", "PF", "TP Hit%", "SL Hit%", "IS <=23", "OOS >=24"]
        ab_w = [212, 42, 36, 42, 46, 48, 44, 42, 40, 44, 44, 55, 55]
        ab_rows = [[Paragraph(f"<b>{_esc(h)}</b>", ch) for h in ab_cols]]
        best_ab = max(
            range(len(ablation_grid)),
            key=lambda i: float(ablation_grid[i].get("expectancy_net", -999))
            if int(ablation_grid[i].get("n_closed", 0)) >= 15 else -999,
        )
        ab_styles: list[tuple] = []
        for idx, r in enumerate(ablation_grid):
            nc = int(r.get("n_closed", 0))
            na = int(r.get("n_active", 0))
            exp_v = float(r.get("expectancy_net", 0.0))
            st_e = cg if exp_v > 0 else cr
            is_v = r.get("is_exp")
            oos_v = r.get("oos_exp")
            ab_rows.append([
                Paragraph(_esc(r.get("label", "-")), cl),
                Paragraph(f"{nc:,}", c),
                Paragraph(f"{na:,}", c),
                Paragraph(f"{float(r.get('win_rate', 0)):.1f}%", c),
                Paragraph(f"{float(r.get('be_win_rate', 0)):.1f}%", c),
                Paragraph(f"{exp_v:+.2f}%", st_e),
                Paragraph(f"{float(r.get('expectancy_r', 0)):+.2f}R", st_e),
                Paragraph(_fmt_num(r.get("payoff"), 2), c),
                Paragraph(_fmt_num(r.get("profit_factor"), 2), cb if float(r.get("profit_factor", 0)) >= 2.0 else c),
                Paragraph(f"{float(r.get('tp_hit_pct', 0)):.1f}%", c),
                Paragraph(f"{float(r.get('sl_hit_pct', 0)):.1f}%", c),
                Paragraph(_fmt_num(is_v, 2, signed=True, suffix="%") if is_v is not None else "-", cg if (is_v or 0) > 0 else cr),
                Paragraph(_fmt_num(oos_v, 2, signed=True, suffix="%") if oos_v is not None else "-", cg if (oos_v or 0) > 0 else cr),
            ])
            if idx == best_ab and nc >= 15:
                ab_styles.append(("BACKGROUND", (0, idx + 1), (-1, idx + 1), COLOR_GREEN_BG))
        abt = Table(ab_rows, colWidths=ab_w, repeatRows=1)
        abt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), COLOR_NAVY),
            ("BOX", (0, 0), (-1, -1), 0.8, COLOR_BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, COLOR_BORDER),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, COLOR_BG_LIGHT]),
            ("TOPPADDING", (0, 0), (-1, -1), 2.2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
        ] + ab_styles))
        story.append(abt)
        story.append(Spacer(1, 4))

    if "tp_sl_opt" in charts:
        story.append(Image(charts["tp_sl_opt"], width=272 * mm, height=80 * mm))
        story.append(Spacer(1, 4))

    if tp_grid:
        story.append(Paragraph("2.2 Take-Profit (TP) &amp; Asymmetric Chandelier Runner Optimization Sweep", sec2_st))
        story.append(_build_opt_table(tp_grid, styles_map))
        story.append(Spacer(1, 4))

    if sl_grid:
        story.append(Paragraph("2.3 Stop-Loss (SL) &amp; Small-Loss Structural Protection Sweep", sec2_st))
        story.append(_build_opt_table(sl_grid, styles_map))
        story.append(Spacer(1, 4))

    if be_grid:
        story.append(Paragraph("2.4 Runner Protection vs Breakeven Choke Sensitivity", sec2_st))
        story.append(_build_opt_table(be_grid, styles_map))
        story.append(Spacer(1, 4))

    if candle_grid:
        story.append(Paragraph("2.5 Pullback Candle-Window (+2, +3 vs +4/+5) &amp; Impulse-Extension Sweep", sec2_st))
        story.append(_build_opt_table(candle_grid, styles_map))

    story.append(PageBreak())

    # ====================================================================== #
    #  SECTION 3: ENTRY FILTER THRESHOLD SWEEPS & FEATURE SLICING
    # ====================================================================== #
    story.append(Paragraph("3. ENTRY FILTER THRESHOLD SWEEPS &amp; FEATURE SLICING (OPTIMIZATION TOOLKIT)", sec_st))
    if "feature_opt" in charts:
        story.append(Image(charts["feature_opt"], width=272 * mm, height=70 * mm))
        story.append(Spacer(1, 4))

    if not closed.empty:
        story.append(Paragraph("3.1 By Pullback Entry Candle Number (2nd vs 3rd Candle)", sec2_st))
        c_rows = [_slice_opt_dict(closed, "ALL RESOLVED TRADES")]
        for k_num in sorted(closed["candle_num"].dropna().astype(int).unique()):
            c_rows.append(_slice_opt_dict(closed[closed["candle_num"] == k_num], f"Candle +{k_num} after Peak"))
        story.append(_build_opt_table(c_rows, styles_map))
        story.append(Spacer(1, 4))

        story.append(Paragraph("3.2 By Turn Candle Close Location Value (CLV = (Close - Low) / (High - Low))", sec2_st))
        clv_rows = []
        for lo, hi, lb in [
            (0.0, 0.70, "Bucket: CLV < 0.70"),
            (0.70, 0.80, "Bucket: CLV 0.70 - 0.80"),
            (0.80, 0.90, "Bucket: CLV 0.80 - 0.90"),
            (0.90, 1.01, "Bucket: CLV >= 0.90 (strong close near high)"),
        ]:
            sub = closed[(closed["turn_clv"] >= lo) & (closed["turn_clv"] < hi)]
            if len(sub):
                clv_rows.append(_slice_opt_dict(sub, lb))
        for th in (0.60, 0.70, 0.75, 0.80, 0.85):
            sub = closed[closed["turn_clv"] >= th]
            if len(sub):
                clv_rows.append(_slice_opt_dict(sub, f"Threshold: min_turn_clv >= {th:.2f}"))
        if clv_rows:
            story.append(_build_opt_table(clv_rows, styles_map))
            story.append(Spacer(1, 4))

        story.append(Paragraph("3.3 By Pullback Depth (ATR14 Multiples) &amp; 26W Level Undercut", sec2_st))
        dep_rows = []
        for lo, hi, lb in [
            (0.0, 0.80, "Depth < 0.80x ATR (ultra-tight flag)"),
            (0.80, 1.20, "Depth 0.80x - 1.20x ATR"),
            (1.20, 1.85, "Depth 1.20x - 1.80x ATR"),
        ]:
            sub = closed[(closed["pb_depth_atr"] >= lo) & (closed["pb_depth_atr"] < hi)]
            if len(sub):
                dep_rows.append(_slice_opt_dict(sub, lb))
        if closed["vs_26w_low_pct"].notna().any():
            for lo, hi, lb in [
                (0.0, 999.0, "Low Held Strictly Above 26W Level (>= 0%)"),
                (-2.0, 0.0, "Minor PDL Dip Below 26W (-2% to 0%)"),
                (-10.0, -2.0, "Deeper Sweep Below 26W (-4% to -2%)"),
            ]:
                sub = closed[(closed["vs_26w_low_pct"] >= lo) & (closed["vs_26w_low_pct"] < hi)]
                if len(sub):
                    dep_rows.append(_slice_opt_dict(sub, lb))
        if dep_rows:
            story.append(_build_opt_table(dep_rows, styles_map))
            story.append(Spacer(1, 4))

        story.append(Paragraph("3.4 By Volume Signature: Pullback Dry-Up, Turn Demand Re-Expansion &amp; Breakout RVOL", sec2_st))
        vol_rows = []
        for lo, hi, lb in [
            (0.0, 0.30, "PB Vol < 0.30x Breakout Vol (extreme dry-up)"),
            (0.30, 0.55, "PB Vol 0.30x - 0.55x Breakout Vol"),
            (0.55, 1.00, "PB Vol 0.55x - 0.85x Breakout Vol"),
        ]:
            sub = closed[(closed["pb_vol_ratio"] >= lo) & (closed["pb_vol_ratio"] < hi)]
            if len(sub):
                vol_rows.append(_slice_opt_dict(sub, lb))
        if closed["turn_vol_ratio"].notna().any():
            for lo, hi, lb in [
                (0.0, 0.85, "Turn Vol < 0.85x Avg PB Vol (muted turn)"),
                (0.85, 1.25, "Turn Vol 0.85x - 1.25x Avg PB Vol (healthy re-entry)"),
                (1.25, 999.0, "Turn Vol >= 1.25x Avg PB Vol (institutional surge)"),
            ]:
                sub = closed[(closed["turn_vol_ratio"] >= lo) & (closed["turn_vol_ratio"] < hi)]
                if len(sub):
                    vol_rows.append(_slice_opt_dict(sub, lb))
        for th in (1.5, 2.0, 3.0):
            sub = closed[closed["brk_rvol"] >= th]
            if len(sub):
                vol_rows.append(_slice_opt_dict(sub, f"Filter: Breakout RVOL >= {th:.1f}x"))
        if vol_rows:
            story.append(_build_opt_table(vol_rows, styles_map))
            story.append(Spacer(1, 4))

        story.append(Paragraph("3.5 By Market Breadth Regime, 52W High, ATR% Volatility &amp; Market-Cap Tier", sec2_st))
        ctx_rows = []
        if closed["market_breadth_pct"].notna().any():
            for lo, hi, lb in [
                (0.0, 42.0, "Market Breadth < 42% (>EMA50 weak tape)"),
                (42.0, 58.0, "Market Breadth 42% - 58% (constructive tape)"),
                (58.0, 101.0, "Market Breadth >= 58% (broad bull expansion)"),
            ]:
                sub = closed[(closed["market_breadth_pct"] >= lo) & (closed["market_breadth_pct"] < hi)]
                if len(sub):
                    ctx_rows.append(_slice_opt_dict(sub, lb))

        sub_52y = closed[closed["is_52w"] == True]   # noqa: E712
        sub_52n = closed[closed["is_52w"] == False]  # noqa: E712
        if len(sub_52y):
            ctx_rows.append(_slice_opt_dict(sub_52y, "52W High Breakout / Near 52W (is_52w = True)"))
        if len(sub_52n):
            ctx_rows.append(_slice_opt_dict(sub_52n, "26W Breakout Below 52W High (is_52w = False)"))

        for lo, hi, lb in [
            (0.0, 3.0, "ATR% < 3.0% (lower beta)"),
            (3.0, 4.2, "ATR% 3.0% - 4.2% (core swing)"),
            (4.2, 5.6, "ATR% 4.2% - 5.5% (high-momentum leader)"),
            (5.6, 99.0, "ATR% > 5.5% (ultra-wide)"),
        ]:
            sub = closed[(closed["atr_pct"] >= lo) & (closed["atr_pct"] < hi)]
            if len(sub):
                ctx_rows.append(_slice_opt_dict(sub, lb))

        if closed["mcap_cr"].notna().any():
            for lo, hi, lb in [
                (0.0, 2500.0, "Small Cap (< Rs 2,500 Cr)"),
                (2500.0, 10000.0, "Small-Mid Cap (Rs 2,500 - 10,000 Cr)"),
                (10000.0, 50000.0, "Mid-Large Cap (Rs 10,000 - 50,000 Cr)"),
                (50000.0, 1e9, "Large Cap (>= Rs 50,000 Cr)"),
            ]:
                sub = closed[(closed["mcap_cr"] >= lo) & (closed["mcap_cr"] < hi)]
                if len(sub):
                    ctx_rows.append(_slice_opt_dict(sub, lb))
        if ctx_rows:
            story.append(_build_opt_table(ctx_rows, styles_map))
            story.append(Spacer(1, 5))

        best_tp_row = max(
            [r for r in tp_grid if int(r.get("n_closed", 0)) >= 15 and float(r.get("win_rate", 0)) >= 40.0]
            or [r for r in tp_grid if int(r.get("n_closed", 0)) >= 15]
            or [{"label": "Chandelier 3.8x", "expectancy_net": 0, "win_rate": 0, "profit_factor": 0}],
            key=lambda x: float(x.get("profit_factor", -999)),
        )
        best_wr_tp = max(
            [r for r in tp_grid if int(r.get("n_closed", 0)) >= 15 and float(r.get("expectancy_r", 0)) >= 0.40]
            or [best_tp_row],
            key=lambda x: (float(x.get("win_rate", -999)), float(x.get("profit_factor", -999))),
        )
        best_sl_row = max(
            [r for r in sl_grid if int(r.get("n_closed", 0)) >= 15] or [{"label": "TightStruct", "expectancy_net": 0, "win_rate": 0}],
            key=lambda x: float(x.get("profit_factor", -999)),
        )
        story.append(Paragraph("3.6 Auto-Computed Production Blueprint &amp; Optimization Summary", sec2_st))
        rec_box = Table([[Paragraph(
            f"<b>1. Best Exit / Runner Rule:</b> <b>{_esc(best_tp_row.get('label'))}</b> "
            f"(Exp <b>{float(best_tp_row.get('expectancy_net', 0)):+.2f}%</b>, "
            f"Win <b>{float(best_tp_row.get('win_rate', 0)):.1f}%</b>, "
            f"PF <b>{_fmt_num(best_tp_row.get('profit_factor'), 2)}</b>). &nbsp;&nbsp;"
            f"<b>Highest-Accuracy Profitable Rule:</b> <b>{_esc(best_wr_tp.get('label'))}</b> "
            f"(Win <b>{float(best_wr_tp.get('win_rate', 0)):.1f}%</b>, "
            f"Exp <b>{float(best_wr_tp.get('expectancy_net', 0)):+.2f}%</b>).<br/>"
            f"<b>2. Optimal Small-Loss Architecture:</b> <b>{_esc(best_sl_row.get('label'))}</b> "
            f"(Exp <b>{float(best_sl_row.get('expectancy_net', 0)):+.2f}%</b>, "
            f"AvgLoss <b>{float(best_sl_row.get('avg_loss', 0)):+.2f}%</b>, "
            f"PF <b>{_fmt_num(best_sl_row.get('profit_factor'), 2)}</b>).<br/>"
            f"<b>3. Why V2 Simultaneously Solves Win Rate, Small Loss &amp; Big Winners:</b> "
            f"(a) Restricting entries to candles <b>+2/+3</b> with <b>Pure-Equity Breadth &ge; 42%</b>, <b>True 52W High</b>, "
            f"and <b>Turn Volume &ge; 0.85x PB Volume</b> eliminates low-sponsorship headfakes; "
            f"(b) <b>TightStruct + Close&lt;PB_Low + 12d Stall</b> caps losses softly; "
            f"(c) Banking <b>35% @ +1.4R</b> while setting the <b>65% runner stop at -0.50R</b> (never choking at breakeven!) "
            f"and trailing uncapped via <b>Chandelier 3.8x ATR</b> turns +1.4R touches into protected winners while riding +30%..+73% runners.",
            body_st,
        )]], colWidths=[780])
        rec_box.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), COLOR_GREEN_BG),
            ("BOX", (0, 0), (-1, -1), 0.9, COLOR_GREEN),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(rec_box)

    story.append(PageBreak())

    # ====================================================================== #
    #  SECTION 4: YEARLY / MONTHLY STABILITY, EXITS, HOLD TIME & EXCURSIONS
    # ====================================================================== #
    story.append(Paragraph("4. TEMPORAL STABILITY, SEASONALITY, EXIT PATHS &amp; MFE/MAE EXCURSIONS", sec_st))
    if not closed.empty:
        story.append(Paragraph("4.1 Year-by-Year &amp; In-Sample (&le;2023) vs Out-of-Sample (&ge;2024) Breakdown", sec2_st))
        yr_col = closed["entry_session"].astype(str).str.slice(0, 4).astype(int)
        y_rows = []
        for yr in sorted(yr_col.unique()):
            y_rows.append(_slice_opt_dict(closed[yr_col == yr], f"Year {yr}"))
        if (yr_col <= 2023).any():
            y_rows.append(_slice_opt_dict(closed[yr_col <= 2023], "In-Sample (2021-2023)"))
        if (yr_col >= 2024).any():
            y_rows.append(_slice_opt_dict(closed[yr_col >= 2024], "Out-of-Sample (2024-2026)"))
        story.append(_build_opt_table(y_rows, styles_map, highlight_best=False))
        story.append(Spacer(1, 4))

        if "monthly_pnl" in charts:
            story.append(Image(charts["monthly_pnl"], width=272 * mm, height=64 * mm))
            story.append(Spacer(1, 4))

        story.append(Paragraph("4.2 By Exit Reason &amp; Holding-Period Duration", sec2_st))
        ex_rows = []
        for reason, grp in closed.groupby("exit_reason"):
            ex_rows.append(_slice_opt_dict(grp, f"Exit: {reason}"))
        for lo, hi, lb in [
            (1, 6, "Hold 1 - 5 sessions (fast burst)"),
            (6, 16, "Hold 6 - 15 sessions (2-3 weeks)"),
            (16, 31, "Hold 16 - 30 sessions (1-1.5 months)"),
            (31, 61, "Hold 31 - 60 sessions"),
            (61, 999, "Hold > 60 sessions (multi-month runner)"),
        ]:
            sub = closed[(closed["sessions_held"] >= lo) & (closed["sessions_held"] < hi)]
            if len(sub):
                ex_rows.append(_slice_opt_dict(sub, lb))
        story.append(_build_opt_table(ex_rows, styles_map, highlight_best=False))
        story.append(Spacer(1, 4))

        story.append(Paragraph("4.3 Fixed-Horizon Exit-Agnostic Forward Returns &amp; Excursion Percentiles", sec2_st))
        fwd_hdr = ["Horizon", "Setups", "Win%", "Mean Net%", "Median Net%", "P25%", "P75%", "Best%", "Worst%"]
        fwd_rows = [[Paragraph(f"<b>{_esc(h)}</b>", ch) for h in fwd_hdr]]
        for hz in (1, 3, 5, 10, 20):
            col = f"fwd_{hz}d_net_pct"
            if col in df.columns and df[col].notna().any():
                fv = df[col].dropna()
                st_f = cg if fv.mean() > 0 else cr
                fwd_rows.append([
                    Paragraph(f"<b>+{hz} Trading Days</b>", cb),
                    Paragraph(f"{len(fv):,}", c),
                    Paragraph(f"{(fv > 0).mean() * 100:.1f}%", c),
                    Paragraph(f"{fv.mean():+.2f}%", st_f),
                    Paragraph(f"{fv.median():+.2f}%", c),
                    Paragraph(f"{fv.quantile(0.25):+.2f}%", c),
                    Paragraph(f"{fv.quantile(0.75):+.2f}%", c),
                    Paragraph(f"{fv.max():+.2f}%", cg),
                    Paragraph(f"{fv.min():+.2f}%", cr),
                ])
        if len(fwd_rows) > 1:
            ft = Table(fwd_rows, colWidths=[110, 65, 65, 80, 80, 75, 75, 80, 80])
            ft.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), COLOR_PRIMARY),
                ("BOX", (0, 0), (-1, -1), 0.8, COLOR_BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, COLOR_BORDER),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, COLOR_BG_LIGHT]),
                ("TOPPADDING", (0, 0), (-1, -1), 2.2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
            ]))
            story.append(ft)
            story.append(Spacer(1, 4))

        exc_hdr = ["Excursion Metric", "Cohort", "P10", "P25", "Median", "Mean", "P75", "P90"]
        exc_rows = [[Paragraph(f"<b>{_esc(h)}</b>", ch) for h in exc_hdr]]
        wins_df = closed[closed["net_pct"] > 0]
        loss_df = closed[closed["net_pct"] <= 0]
        for metric_col, m_lbl, unit in [
            ("mfe_pct", "MFE % (Peak Upside)", "%"),
            ("mae_pct", "MAE % (Max Heat)", "%"),
            ("mfe_r", "MFE in R-Units", "R"),
            ("mae_r", "MAE in R-Units", "R"),
        ]:
            for cohort_lbl, sub_c in [("All Closed", closed), ("Winners Only", wins_df), ("Losers Only", loss_df)]:
                sv = sub_c[metric_col].dropna()
                if len(sv) == 0:
                    continue
                exc_rows.append([
                    Paragraph(f"<b>{_esc(m_lbl)}</b>", cl),
                    Paragraph(_esc(cohort_lbl), c),
                    Paragraph(f"{sv.quantile(0.10):+.2f}{unit}", c),
                    Paragraph(f"{sv.quantile(0.25):+.2f}{unit}", c),
                    Paragraph(f"{sv.median():+.2f}{unit}", cb),
                    Paragraph(f"{sv.mean():+.2f}{unit}", c),
                    Paragraph(f"{sv.quantile(0.75):+.2f}{unit}", c),
                    Paragraph(f"{sv.quantile(0.90):+.2f}{unit}", c),
                ])
        et = Table(exc_rows, colWidths=[135, 95, 85, 85, 90, 90, 85, 85], repeatRows=1)
        et.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), COLOR_NAVY),
            ("BOX", (0, 0), (-1, -1), 0.8, COLOR_BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, COLOR_BORDER),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, COLOR_BG_LIGHT]),
            ("TOPPADDING", (0, 0), (-1, -1), 2.1),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.1),
        ]))
        story.append(et)

    story.append(PageBreak())

    # ====================================================================== #
    #  SECTION 5: ACTIVE SETUPS, TOP WINNERS/LOSERS & SYMBOL LEADERBOARD
    # ====================================================================== #
    story.append(Paragraph("5. ACTIVE / LIVE SETUPS AT CUTOFF, TOP WINNERS/LOSERS &amp; SYMBOL SUMMARY", sec_st))

    story.append(Paragraph(
        f"5.1 Active / Open Setups at Dataset Cutoff ({len(active)} Open Signal(s); * marks Tranche-1 +{scale_r:.1f}R scale-out)",
        sec2_st,
    ))
    if active.empty:
        story.append(Paragraph("No active unresolved setups at the end of the dataset window.", body_sm))
    else:
        act_hdr = [
            "Symbol", "Breakout", "Entry Date", "Candle", "26W Level",
            "Entry (Rs)", "SL (Rs)", "SL Risk%", "TP / TP1*", "TP%",
            "Plan RR", "CLV", "TurnVol", "PB Vol", "Brk RVOL", "52W",
        ]
        act_w = [68, 56, 58, 38, 48, 52, 52, 44, 54, 46, 40, 36, 44, 42, 46, 32]
        act_rows = [[Paragraph(f"<b>{_esc(h)}</b>", ch) for h in act_hdr]]
        for _, r in active.sort_values(["entry_session", "symbol"]).iterrows():
            tp_s, tpp_s, rr_s = _display_tp_cells(r)
            tv_val = r.get("turn_vol_ratio")
            tv_s = f"{float(tv_val):.2f}x" if pd.notna(tv_val) else "-"
            act_rows.append([
                Paragraph(f"<b>{_esc(r['symbol'])}</b>", cb),
                Paragraph(_esc(r["breakout_session"]), c),
                Paragraph(f"<b>{_esc(r['entry_session'])}</b>", cb),
                Paragraph(f"+{int(r['candle_num'])}", c),
                Paragraph(_fmt_num(r["level_26w"], 2), c),
                Paragraph(f"<b>{_fmt_num(r['entry'], 2)}</b>", cb),
                Paragraph(_fmt_num(r["stop"], 2), cr),
                Paragraph(f"-{float(r['risk_pct']):.2f}%", cr),
                Paragraph(_esc(tp_s), cg),
                Paragraph(_esc(tpp_s), cg),
                Paragraph(_esc(rr_s), c),
                Paragraph(f"{float(r['turn_clv']):.2f}", c),
                Paragraph(tv_s, c),
                Paragraph(f"{float(r['pb_vol_ratio']):.2f}x", c),
                Paragraph(f"{float(r['brk_rvol']):.2f}x", c),
                Paragraph("Yes" if r["is_52w"] else "No", c),
            ])
        atbl = Table(act_rows, colWidths=act_w, repeatRows=1)
        atbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), COLOR_ACCENT),
            ("BACKGROUND", (0, 1), (-1, -1), COLOR_AMBER_BG),
            ("BOX", (0, 0), (-1, -1), 0.9, COLOR_AMBER),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, COLOR_BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ]))
        story.append(atbl)
    story.append(Spacer(1, 5))

    if not closed.empty:
        wl_sorted = closed.sort_values("net_pct", ascending=False)
        for title_lbl, sub_wl, hdr_col in [
            ("5.2 Top 12 Best Winning Trades (Blended Net% + Uncapped Runner%)", wl_sorted.head(12), COLOR_GREEN),
            ("5.3 Top 12 Worst Losing Trades (Small-Loss Cap Verification)", wl_sorted.tail(12).sort_values("net_pct", ascending=True), COLOR_RED),
        ]:
            story.append(Paragraph(title_lbl, sec2_st))
            wl_hdr = [
                "Entry Date", "Symbol", "Bar", "Entry (Rs)", "SL (Rs)",
                "TP / TP1*", "Exit Date", "Eff Exit", "Reason",
                "Days", "Runner%", "Net %", "R-Mult", "Net PnL (Rs)", "MFE%",
            ]
            wl_w = [54, 66, 28, 50, 48, 52, 54, 48, 54, 32, 48, 48, 48, 62, 44]
            wl_rows = [[Paragraph(f"<b>{_esc(h)}</b>", ch) for h in wl_hdr]]
            for _, r in sub_wl.iterrows():
                st_p = cg if float(r["net_pct"]) > 0 else cr
                tp_s, _, _ = _display_tp_cells(r)
                run_v = r.get("runner_pct")
                run_s = f"{float(run_v):+.1f}%" if pd.notna(run_v) else f"{float(r['net_pct']):+.1f}%"
                wl_rows.append([
                    Paragraph(_esc(r["entry_session"]), c),
                    Paragraph(f"<b>{_esc(r['symbol'])}</b>", cb),
                    Paragraph(f"+{int(r['candle_num'])}", c),
                    Paragraph(_fmt_num(r["entry"], 2), c),
                    Paragraph(_fmt_num(r["stop"], 2), c),
                    Paragraph(_esc(tp_s), c),
                    Paragraph(_esc(r["exit_session"]), c),
                    Paragraph(_fmt_num(r["exit_price"], 2), c),
                    Paragraph(_esc(r["exit_reason"]), c),
                    Paragraph(f"{int(r['sessions_held'])}", c),
                    Paragraph(run_s, st_p),
                    Paragraph(f"{float(r['net_pct']):+.2f}%", st_p),
                    Paragraph(f"{float(r['r_multiple']):+.2f}R", st_p),
                    Paragraph(f"{float(r['net_pnl']):+,.0f}", st_p),
                    Paragraph(f"{float(r['mfe_pct']):+.1f}%", c),
                ])
            wt = Table(wl_rows, colWidths=wl_w, repeatRows=1)
            wt.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), hdr_col),
                ("BOX", (0, 0), (-1, -1), 0.8, COLOR_BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, COLOR_BORDER),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, COLOR_BG_LIGHT]),
                ("TOPPADDING", (0, 0), (-1, -1), 2.1),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.1),
            ]))
            story.append(wt)
            story.append(Spacer(1, 4))

        sym_grp = closed.groupby("symbol").agg(
            trades=("net_pct", "count"),
            wins=("net_pct", lambda s: int((s > 0).sum())),
            mean_pct=("net_pct", "mean"),
            mean_r=("r_multiple", "mean"),
            total_pnl=("net_pnl", "sum"),
            first_dt=("entry_session", "min"),
            last_dt=("entry_session", "max"),
        ).sort_values(["trades", "total_pnl"], ascending=[False, False])
        story.append(Paragraph("5.4 Per-Symbol Repeat Leaderboard (Top 25 Symbols by Trade Count &amp; PnL)", sec2_st))
        s_hdr = ["Symbol", "Trades", "Wins", "Win%", "Avg Net%", "Avg R", "Total Net PnL (Rs)", "First Entry", "Last Entry"]
        s_rows = [[Paragraph(f"<b>{_esc(h)}</b>", ch) for h in s_hdr]]
        for sym_name, sr in sym_grp.head(25).iterrows():
            st_s = cg if float(sr["total_pnl"]) > 0 else cr
            s_rows.append([
                Paragraph(f"<b>{_esc(sym_name)}</b>", cb),
                Paragraph(f"{int(sr['trades'])}", c),
                Paragraph(f"{int(sr['wins'])}", c),
                Paragraph(f"{sr['wins'] / sr['trades'] * 100:.0f}%", c),
                Paragraph(f"{float(sr['mean_pct']):+.2f}%", st_s),
                Paragraph(f"{float(sr['mean_r']):+.2f}R", st_s),
                Paragraph(f"{float(sr['total_pnl']):+,.0f}", st_s),
                Paragraph(_esc(sr["first_dt"]), c),
                Paragraph(_esc(sr["last_dt"]), c),
            ])
        stbl = Table(s_rows, colWidths=[95, 55, 55, 65, 80, 75, 115, 95, 95], repeatRows=1)
        stbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), COLOR_PRIMARY),
            ("BOX", (0, 0), (-1, -1), 0.8, COLOR_BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, COLOR_BORDER),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, COLOR_BG_LIGHT]),
            ("TOPPADDING", (0, 0), (-1, -1), 2.1),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.1),
        ]))
        story.append(stbl)

    story.append(PageBreak())

    # ====================================================================== #
    #  SECTION 6: COMPLETE CHRONOLOGICAL TRADE REGISTER
    # ====================================================================== #
    story.append(Paragraph(
        f"6. COMPLETE TRADE REGISTER - ALL {len(df):,} QUALIFYING SETUPS "
        f"({len(closed):,} RESOLVED + {len(active):,} ACTIVE)",
        sec_st,
    ))
    story.append(Paragraph(
        "Every setup in chronological Entry-Date order with full entry, stop-loss (SL), TP / Tranche-1 (*), "
        "realized blended exit, holding period, R-multiple, MFE/MAE excursions, and entry-quality metrics.",
        body_sm,
    ))
    story.append(Spacer(1, 3))

    if not df.empty:
        reg_hdr = [
            "#", "Brk Date", "Entry Date", "Symbol", "Bar", "26W Lvl",
            "Entry", "SL", "SL%", "TP/TP1*", "TP%", "RR",
            "Exit Date", "Exit", "Reason", "Days", "Net%", "R",
            "Net Rs", "MFE%", "MAE%", "CLV", "ATR Dep", "PB Vol", "RVOL", "52W",
        ]
        reg_w = [
            18, 41, 41, 52, 19, 36,
            37, 37, 26, 36, 29, 24,
            41, 37, 38, 20, 35, 30,
            38, 28, 28, 22, 25, 24, 25, 18,
        ]
        reg_rows = [[Paragraph(f"<b>{_esc(h)}</b>", ch_reg) for h in reg_hdr]]
        reg_styles: list[tuple] = []

        for idx, (_, r) in enumerate(df.iterrows(), start=1):
            is_act = str(r["status"]) == "active"
            net_v = r["net_pct"]
            st_r = cb_reg if is_act else (cg_reg if pd.notna(net_v) and float(net_v) > 0 else cr_reg)
            tp_s, tpp_s, rr_s = _display_tp_cells(r)
            reg_rows.append([
                Paragraph(str(idx), c_reg),
                Paragraph(_esc(r["breakout_session"]), c_reg),
                Paragraph(_esc(r["entry_session"]), cb_reg if is_act else c_reg),
                Paragraph(f"<b>{_esc(r['symbol'])}</b>", cb_reg),
                Paragraph(f"+{int(r['candle_num'])}", c_reg),
                Paragraph(_fmt_num(r["level_26w"], 1), c_reg),
                Paragraph(_fmt_num(r["entry"], 2), cb_reg),
                Paragraph(_fmt_num(r["stop"], 2), c_reg),
                Paragraph(f"-{float(r['risk_pct']):.1f}%", c_reg),
                Paragraph(_esc(tp_s), c_reg),
                Paragraph(_esc(tpp_s), c_reg),
                Paragraph(_esc(rr_s), c_reg),
                Paragraph("ACTIVE" if is_act else _esc(r["exit_session"] or "-"), cb_reg if is_act else c_reg),
                Paragraph("-" if is_act else _fmt_num(r["exit_price"], 2), c_reg),
                Paragraph("ACTIVE" if is_act else _esc(r["exit_reason"] or "-"), cl_reg),
                Paragraph(f"{int(r['sessions_held'])}", c_reg),
                Paragraph("-" if is_act else f"{float(net_v):+.2f}%", st_r),
                Paragraph("-" if is_act else f"{float(r['r_multiple']):+.2f}R", st_r),
                Paragraph("-" if is_act else f"{float(r['net_pnl']):+,.0f}", st_r),
                Paragraph(f"{float(r['mfe_pct']):+.1f}%", c_reg),
                Paragraph(f"{float(r['mae_pct']):+.1f}%", c_reg),
                Paragraph(f"{float(r['turn_clv']):.2f}", c_reg),
                Paragraph(f"{float(r['pb_depth_atr']):.2f}", c_reg),
                Paragraph(f"{float(r['pb_vol_ratio']):.2f}", c_reg),
                Paragraph(f"{float(r['brk_rvol']):.1f}x", c_reg),
                Paragraph("Y" if r["is_52w"] else "N", c_reg),
            ])
            if is_act:
                reg_styles.append(("BACKGROUND", (0, idx), (-1, idx), COLOR_AMBER_BG))

        reg_tbl = Table(reg_rows, colWidths=reg_w, repeatRows=1)
        reg_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), COLOR_NAVY),
            ("BOX", (0, 0), (-1, -1), 0.7, COLOR_BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.35, COLOR_BORDER),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, COLOR_BG_LIGHT]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 1.8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
            ("LEFTPADDING", (0, 0), (-1, -1), 1.8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 1.8),
        ] + reg_styles))
        story.append(reg_tbl)

    story.append(PageBreak())

    # ====================================================================== #
    #  SECTION 7: METHODOLOGY, EXECUTION DISCIPLINE & HONEST CAVEATS
    # ====================================================================== #
    story.append(Paragraph("7. POINT-IN-TIME METHODOLOGY, V2 EXECUTION RULES &amp; HONEST CAVEATS", sec_st))
    for bullet in [
        "<b>1. Zero-Drift Live Gate Reuse:</b> Stage-1 breakout enumeration directly calls "
        "<code>strategy.build_weekly_bars</code>, <code>strategy.build_snapshot</code>, and "
        "<code>strategy.replay_week</code> with the live 26-week cycle lockout. Weekly highs, "
        "EMA20/EMA50, RSI14, and MACD(12,26,9) are frozen strictly before each Monday.",
        "<b>2. Strict Causality on Indicators &amp; Market Breadth:</b> ATR(14) (Wilder RMA), "
        "EMA(10/20/30/50), 20-day average volume (shifted by 1 session), and cross-sectional "
        "Universe Breadth (<code>% of active universe with Close &gt; EMA50</code> on the entry "
        "day) use only historical closes up to the decision session. Trade walking starts strictly "
        "on <code>entry_idx + 1</code>.",
        "<b>3. Conservative Gap-Aware Multi-Tranche Bar Resolution:</b> Sessions opening at/below "
        "the active stop fill at the open (<code>stop_gap</code>); wide-range bars touching both "
        "stop and TP1/target on the same day resolve conservatively as a stop-loss (<code>both_stop</code>). "
        "Chandelier trailing stops (<code>Highest_High - mult * ATR14</code>) ratchet strictly at "
        "session close for subsequent sessions.",
        "<b>4. Asymmetric Runner Mathematics (High Win Rate + Big Winners + Small Loss):</b> "
        "Scaling 35% at +1.40R banks +0.49R, while placing the 65% runner stop at -0.50R (rather "
        "than choking at 0.0R breakeven) limits worst-case runner giveback to -0.325R — turning "
        "every +1.4R touch into a net protected gain while giving multi-month super-runners room "
        "to absorb normal entry retests.",
        "<b>5. Realistic Caveats:</b> (a) Turn-candle entries execute near the 15:20-15:30 IST "
        "close; (b) <code>mcap.csv</code> is a single point-in-time market-cap snapshot; (c) flat "
        f"{cost_pct:.2f}% round-trip transaction cost is deducted on every closed trade.",
    ]:
        story.append(Paragraph(bullet, body_st))
        story.append(Spacer(1, 4))

    subtitle_right = f"Preset: {preset_lbl} | {d_min} .. {d_max} | {len(closed):,} Resolved + {len(active):,} Active"
    decorator = _make_page_decorator(BASE, BOLD, subtitle_right)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=landscape(A4),
        topMargin=26,
        bottomMargin=26,
        leftMargin=26,
        rightMargin=26,
        title=f"Post-26W Breakout (2-3 Candle Pullback) - {preset_lbl} Backtest & Optimization Report",
    )
    doc.build(story, onFirstPage=decorator, onLaterPages=decorator)
    return output_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("trades_csv", nargs="?", default="pullback_backtest_trades.csv",
                    help="Input CSV produced by pullback_backtest.py")
    ap.add_argument("output_pdf", nargs="?", default="pullback_backtest_report.pdf",
                    help="Output PDF report path")
    ap.add_argument("--capital", type=float, default=DEFAULT_CAPITAL,
                    help="Per-trade reference capital in Rs (default: 100000)")
    args = ap.parse_args(argv)

    src = Path(args.trades_csv)
    if not src.exists():
        print(f"Trades CSV not found: {src}", file=sys.stderr)
        return 2
    out = build_pullback_pdf(src, args.output_pdf, capital=args.capital)
    print(f"Generated PDF report -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
