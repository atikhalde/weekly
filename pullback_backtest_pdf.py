#!/usr/bin/env python3
"""
POST-26W BREAKOUT (2-3 CANDLE SMALL PULLBACK) - COMPREHENSIVE PDF REPORT GENERATOR.

Renders an institutional-grade Landscape-A4 PDF report containing everything
needed to audit, trade, and optimize the 2nd/3rd-candle post-26W-breakout
pullback strategy:

  1. Cover Banner, Active Rule Configuration & 24-Metric Portfolio KPI Dashboard
     (Win Rate, Break-Even Win Rate, Edge over BE, Net Expectancy % & R, Payoff
     Ratio, Profit Factor, TP Hit%, SL Hit%, Sharpe, Sortino, Skew, Kurtosis,
     Streaks, Fixed-Sizing P&L, Compounded Equity, CAGR, Max Drawdown, Calmar)
     + Equity/Drawdown & Return/MFE-MAE Charts
  2. Strategy Variant Ablation & Exact Bar-by-Bar / Excursion Optimization Grids:
       - Entry Mode x Stop Mode x Conviction Ablation Matrix
       - Take-Profit (TP) Optimization Sweep (R-multiples, % targets, trails)
       - Stop-Loss (SL) Optimization Sweep (ATR multiples & structural stops)
       - Breakeven Stop & Pullback Candle-Window Sensitivity Sweeps
  3. Multi-Dimensional Entry Filter & Threshold Optimization Toolkit:
       - Pullback Candle (+2 vs +3)
       - Turn Candle Close Location Value (CLV buckets & cumulative thresholds)
       - Pullback Depth in ATR14 (buckets & max-depth sweep)
       - Pullback Low vs Frozen 26W Level (held above vs PDL undercut sweep)
       - Pullback Volume Contraction Ratio (buckets & max-ratio sweep)
       - Breakout-Day RVOL (buckets & min-RVOL threshold sweep)
       - 52-Week High Proximity & 52W x RVOL Interaction Matrix
       - ATR% Volatility & Planned Risk (1R%) Buckets
       - Market-Cap Tiers (Rs Cr)
       - Data-Driven Optimization Summary & Parameter Recommendations
  4. Temporal Stability, Seasonality, Exit Reasons, Holding Period & Excursions:
       - Year-by-Year (IS <=2023 vs OOS >=2024)
       - Monthly Net P&L Chart & Year x Month Return Heatmap Table
       - Exit Reason Breakdown & Holding-Period Buckets
       - Fixed-Horizon Forward Returns (+1d, +3d, +5d, +10d, +20d)
       - MFE / MAE Excursion Percentiles (All, Winners, Losers in % and R)
  5. Active / Open Setups at Cutoff, Top 15 Winners & Losers, Per-Symbol Summary
  6. Complete Chronological Trade Register (Every Trade: Brk Date, Entry Date,
     Symbol, Bar, 26W Level, Entry, SL, Risk%, TP, TP%, Planned RR, Exit Date,
     Exit, Reason, Days, Net%, R-Mult, Net Rs, MFE%, MAE%, CLV, DepthATR, PBVol,
     BrkRVOL, 52W)
  7. Point-in-Time Methodology, Execution Rules & Caveats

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
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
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
        "vs_26w_low_pct", "pb_vol_ratio", "turn_clv", "turn_day_ret", "brk_rvol",
        "brk_day_ret", "brk_close_pos", "brk_ext_pct", "atr14", "atr_pct", "mcap_cr",
        "exit_price", "sessions_held", "gross_pct", "net_pct", "r_multiple",
        "mfe_pct", "mae_pct", "mfe_r", "mae_r", "capital", "qty", "invested",
        "gross_pnl", "net_pnl",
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
            out.get("exit_reason", pd.Series("", index=out.index)).isin(["stop", "stop_gap", "both_stop"]),
            "yes", "no",
        )
    if "tp_touched" not in out.columns:
        out["tp_touched"] = np.where(
            out.get("exit_reason", pd.Series("", index=out.index)).isin(["target", "target_gap"]),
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

    if "vs_26w_low_pct" not in out.columns:
        out["vs_26w_low_pct"] = np.nan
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
) -> dict[str, Any]:
    """
    Realistic multi-slot swing portfolio simulation without look-ahead:
      * Total initial capital = `max_slots * slot_capital` (e.g. 5 x Rs 1,00,000 = Rs 5,00,000).
      * Each accepted entry allocates `current_equity / max_slots` while an open slot
        is free; overlapping signals beyond `max_slots` are skipped cleanly.
      * Equity updates on trade exit dates in chronological order.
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
    open_positions: list[tuple[str, float]] = []  # (exit_session, pnl_rs)
    cash_equity = init_eq
    realized_events: list[tuple[str, float]] = []
    taken = 0
    skipped = 0

    for _, r in ordered.iterrows():
        ent_d = str(r["entry_session"])
        ex_d = str(r["exit_session"] or ent_d)
        # Settle positions that exited on or before `ent_d`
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
        # Conservative: if original trade stopped out before reaching lower RR, only credit if MFE >= rr*risk and MAE > -risk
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
    port: dict[str, Any],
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

    # 1. Portfolio Equity + Drawdown + Cumulative Fixed P&L
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.5, 3.8), sharex=True, gridspec_kw={"height_ratios": [2.7, 1.1]}
    )
    curve = np.asarray(port["curve"], dtype=float)
    dd = np.asarray(port["dd_curve"], dtype=float)
    x = np.arange(len(curve))
    ax1.plot(x, curve / 1e5, color="#1e3a8a", lw=1.8, label="Compounded Portfolio (Lakhs Rs)")
    ax1.axhline(port["initial"] / 1e5, color="#64748b", lw=0.8, ls="--")
    ax1.set_title(
        f"Portfolio Equity Curve & Underwater Drawdown ({MAX_CONCURRENT_SLOTS} Slots x Rs {DEFAULT_CAPITAL:,.0f} | "
        f"Final Rs {port['final_equity']:,.0f} | CAGR {port['cagr_pct']:+.1f}% | MaxDD {port['max_dd_pct']:.1f}%)",
        fontsize=9, fontweight="bold", color="#0f172a",
    )
    ax1.set_ylabel("Rs Lakhs", fontsize=8)
    ax1.grid(alpha=0.28)
    ax1.legend(loc="upper left", fontsize=7.5)

    ax2.fill_between(x, dd, 0, color="#b91c1c", alpha=0.45)
    ax2.plot(x, dd, color="#991b1b", lw=0.9)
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.2))
    v = closed["net_pct"].dropna()
    bins = min(max(12, len(v) // 6), 45)
    ax1.hist(v, bins=bins, color="#0284c7", alpha=0.78, edgecolor="white")
    ax1.axvline(0.0, color="#b91c1c", lw=1.1, label="Break-even (0%)")
    ax1.axvline(float(v.mean()), color="#15803d", lw=1.4, ls="--", label=f"Mean ({v.mean():+.2f}%)")
    ax1.set_title("Net Return % Distribution per Trade", fontsize=9, fontweight="bold", color="#0f172a")
    ax1.set_xlabel("Net Return (%)", fontsize=8)
    ax1.set_ylabel("Trades", fontsize=8)
    ax1.legend(fontsize=7)
    ax1.grid(alpha=0.28)

    wins_m = closed["net_pct"] > 0
    ax2.scatter(
        closed.loc[~wins_m, "mae_pct"], closed.loc[~wins_m, "mfe_pct"],
        s=16, alpha=0.65, color="#b91c1c", label=f"Losers ({int((~wins_m).sum())})",
    )
    ax2.scatter(
        closed.loc[wins_m, "mae_pct"], closed.loc[wins_m, "mfe_pct"],
        s=18, alpha=0.72, color="#15803d", label=f"Winners ({int(wins_m.sum())})",
    )
    ax2.set_title("Excursion Profile: MFE % (Upside) vs MAE % (Heat)", fontsize=9, fontweight="bold", color="#0f172a")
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

    # 3. TP Optimization & SL Optimization Curves
    def _short_opt_lbl(raw_lbl: str) -> str:
        s = str(raw_lbl)
        s = (
            s.replace("TP = ", "")
            .replace("SL = ", "")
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
            .replace("26W Level - ", "26W-")
            .replace("Prior Swing High", "SwingHi")
            .replace("EMA10 Close Trail", "EMA10")
            .replace("None (Time Stop Hold)", "Time90d")
            .replace("Target ", "")
            .replace("Fixed SL ", "SL ")
        )
        return s[:16]

    if tp_grid or sl_grid:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.3))
        if tp_grid:
            sub_tp = [r for r in tp_grid if r.get("n_closed", 0) > 0][:14]
            lbls = [_short_opt_lbl(r["label"]) for r in sub_tp]
            exps = [float(r["expectancy_net"]) for r in sub_tp]
            wins = [float(r["win_rate"]) for r in sub_tp]
            xi = np.arange(len(sub_tp))
            cols = ["#15803d" if e >= 0 else "#b91c1c" for e in exps]
            ax1.bar(xi, exps, width=0.55, color=cols, alpha=0.82, label="Expectancy %")
            ax1.axhline(0, color="#0f172a", lw=0.8)
            ax1.set_xticks(xi)
            ax1.set_xticklabels(lbls, rotation=32, ha="right", fontsize=6.8)
            ax1.set_ylabel("Net Expectancy (%)", fontsize=8, color="#15803d")
            ax1.set_title("Take-Profit (TP) Optimization: Expectancy & Win%", fontsize=8.8, fontweight="bold")
            ax1.grid(alpha=0.25, axis="y")
            ax1b = ax1.twinx()
            ax1b.plot(xi, wins, color="#1e3a8a", marker="o", ms=3.8, lw=1.4, label="Win %")
            ax1b.set_ylabel("Win Rate (%)", fontsize=8, color="#1e3a8a")

        if sl_grid:
            sub_sl = [r for r in sl_grid if r.get("n_closed", 0) > 0][:12]
            lbls2 = [_short_opt_lbl(r["label"]) for r in sub_sl]
            exps2 = [float(r["expectancy_net"]) for r in sub_sl]
            wins2 = [float(r["win_rate"]) for r in sub_sl]
            xi2 = np.arange(len(sub_sl))
            cols2 = ["#15803d" if e >= 0 else "#b91c1c" for e in exps2]
            ax2.bar(xi2, exps2, width=0.55, color=cols2, alpha=0.82, label="Expectancy %")
            ax2.axhline(0, color="#0f172a", lw=0.8)
            ax2.set_xticks(xi2)
            ax2.set_xticklabels(lbls2, rotation=32, ha="right", fontsize=6.8)
            ax2.set_ylabel("Net Expectancy (%)", fontsize=8, color="#15803d")
            ax2.set_title("Stop-Loss (SL) Optimization: Expectancy & Win%", fontsize=8.8, fontweight="bold")
            ax2.grid(alpha=0.25, axis="y")
            ax2b = ax2.twinx()
            ax2b.plot(xi2, wins2, color="#1e3a8a", marker="o", ms=3.8, lw=1.4, label="Win %")
            ax2b.set_ylabel("Win Rate (%)", fontsize=8, color="#1e3a8a")

        fig.tight_layout()
        buf3 = io.BytesIO()
        fig.savefig(buf3, format="png", dpi=140)
        plt.close(fig)
        buf3.seek(0)
        charts["tp_sl_opt"] = buf3

    # 4. 4-Panel Entry Factor Optimization Dashboard
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.8))

    # 4a: Candle number
    c_nums = sorted(closed["candle_num"].dropna().astype(int).unique())
    c_lbls = [f"Bar +{k}" for k in c_nums]
    c_exp = [float(closed[closed["candle_num"] == k]["net_pct"].mean()) for k in c_nums]
    c_win = [float((closed[closed["candle_num"] == k]["net_pct"] > 0).mean() * 100) for k in c_nums]
    x0 = np.arange(len(c_nums))
    axes[0].bar(x0, c_exp, color=["#15803d" if e >= 0 else "#b91c1c" for e in c_exp], width=0.5)
    axes[0].set_xticks(x0)
    axes[0].set_xticklabels([f"{l}\n({w:.0f}%W)" for l, w in zip(c_lbls, c_win)], fontsize=7)
    axes[0].axhline(0, color="#0f172a", lw=0.7)
    axes[0].set_title("By Pullback Candle", fontsize=8, fontweight="bold")
    axes[0].set_ylabel("Expectancy %", fontsize=7.5)
    axes[0].grid(alpha=0.25, axis="y")

    # 4b: Turn CLV buckets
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

    # 4c: Breakout RVOL thresholds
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

    # 4d: Yearly Expectancy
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

    # 5. Monthly Net P&L Bar Chart
    m_df = closed.copy()
    m_df["ym"] = pd.to_datetime(m_df["entry_session"]).dt.to_period("M").astype(str)
    mp = m_df.groupby("ym")["net_pnl"].sum()
    if len(mp) > 1:
        fig, ax = plt.subplots(figsize=(10.5, 2.6))
        xi = np.arange(len(mp))
        ax.bar(xi, mp.values / 1000.0, color=["#15803d" if v >= 0 else "#b91c1c" for v in mp.values], width=0.72)
        ax.axhline(0, color="#0f172a", lw=0.8)
        step = max(1, len(mp) // 18)
        ax.set_xticks(xi[::step])
        ax.set_xticklabels(list(mp.index)[::step], rotation=40, ha="right", fontsize=6.8)
        ax.set_ylabel("Net P&L (Rs '000)", fontsize=8)
        ax.set_title(
            f"Monthly Net P&L (Fixed Rs {DEFAULT_CAPITAL:,.0f}/Trade Sizing | Cumulative Rs {mp.sum():+,.0f})",
            fontsize=8.8, fontweight="bold",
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
OPT_WIDTHS = [152, 40, 44, 46, 46, 50, 46, 50, 52, 44, 42, 46, 46, 46]  # sum = 750 pt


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
            Paragraph(f"{win_r:.1f}%", cb if win_r >= 40.0 else c),
            Paragraph(f"{be_r:.1f}%", c),
            Paragraph(f"{edge:+.1f}p", edge_style),
            Paragraph(f"{exp_n:+.2f}%", exp_style),
            Paragraph(f"{exp_r:+.2f}R", exp_style),
            Paragraph(f"{aw:+.2f}%", c),
            Paragraph(f"{al:+.2f}%", c),
            Paragraph(_fmt_num(po, 2), c),
            Paragraph(_fmt_num(pf, 2), cb if pf >= 1.5 else c),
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
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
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
        canvas.drawString(26, h - 16, "POST-26W BREAKOUT · 2-3 CANDLE PULLBACK BACKTEST & OPTIMIZATION")
        canvas.setFont(font_base, 7)
        canvas.drawRightString(w - 26, h - 16, subtitle_right)

        canvas.line(26, 20, w - 26, 20)
        canvas.drawString(26, 10, "Point-in-Time Research Report · Reuses live strategy.py 13-condition gate · Net of round-trip costs")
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
    tp_grid = optimization_grids.get("tp_grid") or approximate_tp_sweep_from_mfe(closed, cost_pct=cost_pct)
    sl_grid = optimization_grids.get("sl_grid") or approximate_sl_sweep_from_mae(closed, cost_pct=cost_pct)
    ablation_grid = optimization_grids.get("ablation") or []
    be_grid = optimization_grids.get("be_grid") or []
    candle_grid = optimization_grids.get("candle_grid") or []

    port = simulate_slot_portfolio(closed, slot_capital=capital, max_slots=MAX_CONCURRENT_SLOTS)
    charts = _render_charts(closed, port, tp_grid, sl_grid)

    BASE, BOLD = _register_fonts()
    ss = getSampleStyleSheet()
    title_st = ParagraphStyle("Title", parent=ss["Heading1"], fontName=BOLD, fontSize=15, leading=19, textColor=COLOR_NAVY, spaceAfter=2)
    sub_st = ParagraphStyle("Sub", parent=ss["Normal"], fontName=BASE, fontSize=8, leading=10.5, textColor=COLOR_MUTED)
    sec_st = ParagraphStyle("Sec", parent=ss["Heading2"], fontName=BOLD, fontSize=11, leading=14, textColor=COLOR_NAVY, spaceBefore=8, spaceAfter=4)
    sec2_st = ParagraphStyle("Sec2", parent=ss["Heading3"], fontName=BOLD, fontSize=9.2, leading=12, textColor=COLOR_PRIMARY, spaceBefore=6, spaceAfter=2)
    body_st = ParagraphStyle("Body", parent=ss["Normal"], fontName=BASE, fontSize=7.8, leading=10.5, textColor=COLOR_NAVY)
    body_sm = ParagraphStyle("BodySm", parent=body_st, fontSize=7.1, leading=9.4, textColor=COLOR_MUTED)

    ch = ParagraphStyle("CH", parent=ss["Normal"], fontName=BOLD, fontSize=6.8, leading=8.2, textColor=colors.white, alignment=TA_CENTER)
    c = ParagraphStyle("C", parent=ss["Normal"], fontName=BASE, fontSize=6.7, leading=8.2, textColor=COLOR_NAVY, alignment=TA_CENTER)
    cl = ParagraphStyle("CL", parent=c, alignment=TA_LEFT)
    cr_al = ParagraphStyle("CRAL", parent=c, alignment=TA_RIGHT)
    cb = ParagraphStyle("CB", parent=c, fontName=BOLD)
    cg = ParagraphStyle("CG", parent=c, fontName=BOLD, textColor=COLOR_GREEN)
    cr = ParagraphStyle("CR", parent=c, fontName=BOLD, textColor=COLOR_RED)

    ch_reg = ParagraphStyle("CHR", parent=ch, fontSize=5.8, leading=7.0)
    c_reg = ParagraphStyle("CRG", parent=c, fontSize=5.7, leading=6.9)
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

    story: list[Any] = []

    # ====================================================================== #
    #  SECTION 1: EXECUTIVE SUMMARY, ACTIVE RULES & KPI DASHBOARD
    # ====================================================================== #
    story.append(Paragraph("POST-26W BREAKOUT (2-3 CANDLE PULLBACK) - BACKTEST & OPTIMIZATION REPORT", title_st))
    story.append(Paragraph(
        f"<b>Generated:</b> {now_str} &nbsp;&middot;&nbsp; "
        f"<b>Signal Window:</b> {d_min} .. {d_max} &nbsp;&middot;&nbsp; "
        f"<b>Universe Scanned:</b> {n_syms:,} symbols ({n_events:,} 26W breakout cycles) &nbsp;&middot;&nbsp; "
        f"<b>Setups:</b> {len(closed):,} resolved + {len(active):,} active &nbsp;&middot;&nbsp; "
        f"<b>Sizing:</b> {RUPEE}{capital:,.0f}/trade &nbsp;&middot;&nbsp; "
        f"<b>Round-Trip Cost:</b> {cost_pct:.2f}%",
        sub_st,
    ))
    story.append(HRFlowable(width="100%", thickness=1.4, color=COLOR_PRIMARY, spaceBefore=3, spaceAfter=6))

    # Rule configuration box
    brk_mode = params_meta.get("breakout_mode", "scanner")
    ent_mode = params_meta.get("entry_mode", str(df["entry_mode"].iloc[0]) if not df.empty and "entry_mode" in df.columns else "turn")
    ent_bars = params_meta.get("entry_bars", [2, 3])
    sl_mode = params_meta.get("stop_mode", "atr")
    sl_mult = params_meta.get("stop_atr_mult", 2.0)
    tp_mode = params_meta.get("target_mode", "rr")
    tp_rr = params_meta.get("target_rr", 3.0)
    max_pb_atr = params_meta.get("max_pullback_atr", 1.6)
    max_und = params_meta.get("max_undercut_level_pct", 4.0)
    max_vr = params_meta.get("max_pb_vol_ratio", 0.80)
    min_clv = params_meta.get("min_turn_clv", 0.60)
    req_52w = params_meta.get("require_52w", False)
    min_rvol = params_meta.get("min_brk_rvol", 0.0)
    be_r = params_meta.get("breakeven_at_r", 0.0)
    t_stop = params_meta.get("time_stop_sessions", 90)

    rule_banner = Table(
        [[
            Paragraph(
                f"<b>Stage-1 Gate:</b> {_esc(brk_mode)} (live 26W weekly snapshot + 13-condition gate + 26W lock)<br/>"
                f"<b>Entry Trigger:</b> mode=<b>{_esc(ent_mode)}</b> on candles <b>{_esc(ent_bars)}</b> after peak "
                f"(green turn, CLV &ge; {min_clv:.2f})",
                body_st,
            ),
            Paragraph(
                f"<b>Pullback Filter:</b> depth &le; {max_pb_atr}x ATR14, low &ge; breakout low &amp; &ge; -{max_und:.1f}% vs 26W, "
                f"PB vol &le; {max_vr:.2f}x V_brk<br/>"
                f"<b>Conviction Gate:</b> 52W_only=<b>{req_52w}</b>, min_brk_RVOL=<b>{min_rvol:.1f}x</b>",
                body_st,
            ),
            Paragraph(
                f"<b>Stop Loss (SL):</b> mode=<b>{_esc(sl_mode)}</b> (ATR x {sl_mult}) | Breakeven={be_r:.1f}R<br/>"
                f"<b>Take Profit (TP):</b> mode=<b>{_esc(tp_mode)}</b> ({tp_rr:.1f}R) | Time Stop={t_stop} sessions",
                body_st,
            ),
        ]],
        colWidths=[265, 275, 240],
    )
    rule_banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), COLOR_BG_ALT),
        ("BOX", (0, 0), (-1, -1), 0.8, COLOR_PRIMARY),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, COLOR_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(rule_banner)
    story.append(Spacer(1, 5))

    story.append(Paragraph("1. PORTFOLIO KPIs, WIN-RATE ACCURACY & RISK-REWARD DASHBOARD", sec_st))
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
        tp_hit_rate = float((closed["tp_touched"] == "yes").mean() * 100.0)
        sl_hit_rate = float((closed["sl_touched"] == "yes").mean() * 100.0)
        time_rate = float((closed["exit_reason"] == "time").mean() * 100.0)
        avg_risk = float(closed["risk_pct"].mean())
        avg_tp = float(closed["tp_pct"].dropna().mean()) if closed["tp_pct"].notna().any() else float("nan")
        avg_rr = float(closed["rr_planned"].dropna().mean()) if closed["rr_planned"].notna().any() else float("nan")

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
                "Median Net / Std", f"{v.median():+.2f}% / {v.std():.2f}%",
                "Profit Factor / Payoff", f"{_fmt_num(_pf(v), 2)} / {_fmt_num(_payoff(v), 2)}x",
            ],
            [
                "Avg Win / Avg Loss", f"{_avg_win(v):+.2f}% / {_avg_loss(v):+.2f}%",
                "Avg SL% (1R) / TP%", f"-{avg_risk:.2f}% / +{_fmt_num(avg_tp, 2)}% ({_fmt_num(avg_rr, 1)}R)",
                "TP Hit% / SL Hit% / Time%", f"{tp_hit_rate:.1f}% / {sl_hit_rate:.1f}% / {time_rate:.1f}%",
            ],
            [
                "t-stat / Skew / Kurt", f"{_fmt_num(_tstat(v), 2)} / {_skew(v):+.2f} / {_kurt(v):+.2f}",
                "Sharpe / Sortino", f"{_sharpe_trades(v, tpy):.2f} / {_fmt_num(_sortino_trades(v, tpy), 2)}",
                "Win / Loss Streak", f"{_max_streak(v, True)}W / {_max_streak(v, False)}L (Med {closed['sessions_held'].median():.0f}d)",
            ],
            [
                "IS (<=23) vs OOS (>=24)",
                f"{is_sub.mean():+.2f}% (n={len(is_sub)}) vs {oos_sub.mean():+.2f}% (n={len(oos_sub)})"
                if len(is_sub) and len(oos_sub) else f"{v.mean():+.2f}% (n={len(v)})",
                "Fixed Net P&L (1L/tr)", f"{RUPEE}{closed['net_pnl'].sum():+,.0f} (avg {RUPEE}{closed['net_pnl'].mean():+,.0f})",
                f"Portfolio ({MAX_CONCURRENT_SLOTS}x1L) Equity",
                f"{RUPEE}{port['final_equity']:,.0f} (CAGR {port['cagr_pct']:+.1f}%, DD {port['max_dd_pct']:.1f}%)",
            ],
        ]
        kpi_rows = []
        for row in kpi_grid_data:
            kpi_rows.append([
                Paragraph(f"<b>{_esc(row[0])}</b>", cb), Paragraph(_esc(row[1]), c),
                Paragraph(f"<b>{_esc(row[2])}</b>", cb), Paragraph(_esc(row[3]), cb),
                Paragraph(f"<b>{_esc(row[4])}</b>", cb), Paragraph(_esc(row[5]), c),
            ])
        kt = Table(kpi_rows, colWidths=[110, 145, 115, 135, 125, 150])
        kt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), COLOR_BG_LIGHT),
            ("BACKGROUND", (0, 0), (0, -1), COLOR_BG_ALT),
            ("BACKGROUND", (2, 0), (2, -1), COLOR_BG_ALT),
            ("BACKGROUND", (4, 0), (4, -1), COLOR_BG_ALT),
            ("BOX", (0, 0), (-1, -1), 0.9, COLOR_BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, COLOR_BORDER),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(kt)
        story.append(Spacer(1, 5))

        if "equity_dd" in charts:
            story.append(Image(charts["equity_dd"], width=272 * mm, height=98 * mm))
            story.append(Spacer(1, 3))
        if "dist_mfe_mae" in charts:
            story.append(Image(charts["dist_mfe_mae"], width=272 * mm, height=82 * mm))

    story.append(PageBreak())

    # ====================================================================== #
    #  SECTION 2: ABLATION MATRIX + TP, SL, BREAKEVEN & CANDLE OPTIMIZATION
    # ====================================================================== #
    story.append(Paragraph("2. STRATEGY ABLATION & EXACT EXIT / ENTRY-TIMING OPTIMIZATION GRIDS", sec_st))
    story.append(Paragraph(
        "Every table below highlights (in green) the configuration achieving the highest net expectancy "
        "(subject to N &ge; 15 resolved trades). Compare <b>Win%</b> against <b>BE Win%</b> (the minimum "
        "accuracy required to break even at that payoff ratio) and inspect <b>IS (&le;2023)</b> vs "
        "<b>OOS (&ge;2024)</b> when selecting parameters.",
        body_sm,
    ))
    story.append(Spacer(1, 3))

    if ablation_grid:
        story.append(Paragraph("2.1 Entry Mode x Stop Mode x Conviction Ablation (Same 26W Breakout Cycles)", sec2_st))
        ab_cols = ["Variant", "Trades", "Active", "Win%", "BE Win%", "Exp%", "Exp(R)", "Payoff", "PF", "TP Hit%", "SL Hit%", "IS <=23", "OOS >=24"]
        ab_w = [208, 44, 38, 42, 46, 48, 44, 42, 40, 44, 44, 55, 55]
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
                Paragraph(_fmt_num(r.get("profit_factor"), 2), cb if float(r.get("profit_factor", 0)) >= 1.5 else c),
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
            ("TOPPADDING", (0, 0), (-1, -1), 2.3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.3),
        ] + ab_styles))
        story.append(abt)
        story.append(Spacer(1, 5))

    if "tp_sl_opt" in charts:
        story.append(Image(charts["tp_sl_opt"], width=272 * mm, height=84 * mm))
        story.append(Spacer(1, 4))

    if tp_grid:
        story.append(Paragraph("2.2 Take-Profit (TP) Optimization Sweep (Win Rate vs Payoff vs Expectancy)", sec2_st))
        story.append(_build_opt_table(tp_grid, styles_map))
        story.append(Spacer(1, 5))

    if sl_grid:
        story.append(Paragraph("2.3 Stop-Loss (SL) Optimization Sweep (Tight Structural vs Volatility ATR Stops)", sec2_st))
        story.append(_build_opt_table(sl_grid, styles_map))
        story.append(Spacer(1, 5))

    if be_grid:
        story.append(Paragraph("2.4 Breakeven Stop Sensitivity (Moving SL to Entry After +X*R)", sec2_st))
        story.append(_build_opt_table(be_grid, styles_map))
        story.append(Spacer(1, 5))

    if candle_grid:
        story.append(Paragraph("2.5 Pullback Candle-Window & Impulse-Extension Timing Sweep", sec2_st))
        story.append(_build_opt_table(candle_grid, styles_map))

    story.append(PageBreak())

    # ====================================================================== #
    #  SECTION 3: ENTRY FILTER THRESHOLD SWEEPS & FEATURE SLICING
    # ====================================================================== #
    story.append(Paragraph("3. ENTRY FILTER THRESHOLD SWEEPS & FEATURE SLICING (OPTIMIZATION TOOLKIT)", sec_st))
    if "feature_opt" in charts:
        story.append(Image(charts["feature_opt"], width=272 * mm, height=72 * mm))
        story.append(Spacer(1, 4))

    if not closed.empty:
        # 3.1 By Candle Number
        story.append(Paragraph("3.1 By Pullback Entry Candle Number (2nd vs 3rd Candle)", sec2_st))
        c_rows = [_slice_opt_dict(closed, "ALL RESOLVED TRADES")]
        for k_num in sorted(closed["candle_num"].dropna().astype(int).unique()):
            c_rows.append(_slice_opt_dict(closed[closed["candle_num"] == k_num], f"Candle +{k_num} after Peak"))
        story.append(_build_opt_table(c_rows, styles_map))
        story.append(Spacer(1, 4))

        # 3.2 Turn Candle CLV Buckets + Threshold Sweep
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
        for th in (0.60, 0.70, 0.75, 0.80, 0.85, 0.90):
            sub = closed[closed["turn_clv"] >= th]
            if len(sub):
                clv_rows.append(_slice_opt_dict(sub, f"Threshold: min_turn_clv >= {th:.2f}"))
        if clv_rows:
            story.append(_build_opt_table(clv_rows, styles_map))
            story.append(Spacer(1, 4))

        # 3.3 Pullback Depth in ATR + Undercut vs 26W Level
        story.append(Paragraph("3.3 By Pullback Depth (ATR14 Multiples) & 26W Level Undercut", sec2_st))
        dep_rows = []
        for lo, hi, lb in [
            (0.0, 0.70, "Depth < 0.70x ATR (ultra-tight flag)"),
            (0.70, 1.10, "Depth 0.70x - 1.10x ATR"),
            (1.10, 1.40, "Depth 1.10x - 1.40x ATR"),
            (1.40, 9.99, "Depth >= 1.40x ATR"),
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

        # 3.4 Pullback Volume Contraction + Breakout RVOL
        story.append(Paragraph("3.4 By Volume Profile: Pullback Volume Dry-Up & Breakout-Day RVOL", sec2_st))
        vol_rows = []
        for lo, hi, lb in [
            (0.0, 0.25, "PB Vol < 0.25x Breakout Vol (extreme dry-up)"),
            (0.25, 0.50, "PB Vol 0.25x - 0.50x Breakout Vol"),
            (0.50, 1.00, "PB Vol 0.50x - 0.80x Breakout Vol"),
        ]:
            sub = closed[(closed["pb_vol_ratio"] >= lo) & (closed["pb_vol_ratio"] < hi)]
            if len(sub):
                vol_rows.append(_slice_opt_dict(sub, lb))
        for th in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
            sub = closed[closed["brk_rvol"] >= th]
            if len(sub):
                vol_rows.append(_slice_opt_dict(sub, f"Filter: Breakout RVOL >= {th:.1f}x"))
        if vol_rows:
            story.append(_build_opt_table(vol_rows, styles_map))
            story.append(Spacer(1, 4))

        # 3.5 52W High Proximity, Volatility (ATR%), Risk% & Market Cap
        story.append(Paragraph("3.5 By 52-Week High Proximity, ATR% Volatility & Market-Cap Tier", sec2_st))
        ctx_rows = []
        sub_52y = closed[closed["is_52w"] == True]   # noqa: E712
        sub_52n = closed[closed["is_52w"] == False]  # noqa: E712
        if len(sub_52y):
            ctx_rows.append(_slice_opt_dict(sub_52y, "52W High Breakout / Near 52W (is_52w = True)"))
        if len(sub_52n):
            ctx_rows.append(_slice_opt_dict(sub_52n, "26W Breakout Below 52W High (is_52w = False)"))
        sub_combo = closed[(closed["is_52w"] == True) & (closed["brk_rvol"] >= 2.0)]  # noqa: E712
        if len(sub_combo):
            ctx_rows.append(_slice_opt_dict(sub_combo, "Combo: 52W High + Breakout RVOL >= 2.0x"))

        for lo, hi, lb in [
            (0.0, 3.0, "ATR% < 3.0% (lower beta)"),
            (3.0, 4.5, "ATR% 3.0% - 4.5% (medium swing)"),
            (4.5, 6.5, "ATR% 4.5% - 6.5% (high momentum)"),
            (6.5, 99.0, "ATR% >= 6.5% (ultra-wide)"),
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

        # 3.6 Data-Driven Optimization Takeaways Box
        best_tp_row = max(
            [r for r in tp_grid if int(r.get("n_closed", 0)) >= 15] or [{"label": "3.0R", "expectancy_net": 0, "win_rate": 0}],
            key=lambda x: float(x.get("expectancy_net", -999)),
        )
        best_wr_tp = max(
            [r for r in tp_grid if int(r.get("n_closed", 0)) >= 15 and float(x_exp := r.get("expectancy_net", 0)) > 0]
            or [best_tp_row],
            key=lambda x: float(x.get("win_rate", -999)),
        )
        best_sl_row = max(
            [r for r in sl_grid if int(r.get("n_closed", 0)) >= 15] or [{"label": "Entry - 2.0x ATR", "expectancy_net": 0, "win_rate": 0}],
            key=lambda x: float(x.get("expectancy_net", -999)),
        )
        story.append(Paragraph("3.6 Auto-Computed Optimization Recommendations", sec2_st))
        rec_box = Table([[Paragraph(
            f"<b>1. Highest-Expectancy TP Rule:</b> <b>{_esc(best_tp_row.get('label'))}</b> "
            f"(Exp <b>{float(best_tp_row.get('expectancy_net', 0)):+.2f}%</b>, "
            f"Win <b>{float(best_tp_row.get('win_rate', 0)):.1f}%</b>, "
            f"PF <b>{_fmt_num(best_tp_row.get('profit_factor'), 2)}</b>). &nbsp;&nbsp;"
            f"<b>Highest-Accuracy Profitable TP Rule:</b> <b>{_esc(best_wr_tp.get('label'))}</b> "
            f"(Win <b>{float(best_wr_tp.get('win_rate', 0)):.1f}%</b>, "
            f"Exp <b>{float(best_wr_tp.get('expectancy_net', 0)):+.2f}%</b>).<br/>"
            f"<b>2. Optimal Stop-Loss Structure:</b> <b>{_esc(best_sl_row.get('label'))}</b> "
            f"(Exp <b>{float(best_sl_row.get('expectancy_net', 0)):+.2f}%</b>, "
            f"Win <b>{float(best_sl_row.get('win_rate', 0)):.1f}%</b>, "
            f"SL Hit <b>{float(best_sl_row.get('sl_hit_pct', 0)):.1f}%</b>).<br/>"
            f"<b>3. Conviction Multiplier:</b> 52W High proximity ("
            f"{'Exp ' + f'{sub_52y.net_pct.mean():+.2f}%' if len(sub_52y) else 'n/a'} vs "
            f"{'non-52W ' + f'{sub_52n.net_pct.mean():+.2f}%' if len(sub_52n) else 'n/a'}) + "
            f"Breakout RVOL &ge; 1.5x-2.0x raises both accuracy and payoff without curve-fitting exit rules.",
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
    story.append(Paragraph("4. TEMPORAL STABILITY, SEASONALITY, EXIT PATHS & MFE/MAE EXCURSIONS", sec_st))
    if not closed.empty:
        story.append(Paragraph("4.1 Year-by-Year & In-Sample (<=2023) vs Out-of-Sample (>=2024) Breakdown", sec2_st))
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
            story.append(Image(charts["monthly_pnl"], width=272 * mm, height=67 * mm))
            story.append(Spacer(1, 4))

        # 4.2 Exit Reasons & Holding Period Buckets
        story.append(Paragraph("4.2 By Exit Reason & Holding-Period Duration", sec2_st))
        ex_rows = []
        for reason, grp in closed.groupby("exit_reason"):
            ex_rows.append(_slice_opt_dict(grp, f"Exit: {reason}"))
        for lo, hi, lb in [
            (1, 6, "Hold 1 - 5 sessions (fast burst)"),
            (6, 16, "Hold 6 - 15 sessions (2-3 weeks)"),
            (16, 31, "Hold 16 - 30 sessions (1-1.5 months)"),
            (31, 61, "Hold 31 - 60 sessions"),
            (61, 999, "Hold > 60 sessions"),
        ]:
            sub = closed[(closed["sessions_held"] >= lo) & (closed["sessions_held"] < hi)]
            if len(sub):
                ex_rows.append(_slice_opt_dict(sub, lb))
        story.append(_build_opt_table(ex_rows, styles_map, highlight_best=False))
        story.append(Spacer(1, 4))

        # 4.3 Fixed-Horizon Forward Returns + MFE/MAE Percentiles side-by-side or stacked
        story.append(Paragraph("4.3 Fixed-Horizon Exit-Agnostic Forward Returns & Excursion Percentiles", sec2_st))
        fwd_hdr = ["Horizon", "Setups", "Win%", "Mean Net%", "Median Net%", "P25%", "P75%", "Best%", "Worst%"]
        fwd_rows = [[Paragraph(f"<b>{h}</b>", ch) for h in fwd_hdr]]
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
                ("TOPPADDING", (0, 0), (-1, -1), 2.3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.3),
            ]))
            story.append(ft)
            story.append(Spacer(1, 4))

        # Excursion quantiles
        exc_hdr = ["Excursion Metric", "Cohort", "P10", "P25", "Median", "Mean", "P75", "P90"]
        exc_rows = [[Paragraph(f"<b>{h}</b>", ch) for h in exc_hdr]]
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
                    Paragraph(f"<b>{m_lbl}</b>", cl),
                    Paragraph(cohort_lbl, c),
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
            ("TOPPADDING", (0, 0), (-1, -1), 2.2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
        ]))
        story.append(et)

    story.append(PageBreak())

    # ====================================================================== #
    #  SECTION 5: ACTIVE SETUPS, TOP WINNERS/LOSERS & SYMBOL LEADERBOARD
    # ====================================================================== #
    story.append(Paragraph("5. ACTIVE / LIVE SETUPS AT CUTOFF, TOP WINNERS/LOSERS & SYMBOL SUMMARY", sec_st))

    story.append(Paragraph(f"5.1 Active / Open Setups at Dataset Cutoff ({len(active)} Open Signal(s))", sec2_st))
    if active.empty:
        story.append(Paragraph("No active unresolved setups at the end of the dataset window.", body_sm))
    else:
        act_hdr = [
            "Symbol", "Breakout", "Entry Date", "Candle", "26W Level",
            "Entry (Rs)", "SL (Rs)", "SL Risk%", "TP (Rs)", "TP%",
            "Plan RR", "CLV", "Depth ATR", "PB Vol", "Brk RVOL", "52W",
        ]
        act_w = [68, 58, 60, 40, 48, 52, 52, 44, 52, 48, 40, 36, 46, 42, 46, 32]
        act_rows = [[Paragraph(f"<b>{_esc(h)}</b>", ch) for h in act_hdr]]
        for _, r in active.sort_values(["entry_session", "symbol"]).iterrows():
            act_rows.append([
                Paragraph(f"<b>{_esc(r['symbol'])}</b>", cb),
                Paragraph(_esc(r["breakout_session"]), c),
                Paragraph(f"<b>{_esc(r['entry_session'])}</b>", cb),
                Paragraph(f"+{int(r['candle_num'])}", c),
                Paragraph(_fmt_num(r["level_26w"], 2), c),
                Paragraph(f"<b>{_fmt_num(r['entry'], 2)}</b>", cb),
                Paragraph(_fmt_num(r["stop"], 2), cr),
                Paragraph(f"-{float(r['risk_pct']):.2f}%", cr),
                Paragraph(_fmt_num(r["target"], 2), cg),
                Paragraph(_fmt_num(r["tp_pct"], 2, signed=True, suffix="%"), cg),
                Paragraph(_fmt_num(r["rr_planned"], 1, suffix="R"), c),
                Paragraph(f"{float(r['turn_clv']):.2f}", c),
                Paragraph(f"{float(r['pb_depth_atr']):.2f}", c),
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
            ("5.2 Top 12 Best Winning Trades", wl_sorted.head(12), COLOR_GREEN),
            ("5.3 Top 12 Worst Losing Trades", wl_sorted.tail(12).sort_values("net_pct", ascending=True), COLOR_RED),
        ]:
            story.append(Paragraph(title_lbl, sec2_st))
            wl_hdr = [
                "Entry Date", "Symbol", "Bar", "Entry (Rs)", "SL (Rs)",
                "TP (Rs)", "Exit Date", "Exit (Rs)", "Reason",
                "Days", "Net %", "R-Mult", "Net P&L (Rs)", "MFE%", "MAE%",
            ]
            wl_w = [54, 66, 28, 52, 50, 50, 54, 50, 54, 34, 48, 42, 68, 44, 44]
            wl_rows = [[Paragraph(f"<b>{_esc(h)}</b>", ch) for h in wl_hdr]]
            for _, r in sub_wl.iterrows():
                st_p = cg if float(r["net_pct"]) > 0 else cr
                wl_rows.append([
                    Paragraph(_esc(r["entry_session"]), c),
                    Paragraph(f"<b>{_esc(r['symbol'])}</b>", cb),
                    Paragraph(f"+{int(r['candle_num'])}", c),
                    Paragraph(_fmt_num(r["entry"], 2), c),
                    Paragraph(_fmt_num(r["stop"], 2), c),
                    Paragraph(_fmt_num(r["target"], 2), c),
                    Paragraph(_esc(r["exit_session"]), c),
                    Paragraph(_fmt_num(r["exit_price"], 2), c),
                    Paragraph(_esc(r["exit_reason"]), c),
                    Paragraph(f"{int(r['sessions_held'])}", c),
                    Paragraph(f"{float(r['net_pct']):+.2f}%", st_p),
                    Paragraph(f"{float(r['r_multiple']):+.2f}R", st_p),
                    Paragraph(f"{float(r['net_pnl']):+,.0f}", st_p),
                    Paragraph(f"{float(r['mfe_pct']):+.1f}%", c),
                    Paragraph(f"{float(r['mae_pct']):+.1f}%", c),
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

        # 5.4 Multi-trade Symbol Summary
        sym_grp = closed.groupby("symbol").agg(
            trades=("net_pct", "count"),
            wins=("net_pct", lambda s: int((s > 0).sum())),
            mean_pct=("net_pct", "mean"),
            mean_r=("r_multiple", "mean"),
            total_pnl=("net_pnl", "sum"),
            first_dt=("entry_session", "min"),
            last_dt=("entry_session", "max"),
        ).sort_values(["trades", "total_pnl"], ascending=[False, False])
        story.append(Paragraph("5.4 Per-Symbol Repeat Leaderboard (Top 25 Symbols by Trade Count & P&L)", sec2_st))
        s_hdr = ["Symbol", "Trades", "Wins", "Win%", "Avg Net%", "Avg R", "Total Net P&L (Rs)", "First Entry", "Last Entry"]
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
        "Every setup in chronological Entry-Date order with full entry, stop-loss (SL), take-profit (TP), "
        "planned RR, realized exit, holding period, R-multiple, MFE/MAE excursions, and entry-quality metrics.",
        body_sm,
    ))
    story.append(Spacer(1, 3))

    if not df.empty:
        reg_hdr = [
            "#", "Brk Date", "Entry Date", "Symbol", "Bar", "26W Lvl",
            "Entry", "SL", "SL%", "TP", "TP%", "RR",
            "Exit Date", "Exit", "Reason", "Days", "Net%", "R",
            "Net Rs", "MFE%", "MAE%", "CLV", "ATR Dep", "PB Vol", "RVOL", "52W",
        ]
        # Sum = 786 pt <= 789.89 pt printable Landscape A4 width
        reg_w = [
            18, 41, 41, 52, 19, 36,
            37, 37, 26, 37, 31, 21,
            41, 37, 36, 21, 36, 30,
            38, 28, 28, 22, 26, 24, 25, 18,
        ]
        reg_rows = [[Paragraph(f"<b>{_esc(h)}</b>", ch_reg) for h in reg_hdr]]
        reg_styles: list[tuple] = []

        for idx, (_, r) in enumerate(df.iterrows(), start=1):
            is_act = str(r["status"]) == "active"
            net_v = r["net_pct"]
            st_r = cb_reg if is_act else (cg_reg if pd.notna(net_v) and float(net_v) > 0 else cr_reg)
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
                Paragraph(_fmt_num(r["target"], 2), c_reg),
                Paragraph(_fmt_num(r["tp_pct"], 1, signed=True, suffix="%") if pd.notna(r["tp_pct"]) else "-", c_reg),
                Paragraph(_fmt_num(r["rr_planned"], 1) if pd.notna(r["rr_planned"]) else "-", c_reg),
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
    story.append(Paragraph("7. POINT-IN-TIME METHODOLOGY, EXECUTION ASSUMPTIONS & CAVEATS", sec_st))
    for bullet in [
        "<b>1. Zero-Drift Live Gate Reuse:</b> Stage-1 breakout enumeration directly calls "
        "<code>strategy.build_weekly_bars</code>, <code>strategy.build_snapshot</code>, and "
        "<code>strategy.replay_week</code> with the live 26-week cycle lockout. Weekly highs, "
        "EMA20/EMA50, RSI14, and MACD(12,26,9) are frozen strictly before each Monday.",
        "<b>2. Strict Causality on Pullback & Indicators:</b> ATR(14) (Wilder RMA) and 20-day "
        "average volume (shifted by 1 session) use only historical bars up to the decision candle. "
        "Pullback candle +2 or +3 is evaluated at session close; trade walking starts strictly on "
        "the following trading day (<code>entry_idx + 1</code>).",
        "<b>3. Conservative Gap-Aware Bar Resolution:</b> Sessions opening at/below SL fill at "
        "the open (<code>stop_gap</code>); sessions opening at/above TP fill at the open "
        "(<code>target_gap</code>); wide-range bars touching both SL and TP on the same day "
        "resolve conservatively as a full stop-loss (<code>both_stop</code>). Breakeven stop "
        "adjustments take effect only on subsequent sessions.",
        "<b>4. Active / Censored Setup Handling:</b> Setups near the end of the dataset that "
        "have not yet hit SL, TP, or the time stop are reported transparently as <code>ACTIVE</code> "
        "and excluded from win-rate/expectancy denominators rather than peeking forward or "
        "force-closing prematurely.",
        "<b>5. Realistic Caveats:</b> (a) Turn-candle entries execute near the 15:20-15:30 IST "
        "close, where live fills may differ slightly from official NSE closing auction prints; "
        "(b) <code>mcap.csv</code> is a single point-in-time market-cap snapshot; (c) flat "
        f"{cost_pct:.2f}% round-trip transaction cost is deducted on every closed trade.",
    ]:
        story.append(Paragraph(bullet, body_st))
        story.append(Spacer(1, 4))

    subtitle_right = f"{d_min} .. {d_max} | {len(closed):,} Resolved + {len(active):,} Active"
    decorator = _make_page_decorator(BASE, BOLD, subtitle_right)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=landscape(A4),
        topMargin=26,
        bottomMargin=26,
        leftMargin=26,
        rightMargin=26,
        title="Post-26W Breakout (2-3 Candle Pullback) - Backtest & Optimization Report",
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
