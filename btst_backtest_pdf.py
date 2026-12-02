#!/usr/bin/env python3
"""
BTST BACKTEST - COMPREHENSIVE PDF REPORT GENERATOR.

Reads the trades CSV produced by btst_backtest.py (--csv ... --all-candidates)
and renders an institutional-grade PDF with every detail of the backtest:

  1. Cover + strategy deep-dive (what the BTST scan is, its tiers, thresholds,
     entry/exit rules, costs, and the known biases)
  2. Portfolio KPIs (trades, win rate, PF, t-stat, fat-tail probabilities,
     compounded CAGR, max drawdown)
  3. Breakdowns: by arm, by tier, by year, by PRE score, by circuit status,
     and the market-cap floor's cost
  4. FULL TRADE REGISTER - one row per trade with entry date, entry price,
     SL, exit, exit date, exit reason, bars held, qty, invested, gross/net
     P&L, net %, MFE, MAE, SL touched, circuit data, conviction, and every
     other field the engine records
  5. Per-symbol summary, top winners/losers, monthly P&L
  6. Equity curve + drawdown chart, P&L distribution chart
  7. Methodology & caveats

    python btst_backtest_pdf.py btst_backtest_trades.csv btst_backtest_report.pdf
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from reportlab.lib.pagesizes import A4, letter
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
    HRFlowable, Image
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# ---- palette (matches pdf_report.py) ------------------------------------ #
COLOR_NAVY = colors.HexColor("#0f172a")
COLOR_PRIMARY = colors.HexColor("#1e3a8a")
COLOR_ACCENT = colors.HexColor("#0284c7")
COLOR_GREEN = colors.HexColor("#15803d")
COLOR_RED = colors.HexColor("#b91c1c")
COLOR_BG_LIGHT = colors.HexColor("#f8fafc")
COLOR_BG_ALT = colors.HexColor("#f1f5f9")
COLOR_BORDER = colors.HexColor("#cbd5e1")
COLOR_AMBER = colors.HexColor("#b45309")

COST_ROUND_TRIP = 0.22
DEFAULT_CAPITAL = 100000.0
MAX_DAILY_TRADES = 3


# ---------------------------------------------------------------- fonts -- #
def _register_fonts() -> tuple[str, str]:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfbase.pdfmetrics import registerFontFamily
    candidates = [
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ]
    try:
        import matplotlib
        mpl = os.path.join(os.path.dirname(matplotlib.__file__),
                           "mpl-data", "fonts", "ttf")
        candidates.append((os.path.join(mpl, "DejaVuSans.ttf"),
                           os.path.join(mpl, "DejaVuSans-Bold.ttf")))
    except Exception:
        pass
    for reg, bold in candidates:
        if os.path.exists(reg) and os.path.exists(bold):
            try:
                pdfmetrics.registerFont(TTFont("ReportSans", reg))
                pdfmetrics.registerFont(TTFont("ReportSans-Bold", bold))
                registerFontFamily("ReportSans", normal="ReportSans",
                                   bold="ReportSans-Bold",
                                   italic="ReportSans",
                                   boldItalic="ReportSans-Bold")
                return "ReportSans", "ReportSans-Bold"
            except Exception:
                continue
    return "Helvetica", "Helvetica-Bold"


def _plain(text) -> str:
    import re
    out = re.sub(r"[^\x00-\x7F]", "", str(text))
    return re.sub(r"\s{2,}", " ", out).strip()


# ------------------------------------------------------------- stats ---- #
def _pf(v: pd.Series) -> float:
    g = v[v > 0].sum()
    l = -v[v < 0].sum()
    return float(g / l) if l > 0 else float("inf")


def _tstat(v: pd.Series) -> float:
    if len(v) < 3:
        return float("nan")
    s = v.std(ddof=1)
    if s == 0:
        return float("nan")
    return float(v.mean() / (s / np.sqrt(len(v))))


def _stats_row(x: pd.DataFrame, label: str) -> list:
    if x.empty:
        return [label, "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"]
    v = x.net_pct
    pnl = x.net_pnl if "net_pnl" in x.columns else v * DEFAULT_CAPITAL / 100.0
    return [
        label,
        f"{len(v):,}",
        f"{(v > 0).mean() * 100:.1f}%",
        f"{v.mean():+.2f}%",
        f"{v.median():+.2f}%",
        f"{_pf(v):.2f}",
        f"{_tstat(v):.1f}",
        f"{(v >= 5).mean() * 100:.1f}%",
        f"{(v >= 10).mean() * 100:.1f}%",
        f"{pnl.sum():+,.0f}",
        f"{pnl.mean():+,.0f}",
    ]


STATS_HDR = ["Slice", "Trades", "Win%", "Mean%", "Med%", "PF", "t",
             "P(+5%)", "P(+10%)", "Net Rs", "Avg Rs"]


# ---------------- optimization / accuracy metrics -------------------- #
def _avg_win(v: pd.Series) -> float:
    w = v[v > 0]
    return float(w.mean()) if len(w) else 0.0


def _avg_loss(v: pd.Series) -> float:
    l = v[v < 0]
    return float(l.mean()) if len(l) else 0.0


def _payoff_ratio(v: pd.Series) -> float:
    """Average win / |average loss| - the payoff multiple on a winner."""
    aw = _avg_win(v)
    al = abs(_avg_loss(v))
    return float(aw / al) if al > 0 else float("inf")


def _expectancy(v: pd.Series) -> float:
    """Expected return per trade in %: P(win)*avg_win + P(loss)*avg_loss."""
    if len(v) == 0:
        return 0.0
    pw = (v > 0).mean()
    pl = (v < 0).mean()
    return float(pw * _avg_win(v) + pl * _avg_loss(v))


def _be_winrate(v: pd.Series) -> float:
    """Break-even win rate needed to be profitable, given the payoff ratio."""
    pr = _payoff_ratio(v)
    if pr == float("inf") or pr <= 0:
        return 100.0
    # p*pr + (1-p)*(-1) = 0  =>  p = 1/(1+pr)
    return float(1.0 / (1.0 + pr) * 100.0)


def _skew(v: pd.Series) -> float:
    if len(v) < 3 or v.std() == 0:
        return 0.0
    return float(v.skew())


def _kurt(v: pd.Series) -> float:
    """Excess kurtosis - >0 means fat tails (good for a fat-tail strategy)."""
    if len(v) < 4 or v.std() == 0:
        return 0.0
    return float(v.kurt())


def _sharpe(v: pd.Series, rf: float = 0.0) -> float:
    """Daily Sharpe of the per-trade series (rf in %, annualized x sqrt(252))."""
    if len(v) < 2 or v.std() == 0:
        return 0.0
    excess = v - rf
    return float(excess.mean() / v.std() * np.sqrt(252))


def _sortino(v: pd.Series, rf: float = 0.0) -> float:
    """Sortino - penalises only downside deviation."""
    if len(v) < 2:
        return 0.0
    down = v[v < rf]
    if len(down) == 0:
        return 0.0
    dd = down.std()
    if dd == 0:
        return 0.0
    return float((v.mean() - rf) / dd * np.sqrt(252))


def _max_streak(v: pd.Series, win: bool = True) -> int:
    """Longest consecutive win (win=True) or loss streak."""
    best = cur = 0
    for x in v:
        hit = (x > 0) if win else (x < 0)
        cur = cur + 1 if hit else 0
        best = max(best, cur)
    return best


def _op_row(x: pd.DataFrame, label: str) -> list:
    """A full optimization row: trades, win%, expectancy, payoff, PF, skew,
    kurt, avg win, avg loss, break-even win%, P(+5), P(+10), P(SL hit)."""
    if x.empty:
        return [label] + ["-"] * 13
    v = x.net_pct
    pnl = x.net_pnl if "net_pnl" in x.columns else v * DEFAULT_CAPITAL / 100.0
    sl_hit = (x.sl_touched == "yes").mean() * 100 if "sl_touched" in x.columns else float("nan")
    return [
        label,
        f"{len(v):,}",
        f"{(v > 0).mean() * 100:.1f}%",
        f"{_expectancy(v):+.3f}%",
        f"{_payoff_ratio(v):.2f}",
        f"{_pf(v):.2f}",
        f"{_skew(v):+.2f}",
        f"{_kurt(v):+.2f}",
        f"{_avg_win(v):+.2f}%",
        f"{_avg_loss(v):+.2f}%",
        f"{_be_winrate(v):.1f}%",
        f"{(v >= 5).mean() * 100:.1f}%",
        f"{(v >= 10).mean() * 100:.1f}%",
        f"{sl_hit:.1f}%",
    ]


OP_HDR = ["Slice", "Trades", "Win%", "Exp%", "Payoff", "PF", "Skew",
          "Kurt", "AvgWin", "AvgLoss", "BE Win%", "P(+5%)", "P(+10%)", "SL Hit%"]


def _op_table(x: pd.DataFrame, title: str, cell_head, cell, cell_l) -> Table:
    """Build an optimization metrics table for one slice."""
    rows = [[Paragraph(f"<b>{h}</b>", cell_head) for h in OP_HDR]]
    rows.append(_op_row(x, title))
    t = Table(rows, colWidths=[90, 45, 45, 50, 45, 40, 42, 42, 50, 52, 50, 45, 48, 48])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), COLOR_NAVY),
        ('BOX', (0, 0), (-1, -1), 1, COLOR_BORDER),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, COLOR_BORDER),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, COLOR_BG_LIGHT]),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
    ]))
    return t


def _op_table_multi(slices: list[tuple[str, pd.DataFrame]], cell_head, cell, cell_l) -> Table:
    """Build a multi-slice optimization comparison table."""
    rows = [[Paragraph(f"<b>{h}</b>", cell_head) for h in OP_HDR]]
    for label, x in slices:
        rows.append([Paragraph(str(c), cell if i else cell_l)
                     for i, c in enumerate(_op_row(x, label))])
    t = Table(rows, colWidths=[90, 45, 45, 50, 45, 40, 42, 42, 50, 52, 50, 45, 48, 48])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), COLOR_NAVY),
        ('BOX', (0, 0), (-1, -1), 1, COLOR_BORDER),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, COLOR_BORDER),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, COLOR_BG_LIGHT]),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
    ]))
    return t


def _compounding(df: pd.DataFrame, initial_capital: float = DEFAULT_CAPITAL,
                 max_per_day: int = MAX_DAILY_TRADES) -> dict:
    """Top-N-per-day compounding portfolio (mirrors the engine's book)."""
    if df.empty:
        return {"initial": initial_capital * max_per_day,
                "equity": initial_capital * max_per_day, "net_pnl": 0.0,
                "total_return_pct": 0.0, "cagr_pct": 0.0, "max_dd_pct": 0.0,
                "active_days": 0, "curve": []}
    import btst_backtest as bb
    r = df.copy()
    r["_k"] = bb._calc_priority(r)
    book = r.sort_values(["date", "_k"], ascending=[True, False]) \
             .groupby("date").head(max_per_day)
    total_initial = initial_capital * max_per_day
    equity = total_initial
    curve = [equity]
    for d in sorted(book.date.unique()):
        sub = book[book.date == d]
        cap_pos = equity / max_per_day
        day_pnl = sum(cap_pos * (float(row.net_pct) / 100.0)
                      for _, row in sub.iterrows())
        equity += day_pnl
        curve.append(equity)
    tot_ret = (equity - total_initial) / total_initial * 100.0
    d0 = pd.to_datetime(book.date.min())
    d1 = pd.to_datetime(book.date.max())
    years = max((d1 - d0).days / 365.25, 0.05)
    cagr = (((equity / total_initial) ** (1.0 / years)) - 1.0) * 100.0 if equity > 0 else -100.0
    arr = np.array(curve)
    peaks = np.maximum.accumulate(arr)
    dd = (arr - peaks) / peaks * 100.0
    return {"initial": total_initial, "equity": equity,
            "net_pnl": equity - total_initial, "total_return_pct": tot_ret,
            "cagr_pct": cagr, "max_dd_pct": float(dd.min()),
            "active_days": len(book.date.unique()), "curve": curve,
            "book": book}


# ---------------------------------------------------------------- charts #
def _make_charts(df: pd.DataFrame, out_prefix: str) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = {}
    comp = _compounding(df)
    curve = comp["curve"]

    # 1. equity curve + drawdown
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.2, 4.6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    n = len(curve)
    x = np.arange(n)
    ax1.plot(x, curve, color="#1e3a8a", lw=1.6)
    ax1.set_title("Compounded Equity Curve (3 slots x Rs 1,00,000, top-3/day)",
                  fontsize=9, color="#0f172a")
    ax1.set_ylabel("Equity (Rs)", fontsize=8)
    ax1.grid(alpha=0.3)
    dd = np.array(curve)
    peaks = np.maximum.accumulate(dd)
    ax2.fill_between(x, (dd - peaks) / peaks * 100.0, 0, color="#b91c1c", alpha=0.5)
    ax2.set_ylabel("Drawdown %", fontsize=8)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    p = f"{out_prefix}_equity.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    paths["equity"] = p

    # 2. P&L distribution
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    v = df.net_pct
    ax.hist(v, bins=60, color="#0284c7", alpha=0.75, edgecolor="white")
    ax.axvline(0, color="#b91c1c", lw=1)
    ax.axvline(v.mean(), color="#15803d", lw=1.2, ls="--")
    ax.set_title(f"Net Return Distribution (mean {v.mean():+.2f}%)", fontsize=9)
    ax.set_xlabel("Net % per trade", fontsize=8)
    ax.set_ylabel("Trades", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = f"{out_prefix}_dist.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    paths["dist"] = p

    # 3. monthly P&L
    if "net_pnl" in df.columns and len(df):
        m = df.copy()
        m["ym"] = pd.to_datetime(m.date).dt.to_period("M").astype(str)
        mp = m.groupby("ym").net_pnl.sum()
        fig, ax = plt.subplots(figsize=(9.2, 3.2))
        colors_ = ["#15803d" if x >= 0 else "#b91c1c" for x in mp.values]
        ax.bar(range(len(mp)), mp.values, color=colors_)
        ax.axhline(0, color="#0f172a", lw=0.8)
        ax.set_title("Monthly Net P&L (Rs, fixed Rs 1,00,000/trade sizing)", fontsize=9)
        ax.set_xlabel("Month", fontsize=8)
        ax.set_ylabel("Net Rs", fontsize=8)
        ax.tick_params(axis="x", rotation=60, labelsize=7)
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        p = f"{out_prefix}_monthly.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths["monthly"] = p

    # 4. win rate & expectancy by arm (optimization view)
    arms_order = ["fresh_A", "fresh_B", "aged_B", "ant_below", "ant_above"]
    arms_present = [a for a in arms_order if (df.arm == a).any()]
    if arms_present:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4))
        win = [float((df[df.arm == a].net_pct > 0).mean() * 100)
               for a in arms_present]
        exp = []
        for a in arms_present:
            sub = df[df.arm == a].net_pct
            exp.append(float(_expectancy(sub)))
        x = np.arange(len(arms_present))
        b1 = ax1.bar(x - 0.2, win, 0.4, color="#1e3a8a", label="Win %")
        ax1.set_title("Win Rate by Arm", fontsize=9)
        ax1.set_ylabel("%", fontsize=8)
        ax1.set_xticks(x)
        ax1.set_xticklabels(arms_present, fontsize=7, rotation=20)
        ax1.legend(fontsize=7)
        ax1.grid(alpha=0.3, axis="y")
        b2 = ax2.bar(x, exp, 0.5,
                     color=["#15803d" if e >= 0 else "#b91c1c" for e in exp])
        ax2.axhline(0, color="#0f172a", lw=0.8)
        ax2.set_title("Expectancy % by Arm", fontsize=9)
        ax2.set_ylabel("Expectancy %", fontsize=8)
        ax2.set_xticks(x)
        ax2.set_xticklabels(arms_present, fontsize=7, rotation=20)
        ax2.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        p = f"{out_prefix}_arm_opt.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths["arm_opt"] = p

    # 5. cumulative P&L curve (running sum of net_pnl by date)
    if "net_pnl" in df.columns and len(df):
        d = df.copy()
        d["_dt"] = pd.to_datetime(d.date)
        d = d.sort_values("_dt")
        cum = d.net_pnl.cumsum()
        fig, ax = plt.subplots(figsize=(9.2, 3.0))
        ax.plot(range(len(cum)), cum.values, color="#1e3a8a", lw=1.4)
        ax.axhline(0, color="#b91c1c", lw=0.8)
        ax.fill_between(range(len(cum)), cum.values, 0,
                        where=cum.values >= 0, color="#15803d", alpha=0.3,
                        interpolate=True)
        ax.fill_between(range(len(cum)), cum.values, 0,
                        where=cum.values < 0, color="#b91c1c", alpha=0.3,
                        interpolate=True)
        ax.set_title(f"Cumulative Net P&L (Rs, fixed sizing) - final {cum.iloc[-1]:+,.0f}",
                     fontsize=9)
        ax.set_ylabel("Cumulative Rs", fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p = f"{out_prefix}_cumulative.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths["cumulative"] = p
    return paths


# ---------------------------------------------------------------- PDF ---- #
def build_pdf(trades_csv: str, output_pdf: str, capital: float = DEFAULT_CAPITAL) -> str:
    df = pd.read_csv(trades_csv)
    if df.empty:
        raise SystemExit(f"no trades in {trades_csv}")

    # The CSV from --all-candidates carries every candidate; the headline
    # book is the mcap-floored set (live parity), exactly as the engine's
    # own report() slices it.
    floor = 1000.0
    if "mcap_ok" in df.columns:
        traded = df[df.mcap_ok == "yes"].copy()
        excluded = df[df.mcap_ok == "no"].copy()
    else:
        traded, excluded = df.copy(), df.iloc[0:0]
    if traded.empty:
        traded = df.copy()
        excluded = df.iloc[0:0]

    traded = traded.sort_values("date").reset_index(drop=True)
    comp = _compounding(traded, initial_capital=capital)
    charts = _make_charts(traded, output_pdf.replace(".pdf", ""))

    BASE, BOLD = _register_fonts()
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("T", parent=styles["Heading1"], fontName=BOLD,
                                 fontSize=16, leading=20, textColor=COLOR_NAVY)
    sub_style = ParagraphStyle("S", parent=styles["Normal"], fontName=BASE,
                               fontSize=8, leading=10, textColor=colors.HexColor("#475569"))
    sec = ParagraphStyle("SEC", parent=styles["Heading2"], fontName=BOLD,
                         fontSize=11, leading=14, textColor=COLOR_NAVY,
                         spaceBefore=10, spaceAfter=4)
    sec2 = ParagraphStyle("SEC2", parent=styles["Heading3"], fontName=BOLD,
                          fontSize=9.5, leading=12, textColor=COLOR_PRIMARY,
                          spaceBefore=6, spaceAfter=2)
    body = ParagraphStyle("B", parent=styles["Normal"], fontName=BASE,
                          fontSize=8, leading=10.5, textColor=COLOR_NAVY)
    body_sm = ParagraphStyle("BS", parent=body, fontSize=7.2, leading=9)
    cell_head = ParagraphStyle("CH", parent=styles["Normal"], fontName=BOLD,
                               fontSize=7.2, leading=9, textColor=colors.white,
                               alignment=TA_CENTER)
    cell = ParagraphStyle("C", parent=styles["Normal"], fontName=BASE,
                          fontSize=7, leading=8.5, textColor=COLOR_NAVY,
                          alignment=TA_CENTER)
    cell_l = ParagraphStyle("CL", parent=cell, alignment=TA_LEFT)
    cell_b = ParagraphStyle("CB", parent=cell, fontName=BOLD)
    cell_g = ParagraphStyle("CG", parent=cell, fontName=BOLD, textColor=COLOR_GREEN)
    cell_r = ParagraphStyle("CR", parent=cell, fontName=BOLD, textColor=COLOR_RED)

    RUPEE = "Rs "
    story = []

    # ---------------- cover / header ---------------- #
    now = datetime.now()
    story.append(Paragraph("BTST SCAN - DEEP ANALYSIS & BACKTEST REPORT", title_style))
    story.append(Paragraph(
        f"<b>Generated:</b> {now:%d-%b-%Y %H:%M} IST &nbsp;·&nbsp; "
        f"<b>Data window:</b> {traded.date.min()} .. {traded.date.max()} &nbsp;·&nbsp; "
        f"<b>Universe:</b> {traded.symbol.nunique():,} symbols &nbsp;·&nbsp; "
        f"<b>Sizing:</b> {RUPEE}{capital:,.0f} / trade &nbsp;·&nbsp; "
        f"<b>Costs:</b> {COST_ROUND_TRIP}% round trip", sub_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=COLOR_PRIMARY,
                            spaceBefore=4, spaceAfter=8))

    # ---------------- 1. strategy deep-dive ---------------- #
    story.append(Paragraph("1. THE BTST SCAN - STRATEGY DEEP-DIVE", sec))
    story.append(Paragraph(
        "<b>BTST = Buy Today's Close, Sell Tomorrow.</b> A scanner that runs once at "
        "15:20 IST - ten minutes before the NSE close - so a position can actually be "
        "entered TODAY at the close, capturing the overnight move. It is a PRECISION "
        "instrument: it does not fire on every breakout, only on breakouts whose "
        "breakout-day CHARACTER measured as an edge over 5+ years of data.", body))
    story.append(Spacer(1, 3))
    story.append(Paragraph("1.1 What it looks for - the YASHO shape", sec2))
    story.append(Paragraph(
        "The edge is entirely in the character of the breakout DAY, not in the breakout "
        "itself. Measured point-in-time over 5 years (18,259 tradeable breakouts, entry "
        "at the breakout-day close, exit at next close, net of 0.22%):", body))
    story.append(Paragraph(
        "<b>TIER A</b> - day &gt;= +15% AND closed in the top 2% of its range "
        "(close_pos &gt;= 0.98). Rare, strongest measured: ~+2%/trade, fat-tailed. "
        "<b>Must be FRESH</b> (breakout today) - aged tier A measured OOS -0.84%.", body))
    story.append(Paragraph(
        "<b>TIER B</b> - closed at the high (close_pos &gt;= 0.98) on real volume "
        "(rvol &gt;= 3x) in a volatile name (ATR &gt;= 3%). Valid at any age, provided "
        "an aged name is still within the -10%..+20% band of its frozen 26W level.", body))
    story.append(Paragraph(
        "<b>Baseline</b> - all breakouts measure +0.01% (t 0.6): there is NO edge in "
        "\"a breakout happened\". Win rate is barely above 50% even for Tier A - this is "
        "a fat-tail setup that wins by size, not frequency.", body))
    story.append(Spacer(1, 3))
    story.append(Paragraph("1.2 Anticipation (Model F) - buy the day BEFORE", sec2))
    story.append(Paragraph(
        "A separate list for names still UNDER their level: closed in the top 10% of "
        "their range (close_pos &gt;= 0.90), PRE score &gt;= 6/8, ret_12m &gt;= 50%, "
        "dist_200dma &gt;= 40%, within 3% below (or not more than 20% above) the level, "
        "and not exhausted. Overlap with Tier A is 0.1% - complementary, not duplicate.", body))
    story.append(Spacer(1, 3))
    story.append(Paragraph("1.3 Entry, exit, costs and the honest caveats", sec2))
    story.append(Paragraph(
        "<b>Entry:</b> the 15:20 price on a PARTIAL candle (volume pro-rated for the "
        "elapsed session). <b>Reference SL (Model E):</b> entry x 0.99 (1% stop). "
        "<b>Exit engine (this backtest):</b> the morning-open playbook - gap-down cut at "
        "the 09:15 open if it gaps &le; -1.5%; ride an upper-circuit lock into D+2; "
        "otherwise 50% at the open and 50% a runner with a breakeven stop. "
        "<b>Costs:</b> 0.22% round trip. <b>Circuit locks</b> (0 sellers) are tagged "
        "unfillable rather than fake-filled.", body))
    story.append(Paragraph(
        "<b>Known biases, stated up front:</b> (1) this replay enters at the DAILY CLOSE, "
        "while the live 15:20 fill averages +0.433% ABOVE the close (n=28 real fills) - "
        "the backtest gets a head start on every trade; (2) the mcap floor uses a CURRENT "
        "snapshot, not point-in-time; (3) NSE bhavcopy data, not Dhan - volumes can differ "
        "per symbol; (4) no slippage beyond the flat cost; (5) one regime, 2021-2026.", body))
    story.append(PageBreak())

    # ---------------- 2. KPI banner ---------------- #
    story.append(Paragraph("2. PORTFOLIO KPIs (THE TRADED BOOK)", sec))
    v = traded.net_pct
    kpi = [
        ["Trades", f"{len(v):,}", "Win Rate", f"{(v>0).mean()*100:.1f}%"],
        ["Mean / Median", f"{v.mean():+.2f}% / {v.median():+.2f}%", "Profit Factor", f"{_pf(v):.2f}"],
        ["t-statistic", f"{_tstat(v):.1f}", "P(+5%) / P(+10%)", f"{(v>=5).mean()*100:.1f}% / {(v>=10).mean()*100:.1f}%"],
        ["Net P&amp;L (fixed)", f"{RUPEE}{traded.net_pnl.sum():+,.0f}", "Avg P&amp;L / trade", f"{RUPEE}{traded.net_pnl.mean():+,.0f}"],
        ["Compounded Equity", f"{RUPEE}{comp['equity']:,.0f}", "CAGR / Max DD", f"{comp['cagr_pct']:+.1f}% / {comp['max_dd_pct']:.1f}%"],
        ["Active sessions", f"{comp['active_days']:,}", "Total return", f"{comp['total_return_pct']:+.1f}%"],
    ]
    kt = Table([[Paragraph(f"<b>{a}</b>", cell_b), Paragraph(b, cell),
                 Paragraph(f"<b>{c}</b>", cell_b), Paragraph(d, cell)] for a, b, c, d in kpi],
               colWidths=[110, 130, 110, 130])
    kt.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), COLOR_BG_ALT),
        ('BOX', (0, 0), (-1, -1), 1, COLOR_BORDER),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, COLOR_BORDER),
        ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(kt)
    story.append(Spacer(1, 6))
    if charts.get("equity"):
        story.append(Image(charts["equity"], width=175 * mm, height=175 * mm * 4.6 / 9.2))
        story.append(Spacer(1, 6))

    # ---------------- 3. breakdowns ---------------- #
    story.append(Paragraph("3. PERFORMANCE BREAKDOWNS", sec))

    def _stats_table(x: pd.DataFrame, title: str):
        rows = [[Paragraph(f"<b>{h}</b>", cell_head) for h in STATS_HDR]]
        for r in _stats_row(x, title):
            rows.append([Paragraph(str(c), cell if i else cell_l)
                         for i, c in enumerate(r)])
        t = Table(rows, colWidths=[80, 45, 45, 50, 45, 40, 40, 45, 45, 60, 55])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), COLOR_NAVY),
            ('BOX', (0, 0), (-1, -1), 1, COLOR_BORDER),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, COLOR_BORDER),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, COLOR_BG_LIGHT]),
            ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
        ]))
        return t

    story.append(Paragraph("3.1 By arm (the traded regime of each signal)", sec2))
    arms = ["fresh_A", "fresh_B", "aged_B", "ant_below", "ant_above"]
    rows = [[Paragraph(f"<b>{h}</b>", cell_head) for h in STATS_HDR]]
    rows.append(_stats_row(traded, "ALL"))
    rows[1][0] = "ALL"
    for a in arms:
        xa = traded[traded.arm == a]
        if len(xa):
            rows.append(_stats_row(xa, a))
    t = Table(rows, colWidths=[80, 45, 45, 50, 45, 40, 40, 45, 45, 60, 55])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), COLOR_NAVY),
        ('BOX', (0, 0), (-1, -1), 1, COLOR_BORDER),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, COLOR_BORDER),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, COLOR_BG_LIGHT]),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
    ]))
    story.append(t)
    story.append(Spacer(1, 4))

    story.append(Paragraph("3.2 By tier", sec2))
    story.append(_stats_table(traded, "tier A"))
    story.append(_stats_table(traded[traded.tier == "B"], "tier B"))
    for tname in ["ANT_BELOW", "ANT_ABOVE"]:
        story.append(_stats_table(traded[traded.tier == tname], tname))
    story.append(Spacer(1, 4))

    story.append(Paragraph("3.3 By year", sec2))
    yrows = [[Paragraph(f"<b>{h}</b>", cell_head) for h in STATS_HDR]]
    traded = traded.assign(_y=pd.to_datetime(traded.date).dt.year)
    for y, g in traded.groupby("_y"):
        yrows.append(_stats_row(g, str(y)))
    t = Table(yrows, colWidths=[80, 45, 45, 50, 45, 40, 40, 45, 45, 60, 55])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), COLOR_NAVY),
        ('BOX', (0, 0), (-1, -1), 1, COLOR_BORDER),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, COLOR_BORDER),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, COLOR_BG_LIGHT]),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
    ]))
    story.append(t)
    story.append(Spacer(1, 4))

    story.append(Paragraph("3.4 By PRE score (conviction context)", sec2))
    prows = [[Paragraph(f"<b>{h}</b>", cell_head) for h in STATS_HDR]]
    for p in sorted(traded.pre.unique()):
        if p >= 5:
            prows.append(_stats_row(traded[traded.pre == p], f"PRE {int(p)}/8"))
    t = Table(prows, colWidths=[80, 45, 45, 50, 45, 40, 40, 45, 45, 60, 55])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), COLOR_NAVY),
        ('BOX', (0, 0), (-1, -1), 1, COLOR_BORDER),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, COLOR_BORDER),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, COLOR_BG_LIGHT]),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
    ]))
    story.append(t)
    story.append(Spacer(1, 4))

    story.append(Paragraph("3.5 Circuit status (fillability)", sec2))
    crows = [[Paragraph(f"<b>{h}</b>", cell_head) for h in STATS_HDR]]
    if "circuit_locked" in traded.columns and traded.circuit_locked.nunique() > 1:
        crows.append(_stats_row(traded[traded.circuit_locked == "no"], "fillable (no lock)"))
        crows.append(_stats_row(traded[traded.circuit_locked == "yes"], "circuit locked (UC)"))
    else:
        crows.append(_stats_row(traded, "all fillable"))
    t = Table(crows, colWidths=[80, 45, 45, 50, 45, 40, 40, 45, 45, 60, 55])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), COLOR_NAVY),
        ('BOX', (0, 0), (-1, -1), 1, COLOR_BORDER),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, COLOR_BORDER),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, COLOR_BG_LIGHT]),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
    ]))
    story.append(t)
    story.append(Spacer(1, 4))

    story.append(Paragraph("3.6 Market-cap floor: what Rs 1,000 Cr excluded", sec2))
    story.append(Paragraph(
        f"The live scanner rejects everything under Rs 1,000 Cr. Of {len(df):,} candidate "
        f"setups, {len(excluded):,} sat below the floor and are NOT tradeable live. Their "
        "performance is shown so the floor's cost is visible, not assumed:", body))
    story.append(Spacer(1, 2))
    mrows = [[Paragraph(f"<b>{h}</b>", cell_head) for h in STATS_HDR]]
    mrows.append(_stats_row(traded, "traded (>= floor)"))
    if len(excluded):
        mrows.append(_stats_row(excluded, "EXCLUDED (< floor)"))
    t = Table(mrows, colWidths=[80, 45, 45, 50, 45, 40, 40, 45, 45, 60, 55])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), COLOR_NAVY),
        ('BOX', (0, 0), (-1, -1), 1, COLOR_BORDER),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, COLOR_BORDER),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, COLOR_BG_LIGHT]),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
    ]))
    story.append(t)
    story.append(PageBreak())

    # ---------------- 4. win rate, accuracy & optimization ------------- #
    story.append(Paragraph("4. WIN RATE, ACCURACY & OPTIMIZATION METRICS", sec))
    story.append(Paragraph(
        "This section is the optimization toolkit. Every slice below carries the "
        "full metric set: <b>Win%</b> (accuracy - the share of trades that close "
        "positive), <b>Exp%</b> (expectancy - the average % captured per trade, "
        "the single most important number for sizing), <b>Payoff</b> (avg win / "
        "|avg loss|), <b>PF</b> (profit factor), <b>Skew</b> &amp; <b>Kurt</b> "
        "(distribution shape - a fat-tail strategy wants positive kurtosis), "
        "<b>BE Win%</b> (the break-even win rate implied by the payoff - a slice "
        "is only profitable if its actual win rate clears this), and the "
        "<b>SL Hit%</b> (how often the 1% Model E stop was touched). Use these "
        "to decide which signals to keep, which filters to tighten, and where "
        "the edge actually lives.", body))
    story.append(Spacer(1, 4))

    # 4.1 headline accuracy + distribution
    story.append(Paragraph("4.1 Headline accuracy & distribution", sec2))
    v = traded.net_pct
    acc_rows = [
        ["Total trades", f"{len(v):,}"],
        ["Accuracy (win rate)", f"{(v > 0).mean() * 100:.2f}%"],
        ["Expectancy / trade", f"{_expectancy(v):+.3f}%"],
        ["Profit factor", f"{_pf(v):.2f}"],
        ["Payoff ratio (avg win / |avg loss|)", f"{_payoff_ratio(v):.2f}"],
        ["Avg win / Avg loss", f"{_avg_win(v):+.3f}% / {_avg_loss(v):+.3f}%"],
        ["Break-even win rate", f"{_be_winrate(v):.2f}%"],
        ["Margin over break-even", f"{(v > 0).mean()*100 - _be_winrate(v):+.2f} pts"],
        ["Mean / Median return", f"{v.mean():+.3f}% / {v.median():+.3f}%"],
        ["Std dev / CV", f"{v.std():.2f}% / {v.std()/abs(v.mean())*100 if v.mean()!=0 else 0:.0f}%"],
        ["Skewness", f"{_skew(v):+.2f}"],
        ["Excess kurtosis", f"{_kurt(v):+.2f}"],
        ["t-statistic", f"{_tstat(v):.2f}"],
        ["Sharpe (annualized, per-trade)", f"{_sharpe(v):.2f}"],
        ["Sortino (annualized)", f"{_sortino(v):.2f}"],
        ["P(+5%) / P(+10%) / P(+15%)", f"{(v>=5).mean()*100:.1f}% / {(v>=10).mean()*100:.1f}% / {(v>=15).mean()*100:.1f}%"],
        ["P(loss > 5%)", f"{(v<=-5).mean()*100:.1f}%"],
        ["SL touched (Model E 1% stop)", f"{(traded.sl_touched=='yes').mean()*100:.1f}%"],
        ["Longest win streak / loss streak", f"{_max_streak(v, True)} / {_max_streak(v, False)}"],
    ]
    at = Table([[Paragraph(f"<b>{a}</b>", cell_b), Paragraph(b, cell)] for a, b in acc_rows],
               colWidths=[200, 150])
    at.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), COLOR_BG_ALT),
        ('BOX', (0, 0), (-1, -1), 1, COLOR_BORDER),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, COLOR_BORDER),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
    ]))
    story.append(at)
    story.append(Spacer(1, 4))
    if charts.get("dist"):
        story.append(Image(charts["dist"], width=150 * mm, height=150 * mm * 3.2 / 6.4))
        story.append(Spacer(1, 6))

    # 4.2 optimization by arm
    story.append(Paragraph("4.2 Optimization by arm (which regime to trade)", sec2))
    story.append(Paragraph(
        "The arm is the regime of each signal. Compare expectancy and break-even "
        "win rate across arms to see which regimes carry real edge and which "
        "only look busy.", body_sm))
    arms = ["fresh_A", "fresh_B", "aged_B", "ant_below", "ant_above"]
    arm_slices = [("ALL", traded)] + [(a, traded[traded.arm == a]) for a in arms
                                      if len(traded[traded.arm == a])]
    story.append(_op_table_multi(arm_slices, cell_head, cell, cell_l))
    story.append(Spacer(1, 4))
    if charts.get("arm_opt"):
        story.append(Image(charts["arm_opt"], width=175 * mm, height=175 * mm * 3.4 / 9.2))
        story.append(Spacer(1, 4))

    # 4.3 optimization by tier
    story.append(Paragraph("4.3 Optimization by tier", sec2))
    tier_slices = []
    for tname in ["A", "B", "ANT_BELOW", "ANT_ABOVE"]:
        sub = traded[traded.tier == tname]
        if len(sub):
            tier_slices.append((tname, sub))
    story.append(_op_table_multi(tier_slices, cell_head, cell, cell_l))
    story.append(Spacer(1, 4))

    # 4.4 optimization by PRE score (conviction threshold tuning)
    story.append(Paragraph("4.4 Optimization by PRE score (tune the conviction threshold)", sec2))
    story.append(Paragraph(
        "The PRE score (0-8) ranks setup strength. This table lets you pick a "
        "PRE cutoff: does higher conviction actually buy better expectancy, or "
        "just fewer trades?", body_sm))
    pre_slices = []
    for p in sorted(traded.pre.unique()):
        sub = traded[traded.pre == p]
        if len(sub):
            pre_slices.append((f"PRE {int(p)}/8", sub))
    story.append(_op_table_multi(pre_slices, cell_head, cell, cell_l))
    story.append(Spacer(1, 4))

    # 4.5 optimization by entry quality (close_pos buckets)
    story.append(Paragraph("4.5 Optimization by entry quality (close position)", sec2))
    story.append(Paragraph(
        "close_pos is where the close sits in the day's range (1.0 = at the "
        "high). Bucketing it shows whether closing at the very top is what "
        "pays, or whether the edge is elsewhere.", body_sm))
    cp_bins = [(0.98, 1.01), (0.95, 0.98), (0.90, 0.95), (0.0, 0.90)]
    cp_labels = ["0.98-1.00 (at high)", "0.95-0.98", "0.90-0.95", "<0.90"]
    cp_slices = []
    for (lo, hi), lab in zip(cp_bins, cp_labels):
        sub = traded[(traded.close_pos >= lo) & (traded.close_pos < hi)]
        if len(sub):
            cp_slices.append((lab, sub))
    story.append(_op_table_multi(cp_slices, cell_head, cell, cell_l))
    story.append(Spacer(1, 4))

    # 4.6 optimization by day return
    story.append(Paragraph("4.6 Optimization by day return (breakout size)", sec2))
    story.append(Paragraph(
        "day_ret is the breakout day's return. Does a bigger breakout pay "
        "proportionally, or is there an optimal size band?", body_sm))
    dr_bins = [(15.0, 999), (10.0, 15.0), (5.0, 10.0), (0.0, 5.0)]
    dr_labels = ["&ge;15%", "10-15%", "5-10%", "0-5%"]
    dr_slices = []
    for (lo, hi), lab in zip(dr_bins, dr_labels):
        sub = traded[(traded.day_ret >= lo) & (traded.day_ret < hi)]
        if len(sub):
            dr_slices.append((lab, sub))
    story.append(_op_table_multi(dr_slices, cell_head, cell, cell_l))
    story.append(Spacer(1, 4))

    # 4.7 optimization by volume (rvol)
    story.append(Paragraph("4.7 Optimization by volume (rvol - is real volume needed?)", sec2))
    story.append(Paragraph(
        "rvol is the day's volume vs its average. Tier B requires &ge;3x - this "
        "shows whether that floor is justified or can be tuned.", body_sm))
    rv_bins = [(3.0, 999), (1.5, 3.0), (1.0, 1.5), (0.0, 1.0)]
    rv_labels = ["&ge;3x (Tier B floor)", "1.5-3x", "1-1.5x", "&lt;1x"]
    rv_slices = []
    for (lo, hi), lab in zip(rv_bins, rv_labels):
        sub = traded[(traded.rvol >= lo) & (traded.rvol < hi)]
        if len(sub):
            rv_slices.append((lab, sub))
    story.append(_op_table_multi(rv_slices, cell_head, cell, cell_l))
    story.append(Spacer(1, 4))

    # 4.8 optimization by ATR (volatility)
    story.append(Paragraph("4.8 Optimization by ATR (volatility band)", sec2))
    story.append(Paragraph(
        "atr_pct is the name's average volatility. Tier B requires &ge;3% - "
        "check whether the volatility floor is optimal.", body_sm))
    atr_bins = [(3.0, 999), (2.0, 3.0), (1.0, 2.0), (0.0, 1.0)]
    atr_labels = ["&ge;3% (Tier B floor)", "2-3%", "1-2%", "&lt;1%"]
    atr_slices = []
    for (lo, hi), lab in zip(atr_bins, atr_labels):
        sub = traded[(traded.atr_pct >= lo) & (traded.atr_pct < hi)]
        if len(sub):
            atr_slices.append((lab, sub))
    story.append(_op_table_multi(atr_slices, cell_head, cell, cell_l))
    story.append(Spacer(1, 4))

    # 4.9 exit reason performance
    story.append(Paragraph("4.9 Exit reason performance (how the playbook pays)", sec2))
    story.append(Paragraph(
        "Each exit path of the morning-open playbook, with its win rate and "
        "expectancy. The gap-down cut and BE-stop paths should be small losses; "
        "the D+2 runner and UC rider should carry the upside.", body_sm))
    ex_slices = []
    for reason, g in traded.groupby("exit_reason"):
        lab = reason[:32]
        ex_slices.append((lab, g))
    story.append(_op_table_multi(ex_slices, cell_head, cell, cell_l))
    story.append(Spacer(1, 4))

    # 4.10 MFE / MAE analysis
    story.append(Paragraph("4.10 MFE / MAE analysis (how much room the trades gave)", sec2))
    story.append(Paragraph(
        "MFE = max favourable excursion (best the trade reached), MAE = max "
        "adverse excursion (worst it reached). Comparing MFE to the realized "
        "net return shows how much of the available move was captured, and MAE "
        "quantifies the drawdown each trade gave before resolving.", body_sm))
    if "mfe_pct" in traded.columns and "mae_pct" in traded.columns:
        mfe_rows = [
            ["Mean MFE (best move)", f"{traded.mfe_pct.mean():+.2f}%"],
            ["Mean MAE (worst move)", f"{traded.mae_pct.mean():+.2f}%"],
            ["Median MFE / MAE", f"{traded.mfe_pct.median():+.2f}% / {traded.mae_pct.median():+.2f}%"],
            ["P(MFE &ge; +5%)", f"{(traded.mfe_pct>=5).mean()*100:.1f}%"],
            ["P(MFE &ge; +10%)", f"{(traded.mfe_pct>=10).mean()*100:.1f}%"],
            ["P(MAE &le; -1%) (SL hit)", f"{(traded.mae_pct<=-1).mean()*100:.1f}%"],
            ["P(MAE &le; -5%)", f"{(traded.mae_pct<=-5).mean()*100:.1f}%"],
            ["Capture ratio (mean net / mean MFE)",
             f"{traded.net_pct.mean()/traded.mfe_pct.mean()*100:.1f}%" if traded.mfe_pct.mean()>0 else "-"],
        ]
        mt = Table([[Paragraph(f"<b>{a}</b>", cell_b), Paragraph(b, cell)] for a, b in mfe_rows],
                   colWidths=[200, 150])
        mt.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), COLOR_BG_ALT),
            ('BOX', (0, 0), (-1, -1), 1, COLOR_BORDER),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, COLOR_BORDER),
            ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
        ]))
        story.append(mt)
    story.append(Spacer(1, 4))

    # 4.11 risk-reward & drawdown of the compounded book
    story.append(Paragraph("4.11 Compounded-book risk & reward", sec2))
    cb_rows = [
        ["Total return", f"{comp['total_return_pct']:+.2f}%"],
        ["CAGR", f"{comp['cagr_pct']:+.2f}%"],
        ["Max drawdown", f"{comp['max_dd_pct']:.2f}%"],
        ["Calmar ratio (CAGR / |MaxDD|)",
         f"{comp['cagr_pct']/abs(comp['max_dd_pct']):.2f}" if comp['max_dd_pct']!=0 else "-"],
        ["Active trading sessions", f"{comp['active_days']:,}"],
        ["Avg trades per active session", f"{len(traded)/max(comp['active_days'],1):.1f}"],
        ["Final equity", f"{RUPEE}{comp['equity']:,.0f}"],
    ]
    cbt = Table([[Paragraph(f"<b>{a}</b>", cell_b), Paragraph(b, cell)] for a, b in cb_rows],
                colWidths=[200, 150])
    cbt.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), COLOR_BG_ALT),
        ('BOX', (0, 0), (-1, -1), 1, COLOR_BORDER),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, COLOR_BORDER),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
    ]))
    story.append(cbt)
    story.append(Spacer(1, 6))
    if charts.get("equity"):
        story.append(Image(charts["equity"], width=175 * mm, height=175 * mm * 4.6 / 9.2))
        story.append(Spacer(1, 4))
    if charts.get("cumulative"):
        story.append(Image(charts["cumulative"], width=175 * mm, height=175 * mm * 3.0 / 9.2))
    story.append(PageBreak())

    # ---------------- 5. full trade register ---------------- #
    story.append(Paragraph("5. FULL TRADE REGISTER - EVERY TRADE, EVERY FIELD", sec))
    story.append(Paragraph(
        f"One row per candidate trade. <b>{len(traded):,}</b> trades survived the live "
        f"mcap floor; the register below lists them in date order. SL is the Model E "
        "reference stop (entry x 0.99). Exit is the morning-open playbook's blended fill. "
        "MFE/MAE are the max favourable/adverse excursions over the holding window.", body))
    story.append(Spacer(1, 4))

    reg = traded.copy()
    reg["_dt"] = pd.to_datetime(reg.date)
    reg = reg.sort_values("_dt").reset_index(drop=True)

    # split the register into chunks of rows that fit a page
    CHUNK = 26
    for start in range(0, len(reg), CHUNK):
        chunk = reg.iloc[start:start + CHUNK]
        hdr = ["#", "Entry Date", "Symbol", "Tier", "Arm", "Age",
               f"Entry ({RUPEE})", f"SL ({RUPEE})", f"Exit ({RUPEE})", "Exit Date",
               "Exit Reason", "Bars", "Qty", f"Invested", "Gross P&amp;L",
               "Net P&amp;L", "Net %", "Day %", "CP", "RVOL", "ATR%",
               f"Level", "Ext%", "12m%", "PRE", "Conv", "Band", "UC Limit",
               "Dist UC", "Locked", "MFE%", "MAE%", "SL Hit"]
        rows = [[Paragraph(f"<b>{h}</b>", cell_head) for h in hdr]]
        for i, (_, r) in enumerate(chunk.iterrows(), start + 1):
            pnl_style = cell_g if r.net_pct > 0 else cell_r
            rows.append([
                Paragraph(str(i), cell),
                Paragraph(str(r.date), cell),
                Paragraph(f"<b>{r.symbol}</b>", cell_b),
                Paragraph(str(r.tier), cell),
                Paragraph(str(r.arm), cell),
                Paragraph(str(int(r.age)), cell),
                Paragraph(f"{r.entry:,.2f}", cell),
                Paragraph(f"{r.sl:,.2f}", cell),
                Paragraph(f"{r.exit:,.2f}", cell),
                Paragraph(str(r.exit_date), cell),
                Paragraph(_plain(r.exit_reason), cell_l),
                Paragraph(str(int(r.bars_held)), cell),
                Paragraph(f"{int(r.qty):,}", cell),
                Paragraph(f"{r.invested:,.0f}", cell),
                Paragraph(f"{r.gross_pnl:+,.0f}", cell),
                Paragraph(f"{r.net_pnl:+,.0f}", pnl_style),
                Paragraph(f"{r.net_pct:+.2f}%", pnl_style),
                Paragraph(f"{r.day_ret:+.1f}%", cell),
                Paragraph(f"{r.close_pos:.2f}", cell),
                Paragraph(f"{r.rvol:.1f}x", cell),
                Paragraph(f"{r.atr_pct:.1f}%", cell),
                Paragraph(f"{r.level:,.2f}", cell),
                Paragraph(f"{r.ext_pct:+.1f}%", cell),
                Paragraph(str(r.ret_12m) if pd.notna(r.ret_12m) else "-", cell),
                Paragraph(f"{int(r.pre)}/8", cell),
                Paragraph(str(int(r.conviction)), cell),
                Paragraph(str(r.circuit_band), cell),
                Paragraph(f"{r.uc_limit:,.2f}" if pd.notna(r.uc_limit) else "-", cell),
                Paragraph(f"{r.dist_to_uc:+.1f}%" if pd.notna(r.dist_to_uc) else "-", cell),
                Paragraph(str(r.circuit_locked), cell),
                Paragraph(f"{r.mfe_pct:+.1f}%" if pd.notna(r.mfe_pct) else "-", cell),
                Paragraph(f"{r.mae_pct:+.1f}%" if pd.notna(r.mae_pct) else "-", cell),
                Paragraph(str(r.sl_touched), cell),
            ])
        widths = [22, 52, 52, 30, 48, 26, 50, 48, 48, 52, 95, 26, 36, 52, 52, 52, 44, 42, 34, 36, 36, 52, 40, 40, 34, 30, 40, 52, 44, 40, 40, 40, 34]
        t = Table(rows, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), COLOR_NAVY),
            ('BOX', (0, 0), (-1, -1), 1, COLOR_BORDER),
            ('INNERGRID', (0, 0), (-1, -1), 0.4, COLOR_BORDER),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, COLOR_BG_LIGHT]),
            ('TOPPADDING', (0, 0), (-1, -1), 2), ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
        ]))
        story.append(t)
        story.append(Spacer(1, 8))
    story.append(PageBreak())

    # ---------------- 6. per-symbol / winners / monthly ---------------- #
    story.append(Paragraph("6. PER-SYMBOL SUMMARY & OPTIMIZATION (traded names)", sec))
    sym = traded.groupby("symbol").agg(
        trades=("date", "count"),
        wins=("net_pct", lambda s: int((s > 0).sum())),
        mean_pct=("net_pct", "mean"),
        total_pnl=("net_pnl", "sum"),
        first=("date", "min"),
        last=("date", "max"),
    )
    # per-symbol optimization metrics
    sym["pf"] = traded.groupby("symbol").net_pct.apply(_pf)
    sym["exp"] = traded.groupby("symbol").net_pct.apply(_expectancy)
    sym["payoff"] = traded.groupby("symbol").net_pct.apply(_payoff_ratio)
    sym = sym.sort_values("trades", ascending=False)
    rows = [[Paragraph(f"<b>{h}</b>", cell_head) for h in
             ["Symbol", "Trades", "Wins", "Win%", "Mean%", "Exp%", "Payoff", "PF",
              f"Total P&amp;L ({RUPEE})", "First", "Last"]]]
    for s, r in sym.head(60).iterrows():
        rows.append([
            Paragraph(f"<b>{s}</b>", cell_b), Paragraph(f"{int(r.trades)}", cell),
            Paragraph(f"{int(r.wins)}", cell),
            Paragraph(f"{r.wins / r.trades * 100:.0f}%", cell),
            Paragraph(f"{r.mean_pct:+.2f}%", cell),
            Paragraph(f"{r.exp:+.3f}%", cell),
            Paragraph(f"{r.payoff:.2f}", cell),
            Paragraph(f"{r.pf:.2f}", cell),
            Paragraph(f"{r.total_pnl:+,.0f}", cell_g if r.total_pnl > 0 else cell_r),
            Paragraph(str(r.first), cell), Paragraph(str(r.last), cell),
        ])
    t = Table(rows, colWidths=[78, 38, 36, 38, 45, 45, 42, 36, 62, 58, 58])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), COLOR_PRIMARY),
        ('BOX', (0, 0), (-1, -1), 1, COLOR_BORDER),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, COLOR_BORDER),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, COLOR_BG_LIGHT]),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
    ]))
    story.append(t)
    if len(sym) > 60:
        story.append(Paragraph(f"<i>... and {len(sym) - 60:,} more symbols with fewer trades.</i>", body_sm))
    story.append(Spacer(1, 8))

    story.append(Paragraph("6.1 Top 15 winners & losers", sec2))
    wl = traded.sort_values("net_pnl", ascending=False)
    for label, subset in [("WINNERS", wl.head(15)), ("LOSERS", wl.tail(15).sort_values("net_pnl"))]:
        rows = [[Paragraph(f"<b>{h}</b>", cell_head) for h in
                 ["Date", "Symbol", "Tier", f"Entry", f"Exit", "Net %", "Net P&amp;L", "Exit Reason"]]]
        for _, r in subset.iterrows():
            st = cell_g if r.net_pct > 0 else cell_r
            rows.append([
                Paragraph(str(r.date), cell), Paragraph(f"<b>{r.symbol}</b>", cell_b),
                Paragraph(str(r.tier), cell), Paragraph(f"{r.entry:,.2f}", cell),
                Paragraph(f"{r.exit:,.2f}", cell), Paragraph(f"{r.net_pct:+.2f}%", st),
                Paragraph(f"{r.net_pnl:+,.0f}", st),
                Paragraph(_plain(r.exit_reason), cell_l),
            ])
        t = Table(rows, colWidths=[65, 65, 40, 55, 55, 48, 60, 130])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), COLOR_NAVY if label == "WINNERS" else COLOR_RED),
            ('BOX', (0, 0), (-1, -1), 1, COLOR_BORDER),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, COLOR_BORDER),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, COLOR_BG_LIGHT]),
            ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
        ]))
        story.append(Paragraph(f"<b>{label}</b>", sec2))
        story.append(t)
        story.append(Spacer(1, 6))

    story.append(Paragraph("6.2 Monthly P&amp;L", sec2))
    if charts.get("monthly"):
        story.append(Image(charts["monthly"], width=175 * mm, height=175 * mm * 3.2 / 9.2))
    story.append(Spacer(1, 6))
    if charts.get("dist"):
        story.append(Image(charts["dist"], width=120 * mm, height=120 * mm * 3.2 / 6.4))
    story.append(PageBreak())

    # ---------------- 7. methodology ---------------- #
    story.append(Paragraph("7. METHODOLOGY & CAVEATS", sec))
    for txt in [
        "<b>Point-in-time discipline.</b> For each historical day D, the 26W level uses "
        "weekly highs STRICTLY BEFORE the week containing D (exactly as the Monday "
        "snapshot freezes it); classify()/classify_approach() see daily bars up to and "
        "including D only; the outcome (D+1) is read after the decision. There is no "
        "survivorship filter beyond 'the symbol has data', and losers are kept.",

        "<b>The backtest reuses the LIVE rule.</b> It imports btst.classify(), "
        "btst.classify_approach(), btst.exhausted(), btst.conviction(), "
        "btst.breakout_age() and every threshold from btst.py. Changing a threshold in "
        "btst.py changes this backtest on the next run - a restatement would measure a "
        "different rule.",

        "<b>Entry.</b> Daily CLOSE. The live scan buys at ~15:20 on a partial candle; "
        "measured on 28 real fills the live entry averages +0.433% ABOVE the close "
        "(median +0.097%, stdev 1.506%, worst +6.02%), so this replay fills cheaper than "
        "you do on every trade - roughly 40% of the 1% stop distance in the backtest's "
        "favour. Yahoo caps intraday history at 60 days, so a true 15:20 replay over "
        "years is impossible.",

        "<b>Exit.</b> The morning-open playbook: gap-down cut (<= -1.5% at open), upper-"
        "circuit rider into D+2, else 50% at the open + 50% runner with a breakeven stop. "
        "The Model E 1% SL is REPORTED on every trade (entry x 0.99) but is not the "
        "executed exit engine here.",

        "<b>Data.</b> NSE bhavcopy (the exchange's own EOD record) via a GitHub mirror, "
        "2010-2026. Volumes can differ per symbol from Dhan/Yahoo feeds, so rvol-gated "
        "Tier B counts may differ slightly from live.",

        "<b>Market-cap floor.</b> mcap.csv is a CURRENT snapshot (one date, no history), "
        "so replaying 2021-2024 with 2026 caps is mild lookahead. It is still far better "
        "than no filter; the report labels it rather than implying point-in-time exactness.",

        "<b>Costs & slippage.</b> Flat 0.22% round trip; no slippage model. Real fills on "
        "3%+ ATR stocks at the close are worse than the print.",

        "<b>One regime.</b> Everything here is 2021-2026, a broadly rising smallcap tape. "
        "Past results are not forward validation. Signals are not investment advice.",
    ]:
        story.append(Paragraph(txt, body))
        story.append(Spacer(1, 4))

    doc = SimpleDocTemplate(
        output_pdf, pagesize=A4,
        topMargin=26, bottomMargin=26, leftMargin=26, rightMargin=26,
        title="BTST Scan - Deep Analysis & Backtest Report",
    )
    doc.build(story)
    return output_pdf


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trades_csv", default="btst_backtest_trades.csv")
    ap.add_argument("output", nargs="?", default="btst_backtest_report.pdf")
    ap.add_argument("--capital", type=float, default=DEFAULT_CAPITAL)
    args = ap.parse_args()
    pdf = build_pdf(args.trades_csv, args.output, capital=args.capital)
    print(f"Generated PDF: {pdf}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
