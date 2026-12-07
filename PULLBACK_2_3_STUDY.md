# Post-26W Breakout · 2–3 Candle Small Pullback Study & Backtest Engine

_Forensic analysis of `Intraday Scan (5m)` ([Run #47820210473](https://github.com/atikhalde/weekly/actions/runs/47820210473)), why the existing Stage-1 & Stage-2 scanners missed `WOCKPHARMA` on `04/12/2026`, and full 2021–2026 point-in-time empirical results from `pullback_backtest.py` across 3,798 NSE symbols (4,951 live-gated 26W breakout cycles)._

---

## 1. Deep Analysis of `Intraday Scan (5m)` & Run `#47820210473`

### 1.1 What happened in GitHub Actions Run `#47820210473`
- **Workflow / Commit:** `.github/workflows/scan.yml` (`Intraday Scan (5m)`, Run `#8340`) on `main` (`d0dfb85`).
- **Execution timing:** Triggered by GitHub's native `schedule` (`*/5 3-10 * * 1-5`), which experienced ~2.5 hours of GitHub Actions cron queue lag and started at **`2026-12-07T12:27:08Z` (`17:57:08 IST`)** — more than two hours after NSE cash market close (`15:30 IST`).
- **Behaviour:** `scan.py` checked `market_is_open(cfg, now)` (`09:15–15:40 IST`), logged `"market closed (Mon 17:57 IST) - nothing to do"` in `<1s`, made zero Dhan API calls, and exited `0` cleanly with no `state.json` commit. Meanwhile, during market hours on `2026-12-07`, external `workflow_dispatch` triggers ran `scan.yml` on time and captured 9 fresh 26W breakouts (`REGAAL`, `DRREDDY`, `PRIVISCL`, `CIPLA`, `KOVAI`, `BANKBARODA`, `ORCHPHARMA`, `CARRARO`, `GMMPFAUDLR`).

### 1.2 Architectural gap: why EVERY existing job missed `WOCKPHARMA` on `04/12/2026`

Tracing `WOCKPHARMA` across `state.json`, `weekly_snapshot.csv`, `ob_precision_state.json`, and `anticipate_picks.csv` exposes a structural blind spot between Stage 1 and Stage 2:

| Date | Candle | OHLCV (`WOCKPHARMA`) | What the live repo did |
|---|---|---|---|
| **Tue `2026-12-01`** | **`T+0` (Breakout)** | `O 2315.0 · H 2465.0 · L 2305.1 · C 2445.2 · V 3.00M` (`RVOL 3.60x`) | `scan.py` fired at `09:35 IST @ ₹2,436.00` (crossing 26W & 52W level **`₹2,422.30`**), then locked `WOCKPHARMA` for **26 weeks** (`breakout_cooldown_weeks: 26`). |
| **Wed `2026-12-02`** | **`T+1` (Pullback 1)** | `O 2438.0 · H 2460.0 · L 2380.7 · C 2385.0 · V 709k` (`0.24x V0`) | Red pullback candle, volume drops **−76%**. `scan.py` ignores (locked + `LTP < 2422.30`). |
| **Thu `2026-12-03`** | **`T+2` (Pullback 2)** | `O 2395.1 · H 2400.0 · L 2345.6 · C 2381.3 · V 524k` (`0.17x V0`) | 2nd red candle, volume drops **−83%**, shallow pullback (`1.26× ATR`). Still falling — no buyer turn yet. |
| **Fri `2026-12-04`** | **`T+3` (3rd Candle Turn — Target Entry)** | `O 2379.0 · H 2410.0 · L 2341.0 · C 2403.3 · V 550k` (`0.18x V0`) | Sweeps `03/12` PDL (`2345.6 → 2341.0`), reverses green, closes at **90.3% of daily range (`CLV = 0.903`)** above `03/12` high (`2400.0`). **Zero alerts fired** across all jobs. |
| **Mon `2026-12-07`** | **`T+4` (Continuation)** | `O 2464.0 · H 2596.0 · L 2406.0 · C 2502.1` | Explodes **+8.02% intraday** (`2403.3 → 2596.0`) and **+4.11% close-to-close**. |

**Why each existing scanner stayed silent on `04/12/2026`:**
1. **`scan.py` (`Intraday Scan 5m`):** Designed exclusively for the **first** 5m cross above `entry_level`. Once `WOCKPHARMA` crossed `2422.30` on `01/12`, `one_per_week` and the 26-week cooldown suppressed it; Stage-1 `prefilter` also drops any stock with `LTP <= entry_level` (`2403.30 < 2422.30`).
2. **`ob_tap_scan.py` (Stage-2 Precision OB Tap):** Placed `WOCKPHARMA` on `waiting`, but the Precision OB born on `2026-12-01` anchored to the pre-breakout `2026-11-27` candle at **`₹2,244.42`** (`−8.2%` below breakout). Strong momentum breakouts pause tightly around the 26W level (`₹2,341–2,403`) and launch without ever retracing 8–10% to pre-breakout OBs.
3. **`precision_ob_entry.py` ("buy the OB candle"):** Excluded `2026-12-01`'s OB because its origin (`2026-11-27`) predated the breakout (the *"SMSPHARMA shape"*, which drops 47% of cycles), and cannot identify `03/12` as a post-breakout OB until *after* `07/12`'s displacement candle has already rallied to `₹2,596` / closed at `₹2,502`.

---

## 2. Formalizing & Testing the 2–3 Candle Small Pullback Idea

`pullback_backtest.py` tests your hypothesis directly on top of the **exact live `strategy.py` weekly snapshot + 13-condition gate** (`build_weekly_bars`, `build_snapshot`, `replay_week`, `drop_c09: true`, `mcap.csv`, 26-week cycle lock), with zero look-ahead, gap-aware conservative fills, and `0.22%` round-trip costs.

### 2.1 The anatomy that separates winners from failed-breakout traps

Testing **4,951 live-gated 26W breakout cycles** across **3,798 NSE EQ/BE symbols (2021–2026)** revealed four critical empirical truths:

1. **Wait for the Turn on Candle 2 or 3 — NEVER buy a falling red dip blindly:**
   - Entering blindly at the close of the 2nd or 3rd consecutive red pullback candle (`entry_mode="dip"`) has **negative expectancy (`−0.11%/trade`, `PF = 0.92`, negative in both IS and OOS)** because ~50% of unconfirmed dips are failed breakouts slicing back into the range.
   - Requiring **1–2 dry-volume pullback candles (`V_pb <= 0.80 × V_brk`)** followed on **Candle `+2` or Candle `+3`** by a **green buyer-rejection candle closing in the top 40% of its range (`CLV >= 0.60`)** (`entry_mode="turn"`) flips expectancy to **`+3.07%` to `+4.99%` net per trade (`PF = 1.68` to `2.11`)** — positive in **both** In-Sample (`2021–2023`) and Out-of-Sample (`2024–2026`)!
2. **Allow minor liquidity undercuts (`<= 4%`) of the 26W level, while holding the breakout candle's low:**
   - Institutional continuation pullbacks frequently sweep prior-day lows (`PDL`) 1–3% underneath the horizontal 26W level before reversing (`WOCKPHARMA` swept to `2341.0`, `−3.36%` under `2422.30`, while holding well above `01/12`'s breakout low `2305.10`). Requiring `min_pb_low >= brk_low` AND `depth <= 1.6 × ATR14` keeps genuine tight flags (`2026-12-01`) while rejecting `WOCKPHARMA`'s own failed climax breakouts (`2025-06-11`: `1.75 ATR`, and `2026-05-06`: `2.48 ATR`).
3. **Volatility-buffered stops (`Entry − 2.0 × ATR14`) outperform tight pullback-low stops by ~2.5×:**
   - Tight stops (`min_pb_low − 0.5%`) get hunted by normal intraday noise before the continuation leg (`+1.23%` exp, `PF 1.34` vs **`+3.07%` exp, `PF 1.68`** with `2.0 × ATR14`).
4. **Blue-sky 52W alignment + Breakout RVOL compound the edge:**
   - When the 26W breakout is also at/within 2% of its **52-week high** (no overhead supply) with **breakout day `RVOL >= 1.5x–2.0x`**, Profit Factor rises to **`1.96–2.11`** and net expectancy reaches **`+4.35%–+4.99%` per trade (`+0.54R–+0.62R`)**.

---

## 3. Full Ablation Matrix (2021–2026, NSE Universe, Net of 0.22% Cost)

Replayed across `3,798` symbols → `4,951` live-scanner 26W breakout cycles (`2021-01-01` to `2026-12-04`):

| # | Strategy Variant (`k ∈ {2, 3}` candles after 26W breakout) | Closed Trades | Win % | Net Exp / Trade | Exp (R) | Profit Factor | IS (`2021–23`) | OOS (`2024–26`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Blind Dip Close (`dip`)** · `SL = PB_Low` · `3R` | 645 | 27.0% | **−0.11%** | −0.10R | 0.92 | −0.11% | −0.11% |
| 2 | **Intraday Prev-High Break (`high_break`)** · `SL = PB_Low − 0.5 ATR` · `3R` | 550 | 28.4% | **+0.38%** | +0.04R | 1.09 | +0.75% | +0.04% |
| 3 | **Turn Candle (`turn`)** · `SL = PB_Low − 0.5 ATR` · `3R` | 393 | 31.8% | **+1.23%** | +0.21R | 1.34 | +2.51% | +0.07% |
| 4 | **Turn Candle (`turn`)** · `SL = Breakout Bar Low` · `3R` | 384 | 33.6% | **+1.98%** | +0.23R | 1.48 | +4.04% | +0.11% |
| 5 | **Turn Candle (`turn`)** · `SL = Entry − 2.0 ATR` · `3R` _(Base)_ | 392 | 37.8% | **+3.07%** | +0.40R | **1.68** | +5.14% | **+1.17%** |
| 6 | **Turn (`k=2,3`) + `Brk RVOL >= 1.5x`** · `SL = Entry − 2.0 ATR` · `3R` | 339 | 37.8% | **+3.26%** | +0.41R | **1.72** | +5.67% | **+1.13%** |
| 7 | **Turn (`k=2,3`) + `52W High`** · `SL = Entry − 2.0 ATR` · `3R` | 251 | 40.6% | **+4.14%** | +0.53R | **1.92** | +5.92% | **+2.46%** |
| 8 | **Turn (`k=2,3`) + `52W High` + `Brk RVOL >= 1.5x`** · `SL = 2 ATR` · `3R` | 218 | 40.8% | **+4.35%** | +0.54R | **1.96** | +6.66% | **+2.21%** |
| 9 | **Turn (`k=2,3`) + `52W High` + `Brk RVOL >= 2.0x`** · `SL = 2 ATR` · `3R` | 187 | 42.8% | **+4.99%** | +0.62R | **2.11** | +7.55% | **+2.56%** |

### 3.1 Candle `+2` vs Candle `+3` & Year-by-Year Breakdown (Variant #8: `Turn + 52W + BrkRVOL >= 1.5x`)

- **By Pullback Candle Number:**
  - **Candle `+2` (1 red pullback bar → turn on 2nd bar):** `n = 139` · `win = 44.6%` · **`+5.67%` net (`+0.71R`)**
  - **Candle `+3` (2 red pullback bars → turn on 3rd bar, e.g. `WOCKPHARMA`):** `n = 79` · `win = 34.2%` · **`+2.03%` net (`+0.24R`)**
- **Year-by-Year Regime Stability (5 of 6 years positive, near-flat in 2025 smallcap drawdown):**
  - `2021`: `n = 35` · `win = 45.7%` · **`+5.61%` (`+0.74R`)**
  - `2022`: `n = 18` · `win = 33.3%` · **`+0.54%` (`+0.13R`)**
  - `2023`: `n = 52` · `win = 55.8%` · **`+9.48%` (`+1.15R`)**
  - `2024`: `n = 61` · `win = 37.7%` · **`+3.20%` (`+0.48R`)**
  - `2025`: `n = 17` · `win = 23.5%` · **`−0.31%` (`−0.17R`)**
  - `2026`: `n = 35` · `win = 31.4%` · **`+1.70%` (`+0.10R`)** _(plus 3 active open setups at the `2026-12-04` cutoff: `ALICON`, `DYNAMATECH`, and `WOCKPHARMA @ ₹2,403.30`)_

> **Right-censoring note near cutoff:** Because `+3R` winners take a median of ~17 sessions while `−1R` stops resolve faster (~6–8 sessions), the final weeks before the dataset cutoff (`2026-12-04`) naturally show quick stops in `closed` while ongoing multi-week movers (`ALICON +10.6% MFE`, `DYNAMATECH`, `WOCKPHARMA`) remain in `active`. `pullback_backtest.py` separates `closed` from `active` explicitly rather than peeking ahead or dropping active setups.

---

## 4. Using the Backtest Engine & Optimization PDF Report (`pullback_backtest.py` / `pullback_backtest_pdf.py`)

Every backtest run automatically builds a Landscape-A4 **Optimization & Trade Register PDF Report** (`--pdf-out pullback_backtest_report.pdf`, disable with `--no-pdf`) containing:
1. **Portfolio KPIs & Accuracy Dashboard** — Win Rate, Break-Even Win Rate, Edge over BE, Net Expectancy (`%` & `R`), Payoff Ratio, Profit Factor, TP Hit%, SL Hit%, Sharpe, Sortino, Skewness, Kurtosis, Streaks, Fixed-Sizing P&L, and a 5-slot Compounded Portfolio Equity & Drawdown curve.
2. **Exact Bar-by-Bar Optimization Grids** — 9-row Entry × Stop × Conviction Ablation Matrix, Take-Profit (`TP`) sweep (`1.0R..5.0R`, `+6%..+25%`, Swing High, EMA10 Trail, Time Hold), Stop-Loss (`SL`) sweep (`1.0x..3.0x ATR14`, `PB_Low`, `PB_Low - 0.5x/1.0x ATR`, `Brk_Low`, `26W - 3%`), Breakeven stop sensitivity, and Pullback Candle-Window timing sweep.
3. **Entry Filter Threshold Toolkit** — Multi-slice optimization tables across Candle `+2` vs `+3`, Turn Candle `CLV`, Pullback Depth in `ATR14`, 26W Undercut `%`, Pullback Volume Dry-Up, Breakout `RVOL`, `52W High` proximity, `ATR%` volatility, and Market-Cap tiers.
4. **Temporal Stability, Excursions & Complete Trade Register** — Year-by-Year (`IS <= 2023` vs `OOS >= 2024`), Monthly P&L chart, Exit-Reason & Holding-Period breakdowns, `+1d..+20d` forward returns, MFE/MAE quantiles (`%` & `R`), Active/Open setups at cutoff, Top Winners/Losers, Symbol Leaderboard, and the **100% Complete Chronological Trade Register** (Breakout Date, Entry Date, Symbol, Bar, 26W Level, Entry, SL, SL%, TP, TP%, Planned RR, Exit Date, Exit, Reason, Days, Net%, R, Net Rs, MFE%, MAE%, CLV, ATR Depth, PB Vol, RVOL, 52W).

```bash
# 1. Inspect every 26W breakout cycle & bar-by-bar pullback decision on WOCKPHARMA
python pullback_backtest.py --data-dir /tmp/eod2_data/daily --explain WOCKPHARMA

# 2. Run full backtest + automatically generate optimization PDF report (pullback_backtest_report.pdf)
python pullback_backtest.py --data-dir /tmp/eod2_data/daily --compare-matrix --pdf-out pullback_backtest_report.pdf

# 3. Run high-conviction filter (Turn on candle 2 or 3 + 52W + Brk RVOL >= 1.5x) + export CSV & PDF
python pullback_backtest.py --data-dir /tmp/eod2_data/daily --require-52w --min-brk-rvol 1.5 \
  --csv-out pullback_backtest_trades.csv --pdf-out pullback_52w_rvol15_report.pdf

# 4. Rebuild PDF standalone from any exported trades CSV
python pullback_backtest_pdf.py pullback_backtest_trades.csv pullback_backtest_report.pdf

# 5. Quick sanity check on specific symbols via Yahoo Finance (also writes PDF report)
python pullback_backtest.py --source yahoo --symbols WOCKPHARMA,DRREDDY,CIPLA,DIVISLAB

# 6. Run the automated verification suite
pytest test_pullback_backtest.py -v
```

