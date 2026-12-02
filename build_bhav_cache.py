#!/usr/bin/env python3
"""
Build a per-symbol daily-bar cache from NSE bhavcopy for the BTST backtest.

NSE publishes one CSV per trading day (sec_bhavdata_full_<DDMMYYYY>.csv) with
every equity's OHLCV. The backtest engine (btst_backtest.py) consumes a cache
of per-symbol daily CSVs (datetime,open,high,low,close,volume) for fast
point-in-time replay.

Why two-phase: opening ~2600 output files at once exhausts the file-descriptor
limit (OSError: [Errno 24] Too many open files). So we first stream every
source row into ONE long CSV, then split it back into per-symbol files in
bounded chunks.

The mirror we use (tilak999/NSE-Data-bank) has 2 truncated source rows, so
reads use on_bad_lines='skip'.

    python build_bhav_cache.py \
        --archive /tmp/nse_extract/NSE-Data-Bank-main/data \
        --universe universe.csv \
        --out-dir btst_data
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from datetime import datetime

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def build_cache(archive_dir: str, universe_file: str, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)

    # Universe of symbols we care about (avoids writing thousands of files
    # for names that never produce a setup in this repo's universe).
    uni = pd.read_csv(universe_file)
    want = set(uni.symbol.astype(str).str.strip().str.upper())
    print(f"universe: {len(want):,} symbols")

    files = sorted(glob.glob(os.path.join(archive_dir, "sec_bhavdata_full_*.csv")))
    print(f"bhavcopy files: {len(files):,}")

    # ---- Phase 1: stream every source row into one long CSV ----
    long_path = os.path.join(out_dir, "_all_rows.csv")
    out_cols = ["datetime", "symbol", "open", "high", "low", "close", "volume"]
    n_files = n_rows = 0
    with open(long_path, "w", newline="") as fout:
        fout.write(",".join(out_cols) + "\n")
        for fp in files:
            try:
                df = pd.read_csv(fp, dtype=str, on_bad_lines="skip")
            except Exception as e:
                print(f"  skip {os.path.basename(fp)}: {e}")
                continue
            n_files += 1
            if df.empty:
                continue
            df.columns = [c.strip() for c in df.columns]
            df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
            if df.empty:
                continue
            df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip().str.upper()
            df = df[df["SYMBOL"].isin(want)]
            if df.empty:
                continue
            # date is DD-Mon-YYYY with leading spaces
            dt = pd.to_datetime(df["DATE1"].astype(str).str.strip(),
                                format="%d-%b-%Y", errors="coerce")
            df = df.assign(_dt=dt, _sym=df["SYMBOL"])
            for _, r in df.iterrows():
                if pd.isna(r["_dt"]):
                    continue
                try:
                    vals = [
                        r["_dt"].strftime("%Y-%m-%d"), r["_sym"],
                        float(r["OPEN_PRICE"]), float(r["HIGH_PRICE"]),
                        float(r["LOW_PRICE"]), float(r["CLOSE_PRICE"]),
                        float(r["TTL_TRD_QNTY"]),
                    ]
                except (TypeError, ValueError):
                    continue
                fout.write(",".join(str(v) for v in vals) + "\n")
                n_rows += 1
        print(f"phase 1: streamed {n_rows:,} rows from {n_files:,} files")

    # ---- Phase 2: split into per-symbol CSVs ----
    # Read the whole long CSV once and group by symbol. A per-chunk groupby
    # would OVERWRITE each symbol's CSV every time the symbol reappeared in a
    # later chunk, silently keeping only the last chunk's rows.
    all_rows = pd.read_csv(long_path, dtype={"symbol": str})
    all_rows["symbol"] = all_rows["symbol"].astype(str).str.upper()
    written_set: set[str] = set()
    for sym, g in all_rows.groupby("symbol", sort=False):
        written_set.add(sym)
        g = (g.sort_values("datetime")
             .drop_duplicates(subset=["datetime"], keep="last")
             .reset_index(drop=True))
        g.to_csv(os.path.join(out_dir, f"{sym}.csv"), index=False,
                 columns=out_cols)
    os.remove(long_path)
    print(f"phase 2: wrote {len(written_set):,} per-symbol CSVs to {out_dir}")
    return {"files": n_files, "rows": n_rows, "symbols": len(written_set)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", required=True,
                    help="directory containing sec_bhavdata_full_*.csv")
    ap.add_argument("--universe", default="universe.csv")
    ap.add_argument("--out-dir", default="btst_data")
    args = ap.parse_args()
    t0 = datetime.now()
    res = build_cache(args.archive, args.universe, args.out_dir)
    print(f"done in {(datetime.now() - t0).total_seconds():.0f}s "
          f"({res['files']:,} files, {res['rows']:,} rows, "
          f"{res['symbols']:,} symbols)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
