"""
Merge Open-Meteo recent rainfall into the main NASA POWER CSV for a specific date.

Open-Meteo precip takes precedence for the target date (NASA POWER / MERRA-2 has a
publication lag), but the NASA temperature columns are preserved. The previous
implementation deleted the NASA rows and replaced them with precip-only rows, which
silently nulled ``tmax_c``/``tmin_c`` for every merged date.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(os.getenv("AABHAS_ROOT", Path(__file__).resolve().parents[2])).resolve()
NASA_FILE = ROOT / "system" / "data" / "raw" / "rainfall" / "weather_station_daily.csv"
OM_FILE = ROOT / "system" / "data" / "raw" / "openmeteo" / "era5land_station_daily.csv"

VALUE_COLS = ["precip_mm", "tmax_c", "tmin_c", "tmean_c"]


def merge_range(start_date: str, end_date: str) -> int:
    """Merge Open-Meteo rainfall into the NASA POWER CSV across [start_date, end_date]."""
    start_iso = date.fromisoformat(start_date).isoformat()
    end_iso = date.fromisoformat(end_date).isoformat()
    if start_iso > end_iso:
        raise ValueError(f"start ({start_iso}) must be <= end ({end_iso})")

    if not OM_FILE.exists():
        print(f"No Open-Meteo file at {OM_FILE}, skipping merge")
        return 0

    nasa = pd.read_csv(NASA_FILE, parse_dates=["date"])
    om = pd.read_csv(OM_FILE, parse_dates=["date"])

    om_mask = (om["date"] >= start_iso) & (om["date"] <= end_iso)
    om_target = om.loc[om_mask, ["station_id", "date", "precip_mm"]].copy()
    if om_target.empty:
        print(f"No Open-Meteo data for {start_iso}..{end_iso}, skipping merge")
        return 0
    om_target = om_target.drop_duplicates(subset=["station_id", "date"], keep="last")
    om_target = om_target.rename(columns={"precip_mm": "om_precip_mm"})

    print(f"Open-Meteo rows for {start_iso}..{end_iso}: {len(om_target)}")
    print(f"  Precip non-null: {om_target['om_precip_mm'].notna().sum()} / {len(om_target)}")

    nasa = nasa.drop_duplicates(subset=["station_id", "date"], keep="last")

    merged = nasa.merge(om_target, on=["station_id", "date"], how="outer")
    used_om = merged["om_precip_mm"].notna()
    merged.loc[used_om, "precip_mm"] = merged.loc[used_om, "om_precip_mm"]
    merged.loc[used_om, "source"] = "Open-Meteo ERA5-Land (precip) + NASA POWER (temp)"
    merged.loc[~used_om & merged["source"].isna(), "source"] = "Open-Meteo ERA5-Land"
    merged = merged.drop(columns=["om_precip_mm"])
    merged = merged.sort_values(["station_id", "date"]).reset_index(drop=True)

    # NASA POWER publishes temperature with a ~3-day lag. When target dates have
    # no temperature yet, carry each station's last observed value forward so the
    # live feature row keeps defined tmax/tmin instead of nulls.
    target_rows = (merged["date"] >= start_iso) & (merged["date"] <= end_iso)
    filled = 0
    if target_rows.any():
        for col in ("tmax_c", "tmin_c", "tmean_c"):
            missing = target_rows & merged[col].isna()
            if not missing.any():
                continue
            ffilled = merged.groupby("station_id")[col].ffill()
            merged.loc[missing, col] = ffilled.loc[missing]
            filled += int(missing.sum())
        if filled:
            print(f"  carried temperature forward for {filled} station-column(s)")

    verify = merged[(merged["date"] >= start_iso) & (merged["date"] <= end_iso)]
    print(f"Merged {start_iso}..{end_iso} ({len(verify)} rows):")
    print(f"  Precip non-null: {verify['precip_mm'].notna().sum()} / {len(verify)}")
    print(f"  Precip sum: {verify['precip_mm'].sum():.2f} mm")
    print(f"  tmax non-null: {verify['tmax_c'].notna().sum()} / {len(verify)}")

    merged.to_csv(NASA_FILE, index=False)
    print(f"Written {NASA_FILE}: {len(merged):,} rows")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge Open-Meteo rainfall into main CSV")
    ap.add_argument("--date", help="Single target date (YYYY-MM-DD)")
    ap.add_argument("--start", help="Start date (YYYY-MM-DD)")
    ap.add_argument("--end", help="End date (YYYY-MM-DD)")
    args = ap.parse_args()

    if args.date:
        start_str = end_str = args.date
    elif args.start and args.end:
        start_str, end_str = args.start, args.end
    else:
        ap.error("Provide either --date or both --start and --end")

    return merge_range(start_str, end_str)


if __name__ == "__main__":
    sys.exit(main())
