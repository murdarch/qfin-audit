"""SEC EDGAR XBRL `filed` date vs fiscal `end` date point-in-time utility (G3)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def align_sec_xbrl_series(
    facts_json: dict,
    concept: str = "StockholdersEquity",
    taxonomy: str = "us-gaap",
    unit: str = "USD",
    trading_index: pd.DatetimeIndex | None = None,
    use_filed_date: bool = True,
) -> pd.Series:
    """Extract a 10-Q/10-K fundamental series indexed by SEC `filed` calendar date vs fiscal `end` date.

    Note: SEC EDGAR `companyfacts` provides calendar dates (`YYYY-MM-DD`) in `filed`, not intraday
    acceptance timestamps; for causal daily-bar trading (`use_filed_date=True`), a filing dated `d`
    is treated as known at the close of `d` (actionable next day) and an amendment to an OLDER
    fiscal period (`end_amend < max_end_seen_so_far`) NEVER overwrites an already-filed NEWER
    fiscal period (`end_amend >= max_end_seen_so_far` required to advance current fundamental state!).
    """
    entries = (
        facts_json.get("facts", {})
        .get(taxonomy, {})
        .get(concept, {})
        .get("units", {})
        .get(unit, [])
    )
    rows = []
    for item in entries:
        form = str(item.get("form", ""))
        if not (form.startswith("10-Q") or form.startswith("10-K")):
            continue
        end_str = item.get("end")
        filed_str = item.get("filed")
        val = item.get("val")
        if end_str is None or filed_str is None or val is None:
            continue
        rows.append(
            {
                "end": pd.Timestamp(end_str),
                "filed": pd.Timestamp(filed_str),
                "val": float(val),
            }
        )
    if not rows:
        return pd.Series(dtype=float, index=trading_index if trading_index is not None else pd.DatetimeIndex([]))

    df = pd.DataFrame(rows)
    if use_filed_date:
        # Sort chronologically by (filed, end) and maintain running latest fiscal `end` so a late 10-Q/A
        # for Q1 filed after Q2's 10-Q never clobbers Q2's newer fundamental value!
        df = df.sort_values(["filed", "end"]).reset_index(drop=True)
        pit_dates: list[pd.Timestamp] = []
        pit_vals: list[float] = []
        max_end_seen: pd.Timestamp | None = None
        for _, r in df.iterrows():
            r_end = r["end"]
            r_filed = r["filed"]
            r_val = float(r["val"])
            if max_end_seen is None or r_end >= max_end_seen:
                max_end_seen = r_end
                if pit_dates and pit_dates[-1] == r_filed:
                    pit_vals[-1] = r_val
                else:
                    pit_dates.append(r_filed)
                    pit_vals.append(r_val)
        s = pd.Series(pit_vals, index=pd.DatetimeIndex(pit_dates))
    else:
        df = df.sort_values(["end", "filed"]).drop_duplicates(subset=["end"], keep="last")
        s = df.set_index("end")["val"]

    if trading_index is not None:
        union_idx = trading_index.union(s.index).sort_values()
        s = s.reindex(union_idx).ffill().reindex(trading_index)
    return s


def summarize_sec_filing_lag_days(facts_path: Path, concept: str = "StockholdersEquity") -> dict:
    """Compute illustrative calendar-day lag between fiscal `end` and SEC `filed` dates."""
    data = json.loads(facts_path.read_text())
    entries = (
        data.get("facts", {})
        .get("us-gaap", {})
        .get(concept, {})
        .get("units", {})
        .get("USD", [])
    )
    lags = []
    for item in entries:
        form = str(item.get("form", ""))
        if form in ("10-Q", "10-K") and "end" in item and "filed" in item:
            lag = (pd.Timestamp(item["filed"]) - pd.Timestamp(item["end"])).days
            if 0 <= lag <= 180:
                lags.append(int(lag))
    if not lags:
        return {"count": 0, "median_lag_days": 0.0, "p90_lag_days": 0.0}
    s = pd.Series(lags, dtype=float)
    return {
        "count": len(lags),
        "median_lag_days": round(float(s.median()), 1),
        "p90_lag_days": round(float(s.quantile(0.90)), 1),
    }
