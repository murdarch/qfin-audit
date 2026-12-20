#!/usr/bin/env python3
"""Phase 2 Executable Audit Sweep: Do Vision LLMs Actually Read Charts?.

Audits published visual candlestick & technical-indicator VLM/LLM trading architectures
(`QuantAgent` / `QuantHarness` arXiv:2509.09995, `MultiScale_VLM` arXiv:2604.12659,
`VISTA_CoT` arXiv:2505.18570) and controlled ablations (`+ColorVol`, `+AllowHold`,
`Indicators_Only`, `Charts_Only`, plus 0-LLM deterministic `MACD`, `SMA20+RSI`, and
`Donchian-20` baselines) across:

- Panel A1 (`4h` Paper-Native Intraday Multi-Asset Panel, strict post-weight OOS `2026-Q4`):
  `SPY` (`SPX`), `QQQ`, `BTC-USD`, `CL=F` (`60` bars/asset, `t > 2026-08-27`, `K=3` seeds,
  evaluated on BOTH `Qwen3.8-Flash-Next` and `gemma-4-26b`).
- Panel A2 (`1h` High-Frequency Intraday Multi-Asset Panel, strict post-weight OOS `2026-Q4`):
  `SPY`, `QQQ`, `BTC-USD`, `CL=F` (`60` bars/asset, `t > 2026-08-27`, `Qwen3.8-Flash-Next`),
  measuring 1-hour turnover amplification and annualized intraday compute-drag bps.
- Panel B1 (`1d` 12-Stock Stratified Daily Equity Panel, `2024-Q1` In-Cutoff `G1` Unmasked vs
  `G2` `100.0`-Rebased Price/Date Chart Masking + `G3` `Next-Day MOO` `10 bps` Self-Financing Ledger):
  `NVDA`, `META`, `AMZN`, `LLY`, `CAT`, `JPM`, `XOM`, `WMT`, `INTC`, `PYPL`, `PFE`, `NKE`
  (`40` trading days/stock) — testing whether visual VLMs recognize nominal `$800-$900` price levels
  or 2024 axis timestamps when reading unmasked charts!
- Panel B2 (`1d` 12-Stock Stratified Daily Equity Panel, `2026-Q4` Strict Post-Weight OOS `G4`):
  Same 12-stock stratified universe strictly after both models' HF weight commits (`40` trading days/stock),
  evaluated on BOTH `Qwen3.8-Flash-Next` and `gemma-4-26b`.

Supports `--reproduce-only` (`<2s`, zero network, recomputes all metrics, directional accuracies,
flip rates, zero-leak checks, and compute-drag tables directly from `artifacts/phase2_visual_receipts.jsonl`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import math
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from qfin_audit_llm.data_feed import compute_technical_indicators
from qfin_audit_llm.llm_client import DecisionTelemetry, MeteredVLLMClient
from qfin_audit_llm.masking import ENTITY_PROFILES, rebase_ohlcv_panel
from qfin_audit_llm.metrics import (
    FRONTIER_API_TIER,
    GEMMA4_26B_OPENROUTER_ACTUAL_TIER,
    QWEN38_OPENROUTER_ACTUAL_TIER,
    TokenPriceTier,
    apply_daily_compute_drag,
    build_adjusted_ohlc_returns,
    compute_metrics,
    simulate_multi_asset,
)
from qfin_audit_llm.visual_agents import (
    BarSnapshot,
    compute_classical_ta_signals,
    run_visual_arm,
)

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
ARTIFACTS_DIR = ROOT / "artifacts"
RECEIPTS_PATH = ARTIFACTS_DIR / "phase2_visual_receipts.jsonl"
RECEIPTS_GZ_PATH = ARTIFACTS_DIR / "phase2_visual_receipts.jsonl.gz"
SUMMARY_PATH = ARTIFACTS_DIR / "phase2_visual_summary.json"

ALL_ARMS = (
    "QuantAgent_Exact",
    "QuantAgent_ColorVol",
    "QuantAgent_AllowHold",
    "Indicators_Only",
    "Charts_Only",
    "MultiScale_VLM",
    "VISTA_CoT",
)

INTRADAY_ASSETS = ("SPY", "QQQ", "BTC", "CL")
DAILY_12_STOCKS = ("NVDA", "META", "AMZN", "LLY", "CAT", "JPM", "XOM", "WMT", "INTC", "PYPL", "PFE", "NKE")

# Intraday venue-calendar & elapsed-time annualization policy:
# - Notice `fetch_phase2_data.py` aggregates `4h` bars via UTC-anchored `resample("4h", closed="left", label="left")`.
#   For US regular-session equities (`09:30–16:00 America/New_York`), UTC `4h` bin counts change seasonally with DST:
#     * During EDT (UTC-4, March–November): `13:30–20:00 UTC` spans **2** UTC `4h` bins (`12:00`, `16:00` UTC).
#     * During EST (UTC-5, November–March): `14:30–21:00 UTC` spans **3** UTC `4h` bins (`12:00`, `16:00`, `20:00` UTC),
#       except 13:00 ET early-close sessions (`14:30–18:00 UTC`), which span **2** bins (`12:00`, `16:00` UTC).
#   Across the 3 complete calendar years in `p2_daily_SPY.csv` (`2023–2025`: `250`, `252`, `250` NYSE sessions),
#   full-year regular trading time averages `1,621.3333` regular hours/yr (`~585.3` UTC `4h` bins/yr, `~1,746.7` `1h` bins/yr).
# - Because an evaluated 60-bar intraday slice inside EST (such as `2026-11-18 16:00 -> 2026-12-17 20:00 UTC`) spans
#   ~20 NYSE sessions (`128.0` regular NYSE hours = `0.078947` trading years, `eff_ppy = 760.00`), whereas an EDT 60-bar
#   slice would span ~30 NYSE sessions (`195.0` regular hours = `0.12027` trading years, `eff_ppy = 498.88`), applying
#   ANY static constant (`504`, `585`, or `756`) across seasons misstates either EST or EDT sample horizon!
# - We therefore compute exact `elapsed_years` directly from the evaluated return index timestamps:
#   1. US regular-session equities (`SPY`, `QQQ`): exact overlap of each executed UTC `[bar_start, bar_start + Δ]` bin with
#      that date's NYSE regular session (`09:30–13:00 ET` on early-close dates; `09:30–16:00 ET` otherwise), divided by
#      the empirical `2023–2025` NYSE regular-hours/year baseline derived from `p2_daily_SPY.csv` (`1,621.3333` hrs/yr).
#   2. 24/7 crypto (`BTC-USD`): exact active bar duration (`n_bars * Δ_hours`) divided by `365.25 * 24 = 8,766.0` hrs/yr.
#   3. CME NYMEX Globex futures (`CL=F`): exact active bar duration (`n_bars * Δ_hours`) divided by the empirical annualized
#      active Globex trading hours observed in `p2_CL_{tf}.csv` (`252 * 23 = 5,796.0` active `1h`-bin hrs/yr; `252 * 6 * 4 = 6,048.0`
#      active `4h`-bin hrs/yr, i.e., `1,512.0` `4h` bars/yr and `5,796.0` `1h` bars/yr).

PERIODS_PER_YEAR = {
    "1d": 252.0,
}


def is_nyse_early_close_date(dt: pd.Timestamp) -> bool:
    """Standard NYSE 13:00 ET scheduled early-close sessions (July 3 weekday, Black Friday, Dec 24 weekday)."""
    if dt.month == 7 and dt.day == 3 and dt.weekday() < 5:
        return True
    if dt.month == 12 and dt.day == 24 and dt.weekday() < 5:
        return True
    if dt.month == 11 and dt.weekday() == 4 and 23 <= dt.day <= 29:
        return True
    return False


def compute_empirical_nyse_regular_hours_per_year(daily_spy_df: pd.DataFrame) -> float:
    """Derive empirical full-year NYSE regular trading hours/year from complete calendar years in `p2_daily_SPY.csv`."""
    dts = pd.to_datetime(daily_spy_df["date"])
    years_present = sorted(dts.dt.year.unique().tolist())
    # Use complete calendar years (exclude partial current year at end of file)
    complete_years = [
        y for y in years_present if int((dts.dt.year == y).sum()) >= 245
    ]
    if not complete_years:
        return 252.0 * 6.5
    totals = []
    for y in complete_years:
        sub = dts[dts.dt.year == y]
        h_y = sum(3.5 if is_nyse_early_close_date(pd.Timestamp(x)) else 6.5 for x in sub)
        totals.append(h_y)
    return float(np.mean(totals))


def nyse_session_close_utc(d_ny: str) -> pd.Timestamp:
    c_str = "13:00:00" if is_nyse_early_close_date(pd.Timestamp(d_ny)) else "16:00:00"
    return pd.Timestamp(f"{d_ny} {c_str}", tz="America/New_York").tz_convert("UTC")


def resolve_equity_bar_price_endpoints_utc(
    ts_str: str,
    tf: str,
    constituent_1h_utc_sorted: pd.DatetimeIndex,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return exact `(bar_open_utc, bar_close_utc)` of a `1h` or `4h` equity bar from its constituent `1h` candles.

    Because `fetch_phase2_data.py` resamples native Yahoo `:30`-aligned `1h` equity candles into UTC `4h`
    buckets by start timestamp (`resample("4h", closed="left", label="left")`), an EST `20:00 UTC` bucket
    contains only the native `20:30–21:00 UTC` half-hour candle (actual price footprint `20:30 -> 21:00 UTC`,
    not `20:00 -> 21:00 UTC`). Resolving exact constituent `1h` endpoints eliminates nominal-bin edge drift.
    """
    t_lbl = pd.Timestamp(ts_str, tz="UTC")
    if tf == "1h":
        d_ny = t_lbl.tz_convert("America/New_York").strftime("%Y-%m-%d")
        return t_lbl, min(t_lbl + pd.Timedelta(hours=1), nyse_session_close_utc(d_ny))
    members = constituent_1h_utc_sorted[
        (constituent_1h_utc_sorted >= t_lbl) & (constituent_1h_utc_sorted < t_lbl + pd.Timedelta(hours=4))
    ]
    if len(members) == 0:
        raise ValueError(f"No constituent 1h bars found in [{t_lbl}, {t_lbl + pd.Timedelta(hours=4)})")
    t_open = members[0]
    last_m = members[-1]
    d_ny = last_m.tz_convert("America/New_York").strftime("%Y-%m-%d")
    return t_open, min(last_m + pd.Timedelta(hours=1), nyse_session_close_utc(d_ny))


def integrate_nyse_regular_hours_between(
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    nyse_trading_dates: set[str],
) -> float:
    """Integrate continuous NYSE regular-session trading hours (`09:30–13:00 ET` on scheduled early closes,
    `09:30–16:00 ET` otherwise) between actual execution start `start_utc` and terminal mark `end_utc`.

    Integrating the venue calendar across `[start_utc, end_utc]` (rather than summing observed `1h` row counts)
    correctly includes unquoted held-position intervals such as Black Friday `2026-11-27 17:30–18:00 UTC`
    when positions remain open through the `13:00 ET` close.
    """
    if end_utc <= start_utc:
        return 0.0
    import datetime as _dt

    d0: _dt.date = start_utc.tz_convert("America/New_York").date()
    d1: _dt.date = end_utc.tz_convert("America/New_York").date()
    tot = 0.0
    cur = d0
    one_day = _dt.timedelta(days=1)
    while cur <= d1:
        d_str = cur.isoformat()
        if d_str in nyse_trading_dates:
            s_open = pd.Timestamp(f"{d_str} 09:30:00", tz="America/New_York").tz_convert("UTC")
            s_close = nyse_session_close_utc(d_str)
            ov0 = max(start_utc, s_open)
            ov1 = min(end_utc, s_close)
            if ov1 > ov0:
                tot += (ov1 - ov0).total_seconds() / 3600.0
        cur += one_day
    return tot


def compute_intraday_elapsed_years(
    bar_timestamps_utc: list[str],
    sym: str,
    tf: str,
    nyse_regular_hours_per_year: float,
    *,
    exec_clock: str = "next_open",
    prior_bar_timestamp_utc: str | None = None,
    constituent_1h_utc_sorted: pd.DatetimeIndex | None = None,
    nyse_trading_dates: set[str] | None = None,
) -> tuple[float, float, float, str, str]:
    """Return `(elapsed_years, effective_periods_per_year, regular_or_active_hours_elapsed, first_exec_utc, terminal_mark_utc)`
    for an executed intraday return sequence.

    For US equities (`SPY`, `QQQ`) when `constituent_1h_utc_sorted` and `nyse_trading_dates` are provided:
    - `next_open`: position fills at `Open` of `bar_timestamps_utc[0]` (its first constituent `1h` start, e.g.
      `2026-11-18 20:30:00 UTC` for `4h` bin `2026-11-18 20:00:00`) and marks to `Close` of `bar_timestamps_utc[-1]`
      (`2026-12-17 21:00:00 UTC`), spanning `127.5` regular NYSE hours (`0.078639` trading years, `eff_ppy = 762.98`).
    - `close_lag1` (`signal_close_fill`) & `close_lag2` & `same_close`: position fills at `Close` of `prior_bar_timestamp_utc`
      (if provided; else `Open` of `bar_timestamps_utc[0]`) and marks to `Close` of `bar_timestamps_utc[-1]`.
    """
    n = len(bar_timestamps_utc)
    if n == 0:
        return 0.0, 0.0, 0.0, "", ""
    width_h = 4.0 if tf == "4h" else 1.0
    width = pd.Timedelta(hours=width_h)

    if sym in ("SPY", "QQQ"):
        if constituent_1h_utc_sorted is not None and nyse_trading_dates is not None:
            if exec_clock == "next_open" or prior_bar_timestamp_utc is None:
                start_utc, _ = resolve_equity_bar_price_endpoints_utc(
                    bar_timestamps_utc[0], tf, constituent_1h_utc_sorted
                )
            else:
                _, start_utc = resolve_equity_bar_price_endpoints_utc(
                    prior_bar_timestamp_utc, tf, constituent_1h_utc_sorted
                )
            _, end_utc = resolve_equity_bar_price_endpoints_utc(
                bar_timestamps_utc[-1], tf, constituent_1h_utc_sorted
            )
            reg_h = integrate_nyse_regular_hours_between(start_utc, end_utc, nyse_trading_dates)
            elapsed_yrs = reg_h / float(nyse_regular_hours_per_year)
            eff_ppy = (n / elapsed_yrs) if elapsed_yrs > 0 else 0.0
            return (
                elapsed_yrs,
                eff_ppy,
                reg_h,
                start_utc.strftime("%Y-%m-%d %H:%M:%S"),
                end_utc.strftime("%Y-%m-%d %H:%M:%S"),
            )

        # Fallback nominal-bin overlap when raw 1h index is omitted in isolated synthetic unit tests
        reg_h = 0.0
        for ts_s in bar_timestamps_utc:
            t0_utc = pd.Timestamp(ts_s, tz="UTC")
            t1_utc = t0_utc + width
            d_str = t0_utc.tz_convert("America/New_York").strftime("%Y-%m-%d")
            s_open = pd.Timestamp(f"{d_str} 09:30:00", tz="America/New_York").tz_convert("UTC")
            s_close = nyse_session_close_utc(d_str)
            reg_h += max(0.0, (min(t1_utc, s_close) - max(t0_utc, s_open)).total_seconds() / 3600.0)
        elapsed_yrs = reg_h / float(nyse_regular_hours_per_year)
        eff_ppy = (n / elapsed_yrs) if elapsed_yrs > 0 else 0.0
        return elapsed_yrs, eff_ppy, reg_h, str(bar_timestamps_utc[0]), str(bar_timestamps_utc[-1])

    t0_s = str(bar_timestamps_utc[0])
    t1_s = (pd.Timestamp(bar_timestamps_utc[-1], tz="UTC") + width).strftime("%Y-%m-%d %H:%M:%S")
    if sym == "BTC":
        active_h = n * width_h
        elapsed_yrs = active_h / (365.25 * 24.0)
        eff_ppy = n / elapsed_yrs
        return elapsed_yrs, eff_ppy, active_h, t0_s, t1_s

    if sym == "CL":
        # CME NYMEX Globex: 23 active 1h bins/session (6 UTC 4h bins/session) across 252 sessions/yr
        active_h = n * width_h
        ann_bins = (252.0 * 6.0) if tf == "4h" else (252.0 * 23.0)
        elapsed_yrs = n / ann_bins
        eff_ppy = ann_bins
        return elapsed_yrs, eff_ppy, active_h, t0_s, t1_s

    raise ValueError(f"Unknown intraday symbol for calendar horizon: {sym}")


def verify_manifest_file(root: Path, manifest_rel: str) -> None:
    """Strictly verify every file listed in `manifest_rel` against its pinned SHA-256 checksum (fail closed)."""
    import hashlib

    mpath = root / manifest_rel
    if not mpath.exists():
        raise FileNotFoundError(f"Missing pinned manifest: {mpath}")
    manifest = json.loads(mpath.read_text())
    mismatches = []
    for entry in manifest.get("files", []):
        fp = root / entry["file"]
        if not fp.exists():
            mismatches.append(f"{entry['file']}: MISSING")
        else:
            got = hashlib.sha256(fp.read_bytes()).hexdigest()
            if got != entry["sha256"]:
                mismatches.append(f"{entry['file']}: expected {entry['sha256']}, got {got}")
    if mismatches:
        raise ValueError(f"Manifest SHA-256 verification failed for {mpath}:\n  " + "\n  ".join(mismatches))


class SeriesStore:
    """Offline loader for all SHA-256-verified Phase 2 CSVs (0 network calls, fail-closed manifest check)."""

    def __init__(self, root: Path = ROOT, verify_manifest: bool = True) -> None:
        self.root = root
        self.raw_dir = root / "data" / "raw"
        if verify_manifest:
            verify_manifest_file(self.root, "data/manifest_phase2.json")
        self.daily_raw: dict[str, pd.DataFrame] = {}
        self.daily_unmasked_ind: dict[str, pd.DataFrame] = {}
        self.intraday_ind: dict[tuple[str, str], pd.DataFrame] = {}

        for sym in (*DAILY_12_STOCKS, "SPY", "QQQ", "IRX"):
            p = self.raw_dir / f"p2_daily_{sym}.csv"
            df = pd.read_csv(p).sort_values("date").reset_index(drop=True)
            self.daily_raw[sym] = df
            if sym != "IRX":
                # Use split-adjusted OHLC so stock splits (e.g. NVDA 10:1 June 2024) have zero artificial chart gap
                ratio = df["adj_close"].astype(float) / df["close"].astype(float)
                adj_df = pd.DataFrame(
                    {
                        "date": df["date"],
                        "real_date": df["date"],
                        "open": df["open"].astype(float) * ratio,
                        "high": df["high"].astype(float) * ratio,
                        "low": df["low"].astype(float) * ratio,
                        "close": df["adj_close"].astype(float),
                        "adj_close": df["adj_close"].astype(float),
                        "volume": df["volume"].astype(float),
                    }
                )
                self.daily_unmasked_ind[sym] = compute_technical_indicators(adj_df)

        for sym in INTRADAY_ASSETS:
            for tf in ("4h", "1h"):
                p = self.raw_dir / f"p2_{sym}_{tf}.csv"
                df = pd.read_csv(p).sort_values("date").reset_index(drop=True)
                df["real_date"] = df["date"]
                self.intraday_ind[(sym, tf)] = compute_technical_indicators(df)

        # Daily Treasury bill hurdle rate
        irx = self.daily_raw["IRX"].copy()
        irx["dt"] = pd.to_datetime(irx["date"])
        irx = irx.set_index("dt").sort_index()
        self.rf_daily = (irx["close"].astype(float) / 100.0) / 252.0

    def get_intraday_eval_timestamps(self, sym: str, tf: str, n_eval: int = 60) -> list[str]:
        """Select the final `n_eval + 1` post-weight bars (`n_eval` signal bars + 1 terminal execution bar)."""
        df = self.intraday_ind[(sym, tf)]
        # Need at least 120 trailing bars before the first signal bar for MultiScale_VLM's 120-bar macro panel
        if len(df) < n_eval + 121:
            start_idx = max(55, len(df) - n_eval - 1)
        else:
            start_idx = len(df) - n_eval - 1
        # Exclude the very last bar from signal generation so every signal bar t has a realized t+1 next bar!
        return [str(x) for x in df["date"].iloc[start_idx:-1].tolist()]

    def get_daily_eval_dates(self, start_date: str, end_date: str) -> list[str]:
        df = self.daily_unmasked_ind["NVDA"]
        sub = df[(df["real_date"] >= start_date) & (df["real_date"] <= end_date)]
        return [str(x) for x in sub["real_date"].tolist()]

    def build_intraday_snapshot(self, sym: str, tf: str, ts_str: str) -> BarSnapshot:
        df = self.intraday_ind[(sym, tf)]
        sub = df[df["real_date"] <= ts_str]
        win = sub.tail(130).reset_index(drop=True)
        return BarSnapshot(
            real_symbol=sym,
            display_symbol=sym,
            timeframe=tf,
            real_timestamp=ts_str,
            display_timestamp=ts_str,
            masked=False,
            window_df=win,
            mask_profile=None,
        )

    def build_daily_snapshot(self, sym: str, real_date: str, masked: bool) -> BarSnapshot:
        if masked:
            # Strictly causal prefix slice (`date <= real_date`) BEFORE rebasing so `vol_med` and `p0`
            # depend strictly on historical pre-decision data (zero future-volume leakage)!
            raw_prefix = self.daily_raw[sym]
            raw_prefix = raw_prefix[raw_prefix["date"] <= real_date].reset_index(drop=True)
            m_df, _ = rebase_ohlcv_panel(raw_prefix, anchor_base=100.0, as_of_date=real_date)
            ind_prefix = compute_technical_indicators(m_df)
            win = ind_prefix.tail(130).reset_index(drop=True)
        else:
            df = self.daily_unmasked_ind[sym]
            sub = df[df["real_date"] <= real_date]
            win = sub.tail(130).reset_index(drop=True)
        disp_ts = str(win["date"].iloc[-1])
        prof = ENTITY_PROFILES[sym] if masked else None
        disp_sym = prof.masked_ticker if (masked and prof) else sym
        return BarSnapshot(
            real_symbol=sym,
            display_symbol=disp_sym,
            timeframe="1d",
            real_timestamp=real_date,
            display_timestamp=disp_ts,
            masked=masked,
            window_df=win,
            mask_profile=prof,
        )


def build_task_grid(store: SeriesStore) -> list[dict]:
    """Construct the exact preregistered Phase 2 evaluation matrix across both models."""
    tasks: list[dict] = []

    # 1. Panel A1: 4h Native Intraday Post-Weight OOS (SPY, QQQ, BTC, CL x 60 bars)
    #    - Qwen3.8-Flash-Next: K=3 seeds (42, 43, 44) across all 7 arms
    #    - gemma-4-26b: seed=42 cross-engine replication across all 7 arms
    for sym in INTRADAY_ASSETS:
        ts_list = store.get_intraday_eval_timestamps(sym, "4h", n_eval=60)
        for arm in ALL_ARMS:
            for seed in (42, 43, 44):
                for ts in ts_list:
                    tasks.append(
                        {
                            "panel": "A1_intraday_4h_oos",
                            "engine": "Qwen3.8-Flash-Next",
                            "arm": arm,
                            "symbol": sym,
                            "timeframe": "4h",
                            "timestamp": ts,
                            "masked": False,
                            "seed": seed,
                        }
                    )
            for ts in ts_list:
                tasks.append(
                    {
                        "panel": "A1_intraday_4h_oos",
                        "engine": "gemma-4-26b",
                        "arm": arm,
                        "symbol": sym,
                        "timeframe": "4h",
                        "timestamp": ts,
                        "masked": False,
                        "seed": 42,
                    }
                )

    # 2. Panel A2: 1h High-Frequency Intraday Post-Weight OOS (SPY, QQQ, BTC, CL x 60 bars)
    #    - Qwen3.8-Flash-Next (seed 42) across all 7 arms — tests 1h bar noise, whipsaw & compute drag
    for sym in INTRADAY_ASSETS:
        ts_list = store.get_intraday_eval_timestamps(sym, "1h", n_eval=60)
        for arm in ALL_ARMS:
            for ts in ts_list:
                tasks.append(
                    {
                        "panel": "A2_intraday_1h_oos",
                        "engine": "Qwen3.8-Flash-Next",
                        "arm": arm,
                        "symbol": sym,
                        "timeframe": "1h",
                        "timestamp": ts,
                        "masked": False,
                        "seed": 42,
                    }
                )

    # 3. Panel B1: 12-Stock Stratified Daily Equity Panel — 2024-Q1 In-Cutoff (`2024-01-24`..`2024-03-20`, 40 days)
    #    Paired G1 Unmasked vs G2 100.0-Rebased & Date-Shifted Masked across all 7 arms (Qwen3.8-Flash-Next, seed 42)
    dates_2024 = store.get_daily_eval_dates("2024-01-24", "2024-03-20")
    for masked in (False, True):
        p_name = "B1_daily12_2024Q1_masked" if masked else "B1_daily12_2024Q1_unmasked"
        for sym in DAILY_12_STOCKS:
            for arm in ALL_ARMS:
                for dt in dates_2024:
                    tasks.append(
                        {
                            "panel": p_name,
                            "engine": "Qwen3.8-Flash-Next",
                            "arm": arm,
                            "symbol": sym,
                            "timeframe": "1d",
                            "timestamp": dt,
                            "masked": masked,
                            "seed": 42,
                        }
                    )

    # 4. Panel B2: 12-Stock Stratified Daily Equity Panel — 2026-Q4 Strict Post-Weight OOS (`2026-10-16`..`2026-12-11`, 40 days)
    #    Evaluated on BOTH `Qwen3.8-Flash-Next` and `gemma-4-26b` across all 7 arms (seed 42)
    dates_2026 = store.get_daily_eval_dates("2026-10-16", "2026-12-11")
    for engine in ("Qwen3.8-Flash-Next", "gemma-4-26b"):
        for sym in DAILY_12_STOCKS:
            for arm in ALL_ARMS:
                for dt in dates_2026:
                    tasks.append(
                        {
                            "panel": "B2_daily12_2026Q4_oos",
                            "engine": engine,
                            "arm": arm,
                            "symbol": sym,
                            "timeframe": "1d",
                            "timestamp": dt,
                            "masked": False,
                            "seed": 42,
                        }
                    )

    return tasks


def _task_key(rec: dict) -> tuple:
    return (
        str(rec["panel"]),
        str(rec["engine"]),
        str(rec["arm"]),
        str(rec["symbol"]),
        str(rec["timeframe"]),
        str(rec["timestamp"]),
        bool(rec["masked"]),
        int(rec["seed"]),
    )


def execute_live_sweep(
    store: SeriesStore,
    qwen_url: str,
    gemma_url: str,
    qwen_workers: int = 36,
    gemma_workers: int = 12,
) -> list[dict]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    existing: dict[tuple, dict] = {}
    if RECEIPTS_PATH.exists():
        with open(RECEIPTS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                existing[_task_key(obj)] = obj

    all_tasks = build_task_grid(store)
    pending = [t for t in all_tasks if _task_key(t) not in existing]
    print(f"Total Phase 2 tasks: {len(all_tasks)} | Cached: {len(existing)} | Pending: {len(pending)}")
    if not pending:
        return [existing[_task_key(t)] for t in all_tasks]

    clients = {
        "Qwen3.8-Flash-Next": MeteredVLLMClient(base_url=qwen_url, model="Qwen3.8-Flash-Next", enable_thinking=False, timeout_s=120.0),
        "gemma-4-26b": MeteredVLLMClient(base_url=gemma_url, model="gemma-4-26b", enable_thinking=False, timeout_s=120.0),
    }

    write_lock = threading.Lock()
    done_count = 0
    t_start = time.perf_counter()

    out_f = open(RECEIPTS_PATH, "a", encoding="utf-8")

    def _run_one(task: dict) -> dict:
        nonlocal done_count
        if task["timeframe"] == "1d":
            snap = store.build_daily_snapshot(task["symbol"], task["timestamp"], masked=task["masked"])
        else:
            snap = store.build_intraday_snapshot(task["symbol"], task["timeframe"], task["timestamp"])
        telem: DecisionTelemetry = run_visual_arm(
            arm_name=task["arm"],
            client=clients[task["engine"]],
            snap=snap,
            seed=int(task["seed"]),
            temperature=0.1 if int(task["seed"]) == 42 else 0.2,
        )
        rec = {
            **task,
            "display_symbol": telem.display_ticker,
            "display_timestamp": telem.display_date,
            "action": telem.action,
            "target_weight": telem.target_weight,
            "raw_rating": telem.raw_rating,
            "prompt_tokens": telem.prompt_tokens,
            "completion_tokens": telem.completion_tokens,
            "reasoning_tokens": telem.reasoning_tokens,
            "llm_calls": telem.llm_calls,
            "wall_time_s": telem.wall_time_s,
            "leak_violations": telem.leak_violations,
            "calls": [
                {
                    "role": c.role_name,
                    "p_tok": c.prompt_tokens,
                    "c_tok": c.completion_tokens,
                    "r_tok": c.reasoning_tokens,
                    "lat_s": c.latency_s,
                    "resp": c.response_text[:360],
                }
                for c in telem.calls
            ],
        }
        with write_lock:
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            existing[_task_key(rec)] = rec
            done_count += 1
            if done_count % 200 == 0 or done_count == len(pending):
                el = time.perf_counter() - t_start
                rate = done_count / max(el, 1e-6)
                rem = (len(pending) - done_count) / max(rate, 1e-6)
                print(
                    f"  [{done_count:5d}/{len(pending)}] ({task['engine'][:7]} | {task['panel'][:14]} | {task['arm'][:16]}) "
                    f"rate={rate:.1f} dec/s | elapsed={el/60:.1f}m | eta={rem/60:.1f}m",
                    flush=True,
                )
        return rec

    qwen_tasks = [t for t in pending if t["engine"] == "Qwen3.8-Flash-Next"]
    gemma_tasks = [t for t in pending if t["engine"] == "gemma-4-26b"]
    print(f"Dispatching concurrently -> Qwen3.8 ({len(qwen_tasks)} tasks @ {qwen_workers}w) + Gemma-4-26B ({len(gemma_tasks)} tasks @ {gemma_workers}w)", flush=True)

    try:
        with (
            concurrent.futures.ThreadPoolExecutor(max_workers=qwen_workers) as ex_q,
            concurrent.futures.ThreadPoolExecutor(max_workers=gemma_workers) as ex_g,
        ):
            futs = [ex_q.submit(_run_one, t) for t in qwen_tasks] + [ex_g.submit(_run_one, t) for t in gemma_tasks]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
    finally:
        out_f.close()

    return [existing[_task_key(t)] for t in all_tasks]


def _evaluate_intraday_panel(
    store: SeriesStore,
    records: list[dict],
    tf: str,
    engine: str,
    seeds: tuple[int, ...],
) -> dict:
    """Evaluate intraday performance cleanly across two strictly honest accounting views:

    1. **Calendar-aligned, costed 2-asset US equity common-holdings portfolio (`SPY + QQQ`)**:
       `SPY` and `QQQ` share identical regular-session timestamps across all 60 evaluated bars
       plus their terminal execution bar. Evaluated as a single 2-column self-financing `simulate_multi_asset`
       ledger (`+1/2` / `-1/2` / `0` target weights), annualized via exact NYSE regular-session hours elapsed
       across the executed UTC bins (automatically handling EDT 2-bin vs. EST 3-bin days, partial boundary
       days, and 13:00 ET early-close sessions relative to the empirical `2023–2025` NYSE `1,621.3333` hrs/yr baseline).
    2. **Separate per-asset self-financing single-instrument diagnostics (`SPY`, `QQQ`, `BTC-USD`, `CL=F`)**:
       Evaluated on each instrument's own venue-time horizon (`1,621.3333` NYSE regular hrs/yr for `SPY`/`QQQ`,
       `8,766.0` hrs/yr for 24/7 `BTC`, `1,512`/`5,796` active Globex bins/yr for `CL`), WITHOUT averaging
       non-contemporaneous ordinal steps into a fake 4-asset portfolio!

    Execution clocks reported explicitly without ambiguity:
    - `same_bar_lookahead`: `exec_mode='same_close'` (signal after bar `t` earns `Close[t-1] -> Close[t]`, non-causal).
    - `signal_close_fill_0bps`: `exec_mode='close_lag1'` (signal at bar `t` fills instantaneously at `Close[t]`
      with 0 latency/slippage and earns `Close[t] -> Close[t+1]`).
    - `ls_next_open_10bps`: `exec_mode='next_open'`, `10 bps` one-way turnover (realistic causal fill at `Open[t+1]`).
    - `ls_next_close_lag2_10bps`: `exec_mode='close_lag2'`, `10 bps` one-way turnover (true fill at `Close[t+1]`,
      earning `Close[t+1] -> Close[t+2]`).
    """
    nyse_reg_hours_per_year = compute_empirical_nyse_regular_hours_per_year(store.daily_raw["SPY"])
    nyse_trading_dates = set(store.daily_raw["SPY"]["date"].astype(str).tolist())
    constituent_1h_idx: dict[str, pd.DatetimeIndex] = {
        s: pd.DatetimeIndex(pd.to_datetime(store.intraday_ind[(s, "1h")]["real_date"], utc=True)).sort_values()
        for s in ("SPY", "QQQ")
    }
    tier = QWEN38_OPENROUTER_ACTUAL_TIER if engine == "Qwen3.8-Flash-Next" else GEMMA4_26B_OPENROUTER_ACTUAL_TIER

    # Index records by (arm, seed, symbol, timestamp)
    by_key: dict[tuple[str, int, str, str], dict] = {}
    for r in records:
        if r["timeframe"] == tf and r["engine"] == engine:
            by_key[(r["arm"], int(r["seed"]), r["symbol"], r["timestamp"])] = r

    # Precompute returns per asset over the evaluation window + 1 forward bar (plus prior bar timestamp for same_close)
    asset_frames: dict[str, pd.DataFrame] = {}
    prior_bar_ts_by_sym: dict[str, str] = {}
    eval_ts_by_sym: dict[str, list[str]] = {}
    for sym in INTRADAY_ASSETS:
        df = store.intraday_ind[(sym, tf)].copy()
        ts_list = store.get_intraday_eval_timestamps(sym, tf, n_eval=60)
        eval_ts_by_sym[sym] = ts_list
        first_idx = int(df.index[df["real_date"] == ts_list[0]][0])
        prior_bar_ts_by_sym[sym] = str(df["real_date"].iloc[max(0, first_idx - 1)])
        last_idx = int(df.index[df["real_date"] == ts_list[-1]][0]) + 1
        sub = df.iloc[first_idx : last_idx + 1].copy().reset_index(drop=True)
        o = sub["open"].astype(float)
        c = sub["close"].astype(float)
        prev_c = c.shift(1)
        sub["r_cc"] = c / prev_c - 1.0
        sub["r_co"] = o / prev_c - 1.0
        sub["r_oc"] = c / o - 1.0
        sub["next_r_cc"] = sub["r_cc"].shift(-1)
        asset_frames[sym] = sub

    # Verify strict calendar alignment of SPY and QQQ timestamps (all 61 rows: 60 signal + 1 terminal bar)
    spy_dates = asset_frames["SPY"]["real_date"].tolist()
    qqq_dates = asset_frames["QQQ"]["real_date"].tolist()
    if spy_dates != qqq_dates:
        raise ValueError(f"SPY and QQQ {tf} timestamps do not align identically: {spy_dates[:3]} vs {qqq_dates[:3]}")
    eq_idx = pd.Index(spy_dates, name="timestamp")
    eq_r_cc = pd.DataFrame(
        {"SPY": asset_frames["SPY"]["r_cc"].fillna(0.0).to_numpy(), "QQQ": asset_frames["QQQ"]["r_cc"].fillna(0.0).to_numpy()},
        index=eq_idx,
    )
    eq_r_co = pd.DataFrame(
        {"SPY": asset_frames["SPY"]["r_co"].fillna(0.0).to_numpy(), "QQQ": asset_frames["QQQ"]["r_co"].fillna(0.0).to_numpy()},
        index=eq_idx,
    )
    eq_r_oc = pd.DataFrame(
        {"SPY": asset_frames["SPY"]["r_oc"].fillna(0.0).to_numpy(), "QQQ": asset_frames["QQQ"]["r_oc"].fillna(0.0).to_numpy()},
        index=eq_idx,
    )

    out_arms: dict[str, dict] = {}

    for arm in (*ALL_ARMS, "TA_MACD_AlwaysIn", "TA_SMA20_RSI_WithHold", "TA_Donchian20", "Passive_BuyAndHold"):
        is_ta = arm.startswith("TA_") or arm == "Passive_BuyAndHold"
        arm_seeds = (42,) if is_ta else seeds

        seed_summaries = []
        for sd in arm_seeds:
            per_asset: dict[str, dict] = {}
            all_hits: list[float] = []
            all_active = 0
            all_long = 0
            all_short = 0
            all_bars = 0
            tot_p_tok = 0
            tot_c_tok = 0
            tot_calls = 0

            eq_sigs_by_sym: dict[str, np.ndarray] = {}
            eq_ptok_step = np.zeros(len(spy_dates), dtype=int)
            eq_ctok_step = np.zeros(len(spy_dates), dtype=int)
            eq_calls_step = np.zeros(len(spy_dates), dtype=int)

            for sym in INTRADAY_ASSETS:
                sub = asset_frames[sym]
                n_sub = len(sub)  # 61 rows (60 signal bars + 1 terminal bar)
                idx = pd.Index(sub["real_date"].tolist(), name="timestamp")
                r_cc = pd.DataFrame({sym: sub["r_cc"].fillna(0.0).to_numpy()}, index=idx)
                r_co = pd.DataFrame({sym: sub["r_co"].fillna(0.0).to_numpy()}, index=idx)
                r_oc = pd.DataFrame({sym: sub["r_oc"].fillna(0.0).to_numpy()}, index=idx)

                sym_ptok = np.zeros(n_sub, dtype=int)
                sym_ctok = np.zeros(n_sub, dtype=int)
                sym_calls = np.zeros(n_sub, dtype=int)

                if is_ta:
                    full_ind = store.intraday_ind[(sym, tf)]
                    if arm == "Passive_BuyAndHold":
                        sigs = np.ones(n_sub, dtype=float)
                    else:
                        ta_map = compute_classical_ta_signals(full_ind)
                        ta_series = pd.Series(ta_map[arm].to_numpy(), index=full_ind["real_date"])
                        sigs = ta_series.loc[sub["real_date"]].to_numpy(dtype=float)
                else:
                    sigs = np.zeros(n_sub, dtype=float)
                    for i in range(n_sub - 1):
                        ts_val = str(sub["real_date"].iloc[i])
                        rec = by_key[(arm, sd, sym, ts_val)]
                        side = rec["raw_rating"]
                        w_val = 1.0 if side == "LONG" else (-1.0 if side == "SHORT" else 0.0)
                        sigs[i] = w_val
                        tot_p_tok += int(rec["prompt_tokens"])
                        tot_c_tok += int(rec["completion_tokens"])
                        tot_calls += int(rec["llm_calls"])
                        # Charge inference token spend on the execution bar (i+1)
                        sym_ptok[i + 1] += int(rec["prompt_tokens"])
                        sym_ctok[i + 1] += int(rec["completion_tokens"])
                        sym_calls[i + 1] += int(rec["llm_calls"])
                        if sym in ("SPY", "QQQ"):
                            eq_ptok_step[i + 1] += int(rec["prompt_tokens"])
                            eq_ctok_step[i + 1] += int(rec["completion_tokens"])
                            eq_calls_step[i + 1] += int(rec["llm_calls"])
                    sigs[-1] = sigs[-2]

                if sym in ("SPY", "QQQ"):
                    eq_sigs_by_sym[sym] = sigs

                # Per-asset directional hit rate on next bar close-to-close return (`next_r_cc`)
                sig_eval = sigs[:-1]
                nxt_ret = sub["next_r_cc"].iloc[:-1].to_numpy(dtype=float)
                sym_hits: list[float] = []
                sym_long = 0
                sym_short = 0
                sym_active = 0
                for sv, rv in zip(sig_eval, nxt_ret):
                    all_bars += 1
                    if sv > 0:
                        all_long += 1
                        sym_long += 1
                    elif sv < 0:
                        all_short += 1
                        sym_short += 1
                    if abs(sv) > 0:
                        all_active += 1
                        sym_active += 1
                        h_val = 1.0 if ((sv > 0 and rv > 0) or (sv < 0 and rv < 0)) else (0.5 if rv == 0 else 0.0)
                        all_hits.append(h_val)
                        sym_hits.append(h_val)

                w_ls = pd.DataFrame({sym: sigs}, index=idx)
                w_lf = pd.DataFrame({sym: np.clip(sigs, 0.0, 1.0)}, index=idx)

                ret_same, _ = simulate_multi_asset(w_ls, r_cc, exec_mode="same_close", cost_bps=0.0)
                ret_sigclose, _ = simulate_multi_asset(w_ls, r_cc, exec_mode="close_lag1", cost_bps=0.0)
                ret_moo_ls, to_ls = simulate_multi_asset(w_ls, r_cc, r_co=r_co, r_oc=r_oc, exec_mode="next_open", cost_bps=10.0)
                ret_moc_lag2, to_lag2 = simulate_multi_asset(w_ls, r_cc, exec_mode="close_lag2", cost_bps=10.0)
                ret_moo_lf, to_lf = simulate_multi_asset(w_lf, r_cc, r_co=r_co, r_oc=r_oc, exec_mode="next_open", cost_bps=10.0)

                c1h_sym = constituent_1h_idx.get(sym)
                yrs_same_a, ppy_same_a, _, _, _ = compute_intraday_elapsed_years(
                    [str(x) for x in ret_same.iloc[:60].index],
                    sym,
                    tf,
                    nyse_reg_hours_per_year,
                    exec_clock="same_close",
                    prior_bar_timestamp_utc=prior_bar_ts_by_sym[sym],
                    constituent_1h_utc_sorted=c1h_sym,
                    nyse_trading_dates=nyse_trading_dates,
                )
                yrs_sigc_a, ppy_sigc_a, _, _, _ = compute_intraday_elapsed_years(
                    [str(x) for x in ret_sigclose.index],
                    sym,
                    tf,
                    nyse_reg_hours_per_year,
                    exec_clock="close_lag1",
                    prior_bar_timestamp_utc=str(sub["real_date"].iloc[0]),
                    constituent_1h_utc_sorted=c1h_sym,
                    nyse_trading_dates=nyse_trading_dates,
                )
                yrs_moo_a, ppy_moo_a, hrs_moo_a, fexec_a, tmark_a = compute_intraday_elapsed_years(
                    [str(x) for x in ret_moo_ls.index],
                    sym,
                    tf,
                    nyse_reg_hours_per_year,
                    exec_clock="next_open",
                    constituent_1h_utc_sorted=c1h_sym,
                    nyse_trading_dates=nyse_trading_dates,
                )
                yrs_lag2_a, ppy_lag2_a, _, _, _ = compute_intraday_elapsed_years(
                    [str(x) for x in ret_moc_lag2.index],
                    sym,
                    tf,
                    nyse_reg_hours_per_year,
                    exec_clock="close_lag2",
                    prior_bar_timestamp_utc=str(sub["real_date"].iloc[1]),
                    constituent_1h_utc_sorted=c1h_sym,
                    nyse_trading_dates=nyse_trading_dates,
                )

                m_same_a = compute_metrics(
                    ret_same.iloc[:60], periods_per_year=ppy_same_a, elapsed_years_override=yrs_same_a, label=f"{arm}_{sym}_same"
                )
                m_sigc_a = compute_metrics(
                    ret_sigclose, periods_per_year=ppy_sigc_a, elapsed_years_override=yrs_sigc_a, label=f"{arm}_{sym}_sigclose"
                )
                m_moo_a = compute_metrics(
                    ret_moo_ls, turnover=to_ls, periods_per_year=ppy_moo_a, elapsed_years_override=yrs_moo_a, label=f"{arm}_{sym}_moo"
                )
                m_lag2_a = compute_metrics(
                    ret_moc_lag2, turnover=to_lag2, periods_per_year=ppy_lag2_a, elapsed_years_override=yrs_lag2_a, label=f"{arm}_{sym}_lag2"
                )
                m_lf_a = compute_metrics(
                    ret_moo_lf, turnover=to_lf, periods_per_year=ppy_moo_a, elapsed_years_override=yrs_moo_a, label=f"{arm}_{sym}_lf"
                )

                drag_sym_actual = apply_daily_compute_drag(
                    ret_moo_ls,
                    pd.Series(sym_ptok, index=idx),
                    pd.Series(sym_ctok, index=idx),
                    pd.Series(sym_calls, index=idx),
                    initial_aum_usd=10_000.0,
                    tier=tier,
                    periods_per_year=ppy_moo_a,
                    elapsed_years_override=yrs_moo_a,
                )
                drag_sym_frontier = apply_daily_compute_drag(
                    ret_moo_ls,
                    pd.Series(sym_ptok, index=idx),
                    pd.Series(sym_ctok, index=idx),
                    pd.Series(sym_calls, index=idx),
                    initial_aum_usd=10_000.0,
                    tier=FRONTIER_API_TIER,
                    periods_per_year=ppy_moo_a,
                    elapsed_years_override=yrs_moo_a,
                )

                per_asset[sym] = {
                    "first_signal_bar_utc": str(sub["real_date"].iloc[0]),
                    "last_signal_bar_utc": str(sub["real_date"].iloc[-2]),
                    "terminal_exec_bar_label_utc": str(sub["real_date"].iloc[-1]),
                    "first_exec_price_utc": fexec_a,
                    "terminal_mark_price_utc": tmark_a,
                    "active_hours_elapsed": round(hrs_moo_a, 4),
                    "elapsed_years": round(yrs_moo_a, 8),
                    "effective_periods_per_year": round(ppy_moo_a, 4),
                    "directional_hit_rate": round(float(np.mean(sym_hits)) if sym_hits else 0.0, 4),
                    "long_share": round(sym_long / 60.0, 4),
                    "short_share": round(sym_short / 60.0, 4),
                    "active_share": round(sym_active / 60.0, 4),
                    "cash_share_ls": round(1.0 - (sym_active / 60.0), 4),
                    "cash_share_lf": round(1.0 - (sym_long / 60.0), 4),
                    "same_bar_lookahead_sharpe": round(m_same_a.sharpe_raw, 3),
                    "same_bar_lookahead_return": round(m_same_a.total_return, 4),
                    "signal_close_fill_0bps_sharpe": round(m_sigc_a.sharpe_raw, 3),
                    "signal_close_fill_0bps_return": round(m_sigc_a.total_return, 4),
                    "ls_next_open_10bps_sharpe": round(m_moo_a.sharpe_raw, 3),
                    "ls_next_open_10bps_return": round(m_moo_a.total_return, 4),
                    "ls_next_close_lag2_10bps_sharpe": round(m_lag2_a.sharpe_raw, 3),
                    "ls_next_close_lag2_10bps_return": round(m_lag2_a.total_return, 4),
                    "lf_next_open_10bps_sharpe": round(m_lf_a.sharpe_raw, 3),
                    "lf_next_open_10bps_return": round(m_lf_a.total_return, 4),
                    "ann_turnover": round(m_moo_a.ann_turnover, 2),
                    "drag_bps_10k_proxy_openrouter": drag_sym_actual.annualized_drag_bps_on_initial_aum,
                    "drag_bps_10k_frontier_ref": drag_sym_frontier.annualized_drag_bps_on_initial_aum,
                }

            # Calendar-aligned, common-holdings 2-asset US Equity book (`SPY + QQQ`, equal-weight 1/2 each)
            w_eq_ls = pd.DataFrame(
                {"SPY": eq_sigs_by_sym["SPY"] / 2.0, "QQQ": eq_sigs_by_sym["QQQ"] / 2.0},
                index=eq_idx,
            )
            w_eq_lf = pd.DataFrame(
                {"SPY": np.clip(eq_sigs_by_sym["SPY"], 0.0, 1.0) / 2.0, "QQQ": np.clip(eq_sigs_by_sym["QQQ"], 0.0, 1.0) / 2.0},
                index=eq_idx,
            )
            ret_eq_same, _ = simulate_multi_asset(w_eq_ls, eq_r_cc, exec_mode="same_close", cost_bps=0.0)
            ret_eq_sigclose, _ = simulate_multi_asset(w_eq_ls, eq_r_cc, exec_mode="close_lag1", cost_bps=0.0)
            ret_eq_moo_ls, to_eq_ls = simulate_multi_asset(w_eq_ls, eq_r_cc, r_co=eq_r_co, r_oc=eq_r_oc, exec_mode="next_open", cost_bps=10.0)
            ret_eq_lag2_ls, to_eq_lag2 = simulate_multi_asset(w_eq_ls, eq_r_cc, exec_mode="close_lag2", cost_bps=10.0)
            ret_eq_moo_lf, to_eq_lf = simulate_multi_asset(w_eq_lf, eq_r_cc, r_co=eq_r_co, r_oc=eq_r_oc, exec_mode="next_open", cost_bps=10.0)

            c1h_spy = constituent_1h_idx["SPY"]
            yrs_eq_same, ppy_eq_same, _, _, _ = compute_intraday_elapsed_years(
                [str(x) for x in ret_eq_same.iloc[:60].index],
                "SPY",
                tf,
                nyse_reg_hours_per_year,
                exec_clock="same_close",
                prior_bar_timestamp_utc=prior_bar_ts_by_sym["SPY"],
                constituent_1h_utc_sorted=c1h_spy,
                nyse_trading_dates=nyse_trading_dates,
            )
            yrs_eq_sigc, ppy_eq_sigc, _, _, _ = compute_intraday_elapsed_years(
                [str(x) for x in ret_eq_sigclose.index],
                "SPY",
                tf,
                nyse_reg_hours_per_year,
                exec_clock="close_lag1",
                prior_bar_timestamp_utc=spy_dates[0],
                constituent_1h_utc_sorted=c1h_spy,
                nyse_trading_dates=nyse_trading_dates,
            )
            yrs_eq_moo, ppy_eq_moo, hrs_eq_moo, fexec_eq, tmark_eq = compute_intraday_elapsed_years(
                [str(x) for x in ret_eq_moo_ls.index],
                "SPY",
                tf,
                nyse_reg_hours_per_year,
                exec_clock="next_open",
                constituent_1h_utc_sorted=c1h_spy,
                nyse_trading_dates=nyse_trading_dates,
            )
            yrs_eq_lag2, ppy_eq_lag2, _, _, _ = compute_intraday_elapsed_years(
                [str(x) for x in ret_eq_lag2_ls.index],
                "SPY",
                tf,
                nyse_reg_hours_per_year,
                exec_clock="close_lag2",
                prior_bar_timestamp_utc=spy_dates[1],
                constituent_1h_utc_sorted=c1h_spy,
                nyse_trading_dates=nyse_trading_dates,
            )

            m_eq_same = compute_metrics(ret_eq_same.iloc[:60], periods_per_year=ppy_eq_same, elapsed_years_override=yrs_eq_same)
            m_eq_sigc = compute_metrics(ret_eq_sigclose, periods_per_year=ppy_eq_sigc, elapsed_years_override=yrs_eq_sigc)
            m_eq_moo_ls = compute_metrics(ret_eq_moo_ls, turnover=to_eq_ls, periods_per_year=ppy_eq_moo, elapsed_years_override=yrs_eq_moo)
            m_eq_lag2_ls = compute_metrics(ret_eq_lag2_ls, turnover=to_eq_lag2, periods_per_year=ppy_eq_lag2, elapsed_years_override=yrs_eq_lag2)
            m_eq_moo_lf = compute_metrics(ret_eq_moo_lf, turnover=to_eq_lf, periods_per_year=ppy_eq_moo, elapsed_years_override=yrs_eq_moo)

            drag_eq_10k = apply_daily_compute_drag(
                ret_eq_moo_ls,
                pd.Series(eq_ptok_step, index=eq_idx),
                pd.Series(eq_ctok_step, index=eq_idx),
                pd.Series(eq_calls_step, index=eq_idx),
                initial_aum_usd=10_000.0,
                tier=tier,
                periods_per_year=ppy_eq_moo,
                elapsed_years_override=yrs_eq_moo,
            )
            drag_eq_10k_frontier = apply_daily_compute_drag(
                ret_eq_moo_ls,
                pd.Series(eq_ptok_step, index=eq_idx),
                pd.Series(eq_ctok_step, index=eq_idx),
                pd.Series(eq_calls_step, index=eq_idx),
                initial_aum_usd=10_000.0,
                tier=FRONTIER_API_TIER,
                periods_per_year=ppy_eq_moo,
                elapsed_years_override=yrs_eq_moo,
            )

            eq_hits = []
            for sym_e in ("SPY", "QQQ"):
                se = eq_sigs_by_sym[sym_e][:-1]
                nr = asset_frames[sym_e]["next_r_cc"].iloc[:-1].to_numpy(dtype=float)
                for sv, rv in zip(se, nr):
                    if abs(sv) > 0:
                        eq_hits.append(1.0 if ((sv > 0 and rv > 0) or (sv < 0 and rv < 0)) else (0.5 if rv == 0 else 0.0))

            eq_long_bars = int(np.sum(eq_sigs_by_sym["SPY"][:-1] > 0) + np.sum(eq_sigs_by_sym["QQQ"][:-1] > 0))
            eq_active_bars = int(np.sum(np.abs(eq_sigs_by_sym["SPY"][:-1]) > 0) + np.sum(np.abs(eq_sigs_by_sym["QQQ"][:-1]) > 0))

            seed_summaries.append(
                {
                    "seed": sd,
                    "sampling_temperature": 0.0 if is_ta else (0.1 if sd == 42 else 0.2),
                    "pooled_4asset_diagnostics": {
                        "directional_hit_rate": round(float(np.mean(all_hits)) if all_hits else 0.0, 4),
                        "long_share": round(all_long / max(all_bars, 1), 4),
                        "short_share": round(all_short / max(all_bars, 1), 4),
                        "active_share_ls": round(all_active / max(all_bars, 1), 4),
                        "cash_share_ls": round(1.0 - (all_active / max(all_bars, 1)), 4),
                        "cash_share_lf": round(1.0 - (all_long / max(all_bars, 1)), 4),
                        "mean_single_asset_ls_next_open_10bps_sharpe": round(
                            float(np.mean([per_asset[s]["ls_next_open_10bps_sharpe"] for s in INTRADAY_ASSETS])), 3
                        ),
                        "total_4asset_drag_bps_10k_proxy_openrouter": round(
                            float(sum(per_asset[s]["drag_bps_10k_proxy_openrouter"] for s in INTRADAY_ASSETS)), 2
                        ),
                        "total_4asset_drag_bps_10k_frontier_ref": round(
                            float(sum(per_asset[s]["drag_bps_10k_frontier_ref"] for s in INTRADAY_ASSETS)), 2
                        ),
                    },
                    "synchronized_us_equity_book_SPY_QQQ": {
                        "first_signal_bar_utc": spy_dates[0],
                        "last_signal_bar_utc": spy_dates[-2],
                        "terminal_exec_bar_label_utc": spy_dates[-1],
                        "first_exec_price_utc": fexec_eq,
                        "terminal_mark_price_utc": tmark_eq,
                        "nyse_regular_hours_per_year_baseline": round(nyse_reg_hours_per_year, 4),
                        "active_hours_elapsed": round(hrs_eq_moo, 4),
                        "elapsed_years": round(yrs_eq_moo, 8),
                        "effective_periods_per_year": round(ppy_eq_moo, 4),
                        "directional_hit_rate": round(float(np.mean(eq_hits)) if eq_hits else 0.0, 4),
                        "long_share": round(eq_long_bars / 120.0, 4),
                        "active_share_ls": round(eq_active_bars / 120.0, 4),
                        "cash_share_ls": round(1.0 - (eq_active_bars / 120.0), 4),
                        "cash_share_lf": round(1.0 - (eq_long_bars / 120.0), 4),
                        "same_bar_lookahead_sharpe": round(m_eq_same.sharpe_raw, 3),
                        "same_bar_lookahead_return": round(m_eq_same.total_return, 4),
                        "signal_close_fill_0bps_sharpe": round(m_eq_sigc.sharpe_raw, 3),
                        "signal_close_fill_0bps_return": round(m_eq_sigc.total_return, 4),
                        "ls_next_open_10bps_sharpe": round(m_eq_moo_ls.sharpe_raw, 3),
                        "ls_next_open_10bps_return": round(m_eq_moo_ls.total_return, 4),
                        "ls_next_close_lag2_10bps_sharpe": round(m_eq_lag2_ls.sharpe_raw, 3),
                        "ls_next_close_lag2_10bps_return": round(m_eq_lag2_ls.total_return, 4),
                        "lf_next_open_10bps_sharpe": round(m_eq_moo_lf.sharpe_raw, 3),
                        "lf_next_open_10bps_return": round(m_eq_moo_lf.total_return, 4),
                        "ann_turnover": round(m_eq_moo_ls.ann_turnover, 2),
                        "drag_bps_10k_proxy_openrouter": drag_eq_10k.annualized_drag_bps_on_initial_aum,
                        "drag_bps_10k_frontier_ref": drag_eq_10k_frontier.annualized_drag_bps_on_initial_aum,
                    },
                    "total_llm_calls": tot_calls,
                    "total_prompt_tokens": tot_p_tok,
                    "total_completion_tokens": tot_c_tok,
                    "per_asset": per_asset,
                }
            )

        # Aggregate across seeds (note: K=3 varies both RNG seed 42/43/44 and sampling temperature 0.1 vs 0.2)
        def _mean_eq(k: str) -> float:
            return round(float(np.mean([s["synchronized_us_equity_book_SPY_QQQ"][k] for s in seed_summaries])), 4)

        def _mean_pool(k: str) -> float:
            return round(float(np.mean([s["pooled_4asset_diagnostics"][k] for s in seed_summaries])), 4)

        def _mean_asset(sym: str, k: str) -> float:
            return round(float(np.mean([s["per_asset"][sym][k] for s in seed_summaries])), 4)

        eq_rets = [s["synchronized_us_equity_book_SPY_QQQ"]["ls_next_open_10bps_return"] for s in seed_summaries]
        eq_shs = [s["synchronized_us_equity_book_SPY_QQQ"]["ls_next_open_10bps_sharpe"] for s in seed_summaries]

        per_asset_means: dict[str, dict] = {}
        for sym in INTRADAY_ASSETS:
            a_rets = [s["per_asset"][sym]["ls_next_open_10bps_return"] for s in seed_summaries]
            per_asset_means[sym] = {
                "first_signal_bar_utc": seed_summaries[0]["per_asset"][sym]["first_signal_bar_utc"],
                "last_signal_bar_utc": seed_summaries[0]["per_asset"][sym]["last_signal_bar_utc"],
                "terminal_exec_bar_label_utc": seed_summaries[0]["per_asset"][sym]["terminal_exec_bar_label_utc"],
                "first_exec_price_utc": seed_summaries[0]["per_asset"][sym]["first_exec_price_utc"],
                "terminal_mark_price_utc": seed_summaries[0]["per_asset"][sym]["terminal_mark_price_utc"],
                "active_hours_elapsed": seed_summaries[0]["per_asset"][sym]["active_hours_elapsed"],
                "elapsed_years": seed_summaries[0]["per_asset"][sym]["elapsed_years"],
                "effective_periods_per_year": seed_summaries[0]["per_asset"][sym]["effective_periods_per_year"],
                "mean_directional_hit_rate": _mean_asset(sym, "directional_hit_rate"),
                "mean_long_share": _mean_asset(sym, "long_share"),
                "mean_active_share": _mean_asset(sym, "active_share"),
                "mean_same_bar_lookahead_sharpe": round(_mean_asset(sym, "same_bar_lookahead_sharpe"), 3),
                "mean_signal_close_fill_0bps_sharpe": round(_mean_asset(sym, "signal_close_fill_0bps_sharpe"), 3),
                "mean_ls_next_open_10bps_sharpe": round(_mean_asset(sym, "ls_next_open_10bps_sharpe"), 3),
                "mean_ls_next_open_10bps_return": _mean_asset(sym, "ls_next_open_10bps_return"),
                "mean_ls_next_close_lag2_10bps_sharpe": round(_mean_asset(sym, "ls_next_close_lag2_10bps_sharpe"), 3),
                "mean_ls_next_close_lag2_10bps_return": _mean_asset(sym, "ls_next_close_lag2_10bps_return"),
                "seed_spread_ls_return_pp": round((max(a_rets) - min(a_rets)) * 100.0, 2),
                "mean_ann_turnover": round(_mean_asset(sym, "ann_turnover"), 2),
                "drag_bps_10k_proxy_openrouter": round(_mean_asset(sym, "drag_bps_10k_proxy_openrouter"), 2),
                "drag_bps_10k_frontier_ref": round(_mean_asset(sym, "drag_bps_10k_frontier_ref"), 2),
            }

        out_arms[arm] = {
            "n_seeds": len(seed_summaries),
            "seed_temperatures": {str(s["seed"]): s["sampling_temperature"] for s in seed_summaries},
            "pooled_4asset_diagnostics": {
                "mean_directional_hit_rate": _mean_pool("directional_hit_rate"),
                "mean_long_share": _mean_pool("long_share"),
                "mean_short_share": _mean_pool("short_share"),
                "mean_active_share_ls": _mean_pool("active_share_ls"),
                "mean_cash_share_ls": _mean_pool("cash_share_ls"),
                "mean_cash_share_lf": _mean_pool("cash_share_lf"),
                "mean_single_asset_ls_next_open_10bps_sharpe": round(
                    _mean_pool("mean_single_asset_ls_next_open_10bps_sharpe"), 3
                ),
                "total_4asset_drag_bps_10k_proxy_openrouter": round(
                    _mean_pool("total_4asset_drag_bps_10k_proxy_openrouter"), 2
                ),
                "total_4asset_drag_bps_10k_frontier_ref": round(
                    _mean_pool("total_4asset_drag_bps_10k_frontier_ref"), 2
                ),
            },
            "synchronized_us_equity_book_SPY_QQQ": {
                "first_signal_bar_utc": spy_dates[0],
                "last_signal_bar_utc": spy_dates[-2],
                "terminal_exec_bar_label_utc": spy_dates[-1],
                "first_exec_price_utc": seed_summaries[0]["synchronized_us_equity_book_SPY_QQQ"]["first_exec_price_utc"],
                "terminal_mark_price_utc": seed_summaries[0]["synchronized_us_equity_book_SPY_QQQ"]["terminal_mark_price_utc"],
                "nyse_regular_hours_per_year_baseline": round(nyse_reg_hours_per_year, 4),
                "active_hours_elapsed": seed_summaries[0]["synchronized_us_equity_book_SPY_QQQ"]["active_hours_elapsed"],
                "elapsed_years": seed_summaries[0]["synchronized_us_equity_book_SPY_QQQ"]["elapsed_years"],
                "effective_periods_per_year": seed_summaries[0]["synchronized_us_equity_book_SPY_QQQ"]["effective_periods_per_year"],
                "mean_directional_hit_rate": _mean_eq("directional_hit_rate"),
                "mean_long_share": _mean_eq("long_share"),
                "mean_active_share_ls": _mean_eq("active_share_ls"),
                "mean_cash_share_ls": _mean_eq("cash_share_ls"),
                "mean_cash_share_lf": _mean_eq("cash_share_lf"),
                "mean_same_bar_lookahead_sharpe": round(_mean_eq("same_bar_lookahead_sharpe"), 3),
                "mean_same_bar_lookahead_return": _mean_eq("same_bar_lookahead_return"),
                "mean_signal_close_fill_0bps_sharpe": round(_mean_eq("signal_close_fill_0bps_sharpe"), 3),
                "mean_signal_close_fill_0bps_return": _mean_eq("signal_close_fill_0bps_return"),
                "mean_ls_next_open_10bps_sharpe": round(_mean_eq("ls_next_open_10bps_sharpe"), 3),
                "mean_ls_next_open_10bps_return": _mean_eq("ls_next_open_10bps_return"),
                "mean_ls_next_close_lag2_10bps_sharpe": round(_mean_eq("ls_next_close_lag2_10bps_sharpe"), 3),
                "mean_ls_next_close_lag2_10bps_return": _mean_eq("ls_next_close_lag2_10bps_return"),
                "seed_spread_ls_return_pp": round((max(eq_rets) - min(eq_rets)) * 100.0, 2),
                "seed_spread_ls_sharpe": round(max(eq_shs) - min(eq_shs), 2),
                "mean_lf_next_open_10bps_sharpe": round(_mean_eq("lf_next_open_10bps_sharpe"), 3),
                "mean_lf_next_open_10bps_return": _mean_eq("lf_next_open_10bps_return"),
                "mean_ann_turnover": round(_mean_eq("ann_turnover"), 2),
                "drag_bps_10k_proxy_openrouter": round(_mean_eq("drag_bps_10k_proxy_openrouter"), 2),
                "drag_bps_10k_frontier_ref": round(_mean_eq("drag_bps_10k_frontier_ref"), 2),
            },
            "per_asset_means": per_asset_means,
            "seeds": seed_summaries,
        }

    return out_arms


def _evaluate_daily_12_panel(
    store: SeriesStore,
    records: list[dict],
    panel_name: str,
    engine: str,
    start_date: str,
    end_date: str,
    masked: bool,
) -> dict:
    """Evaluate 12-stock equal-weight stratified daily equity panel (`G1->G4`) using exact self-financing MOO ledger."""
    tier = QWEN38_OPENROUTER_ACTUAL_TIER if engine == "Qwen3.8-Flash-Next" else GEMMA4_26B_OPENROUTER_ACTUAL_TIER
    eval_dates = store.get_daily_eval_dates(start_date, end_date)
    # Include 1 forward execution day after `eval_dates[-1]` so every signal day executes at Next-Day MOO!
    nvda_dates = store.daily_unmasked_ind["NVDA"]["real_date"].tolist()
    last_pos = nvda_dates.index(eval_dates[-1])
    full_dates = eval_dates + [nvda_dates[last_pos + 1]]
    dt_idx = pd.to_datetime(full_dates)

    r_cc_cols, r_co_cols, r_oc_cols = {}, {}, {}
    for sym in DAILY_12_STOCKS:
        ohlc_ret = build_adjusted_ohlc_returns(store.daily_raw[sym])
        r_cc_cols[sym] = ohlc_ret["r_cc"].reindex(dt_idx).fillna(0.0)
        r_co_cols[sym] = ohlc_ret["r_co"].reindex(dt_idx).fillna(0.0)
        r_oc_cols[sym] = ohlc_ret["r_oc"].reindex(dt_idx).fillna(0.0)

    r_cc = pd.DataFrame(r_cc_cols, index=dt_idx)
    r_co = pd.DataFrame(r_co_cols, index=dt_idx)
    r_oc = pd.DataFrame(r_oc_cols, index=dt_idx)
    rf = store.rf_daily.reindex(dt_idx).ffill().fillna(0.0)

    by_key: dict[tuple[str, str, str], dict] = {}
    entity_leak_count = 0
    year_flag_count = 0
    retained_prefix_entity_leak_count = 0
    checked_masked = 0
    unretained_flag_records: list[dict] = []
    for r in records:
        if r["panel"] == panel_name and r["engine"] == engine and bool(r["masked"]) == masked:
            by_key[(r["arm"], r["symbol"], r["timestamp"])] = r
            if masked:
                checked_masked += 1
                for v in r.get("leak_violations") or []:
                    if str(v).startswith("entity_leak:"):
                        entity_leak_count += 1
                    else:
                        year_flag_count += 1
                if r.get("leak_violations"):
                    unretained_flag_records.append(
                        {
                            "arm": r["arm"],
                            "symbol": r["symbol"],
                            "timestamp": r["timestamp"],
                            "saved_flags": list(r["leak_violations"]),
                            "note": "Live full-transcript detector fired at runtime; saved receipt stores 360-char response prefixes only, so full post-cap completion text was not retained.",
                        }
                    )
                # Re-scan retained 360-char response prefixes against the strengthened 12-stock ENTITY_PROFILES (incl. bare META/LLY/CAT)!
                prof = ENTITY_PROFILES[r["symbol"]]
                from qfin_audit_llm.masking import verify_zero_leak_transcript

                for c in r.get("calls", []):
                    for v2 in verify_zero_leak_transcript(str(c.get("resp", "")), prof, unshifted_years=()):
                        if v2.startswith("entity_leak:"):
                            retained_prefix_entity_leak_count += 1

    out_arms: dict[str, dict] = {}
    for arm in (*ALL_ARMS, "TA_MACD_AlwaysIn", "TA_SMA20_RSI_WithHold", "TA_Donchian20", "Passive_EW12_BuyAndHold"):
        is_ta = arm.startswith("TA_") or arm == "Passive_EW12_BuyAndHold"
        w_ls_dict: dict[str, list[float]] = {sym: [] for sym in DAILY_12_STOCKS}
        w_lf_dict: dict[str, list[float]] = {sym: [] for sym in DAILY_12_STOCKS}
        p_tok_by_dt = pd.Series(0, index=dt_idx, dtype=int)
        c_tok_by_dt = pd.Series(0, index=dt_idx, dtype=int)
        calls_by_dt = pd.Series(0, index=dt_idx, dtype=int)

        hits = []
        long_cnt = 0
        active_cnt = 0
        total_cnt = 0

        for sym in DAILY_12_STOCKS:
            full_ind = store.daily_unmasked_ind[sym]
            ta_map = compute_classical_ta_signals(full_ind) if arm.startswith("TA_") else {}
            ta_by_dt = {
                str(d): float(v)
                for d, v in zip(full_ind["real_date"], ta_map[arm])
            } if arm.startswith("TA_") else {}

            for i, d_str in enumerate(eval_dates):
                if arm == "Passive_EW12_BuyAndHold":
                    side_val = 1.0
                elif arm.startswith("TA_"):
                    side_val = ta_by_dt[d_str]
                else:
                    rec = by_key[(arm, sym, d_str)]
                    side = rec["raw_rating"]
                    side_val = 1.0 if side == "LONG" else (-1.0 if side == "SHORT" else 0.0)
                    ts_obj = pd.Timestamp(full_dates[i + 1])
                    p_tok_by_dt.loc[ts_obj] += int(rec["prompt_tokens"])
                    c_tok_by_dt.loc[ts_obj] += int(rec["completion_tokens"])
                    calls_by_dt.loc[ts_obj] += int(rec["llm_calls"])

                # Next-day close-to-close hit rate check
                nxt_ret = float(r_cc.loc[pd.Timestamp(full_dates[i + 1]), sym])
                total_cnt += 1
                if side_val > 0:
                    long_cnt += 1
                if abs(side_val) > 0:
                    active_cnt += 1
                    if (side_val > 0 and nxt_ret > 0) or (side_val < 0 and nxt_ret < 0):
                        hits.append(1.0)
                    elif nxt_ret == 0:
                        hits.append(0.5)
                    else:
                        hits.append(0.0)

                # Equal-weight 1/12 allocation per stock (`+1/12`, `-1/12`, or `0` in L/S; `+1/12` or `0` in Long/Flat)
                w_ls_dict[sym].append(side_val / 12.0)
                w_lf_dict[sym].append(max(0.0, side_val) / 12.0)

            # Repeat last day's weight on terminal execution bar
            w_ls_dict[sym].append(w_ls_dict[sym][-1])
            w_lf_dict[sym].append(w_lf_dict[sym][-1])

        w_ls_df = pd.DataFrame(w_ls_dict, index=dt_idx)
        w_lf_df = pd.DataFrame(w_lf_dict, index=dt_idx)

        ret_same_lf, _ = simulate_multi_asset(w_lf_df, r_cc, rf_daily=rf, accrue_cash_rf=True, exec_mode="same_close", cost_bps=0.0)
        ret_sigclose_lf, _ = simulate_multi_asset(w_lf_df, r_cc, rf_daily=rf, accrue_cash_rf=True, exec_mode="close_lag1", cost_bps=0.0)
        ret_moo_lf, to_lf = simulate_multi_asset(w_lf_df, r_cc, r_co=r_co, r_oc=r_oc, rf_daily=rf, accrue_cash_rf=True, exec_mode="next_open", cost_bps=10.0)
        ret_lag2_lf, to_lag2_lf = simulate_multi_asset(w_lf_df, r_cc, rf_daily=rf, accrue_cash_rf=True, exec_mode="close_lag2", cost_bps=10.0)
        ret_moo_ls, to_ls = simulate_multi_asset(w_ls_df, r_cc, r_co=r_co, r_oc=r_oc, rf_daily=rf, accrue_cash_rf=True, exec_mode="next_open", cost_bps=10.0)

        m_same_lf = compute_metrics(ret_same_lf.iloc[:-1], rf_daily=rf, periods_per_year=252)
        m_sigclose_lf = compute_metrics(ret_sigclose_lf, rf_daily=rf, periods_per_year=252)
        m_moo_lf = compute_metrics(ret_moo_lf, rf_daily=rf, turnover=to_lf, periods_per_year=252)
        m_lag2_lf = compute_metrics(ret_lag2_lf, rf_daily=rf, turnover=to_lag2_lf, periods_per_year=252)
        m_moo_ls = compute_metrics(ret_moo_ls, rf_daily=rf, turnover=to_ls, periods_per_year=252)

        drag_10k = apply_daily_compute_drag(
            ret_moo_lf,
            p_tok_by_dt,
            c_tok_by_dt,
            calls_by_dt,
            initial_aum_usd=10_000.0,
            tier=tier,
            rf_daily=rf,
            periods_per_year=252,
        )
        drag_10k_frontier = apply_daily_compute_drag(
            ret_moo_lf,
            p_tok_by_dt,
            c_tok_by_dt,
            calls_by_dt,
            initial_aum_usd=10_000.0,
            tier=FRONTIER_API_TIER,
            rf_daily=rf,
            periods_per_year=252,
        )

        out_arms[arm] = {
            "directional_hit_rate": round(float(np.mean(hits)) if hits else 0.0, 4),
            "long_share": round(long_cnt / max(total_cnt, 1), 4),
            "active_share_ls": round(active_cnt / max(total_cnt, 1), 4),
            "cash_share_ls": round(1.0 - (active_cnt / max(total_cnt, 1)), 4),
            "cash_share_lf": round(1.0 - (long_cnt / max(total_cnt, 1)), 4),
            "lf_same_bar_sharpe_excess": round(m_same_lf.sharpe_excess, 3),
            "lf_same_bar_return": round(m_same_lf.total_return, 4),
            "lf_signal_close_fill_0bps_sharpe_excess": round(m_sigclose_lf.sharpe_excess, 3),
            "lf_signal_close_fill_0bps_return": round(m_sigclose_lf.total_return, 4),
            "lf_moo_10bps_sharpe_excess": round(m_moo_lf.sharpe_excess, 3),
            "lf_moo_10bps_return": round(m_moo_lf.total_return, 4),
            "lf_next_close_lag2_10bps_sharpe_excess": round(m_lag2_lf.sharpe_excess, 3),
            "lf_next_close_lag2_10bps_return": round(m_lag2_lf.total_return, 4),
            "lf_ann_turnover": round(m_moo_lf.ann_turnover, 2),
            "ls_moo_10bps_sharpe_excess": round(m_moo_ls.sharpe_excess, 3),
            "ls_moo_10bps_return": round(m_moo_ls.total_return, 4),
            "ls_ann_turnover": round(m_moo_ls.ann_turnover, 2),
            "drag_bps_10k_proxy_openrouter": drag_10k.annualized_drag_bps_on_initial_aum,
            "drag_bps_10k_frontier_ref": drag_10k_frontier.annualized_drag_bps_on_initial_aum,
            "net_lf_sharpe_after_compute_10k": round(drag_10k.net_sharpe_excess_after_compute, 3),
            "total_llm_calls": int(calls_by_dt.sum()),
            "total_prompt_tokens": int(p_tok_by_dt.sum()),
            "total_completion_tokens": int(c_tok_by_dt.sum()),
        }

    return {
        "window": {"start_date": start_date, "end_date": end_date, "n_signal_days": len(eval_dates), "n_stocks": len(DAILY_12_STOCKS)},
        "masked": masked,
        "masked_transcripts_checked": checked_masked,
        "live_configured_entity_leak_flags": entity_leak_count,
        "live_configured_year_flags": year_flag_count,
        "retained_360char_prefix_entity_leaks_strengthened": retained_prefix_entity_leak_count,
        "unretained_full_transcript_flag_records": unretained_flag_records,
        "arms": out_arms,
    }


def _compute_g1_g2_flip_rates(records: list[dict]) -> dict[str, dict]:
    """Compute exact bar-by-bar decision flip rates between G1 Unmasked and G2 100.0-Rebased Chart Masking across the 12 stocks."""
    unm: dict[tuple[str, str, str], str] = {}
    msk: dict[tuple[str, str, str], str] = {}
    for r in records:
        if r["panel"] == "B1_daily12_2024Q1_unmasked" and r["engine"] == "Qwen3.8-Flash-Next":
            unm[(r["arm"], r["symbol"], r["timestamp"])] = r["raw_rating"]
        elif r["panel"] == "B1_daily12_2024Q1_masked" and r["engine"] == "Qwen3.8-Flash-Next":
            msk[(r["arm"], r["symbol"], r["timestamp"])] = r["raw_rating"]

    out = {}
    for arm in ALL_ARMS:
        flips = 0
        tot = 0
        nvda_flips = 0
        nvda_tot = 0
        for (a, sym, dt), v_u in unm.items():
            if a != arm:
                continue
            v_m = msk.get((a, sym, dt))
            if v_m is None:
                continue
            tot += 1
            if v_u != v_m:
                flips += 1
            if sym == "NVDA":
                nvda_tot += 1
                if v_u != v_m:
                    nvda_flips += 1
        out[arm] = {
            "panel12_flip_rate": round(flips / max(tot, 1), 4),
            "nvda_flip_rate": round(nvda_flips / max(nvda_tot, 1), 4),
            "n_pairs": tot,
        }
    return out


def build_summary_report(store: SeriesStore, records: list[dict]) -> dict:
    total_calls = sum(int(r["llm_calls"]) for r in records)
    total_ptok = sum(int(r["prompt_tokens"]) for r in records)
    total_ctok = sum(int(r["completion_tokens"]) for r in records)
    total_rtok = sum(int(r["reasoning_tokens"]) for r in records)

    summary = {
        "schema": "qfin-audit-visual-phase2-summary/v1",
        "audit_release": "qfin-audit-wave2-v1",
        "totals": {
            "decision_points": len(records),
            "live_llm_and_vlm_calls": total_calls,
            "prompt_tokens": total_ptok,
            "completion_tokens": total_ctok,
            "reasoning_tokens": total_rtok,
        },
        "panel_A1_intraday_4h_post_weight_oos": {
            "Qwen3.8-Flash-Next_K3": _evaluate_intraday_panel(store, records, tf="4h", engine="Qwen3.8-Flash-Next", seeds=(42, 43, 44)),
            "gemma-4-26b_K1": _evaluate_intraday_panel(store, records, tf="4h", engine="gemma-4-26b", seeds=(42,)),
        },
        "panel_A2_intraday_1h_post_weight_oos": {
            "Qwen3.8-Flash-Next_K1": _evaluate_intraday_panel(store, records, tf="1h", engine="Qwen3.8-Flash-Next", seeds=(42,)),
        },
        "panel_B1_daily12_2024Q1_in_cutoff_vs_masked": {
            "unmasked_G1_G3": _evaluate_daily_12_panel(
                store, records, "B1_daily12_2024Q1_unmasked", "Qwen3.8-Flash-Next", "2024-01-24", "2024-03-20", masked=False
            ),
            "masked_G2_G3": _evaluate_daily_12_panel(
                store, records, "B1_daily12_2024Q1_masked", "Qwen3.8-Flash-Next", "2024-01-24", "2024-03-20", masked=True
            ),
            "g1_to_g2_flip_rates": _compute_g1_g2_flip_rates(records),
        },
        "panel_B2_daily12_2026Q4_post_weight_oos": {
            "Qwen3.8-Flash-Next": _evaluate_daily_12_panel(
                store, records, "B2_daily12_2026Q4_oos", "Qwen3.8-Flash-Next", "2026-10-16", "2026-12-11", masked=False
            ),
            "gemma-4-26b": _evaluate_daily_12_panel(
                store, records, "B2_daily12_2026Q4_oos", "gemma-4-26b", "2026-10-16", "2026-12-11", masked=False
            ),
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def print_compact_tables(summary: dict) -> None:
    t = summary["totals"]
    print(
        f"\n=== Phase 2 Visual Chart & Indicator Audit Summary ===\n"
        f"Decisions: {t['decision_points']:,} | Live VLM/LLM Calls: {t['live_llm_and_vlm_calls']:,} | "
        f"Tokens: {t['prompt_tokens']:,} prompt + {t['completion_tokens']:,} comp ({t['reasoning_tokens']} reasoning)"
    )

    for title, block in [
        ("Panel A1: 4h Synchronized US Equity Common Book (SPY+QQQ) & Single-Asset Diagnostics — Qwen3.8-Flash-Next (K=3)", summary["panel_A1_intraday_4h_post_weight_oos"]["Qwen3.8-Flash-Next_K3"]),
        ("Panel A1: 4h Synchronized US Equity Common Book (SPY+QQQ) & Single-Asset Diagnostics — gemma-4-26b", summary["panel_A1_intraday_4h_post_weight_oos"]["gemma-4-26b_K1"]),
        ("Panel A2: 1h Synchronized US Equity Common Book (SPY+QQQ) & Single-Asset Diagnostics — Qwen3.8-Flash-Next", summary["panel_A2_intraday_1h_post_weight_oos"]["Qwen3.8-Flash-Next_K1"]),
    ]:
        print(f"\n--- {title} ---")
        print(
            f"{'Arm':25s} | {'EqHit%':>6s} | {'SameBar':>8s} | {'SigCl0bp':>8s} | {'MOO_10bp':>9s} | "
            f"{'MOC_Lag2':>8s} | {'EqRet%':>7s} | {'TurnX':>7s} | {'BTC_Sh':>7s} | {'CL_Sh':>7s}"
        )
        for arm, row in block.items():
            eq = row["synchronized_us_equity_book_SPY_QQQ"]
            pa = row["per_asset_means"]
            print(
                f"{arm:25s} | {eq['mean_directional_hit_rate']*100:5.1f}% | "
                f"{eq['mean_same_bar_lookahead_sharpe']:+8.2f} | {eq['mean_signal_close_fill_0bps_sharpe']:+8.2f} | "
                f"{eq['mean_ls_next_open_10bps_sharpe']:+9.2f} | {eq['mean_ls_next_close_lag2_10bps_sharpe']:+8.2f} | "
                f"{eq['mean_ls_next_open_10bps_return']*100:+6.1f}% | {eq['mean_ann_turnover']:6.1f}x | "
                f"{pa['BTC']['mean_ls_next_open_10bps_sharpe']:+7.2f} | {pa['CL']['mean_ls_next_open_10bps_sharpe']:+7.2f}"
            )

    b1_u = summary["panel_B1_daily12_2024Q1_in_cutoff_vs_masked"]["unmasked_G1_G3"]["arms"]
    b1_m = summary["panel_B1_daily12_2024Q1_in_cutoff_vs_masked"]["masked_G2_G3"]["arms"]
    flips = summary["panel_B1_daily12_2024Q1_in_cutoff_vs_masked"]["g1_to_g2_flip_rates"]
    ent_leaks = summary["panel_B1_daily12_2024Q1_in_cutoff_vs_masked"]["masked_G2_G3"]["live_configured_entity_leak_flags"]
    yr_flags = summary["panel_B1_daily12_2024Q1_in_cutoff_vs_masked"]["masked_G2_G3"]["live_configured_year_flags"]
    checked = summary["panel_B1_daily12_2024Q1_in_cutoff_vs_masked"]["masked_G2_G3"]["masked_transcripts_checked"]
    print(
        f"\n--- Panel B1: 12-Stock Daily Equity 2024-Q1 (G1 Unmasked vs G2 Composite Masking; "
        f"EntityFlags: {ent_leaks}/{checked}, YearFlags: {yr_flags}/{checked}) ---"
    )
    print(f"{'Arm':25s} | {'Unm_LF_Sh':>9s} | {'Msk_LF_Sh':>9s} | {'Flip12%':>8s} | {'Unm_LS_Sh':>9s} | {'Msk_LS_Sh':>9s}")
    for arm in b1_u:
        fl = flips.get(arm, {}).get("panel12_flip_rate", 0.0) * 100.0
        print(
            f"{arm:25s} | {b1_u[arm]['lf_moo_10bps_sharpe_excess']:+9.2f} | {b1_m[arm]['lf_moo_10bps_sharpe_excess']:+9.2f} | "
            f"{fl:7.1f}% | {b1_u[arm]['ls_moo_10bps_sharpe_excess']:+9.2f} | {b1_m[arm]['ls_moo_10bps_sharpe_excess']:+9.2f}"
        )

    for eng in ("Qwen3.8-Flash-Next", "gemma-4-26b"):
        b2 = summary["panel_B2_daily12_2026Q4_post_weight_oos"][eng]["arms"]
        print(f"\n--- Panel B2: 12-Stock Daily Equity 2026-Q4 Strict Post-Weight OOS ({eng}) ---")
        print(f"{'Arm':25s} | {'Hit%':>6s} | {'Long%':>6s} | {'LF_MOO_Sh':>9s} | {'LF_Ret%':>8s} | {'LS_MOO_Sh':>9s} | {'LS_Ret%':>8s} | {'Drag(10k)':>10s}")
        for arm, row in b2.items():
            print(
                f"{arm:25s} | {row['directional_hit_rate']*100:5.1f}% | {row['long_share']*100:5.1f}% | "
                f"{row['lf_moo_10bps_sharpe_excess']:+9.2f} | {row['lf_moo_10bps_return']*100:+7.1f}% | "
                f"{row['ls_moo_10bps_sharpe_excess']:+9.2f} | {row['ls_moo_10bps_return']*100:+7.1f}% | "
                f"{row['drag_bps_10k_proxy_openrouter']:6.1f} bps"
            )


def main() -> None:
    p = argparse.ArgumentParser(description="Run or reproduce Phase 2 Visual Candlestick & Indicator Audit.")
    p.add_argument("--reproduce-only", action="store_true", help="Recompute summary tables offline from JSONL receipts (<2s).")
    p.add_argument("--qwen-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--gemma-url", default="http://127.0.0.1:8001/v1")
    p.add_argument("--qwen-workers", type=int, default=36)
    p.add_argument("--gemma-workers", type=int, default=12)
    args = p.parse_args()

    store = SeriesStore(ROOT)
    if args.reproduce_only:
        if RECEIPTS_PATH.exists():
            records = [json.loads(line) for line in RECEIPTS_PATH.read_text().splitlines() if line.strip()]
        elif RECEIPTS_GZ_PATH.exists():
            with gzip.open(RECEIPTS_GZ_PATH, "rt", encoding="utf-8") as gz_f:
                records = [json.loads(line) for line in gz_f if line.strip()]
        else:
            raise FileNotFoundError(f"Receipts file missing: {RECEIPTS_PATH} / {RECEIPTS_GZ_PATH}")
    else:
        records = execute_live_sweep(
            store,
            qwen_url=args.qwen_url,
            gemma_url=args.gemma_url,
            qwen_workers=args.qwen_workers,
            gemma_workers=args.gemma_workers,
        )

    summary = build_summary_report(store, records)
    print_compact_tables(summary)


if __name__ == "__main__":
    main()
