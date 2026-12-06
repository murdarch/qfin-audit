#!/usr/bin/env python3
"""Execute Commercial DTN IQFeed Individual-Contract Upgrade for Lane D (`#13, #14, #15`).

Privacy & Licensing Invariant:
- Reads licensed per-contract DTN CSVs strictly from host-private `0700` storage
  (default `$QFIN_AUDIT_DTN_DIR`, NEVER committed to git).
- Verifies all `7,085` internal `SHA256SUMS` digests BEFORE reading any contract CSV.
- Emits ONLY aggregate strategy/benchmark metrics, correlations, solver diagnostics, metadata-boundary
  disclosures, and cryptographic SHA-256 provenance digests into:
    - `workshop/qfin-audit/artifacts/lane_d_dtn_upgrade_results.json` (strict RFC 8259 JSON, `allow_nan=False`)
    - `workshop/qfin-audit/artifacts/lane_d_dtn_upgrade_report.md`
  with ZERO raw DTN prices, quotes, or redistributable bars!
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from qfin_audit.dtn_futures_rolls import (
    ContractSeries,
    build_backward_panama_series,
    build_cme_gold_fnd_rolled_series,
    build_kosch_delivery_avoidance_monthly_panel,
    sha256_bytes_of_file,
    verify_dtn_archive_manifest,
)
from qfin_audit.lane_d_futures import (
    _apply_f2f_execution_and_impact,
    _build_gold_f2f_series,
    _compute_gold_metrics_fail_closed,
    _compute_levy_area_matrix,
    _eval_kosch_panel,
    _evaluate_gold_f2f_frozen_126d_slices,
    _kosch_slice_metrics_dict,
    _load_kosch_author_panel,
    _solve_kalofolias_batch_worker,
    run_paper13_gold_f2f_audit,
)
from qfin_audit.metrics import compute_metrics
from run_cohort_phase2 import _sanitize_for_rfc8259_json

ROOT_DIR = Path(__file__).resolve().parent
RAW_PUBLIC_DIR = ROOT_DIR / "data" / "raw"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DEFAULT_DTN_DIR = Path(__import__("os").environ.get("QFIN_AUDIT_DTN_DIR", "./data/private_dtn"))

# Standard liquid active delivery months per exchange rulebook:
ACTIVE_DELIVERY_MONTHS: dict[str, set[int]] = {
    "GC": {2, 4, 6, 8, 10, 12},
    "SI": {3, 5, 7, 9, 12},
    "HG": {3, 5, 7, 9, 12},
    "PL": {1, 4, 7, 10},
    "PA": {3, 6, 9, 12},
    "CL": set(range(1, 13)),
    "BZ": set(range(1, 13)),
    "HO": set(range(1, 13)),
    "NG": set(range(1, 13)),
    "ZC": {3, 5, 7, 9, 12},
    "ZW": {3, 5, 7, 9, 12},
    "KE": {3, 5, 7, 9, 12},
    "MW": {3, 5, 7, 9, 12},
    "ZO": {3, 5, 7, 9, 12},
    "ZS": {1, 3, 5, 7, 8, 9, 11},
    "ZM": {1, 3, 5, 7, 8, 9, 10, 12},
    "ZL": {1, 3, 5, 7, 8, 9, 10, 12},
    "ZR": {1, 3, 5, 7, 9, 11},
    "CC": {3, 5, 7, 9, 12},
    "KC": {3, 5, 7, 9, 12},
    "SB": {3, 5, 7, 10},
    "CT": {3, 5, 7, 10, 12},
    "OJ": {1, 3, 5, 7, 9, 11},
    "LE": {2, 4, 6, 8, 10, 12},
    "HE": {2, 4, 5, 6, 7, 8, 10, 12},
    "DC": set(range(1, 13)),
    "ES": {3, 6, 9, 12},
    "NQ": {3, 6, 9, 12},
    "CAC40": set(range(1, 13)),
    "FESX": {3, 6, 9, 12},
    "FDAX": {3, 6, 9, 12},
}

# 27 of 28 Li & Ferreira (2025) Table 5 contracts available on DTN IQFeed (HKFE Hang Seng unentitled/absent):
PAPER15_DTN_ROOTS: tuple[str, ...] = (
    "ZL", "ZM", "SB", "ZR", "ZO", "MW", "KE", "KC", "OJ", "ZW", "ZC", "CC", "DC", "CT",  # 14 Ags
    "CL", "BZ", "NG",                                                                     # 3 Energy
    "CAC40", "NQ", "FESX", "FDAX", "ES",                                                  # 5 of 6 Equity Indices
    "PA", "PL", "HG", "SI", "GC",                                                         # 5 Metals
)

# Kosch & Forsberg (2026) 15 commodity symbols -> DTN root mapping:
KOSCH14_TO_DTN: dict[str, str] = {
    "CC": "CC",
    "CF": "KC",
    "CO": "CL",
    "CP": "HG",
    "CT": "CT",
    "GD": "GC",
    "HE": "HE",
    "HO": "HO",
    "LE": "LE",
    "NG": "NG",
    "SU": "SB",
    "SV": "SI",
    "ZC": "ZC",
    "ZS": "ZS",
    "ZW": "ZW",
}


def _load_contracts_for_root(
    dtn_dir: Path,
    ok_meta: pd.DataFrame,
    root: str,
    active_months_only: bool = True,
    strictly_positive_ohlc: bool = False,
) -> list[ContractSeries]:
    """Load per-contract daily histories for `root` while preserving monthly/daily boundary timestamps ( R1 & R5).

    Boundary invariant:
    - Strips ONLY literal all-zero non-trading vendor placeholder stubs where `open == 0, high == 0, low == 0,
      close == 0` (and `volume == 0` when present).
    - NEVER deletes an active trading date merely because `open <= 0` or `close <= 0` on that date (`strictly_positive_ohlc`
      retained in signature for caller compatibility without boundary-shifting row deletion; downstream consumers validate
      clock-specific quotes on exact boundary/held dates).
    - Passes available `expiration_date` and `first_notice_date` metadata fields to `ContractSeries`.
    """
    _ = strictly_positive_ohlc
    sub = ok_meta[ok_meta["root"] == root].copy()
    if active_months_only and root in ACTIVE_DELIVERY_MONTHS:
        sub = sub[sub["contract_month"].isin(ACTIVE_DELIVERY_MONTHS[root])]
    sub = sub.sort_values(["contract_year", "contract_month", "contract_symbol"])

    out: list[ContractSeries] = []
    for _, rw in sub.iterrows():
        df = pd.read_csv(dtn_dir / str(rw["csv_path"]))
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").set_index("date")
        # Strip ONLY literal non-missing all-zero vendor placeholder stubs (`open == 0, high == 0, low == 0, close == 0`
        # and `volume == 0` with `notna()` on every field — NEVER coercing missing `NaN` boundary quotes/volumes to `0.0`,
        # R5):
        if {"open", "high", "low", "close"}.issubset(df.columns):
            vol_lit_zero = (df["volume"].notna() & (df["volume"] == 0.0)) if "volume" in df.columns else True
            all_zero_stub = (
                df["open"].notna()
                & (df["open"] == 0.0)
                & df["high"].notna()
                & (df["high"] == 0.0)
                & df["low"].notna()
                & (df["low"] == 0.0)
                & df["close"].notna()
                & (df["close"] == 0.0)
                & vol_lit_zero
            )
            df = df[~all_zero_stub]
        if len(df) == 0:
            continue
        exp_raw = rw.get("expiration_date", None)
        fnd_raw = rw.get("first_notice_date", None)
        exp_ts = pd.Timestamp(exp_raw) if (exp_raw is not None and pd.notna(exp_raw) and str(exp_raw).strip()) else None
        fnd_ts = pd.Timestamp(fnd_raw) if (fnd_raw is not None and pd.notna(fnd_raw) and str(fnd_raw).strip()) else None
        out.append(
            ContractSeries(
                root=root,
                symbol=str(rw["contract_symbol"]),
                expiry_year=int(rw["contract_year"]),
                expiry_month=int(rw["contract_month"]),
                df=df,
                expiration_date=exp_ts,
                first_notice_date=fnd_ts,
            )
        )
    return out


def _evaluate_kosch_frozen_choices_on_panel(
    choices: list[str | None],
    ret_df: pd.DataFrame,
    one_way_bps: float,
    is_short: bool = False,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Evaluate a FROZEN monthly contract-choice vector (`choices`, fitted on `G1` `R_oc`) on an alternate
    realized return panel (`ret_df`, e.g. `R_nmoc` for `G2 MOC`) so ONLY the execution clock varies ( R3)."""
    c_rate = one_way_bps / 10000.0
    months = ret_df.index
    n_m = len(months)
    rets = np.zeros(n_m, dtype=float)
    tos = np.zeros(n_m, dtype=float)
    gross_lev = np.zeros(n_m, dtype=float)
    for t in range(120, n_m):
        s = choices[t]
        if s is None:
            continue
        val = ret_df[s].iloc[t] if s in ret_df.columns else np.nan
        if not np.isfinite(val):
            rets[t] = np.nan
            tos[t] = np.nan
            gross_lev[t] = np.nan
            continue
        gross_dir = -float(val) if is_short else float(val)
        rets[t] = (1.0 + gross_dir) * ((1.0 - c_rate) ** 2) - 1.0
        tos[t] = 2.0
        gross_lev[t] = 1.0
    dt_idx = months.to_timestamp("M")
    return pd.Series(rets, index=dt_idx), pd.Series(tos, index=dt_idx), pd.Series(gross_lev, index=dt_idx)


def compute_gold_close_lag2_participation_diagnostics(
    rolled_df: pd.DataFrame,
    w_decide: pd.Series,
    dw_turnover: pd.Series,
    eval_slice: slice,
    aum_usd: float = 1e9,
    contract_oz: float = 100.0,
    cost_bps_oneway: float = 0.0,
    impact_gamma: float = 0.0,
    vol_ewm: pd.Series | float | None = None,
) -> dict[str, object]:
    """Compute execution-timestamp-aligned (`Close[t-1]`) participation `Q / ADV20` for COMEX Gold `close_lag2`
    ( R10).

    Timestamp, drifted-inventory & contract-own ADV semantics:
    - On `close_lag2`, turnover `dw_turnover[t]` is recorded on return row `t` (`Close[t-1] -> Close[t]`), so its
      economic fill occurs at **`Close[t-1]`**, NOT `Close[t]`.
    - Tracks exact pre-rebalance drifted inventory `w_pre_rebal[t]` (`asset_end / nav_ratio` carried across `t-2 -> t-1`,
      matching `metrics.simulate_multi_asset` identically) so bimonthly roll days liquidate actual pre-trade inventory
      `|w_pre_rebal[t]|` on the outgoing contract and open `|w_decide[t-2]|` on the incoming contract at `Close[t-1]`.
    - When contract-own ADV columns (`fill_adv20_prev`, `outgoing_adv20_prev`) are present in `rolled_df`, NEVER silently
      borrows stitched or cross-contract ADV when `< 5` usable volume bars exist; unavailable own-ADV events remain `NaN`
      and are counted explicitly in `missing_own_adv_signal_trade_days_count` / `missing_own_adv_trade_or_roll_days_count`.
    """
    r_idx = pd.to_datetime(rolled_df["date"])
    raw_c = pd.Series(rolled_df["raw_close"].to_numpy(dtype=float), index=r_idx)
    vol_s = pd.Series(rolled_df["volume"].to_numpy(dtype=float), index=r_idx)
    stitched_adv20_prev = vol_s.rolling(20, min_periods=5).mean().shift(1)

    if "fill_close_prev" in rolled_df.columns:
        fill_c_prev = pd.Series(rolled_df["fill_close_prev"].to_numpy(dtype=float), index=r_idx)
    else:
        fill_c_prev = raw_c.shift(1)

    has_contract_own_adv = "fill_adv20_prev" in rolled_df.columns
    if has_contract_own_adv:
        fill_adv_prev = pd.Series(rolled_df["fill_adv20_prev"].to_numpy(dtype=float), index=r_idx)
        adv_source_label = "contract_own_trailing_20d_adv_min5_no_cross_contract_fallback"
    else:
        fill_adv_prev = stitched_adv20_prev
        adv_source_label = "single_series_trailing_20d_adv_min5_no_contract_columns_supplied"

    # Reconstruct exact pre-trade drifted holdings `w_pre_rebal[t]` at `Close[t-1]` matching `metrics.simulate_multi_asset`,
    # propagating unavailable (`NaN`) returns on held bars rather than substituting `0.0` ( R1/2):
    if "r_cc" in rolled_df.columns:
        rcc_arr = pd.Series(rolled_df["r_cc"].to_numpy(dtype=float)).to_numpy(dtype=float, copy=True)
        rcc_arr[0] = 0.0
    elif "fill_close_prev" in rolled_df.columns:
        fc_np = fill_c_prev.to_numpy(dtype=float, copy=True)
        rc_np = raw_c.to_numpy(dtype=float, copy=True)
        rcc_arr = np.where(np.isfinite(fc_np) & (fc_np > 0.0) & np.isfinite(rc_np), (rc_np / fc_np) - 1.0, np.nan)
        rcc_arr[0] = 0.0
    else:
        rcc_arr = raw_c.pct_change().to_numpy(dtype=float, copy=True)
        rcc_arr[0] = 0.0

    w_arr = w_decide.reindex(r_idx).fillna(0.0).to_numpy(dtype=float)
    c_rate = cost_bps_oneway / 10000.0
    imp_g = float(impact_gamma)
    if isinstance(vol_ewm, pd.Series):
        ivol_arr = vol_ewm.shift(2).reindex(r_idx).ffill().fillna(0.01).to_numpy(dtype=float)
    elif vol_ewm is not None:
        ivol_arr = np.full(len(r_idx), float(vol_ewm), dtype=float)
    else:
        ivol_arr = np.full(len(r_idx), 0.01, dtype=float)
    w_pre_arr = np.zeros(len(r_idx), dtype=float)
    w_post_arr = np.zeros(len(r_idx), dtype=float)
    w_curr = 0.0
    is_bankrupt = False
    is_unavail = False
    for i_bar in range(2, len(r_idx)):
        if is_bankrupt:
            # Absorbing simulator state ( R10 & #2-#3): once `nav <= 1e-12` (including
            # linear/nonlinear cost-induced default!), BOTH outgoing pre-trade holdings AND incoming target allocations
            # remain `0.0` (never resurrecting an incoming roll leg from `w_decide`)!
            w_pre_arr[i_bar] = 0.0
            w_post_arr[i_bar] = 0.0
            continue
        if is_unavail:
            w_pre_arr[i_bar] = np.nan
            w_post_arr[i_bar] = np.nan
            continue
        w_pre_arr[i_bar] = abs(w_curr)
        w_tgt = float(w_arr[i_bar - 2])
        to_i = abs(w_tgt - w_curr)
        imp_i = (imp_g * float(ivol_arr[i_bar]) * (to_i ** 1.5)) if (imp_g > 0.0 and to_i > 0.0) else 0.0
        fee_i = to_i * c_rate + imp_i
        cash_i = 1.0 - w_tgt - fee_i
        # Evaluate known post-cost default (`1.0 - fee_i <= 1e-12` #2-#3 & #3) BEFORE checking missing `rcc_arr[i_bar]`:
        if (w_tgt + cash_i) <= 1e-12:
            w_post_arr[i_bar] = 0.0
            w_curr = 0.0
            is_bankrupt = True
            continue
        w_post_arr[i_bar] = abs(w_tgt)
        if abs(w_tgt) > 1e-12 and not np.isfinite(float(rcc_arr[i_bar])):
            w_curr = np.nan
            is_unavail = True
            continue
        r_bar_i = float(rcc_arr[i_bar]) if np.isfinite(float(rcc_arr[i_bar])) else 0.0
        asset_end = w_tgt * (1.0 + r_bar_i)
        nav_i = asset_end + cash_i
        if nav_i <= 1e-12:
            w_curr = 0.0
            is_bankrupt = True
        else:
            w_curr = asset_end / nav_i

    dw_sub_raw = dw_turnover.loc[eval_slice]
    w_new_sub = pd.Series(w_post_arr, index=r_idx).reindex(dw_sub_raw.index)
    w_pre_sub = pd.Series(w_pre_arr, index=r_idx).reindex(dw_sub_raw.index)
    w_pre_unknown = w_pre_sub.isna()

    # Unknown pre-trade inventory invalidates ordinary non-roll rebalance quantity `dw_sub` too ( #5):
    # even if a caller supplied a zero-filled `dw_turnover` series (`0.3` on `0.5 -> 0.8`), once `w_pre_sub` is `NaN`
    # (`unavailable` after an unquoted held bar), the exact rebalance trade size `|w_tgt - w_pre|` is unknown (`NaN`)!
    dw_sub = dw_sub_raw.where(~w_pre_unknown, np.nan)
    c_in_raw = fill_c_prev.reindex(dw_sub.index)
    c_in = c_in_raw.where(np.isfinite(c_in_raw) & (c_in_raw > 0.0), np.nan)
    adv_in_raw = fill_adv_prev.reindex(dw_sub.index)
    adv_in_valid = adv_in_raw.where(np.isfinite(adv_in_raw) & (adv_in_raw > 0.0), np.nan)
    sig_part = (dw_sub * aum_usd) / (c_in * contract_oz * adv_in_valid)
    sig_trade_mask = (dw_sub_raw.isna()) | w_pre_unknown | (dw_sub_raw.fillna(0.0) > 1e-9)
    missing_sig_adv_cnt = int((sig_trade_mask & ~np.isfinite(sig_part)).sum())
    nonzero_sig = sig_part[sig_trade_mask & np.isfinite(sig_part)].dropna()

    if "roll_at_prev_close" in rolled_df.columns:
        roll_flag = pd.Series(rolled_df["roll_at_prev_close"].to_numpy(dtype=bool), index=r_idx).reindex(dw_sub.index).fillna(False)
        c_out_raw = pd.Series(rolled_df["outgoing_close_prev"].to_numpy(dtype=float), index=r_idx).reindex(dw_sub.index)
        c_out = c_out_raw.where(np.isfinite(c_out_raw) & (c_out_raw > 0.0), np.nan)
        if "outgoing_adv20_prev" in rolled_df.columns:
            adv_out_raw = pd.Series(rolled_df["outgoing_adv20_prev"].to_numpy(dtype=float), index=r_idx).reindex(dw_sub.index)
        else:
            adv_out_raw = stitched_adv20_prev.reindex(dw_sub.index)
        adv_out_valid = adv_out_raw.where(np.isfinite(adv_out_raw) & (adv_out_raw > 0.0), np.nan)
    else:
        roll_flag = pd.Series(False, index=dw_sub.index)
        c_out = c_in
        adv_out_valid = adv_in_valid

    w_pre_active = w_pre_unknown | (w_pre_sub.fillna(0.0) > 1e-9)
    w_new_unknown = w_new_sub.isna()
    w_new_active = w_new_unknown | (w_new_sub.fillna(0.0) > 1e-9)

    out_leg = pd.Series(
        np.where(
            w_pre_unknown,
            np.nan,
            np.where(w_pre_sub.fillna(0.0) > 1e-9, (w_pre_sub * aum_usd) / (c_out * contract_oz * adv_out_valid), 0.0),
        ),
        index=dw_sub.index,
    )
    in_leg = pd.Series(
        np.where(
            w_new_unknown,
            np.nan,
            np.where(w_new_sub.fillna(0.0) > 1e-9, (w_new_sub * aum_usd) / (c_in * contract_oz * adv_in_valid), 0.0),
        ),
        index=dw_sub.index,
    )
    roll_leg_part = out_leg + in_leg
    combined_part = pd.Series(np.where(roll_flag, roll_leg_part, sig_part), index=dw_sub.index)
    active_event = sig_trade_mask | (roll_flag & (w_pre_active | w_new_active))
    missing_comb_adv_cnt = int((active_event & ~np.isfinite(combined_part)).sum())
    nonzero_comb = combined_part[active_event & np.isfinite(combined_part)].dropna()

    return {
        "fill_timestamp_alignment": f"Close[t-1] contract price and {adv_source_label} for close_lag2 turnover/rolls recorded on row t",
        "adv_source": adv_source_label,
        "median_q_over_adv20_on_trade_days": float(nonzero_sig.median()) if len(nonzero_sig) else None,
        "p95_q_over_adv20_on_trade_days": float(np.percentile(nonzero_sig, 95)) if len(nonzero_sig) else None,
        "trade_days_count": int(len(nonzero_sig)),
        "missing_own_adv_signal_trade_days_count": missing_sig_adv_cnt,
        "roll_inclusive_median_q_over_adv20_on_trade_or_roll_days": float(nonzero_comb.median()) if len(nonzero_comb) else None,
        "roll_inclusive_p95_q_over_adv20_on_trade_or_roll_days": float(np.percentile(nonzero_comb, 95)) if len(nonzero_comb) else None,
        "trade_or_active_roll_days_count": int(len(nonzero_comb)),
        "missing_own_adv_trade_or_roll_days_count": missing_comb_adv_cnt,
        "note": (
            "Diagnostic participation check at $1B notional AUM (COMEX Chapter 113 100-oz unit) aligned to Close[t-1] "
            "execution prices, exact drifted pre-trade roll inventory, and contract-own 20d ADV without silent cross-contract "
            "fallback; primary return series retains the disclosed reduced-form gamma*vol*|dw|^{1.5} impact proxy."
        ),
    }


def run_paper13_dtn_gold_audit(dtn_dir: Path, ok_meta: pd.DataFrame) -> dict:
    """Paper #13 (`arXiv:2511.08571v1`, Singha et al.) on commercial DTN COMEX `QGC` benchmark contracts."""
    gc_contracts = _load_contracts_for_root(dtn_dir, ok_meta, "GC", active_months_only=True, strictly_positive_ohlc=False)
    rolled_2bd = build_cme_gold_fnd_rolled_series(
        gc_contracts, benchmark_months_only=True, start_date="2004-01-01", end_date="2026-11-30", roll_bdays_before_fnd=2
    )
    gc_df = rolled_2bd["df"][["date", "open", "high", "low", "close", "volume"]].copy()
    rolled_idx = pd.to_datetime(rolled_2bd["df"]["date"])
    r_cc_true = pd.Series(rolled_2bd["df"]["r_cc"].to_numpy(dtype=float), index=rolled_idx)

    # Pure roll-offset sensitivity (`roll_bdays_before_fnd=5`), preserving identical ratio-adjusted true OHLCV ( R6):
    rolled_5bd = build_cme_gold_fnd_rolled_series(
        gc_contracts, benchmark_months_only=True, start_date="2004-01-01", end_date="2026-11-30", roll_bdays_before_fnd=5
    )
    gc_df_5bd = rolled_5bd["df"][["date", "open", "high", "low", "close", "volume"]].copy()

    in_slice_carried = slice("2015-01-02", "2025-10-31")
    in_raw_cutoff_slice = slice("2015-01-02", "2025-09-16")
    post_raw_cutoff_slice = slice("2025-09-17", "2026-11-27")
    strict_post_pub_slice = slice("2025-11-12", "2026-11-27")

    frozen_126d_clar = _evaluate_gold_f2f_frozen_126d_slices(
        gc_df, exec_mode="close_lag2_clarification", cost_bps_oneway=0.35, impact_gamma=0.02,
        flat_carry_after="2025-09-16", eval_start="2015-01-02", eval_end="2025-10-31",
    )
    frozen_126d_t0 = _evaluate_gold_f2f_frozen_126d_slices(
        gc_df, exec_mode="same_close_t0", cost_bps_oneway=0.35, impact_gamma=0.02,
        flat_carry_after="2025-09-16", eval_start="2015-01-02", eval_end="2025-10-31",
    )

    net_clar_t2, to_clar_t2, w_clar_t2, diag_clar = _build_gold_f2f_series(
        gc_df, exec_mode="close_lag2_clarification", cost_bps_oneway=0.35, impact_gamma=0.02, flat_carry_after="2025-09-16", step_days=21
    )
    net_tab4_t1, to_tab4_t1, w_tab4_t1, diag_tab4_t1 = _build_gold_f2f_series(
        gc_df, exec_mode="close_lag1_t1", cost_bps_oneway=0.35, impact_gamma=0.02, flat_carry_after="2025-09-16", step_days=21
    )
    net_tab4_t0, to_tab4_t0, w_tab4_t0, diag_tab4_t0 = _build_gold_f2f_series(
        gc_df, exec_mode="same_close_t0", cost_bps_oneway=0.35, impact_gamma=0.02, flat_carry_after="2025-09-16", step_days=21
    )
    net_5bd_clar, to_5bd_clar, w_5bd_clar, diag_5bd_clar = _build_gold_f2f_series(
        gc_df_5bd, exec_mode="close_lag2_clarification", cost_bps_oneway=0.35, impact_gamma=0.02, flat_carry_after="2025-09-16", step_days=21
    )

    _gold_metrics_fail_closed = _compute_gold_metrics_fail_closed

    m_g1_clar_t2 = _gold_metrics_fail_closed(
        net_clar_t2, in_slice_carried, to_clar_t2, diag_clar["w_exec"], "DTN_G1_clarification_close_lag2_carried"
    )
    m_g1_tab4_t1 = _gold_metrics_fail_closed(
        net_tab4_t1, in_slice_carried, to_tab4_t1, diag_tab4_t1["w_exec"], "DTN_G1_table4_T1_close_lag1_carried"
    )
    m_g1_tab4_t0 = _gold_metrics_fail_closed(
        net_tab4_t0, in_slice_carried, to_tab4_t0, diag_tab4_t0["w_exec"], "DTN_G1_table4_T0_noncausal_same_close_diagnostic_carried"
    )
    m_g1_5bd_sens = _gold_metrics_fail_closed(
        net_5bd_clar, in_slice_carried, to_5bd_clar, diag_5bd_clar["w_exec"], "Sensitivity_DTN_5bd_pre_fnd_roll_clarification"
    )
    m_gold_bh = _gold_metrics_fail_closed(diag_clar["r_cc"], in_slice_carried, None, 1.0, "DTN_G1_benchmark_Gold_BH_carried")

    net_g2_moo, to_g2_moo, w_g2_moo, diag_g2_moo = _build_gold_f2f_series(
        gc_df, exec_mode="next_open", cost_bps_oneway=0.35, impact_gamma=0.02, flat_carry_after="2025-09-16", step_days=21
    )
    m_g2_moo = _gold_metrics_fail_closed(
        net_g2_moo, in_slice_carried, to_g2_moo, diag_g2_moo["w_exec"], "DTN_G2_moo_carried"
    )

    net_g3, to_g3, w_g3, diag_g3 = _build_gold_f2f_series(
        gc_df, exec_mode="next_open", cost_bps_oneway=5.0, impact_gamma=0.02, flat_carry_after=None, step_days=21
    )
    m_g3 = _gold_metrics_fail_closed(
        net_g3, in_raw_cutoff_slice, to_g3, diag_g3["w_exec"], "DTN_G3_causal_moo_5bps_raw_cutoff_20250916"
    )

    net_g4_10, to_g4_10, w_g4_exec_10 = _apply_f2f_execution_and_impact(
        w_g3, diag_g3["r_cc"], diag_g3["r_co"], diag_g3["r_oc"], diag_g3["vol_ewm"],
        exec_mode="next_open", cost_bps_oneway=10.0, impact_gamma=0.02, return_executed_gross=True,
    )
    net_g4_25, to_g4_25, w_g4_exec_25 = _apply_f2f_execution_and_impact(
        w_g3, diag_g3["r_cc"], diag_g3["r_co"], diag_g3["r_oc"], diag_g3["vol_ewm"],
        exec_mode="next_open", cost_bps_oneway=25.0, impact_gamma=0.02, return_executed_gross=True,
    )

    m_g4a_10 = _gold_metrics_fail_closed(
        net_g4_10, post_raw_cutoff_slice, to_g4_10, w_g4_exec_10, "DTN_G4a_post_cutoff_20250917_10bps"
    )
    m_g4a_25 = _gold_metrics_fail_closed(
        net_g4_25, post_raw_cutoff_slice, to_g4_25, w_g4_exec_25, "DTN_G4a_post_cutoff_20250917_25bps"
    )
    m_g4a_bh = _gold_metrics_fail_closed(r_cc_true, post_raw_cutoff_slice, None, 1.0, "DTN_G4a_benchmark_Gold_BH")

    m_g4b_10 = _gold_metrics_fail_closed(
        net_g4_10, strict_post_pub_slice, to_g4_10, w_g4_exec_10, "DTN_G4b_post_v1_20251112_10bps"
    )
    m_g4b_25 = _gold_metrics_fail_closed(
        net_g4_25, strict_post_pub_slice, to_g4_25, w_g4_exec_25, "DTN_G4b_post_v1_20251112_25bps"
    )
    m_g4b_bh = _gold_metrics_fail_closed(r_cc_true, strict_post_pub_slice, None, 1.0, "DTN_G4b_benchmark_Gold_BH")

    cap_diag = compute_gold_close_lag2_participation_diagnostics(
        rolled_2bd["df"],
        w_clar_t2,
        to_clar_t2,
        in_raw_cutoff_slice,
        aum_usd=1e9,
        contract_oz=100.0,
        cost_bps_oneway=0.35,
        impact_gamma=0.02,
        vol_ewm=diag_clar["vol_ewm"],
    )

    # Same-policy public Yahoo `GC.csv` causal & `same_close_t0` comparators under BOTH the unified R9 post-close daily-bar
    # stop policy ( R9) AND current live-cash nonlinear market-impact accounting ( #2 & #4),
    # keeping immutable `58c89ea` frozen pre-R9 / pre-live-impact values labeled separately without historical rewrite!
    pub_gc_csv = RAW_PUBLIC_DIR / "futures" / "GC.csv"
    yahoo_t0_same_policy_dict: dict | None = None
    yahoo_same_policy_gates: dict | None = None
    if pub_gc_csv.is_file():
        pub_full = run_paper13_gold_f2f_audit(RAW_PUBLIC_DIR)
        yahoo_t0_same_policy_dict = dict(pub_full["G1_table4_T0_arm"])
        yahoo_t0_same_policy_dict["label"] = "Yahoo_G1_table4_T0_same_policy_unified_stop_live_impact_carried"
        yahoo_same_policy_gates = {
            "G1": pub_full["G1"],
            "G2": pub_full["G2"],
            "G3": pub_full["G3"],
            "G4": {
                "oos_10bps": pub_full["G4"]["oos_10bps"],
                "oos_25bps": pub_full["G4"]["oos_25bps"],
                "benchmark": pub_full["G4"]["benchmark"],
                "post_cutoff_extension": pub_full["G4"]["post_cutoff_extension"],
            },
        }

    return {
        "paper_id": "arXiv:2511.08571v1",
        "dtn_fidelity": (
            f"commercial_dtn_individual_qgc_contracts_rule706c_calendar_fnd_proxy "
            f"({len(gc_contracts)} active benchmark COMEX QGC contracts [G,J,M,Q,V,Z] out of 345 total QGC contract CSVs; "
            f"rolled 2 weekday business days prior to joint NYMEX/COMEX Chapter 7 Rule 706.C calendar-formula First Notice Day "
            f"[last weekday business day of month preceding delivery month, applicable via COMEX Gold Chapter 113 delivery procedures; "
            f"Chapter 113 defines the 100-oz unit]; qualified as an archive-independent weekday BMonthEnd/BDay calendar-formula FND proxy "
            f"on vendor HDT Close bars because historical vendor FND/expired LTD and separate 26-year settlement columns are blank and "
            f"BMonthEnd/BDay is not a certified historical CME holiday calendar, while unquoted-cutoff deferral vs permanent-truncation "
            f"classification inspects later outgoing quotes in [dt, end_date] [retrospective archive-availability classification, with "
            f"permanent truncation propagating unavailable through adjusted OHLCV and held execution]; 5-BD pre-FND roll sensitivity "
            f"preserves true ratio-adjusted OHLCV; non-causal T+0 arm uses unified post-close daily-bar stop timing and cannot identify "
            f"the authors' private implementation)"
        ),
        "contracts_loaded_count": len(gc_contracts),
        "roll_count_2004_2026": rolled_2bd["roll_count"],
        "unquoted_roll_deferrals_count_2004_2026": int(rolled_2bd.get("unquoted_roll_deferrals_count", 0)),
        "unquoted_outgoing_roll_count_2004_2026": int(rolled_2bd.get("unquoted_outgoing_roll_count", 0)),
        "roll_count_5bd_sensitivity_2004_2026": rolled_5bd["roll_count"],
        "G1": m_g1_clar_t2.to_dict(),
        "G1_table4_T1_close_lag1_arm": m_g1_tab4_t1.to_dict(),
        "G1_table4_T0_same_close_lookahead_arm": m_g1_tab4_t0.to_dict(),
        "G1_public_yahoo_T0_same_policy_unified_stop": yahoo_t0_same_policy_dict,
        "public_yahoo_same_policy_live_impact_gates": yahoo_same_policy_gates,
        "G1_5bd_roll_sensitivity": m_g1_5bd_sens.to_dict(),
        "G1_benchmark": m_gold_bh.to_dict(),
        "G1_frozen_126d_slice_summary": {
            "clarification_close_lag2": frozen_126d_clar["per_slice_sharpe_summary"],
            "table4_T0_same_close_lookahead": frozen_126d_t0["per_slice_sharpe_summary"],
        },
        "G2": {"moo": m_g2_moo.to_dict(), "moc": m_g1_clar_t2.to_dict()},
        "G3": m_g3.to_dict(),
        "G4": {
            "window": "2025-11-12..2026-11-27 (strict post-v1 submission 2025-11-11)",
            "oos_10bps": m_g4b_10.to_dict(),
            "oos_25bps": m_g4b_25.to_dict(),
            "benchmark": m_g4b_bh.to_dict(),
            "post_cutoff_extension": {
                "window": "2025-09-17..2026-11-27",
                "oos_10bps": m_g4a_10.to_dict(),
                "oos_25bps": m_g4a_25.to_dict(),
                "benchmark": m_g4a_bh.to_dict(),
            },
        },
        "capacity_participation_check_1b_aum": cap_diag,
    }


def run_paper14_dtn_seasonality_audit(dtn_dir: Path, ok_meta: pd.DataFrame, public_raw_dir: Path) -> dict:
    """Paper #14 (`arXiv:2609.12227v1`, Kosch & Forsberg) on 15 commercial DTN commodity contract roots."""
    c_by_sym: dict[str, list[ContractSeries]] = {}
    contract_counts: dict[str, int] = {}
    for ksym, droot in KOSCH14_TO_DTN.items():
        clist = _load_contracts_for_root(dtn_dir, ok_meta, droot, active_months_only=False, strictly_positive_ohlc=False)
        c_by_sym[ksym] = [
            ContractSeries(ksym, c.symbol, c.expiry_year, c.expiry_month, c.df, c.expiration_date, c.first_notice_date)
            for c in clist
        ]
        contract_counts[ksym] = len(clist)

    # Primary conditional source construction (`>= +2m`, retrospective `>= 14d` post-month coverage, and pinned `ca66dc66`
    # `min_avg_volume = 1000.0` lots without silent OI fallback):
    dtn_panel = build_kosch_delivery_avoidance_monthly_panel(
        c_by_sym, obs_start_ym="2006-01", obs_end_ym="2026-10", min_post_month_coverage_days=14, min_avg_volume=1000.0
    )
    R_oc = dtn_panel["R_oc"]
    R_nmoc = dtn_panel["R_nmoc"]

    warmup_nan_count = int(R_oc.loc["2006-01":"2015-12"].isna().sum().sum())
    eval_nan_count = int(R_oc.loc["2016-01":"2026-10"].isna().sum().sum())
    eval_nmoc_nan_count = int(R_nmoc.loc["2016-01":"2026-10"].isna().sum().sum())

    # Also build explicitly labeled vendor pit-to-Globex OI-bridged sensitivity (`pit_electronic_oi_fallback_min = 10000.0`,
    # exercised ONLY on 17 `LE` 2006-01..2007-05 warmup months where DTN electronic-only volume < 1000 vs TradingCharts pit+electronic > 12000):
    dtn_oi_sens = build_kosch_delivery_avoidance_monthly_panel(
        c_by_sym,
        obs_start_ym="2006-01",
        obs_end_ym="2026-10",
        min_post_month_coverage_days=14,
        min_avg_volume=1000.0,
        pit_electronic_oi_fallback_min=10000.0,
    )

    kosch_auth = _load_kosch_author_panel(public_raw_dir / "kosch_ref")
    corr_vs_author: dict[str, float] = {}
    mae_vs_author: dict[str, float] = {}
    if kosch_auth is not None:
        common_p = kosch_auth.loc["2006-01":"2024-12"].index
        for s in sorted(KOSCH14_TO_DTN.keys()):
            a_s = kosch_auth.loc[common_p, s]
            d_s = R_oc.loc[common_p, s]
            valid_pair = a_s.notna() & d_s.notna()
            corr_vs_author[s] = round(float(a_s[valid_pair].corr(d_s[valid_pair])), 6)
            mae_vs_author[s] = round(float((a_s[valid_pair] - d_s[valid_pair]).abs().mean()), 6)

    runs_oc = _eval_kosch_panel(R_oc)
    choices_oc: list[str | None] = runs_oc["dvr_long_choices"]  # type: ignore[assignment]
    # CRITICAL CLOCK ISOLATION ( R3): freeze `G1` `R_oc` policy choices and substitute ONLY `R_nmoc` execution returns!
    ret_dvr_moc, to_dvr_moc, gl_dvr_moc = _evaluate_kosch_frozen_choices_on_panel(
        choices_oc, R_nmoc, one_way_bps=8.6, is_short=False
    )

    c_86 = 0.00086
    c_10 = 0.00100
    c_25 = 0.00250
    ew_gross = R_oc.iloc[120:].mean(axis=1, skipna=False)
    ew_86 = (1.0 + ew_gross) * ((1.0 - c_86) ** 2) - 1.0
    ew_10 = (1.0 + ew_gross) * ((1.0 - c_10) ** 2) - 1.0
    ew_25 = (1.0 + ew_gross) * ((1.0 - c_25) ** 2) - 1.0
    for s_ew in (ew_86, ew_10, ew_25):
        s_ew.index = R_oc.index[120:].to_timestamp("M")
    to_ew = pd.Series(2.0, index=ew_86.index, dtype=float)
    gl_ew = pd.Series(1.0, index=ew_86.index, dtype=float)

    in_slc = slice("2016-01-01", "2024-12-31")
    g4a_slc = slice("2025-01-01", "2026-10-31")
    g4b_slc = slice("2026-10-01", "2026-10-31")

    ret_dvr_86, to_dvr_86, gl_dvr_86 = runs_oc["dvr_long_86bps"]  # type: ignore[misc]
    ret_ssa_86, to_ssa_86, gl_ssa_86 = runs_oc["ssa_long_86bps"]  # type: ignore[misc]
    ret_dvr_10, to_dvr_10, gl_dvr_10 = runs_oc["dvr_long_10bps"]  # type: ignore[misc]
    ret_dvr_25, to_dvr_25, gl_dvr_25 = runs_oc["dvr_long_25bps"]  # type: ignore[misc]

    runs_oi_sens = _eval_kosch_panel(dtn_oi_sens["R_oc"])
    r_oi_86, to_oi_86, gl_oi_86 = runs_oi_sens["dvr_long_86bps"]  # type: ignore[misc]

    # Informational Nov 2026 (`min_post_month_coverage_days = 0` on final archive month `2026-11`, `n=2m` post-v1):
    dtn_nov = build_kosch_delivery_avoidance_monthly_panel(
        c_by_sym, obs_start_ym="2006-01", obs_end_ym="2026-11", min_post_month_coverage_days=0, min_avg_volume=1000.0
    )
    runs_nov = _eval_kosch_panel(dtn_nov["R_oc"])
    r_nov10, to_nov10, gl_nov10 = runs_nov["dvr_long_10bps"]  # type: ignore[misc]
    nov_2m_sens = _kosch_slice_metrics_dict(
        r_nov10, to_nov10, gl_nov10, slice("2026-10-01", "2026-11-30"),
        "Sensitivity_DTN_2m_Oct_Nov_2026_unscreened_tail_10bps",
    )

    return {
        "paper_id": "arXiv:2609.12227v1",
        "dtn_fidelity": (
            "commercial_dtn_15_commodity_conditional_source_rule_panel "
            "(15 US commodity roots constructed from individual DTN delivery contracts via pinned ca66dc66 rules: "
            "nearest contract with nominal delivery month >= observation_month + 2, retrospective >= 14 calendar days "
            "observed post-month-end coverage, and average in-month daily volume >= 1,000 lots without silent boundary-row "
            "deletion; explicitly qualified as a conditional retrospective source-rule reconstruction on HDT Open/Close bars "
            "rather than a Day-1 PIT or certified-settlement panel; 17 warmup months of LE in 2006-01..2007-05 have DTN "
            "electronic-only volume < 1,000 during CME pit-to-Globex transition and remain NaN in primary G1 [with OI>=10k "
            "warmup-bridged sensitivity reported separately]; G2 MOC freezes G1 OC choices; G3 is the clean same-policy "
            "8.6bps pass-through while 10bps MOO is reported separately as a cost-only sensitivity)"
        ),
        "contracts_loaded_by_commodity": contract_counts,
        "warmup_unmatched_volume1000_months_count": warmup_nan_count,
        "eval_window_missing_boundary_count": {"oc": eval_nan_count, "nmoc": eval_nmoc_nan_count},
        "correlation_vs_author_ca66dc66_2006_2024": corr_vs_author,
        "mean_abs_return_diff_vs_author_2006_2024": mae_vs_author,
        "G1": _kosch_slice_metrics_dict(ret_dvr_86, to_dvr_86, gl_dvr_86, in_slc, "DTN_G1_DVR_Long_MOO_8.6bps"),
        "G1_ssa_long": _kosch_slice_metrics_dict(ret_ssa_86, to_ssa_86, gl_ssa_86, in_slc, "DTN_G1_SSA_Long_MOO_8.6bps"),
        "G1_benchmark": _kosch_slice_metrics_dict(ew_86, to_ew, gl_ew, in_slc, "DTN_G1_EW_15_Commodities_8.6bps"),
        "G1_le_2006_2007_oi_bridged_sensitivity": _kosch_slice_metrics_dict(
            r_oi_86, to_oi_86, gl_oi_86, in_slc, "Sensitivity_DTN_G1_LE_2006_07_OI10k_Bridged_8.6bps"
        ),
        "G2": {
            "moo": _kosch_slice_metrics_dict(ret_dvr_86, to_dvr_86, gl_dvr_86, in_slc, "DTN_G2_DVR_Long_Day1_MOO_8.6bps"),
            "moc": _kosch_slice_metrics_dict(ret_dvr_moc, to_dvr_moc, gl_dvr_moc, in_slc, "DTN_G2_DVR_Long_Frozen_OC_Policy_Day1_MOC_8.6bps"),
        },
        "G3": _kosch_slice_metrics_dict(ret_dvr_86, to_dvr_86, gl_dvr_86, in_slc, "DTN_G3_clean_passthrough_conditional_8.6bps"),
        "cost_only_10bps_in_sample_sensitivity": _kosch_slice_metrics_dict(
            ret_dvr_10, to_dvr_10, gl_dvr_10, in_slc, "Sensitivity_DTN_CostOnly_DVR_Long_MOO_10bps"
        ),
        "G4": {
            "window": "2025-01..2026-10 (22m post-2024 cutoff on conditional >=2m, >=14d post-month, vol>=1000 DTN contracts)",
            "oos_10bps": _kosch_slice_metrics_dict(ret_dvr_10, to_dvr_10, gl_dvr_10, g4a_slc, "DTN_G4a_DVR_Long_22m_10bps"),
            "oos_25bps": _kosch_slice_metrics_dict(ret_dvr_25, to_dvr_25, gl_dvr_25, g4a_slc, "DTN_G4a_DVR_Long_22m_25bps"),
            "benchmark": _kosch_slice_metrics_dict(ew_10, to_ew, gl_ew, g4a_slc, "DTN_G4a_EW_22m_10bps"),
            "benchmark_25bps": _kosch_slice_metrics_dict(ew_25, to_ew, gl_ew, g4a_slc, "DTN_G4a_EW_22m_25bps"),
            "strict_post_pub_1m_oct2026": {
                "window": "2026-10 (1 completed month after 2026-09-10 satisfying >=14d post-month coverage; Sharpe undefined for n=1)",
                "oos_10bps": _kosch_slice_metrics_dict(ret_dvr_10, to_dvr_10, gl_dvr_10, g4b_slc, "DTN_G4b_Oct2026_1m_10bps"),
                "oos_25bps": _kosch_slice_metrics_dict(ret_dvr_25, to_dvr_25, gl_dvr_25, g4b_slc, "DTN_G4b_Oct2026_1m_25bps"),
                "benchmark": _kosch_slice_metrics_dict(ew_10, to_ew, gl_ew, g4b_slc, "DTN_G4b_EW_Oct2026_1m_10bps"),
            },
            "informational_2m_oct_nov_2026_tail_sensitivity": nov_2m_sens,
        },
    }


def _align_panama_root_to_calendar(df: pd.DataFrame, cal: pd.DatetimeIndex) -> dict[str, pd.Series]:
    """Align a single `build_backward_panama_series` output `df` onto union calendar `cal` ( R1).

    Invariants:
    - `raw_close` and `raw_open` are NEVER forward-filled across union-calendar holidays or unquoted roll rows.
    - `dp_co` and `dp_oc` preserve clock-specific signed held/MOO PnL whenever the clock-relevant quote (`open` or `close`,
      including non-positive closes) was observed (`obs_open_pos | obs_close_any_sign` for `dp_co`, and
      `obs_open_pos & obs_close_any_sign` for `dp_oc` — never erasing MOO PnL merely because `close <= 0` or `close` is `NaN`).
    """
    # Preserve cumulative state transitions across filtered union-calendar dates ( R1/3b & #1 & #2):
    # 1) MOC (`dp_s`): only recognize cumulative `panama_close` advances on surviving `cal` dates where `obs_close_any_sign`
    #    is True (unquoted surviving sessions keep `dp_s = 0` and hold the last recognized close basis until the next quoted close!).
    # 2) MOO (`dp_co_s`, `dp_oc_s`): track `last_rec_moo` strictly at usable surviving root marks (`obs_open_pos | obs_close_any_sign`)
    #    on `cal`! When an omitted date moves `100 -> 110` and the next surviving `cal` session has NO root quote before resuming
    #    at `110` on the session after, the unrecognized `+10` cumulative move stays buffered until the usable surviving mark
    #    and is assigned strictly to pre-open carried inventory `dp_co_s` (never erased on the unquoted day and never charged
    #    to a fresh opening entry!).
    # 3) Truncation roll flags: distinguish `perm_trunc_direct` (event occurred directly on surviving `cal[i]`, including a
    #    terminal `Open`-only cutoff bar where `h_intra` entered/held at `Open[i]` lacks an outgoing `Close[i]`) from
    #    `perm_trunc_forwarded` (event occurred on an omitted date strictly prior to `cal[i]`, which invalidates ONLY pre-roll
    #    outgoing inventory `|h_old| > 0` — even if exiting to `0` — while allowing a genuinely flat book to enter a quoted
    #    successor cleanly at `Open[i]` / `Close[i]`)!
    union_idx = df.index.union(cal).sort_values()
    raw_c_s = df["raw_close"].reindex(cal)
    raw_o_s = df["raw_open"].reindex(cal)
    obs_close_any_sign = raw_c_s.notna() & np.isfinite(raw_c_s)
    obs_close_pos = obs_close_any_sign & (raw_c_s > 0.0)
    obs_open_pos = raw_o_s.notna() & np.isfinite(raw_o_s) & (raw_o_s > 0.0)

    p_ff = df["panama_close"].reindex(union_idx).ffill().reindex(cal)
    p_np = p_ff.to_numpy(dtype=float)
    has_c_np = obs_close_any_sign.to_numpy(dtype=bool)
    has_o_np = obs_open_pos.to_numpy(dtype=bool)

    dp_np = np.zeros(len(cal), dtype=float)
    last_rec_c = np.nan
    for i_c in range(len(cal)):
        if has_c_np[i_c] and np.isfinite(p_np[i_c]):
            if np.isfinite(last_rec_c):
                dp_np[i_c] = p_np[i_c] - last_rec_c
            last_rec_c = p_np[i_c]
    dp_s = pd.Series(dp_np, index=cal, dtype=float)

    dp_oc_s = df["dp_oc"].reindex(cal).where(obs_open_pos & obs_close_any_sign, 0.0).fillna(0.0)
    dp_oc_np = dp_oc_s.to_numpy(dtype=float)

    moo_cum_ff = (
        (df["dp_co"].fillna(0.0) + df["dp_oc"].fillna(0.0))
        .reindex(union_idx, fill_value=0.0)
        .cumsum()
        .reindex(cal)
        .ffill()
        .fillna(0.0)
    )
    moo_cum_np = moo_cum_ff.to_numpy(dtype=float)
    dp_co_np = np.zeros(len(cal), dtype=float)
    last_rec_moo = 0.0
    has_moo_basis = False
    for i_c in range(len(cal)):
        if has_o_np[i_c] or has_c_np[i_c]:
            if has_moo_basis:
                tot_since_last = moo_cum_np[i_c] - last_rec_moo
                dp_co_np[i_c] = tot_since_last - dp_oc_np[i_c]
            last_rec_moo = moo_cum_np[i_c]
            has_moo_basis = True
    dp_co_s = pd.Series(dp_co_np, index=cal, dtype=float)

    if "unquoted_permanent_truncation_roll" in df.columns:
        pt_src = df["unquoted_permanent_truncation_roll"].astype(bool)
        if "permanent_truncation_pre_open" in df.columns:
            pt_pre_src = df["permanent_truncation_pre_open"].astype(bool)
        else:
            obs_o_src = df["observed_open"].astype(bool) if "observed_open" in df.columns else pd.Series(False, index=df.index)
            obs_c_src = df["observed_close"].astype(bool) if "observed_close" in df.columns else pd.Series(False, index=df.index)
            pt_pre_src = pt_src & (~obs_o_src | obs_c_src)
        if "permanent_truncation_terminal_open" in df.columns:
            pt_term_src = df["permanent_truncation_terminal_open"].astype(bool)
        else:
            obs_o_src = df["observed_open"].astype(bool) if "observed_open" in df.columns else pd.Series(False, index=df.index)
            obs_c_src = df["observed_close"].astype(bool) if "observed_close" in df.columns else pd.Series(False, index=df.index)
            pt_term_src = pt_src & obs_o_src & (~obs_c_src)

        perm_trunc_direct_s = pt_src.reindex(cal).fillna(False).astype(bool)
        perm_trunc_direct_pre_open_s = pt_pre_src.reindex(cal).fillna(False).astype(bool)
        perm_trunc_direct_term_open_s = pt_term_src.reindex(cal).fillna(False).astype(bool)

        ev_cnt = (
            pt_src.astype(int)
            .reindex(union_idx, fill_value=0)
            .cumsum()
            .reindex(cal)
            .ffill()
            .fillna(0)
            .astype(int)
        )
        prev_cnt = ev_cnt.shift(1, fill_value=0)
        delta_cnt = ev_cnt - prev_cnt
        direct_cnt = perm_trunc_direct_s.astype(int)
        # Preserve BOTH independent event types when an omitted-date truncation AND a direct truncation share a surviving `cal` date ( #2):
        # `delta_cnt > direct_cnt` counts strictly omitted-date truncations in `(cal[i-1], cal[i])`, which NEVER get masked by `direct_cnt == 1`!
        perm_trunc_any_s = (delta_cnt > 0).astype(bool)
        perm_trunc_fwd_s = (delta_cnt > direct_cnt).astype(bool)
    else:
        perm_trunc_any_s = pd.Series(False, index=cal, dtype=bool)
        perm_trunc_direct_s = pd.Series(False, index=cal, dtype=bool)
        perm_trunc_fwd_s = pd.Series(False, index=cal, dtype=bool)
        perm_trunc_direct_pre_open_s = pd.Series(False, index=cal, dtype=bool)
        perm_trunc_direct_term_open_s = pd.Series(False, index=cal, dtype=bool)
    return {
        "panama_close": p_ff,
        "raw_close": raw_c_s,
        "raw_open": raw_o_s,
        "obs_close_any_sign": obs_close_any_sign,
        "obs_close_pos": obs_close_pos,
        "obs_open_pos": obs_open_pos,
        "dp": dp_s,
        "dp_co": dp_co_s,
        "dp_oc": dp_oc_s,
        "perm_trunc_roll": perm_trunc_any_s,
        "perm_trunc_direct": perm_trunc_direct_s,
        "perm_trunc_forwarded": perm_trunc_fwd_s,
        "perm_trunc_direct_pre_open": perm_trunc_direct_pre_open_s,
        "perm_trunc_direct_term_open": perm_trunc_direct_term_open_s,
    }


def run_paper15_dtn_network_momentum_audit(dtn_dir: Path, ok_meta: pd.DataFrame) -> dict:
    """Paper #15 (`arXiv:2501.07135v1`, Li & Ferreira) on 27/28 commercial DTN backward-Panama futures roots."""
    fx_df = pd.read_csv(dtn_dir / "fx" / "EURUSD.FXCM.csv")
    fx_df["date"] = pd.to_datetime(fx_df["date"])
    eurusd = fx_df.sort_values("date").set_index("date")["close"].astype(float)

    pan_by_root: dict[str, dict] = {}
    pt_vals: dict[str, float] = {}
    ref_tick_usd: dict[str, float] = {}
    currs: dict[str, str] = {}
    contracts_per_root: dict[str, int] = {}
    within_root_meta_consistent = True

    for root in PAPER15_DTN_ROOTS:
        sub = ok_meta[ok_meta["root"] == root]
        if int(sub["point_value"].nunique()) != 1 or int(sub["reference_monetary_tick_value"].nunique()) != 1 or int(sub["currency"].nunique()) != 1:
            within_root_meta_consistent = False
            raise RuntimeError(f"Inconsistent within-root point_value/tick/currency metadata in {root}")
        # Reference quote-unit multiplier (`MW` on DTN is quoted in $/bushel with 0.0025 tick & $12.50 tick value -> $5,000/pt):
        pt_vals[root] = 5000.0 if root == "MW" else float(sub["point_value"].iloc[0])
        ref_tick_usd[root] = float(sub["reference_monetary_tick_value"].iloc[0])
        currs[root] = str(sub["currency"].iloc[0])
        clist = _load_contracts_for_root(dtn_dir, ok_meta, root, active_months_only=True, strictly_positive_ohlc=False)
        contracts_per_root[root] = len(clist)
        rbd = 12 if root in {"CL", "BZ", "HO", "NG"} else 5
        pan_by_root[root] = build_backward_panama_series(
            clist, start_date="2002-01-01", end_date="2026-11-30", roll_days_before_end=rbd
        )

    cal_all = pd.DatetimeIndex(sorted(set().union(*(pan_by_root[r]["df"].index for r in PAPER15_DTN_ROOTS))))
    active_cnt = pd.Series(0, index=cal_all)
    for r in PAPER15_DTN_ROOTS:
        df_r = pan_by_root[r]["df"]
        q_mask_r = df_r["observed_close"].astype(bool) | df_r["observed_open"].astype(bool)
        active_cnt.loc[df_r.index[q_mask_r]] += 1
    cal = cal_all[(cal_all >= "2002-06-03") & (cal_all <= "2026-11-27") & (active_cnt >= 15)]
    T, M = len(cal), len(PAPER15_DTN_ROOTS)
    eur_al = eurusd.reindex(cal).ffill().bfill().to_numpy(dtype=float)

    dp_mat = np.zeros((T, M), dtype=float)
    dp_co_mat = np.zeros((T, M), dtype=float)
    dp_oc_mat = np.zeros((T, M), dtype=float)
    perm_trunc_roll_mat = np.zeros((T, M), dtype=bool)
    perm_trunc_direct_mat = np.zeros((T, M), dtype=bool)
    perm_trunc_fwd_mat = np.zeros((T, M), dtype=bool)
    perm_trunc_dir_pre_mat = np.zeros((T, M), dtype=bool)
    perm_trunc_dir_term_mat = np.zeros((T, M), dtype=bool)
    sig22_mat = np.full((T, M), np.nan, dtype=float)
    F_mat = np.zeros((T, M), dtype=float)
    E_mat = np.ones((T, M), dtype=float)
    raw_px_mat = np.full((T, M), np.nan, dtype=float)
    raw_open_mat = np.full((T, M), np.nan, dtype=float)
    tick_local_mat = np.zeros((T, M), dtype=float)
    elig = np.zeros((T, M), dtype=bool)
    dt_np = np.zeros((T, M), dtype=float)
    R_lit = np.zeros((6, T, M), dtype=float)
    R_baz = np.zeros((6, T, M), dtype=float)
    first_elig_date: dict[str, str] = {}
    multi_day_gaps_gt5: dict[str, int] = {}
    unquoted_roll_deferrals_total = 0
    unquoted_roll_rows_total = 0
    open_only_rows_total = 0
    nonpos_held_roots: list[str] = []

    for j, root in enumerate(PAPER15_DTN_ROOTS):
        df = pan_by_root[root]["df"]
        unquoted_roll_deferrals_total += int(pan_by_root[root].get("unquoted_roll_deferrals_count", 0))
        unquoted_roll_rows_total += int(pan_by_root[root].get("unquoted_earned_rows_count", 0))
        open_only_rows_total += int(pan_by_root[root].get("open_only_rows_count", 0))
        if bool(pan_by_root[root]["any_nonpositive_raw_held_close"]):
            nonpos_held_roots.append(root)
        F_mat[:, j] = pt_vals[root]
        tick_local_mat[:, j] = ref_tick_usd[root] / pt_vals[root]
        if currs[root] == "EUR":
            E_mat[:, j] = eur_al

        aligned = _align_panama_root_to_calendar(df, cal)
        raw_c_s = aligned["raw_close"]
        raw_o_s = aligned["raw_open"]
        obs_close_pos = aligned["obs_close_pos"]
        dp_s = aligned["dp"]
        dp_co_s = aligned["dp_co"]
        dp_oc_s = aligned["dp_oc"]
        perm_trunc_roll_mat[:, j] = aligned["perm_trunc_roll"].to_numpy(dtype=bool)
        perm_trunc_direct_mat[:, j] = aligned["perm_trunc_direct"].to_numpy(dtype=bool)
        perm_trunc_fwd_mat[:, j] = aligned["perm_trunc_forwarded"].to_numpy(dtype=bool)
        perm_trunc_dir_pre_mat[:, j] = aligned["perm_trunc_direct_pre_open"].to_numpy(dtype=bool)
        perm_trunc_dir_term_mat[:, j] = aligned["perm_trunc_direct_term_open"].to_numpy(dtype=bool)

        fv_idx = raw_c_s.where(obs_close_pos).first_valid_index()
        if fv_idx is None:
            first_elig_date[root] = "none"
            continue
        fv_pos = int(cal.get_loc(fv_idx))
        # Count multi-session (>5 union-calendar bars) unquoted gaps after inception for explicit data-boundary disclosure:
        tr_post = obs_close_pos.iloc[fv_pos:].to_numpy(dtype=bool)
        max_streak = 0
        cur_streak = 0
        for flag in tr_post:
            if not flag:
                cur_streak += 1
                if cur_streak > max_streak:
                    max_streak = cur_streak
            else:
                cur_streak = 0
        if max_streak > 5:
            multi_day_gaps_gt5[root] = int(max_streak)

        sig22 = dp_s.iloc[fv_pos + 1 :].ewm(span=22, min_periods=10, adjust=False).std().clip(lower=1e-6).reindex(cal).ffill()
        dt_s = (dp_s / sig22).fillna(0.0)
        ptilde = dt_s.cumsum()

        dt_np[:, j] = dt_s.to_numpy()
        dp_mat[:, j] = dp_s.to_numpy()
        dp_co_mat[:, j] = dp_co_s.to_numpy()
        dp_oc_mat[:, j] = dp_oc_s.to_numpy()
        sig22_mat[:, j] = sig22.to_numpy()
        raw_px_mat[:, j] = raw_c_s.to_numpy()
        raw_open_mat[:, j] = raw_o_s.to_numpy()

        for k_i, k in enumerate(range(1, 7)):
            af, asl = 1.0 / (2.0 ** k), 1.0 / (3.0 * (2.0 ** k))
            osc = (ptilde.ewm(alpha=af, adjust=False).mean() - ptilde.ewm(alpha=asl, adjust=False).mean()).fillna(0.0)
            R_lit[k_i, :, j] = osc.to_numpy()
            sd252 = osc.iloc[fv_pos + 10 :].ewm(span=252, min_periods=63, adjust=False).std().clip(lower=1e-6).reindex(cal).ffill()
            R_baz[k_i, :, j] = (osc / sd252).fillna(0.0).to_numpy()

        for t in range(fv_pos + 132, T):
            if np.isfinite(sig22_mat[t, j]) and np.isfinite(raw_px_mat[t, j]) and raw_px_mat[t, j] > 0:
                elig[t, j] = True
        el_idx = np.where(elig[:, j])[0]
        first_elig_date[root] = str(cal[int(el_idx[0])].date()) if len(el_idx) else "none"

    R_lit[:, ~elig] = 0.0
    R_baz[:, ~elig] = 0.0

    z_specs: list[tuple[np.ndarray, np.ndarray]] = []
    for t in range(132, T):
        act = np.where(elig[t])[0]
        triu_i, triu_j = np.triu_indices(len(act), k=1)
        V_t = _compute_levy_area_matrix(dt_np[t - 131 : t + 1, act], standardize=False, include_terminal_s_eq_b=False)
        sq = np.sum(V_t ** 2, axis=1, keepdims=True)
        d2 = np.maximum(sq + sq.T - 2.0 * (V_t @ V_t.T), 0.0)
        np.fill_diagonal(d2, 0.0)
        z_specs.append((d2[triu_i, triu_j], act))

    grid_36 = [(a, b) for a in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0) for b in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)]
    pre_end_pos = int(cal.searchsorted(pd.Timestamp("2004-12-31"), side="right"))
    z_pre = z_specs[: pre_end_pos - 132]

    lam = math.sqrt(2.0)
    c_lam = (1.0 + 2.0 * (lam ** 2)) ** 0.75

    def _eval_book(
        S_arr: np.ndarray,
        slc: slice,
        cost_mode: str = "3bps",
        port_vol_scale_10pct: bool = False,
        exec_clock: str = "close_lag2",
        label: str = "",
    ):
        T_sub = S_arr.shape[1]
        M_sub = S_arr.shape[2]
        idx_sub = cal[:T_sub]
        px_sub = raw_px_mat[:T_sub]
        op_sub = raw_open_mat[:T_sub]
        can_exec_close = np.isfinite(px_sub) & (px_sub > 0.0)
        can_exec_open = np.isfinite(op_sub) & (op_sub > 0.0)
        el_sub = elig[:T_sub] & can_exec_close

        resp = c_lam * S_arr * np.exp(-0.5 * (lam ** 2) * (S_arr ** 2))
        avg_r = np.where(el_sub, resp.mean(axis=0), 0.0)
        m_act = np.maximum(el_sub.sum(axis=1, keepdims=True), 1.0)
        denom = F_mat[:T_sub] * E_mat[:T_sub] * sig22_mat[:T_sub]
        X_fresh = np.where(
            el_sub & np.isfinite(denom) & (denom > 0.0),
            (avg_r / m_act) * (0.10 / math.sqrt(252.0)) / denom,
            0.0,
        )

        # Carry desired target across unquoted/holiday sessions (`~can_exec_close`) once active so holiday inventory
        # is neither liquidated to zero nor repriced from absent quotes ( R1-C):
        X_raw = np.zeros((T_sub, M_sub), dtype=float)
        ever_elig = np.zeros(M_sub, dtype=bool)
        for t in range(T_sub):
            obs_t = el_sub[t]
            ever_elig |= obs_t
            if t == 0:
                X_raw[t] = np.where(obs_t, X_fresh[t], 0.0)
            else:
                X_raw[t] = np.where(
                    obs_t,
                    X_fresh[t],
                    np.where((~can_exec_close[t]) & ever_elig, X_raw[t - 1], 0.0),
                )

        try:
            _pt_mat = perm_trunc_roll_mat[:T_sub]
        except NameError:
            _pt_mat = np.zeros((T_sub, M_sub), dtype=bool)
        try:
            _pt_fwd = perm_trunc_fwd_mat[:T_sub]
        except NameError:
            _pt_fwd = np.zeros((T_sub, M_sub), dtype=bool)
        try:
            _pt_dir = perm_trunc_direct_mat[:T_sub]
        except NameError:
            _pt_dir = _pt_mat & (~_pt_fwd)
        try:
            _pt_dir_pre = perm_trunc_dir_pre_mat[:T_sub]
        except NameError:
            _pt_dir_pre = _pt_dir & ((~can_exec_open) | can_exec_close)
        try:
            _pt_dir_term = perm_trunc_dir_term_mat[:T_sub]
        except NameError:
            _pt_dir_term = _pt_dir & can_exec_open & (~can_exec_close)

        if port_vol_scale_10pct:
            # Audit-defined causal 252d portfolio-volatility overlay (`g_unit[t]` realized on clock- and contract-valid
            # unit inventory #2 & #2):
            # - Clear truncated outgoing unit inventory `h_u` on pre-open truncations (`_pt_fwd | _pt_dir_pre`) BEFORE recording
            #   `H_raw_co[t]` / `H_raw_pre[t]`, and ALSO clear intraday terminal-Open truncations (`_pt_dir_term`) independently
            #   even when `_pt_fwd[t]` is simultaneously True on the same retained date!
            if exec_clock == "next_open":
                H_raw_co = np.zeros((T_sub, M_sub), dtype=float)
                H_raw_oc = np.zeros((T_sub, M_sub), dtype=float)
                h_u = np.zeros(M_sub, dtype=float)
                for t in range(T_sub):
                    pre_open_u = _pt_fwd[t] | _pt_dir_pre[t] | (_pt_mat[t] & (~can_exec_open[t]))
                    if np.any(pre_open_u & (np.abs(h_u) > 1e-15)):
                        h_u = np.where(pre_open_u, 0.0, h_u)
                    H_raw_co[t] = h_u
                    want_u = X_raw[t - 1] if t > 0 else np.zeros(M_sub, dtype=float)
                    h_intra_u = np.where(can_exec_open[t], want_u, h_u)
                    term_open_u = _pt_dir_term[t] | (_pt_dir[t] & (~_pt_dir_pre[t]) & can_exec_open[t] & (~can_exec_close[t]))
                    if np.any(term_open_u & (np.abs(h_intra_u) > 1e-15)):
                        h_u = np.where(term_open_u, 0.0, h_intra_u)
                        H_raw_oc[t] = h_u
                    else:
                        H_raw_oc[t] = h_intra_u
                        h_u = h_intra_u
                g_unit = np.sum(
                    (H_raw_co * dp_co_mat[:T_sub] + H_raw_oc * dp_oc_mat[:T_sub]) * F_mat[:T_sub] * E_mat[:T_sub],
                    axis=1,
                )
            else:
                H_raw_pre = np.zeros((T_sub, M_sub), dtype=float)
                h_u = np.zeros(M_sub, dtype=float)
                for t in range(T_sub):
                    if np.any(_pt_mat[t] & (np.abs(h_u) > 1e-15)):
                        h_u = np.where(_pt_mat[t], 0.0, h_u)
                    H_raw_pre[t] = h_u
                    want_u = X_raw[t - 1] if t > 0 else np.zeros(M_sub, dtype=float)
                    h_u = np.where(can_exec_close[t], want_u, h_u)
                g_unit = np.sum(H_raw_pre * dp_mat[:T_sub] * F_mat[:T_sub] * E_mat[:T_sub], axis=1)
            pvol = pd.Series(g_unit, index=idx_sub).ewm(span=252, min_periods=63, adjust=False).std() * math.sqrt(252.0)
            mult = (0.10 / pvol.clip(lower=0.005)).fillna(1.0).to_numpy()[:, None]
            X_desired = np.zeros((T_sub, M_sub), dtype=float)
            for t in range(T_sub):
                if t == 0:
                    X_desired[t] = np.where(el_sub[t], X_raw[t] * mult[t, 0], 0.0)
                else:
                    X_desired[t] = np.where(
                        el_sub[t],
                        X_raw[t] * mult[t, 0],
                        np.where(~can_exec_close[t], X_desired[t - 1], 0.0),
                    )
            X_lots = X_desired
        else:
            X_lots = X_raw

        mark_src = np.where(np.isfinite(px_sub), np.abs(px_sub), np.where(np.isfinite(op_sub), np.abs(op_sub), np.nan))
        mark_px = np.abs(pd.DataFrame(mark_src).ffill().fillna(0.0).to_numpy(dtype=float))

        if exec_clock == "close_lag2":
            # Signal at `t-1` desires `X_lots[t-1]` at `Close[t]`, executing `dX[t]` ONLY when an observed close quote
            # exists (`can_exec_close[t]`); absent/stale sessions preserve carried inventory `h_c` with `dX[t] = 0`.
            # If an outgoing contract permanently stopped printing (`_pt_mat[t]` True) while `|h_c| > 0`, fail closed (`NaN`)
            # rather than silently switching contract identity on carried exposure ( R1):
            H_pre = np.zeros((T_sub, M_sub), dtype=float)
            dX = np.zeros((T_sub, M_sub), dtype=float)
            h_c = np.zeros(M_sub, dtype=float)
            unavail_held = np.zeros(T_sub, dtype=bool)
            for t in range(T_sub):
                H_pre[t] = h_c
                if np.any(_pt_mat[t] & (np.abs(h_c) > 1e-15)):
                    unavail_held[t] = True
                    # Once permanently truncated outgoing inventory has failed closed (`unavail_held[t] = True`),
                    # clear the orphaned truncated root lot so subsequent evaluation windows after `t` (e.g. `2005-01-03..2024-06-28`
                    # after `PA` `QPAH04`'s `2004-03-30` pre-2005 archive gap) evaluate cleanly on quoted contracts:
                    h_c = np.where(_pt_mat[t], 0.0, h_c)
                want = X_lots[t - 1] if t > 0 else np.zeros(M_sub, dtype=float)
                h_next = np.where(can_exec_close[t], want, h_c)
                dX[t] = np.abs(h_next - h_c)
                h_c = h_next
            gross_arr = np.sum(H_pre * dp_mat[:T_sub] * F_mat[:T_sub] * E_mat[:T_sub], axis=1)
            gross_arr = np.where(unavail_held, np.nan, gross_arr)
            px_fill = np.where(can_exec_close, px_sub, 0.0)
            E_fill = E_mat[:T_sub]
            notional_held = np.sum(np.abs(H_pre) * mark_px * F_mat[:T_sub] * E_fill, axis=1)
        elif exec_clock == "next_open":
            # Signal at `t-1` desires `X_lots[t-1]` at `Open[t]`, executing `dX[t]` ONLY when `can_exec_open[t]` is True.
            # Exact pre-roll vs terminal-Open dispatch ( R1/3a & #2):
            # 1) On a FORWARDED truncation (`_pt_fwd[t]` True: outgoing contract truncated on an omitted prior date while
            #    `t` is the first surviving session, which may already quote successor `Open[t]`), ANY nonzero carried
            #    outgoing inventory `|h_o| > 0` fails closed (`unavail_held[t] = True`, even if pending `want == 0`!),
            #    whereas a genuinely flat book (`h_o == 0`) entering the quoted successor at `Open[t]` is 100% valid!
            # 2) On a DIRECT truncation (`_pt_dir[t]` True on `t`):
            #    - If `~can_exec_open[t]` (no Open and no Close on `t`), carried `|h_o| > 0` fails closed immediately;
            #    - If `can_exec_open[t]` is True while `~can_exec_close[t]` (terminal outgoing `Open`-only bar on cutoff `t`),
            #      the opening trade executes on the observed outgoing `Open[t]`, and ANY nonzero post-open outgoing
            #      inventory `|h_intra| > 0` fails closed at the missing outgoing `Close[t]` cutoff!
            H_co = np.zeros((T_sub, M_sub), dtype=float)
            H_oc = np.zeros((T_sub, M_sub), dtype=float)
            dX = np.zeros((T_sub, M_sub), dtype=float)
            h_o = np.zeros(M_sub, dtype=float)
            unavail_held = np.zeros(T_sub, dtype=bool)
            for t in range(T_sub):
                H_co[t] = h_o
                pre_open_trunc = _pt_fwd[t] | _pt_dir_pre[t] | (_pt_mat[t] & (~can_exec_open[t]))
                if np.any(pre_open_trunc & (np.abs(h_o) > 1e-15)):
                    unavail_held[t] = True
                    h_o = np.where(pre_open_trunc, 0.0, h_o)
                want = X_lots[t - 1] if t > 0 else np.zeros(M_sub, dtype=float)
                h_intra = np.where(can_exec_open[t], want, h_o)
                dX[t] = np.abs(h_intra - h_o)
                H_oc[t] = h_intra
                term_open_only_trunc = _pt_dir_term[t] | (_pt_dir[t] & (~_pt_dir_pre[t]) & can_exec_open[t] & (~can_exec_close[t]))
                if np.any(term_open_only_trunc & (np.abs(h_intra) > 1e-15)):
                    unavail_held[t] = True
                    h_o = np.where(term_open_only_trunc, 0.0, h_intra)
                else:
                    h_o = h_intra
            gross_arr = np.sum(
                (H_co * dp_co_mat[:T_sub] + H_oc * dp_oc_mat[:T_sub]) * F_mat[:T_sub] * E_mat[:T_sub],
                axis=1,
            )
            gross_arr = np.where(unavail_held, np.nan, gross_arr)
            px_fill = np.where(can_exec_open, op_sub, 0.0)
            E_fill = E_mat[:T_sub]
            notional_held = np.sum(np.abs(H_oc) * mark_px * F_mat[:T_sub] * E_fill, axis=1)
        else:
            raise ValueError(f"Unknown exec_clock: {exec_clock}")

        to_notional = pd.Series(np.sum(dX * px_fill * F_mat[:T_sub] * E_fill, axis=1), index=idx_sub)
        gl_s = pd.Series(notional_held, index=idx_sub)
        gross_s = pd.Series(gross_arr, index=idx_sub)

        if cost_mode == "0.5tick":
            cost_s = pd.Series(np.sum(dX * 0.5 * tick_local_mat[:T_sub] * F_mat[:T_sub] * E_fill, axis=1), index=idx_sub)
        elif cost_mode == "1.0tick":
            cost_s = pd.Series(np.sum(dX * 1.0 * tick_local_mat[:T_sub] * F_mat[:T_sub] * E_fill, axis=1), index=idx_sub)
        else:
            bps = float(cost_mode.replace("bps", ""))
            cost_s = to_notional * (bps / 10000.0)

        net_s = gross_s - cost_s
        net_slc = net_s.loc[slc]
        if bool(net_slc.isna().any()):
            nan_s = pd.Series(dtype=float)
            return compute_metrics(nan_s, rf_daily=0.0, label=label)
        return compute_metrics(net_slc, rf_daily=0.0, turnover=to_notional.loc[slc], gross_leverage=gl_s.loc[slc], label=label)

    # Pre-2005 causal tuning across all 36 (alpha, beta) pairs under execution-fill-aligned `close_lag2` costs.
    # Note: NYMEX Palladium (`PA` `QPAH04`) has a 41-session vendor archive truncation (`2004-01-30..2004-03-30`)
    # during pre-2005 warmup where `QPAH04` stops printing without a roll quote (`unquoted_permanent_truncation_roll = True`),
    # making 27-root pre-2005 tuning returns `NaN` (`unavailable`) on `2004-03-30`; pre-2005 hyperparameter selection therefore
    # evaluates the 26 quote-complete roots during `2002-12-15..2004-12-31` (explicitly disclosed in `pre2005_tuning_excluded_truncation_roots`),
    # while all `2005-01-03..2026-11-27` `G1..G4` evaluations run on all 27 roots with zero truncation events!
    pre_slc = slice("2002-12-15", "2004-12-31")
    pre_trunc_roots = [
        PAPER15_DTN_ROOTS[j]
        for j in range(M)
        if bool(perm_trunc_roll_mat[:pre_end_pos, j].any())
    ]
    z_pre_clean: list[tuple[np.ndarray, np.ndarray]] = []
    if pre_trunc_roots:
        excl_idx = {PAPER15_DTN_ROOTS.index(r) for r in pre_trunc_roots}
        elig_pre = elig[:pre_end_pos].copy()
        for j_ex in excl_idx:
            elig_pre[:, j_ex] = False
        R_lit_pre = R_lit[:, :pre_end_pos, :].copy()
        R_lit_pre[:, ~elig_pre] = 0.0
        for t in range(132, pre_end_pos):
            act = np.where(elig_pre[t])[0]
            triu_i, triu_j = np.triu_indices(len(act), k=1)
            V_t = _compute_levy_area_matrix(dt_np[t - 131 : t + 1, act], standardize=False, include_terminal_s_eq_b=False)
            sq = np.sum(V_t ** 2, axis=1, keepdims=True)
            d2 = np.maximum(sq + sq.T - 2.0 * (V_t @ V_t.T), 0.0)
            np.fill_diagonal(d2, 0.0)
            z_pre_clean.append((d2[triu_i, triu_j], act))
    else:
        elig_pre = elig[:pre_end_pos]
        R_lit_pre = R_lit[:, :pre_end_pos, :]
        z_pre_clean = z_pre

    with mp.Pool(processes=min(12, mp.cpu_count())) as pool:
        pre_res_lit_clean = pool.map(
            _solve_kalofolias_batch_worker,
            [(a, b, z_pre_clean, M, R_lit_pre[:, 132:pre_end_pos, :]) for a, b in grid_36],
        )

    best_ab_3bps = (0.01, 1.0)
    best_sr_3bps = -999.0
    best_ab_tick = (0.01, 1.0)
    best_sr_tick = -999.0
    pre2005_grid_3bps: dict[str, float | None] = {}

    elig_saved = elig
    elig = np.vstack([elig_pre, elig_saved[pre_end_pos:]])
    try:
        for (a, b), (_, S_p, _, _) in zip(grid_36, pre_res_lit_clean):
            S_f = np.zeros((6, pre_end_pos, M), dtype=float)
            S_f[:, 132:, :] = S_p
            m3 = _eval_book(S_f, pre_slc, cost_mode="3bps", port_vol_scale_10pct=False)
            mt = _eval_book(S_f, pre_slc, cost_mode="0.5tick", port_vol_scale_10pct=True)
            sr3_raw = m3.sharpe_raw
            srt_raw = mt.sharpe_raw
            sr3 = float(sr3_raw) if (sr3_raw is not None and np.isfinite(sr3_raw)) else -999.0
            srt = float(srt_raw) if (srt_raw is not None and np.isfinite(srt_raw)) else -999.0
            pre2005_grid_3bps[f"alpha_{a}_beta_{b}"] = round(sr3, 6) if sr3 > -900.0 else None
            if sr3 > best_sr_3bps:
                best_sr_3bps = sr3
                best_ab_3bps = (a, b)
            if srt > best_sr_tick:
                best_sr_tick = srt
                best_ab_tick = (a, b)
    finally:
        elig = elig_saved

    _, S_sub_lit, st_cnt_lit, np_ev_lit = _solve_kalofolias_batch_worker(
        (best_ab_3bps[0], best_ab_3bps[1], z_specs, M, R_lit[:, 132:, :])
    )
    S_nmm_lit = np.zeros_like(R_lit)
    S_nmm_lit[:, 132:, :] = S_sub_lit

    _, S_sub_tick, st_cnt_tick, _ = _solve_kalofolias_batch_worker(
        (best_ab_tick[0], best_ab_tick[1], z_specs, M, R_lit[:, 132:, :])
    )
    S_nmm_tick = np.zeros_like(R_lit)
    S_nmm_tick[:, 132:, :] = S_sub_tick

    _, S_sub_baz, _, _ = _solve_kalofolias_batch_worker(
        (best_ab_tick[0], best_ab_tick[1], z_specs, M, R_baz[:, 132:, :])
    )
    S_nmm_baz = np.zeros_like(R_baz)
    S_nmm_baz[:, 132:, :] = S_sub_baz

    in_slc = slice("2005-01-03", "2024-06-28")
    g4a_slc = slice("2024-07-01", "2026-11-27")
    g4b_slc = slice("2025-01-14", "2026-11-27")

    # 1. Source Eq. (341) `0.5-tick` half-spread + audit-defined `252d` `10%` portfolio-vol overlay (`close_lag2`):
    m_g1_tick_nmm = _eval_book(S_nmm_tick, in_slc, "0.5tick", True, "close_lag2", "DTN_G1_NMM_LEVY_0.5tick_10pct_vol_overlay")
    m_g1_tick_macd = _eval_book(R_lit, in_slc, "0.5tick", True, "close_lag2", "DTN_G1_MACD_0.5tick_10pct_vol_overlay")
    m_g1_baz_nmm = _eval_book(S_nmm_baz, in_slc, "0.5tick", True, "close_lag2", "Sensitivity_DTN_Baz252d_NMM_LEVY_0.5tick_10pct_vol_overlay")
    m_g1_baz_macd = _eval_book(R_baz, in_slc, "0.5tick", True, "close_lag2", "Sensitivity_DTN_Baz252d_MACD_0.5tick_10pct_vol_overlay")

    # 2. Matched `unscaled 1/M_t` proportional-bps configuration (`3bps` G1 == `3bps` G2 MOC on `close_lag2`, `next_open` G2 MOO, `5bps` G3, `10/25bps` G4):
    m_g1_3bps_nmm = _eval_book(S_nmm_lit, in_slc, "3bps", False, "close_lag2", "DTN_G1_NMM_LEVY_3bps_unscaled_apples_to_apples")
    m_g1_3bps_macd = _eval_book(R_lit, in_slc, "3bps", False, "close_lag2", "DTN_G1_MACD_3bps_unscaled_apples_to_apples")
    m_g2_moo = _eval_book(S_nmm_lit, in_slc, "3bps", False, "next_open", "DTN_G2_NMM_LEVY_next_open_3bps")
    m_g2_moc = _eval_book(S_nmm_lit, in_slc, "3bps", False, "close_lag2", "DTN_G2_NMM_LEVY_close_lag2_3bps")
    m_g3_5bps = _eval_book(S_nmm_lit, in_slc, "5bps", False, "close_lag2", "DTN_G3_NMM_LEVY_5bps_unscaled")
    m_g3_5bps_macd = _eval_book(R_lit, in_slc, "5bps", False, "close_lag2", "DTN_G3_MACD_5bps_unscaled")

    m_g4a_10 = _eval_book(S_nmm_lit, g4a_slc, "10bps", False, "close_lag2", "DTN_G4a_NMM_LEVY_10bps")
    m_g4a_25 = _eval_book(S_nmm_lit, g4a_slc, "25bps", False, "close_lag2", "DTN_G4a_NMM_LEVY_25bps")
    m_g4a_macd_10 = _eval_book(R_lit, g4a_slc, "10bps", False, "close_lag2", "DTN_G4a_MACD_10bps")
    m_g4a_macd_25 = _eval_book(R_lit, g4a_slc, "25bps", False, "close_lag2", "DTN_G4a_MACD_25bps")

    m_g4b_10 = _eval_book(S_nmm_lit, g4b_slc, "10bps", False, "close_lag2", "DTN_G4b_NMM_LEVY_10bps")
    m_g4b_25 = _eval_book(S_nmm_lit, g4b_slc, "25bps", False, "close_lag2", "DTN_G4b_NMM_LEVY_25bps")
    m_g4b_macd_10 = _eval_book(R_lit, g4b_slc, "10bps", False, "close_lag2", "DTN_G4b_MACD_10bps")
    m_g4b_macd_25 = _eval_book(R_lit, g4b_slc, "25bps", False, "close_lag2", "DTN_G4b_MACD_25bps")

    m_g4b_half_tick_nmm = _eval_book(S_nmm_tick, g4b_slc, "0.5tick", True, "close_lag2", "Sensitivity_DTN_G4b_0.5tick_10pct_vol_overlay_NMM")
    m_g4b_half_tick_macd = _eval_book(R_lit, g4b_slc, "0.5tick", True, "close_lag2", "Sensitivity_DTN_G4b_0.5tick_10pct_vol_overlay_MACD")

    return {
        "paper_id": "arXiv:2501.07135v1",
        "dtn_fidelity": (
            "commercial_dtn_27_of_28_root_lifecycle_backward_panama_futures "
            "(27 of Table 5's 28 contracts constructed via backward Panama canal stitch on individual DTN delivery contracts "
            "using archive-independent weekday [BMonthEnd/BDay] root-specific exchange lifecycle formulas [ICE Brent EB Rule M.1(b) "
            "M-2 last BD from Mar 2016 onward with M.1(b)(ii) Christmas/New-Year-predecessor step-back, and Rule M.1(a) BD immediately "
            "preceding 15th calendar day before M through Feb 2016; NYMEX WTI QCL 25th-3BD of M-1; NYMEX QNG last BD of M-1 minus 2BD; "
            "ICE Softs KC 7BD before 1st BD of M, CC 10BD before 6th BD of M, CT 5BD before 1st BD of M, OJ 1st BD of M, SB last BD of M-1; "
            "3rd Friday of M for ES, NQ, CAC40/MT, FESX/EX at Eurex EUR 10/pt, FDAX/XG + EURUSD.FXCM daily FX; CME Milk @DA last BD of M; "
            "CBOT/MGEX/COMEX/NYMEX prior-month-end FND/LTD formula for grains/metals/ULSD, qualified as prefix-invariant weekday calendar-formula "
            "proxies rather than certified historical exchange holiday tables; HKFE Hang Seng absent without Brazil HSI substitution]; "
            "cross-market panel dates require >=15 active roots on union calendar; unquoted/holiday sessions retain both root lot count AND "
            "actual outgoing contract identity until an observed outgoing close quote supports the roll, using a retrospective [dt, end_date] "
            "archive-availability check to distinguish temporary holiday-stub deferrals from permanent archive-truncation forced rolls "
            "[which preserve cumulative state transitions across terminal Open-only bars and calendar-filtered dates and mark held valuation "
            "unavailable; pre-2005 hyperparameter tuning evaluates the 26-root candidate subset excluding PA after QPAH04's 2004-03-30 "
            "truncation — noting DC only reaches first eligibility on 2006-08-22 — while 2005..2026 G1..G4 evaluations use the 27-root "
            "candidate universe], and clock-specific MOO accounting preserves observed Open quotes and signed held/MOO PnL; "
            "close_lag2 trades priced at observed execution Close[t] & FX[t]; MW $5,000/pt $/bu unit verified via tick check; point values/ticks "
            "are current reference specs rather than historical PIT series; 252d 10% portfolio-vol scaling is an audit-defined causal overlay; "
            "G1 0.5-tick/10%-vol vs G1/G2-MOC 3bps-unscaled share the same close_lag2 clock and differ by cost/scaling configuration; "
            "downstream eligibility requires observed raw_px > 0 with 0 held-negative roots observed; root-level |Delta X| costs omit "
            "mandatory contract-roll spread legs when lot count is unchanged)"
        ),
        "within_root_metadata_consistent": within_root_meta_consistent,
        "any_nonpositive_raw_held_close_roots": nonpos_held_roots,
        "unquoted_roll_deferrals_total": unquoted_roll_deferrals_total,
        "unquoted_roll_boundary_rows_total": unquoted_roll_rows_total,
        "open_only_rows_total": open_only_rows_total,
        "multi_day_archive_gaps_gt5_sessions_by_root": multi_day_gaps_gt5,
        "contracts_loaded_by_root": contracts_per_root,
        "first_eligible_date_by_root": first_elig_date,
        "pre2005_tuning_excluded_truncation_roots": pre_trunc_roots,
        "pre2005_selected_alpha_beta_3bps_unscaled": list(best_ab_3bps),
        "pre2005_selected_alpha_beta_0p5tick_10pct_vol": list(best_ab_tick),
        "clarabel_solver_status_3bps_selected": st_cnt_lit,
        "clarabel_non_primary_events_count_3bps_selected": len(np_ev_lit),
        "clarabel_solver_status_0p5tick_selected": st_cnt_tick,
        "G1_source_half_tick_10pct_vol": {
            "nmm_levy_literal_osc": m_g1_tick_nmm.to_dict(),
            "macd_literal_osc": m_g1_tick_macd.to_dict(),
            "nmm_levy_baz_252d_unit_var_osc": m_g1_baz_nmm.to_dict(),
            "macd_baz_252d_unit_var_osc": m_g1_baz_macd.to_dict(),
        },
        "G1_apples_to_apples_3bps_unscaled": m_g1_3bps_nmm.to_dict(),
        "G1_benchmark_apples_to_apples_3bps_unscaled": m_g1_3bps_macd.to_dict(),
        "G2": {"moo": m_g2_moo.to_dict(), "moc": m_g2_moc.to_dict()},
        "G3": m_g3_5bps.to_dict(),
        "G3_benchmark_macd_5bps": m_g3_5bps_macd.to_dict(),
        "G4": {
            "window": "2025-01-14..2026-11-27 (strict post-v1 submission 2025-01-13)",
            "oos_10bps": m_g4b_10.to_dict(),
            "oos_25bps": m_g4b_25.to_dict(),
            "benchmark": m_g4b_macd_10.to_dict(),
            "benchmark_25bps": m_g4b_macd_25.to_dict(),
            "post_cutoff_extension": {
                "window": "2024-07-01..2026-11-27",
                "oos_10bps": m_g4a_10.to_dict(),
                "oos_25bps": m_g4a_25.to_dict(),
                "benchmark": m_g4a_macd_10.to_dict(),
                "benchmark_25bps": m_g4a_macd_25.to_dict(),
            },
            "half_tick_10pct_vol_post_pub_sensitivity": {
                "nmm_levy_0p5tick": m_g4b_half_tick_nmm.to_dict(),
                "macd_0p5tick": m_g4b_half_tick_macd.to_dict(),
            },
        },
        "pre2005_36grid_sharpes_3bps": pre2005_grid_3bps,
    }


def _fmt_num(val: object, spec: str = ".2f", scale: float = 1.0, suffix: str = "", unavail: str = "unavail.") -> str:
    """Null-safe numeric formatter for sanitized RFC 8259 metric dicts ( #5):
    renders `None` / `NaN` (`n_days == 0` or `n_days == 1` undefined dispersion) explicitly as `unavail.`."""
    if val is None or isinstance(val, bool):
        return unavail
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return unavail
    if not math.isfinite(fv):
        return unavail
    return f"{fv * scale:{spec}}{suffix}"


def render_dtn_upgrade_markdown(payload: dict, phase2_public: dict) -> str:
    pub_by_id = {p["paper_id"]: p for p in phase2_public["papers"]}
    p13_d, p14_d, p15_d = payload["papers"]["arXiv:2511.08571v1"], payload["papers"]["arXiv:2609.12227v1"], payload["papers"]["arXiv:2501.07135v1"]
    p13_y, p14_y, p15_y = pub_by_id["arXiv:2511.08571v1"], pub_by_id["arXiv:2609.12227v1"], pub_by_id["arXiv:2501.07135v1"]
    corr_vals = [v for v in p14_d["correlation_vs_author_ca66dc66_2006_2024"].values() if v is not None]
    mae_vals = [v for v in p14_d["mean_abs_return_diff_vs_author_2006_2024"].values() if v is not None]
    corr_min = min(corr_vals) if corr_vals else None
    corr_max = max(corr_vals) if corr_vals else None
    mae_max = max(mae_vals) if mae_vals else None
    excl_pre = p15_d.get("pre2005_tuning_excluded_truncation_roots") or []
    cand_pre_n = 27 - len(excl_pre)
    excl_note = f"excluding `{','.join(excl_pre)}`" if excl_pre else "no exclusions"
    y_t0_curr = (p13_d.get("G1_public_yahoo_T0_same_policy_unified_stop") or {}).get("sharpe_raw")
    # Never silently substitute frozen `58c89ea` (`p13_y`) values under current live-impact labels when
    # `public_yahoo_same_policy_live_impact_gates` is `None`, absent, or empty ( #4)!
    y_same_raw = p13_d.get("public_yahoo_same_policy_live_impact_gates")
    y_same = y_same_raw if isinstance(y_same_raw, dict) else {}
    y_g1_curr = (y_same.get("G1") or {}).get("sharpe_raw")
    y_g2_moo_curr = ((y_same.get("G2") or {}).get("moo") or {}).get("sharpe_raw")
    y_g2_moc_curr = ((y_same.get("G2") or {}).get("moc") or {}).get("sharpe_raw")
    y_g3_curr = (y_same.get("G3") or {}).get("sharpe_raw")
    y_g4a_10_curr = (((y_same.get("G4") or {}).get("post_cutoff_extension") or {}).get("oos_10bps") or {}).get("sharpe_raw")
    y_g4a_25_curr = (((y_same.get("G4") or {}).get("post_cutoff_extension") or {}).get("oos_25bps") or {}).get("sharpe_raw")
    y_g4b_10_curr = ((y_same.get("G4") or {}).get("oos_10bps") or {}).get("sharpe_raw")
    y_g4b_25_curr = ((y_same.get("G4") or {}).get("oos_25bps") or {}).get("sharpe_raw")
    has_curr_yahoo_causal = any(
        v is not None and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
        for v in (
            y_g1_curr,
            y_g2_moo_curr,
            y_g2_moc_curr,
            y_g3_curr,
            y_g4a_10_curr,
            y_g4a_25_curr,
            y_g4b_10_curr,
            y_g4b_25_curr,
        )
    )
    has_curr_yahoo_t0 = (
        y_t0_curr is not None and isinstance(y_t0_curr, (int, float)) and not isinstance(y_t0_curr, bool) and math.isfinite(float(y_t0_curr))
    )
    if has_curr_yahoo_causal and has_curr_yahoo_t0:
        y_p13_feed_desc = "Public Yahoo `GC=F` front-month splice *(current live-impact policy; frozen `58c89ea` pre-live-impact snapshot in italics)*"
        y_p13_note = (
            f"Current same-policy causal `G1/G2/G3/G4` incorporate live-cash nonlinear market-impact accounting "
            f"(`G1` `{_fmt_num(y_g1_curr, '.6f')}` vs frozen `58c89ea` pre-live-impact `{_fmt_num(p13_y['G1']['sharpe_raw'], '.6f')}`; "
            f"`G3` `{_fmt_num(y_g3_curr, '.6f')}` vs frozen `{_fmt_num(p13_y['G3']['sharpe_raw'], '.6f')}`); "
            f"non-causal `T+0` shifts from frozen `58c89ea` `{_fmt_num(p13_y['G1_table4_T0_arm']['sharpe_raw'])}` to "
            f"`{_fmt_num(y_t0_curr)}` under both unified R9 post-close stop timing and live-cash impact accounting."
        )
    else:
        y_p13_feed_desc = (
            "Public Yahoo `GC=F` front-month splice *(current live-impact comparator `unavail.` when `GC.csv` absent; "
            "frozen `58c89ea` pre-live-impact snapshot in italics)*"
        )
        y_p13_note = (
            f"Current live-impact public Yahoo comparator cells are `unavail.` (`GC.csv` absent/unpopulated — never substituted "
            f"with frozen values under current labels); retained italics show immutable frozen `58c89ea` pre-live-impact / pre-R9-stop "
            f"snapshot (`G1` `{_fmt_num(p13_y['G1']['sharpe_raw'], '.6f')}`, `G3` `{_fmt_num(p13_y['G3']['sharpe_raw'], '.6f')}`, "
            f"pre-R9 `T+0` `{_fmt_num(p13_y['G1_table4_T0_arm']['sharpe_raw'])}`)."
        )

    lines = [
        "# Lane D Commercial DTN IQFeed Individual-Contract Upgrade",
        "",
        f"> **Generated:** `{payload['generated_at_utc']}` | **Runtime:** `{payload['runtime_seconds']}s` | "
        f"**Private Archive SHA-256 (`SHA256SUMS`):** `{payload['provenance']['sha256sums_file_sha256'][:16]}…` "
        f"(`{payload['provenance']['verified_file_count']}` files verified, `0` mismatches, `6,990` individual contract CSVs / `4,268,287` daily bars; zero raw bars redistributed).",
        "",
        "## Commercial DTN Individual Contracts vs. Public Unrolled Yahoo (`=F`) Side-by-Side",
        "",
        "| Paper | Data Feed & Roll Construction | G1: As Published | G2: Clock (`MOO` / `MOC`) | G3: Hygiene | G4a: Post-Cutoff (`10`/`25bps`) | G4b: Post-Pub (`10`/`25bps` vs Bmk) | Measured Feed & Construction Comparison |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        (
            f"| **`#13` `arXiv:2511.08571v1`**<br>Singha et al. (2025)<br>*Claimed: 2.88 SR (`T+0`) / 2.28 (`T+1`)* | "
            f"**Commercial DTN (`{p13_d['contracts_loaded_count']}` benchmark `QGC` contracts [`345` in archive], 2-BD pre-Rule-706.C-FND proxy)** | "
            f"**{_fmt_num(p13_d['G1']['sharpe_raw'])}** (`t+1` close)<br>*(Non-causal `T+0` diag: **{_fmt_num(p13_d['G1_table4_T0_same_close_lookahead_arm']['sharpe_raw'])}** SR, `{_fmt_num(p13_d['G1_table4_T0_same_close_lookahead_arm']['max_drawdown'], '.2f', 100.0, '%')}` MDD)* | "
            f"**MOO:** {_fmt_num(p13_d['G2']['moo']['sharpe_raw'])}<br>**MOC:** {_fmt_num(p13_d['G2']['moc']['sharpe_raw'])} | "
            f"**{_fmt_num(p13_d['G3']['sharpe_raw'])}** | "
            f"**{_fmt_num(p13_d['G4']['post_cutoff_extension']['oos_10bps']['sharpe_raw'])}** / **{_fmt_num(p13_d['G4']['post_cutoff_extension']['oos_25bps']['sharpe_raw'])}** | "
            f"**{_fmt_num(p13_d['G4']['oos_10bps']['sharpe_raw'])}** / **{_fmt_num(p13_d['G4']['oos_25bps']['sharpe_raw'])}**<br>*(Gold B&H {_fmt_num(p13_d['G4']['benchmark']['sharpe_raw'])})* | "
            f"Causal `t+1` fills measure `{_fmt_num(p13_d['G2']['moo']['sharpe_raw'])}` MOO / `{_fmt_num(p13_d['G2']['moc']['sharpe_raw'], '+.2f')}` MOC (`5-BD` OHLCV-preserving roll sensitivity `{_fmt_num(p13_d['G1_5bd_roll_sensitivity']['sharpe_raw'], '+.2f')}`); non-causal `T+0` diagnostic with unified post-close stop timing & live-cash impact reaches `{_fmt_num(p13_d['G1_table4_T0_same_close_lookahead_arm']['sharpe_raw'])}` SR (does not identify authors' private code). |"
        ),
        (
            f"| *(Yahoo `=F` baseline)* | {y_p13_feed_desc} | "
            f"{_fmt_num(y_g1_curr)} *(frozen `58c89ea` pre-live-impact: {_fmt_num(p13_y['G1']['sharpe_raw'], '.6f')} vs current `{_fmt_num(y_g1_curr, '.6f')}`; same-policy T+0: {_fmt_num(y_t0_curr)}; frozen `58c89ea` pre-R9 stop & pre-live-impact T+0: {_fmt_num(p13_y['G1_table4_T0_arm']['sharpe_raw'])})* | "
            f"MOO: {_fmt_num(y_g2_moo_curr)} *(frozen: {_fmt_num(p13_y['G2']['moo']['sharpe_raw'])})*<br>MOC: {_fmt_num(y_g2_moc_curr)} *(frozen: {_fmt_num(p13_y['G2']['moc']['sharpe_raw'])})* | "
            f"{_fmt_num(y_g3_curr)} *(frozen `58c89ea`: {_fmt_num(p13_y['G3']['sharpe_raw'], '.6f')} vs current `{_fmt_num(y_g3_curr, '.6f')}`)* | "
            f"{_fmt_num(y_g4a_10_curr)} / {_fmt_num(y_g4a_25_curr)} *(frozen: {_fmt_num(p13_y['G4']['post_cutoff_extension']['oos_10bps']['sharpe_raw'])} / {_fmt_num(p13_y['G4']['post_cutoff_extension']['oos_25bps']['sharpe_raw'])})* | "
            f"{_fmt_num(y_g4b_10_curr)} / {_fmt_num(y_g4b_25_curr)} *(frozen: {_fmt_num(p13_y['G4']['oos_10bps']['sharpe_raw'])} / {_fmt_num(p13_y['G4']['oos_25bps']['sharpe_raw'])})* | "
            f"{y_p13_note} |"
        ),
        (
            f"| **`#14` `arXiv:2609.12227v1`**<br>Kosch & Forsberg (2026)<br>*Author null: DVR 0.245, SSA 0.014* | "
            f"**Commercial DTN (`15/15` roots, conditional `ca66dc66` `>=2m`, `+14d`, `vol>=1000` rules)** | "
            f"**DVR {_fmt_num(p14_d['G1']['sharpe_raw'])}** (`{_fmt_num(p14_d['G1']['total_return'], '+.1f', 100.0, '%')}`)<br>*SSA {_fmt_num(p14_d['G1_ssa_long']['sharpe_raw'])} / EW {_fmt_num(p14_d['G1_benchmark']['sharpe_raw'])}* | "
            f"**MOO:** {_fmt_num(p14_d['G2']['moo']['sharpe_raw'])}<br>**MOC (frozen OC policy):** {_fmt_num(p14_d['G2']['moc']['sharpe_raw'])} | "
            f"**{_fmt_num(p14_d['G3']['sharpe_raw'])}**<br>*(8.6bps clean pass-through; 10bps cost sens: {_fmt_num(p14_d['cost_only_10bps_in_sample_sensitivity']['sharpe_raw'])})* | "
            f"**{_fmt_num(p14_d['G4']['oos_10bps']['sharpe_raw'])}** / **{_fmt_num(p14_d['G4']['oos_25bps']['sharpe_raw'])}**<br>*(22m cum `{_fmt_num(p14_d['G4']['oos_10bps']['total_return'], '+.1f', 100.0, '%')}` vs EW `{_fmt_num(p14_d['G4']['benchmark']['total_return'], '+.1f', 100.0, '%')}`)* | "
            f"SR n/a (`n=1m` Oct 2026)<br>**`{_fmt_num(p14_d['G4']['strict_post_pub_1m_oct2026']['oos_10bps']['total_return'], '+.2f', 100.0, '%')}`** / **`{_fmt_num(p14_d['G4']['strict_post_pub_1m_oct2026']['oos_25bps']['total_return'], '+.2f', 100.0, '%')}`** *(EW `{_fmt_num(p14_d['G4']['strict_post_pub_1m_oct2026']['benchmark']['total_return'], '+.2f', 100.0, '%')}`)* | "
            f"`2006–2024` correlation `{_fmt_num(corr_min, '.3f')}–{_fmt_num(corr_max, '.3f')}` (MAE `<= {_fmt_num(mae_max, '.4f')}`) vs `ca66dc66` CSVs (`17` `2006–07` `LE` warmup months have DTN electronic vol `<1,000`; OI-bridged G1 sens `{_fmt_num(p14_d['G1_le_2006_2007_oi_bridged_sensitivity']['sharpe_raw'])}`); `2025–2026` `G4a` measures `{_fmt_num(p14_d['G4']['oos_10bps']['sharpe_raw'])}` SR (`{_fmt_num(p14_d['G4']['oos_10bps']['total_return'], '+.1f', 100.0, '%')}`) on DTN delivery-avoidance contracts vs `{_fmt_num(p14_y['G4']['oos_10bps']['sharpe_raw'], '+.2f')}` SR on unrolled Yahoo `=F`. |"
        ),
        (
            f"| *(Author CSV + Yahoo `=F`)* | Cached `ca66dc66` (`G1`/`G3`) + Yahoo `=F` (`G4`) | "
            f"DVR {_fmt_num(p14_y['G1']['sharpe_raw'])} (`+29.7%`) | "
            f"MOO: {_fmt_num(p14_y['G2']['moo']['sharpe_raw'])}<br>MOC: unavail. | "
            f"{_fmt_num(p14_y['G3']['sharpe_raw'])} | "
            f"{_fmt_num(p14_y['G4']['oos_10bps']['sharpe_raw'])} / {_fmt_num(p14_y['G4']['oos_25bps']['sharpe_raw'])} *(Yahoo `=F`)* | "
            f"`{_fmt_num(p14_y['G4']['strict_post_pub_1m_oct2026']['oos_10bps']['total_return'], '+.2f', 100.0, '%')}` *(Yahoo `=F`)* | "
            f"Public `G4a` used unrolled front-month Yahoo `=F` splices rather than `>= +2m` delivery-avoidance contracts. |"
        ),
        (
            f"| **`#15` `arXiv:2501.07135v1`**<br>Li & Ferreira (2025)<br>*Claimed: 0.356 NMM vs 0.233 MACD* | "
            f"**Commercial DTN (`27/28` root-lifecycle Panama [`{cand_pre_n}`-root candidate pre-2005 tuning] + `EURUSD` + `F_m`)** | "
            f"**0.5-tick / 10%v overlay:** **{_fmt_num(p15_d['G1_source_half_tick_10pct_vol']['nmm_levy_literal_osc']['sharpe_raw'], '+.2f')}** *(Baz osc **{_fmt_num(p15_d['G1_source_half_tick_10pct_vol']['nmm_levy_baz_252d_unit_var_osc']['sharpe_raw'], '+.2f')}**; MACD {_fmt_num(p15_d['G1_source_half_tick_10pct_vol']['macd_literal_osc']['sharpe_raw'], '+.2f')})*<br>**3bps unscaled:** **{_fmt_num(p15_d['G1_apples_to_apples_3bps_unscaled']['sharpe_raw'], '+.2f')}** *(MACD {_fmt_num(p15_d['G1_benchmark_apples_to_apples_3bps_unscaled']['sharpe_raw'], '+.2f')})* | "
            f"**MOO (3bps unscaled):** {_fmt_num(p15_d['G2']['moo']['sharpe_raw'], '+.2f')}<br>**MOC (3bps unscaled):** {_fmt_num(p15_d['G2']['moc']['sharpe_raw'], '+.2f')} | "
            f"**{_fmt_num(p15_d['G3']['sharpe_raw'], '+.2f')}** *(5bps unscaled; MACD {_fmt_num(p15_d['G3_benchmark_macd_5bps']['sharpe_raw'], '+.2f')})* | "
            f"**{_fmt_num(p15_d['G4']['post_cutoff_extension']['oos_10bps']['sharpe_raw'], '+.2f')}** / **{_fmt_num(p15_d['G4']['post_cutoff_extension']['oos_25bps']['sharpe_raw'], '+.2f')}**<br>*(MACD {_fmt_num(p15_d['G4']['post_cutoff_extension']['benchmark']['sharpe_raw'], '+.2f')})* | "
            f"**{_fmt_num(p15_d['G4']['oos_10bps']['sharpe_raw'], '+.2f')}** / **{_fmt_num(p15_d['G4']['oos_25bps']['sharpe_raw'], '+.2f')}**<br>*(MACD {_fmt_num(p15_d['G4']['benchmark']['sharpe_raw'], '+.2f')}; 0.5-tick/10%v: {_fmt_num(p15_d['G4']['half_tick_10pct_vol_post_pub_sensitivity']['nmm_levy_0p5tick']['sharpe_raw'], '+.2f')} vs {_fmt_num(p15_d['G4']['half_tick_10pct_vol_post_pub_sensitivity']['macd_0p5tick']['sharpe_raw'], '+.2f')})* | "
            f"Under root-specific roll schedules & `Close[t]`-aligned `close_lag2` fills, pre-2005 tuning on the `{cand_pre_n}`-root candidate subset ({excl_note}; `DC` first eligible `2006-08-22`) selects `{tuple(p15_d['pre2005_selected_alpha_beta_3bps_unscaled'])}` (`3bps` unscaled) / `{tuple(p15_d['pre2005_selected_alpha_beta_0p5tick_10pct_vol'])}` (`0.5-tick`+`10%v`) for the `27`-root `2005–2026` evaluation universe; `0.5-tick`/`10%v` `G1` (`{_fmt_num(p15_d['G1_source_half_tick_10pct_vol']['nmm_levy_literal_osc']['sharpe_raw'], '+.2f')}`) and `3bps` unscaled `G1`/`G2 MOC` (`{_fmt_num(p15_d['G1_apples_to_apples_3bps_unscaled']['sharpe_raw'], '+.2f')}`) share `close_lag2` and differ by cost/scaling. |"
        ),
        (
            f"| *(Yahoo `=F` baseline)* | Public Yahoo `22->23` unrolled `=F` (`CL` quarantined) | "
            f"{_fmt_num(p15_y['G1']['sharpe_raw'], '+.2f')} *(MACD {_fmt_num(p15_y['G1_benchmark']['sharpe_raw'], '+.2f')})* | "
            f"MOO: {_fmt_num(p15_y['G2']['moo']['sharpe_raw'], '+.2f')}<br>MOC: {_fmt_num(p15_y['G2']['moc']['sharpe_raw'], '+.2f')} | "
            f"{_fmt_num(p15_y['G3']['sharpe_raw'], '+.2f')} | "
            f"{_fmt_num(p15_y['G4']['post_cutoff_extension']['oos_10bps']['sharpe_raw'], '+.2f')} / {_fmt_num(p15_y['G4']['post_cutoff_extension']['oos_25bps']['sharpe_raw'])} | "
            f"{_fmt_num(p15_y['G4']['oos_10bps']['sharpe_raw'], '+.2f')} / {_fmt_num(p15_y['G4']['oos_25bps']['sharpe_raw'], '+.2f')} *(MACD {_fmt_num(p15_y['G4']['benchmark']['sharpe_raw'], '+.2f')})* | "
            f"Public proxy lacked `ZR, MW, OJ, DC`, `EUR` indices, `F_m`/`EURUSD` sizing, and individual-contract rolls. |"
        ),
        "",
        "## Explicit Metadata, Gate & Model Boundaries",
        "- **Zero raw-data redistribution:** All `6,990` DTN per-contract CSVs remain strictly in host-private `0700` storage outside Git and outside the MIT replication repository.",
        "- **Vendor schema, rulebook calendar & retrospective archive-availability boundaries (`field_semantics.json`):** IQFeed `HDT` provides daily per-contract `Open, High, Low, Close, Volume, OpenInterest` without a separate 26-year historical settlement column or populated historical `First Notice Date` / expired `Last Trade Date` fields. Paper `#13` applies **joint NYMEX/COMEX Chapter 7 Rule 706.C** (via COMEX Gold Chapter 113 delivery procedures; Chapter 113 establishes `100` troy oz) as an archive-independent weekday (`BMonthEnd`/`BDay`) calendar-formula FND proxy (not a certified historical CME holiday calendar), requires an observed outgoing contract close quote to roll (using a **retrospective `[dt, end_date]` archive-availability classification** to distinguish temporary holiday-cutoff deferrals from permanent outgoing truncations, never certifying last-prior closes and propagating permanent-truncation `NaN`s through adjusted OHLCV and held execution), aligns `$1B` `close_lag2` capacity `Q / ADV20` to `Close[t-1]` execution prices, exact drifted pre-trade roll inventory, absorbing simulator bankruptcy state, and contract-own 20d ADV without silent cross-contract fallback, and treats `same_close_t0` as an audit-constructed non-causal diagnostic rather than identification of the authors' private code.",
        "- **Conditional retrospective coverage, literal-stub & liquidity boundaries (Paper `#14`):** Reconstructs monthly panels under pinned `ca66dc66` rules (`>= +2m` delivery month, `>= 14d` post-month-end observed coverage, and `avg_vol >= 1,000`), stripping only literal non-missing `O=H=L=C=V=0` vendor stubs so genuine missing boundary dates remain `NaN` (`unavailable`). Because `>= 14d` post-month coverage observes future month-`M+1` trading dates, the panel is a conditional source-rule reconstruction rather than a Day-1 PIT screen. During CME Live Cattle's `2006-01..2007-05` pit-to-Globex transition (`17` warmup months), DTN electronic-only volume is `< 1,000` (vs TradingCharts combined pit+electronic `> 12,000`), leaving those `17` warmup cells `NaN` in primary `G1` (`OI >= 10,000` warmup-bridged sensitivity reported separately). `G2 MOC` freezes `G1` OC policy choices; `G3` is the clean `8.6bps` pass-through (`10bps` MOO reported separately as a cost-only sensitivity).",
        f"- **Root lifecycle, retrospective rollover-availability classification, candidate tuning universe & scaling boundaries (Paper `#15`):** Applies archive-independent weekday (`BMonthEnd`/`BDay`) root-specific exchange lifecycle formulas (ICE Brent `EB` Rule M.1(b) `M-2` last BD from Mar 2016 onward with M.1(b)(ii) Christmas/New-Year-predecessor step-back, and Rule M.1(a) BD immediately preceding 15th calendar day before `M` through Feb 2016; NYMEX WTI `25th-3BD` of `M-1`; NYMEX NG `last BD of M-1 - 2BD`; ICE Softs `KC` `7BD` before 1st BD of `M`, `CC` `10BD` before 6th BD of `M`, `CT` `5BD` before 1st BD of `M`, `OJ` 1st BD of `M`, `SB` last BD of `M-1`; 3rd Friday of `M` for `ES, NQ, CAC40/MT, FESX/EX, FDAX/XG`; CME Milk `@DA` last BD of `M`; CBOT/MGEX/COMEX prior-month-end FND formula for grains/metals, qualified as prefix-invariant weekday calendar-formula proxies rather than certified historical exchange holiday tables; HKFE Hang Seng omitted without BVMF Brazil `HSI` substitution), forms the cross-market panel on dates with `>= 15` active roots, preserves both carried root lot count AND outgoing contract identity across exchange holidays and unquoted roll cutoffs until an observed outgoing close quote supports the roll (using a **retrospective `[dt, end_date]` archive-availability check** to separate temporary holiday-stub deferrals from permanent archive-truncation forced rolls, preserving cumulative truncation events across terminal `Open`-only bars and `active_cnt >= 15` filtered dates so held valuation fails closed to `unavailable`), evaluates pre-2005 hyperparameter selection (`2002-12-15..2004-12-31`) on the **`{cand_pre_n}`-root candidate subset** ({excl_note} due to `PA` `QPAH04`'s `2004-03-30` vendor truncation; note CME Milk `DC` only reaches first eligibility on `2006-08-22`, so not all candidate roots are concurrently active in `2002–2004`) before evaluating `2005–2026` `G1–G4` across the **`27`-root candidate evaluation universe**, preserves clock-specific observed `Open` quotes and signed held/MOO PnL (`dp_co`, `dp_oc`) with nonnegative gross exposure, and prices executable `close_lag2` trades at observed `Close[t]` & `FX[t]`. `G1` (`0.5-tick` + audit-defined `252d` `10%` portfolio-vol overlay) and matched `3bps` unscaled `G1`/`G2 MOC` both use `close_lag2` and differ by cost/scaling configuration, not clock. Downstream graph/target eligibility requires observed `raw_px > 0` (`0` held-negative roots observed), root-level `|Delta X|` costs omit mandatory delivery-roll spread legs when lot count stays constant, and multipliers/ticks are current reference specs rather than historical PIT series.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Commercial DTN Lane D Upgrade (Papers #13, #14, #15)")
    parser.add_argument("--dtn-dir", type=Path, default=DEFAULT_DTN_DIR, help="Path to private extracted DTN archive")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dtn_dir: Path = args.dtn_dir
    print(f"Verifying all internal SHA256SUMS in private DTN root: {dtn_dir} ...")
    v_dtn = verify_dtn_archive_manifest(dtn_dir)
    sums_sha = sha256_bytes_of_file(dtn_dir / "SHA256SUMS")
    manifest_sha = sha256_bytes_of_file(dtn_dir / "manifest.json")
    print(f"  Verified {v_dtn['verified_file_count']} files (0 missing, 0 mismatches).")

    mdf = pd.read_csv(dtn_dir / "contracts_metadata.csv")
    ok_meta = mdf[mdf["history_status"] == "ok"].copy()

    print("[1/3] Paper #13 (arXiv:2511.08571v1) — COMEX Gold QGC individual contracts...")
    res13 = run_paper13_dtn_gold_audit(dtn_dir, ok_meta)

    print("[2/3] Paper #14 (arXiv:2609.12227v1) — 15-Commodity delivery-avoidance contracts...")
    res14 = run_paper14_dtn_seasonality_audit(dtn_dir, ok_meta, RAW_PUBLIC_DIR)

    print("[3/3] Paper #15 (arXiv:2501.07135v1) — 27-Contract backward-Panama Network Momentum...")
    res15 = run_paper15_dtn_network_momentum_audit(dtn_dir, ok_meta)

    elapsed = round(time.perf_counter() - t0, 2)
    phase2_public = json.loads((ARTIFACTS_DIR / "cohort_phase2_results.json").read_text())

    payload = {
        "audit_release": "qfin-audit-v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime_seconds": elapsed,
        "provenance": {
            "dtn_archive_manifest_sha256": manifest_sha,
            "sha256sums_file_sha256": sums_sha,
            "verified_file_count": v_dtn["verified_file_count"],
            "contract_csv_count": int(len(ok_meta)),
            "daily_observations_total": int(ok_meta["daily_rows"].sum()),
            "raw_redistribution": "PROHIBITED_HOST_PRIVATE_ONLY",
        },
        "papers": {
            "arXiv:2511.08571v1": res13,
            "arXiv:2609.12227v1": res14,
            "arXiv:2501.07135v1": res15,
        },
    }

    clean_payload = _sanitize_for_rfc8259_json(payload)
    assert isinstance(clean_payload, dict)
    json_text = json.dumps(clean_payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    md_text = render_dtn_upgrade_markdown(clean_payload, phase2_public)
    out_json = ARTIFACTS_DIR / "lane_d_dtn_upgrade_results.json"
    out_md = ARTIFACTS_DIR / "lane_d_dtn_upgrade_report.md"
    out_json.write_text(json_text)
    out_md.write_text(md_text)
    print(f"\nCompleted Lane D DTN upgrade in {elapsed:.2f}s -> {out_json}")
    print(md_text)


if __name__ == "__main__":
    main()
