"""Lane C clean-room reruns & G1-G4 audits (Cross-Sectional US Equities, Matrix Dynamics, & Frontier VARX).

Round-2 Audit Remediation:
1. Paper #9 (`arXiv:2511.12490v1`, Singha, submitted 2025-11-16):
   - Fixes `rolling(63, min_periods=63)` (replacing `min_periods=45` so the literal 63-observation
     drift regime NEVER activates before observation 63!).
   - Evaluates ALL THREE ambiguous endpoint interpretations of `2010-2011 / 2015-2016 / 2020-2021`:
     (a) three 1-year end-windows (`2011`, `2016`, `2021`),
     (b) three 1-year half-open start-windows (`2010`, `2015`, `2020`, i.e., `[2010, 2011)`),
     (c) three 2-year inclusive spans (`2010-2011`, `2015-2016`, `2020-2021`).
   - Preserves the §2.2 non-resetting dynamic kill-switch (`_apply_singha_scaling_and_killswitch` with
     `override_scale=1.0`) in G3/G4 independently of replacing `s*` leverage scaling, notes that the
     source's qualitative correlation-break trigger is unresolved, and emits BOTH fixed-window/fixed-0.6bps
     single-axis controls (`raw_close_only` AND `pit_membership_only`!) alongside composite G3.
2. Paper #10 (`arXiv:2607.27461v1`, Halperin, submitted 2026-07-29):
   - Aligns chain conditioning with source §3.4 & Appendix C.1:
     - Return chain `cR` is conditioned on **`vol_63` alone** (matching source §3.4 lines 882-887!).
     - Volatility chain `cV` is conditioned on the source's **9-predictor final set** (`size_proxy`,
       `beta_252`, `amihud_21`, `vol_63`, `vol_126`, `vol_252`, `mkt_loading`, `dist_centrality`, and
       surrogate-corrected `h=21` conditional-mutual-information lead-lag `TE(x -> mkt; h=21)`, omitting
       extraneous `mom_12_1`!).
   - Runs monthly walk-forward refits (matching Section 5 line 1586, and surfacing the Section 4 annual vs
     Section 5 monthly refit contrast), labels `omd_inspired_public_proxy` honestly (private repo +
     market-cap shares_out unavailable), adds single-axis `pit_only` / `1x_cap_only` / `rf_cash_only`
     controls so composite G3 is never conflated with PIT-only, and marks `G4a` post-cutoff as
     `unresolved_day_cutoff` (evaluating only `G4b` retrospective strict post-v1 `2026-07-30+`).
3. Paper #11 (`arXiv:2501.12074v2`, Park, submitted 2025-01-22):
   - Removes `[Exact]` badge and eliminates the false statement attributing our re-estimated `TSLA`
     cluster to Park §4.4!
   - Preserves a distinct **published Table 2-3 selected cluster & weights arm** (`{AAPL: 0.0570,
     NVDA: 0.7118, META: 0.0000, UNH: 0.2311}` vs 10-stock EW) as G1 primary reference, while
     separately reporting our **mutable-Yahoo K-Means/SLSQP method rerun** (`[Proxy]`, comparing
     `ex_post` test-winner selection vs `ex_ante` train-winner selection on the same 10 stocks).
4. Paper #12 (`arXiv:2604.03948v1` / MDPI *Eng. Proc.* `10.3390/engproc2023039034`, online **2023-06-30**):
   - Updates online VARX coefficients **every single trading day `t`** (removing `t % 5 == 0` throttling!).
   - Runs the **complete G1-G4 waterfall on BOTH Universe 1 (`GVMC` mutual funds, explicitly marking
     `G2["moo"] = None` / `unavailable` on daily NAV mutual funds!) AND Universe 2 (`Sectors + Bonds`)**,
     with each universe's matched benchmarks (`60/40`, `EW`, `SP500TR`, `1-mo Rolling Tangency`).
   - Fixes publication dates per Crossref DOI metadata: online DOI publication is **`2023-06-30`**
     (`G4b` strict post-DOI `2023-07-03..2026-11-27`), conference presentation is `2023-07-12..14`
     (`2023-07-17..2026-11-27` post-conference), and arXiv v1 is `2026-04-05` (`2026-04-06..2026-11-27`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import minimize, minimize_scalar
from sklearn.cluster import KMeans

from qfin_audit.metrics import build_adjusted_ohlc_returns, compute_metrics, simulate_multi_asset
from qfin_audit.sp500_identity import (
    QUARANTINED_HISTORICAL_PIT_INTERVALS,
    QUARANTINED_REUSED_OR_MISMATCHED_SP500_SYMBOLS,
    SURVIVING_ISSUER_MIN_PIT_DATE,
)


def _load_sp500_panel(
    sp_dir: Path,
    start_date: str = "2004-01-01",
    end_date: str = "2026-11-27",
    manifest_path: Path | None = None,
) -> dict[str, object]:
    """Load cached S&P 500 equity CSVs + current/historical membership tables with strict security-identity,
    manifest-pin coverage, and coherent unclipped OHLC enforcement (`Review §2.3 & §3`).

    Guarantees:
    1. **Consumed-file pin coverage**: When `manifest_path` exists (auto-detected at `sp_dir.parent.parent / "manifest.json"`
       when `manifest_path is None`), rejects any CSV in `sp_dir` that lacks an `"ok"` SHA-256 pin in `manifest.json`
       (preventing status-only or unmanifested equity CSVs like `B.csv` from entering the panel!).
    2. **Explicit hardcoded security-identity quarantine**: Quarantines all `34` configured recycled/mismatched non-current symbols
       (`QUARANTINED_REUSED_OR_MISMATCHED_SP500_SYMBOLS`) BEFORE feature calculation, cross-sectional normalization,
       or portfolio construction, and enforces interval-level corporate-action boundaries (`SURVIVING_ISSUER_MIN_PIT_DATE`,
       `QUARANTINED_HISTORICAL_PIT_INTERVALS`, and `eff_start >= first_bar_date`) on surviving-available histories.
    3. **Causal forward-only price validity & coherent unclipped OHLC legs (`Review §3.4`)**: If any bar `t_bad` has
       non-positive or non-finite raw/adjusted OHLC quotes, masks ONLY `t >= t_bad` (`causal_invalid_cutoffs[sym] = t_bad`)
       while preserving all strictly valid earlier history `< t_bad` 100% invariant to future quote corruption, and performs
       ZERO independent leg clipping on `r_cc / r_co / r_oc`, preserving `(1 + r_co) * (1 + r_oc) == 1 + r_cc` identically!
    """
    resolved_mp = manifest_path
    if resolved_mp is None:
        cand_mp = sp_dir.parent.parent / "manifest.json"
        if cand_mp.exists():
            resolved_mp = cand_mp

    pinned_sp500_keys: set[str] | None = None
    if resolved_mp is not None and resolved_mp.exists():
        mdata = json.loads(resolved_mp.read_text())
        fmap: dict[str, dict] = mdata.get("files", {})
        pinned_sp500_keys = {
            k
            for k, v in fmap.items()
            if k.startswith("sp500/")
            and v.get("status") == "ok"
            and "sha256" in v
            and v.get("hash_verified") is not False
        }

    const_df = pd.read_csv(sp_dir / "_constituents_current.csv")
    pit_df = pd.read_csv(sp_dir / "_pit_ticker_start_end.csv")
    cur_syms = {str(s).strip() for s in const_df["Symbol"].dropna().unique()}
    cur_date_added = {
        str(r["Symbol"]).strip().replace("/", "_"): str(r["Date added"]).strip()
        for _, r in const_df.iterrows()
        if pd.notna(r.get("Date added"))
    }

    adj_close, raw_close, r_cc, r_co, r_oc, vol_d = {}, {}, {}, {}, {}, {}
    first_bar_dates: dict[str, pd.Timestamp] = {}
    causal_invalid_cutoffs: dict[str, pd.Timestamp] = {}
    quarantined_reused: dict[str, str] = {}
    quarantined_invalid_px: dict[str, str] = {}

    for csv_p in sorted(sp_dir.glob("*.csv")):
        rel_key = f"sp500/{csv_p.name}"
        if pinned_sp500_keys is not None and rel_key not in pinned_sp500_keys:
            raise RuntimeError(
                f"Refusing to ingest unpinned or status-only S&P 500 file {rel_key} not verified in {resolved_mp}"
            )
        if csv_p.name.startswith("_"):
            continue
        sym = csv_p.stem
        if sym in QUARANTINED_REUSED_OR_MISMATCHED_SP500_SYMBOLS:
            quarantined_reused[sym] = QUARANTINED_REUSED_OR_MISMATCHED_SP500_SYMBOLS[sym]
            continue

        try:
            df = pd.read_csv(csv_p)
        except Exception:
            continue
        if len(df) < 60:
            continue

        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        df = df[(df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))].reset_index(drop=True)
        if len(df) < 60:
            continue

        # Causal row-level quote-validity gate (`Review §3.4`):
        # Rather than screening the entire future CSV retroactively, locate the FIRST invalid/non-positive quote bar `t_bad`
        # (if any) and quarantine ONLY `t >= t_bad` so all earlier bars `< t_bad` remain strictly invariant to future data!
        px_cols = [c for c in ("open", "high", "low", "close", "adj_close") if c in df.columns]
        px_mat = df[px_cols].to_numpy(dtype=float)
        row_invalid = (~np.isfinite(px_mat)).any(axis=1) | (px_mat <= 0.0).any(axis=1)
        if row_invalid.any():
            first_bad_pos = int(np.argmax(row_invalid))
            bad_dt = pd.Timestamp(df.loc[first_bad_pos, "date"])
            quarantined_invalid_px[sym] = (
                f"Causal forward-only quarantine from first non-positive/non-finite quote at {bad_dt.strftime('%Y-%m-%d')}"
            )
            if first_bad_pos < 60:
                continue
            causal_invalid_cutoffs[sym] = bad_dt
            df = df.iloc[:first_bad_pos].copy()

        ohlc = build_adjusted_ohlc_returns(df)
        sub = ohlc.loc[start_date:end_date]
        if len(sub) < 60:
            continue
        first_bar_dates[sym] = pd.Timestamp(sub.index[0])
        adj_close[sym] = sub["adj_close"]
        raw_close[sym] = sub["raw_close"]
        # Mask `r_oc` on the initial bar where `r_cc` & `r_co` are `NaN` (no prior close) so even after `.fillna(0.0)`,
        # `(1 + r_co) * (1 + r_oc) == 1 + r_cc` holds on 100% of matrix cells!
        valid_prev = sub["r_cc"].notna()
        r_cc[sym] = sub["r_cc"]
        r_co[sym] = sub["r_co"].where(valid_prev)
        r_oc[sym] = sub["r_oc"].where(valid_prev)

        vol_d[sym] = df.set_index("date")["volume"].astype(float).reindex(sub.index)

    cc_df = pd.DataFrame(r_cc).sort_index()
    idx = cc_df.index
    ac_df = pd.DataFrame(adj_close).reindex(idx)
    rc_df = pd.DataFrame(raw_close).reindex(idx)
    co_df = pd.DataFrame(r_co).reindex(idx)
    oc_df = pd.DataFrame(r_oc).reindex(idx)
    vol_df = pd.DataFrame(vol_d).reindex(idx)

    pit_mask = pd.DataFrame(False, index=idx, columns=cc_df.columns)
    quarantined_intervals: list[dict[str, str]] = []
    seen_pit_tickers: set[str] = set()

    for _, row in pit_df.iterrows():
        tk = str(row["ticker"]).strip().replace("/", "_")
        if tk not in pit_mask.columns:
            continue
        s_str = str(row["start_date"]).strip()
        e_raw = row["end_date"]
        e_str = str(e_raw).strip() if pd.notna(e_raw) and str(e_raw).strip() != "" else ""
        if (tk, s_str, e_str) in QUARANTINED_HISTORICAL_PIT_INTERVALS:
            quarantined_intervals.append(
                {
                    "ticker": tk,
                    "interval": f"{s_str}..{e_str}",
                    "reason": QUARANTINED_HISTORICAL_PIT_INTERVALS[(tk, s_str, e_str)],
                }
            )
            continue

        s_dt = pd.Timestamp(s_str)
        e_dt = pd.Timestamp(e_str) if e_str != "" else pd.Timestamp("2099-12-31")
        eff_start = max(s_dt, first_bar_dates[tk])
        if tk in SURVIVING_ISSUER_MIN_PIT_DATE:
            min_dt_str, min_reason = SURVIVING_ISSUER_MIN_PIT_DATE[tk]
            min_dt = pd.Timestamp(min_dt_str)
            if eff_start < min_dt:
                quarantined_intervals.append(
                    {
                        "ticker": tk,
                        "interval": f"{s_str}..{min(e_dt, min_dt - pd.Timedelta(days=1)).strftime('%Y-%m-%d')}",
                        "reason": min_reason,
                    }
                )
                eff_start = max(eff_start, min_dt)
        elif s_dt < first_bar_dates[tk] and e_dt < first_bar_dates[tk]:
            quarantined_intervals.append(
                {
                    "ticker": tk,
                    "interval": f"{s_str}..{e_str}",
                    "reason": f"Ended prior to surviving security first bar date {first_bar_dates[tk].strftime('%Y-%m-%d')}",
                }
            )
            continue

        if eff_start <= e_dt:
            mask_cond = (pit_mask.index >= eff_start) & (pit_mask.index <= e_dt)
            if tk in causal_invalid_cutoffs:
                mask_cond = mask_cond & (pit_mask.index < causal_invalid_cutoffs[tk])
            pit_mask.loc[mask_cond, tk] = True
            seen_pit_tickers.add(tk)

    # Include post-snapshot 2026 S&P 500 additions from `_constituents_current.csv` starting strictly on their
    # verified `Date added` (subject to `SURVIVING_ISSUER_MIN_PIT_DATE`, `first_bar_dates`, and `causal_invalid_cutoffs`):
    for tk, da_str in cur_date_added.items():
        if tk not in pit_mask.columns or not da_str or da_str == "nan":
            continue
        da_dt = pd.Timestamp(da_str)
        eff_da = max(da_dt, first_bar_dates[tk])
        if tk in SURVIVING_ISSUER_MIN_PIT_DATE:
            eff_da = max(eff_da, pd.Timestamp(SURVIVING_ISSUER_MIN_PIT_DATE[tk][0]))
        if tk not in seen_pit_tickers or da_dt >= pd.Timestamp("2026-06-01"):
            mask_cond = pit_mask.index >= eff_da
            if tk in causal_invalid_cutoffs:
                mask_cond = mask_cond & (pit_mask.index < causal_invalid_cutoffs[tk])
            pit_mask.loc[mask_cond, tk] = True

    cur_cols = [c for c in cc_df.columns if c in cur_syms]
    return {
        "adj_close": ac_df,
        "raw_close": rc_df,
        "r_cc": cc_df,
        "r_co": co_df,
        "r_oc": oc_df,
        "volume": vol_df,
        "pit_mask": pit_mask,
        "current_syms": cur_cols,
        "current_date_added": cur_date_added,
        "causal_invalid_cutoffs": {k: str(v.date()) for k, v in causal_invalid_cutoffs.items()},
        "identity_quarantine_summary": {
            "scope_qualification": (
                "explicit_hardcoded_security_identity_quarantine_and_causal_forward_price_validation_on_surviving_available_histories "
                "(not an exhaustive CUSIP/PERMNO identity proof across all unquarantined histories; note that retrospective "
                "source-style current/full-history selectors in #9 G1/G2 and #10 G1/G2/as-of-completeness apply whole-window "
                "membership/completeness screens, whereas PIT-masked G3/G4 arms apply causal forward-only masking)"
            ),
            "loaded_equities_count": int(cc_df.shape[1]),
            "current_constituents_count": len(cur_cols),
            "quarantined_reused_or_mismatched_symbol_count": len(quarantined_reused),
            "quarantined_invalid_price_symbol_count": len(quarantined_invalid_px),
            "causal_forward_invalid_cutoff_count": len(causal_invalid_cutoffs),
            "quarantined_historical_interval_count": len(quarantined_intervals),
            "quarantined_reused_symbols": sorted(quarantined_reused.keys()),
            "quarantined_invalid_price_symbols": sorted(quarantined_invalid_px.keys()),
            "quarantined_historical_intervals": quarantined_intervals,
        },
    }


def _scope_invalid_cutoffs_to_end(
    invalid_cutoffs: dict[str, str] | None, eval_end: str | pd.Timestamp | None
) -> dict[str, str] | None:
    """Filter `invalid_cutoffs` to cutoffs falling on or before `eval_end` (`None` keeps all cutoffs)."""
    if not invalid_cutoffs:
        return None
    if eval_end is None:
        return dict(invalid_cutoffs)
    end_ts = pd.Timestamp(eval_end)
    scoped = {sym: dt_str for sym, dt_str in invalid_cutoffs.items() if pd.Timestamp(dt_str) <= end_ts}
    return scoped or None


def _effective_target_schedule(
    w_df: pd.DataFrame, rebalance_mask: pd.Series | None = None
) -> pd.DataFrame:
    """Expand sparse decision-date targets (`rebalance_mask`) into the active pre-drift target schedule on every bar.

    Matches `simulate_multi_asset`: the very first decision row (`iloc[0]`) always initializes the schedule (`started`),
    and subsequent rows update the active target vector ONLY where `rebalance_mask` is `True` (carrying forward the
    previous active target vector across `False` rows).
    """
    W_clean = w_df.ffill().fillna(0.0)
    if rebalance_mask is None or len(W_clean) == 0:
        return W_clean
    reb_s = rebalance_mask.reindex(W_clean.index).fillna(False).astype(bool)
    reb = reb_s.to_numpy(dtype=bool, copy=True)
    reb[0] = True
    W_arr = W_clean.to_numpy(dtype=float, copy=True)
    out = np.empty_like(W_arr)
    curr = W_arr[0].copy()
    for i in range(len(W_arr)):
        if reb[i]:
            curr = W_arr[i].copy()
        out[i] = curr
    return pd.DataFrame(out, index=W_clean.index, columns=W_clean.columns)


def _assert_no_unpriceable_quarantined_holding(
    w_df: pd.DataFrame,
    invalid_cutoffs: dict[str, str],
    context_label: str,
    exec_mode: str = "close_lag1",
    eval_start: str | None = None,
    eval_end: str | None = None,
    rebalance_mask: pd.Series | None = None,
) -> None:
    """Refuse to silently execute, liquidate, or carry a nonzero holding across an explicitly quarantined invalid quote
    (`Round-8 §3.1` & `Round-9 §2.2`).

    Execution-ownership exposure on bar `t` (`[eval_start : eval_end]`, using `w_eff = _effective_target_schedule(w_df, rebalance_mask)`):
    - `same_close`: `w_eff.loc[t]` earns `r_cc[t]`.
    - `next_open`:
      * overnight pre-open inventory (`Close[t-1] -> Open[t]` & opening auction trade at `Open[t]`): `w_eff.shift(2).loc[t]`
        (catches selling `target[t-2] != 0 -> target[t-1] == 0` at `Open[t]` across an invalid `t`!), AND
      * post-open intraday inventory (`Open[t] -> Close[t]`): `w_eff.shift(1).loc[t]`.
    - `close_lag1`:
      * close rebalance at `Close[t-1]` (`t - 1 >= bad_ts`): `w_eff.shift(2).loc[t]` / `w_eff.shift(1).loc[t]`, AND
      * close-to-close held inventory (`Close[t-1] -> Close[t]`): `w_eff.shift(1).loc[t]`.
    - `close_lag2`:
      * close rebalance at `Close[t-1]` (`t - 1 >= bad_ts`): `w_eff.shift(3).loc[t]` / `w_eff.shift(2).loc[t]`, AND
      * close-to-close held inventory (`Close[t-1] -> Close[t]`): `w_eff.shift(2).loc[t]`.
    """
    if not invalid_cutoffs or len(w_df) == 0:
        return
    w_eff = _effective_target_schedule(w_df, rebalance_mask=rebalance_mask)
    if exec_mode == "same_close":
        legs_to_check = [("same_close held", w_eff)]
    elif exec_mode == "next_open":
        legs_to_check = [
            ("next_open pre-open carried overnight", w_eff.shift(2).fillna(0.0)),
            ("next_open post-open intraday", w_eff.shift(1).fillna(0.0)),
        ]
    elif exec_mode == "close_lag1":
        legs_to_check = [
            ("close_lag1 held", w_eff.shift(1).fillna(0.0)),
            ("close_lag1 prior-close exit", w_eff.shift(2).fillna(0.0)),
        ]
    elif exec_mode == "close_lag2":
        legs_to_check = [
            ("close_lag2 held", w_eff.shift(2).fillna(0.0)),
            ("close_lag2 prior-close exit", w_eff.shift(3).fillna(0.0)),
        ]
    else:
        raise ValueError(f"Unknown exec_mode in _assert_no_unpriceable_quarantined_holding: {exec_mode}")

    idx_sub = w_eff.loc[eval_start:eval_end].index
    if len(idx_sub) == 0:
        return
    for sym, dt_str in invalid_cutoffs.items():
        if sym not in w_eff.columns:
            continue
        bad_ts = pd.Timestamp(dt_str)
        if bad_ts > idx_sub[-1]:
            continue
        for leg_name, leg_df in legs_to_check:
            # Note: for `close_lag1 prior-close exit` (`Close[t-1]`), `t - 1 >= bad_ts` means `t > bad_ts` (`idx > bad_ts`);
            # for `next_open pre-open carried overnight`, `Open[t]` IS on `t >= bad_ts`!
            sub_leg = leg_df.loc[eval_start:eval_end, sym]
            if leg_name.endswith("prior-close exit"):
                held_after_bad = sub_leg.loc[sub_leg.index > bad_ts]
            else:
                held_after_bad = sub_leg.loc[bad_ts:]
            if len(held_after_bad) == 0:
                continue
            max_held = float(held_after_bad.abs().max())
            if max_held > 1e-12:
                raise RuntimeError(
                    f"Unpriceable quarantined quote in {context_label}: {sym} has causal invalid quote cutoff {dt_str} "
                    f"while {leg_name} ownership remains nonzero (max |w|={max_held:.6f}); refusing to invent executable flat mark"
                )


def _clock_aligned_gross_leverage(
    w_df: pd.DataFrame, exec_mode: str = "close_lag1", rebalance_mask: pd.Series | None = None
) -> pd.Series:
    """Return clock-aligned gross leverage earned on each return bar `t`:
    - `same_close`: `w_eff.abs().sum(axis=1)`,
    - `close_lag1` / `next_open`: `w_eff.shift(1).fillna(0.0).abs().sum(axis=1)`,
    - `close_lag2`: `w_eff.shift(2).fillna(0.0).abs().sum(axis=1)`.
    """
    w_eff = _effective_target_schedule(w_df, rebalance_mask=rebalance_mask)
    lag = 0 if exec_mode == "same_close" else (2 if exec_mode == "close_lag2" else 1)
    w_held = w_eff.shift(lag).fillna(0.0) if lag > 0 else w_eff
    return w_held.abs().sum(axis=1)


# =============================================================================
# Paper #9: Singha (arXiv:2511.12490v1, submitted 2025-11-16)
# =============================================================================

def _build_singha_unicorn_weights(
    px_for_value: pd.DataFrame,
    r_cc: pd.DataFrame,
    universe_mask: pd.DataFrame | None = None,
    min_names_per_side: int = 1,
) -> pd.DataFrame:
    """Compute Singha (2025) Eqs. (1)-(4) daily cross-sectional market-neutral unit-gross weights.

    CRITICAL (`Round-10 §2.4 #9`):
    1. Uses literal `rolling(63, min_periods=63)` on `pos_ind.shift(1)` so the 63-day drift regime NEVER activates
       before 63 prior return observations exist!
    2. `min_names_per_side`:
       - `1` (default, literal source §2.2 Eq. 4): standardizes all valid active `EDGE` names and normalizes any
         two-sided day (`>= 1` positive and `>= 1` negative `z` score) to `+0.5` long / `-0.5` short (`1.0` gross),
         without imposing an extra breadth floor!
       - `>= 4`: separate labeled audit breadth-floor sensitivity (`G1_audit_min4_per_side_breadth_floor_sensitivity`).
    """
    if universe_mask is not None:
        px = px_for_value.where(universe_mask)
        ret = r_cc.where(universe_mask)
    else:
        px = px_for_value
        ret = r_cc

    inv_p = (1.0 / px.replace(0.0, np.nan)).where(px > 0.0)
    val_rank = inv_p.rank(axis=1, pct=True)

    ret_10d = (1.0 + ret.fillna(0.0)).rolling(10, min_periods=10).apply(np.prod, raw=True) - 1.0
    ret_10d = ret_10d.where(px.notna())
    rev_raw = -ret_10d
    rev_mu = rev_raw.mean(axis=1)
    rev_sd = rev_raw.std(axis=1, ddof=1).replace(0.0, np.nan)
    rev_z = rev_raw.sub(rev_mu, axis=0).div(rev_sd, axis=0)

    base = 0.7 * val_rank + 0.3 * rev_z
    pos_ind = (ret > 0.0).astype(float).where(ret.notna())
    up_frac = pos_ind.shift(1).rolling(63, min_periods=63).mean()

    in_reg = up_frac > 0.60
    edge_active = base.where(in_reg)

    e_mu = edge_active.mean(axis=1)
    e_sd = edge_active.std(axis=1, ddof=1).replace(0.0, np.nan)
    z = edge_active.sub(e_mu, axis=0).div(e_sd, axis=0)

    z_pos = z.clip(lower=0.0)
    z_neg = (-z).clip(lower=0.0)
    sum_pos = z_pos.sum(axis=1).replace(0.0, np.nan)
    sum_neg = z_neg.sum(axis=1).replace(0.0, np.nan)

    min_k = max(1, int(min_names_per_side))
    valid_day = ((z_pos > 0).sum(axis=1) >= min_k) & ((z_neg > 0).sum(axis=1) >= min_k)
    w = 0.5 * z_pos.div(sum_pos, axis=0).fillna(0.0) - 0.5 * z_neg.div(sum_neg, axis=0).fillna(0.0)
    return w.where(valid_day, 0.0).fillna(0.0)


def _apply_singha_scaling_and_killswitch(
    w_unit: pd.DataFrame,
    r_cc: pd.DataFrame,
    r_co: pd.DataFrame | None,
    r_oc: pd.DataFrame | None,
    exec_mode: str,
    cost_bps: float,
    windows: list[tuple[str, str, str, str]],
    enable_killswitch: bool = True,
    override_scale: float | None = None,
    scale_exec_mode: str | None = None,
    rf_daily: pd.Series | float = 0.0,
    accrue_cash_rf: bool = False,
    short_borrow_ann: float = 0.0,
    return_events: bool = False,
    invalid_cutoffs: dict[str, str] | None = None,
    context_label: str = "Paper #9 Singha book",
) -> pd.DataFrame | tuple[pd.DataFrame, list[dict]]:
    """Apply unclamped Eq. (5) `s* = min(0.12/TrainVol, 0.15/|TrainMaxDD|)` (or fixed `override_scale`
    for `1x` unit-gross hygiene!) + §2.2 non-resetting kill-switch (`DD <= -30%`, `63d <= -10%`, `vol > 3x target`).

    Key Round-5/Round-8 guarantees (`Review §2.2 #9 & Round-8 §3.1`):
    1. **Per-clock stateful kill schedule with preserved G1 training scale (`scale_exec_mode`)**:
       In single-axis G2 clock stress (`exec_mode="next_open"` or `"close_lag2"`), passing `scale_exec_mode="close_lag1"`
       preserves the exact G1-trained pre-kill scale `s*` (without retraining `s*`), while evaluating each test block's
       stateful kill breach on **`exec_mode`'s own realized equity path**!
    2. **Consistent institutional-NAV trigger basis**:
       When `accrue_cash_rf=True` or `short_borrow_ann > 0` (as in G3/G4), the kill-switch pre-pass includes the exact
       same `rf_daily`, `accrue_cash_rf`, and `short_borrow_ann` carry terms so shutdown triggers directly from the
       reported institutional portfolio NAV!
    3. **Per-window invalid-quote holding guard (`invalid_cutoffs`)**:
       Validates BOTH training-scale windows (when `override_scale is None`) AND each OOS test block (`ext_idx`)
       BEFORE `simulate_multi_asset` consumes zero-filled quarantined legs!
    """
    train_clock = exec_mode if scale_exec_mode is None else scale_exec_mode
    max_tr_e = max(tr_e for _, tr_e, _, _ in windows) if windows else None
    if override_scale is None:
        if invalid_cutoffs:
            for tr_s, tr_e, _, _ in windows:
                _assert_no_unpriceable_quarantined_holding(
                    w_unit, invalid_cutoffs, f"{context_label} train ({tr_s}..{tr_e})",
                    exec_mode=train_clock, eval_start=tr_s, eval_end=tr_e,
                )
        net_unit, _ = simulate_multi_asset(
            w_unit,
            r_cc.fillna(0.0),
            r_co=r_co if train_clock == "next_open" else None,
            r_oc=r_oc if train_clock == "next_open" else None,
            exec_mode=train_clock,
            cost_bps=cost_bps,
            rf_daily=rf_daily,
            accrue_cash_rf=accrue_cash_rf,
            short_borrow_ann=short_borrow_ann,
            invalid_cutoffs=_scope_invalid_cutoffs_to_end(invalid_cutoffs, max_tr_e),
            context_label=f"{context_label} train pre-pass",
        )
    else:
        net_unit = pd.Series(dtype=float)

    w_scaled = pd.DataFrame(0.0, index=w_unit.index, columns=w_unit.columns)
    kill_events: list[dict] = []

    for tr_s, tr_e, te_s, te_e in windows:
        if override_scale is not None:
            s_star = float(override_scale)
        else:
            sub_tr = net_unit.loc[tr_s:tr_e].dropna()
            if len(sub_tr) > 60:
                vol_tr = float(sub_tr.std(ddof=1) * math.sqrt(252.0))
                w_arr = np.concatenate([[1.0], np.cumprod(1.0 + sub_tr.to_numpy(dtype=float))])
                mdd_tr = abs(float(np.min(w_arr / np.maximum.accumulate(w_arr) - 1.0)))
                s_star = min(0.12 / max(vol_tr, 1e-6), 0.15 / max(mdd_tr, 1e-6))
            else:
                s_star = 1.0

        # Include up to 2 prior trading days before `te_s` when simulating `r_pre` so `next_open` (`shift(1)`)
        # and `close_lag2` (`shift(2)`) evaluate day 0..1 of `te_s:te_e` accurately (starting from 0 pre-block weight
        # or prior block weight in `w_scaled`!).
        te_idx = w_unit.loc[te_s:te_e].index
        if len(te_idx) == 0:
            continue
        loc_te0 = w_unit.index.get_loc(te_idx[0])
        if isinstance(loc_te0, slice):
            loc_te0 = loc_te0.start
        pre_lo = max(0, int(loc_te0) - 2)
        ext_idx = w_unit.index[pre_lo : int(loc_te0) + len(te_idx)]

        w_win = w_unit.loc[te_s:te_e].copy() * s_star
        if invalid_cutoffs and not enable_killswitch:
            w_chk = w_scaled.reindex(ext_idx).copy()
            w_chk.loc[te_s:te_e] = w_win
            _assert_no_unpriceable_quarantined_holding(
                w_chk, invalid_cutoffs, f"{context_label} test ({te_s}..{te_e})",
                exec_mode=exec_mode, eval_start=te_s, eval_end=te_e,
            )
        if enable_killswitch and len(w_win) > 1:
            w_sim = w_scaled.reindex(ext_idx).copy()
            w_sim.loc[te_s:te_e] = w_win
            # Note: Do NOT pass `invalid_cutoffs` before kill-switch evaluation here, because if a stateful kill-switch
            # flattens the book BEFORE `bad_ts`, post-kill inventory is `0`! Instead, validate post-kill `w_chk` below
            # AND pass `invalid_cutoffs` to the final post-kill `simulate_multi_asset` consumer!
            r_pre_full, _ = simulate_multi_asset(
                w_sim,
                r_cc.reindex(ext_idx).fillna(0.0),
                r_co=r_co.reindex(ext_idx).fillna(0.0) if r_co is not None else None,
                r_oc=r_oc.reindex(ext_idx).fillna(0.0) if r_oc is not None else None,
                exec_mode=exec_mode,
                cost_bps=cost_bps,
                rf_daily=rf_daily,
                accrue_cash_rf=accrue_cash_rf,
                short_borrow_ann=short_borrow_ann,
            )
            r_pre = r_pre_full.loc[te_s:te_e]
            wealth = 1.0
            peak = 1.0
            r_hist: list[float] = []
            kill_dt = None
            trig_reason = ""
            for dt, rv in r_pre.items():
                wealth *= 1.0 + float(rv)
                peak = max(peak, wealth)
                r_hist.append(float(rv))
                dd = wealth / peak - 1.0
                r63 = (float(np.prod([1.0 + x for x in r_hist[-63:]])) - 1.0) if len(r_hist) >= 63 else 0.0
                v21 = (float(np.std(r_hist[-21:], ddof=1)) * math.sqrt(252.0)) if len(r_hist) >= 21 else 0.0
                if dd <= -0.30 or r63 <= -0.10 or v21 > 0.36:
                    kill_dt = dt
                    reasons = []
                    if dd <= -0.30:
                        reasons.append(f"dd={dd:.4f}<=-0.30")
                    if r63 <= -0.10:
                        reasons.append(f"r63={r63:.4f}<=-0.10")
                    if v21 > 0.36:
                        reasons.append(f"v21={v21:.4f}>0.36")
                    trig_reason = ",".join(reasons)
                    break
            if kill_dt is not None:
                pos = w_win.index.get_loc(kill_dt)
                if isinstance(pos, slice):
                    pos = pos.start
                pos_i = int(pos)
                # CRITICAL SHUTDOWN CLOCK (`Review §2.5 #9`, `Round-4 §2.2 #9`, & `Round-5 §3.3 #9`):
                # Observing the breach on `kill_dt` sets `w_win.iloc[pos_i:] = 0.0`.
                # - On `close_lag1` (`G1`), zeroing `w_win[kill_dt]` corresponds to a **source-style / idealized same-close
                #   daily-bar assumption** (first zero-exposed return bar `kill_dt + 1`; NOT an executable post-close fill,
                #   since source §6's intraday risk mark is unavailable from daily closes alone).
                # - On `next_open` (`G2 MOO` / `G3` / `G4`) and `close_lag2` (`G2 MOC`), zeroing `w_win[kill_dt:]` executes
                #   an **actionable post-close flatten** at `Open[kill_dt + 1]` or `Close[kill_dt + 1]` respectively!
                w_win.iloc[pos_i:] = 0.0
                is_idealized_g1 = exec_mode == "close_lag1"
                fill_offset = 0 if is_idealized_g1 else 1
                flat_fill_dt = (
                    str(w_win.index[pos_i + fill_offset].date())
                    if (pos_i + fill_offset) < len(w_win.index)
                    else "post_window"
                )
                if is_idealized_g1:
                    ev_rec = {
                        "test_window": f"{te_s}..{te_e}",
                        "exec_mode": exec_mode,
                        "clock_semantics": "source_style_idealized_same_close_daily_bar_assumption_not_executable_after_close",
                        "scale_s_star": round(s_star, 6),
                        "breach_close_date": str(pd.Timestamp(kill_dt).date()),
                        "idealized_same_close_flatten_date": flat_fill_dt,
                        "idealized_flatten_assumption": f"IdealizedSameClose[{flat_fill_dt}] (source §6 intraday mark unavailable on daily bars)",
                        "trigger": trig_reason,
                    }
                else:
                    ev_rec = {
                        "test_window": f"{te_s}..{te_e}",
                        "exec_mode": exec_mode,
                        "clock_semantics": "actionable_post_close_decision_next_session_fill",
                        "scale_s_star": round(s_star, 6),
                        "breach_decision_date": str(pd.Timestamp(kill_dt).date()),
                        "executable_flatten_fill_date": flat_fill_dt,
                        "executable_flatten_fill_session": (
                            f"Open[{flat_fill_dt}]" if exec_mode == "next_open" else f"Close[{flat_fill_dt}]"
                        ),
                        "trigger": trig_reason,
                    }
                kill_events.append(ev_rec)

            if invalid_cutoffs:
                w_chk = w_scaled.reindex(ext_idx).copy()
                w_chk.loc[te_s:te_e] = w_win
                _assert_no_unpriceable_quarantined_holding(
                    w_chk, invalid_cutoffs, f"{context_label} test ({te_s}..{te_e})",
                    exec_mode=exec_mode, eval_start=te_s, eval_end=te_e,
                )

        w_scaled.loc[te_s:te_e] = w_win
    if return_events:
        return w_scaled, kill_events
    return w_scaled


def run_paper09_singha_unicorn_audit(raw_dir: Path, sp_panel: dict[str, object] | None = None) -> dict:
    """Audit Singha (arXiv:2511.12490v1, submitted 2025-11-16) across G1-G4."""
    if sp_panel is None:
        sp_panel = _load_sp500_panel(raw_dir / "sp500")

    # Note (`Review §3.2 #9`): Our `_constituents_current.csv` snapshot is a retrospective November-2026 roster
    # (including 24 additions after `2025-11-16`), whereas Singha §2.1 ran on the author's unspecified Nov-2025
    # current S&P 500 snapshot. We qualify the unmasked current-roster branch explicitly as a retrospective Nov-2026
    # latest-constituent proxy, and ALSO evaluate the reconstructed as-of-`2025-11-16` surviving-available roster!
    cur_cols = list(sp_panel["current_syms"])
    cur_added_map: dict[str, str] = dict(sp_panel.get("current_date_added", {}))  # type: ignore[arg-type]
    post_v1_added_09 = sorted(
        c for c in cur_cols if c in cur_added_map and pd.Timestamp(cur_added_map[c]) > pd.Timestamp("2025-11-16")
    )
    pit_panel_mask: pd.DataFrame = sp_panel["pit_mask"]  # type: ignore[assignment]
    asof_v1_dt_09 = pit_panel_mask.index[pit_panel_mask.index <= pd.Timestamp("2025-11-16")][-1]
    asof_v1_cols_09 = [c for c in pit_panel_mask.columns if bool(pit_panel_mask.loc[asof_v1_dt_09, c])]

    ac_cur = sp_panel["adj_close"][cur_cols]
    rc_cur = sp_panel["raw_close"][cur_cols]
    inv_cut_09: dict[str, str] = dict(sp_panel.get("causal_invalid_cutoffs", {}))  # type: ignore[arg-type]
    cc_cur = sp_panel["r_cc"][cur_cols].fillna(0.0)
    co_cur = sp_panel["r_co"][cur_cols].fillna(0.0)
    oc_cur = sp_panel["r_oc"][cur_cols].fillna(0.0)

    irx_df = pd.read_csv(raw_dir / "IRX.csv", parse_dates=["date"]).set_index("date")
    rf_daily = (irx_df["close"].sort_index().astype(float) / 100.0) / 252.0

    # Evaluate ALL THREE ambiguous interpretations of "2010-2011 / 2015-2016 / 2020-2021":
    # (a) End-year 1-year windows: 2011, 2016, 2021
    windows_3x1y_end = [
        ("2006-01-03", "2010-12-31", "2011-01-03", "2011-12-30"),
        ("2011-01-03", "2015-12-31", "2016-01-04", "2016-12-30"),
        ("2016-01-04", "2020-12-31", "2021-01-04", "2021-12-31"),
    ]
    # (b) Half-open `[start, end)` 1-year windows: 2010, 2015, 2020
    windows_3x1y_halfopen = [
        ("2005-01-03", "2009-12-31", "2010-01-04", "2010-12-31"),
        ("2010-01-04", "2014-12-31", "2015-01-02", "2015-12-31"),
        ("2015-01-02", "2019-12-31", "2020-01-02", "2020-12-31"),
    ]
    # (c) Two-calendar-year inclusive spans: 2010-2011, 2015-2016, 2020-2021
    windows_3x2y = [
        ("2005-01-03", "2009-12-31", "2010-01-04", "2011-12-30"),
        ("2010-01-04", "2014-12-31", "2015-01-02", "2016-12-30"),
        ("2015-01-02", "2019-12-31", "2020-01-02", "2021-12-31"),
    ]

    def _collect_test_dates(wins: list[tuple[str, str, str, str]]) -> pd.DatetimeIndex:
        m = pd.Series(False, index=cc_cur.index)
        for _, _, ts, te in wins:
            m.loc[ts:te] = True
        return cc_cur.index[m]

    td_1y_end = _collect_test_dates(windows_3x1y_end)
    td_1y_ho = _collect_test_dates(windows_3x1y_halfopen)
    td_2y = _collect_test_dates(windows_3x2y)

    w_unit_adj = _build_singha_unicorn_weights(ac_cur, sp_panel["r_cc"][cur_cols], universe_mask=None, min_names_per_side=1)
    w_unit_adj_min4 = _build_singha_unicorn_weights(ac_cur, sp_panel["r_cc"][cur_cols], universe_mask=None, min_names_per_side=4)
    w_g1_end, kill_ev_g1 = _apply_singha_scaling_and_killswitch(  # type: ignore[misc]
        w_unit_adj, cc_cur, co_cur, oc_cur, "close_lag1", 0.6, windows_3x1y_end, enable_killswitch=True,
        return_events=True, invalid_cutoffs=inv_cut_09, context_label="Paper #9 G1 3x1y end-years",
    )
    w_g1_min4_end = _apply_singha_scaling_and_killswitch(
        w_unit_adj_min4, cc_cur, co_cur, oc_cur, "close_lag1", 0.6, windows_3x1y_end, enable_killswitch=True,
        invalid_cutoffs=inv_cut_09, context_label="Paper #9 G1 min4 breadth-floor sensitivity",
    )
    w_g1_ho = _apply_singha_scaling_and_killswitch(
        w_unit_adj, cc_cur, co_cur, oc_cur, "close_lag1", 0.6, windows_3x1y_halfopen, enable_killswitch=True,
        invalid_cutoffs=inv_cut_09, context_label="Paper #9 G1 3x1y halfopen",
    )
    w_g1_2y = _apply_singha_scaling_and_killswitch(
        w_unit_adj, cc_cur, co_cur, oc_cur, "close_lag1", 0.6, windows_3x2y, enable_killswitch=True,
        invalid_cutoffs=inv_cut_09, context_label="Paper #9 G1 3x2y inclusive",
    )

    inv_cut_09_2021 = _scope_invalid_cutoffs_to_end(inv_cut_09, "2021-12-31")
    inv_cut_09_2020 = _scope_invalid_cutoffs_to_end(inv_cut_09, "2020-12-31")
    _assert_no_unpriceable_quarantined_holding(
        w_g1_end, inv_cut_09, "Paper #9 G1 3x1y end-years", exec_mode="close_lag1", eval_end="2021-12-31"
    )
    net_g1, to_g1 = simulate_multi_asset(
        w_g1_end, cc_cur, exec_mode="close_lag1", cost_bps=0.6,
        invalid_cutoffs=inv_cut_09_2021, context_label="Paper #9 G1 3x1y end-years",
    )
    m_g1 = compute_metrics(
        net_g1.reindex(td_1y_end),
        rf_daily=rf_daily,
        turnover=to_g1.reindex(td_1y_end),
        gross_leverage=_clock_aligned_gross_leverage(w_g1_end, "close_lag1").reindex(td_1y_end),
        label="G1_3x1y_end_years_2011_2016_2021_0.6bps_literal_no_breadth_floor",
    )
    _assert_no_unpriceable_quarantined_holding(
        w_g1_min4_end, inv_cut_09, "Paper #9 G1 min4 breadth-floor sensitivity", exec_mode="close_lag1", eval_end="2021-12-31"  # type: ignore[arg-type]
    )
    net_g1_min4, to_g1_min4 = simulate_multi_asset(
        w_g1_min4_end, cc_cur, exec_mode="close_lag1", cost_bps=0.6,  # type: ignore[arg-type]
        invalid_cutoffs=inv_cut_09_2021, context_label="Paper #9 G1 min4 breadth-floor sensitivity",
    )
    m_g1_min4 = compute_metrics(
        net_g1_min4.reindex(td_1y_end),
        rf_daily=rf_daily,
        turnover=to_g1_min4.reindex(td_1y_end),
        gross_leverage=_clock_aligned_gross_leverage(w_g1_min4_end, "close_lag1").reindex(td_1y_end),  # type: ignore[arg-type]
        label="Sensitivity_audit_min4_names_per_side_breadth_floor_3x1y_0.6bps",
    )
    _assert_no_unpriceable_quarantined_holding(
        w_g1_ho, inv_cut_09, "Paper #9 G1 3x1y halfopen", exec_mode="close_lag1", eval_end="2020-12-31"  # type: ignore[arg-type]
    )
    net_g1_ho, to_g1_ho = simulate_multi_asset(
        w_g1_ho, cc_cur, exec_mode="close_lag1", cost_bps=0.6,  # type: ignore[arg-type]
        invalid_cutoffs=inv_cut_09_2020, context_label="Paper #9 G1 3x1y halfopen",
    )
    m_g1_ho = compute_metrics(
        net_g1_ho.reindex(td_1y_ho),
        rf_daily=rf_daily,
        turnover=to_g1_ho.reindex(td_1y_ho),
        gross_leverage=_clock_aligned_gross_leverage(w_g1_ho, "close_lag1").reindex(td_1y_ho),  # type: ignore[arg-type]
        label="G1_alt_3x1y_halfopen_2010_2015_2020_0.6bps",
    )
    _assert_no_unpriceable_quarantined_holding(
        w_g1_2y, inv_cut_09, "Paper #9 G1 3x2y inclusive", exec_mode="close_lag1", eval_end="2021-12-31"  # type: ignore[arg-type]
    )
    net_g1_2y, to_g1_2y = simulate_multi_asset(
        w_g1_2y, cc_cur, exec_mode="close_lag1", cost_bps=0.6,  # type: ignore[arg-type]
        invalid_cutoffs=inv_cut_09_2021, context_label="Paper #9 G1 3x2y inclusive",
    )
    m_g1_2y = compute_metrics(
        net_g1_2y.reindex(td_2y),
        rf_daily=rf_daily,
        turnover=to_g1_2y.reindex(td_2y),
        gross_leverage=_clock_aligned_gross_leverage(w_g1_2y, "close_lag1").reindex(td_2y),  # type: ignore[arg-type]
        label="G1_alt_3x2y_inclusive_0.6bps",
    )
    ew_bm = sp_panel["r_cc"][cur_cols].mean(axis=1)
    m_ew_g1 = compute_metrics(ew_bm.reindex(td_1y_end), rf_daily=rf_daily, gross_leverage=1.0, label="G1_benchmark_SP500_EW_3x1y")

    # As-of-`2025-11-16` surviving-available static S&P 500 roster sensitivity (`Review §3.2 #9`):
    w_unit_asof09 = _build_singha_unicorn_weights(
        sp_panel["adj_close"][asof_v1_cols_09], sp_panel["r_cc"][asof_v1_cols_09], universe_mask=None, min_names_per_side=1
    )
    cc_asof09 = sp_panel["r_cc"][asof_v1_cols_09].fillna(0.0)
    co_asof09 = sp_panel["r_co"][asof_v1_cols_09].fillna(0.0)
    oc_asof09 = sp_panel["r_oc"][asof_v1_cols_09].fillna(0.0)
    w_g1_asof09 = _apply_singha_scaling_and_killswitch(
        w_unit_asof09, cc_asof09, co_asof09, oc_asof09, "close_lag1", 0.6, windows_3x1y_end, enable_killswitch=True,
        invalid_cutoffs=inv_cut_09, context_label="Paper #9 G1 as-of-20251116 roster",
    )
    _assert_no_unpriceable_quarantined_holding(
        w_g1_asof09, inv_cut_09, "Paper #9 G1 as-of-20251116 roster", exec_mode="close_lag1", eval_end="2021-12-31"  # type: ignore[arg-type]
    )
    net_g1_asof09, to_g1_asof09 = simulate_multi_asset(
        w_g1_asof09, cc_asof09, exec_mode="close_lag1", cost_bps=0.6,  # type: ignore[arg-type]
        invalid_cutoffs=inv_cut_09_2021, context_label="Paper #9 G1 as-of-20251116 roster",
    )
    m_g1_asof09 = compute_metrics(
        net_g1_asof09.reindex(td_1y_end),
        rf_daily=rf_daily,
        turnover=to_g1_asof09.reindex(td_1y_end),
        gross_leverage=_clock_aligned_gross_leverage(w_g1_asof09, "close_lag1").reindex(td_1y_end),  # type: ignore[arg-type]
        label="G1_asof_20251116_surviving_roster_3x1y_0.6bps",
    )

    # G2 (`Review §2.2 #9`): Preserve G1-trained pre-kill signals `w_unit_adj` & G1-trained scale `s*` (`scale_exec_mode="close_lag1"`),
    # while deriving each clock's stateful kill schedule on its OWN realized MOO (`next_open`) or MOC (`close_lag2`) equity path!
    w_g2_moo_end, kill_ev_g2_moo = _apply_singha_scaling_and_killswitch(  # type: ignore[misc]
        w_unit_adj,
        cc_cur,
        co_cur,
        oc_cur,
        "next_open",
        0.6,
        windows_3x1y_end,
        enable_killswitch=True,
        scale_exec_mode="close_lag1",
        return_events=True,
        invalid_cutoffs=inv_cut_09,
        context_label="Paper #9 G2 MOO",
    )
    w_g2_moc_end, kill_ev_g2_moc = _apply_singha_scaling_and_killswitch(  # type: ignore[misc]
        w_unit_adj,
        cc_cur,
        co_cur,
        oc_cur,
        "close_lag2",
        0.6,
        windows_3x1y_end,
        enable_killswitch=True,
        scale_exec_mode="close_lag1",
        return_events=True,
        invalid_cutoffs=inv_cut_09,
        context_label="Paper #9 G2 MOC",
    )
    _assert_no_unpriceable_quarantined_holding(
        w_g2_moo_end, inv_cut_09, "Paper #9 G2 MOO", exec_mode="next_open", eval_end="2021-12-31"
    )
    net_g2_moo, to_g2_moo = simulate_multi_asset(
        w_g2_moo_end, cc_cur, r_co=co_cur, r_oc=oc_cur, exec_mode="next_open", cost_bps=0.6,
        invalid_cutoffs=inv_cut_09_2021, context_label="Paper #9 G2 MOO",
    )
    _assert_no_unpriceable_quarantined_holding(
        w_g2_moc_end, inv_cut_09, "Paper #9 G2 MOC", exec_mode="close_lag2", eval_end="2021-12-31"
    )
    net_g2_moc, to_g2_moc = simulate_multi_asset(
        w_g2_moc_end, cc_cur, exec_mode="close_lag2", cost_bps=0.6,
        invalid_cutoffs=inv_cut_09_2021, context_label="Paper #9 G2 MOC",
    )
    m_g2_moo = compute_metrics(
        net_g2_moo.reindex(td_1y_end),
        rf_daily=rf_daily,
        turnover=to_g2_moo.reindex(td_1y_end),
        gross_leverage=_clock_aligned_gross_leverage(w_g2_moo_end, "next_open").reindex(td_1y_end),
        label="G2_moo_3x1y_native_clock_kill",
    )
    m_g2_moc = compute_metrics(
        net_g2_moc.reindex(td_1y_end),
        rf_daily=rf_daily,
        turnover=to_g2_moc.reindex(td_1y_end),
        gross_leverage=_clock_aligned_gross_leverage(w_g2_moc_end, "close_lag2").reindex(td_1y_end),
        label="G2_moc_3x1y_native_clock_kill",
    )

    # G3 Controlled Single-Axis Fixed-Window / Fixed-0.6bps Ablations + Cumulative G3 (ALL preserving non-resetting kill-switch!):
    ac_all = sp_panel["adj_close"]
    rc_all = sp_panel["raw_close"]
    cc_all = sp_panel["r_cc"].fillna(0.0)
    co_all = sp_panel["r_co"].fillna(0.0)
    oc_all = sp_panel["r_oc"].fillna(0.0)
    pit_mask = sp_panel["pit_mask"]

    # (a) `raw_close_only`: replace split-adjusted `1/AdjClose` with `1/RawClose` on current constituents, `close_lag1`, `0.6 bps`
    w_unit_raw_cur = _build_singha_unicorn_weights(rc_cur, sp_panel["r_cc"][cur_cols], universe_mask=None, min_names_per_side=1)
    w_raw_1y = _apply_singha_scaling_and_killswitch(
        w_unit_raw_cur, cc_cur, co_cur, oc_cur, "close_lag1", 0.6, windows_3x1y_end, enable_killswitch=True,
        invalid_cutoffs=inv_cut_09, context_label="Paper #9 G3 raw_close_only ablation",
    )
    _assert_no_unpriceable_quarantined_holding(
        w_raw_1y, inv_cut_09, "Paper #9 G3 raw_close_only ablation", exec_mode="close_lag1", eval_end="2021-12-31"  # type: ignore[arg-type]
    )
    net_raw_only, to_raw_only = simulate_multi_asset(
        w_raw_1y, cc_cur, exec_mode="close_lag1", cost_bps=0.6,  # type: ignore[arg-type]
        invalid_cutoffs=inv_cut_09_2021, context_label="Paper #9 G3 raw_close_only ablation",
    )
    m_ablation_raw_px = compute_metrics(
        net_raw_only.reindex(td_1y_end),
        rf_daily=rf_daily,
        turnover=to_raw_only.reindex(td_1y_end),
        gross_leverage=_clock_aligned_gross_leverage(w_raw_1y, "close_lag1").reindex(td_1y_end),  # type: ignore[arg-type]
        label="G3_ablation_raw_px_only_3x1y_06bps",
    )

    # (b) `pit_membership_only`: keep `1/AdjClose`, `s*` scaling, `close_lag1`, `0.6 bps`, switch ONLY to identity-verified PIT mask!
    w_unit_pit_adj = _build_singha_unicorn_weights(ac_all, sp_panel["r_cc"], universe_mask=pit_mask, min_names_per_side=1)
    w_pit_only_1y = _apply_singha_scaling_and_killswitch(
        w_unit_pit_adj, cc_all, co_all, oc_all, "close_lag1", 0.6, windows_3x1y_end, enable_killswitch=True,
        invalid_cutoffs=inv_cut_09, context_label="Paper #9 G3 pit_membership_only ablation",
    )
    _assert_no_unpriceable_quarantined_holding(
        w_pit_only_1y, inv_cut_09, "Paper #9 G3 pit_membership_only ablation", exec_mode="close_lag1", eval_end="2021-12-31"  # type: ignore[arg-type]
    )
    net_pit_only, to_pit_only = simulate_multi_asset(
        w_pit_only_1y, cc_all, exec_mode="close_lag1", cost_bps=0.6,  # type: ignore[arg-type]
        invalid_cutoffs=inv_cut_09_2021, context_label="Paper #9 G3 pit_membership_only ablation",
    )
    m_ablation_pit_only = compute_metrics(
        net_pit_only.reindex(td_1y_end),
        rf_daily=rf_daily,
        turnover=to_pit_only.reindex(td_1y_end),
        gross_leverage=_clock_aligned_gross_leverage(w_pit_only_1y, "close_lag1").reindex(td_1y_end),  # type: ignore[arg-type]
        label="G3_ablation_pit_membership_only_3x1y_06bps",
    )

    # (c) Composite G3: identity-verified PIT S&P 500 + `1/RawClose` + `1x` unit-gross (`override_scale=1.0`) +
    # PRESERVED §2.2 non-resetting kill-switch triggered directly from reported institutional NAV
    # (`accrue_cash_rf=True, short_borrow_ann=0.005`) + `next_open` + 10 bps cost!
    w_pit_raw_unit = _build_singha_unicorn_weights(rc_all, sp_panel["r_cc"], universe_mask=pit_mask, min_names_per_side=1)
    w_g3_3x1y, kill_ev_g3 = _apply_singha_scaling_and_killswitch(  # type: ignore[misc]
        w_pit_raw_unit,
        cc_all,
        co_all,
        oc_all,
        "next_open",
        10.0,
        windows_3x1y_end,
        enable_killswitch=True,
        override_scale=1.0,
        rf_daily=rf_daily,
        accrue_cash_rf=True,
        short_borrow_ann=0.005,
        return_events=True,
        invalid_cutoffs=inv_cut_09,
        context_label="Paper #9 G3 composite 3x1y PIT book",
    )
    _assert_no_unpriceable_quarantined_holding(
        w_g3_3x1y, inv_cut_09, "Paper #9 G3 composite 3x1y PIT book", exec_mode="next_open", eval_end="2021-12-31"
    )
    net_g3_3x1y, to_g3_3x1y = simulate_multi_asset(
        w_g3_3x1y,
        cc_all,
        r_co=co_all,
        r_oc=oc_all,
        exec_mode="next_open",
        cost_bps=10.0,
        rf_daily=rf_daily,
        accrue_cash_rf=True,
        short_borrow_ann=0.005,
        invalid_cutoffs=inv_cut_09_2021,
        context_label="Paper #9 G3 composite 3x1y PIT book",
    )
    m_g3 = compute_metrics(
        net_g3_3x1y.reindex(td_1y_end),
        rf_daily=rf_daily,
        turnover=to_g3_3x1y.reindex(td_1y_end),
        gross_leverage=_clock_aligned_gross_leverage(w_g3_3x1y, "next_open").reindex(td_1y_end),
        label="G3_same_3x1y_PIT_raw_px_1x_with_killswitch_10bps",
    )

    # Annual walk-forward windows with non-resetting kill-switch per OOS block (triggered from reported institutional NAV!)
    annual_oos_windows = [
        (f"{yr - 5}-01-01", f"{yr - 1}-12-31", f"{yr}-01-01", f"{yr}-12-31")
        for yr in range(2011, 2027)
    ]
    w_g3_annual_ks, kill_ev_annual_10 = _apply_singha_scaling_and_killswitch(  # type: ignore[misc]
        w_pit_raw_unit,
        cc_all,
        co_all,
        oc_all,
        "next_open",
        10.0,
        annual_oos_windows,
        enable_killswitch=True,
        override_scale=1.0,
        rf_daily=rf_daily,
        accrue_cash_rf=True,
        short_borrow_ann=0.005,
        return_events=True,
        invalid_cutoffs=inv_cut_09,
        context_label="Paper #9 G3/G4 annual PIT 10bps book",
    )
    inv_cut_09_2026 = _scope_invalid_cutoffs_to_end(inv_cut_09, "2026-11-27")
    _assert_no_unpriceable_quarantined_holding(
        w_g3_annual_ks, inv_cut_09, "Paper #9 G3/G4 annual PIT 10bps book", exec_mode="next_open", eval_start="2011-01-03", eval_end="2026-11-27"
    )
    net_g3_all, to_g3_all = simulate_multi_asset(
        w_g3_annual_ks,
        cc_all,
        r_co=co_all,
        r_oc=oc_all,
        exec_mode="next_open",
        cost_bps=10.0,
        rf_daily=rf_daily,
        accrue_cash_rf=True,
        short_borrow_ann=0.005,
        invalid_cutoffs=inv_cut_09_2026,
        context_label="Paper #9 G3/G4 annual PIT 10bps book",
    )
    gl_g3_annual = _clock_aligned_gross_leverage(w_g3_annual_ks, "next_open")
    m_g3_contig = compute_metrics(
        net_g3_all.loc["2011-01-03":"2024-12-31"],
        rf_daily=rf_daily,
        turnover=to_g3_all.loc["2011-01-03":"2024-12-31"],
        gross_leverage=gl_g3_annual.loc["2011-01-03":"2024-12-31"],
        label="G3_extension_contiguous_2011_2024_with_killswitch",
    )

    # G4: Carry cumulative G3 (`w_g3_annual_ks`, `next_open`) into BOTH `G4a` post-cutoff (`2025-01-02..2026-11-27`)
    # and `G4b` retrospective strict post-v1 (`2025-11-17..2026-11-27`, after v1 submission `2025-11-16`)!
    w_g4_25_ks, kill_ev_annual_25 = _apply_singha_scaling_and_killswitch(  # type: ignore[misc]
        w_pit_raw_unit,
        cc_all,
        co_all,
        oc_all,
        "next_open",
        25.0,
        annual_oos_windows,
        enable_killswitch=True,
        override_scale=1.0,
        rf_daily=rf_daily,
        accrue_cash_rf=True,
        short_borrow_ann=0.005,
        return_events=True,
        invalid_cutoffs=inv_cut_09,
        context_label="Paper #9 G4 annual PIT 25bps book",
    )
    _assert_no_unpriceable_quarantined_holding(
        w_g4_25_ks, inv_cut_09, "Paper #9 G4 annual PIT 25bps book", exec_mode="next_open", eval_start="2011-01-03", eval_end="2026-11-27"
    )
    net_g4_25_all, to_g4_25_all = simulate_multi_asset(
        w_g4_25_ks,
        cc_all,
        r_co=co_all,
        r_oc=oc_all,
        exec_mode="next_open",
        cost_bps=25.0,
        rf_daily=rf_daily,
        accrue_cash_rf=True,
        short_borrow_ann=0.005,
        invalid_cutoffs=inv_cut_09_2026,
        context_label="Paper #9 G4 annual PIT 25bps book",
    )
    gl_g4_25 = _clock_aligned_gross_leverage(w_g4_25_ks, "next_open")
    post_cutoff_slice = slice("2025-01-02", "2026-11-27")
    strict_post_v1_slice = slice("2025-11-17", "2026-11-27")

    m_g4_10 = compute_metrics(
        net_g3_all.loc[post_cutoff_slice],
        rf_daily=rf_daily,
        turnover=to_g3_all.loc[post_cutoff_slice],
        gross_leverage=gl_g3_annual.loc[post_cutoff_slice],
        label="G4a_post_cutoff_10bps",
    )
    m_g4_25 = compute_metrics(
        net_g4_25_all.loc[post_cutoff_slice],
        rf_daily=rf_daily,
        turnover=to_g4_25_all.loc[post_cutoff_slice],
        gross_leverage=gl_g4_25.loc[post_cutoff_slice],
        label="G4a_post_cutoff_25bps",
    )
    m_g4_ew = compute_metrics(ew_bm.loc[post_cutoff_slice], rf_daily=rf_daily, gross_leverage=1.0, label="G4a_benchmark_SP500_EW")

    m_g4_pub10 = compute_metrics(
        net_g3_all.loc[strict_post_v1_slice],
        rf_daily=rf_daily,
        turnover=to_g3_all.loc[strict_post_v1_slice],
        gross_leverage=gl_g3_annual.loc[strict_post_v1_slice],
        label="G4b_retrospective_post_v1_10bps",
    )
    m_g4_pub25 = compute_metrics(
        net_g4_25_all.loc[strict_post_v1_slice],
        rf_daily=rf_daily,
        turnover=to_g4_25_all.loc[strict_post_v1_slice],
        gross_leverage=gl_g4_25.loc[strict_post_v1_slice],
        label="G4b_retrospective_post_v1_25bps",
    )
    m_g4_pub_ew = compute_metrics(ew_bm.loc[strict_post_v1_slice], rf_daily=rf_daily, gross_leverage=1.0, label="G4b_strict_post_v1_EW")

    return {
        "paper_id": "arXiv:2511.12490v1",
        "arxiv_version_date": "2025-11-16 (v1)",
        "g1_fidelity": (
            "clean_room_retrospective_latest_constituent_proxy_cause_unresolved "
            "(no public code & exact Nov-2025 author constituent snapshot unavailable: G1 uses retrospective Nov-2026 "
            f"latest-constituent proxy [{len(post_v1_added_09)} post-2025-11-16 additions; reconstructed as-of-2025-11-16 "
            "surviving-available roster evaluated separately]; literal §2.2 Eq. 4 no-minimum-breadth normalization across all "
            "valid nonzero EDGE names [>=4 per-side breadth floor archived separately] & min_periods=63 literal drift regime "
            "across all 3 window interpretations; Table-10 3x-target kill-vol implemented via audit-assumed trailing-21d sample "
            "std * sqrt(252) > 0.36 [source vol window unspecified; qualitative correlation-break trigger unresolved]; "
            "G1 kill metadata identifies idealized same-close daily-bar assumption vs actionable post-close G2/G3/G4 schedules; "
            "institutional-NAV G3/G4 trigger basis)"
        ),
        "lane": "C",
        "title": "Discovery of a 13-Sharpe OOS Factor: Drift Regimes Unlock Hidden Cross-Sectional Predictability",
        "authors_year": "Singha (2025)",
        "universe": "S&P 500 US Equities (retrospective Nov-2026 latest-constituent proxy in G1 vs surviving-available PIT in G3; zero accounting inputs)",
        "claimed_headline": "13.19 OOS Sharpe (Table 1 gains compound to 15.263x vs Table 3's printed 110.376x; cause unresolved)",
        "G1": m_g1.to_dict(),
        "G1_audit_min4_per_side_breadth_floor_sensitivity": m_g1_min4.to_dict(),
        "G1_asof_20251116_surviving_roster_sensitivity": m_g1_asof09.to_dict(),
        "G1_roster_qualification": {
            "exact_author_nov2025_roster": "unavailable",
            "primary_g1_roster": "retrospective_nov2026_latest_constituents_proxy",
            "post_20251116_additions_in_latest_roster": post_v1_added_09,
            "asof_20251116_surviving_roster_count": len(asof_v1_cols_09),
            "side_breadth_rule": "literal_sec22_all_valid_nonzero_edge_names_min1_per_side_primary_min4_archived_separately",
            "kill_vol_estimator_assumption": "audit_assumed_trailing_21d_sample_std_times_sqrt252_gt_0p36_for_unspecified_table10_3x_vol_horizon",
        },
        "G1_alt_3x1y_halfopen_2010_2015_2020": m_g1_ho.to_dict(),
        "G1_alt_3x2y_inclusive_windows": m_g1_2y.to_dict(),
        "G1_benchmark": m_ew_g1.to_dict(),
        "G2": {
            "moo": m_g2_moo.to_dict(),
            "moc": m_g2_moc.to_dict(),
            "kill_schedule_note": "G2 preserves G1-trained pre-kill signals and scale s* while evaluating stateful kill triggers on each clock's own realized equity path",
            "moo_kill_events": kill_ev_g2_moo,
            "moc_kill_events": kill_ev_g2_moc,
        },
        "G3": m_g3.to_dict(),
        "G3_ablations": {
            "raw_unadjusted_px_only_same_3x1y_06bps": m_ablation_raw_px.to_dict(),
            "pit_membership_only_same_3x1y_06bps": m_ablation_pit_only.to_dict(),
            "contiguous_2011_2024_extension_with_killswitch": m_g3_contig.to_dict(),
            "kill_trigger_accounting_basis": (
                "G1/G2 & 0.6bps ablations trigger on source-style zero-carry strategy returns; "
                "G3/G4 institutional books trigger directly from reported institutional NAV (including T-bill cash accrual & 50bps short borrow)"
            ),
            "kill_vol_estimator_assumption": (
                "Source Table 10 prints 'vol > 3x target' without defining the rolling window; audit assumes trailing-21d sample std * sqrt(252) > 0.36"
            ),
            "kill_events_by_arm": {
                "g1_close_lag1_3x1y": kill_ev_g1,
                "g2_moo_3x1y": kill_ev_g2_moo,
                "g2_moc_3x1y": kill_ev_g2_moc,
                "g3_institutional_nav_3x1y": kill_ev_g3,
                "g3_annual_walk_forward_10bps": kill_ev_annual_10,
                "g4_annual_walk_forward_25bps": kill_ev_annual_25,
            },
            "sp500_identity_quarantine_summary": sp_panel.get("identity_quarantine_summary", {}),
            "unresolved_source_detail": (
                "qualitative_correlation_break_kill_trigger_and_exact_table10_vol_horizon_not_mathematically_specified_in_source"
            ),
        },
        "G4": {
            "evaluation_nature": "retrospective_evaluation_of_post_cutoff_and_post_v1_windows",
            "window": "2025-01-02..2026-11-27",
            "strict_post_pub_window": "2025-11-17..2026-11-27",
            "oos_10bps": m_g4_10.to_dict(),
            "oos_25bps": m_g4_25.to_dict(),
            "benchmark": m_g4_ew.to_dict(),
            "strict_post_pub_10bps": m_g4_pub10.to_dict(),
            "strict_post_pub_25bps": m_g4_pub25.to_dict(),
            "strict_post_pub_benchmark": m_g4_pub_ew.to_dict(),
        },
    }


# =============================================================================
# Paper #10: Halperin (arXiv:2607.27461v1, submitted 2026-07-29)
# =============================================================================

def _decile_bucket(vals: np.ndarray, ascending: bool = True) -> np.ndarray:
    out = np.zeros(len(vals), dtype=int)
    valid = np.isfinite(vals)
    n_v = int(valid.sum())
    if n_v < 10:
        return out
    v = vals[valid]
    order = np.argsort(v) if ascending else np.argsort(-v)
    ranks = np.empty(n_v, dtype=float)
    ranks[order] = np.arange(1, n_v + 1, dtype=float)
    dec = np.clip(np.ceil(10.0 * ranks / float(n_v)).astype(int), 1, 10)
    out[valid] = dec
    return out


def _conditional_mi_horizon_lead_lag(
    sub_252: np.ndarray,
    h: int = 21,
    n_bins: int = 10,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Source §3.3 & Appendix C.1 Eq. (22) `TE(x -> mkt; h=21) - TE(mkt -> x; h=21)` using **deciles (`n_bins=10`)**
    and shuffled-surrogate null subtraction!

    For horizon `h = 21` (Appendix C.1 lines 2041-2053):
    - `F_t`: forward `h`-day equal-weight market return bucketed into **deciles** (`n_bins = 10`),
    - `m_t`: trailing `h`-day equal-weight market return bucketed into **deciles** (`n_bins = 10`),
    - `x_{i,t}`: trailing `h`-day stock `i` return bucketed into **deciles** (`n_bins = 10`),
    - `F_{i,t}`: forward `h`-day stock `i` return bucketed into **deciles** (`n_bins = 10`).
    Computes `I(F_mkt; x_i | m) - I(F_i; m | x_i)`, subtracting a shuffled-surrogate null to correct
    finite-sample plug-in bias!
    """
    if rng is None:
        rng = np.random.default_rng(202607)
    T, N = sub_252.shape
    if T <= 2 * h + 10:
        return np.zeros(N, dtype=float)

    log_r = np.log1p(np.clip(sub_252, -0.95, 3.0))
    csum = np.vstack([np.zeros((1, N)), np.cumsum(log_r, axis=0)])
    # Trailing h-day return at t in [h, T - h): csum[t] - csum[t - h]
    # Forward h-day return at t in [h, T - h): csum[t + h] - csum[t]
    idx_t = np.arange(h, T - h)
    L = len(idx_t)
    x_tr = csum[idx_t] - csum[idx_t - h]       # (L, N)
    x_fw = csum[idx_t + h] - csum[idx_t]       # (L, N)
    m_tr = x_tr.mean(axis=1)                   # (L,)
    m_fw = x_fw.mean(axis=1)                   # (L,)

    def _quantize_1d(arr: np.ndarray) -> np.ndarray:
        qs = np.quantile(arr, np.linspace(0.0, 1.0, n_bins + 1)[1:-1])
        return np.clip(np.searchsorted(qs, arr), 0, n_bins - 1)

    M_tr_b = _quantize_1d(m_tr)
    M_fw_b = _quantize_1d(m_fw)
    X_tr_b = np.column_stack([_quantize_1d(x_tr[:, i]) for i in range(N)])
    X_fw_b = np.column_stack([_quantize_1d(x_fw[:, i]) for i in range(N)])

    Lf = float(L)
    c_mm = np.bincount(M_fw_b * n_bins + M_tr_b, minlength=n_bins * n_bins).astype(float) / Lf
    c_m = np.bincount(M_tr_b, minlength=n_bins).astype(float) / Lf

    def _cmi_vec(A_fw: np.ndarray, Cond: np.ndarray, Src: np.ndarray, p_ac_pre: np.ndarray | None, p_c_pre: np.ndarray | None) -> float:
        idx3 = A_fw * (n_bins * n_bins) + Cond * n_bins + Src
        p_acs = np.bincount(idx3, minlength=n_bins**3).astype(float) / Lf
        p_cs = np.bincount(Cond * n_bins + Src, minlength=n_bins * n_bins).astype(float) / Lf
        p_ac = p_ac_pre if p_ac_pre is not None else (np.bincount(A_fw * n_bins + Cond, minlength=n_bins * n_bins).astype(float) / Lf)
        p_c = p_c_pre if p_c_pre is not None else (np.bincount(Cond, minlength=n_bins).astype(float) / Lf)
        val = 0.0
        for nz in np.nonzero(p_acs)[0]:
            af = nz // (n_bins * n_bins)
            rem = nz % (n_bins * n_bins)
            cd = rem // n_bins
            p_cond = p_acs[nz] / max(p_cs[rem], 1e-12)
            p_base = p_ac[af * n_bins + cd] / max(p_c[cd], 1e-12)
            if p_cond > 0.0 and p_base > 0.0:
                val += p_acs[nz] * math.log(p_cond / p_base)
        return val

    perm = rng.permutation(L)
    out = np.zeros(N, dtype=float)
    for i in range(N):
        xi_tr = X_tr_b[:, i]
        xi_fw = X_fw_b[:, i]
        te_x2m = _cmi_vec(M_fw_b, M_tr_b, xi_tr, c_mm, c_m)
        null_x2m = _cmi_vec(M_fw_b, M_tr_b, xi_tr[perm], c_mm, c_m)
        te_m2x = _cmi_vec(xi_fw, xi_tr, M_tr_b, None, None)
        null_m2x = _cmi_vec(xi_fw, xi_tr, M_tr_b[perm], None, None)
        out[i] = max(te_x2m - null_x2m, 0.0) - max(te_m2x - null_m2x, 0.0)
    return out


def _fit_lando_skodeberg_generator(
    c_start_list: list[np.ndarray],
    c_end_list: list[np.ndarray],
    phi_list: list[np.ndarray],
    ridge_eps: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Lando-Skødeberg (2002) penalized log-linear intensity parameters `(base_rates[10,10], gamma[10,10,P])`."""
    c_a = np.concatenate(c_start_list)
    c_b = np.concatenate(c_end_list)
    X_all = np.vstack(phi_list)
    P_dim = X_all.shape[1]

    base_rates = np.full((10, 10), 0.01, dtype=float)
    gammas = np.zeros((10, 10, P_dim), dtype=float)

    for a in range(10):
        mask_a = (c_a == (a + 1)) & (c_b >= 1)
        n_a = int(mask_a.sum())
        if n_a < 25:
            continue
        Xa = X_all[mask_a]
        ba = c_b[mask_a] - 1

        for b in range(10):
            if b == a:
                continue
            y_ab = (ba == b).astype(float)
            n_ab = float(y_ab.sum())
            base_rates[a, b] = max(n_ab, 0.5) / float(n_a)
            if n_ab < 3.0:
                continue

            sum_x_trans = Xa[ba == b].sum(axis=0)

            def obj_and_grad(g: np.ndarray) -> tuple[float, np.ndarray]:
                eta = np.clip(Xa @ g, -8.0, 8.0)
                w = np.exp(eta)
                sw = max(float(w.sum()), 1e-12)
                nll = n_ab * math.log(sw) - float(g @ sum_x_trans) + ridge_eps * float(g @ g)
                grad = n_ab * ((Xa.T @ w) / sw) - sum_x_trans + 2.0 * ridge_eps * g
                return nll, grad

            res = minimize(obj_and_grad, x0=np.zeros(P_dim), jac=True, method="L-BFGS-B")
            if res.success and res.x is not None:
                gammas[a, b] = np.clip(res.x, -4.0, 4.0)
                mean_exp = float(np.mean(np.exp(np.clip(Xa @ gammas[a, b], -8.0, 8.0))))
                base_rates[a, b] = (n_ab / float(n_a)) / max(mean_exp, 1e-6)

    return base_rates, gammas


def _predict_top2_prob_from_generator(
    decile_0idx: int,
    phi_vec: np.ndarray,
    base_rates: np.ndarray,
    gammas: np.ndarray,
) -> float:
    eta = np.clip(np.einsum("abp,p->ab", gammas, phi_vec), -6.0, 6.0)
    Q = base_rates * np.exp(eta)
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(axis=1))
    P_mat = expm(Q)
    return float(np.clip(P_mat[decile_0idx, 0] + P_mat[decile_0idx, 1], 0.001, 0.999))


def _apply_hysteresis_top_k(
    scores: np.ndarray,
    valid_mask: np.ndarray,
    prev_held: set[int],
    k_target: int,
    tol: float = 0.08,
    higher_is_better: bool = True,
) -> set[int]:
    s = scores.copy()
    if not higher_is_better:
        s = -s
    s = np.where(valid_mask & np.isfinite(s), s, -1e9)
    valid_indices = np.where(valid_mask & np.isfinite(scores))[0]
    if len(valid_indices) <= k_target:
        return set(int(i) for i in valid_indices)

    kept = [i for i in prev_held if (i in valid_indices)]
    kept.sort(key=lambda idx: s[idx])
    challengers = [int(i) for i in np.argsort(-s) if (i not in kept and i in valid_indices)]

    while len(kept) < k_target and challengers:
        kept.append(challengers.pop(0))
    kept.sort(key=lambda idx: s[idx])

    while kept and challengers:
        weakest = kept[0]
        strongest_chal = challengers[0]
        if s[strongest_chal] > s[weakest] + tol:
            kept.pop(0)
            challengers.pop(0)
            kept.append(strongest_chal)
            kept.sort(key=lambda idx: s[idx])
        else:
            break

    return set(kept[:k_target])


def _build_halperin_omd_weights(
    r_cc: pd.DataFrame,
    adj_close: pd.DataFrame,
    volume: pd.DataFrame,
    universe_mask: pd.DataFrame | None = None,
    gross_cap_1x: bool = False,
    refit_every_months: int = 1,
) -> tuple[pd.DataFrame, pd.Series]:
    """OMD-inspired public proxy aligned with Halperin §3.4 & Section 5:
    - Return chain `cR` conditioned on **`vol_63` alone** (`P_R = 1`, §3.4 lines 882-887!).
    - Volatility chain `cV` conditioned on the **9 final predictors** (`size_proxy, beta_252, amihud_21,
      vol_63, vol_126, vol_252, mkt_loading, dist_centrality, surrogate_corrected_TE_h21`, §3.4 lines 845-848,
      omitting `mom_12_1`!).
    - Walk-forward refit cadence `refit_every_months = 1` (Section 5 line 1586) vs `12` (annual comparison).
    """
    idx = r_cc.index
    N = r_cc.shape[1]
    months = pd.Series(idx.to_period("M"), index=idx)
    is_me_bool = (months != months.shift(-1)).to_numpy()
    me_locs = np.where(is_me_bool)[0]
    me_locs = me_locs[me_locs >= 260]

    cc_np = r_cc.to_numpy(dtype=float)
    px_np = adj_close.to_numpy(dtype=float)
    dvol_np = (adj_close * volume).to_numpy(dtype=float)
    umask_np = universe_mask.to_numpy(dtype=bool) if universe_mask is not None else np.ones_like(cc_np, dtype=bool)

    n_me = len(me_locs)
    P_R = 1  # `vol_63` alone for return chain!
    P_V = 9  # (size_proxy, beta_252, amihud_21, vol_63, vol_126, vol_252, mkt_loading, dist_centrality, te_h21)
    cR_hist = np.zeros((n_me, N), dtype=int)
    cV_hist = np.zeros((n_me, N), dtype=int)
    phiR_hist = np.zeros((n_me, N, P_R), dtype=float)
    phiV_hist = np.zeros((n_me, N, P_V), dtype=float)
    res_dist_hist = np.zeros((n_me, N), dtype=float)
    mkt_3m_ret = np.zeros(n_me, dtype=float)
    rng = np.random.default_rng(202607)

    for m_i, t in enumerate(me_locs):
        u_now = umask_np[t]
        win_252 = cc_np[t - 251 : t + 1]
        win_126 = cc_np[t - 125 : t + 1]
        win_63 = cc_np[t - 62 : t + 1]
        win_21 = cc_np[t - 20 : t + 1]

        ok_252 = u_now & (np.isnan(win_252).sum(axis=0) <= 5) & np.isfinite(px_np[t])
        if ok_252.sum() < 40:
            continue

        r_bar_126 = np.full(N, np.nan)
        v_bar_21 = np.full(N, np.nan)
        v_63 = np.full(N, np.nan)
        v_126 = np.full(N, np.nan)
        v_252 = np.full(N, np.nan)
        size_p = np.full(N, np.nan)
        amihud = np.full(N, np.nan)

        sub_252 = np.nan_to_num(win_252[:, ok_252], nan=0.0)
        r_bar_126[ok_252] = np.nanmean(win_126[:, ok_252], axis=0)
        v_bar_21[ok_252] = np.nanstd(win_21[:, ok_252], axis=0, ddof=1)
        v_63[ok_252] = np.nanstd(win_63[:, ok_252], axis=0, ddof=1)
        v_126[ok_252] = np.nanstd(win_126[:, ok_252], axis=0, ddof=1)
        v_252[ok_252] = np.std(sub_252, axis=0, ddof=1)

        dv_21_ok = np.nanmean(dvol_np[t - 20 : t + 1, ok_252], axis=0)
        dv_252_ok = np.nanmean(dvol_np[t - 251 : t + 1, ok_252], axis=0)
        size_p[ok_252] = np.log(np.maximum(dv_252_ok, 1.0))  # dollar-volume liquidity/size proxy (shares_out unavailable)
        amihud[ok_252] = np.where(
            dv_21_ok > 0, np.nanmean(np.abs(win_21[:, ok_252]), axis=0) / np.maximum(dv_21_ok, 1.0), np.nan
        )

        cR_hist[m_i] = _decile_bucket(r_bar_126, ascending=False)
        cV_hist[m_i] = _decile_bucket(v_bar_21, ascending=True)

        sd = np.where(sub_252.std(axis=0, ddof=1) <= 1e-12, 1.0, sub_252.std(axis=0, ddof=1))
        Z = (sub_252 - sub_252.mean(axis=0)) / sd
        C = np.clip((Z.T @ Z) / float(len(win_252) - 1), -1.0, 1.0)
        M_mat = np.arccos(C)
        np.fill_diagonal(M_mat, 0.0)

        _, eigvecs = np.linalg.eigh(C)
        v1_abs = np.abs(eigvecs[:, -1])
        centrality = M_mat.mean(axis=1)

        mkt_d = sub_252.mean(axis=1)
        mkt_c = mkt_d - mkt_d.mean()
        denom_m = max(float(np.dot(mkt_c, mkt_c)), 1e-12)
        betas_ok = (sub_252.T @ mkt_c) / denom_m

        te_ok = _conditional_mi_horizon_lead_lag(sub_252, h=21, n_bins=10, rng=rng)

        res = sub_252 - np.outer(mkt_c, betas_ok)
        rsd = np.where(res.std(axis=0, ddof=1) <= 1e-12, 1.0, res.std(axis=0, ddof=1))
        Zr = (res - res.mean(axis=0)) / rsd
        Cr = np.clip((Zr.T @ Zr) / float(len(win_252) - 1), -1.0, 1.0)
        Mr = np.arccos(Cr)
        np.fill_diagonal(Mr, 0.0)

        full_beta = np.full(N, np.nan)
        full_v1 = np.full(N, np.nan)
        full_cent = np.full(N, np.nan)
        full_te = np.full(N, np.nan)
        full_rcent = np.full(N, np.nan)
        full_beta[ok_252] = betas_ok
        full_v1[ok_252] = v1_abs
        full_cent[ok_252] = centrality
        full_te[ok_252] = te_ok
        full_rcent[ok_252] = Mr.mean(axis=1)
        res_dist_hist[m_i] = full_rcent

        # Return chain: `vol_63` alone!
        phiR_hist[m_i, :, 0] = (_decile_bucket(v_63, ascending=True) - 5.5) / 10.0

        # Volatility chain: 9 final predictors (`size_p, beta_252, amihud, v_63, v_126, v_252, full_v1, full_cent, full_te`)!
        raw_covs_V = [size_p, full_beta, amihud, v_63, v_126, v_252, full_v1, full_cent, full_te]
        asc_flags_V = [False, True, True, True, True, True, False, False, False]
        for c_k, (arr_c, asc) in enumerate(zip(raw_covs_V, asc_flags_V)):
            phiV_hist[m_i, :, c_k] = (_decile_bucket(arr_c, ascending=asc) - 5.5) / 10.0

        mkt_63 = np.nanmean(win_63[:, ok_252], axis=1)
        mkt_3m_ret[m_i] = float(np.prod(1.0 + mkt_63) - 1.0)

    w_targets = np.zeros((len(idx), N), dtype=float)
    reb_mask = pd.Series(False, index=idx, dtype=bool)
    held_lo: set[int] = set()
    held_ls_long: set[int] = set()
    held_ls_short: set[int] = set()

    base_R = np.full((10, 10), 0.02)
    gam_R = np.zeros((10, 10, P_R))
    base_V = np.full((10, 10), 0.02)
    gam_V = np.zeros((10, 10, P_V))

    for m_i in range(24, n_me):
        if m_i == 24 or ((m_i - 24) % max(1, refit_every_months) == 0):
            cs_R, ce_R, ph_R = [], [], []
            cs_V, ce_V, ph_V = [], [], []
            for s_idx in range(m_i):
                okr = (cR_hist[s_idx] >= 1) & (cR_hist[s_idx + 1] >= 1)
                if okr.any():
                    cs_R.append(cR_hist[s_idx, okr])
                    ce_R.append(cR_hist[s_idx + 1, okr])
                    ph_R.append(phiR_hist[s_idx, okr])
                okv = (cV_hist[s_idx] >= 1) & (cV_hist[s_idx + 1] >= 1)
                if okv.any():
                    cs_V.append(cV_hist[s_idx, okv])
                    ce_V.append(cV_hist[s_idx + 1, okv])
                    ph_V.append(phiV_hist[s_idx, okv])
            if cs_R:
                base_R, gam_R = _fit_lando_skodeberg_generator(cs_R, ce_R, ph_R)
            if cs_V:
                base_V, gam_V = _fit_lando_skodeberg_generator(cs_V, ce_V, ph_V)

        valid_now = (cR_hist[m_i] >= 1) & (cV_hist[m_i] >= 1)
        if valid_now.sum() < 40:
            continue

        pi_R = np.full(N, np.nan)
        pi_V = np.full(N, np.nan)
        for i_stk in np.where(valid_now)[0]:
            pi_R[i_stk] = _predict_top2_prob_from_generator(
                cR_hist[m_i, i_stk] - 1, phiR_hist[m_i, i_stk], base_R, gam_R
            )
            pi_V[i_stk] = _predict_top2_prob_from_generator(
                cV_hist[m_i, i_stk] - 1, phiV_hist[m_i, i_stk], base_V, gam_V
            )

        rising = mkt_3m_ret[m_i] > 0.0
        lam = 0.0 if rising else 0.75
        theta = 1.0 if rising else 0.40

        base_lo = (1.0 - lam) * pi_R + lam * pi_V
        rd = res_dist_hist[m_i]
        rd_valid = rd[valid_now & np.isfinite(rd)]
        if len(rd_valid) > 10 and np.std(rd_valid) > 1e-8:
            lo_sd = max(float(np.nanstd(base_lo[valid_now])), 1e-4)
            score_lo = base_lo + 0.5 * (((rd - float(np.mean(rd_valid))) / float(np.std(rd_valid))) * lo_sd)
        else:
            score_lo = base_lo

        held_lo = _apply_hysteresis_top_k(score_lo, valid_now, held_lo, k_target=30, tol=0.08, higher_is_better=True)
        held_ls_long = _apply_hysteresis_top_k(pi_R, valid_now, held_ls_long, k_target=15, tol=0.08, higher_is_better=True)
        short_elig = valid_now.copy()
        for idx_l in held_ls_long:
            short_elig[idx_l] = False
        held_ls_short = _apply_hysteresis_top_k(pi_R, short_elig, held_ls_short, k_target=15, tol=0.08, higher_is_better=False)

        w_lo = np.zeros(N)
        for j in held_lo:
            w_lo[j] = 1.0 / max(len(held_lo), 1)
        w_ls = np.zeros(N)
        if held_ls_long and held_ls_short:
            for j in held_ls_long:
                w_ls[j] += 1.0 / len(held_ls_long)
            for j in held_ls_short:
                w_ls[j] -= 1.0 / len(held_ls_short)

        w_comb = theta * w_lo + (1.0 - theta) * w_ls
        if gross_cap_1x:
            g_sum = float(np.sum(np.abs(w_comb)))
            if g_sum > 1.0:
                w_comb = w_comb / g_sum

        t_start = me_locs[m_i]
        t_end = me_locs[m_i + 1] if (m_i + 1 < n_me) else len(idx)
        w_targets[t_start:t_end] = w_comb
        reb_mask.iloc[t_start] = True

    return pd.DataFrame(w_targets, index=idx, columns=r_cc.columns), reb_mask


def run_paper10_halperin_omd_audit(raw_dir: Path, sp_panel: dict[str, object] | None = None) -> dict:
    """OMD-inspired public-proxy audit of Halperin (arXiv:2607.27461v1, submitted 2026-07-29) across G1-G4."""
    if sp_panel is None:
        sp_panel = _load_sp500_panel(raw_dir / "sp500")

    # Note (`Review §3.2 #10`): Private `ighalp/omd_portfolio` & exact July-2026 author constituent list are unavailable;
    # `cur_cols` is a retrospective Nov-2026 latest-constituent proxy (admitting 5 post-`2026-07-29` additions into
    # `full_hist_cols`: `FERG, ILMN, OKTA, P, TWLO`). We qualify G1 explicitly as a retrospective latest-constituent proxy
    # (and qualify "clean" as a Yahoo price-source/window label rather than an exact source-roster claim), and ALSO
    # evaluate the reconstructed as-of-`2026-07-29` surviving-available S&P 500 roster!
    cur_cols = list(sp_panel["current_syms"])
    cur_added_map10: dict[str, str] = dict(sp_panel.get("current_date_added", {}))  # type: ignore[arg-type]
    cc_18 = sp_panel["r_cc"].loc["2017-01-01":, cur_cols]
    full_hist_cols = [c for c in cur_cols if cc_18.loc["2018-01-02":"2026-07-31", c].isna().sum() <= 5]
    post_v1_added_10 = sorted(
        c for c in full_hist_cols if c in cur_added_map10 and pd.Timestamp(cur_added_map10[c]) > pd.Timestamp("2026-07-29")
    )
    pit_panel_10: pd.DataFrame = sp_panel["pit_mask"]  # type: ignore[assignment]
    asof_v1_dt_10 = pit_panel_10.index[pit_panel_10.index <= pd.Timestamp("2026-07-29")][-1]
    asof_v1_raw_cols_10 = [c for c in pit_panel_10.columns if bool(pit_panel_10.loc[asof_v1_dt_10, c])]
    asof_v1_hist_cols_10 = [
        c for c in asof_v1_raw_cols_10
        if sp_panel["r_cc"].loc["2018-01-02":"2026-07-31", c].isna().sum() <= 5
    ]

    cc_yf = sp_panel["r_cc"].loc["2016-01-01":, full_hist_cols].fillna(0.0)
    co_yf = sp_panel["r_co"].loc["2016-01-01":, full_hist_cols].fillna(0.0)
    oc_yf = sp_panel["r_oc"].loc["2016-01-01":, full_hist_cols].fillna(0.0)
    ac_yf = sp_panel["adj_close"].loc["2016-01-01":, full_hist_cols]
    vol_yf = sp_panel["volume"].loc["2016-01-01":, full_hist_cols]

    spy_ohlc = build_adjusted_ohlc_returns(pd.read_csv(raw_dir / "SPY.csv"))
    irx_df = pd.read_csv(raw_dir / "IRX.csv", parse_dates=["date"]).set_index("date")
    rf_daily = (irx_df["close"].sort_index().astype(float) / 100.0) / 252.0

    in_slice = slice("2022-01-03", "2026-07-29")
    cross_source_22_24_slice = slice("2022-01-03", "2024-12-31")  # Table 10 cross-source check (`0.98` diversified vs `0.61` market)
    oos2_slice = slice("2025-01-02", "2026-07-29")                # Table 10 clean OOS2 (`1.44` diversified vs `1.14` market / `1.05` SPY)
    strict_post_v1_slice = slice("2026-07-30", "2026-11-27")

    inv_cut_10: dict[str, str] = dict(sp_panel.get("causal_invalid_cutoffs", {}))  # type: ignore[arg-type]
    inv_cut_10_jul29 = _scope_invalid_cutoffs_to_end(inv_cut_10, "2026-07-29")
    inv_cut_10_nov27 = _scope_invalid_cutoffs_to_end(inv_cut_10, "2026-11-27")

    # G1a: Diversified combined book (Section 4 residual-distance diversified long sleeve + Section 5 monthly walk-forward refit)
    w_g1, reb_g1 = _build_halperin_omd_weights(
        sp_panel["r_cc"].loc["2016-01-01":, full_hist_cols],
        ac_yf,
        vol_yf,
        universe_mask=None,
        gross_cap_1x=False,
        refit_every_months=1,
    )
    _assert_no_unpriceable_quarantined_holding(
        w_g1, inv_cut_10, "Paper #10 G1 monthly book", exec_mode="close_lag1", eval_start="2022-01-03", eval_end="2026-07-29", rebalance_mask=reb_g1
    )
    net_g1, to_g1 = simulate_multi_asset(
        w_g1.loc[:"2026-07-29"],
        cc_yf.loc[:"2026-07-29"],
        exec_mode="close_lag1",
        cost_bps=5.0,
        rebalance_mask=reb_g1.loc[:"2026-07-29"],
        invalid_cutoffs=inv_cut_10_jul29,
        context_label="Paper #10 G1 monthly book",
    )
    gl_g1_10 = _clock_aligned_gross_leverage(w_g1, "close_lag1", rebalance_mask=reb_g1)
    m_g1 = compute_metrics(
        net_g1.loc[in_slice],
        rf_daily=rf_daily,
        turnover=to_g1.loc[in_slice],
        gross_leverage=gl_g1_10.loc[in_slice],
        label="G1_diversified_1m_refit_aggregate_2022_2026Jul",
    )
    m_g1_22_24 = compute_metrics(
        net_g1.loc[cross_source_22_24_slice],
        rf_daily=rf_daily,
        turnover=to_g1.loc[cross_source_22_24_slice],
        gross_leverage=gl_g1_10.loc[cross_source_22_24_slice],
        label="G1_diversified_1m_refit_cross_source_2022_2024",
    )
    m_g1_oos2 = compute_metrics(
        net_g1.loc[oos2_slice],
        rf_daily=rf_daily,
        turnover=to_g1.loc[oos2_slice],
        gross_leverage=gl_g1_10.loc[oos2_slice],
        label="G1_diversified_1m_refit_clean_2025_2026Jul",
    )

    # G1b: Annual refit sensitivity (Section 4 12m refit cadence across 2022-2024, 2025-2026Jul, and 2022-2026Jul)
    w_g1_ann, reb_g1_ann = _build_halperin_omd_weights(
        sp_panel["r_cc"].loc["2016-01-01":, full_hist_cols],
        ac_yf,
        vol_yf,
        universe_mask=None,
        gross_cap_1x=False,
        refit_every_months=12,
    )
    _assert_no_unpriceable_quarantined_holding(
        w_g1_ann, inv_cut_10, "Paper #10 G1 annual-refit book", exec_mode="close_lag1", eval_start="2022-01-03", eval_end="2026-07-29", rebalance_mask=reb_g1_ann
    )
    net_g1_ann, to_g1_ann = simulate_multi_asset(
        w_g1_ann.loc[:"2026-07-29"],
        cc_yf.loc[:"2026-07-29"],
        exec_mode="close_lag1",
        cost_bps=5.0,
        rebalance_mask=reb_g1_ann.loc[:"2026-07-29"],
        invalid_cutoffs=inv_cut_10_jul29,
        context_label="Paper #10 G1 annual-refit book",
    )
    gl_g1_ann_10 = _clock_aligned_gross_leverage(w_g1_ann, "close_lag1", rebalance_mask=reb_g1_ann)
    m_g1_ann = compute_metrics(
        net_g1_ann.loc[in_slice],
        rf_daily=rf_daily,
        turnover=to_g1_ann.loc[in_slice],
        gross_leverage=gl_g1_ann_10.loc[in_slice],
        label="G1_diversified_12m_refit_aggregate_2022_2026Jul",
    )
    m_g1_ann_22_24 = compute_metrics(
        net_g1_ann.loc[cross_source_22_24_slice],
        rf_daily=rf_daily,
        turnover=to_g1_ann.loc[cross_source_22_24_slice],
        gross_leverage=gl_g1_ann_10.loc[cross_source_22_24_slice],
        label="G1_diversified_12m_refit_cross_source_2022_2024",
    )
    m_g1_ann_oos2 = compute_metrics(
        net_g1_ann.loc[oos2_slice],
        rf_daily=rf_daily,
        turnover=to_g1_ann.loc[oos2_slice],
        gross_leverage=gl_g1_ann_10.loc[oos2_slice],
        label="G1_diversified_12m_refit_clean_2025_2026Jul",
    )
    m_spy_in = compute_metrics(spy_ohlc["r_cc"].loc[in_slice], rf_daily=rf_daily, gross_leverage=1.0, label="G1_benchmark_SPY_aggregate_2022_2026Jul")
    m_spy_22_24 = compute_metrics(spy_ohlc["r_cc"].loc[cross_source_22_24_slice], rf_daily=rf_daily, gross_leverage=1.0, label="G1_benchmark_SPY_cross_source_2022_2024")
    m_spy_oos2 = compute_metrics(spy_ohlc["r_cc"].loc[oos2_slice], rf_daily=rf_daily, gross_leverage=1.0, label="G1_benchmark_SPY_yahoo_window_2025_2026Jul")

    # As-of-`2026-07-29` surviving-available roster sensitivity (`Review §3.2 #10`, removing post-`2026-07-29` additions!):
    w_g1_asof10, reb_g1_asof10 = _build_halperin_omd_weights(
        sp_panel["r_cc"].loc["2016-01-01":, asof_v1_hist_cols_10],
        sp_panel["adj_close"].loc["2016-01-01":, asof_v1_hist_cols_10],
        sp_panel["volume"].loc["2016-01-01":, asof_v1_hist_cols_10],
        universe_mask=None,
        gross_cap_1x=False,
        refit_every_months=1,
    )
    _assert_no_unpriceable_quarantined_holding(
        w_g1_asof10, inv_cut_10, "Paper #10 G1 as-of-20260729 roster book", exec_mode="close_lag1", eval_start="2022-01-03", eval_end="2026-07-29", rebalance_mask=reb_g1_asof10
    )
    net_g1_asof10, to_g1_asof10 = simulate_multi_asset(
        w_g1_asof10.loc[:"2026-07-29"],
        sp_panel["r_cc"].loc["2016-01-01":"2026-07-29", asof_v1_hist_cols_10].fillna(0.0),
        exec_mode="close_lag1",
        cost_bps=5.0,
        rebalance_mask=reb_g1_asof10.loc[:"2026-07-29"],
        invalid_cutoffs=inv_cut_10_jul29,
        context_label="Paper #10 G1 as-of-20260729 roster book",
    )
    gl_asof_10 = _clock_aligned_gross_leverage(w_g1_asof10, "close_lag1", rebalance_mask=reb_g1_asof10)
    m_g1_asof10_22_24 = compute_metrics(
        net_g1_asof10.loc[cross_source_22_24_slice],
        rf_daily=rf_daily,
        turnover=to_g1_asof10.loc[cross_source_22_24_slice],
        gross_leverage=gl_asof_10.loc[cross_source_22_24_slice],
        label="G1_asof_20260729_roster_1m_refit_2022_2024",
    )
    m_g1_asof10_oos2 = compute_metrics(
        net_g1_asof10.loc[oos2_slice],
        rf_daily=rf_daily,
        turnover=to_g1_asof10.loc[oos2_slice],
        gross_leverage=gl_asof_10.loc[oos2_slice],
        label="G1_asof_20260729_roster_1m_refit_2025_2026Jul",
    )

    # G2: Execution-clock stress on exact `w_g1`
    _assert_no_unpriceable_quarantined_holding(
        w_g1, inv_cut_10, "Paper #10 G2 MOO book", exec_mode="next_open", eval_start="2022-01-03", eval_end="2026-07-29", rebalance_mask=reb_g1
    )
    net_g2_moo, to_g2_moo = simulate_multi_asset(
        w_g1.loc[:"2026-07-29"],
        cc_yf.loc[:"2026-07-29"],
        r_co=co_yf.loc[:"2026-07-29"],
        r_oc=oc_yf.loc[:"2026-07-29"],
        exec_mode="next_open",
        cost_bps=5.0,
        rebalance_mask=reb_g1.loc[:"2026-07-29"],
        invalid_cutoffs=inv_cut_10_jul29,
        context_label="Paper #10 G2 MOO book",
    )
    _assert_no_unpriceable_quarantined_holding(
        w_g1, inv_cut_10, "Paper #10 G2 MOC book", exec_mode="close_lag2", eval_start="2022-01-03", eval_end="2026-07-29", rebalance_mask=reb_g1
    )
    net_g2_moc, to_g2_moc = simulate_multi_asset(
        w_g1.loc[:"2026-07-29"],
        cc_yf.loc[:"2026-07-29"],
        exec_mode="close_lag2",
        cost_bps=5.0,
        rebalance_mask=reb_g1.loc[:"2026-07-29"],
        invalid_cutoffs=inv_cut_10_jul29,
        context_label="Paper #10 G2 MOC book",
    )
    m_g2_moo = compute_metrics(
        net_g2_moo.loc[in_slice],
        rf_daily=rf_daily,
        turnover=to_g2_moo.loc[in_slice],
        gross_leverage=_clock_aligned_gross_leverage(w_g1, "next_open", rebalance_mask=reb_g1).loc[in_slice],
        label="G2_moo",
    )
    m_g2_moc = compute_metrics(
        net_g2_moc.loc[in_slice],
        rf_daily=rf_daily,
        turnover=to_g2_moc.loc[in_slice],
        gross_leverage=_clock_aligned_gross_leverage(w_g1, "close_lag2", rebalance_mask=reb_g1).loc[in_slice],
        label="G2_moc",
    )

    # G3 Controlled Single-Axis Ablations vs Composite G3:
    cc_all = sp_panel["r_cc"].loc["2016-01-01":].fillna(0.0)
    co_all = sp_panel["r_co"].loc["2016-01-01":].fillna(0.0)
    oc_all = sp_panel["r_oc"].loc["2016-01-01":].fillna(0.0)
    ac_all = sp_panel["adj_close"].loc["2016-01-01":]
    vol_all = sp_panel["volume"].loc["2016-01-01":]
    pit_all = sp_panel["pit_mask"].loc["2016-01-01":]

    # (a) `pit_only`: change ONLY membership mask (`pit_all`), keeping `gross_cap_1x=False`, `close_lag1`, `5 bps`!
    w_pit_uncapped, reb_pit_uncapped = _build_halperin_omd_weights(
        sp_panel["r_cc"].loc["2016-01-01":], ac_all, vol_all, universe_mask=pit_all, gross_cap_1x=False, refit_every_months=1
    )
    _assert_no_unpriceable_quarantined_holding(
        w_pit_uncapped, inv_cut_10, "Paper #10 G3 pit_only book", exec_mode="close_lag1", eval_start="2022-01-03", eval_end="2026-07-29", rebalance_mask=reb_pit_uncapped
    )
    net_pit_only, to_pit_only = simulate_multi_asset(
        w_pit_uncapped.loc[:"2026-07-29"],
        cc_all.loc[:"2026-07-29"],
        exec_mode="close_lag1",
        cost_bps=5.0,
        rebalance_mask=reb_pit_uncapped.loc[:"2026-07-29"],
        invalid_cutoffs=inv_cut_10_jul29,
        context_label="Paper #10 G3 pit_only book",
    )
    m_g3_pit_only = compute_metrics(
        net_pit_only.loc[in_slice],
        rf_daily=rf_daily,
        turnover=to_pit_only.loc[in_slice],
        gross_leverage=_clock_aligned_gross_leverage(w_pit_uncapped, "close_lag1", rebalance_mask=reb_pit_uncapped).loc[in_slice],
        label="G3_ablation_pit_membership_only_close_lag1_5bps",
    )

    # (b) `1x_cap_only`: change ONLY `gross_cap_1x=True` on `w_g1` universe, `close_lag1`, `5 bps`!
    g1_gross = w_g1.abs().sum(axis=1)
    w_g1_1x = w_g1.div(g1_gross.where(g1_gross > 1.0, 1.0), axis=0)
    _assert_no_unpriceable_quarantined_holding(
        w_g1_1x, inv_cut_10, "Paper #10 G3 1x_cap_only book", exec_mode="close_lag1", eval_start="2022-01-03", eval_end="2026-07-29", rebalance_mask=reb_g1
    )
    net_1x_only, to_1x_only = simulate_multi_asset(
        w_g1_1x.loc[:"2026-07-29"],
        cc_yf.loc[:"2026-07-29"],
        exec_mode="close_lag1",
        cost_bps=5.0,
        rebalance_mask=reb_g1.loc[:"2026-07-29"],
        invalid_cutoffs=inv_cut_10_jul29,
        context_label="Paper #10 G3 1x_cap_only book",
    )
    m_g3_1x_only = compute_metrics(
        net_1x_only.loc[in_slice],
        rf_daily=rf_daily,
        turnover=to_1x_only.loc[in_slice],
        gross_leverage=_clock_aligned_gross_leverage(w_g1_1x, "close_lag1", rebalance_mask=reb_g1).loc[in_slice],
        label="G3_ablation_1x_gross_cap_only_close_lag1_5bps",
    )

    # (c) Composite G3: surviving-available PIT + `1x` gross cap + `next_open` + cash `rf_daily` + 50bps short borrow + 10 bps cost!
    p_gross = w_pit_uncapped.abs().sum(axis=1)
    w_pit = w_pit_uncapped.div(p_gross.where(p_gross > 1.0, 1.0), axis=0)
    reb_pit = reb_pit_uncapped
    _assert_no_unpriceable_quarantined_holding(
        w_pit, inv_cut_10, "Paper #10 G3/G4 composite PIT MOO book", exec_mode="next_open", eval_start="2022-01-03", eval_end="2026-11-27", rebalance_mask=reb_pit
    )
    net_g3, to_g3 = simulate_multi_asset(
        w_pit.loc[:"2026-11-27"],
        cc_all.loc[:"2026-11-27"],
        r_co=co_all.loc[:"2026-11-27"],
        r_oc=oc_all.loc[:"2026-11-27"],
        exec_mode="next_open",
        cost_bps=10.0,
        rf_daily=rf_daily,
        accrue_cash_rf=True,
        short_borrow_ann=0.005,
        rebalance_mask=reb_pit.loc[:"2026-11-27"],
        invalid_cutoffs=inv_cut_10_nov27,
        context_label="Paper #10 G3/G4 composite PIT MOO 10bps book",
    )
    gl_pit_moo_10 = _clock_aligned_gross_leverage(w_pit, "next_open", rebalance_mask=reb_pit)
    m_g3 = compute_metrics(
        net_g3.loc[in_slice],
        rf_daily=rf_daily,
        turnover=to_g3.loc[in_slice],
        gross_leverage=gl_pit_moo_10.loc[in_slice],
        label="G3_composite_PIT_1x_cash_rf_short_borrow_moo_10bps",
    )

    # G4: Note that the paper states "January 2025 to July 2026" without an exact day-of-July cutoff,
    # so `G4a` post-data-cutoff is explicitly marked `unresolved_day_cutoff` (NOT duplicated from `G4b`!);
    # `G4b` evaluates the retrospective strict post-v1 window (`2026-07-30..2026-11-27`, after `2026-07-29` v1)!
    net_g4_25, to_g4_25 = simulate_multi_asset(
        w_pit.loc[:"2026-11-27"],
        cc_all.loc[:"2026-11-27"],
        r_co=co_all.loc[:"2026-11-27"],
        r_oc=oc_all.loc[:"2026-11-27"],
        exec_mode="next_open",
        cost_bps=25.0,
        rf_daily=rf_daily,
        accrue_cash_rf=True,
        short_borrow_ann=0.005,
        rebalance_mask=reb_pit.loc[:"2026-11-27"],
        invalid_cutoffs=inv_cut_10_nov27,
        context_label="Paper #10 G4 composite PIT MOO 25bps book",
    )
    m_g4_10 = compute_metrics(
        net_g3.loc[strict_post_v1_slice],
        rf_daily=rf_daily,
        turnover=to_g3.loc[strict_post_v1_slice],
        gross_leverage=gl_pit_moo_10.loc[strict_post_v1_slice],
        label="G4b_retrospective_post_v1_10bps",
    )
    m_g4_25 = compute_metrics(
        net_g4_25.loc[strict_post_v1_slice],
        rf_daily=rf_daily,
        turnover=to_g4_25.loc[strict_post_v1_slice],
        gross_leverage=gl_pit_moo_10.loc[strict_post_v1_slice],
        label="G4b_retrospective_post_v1_25bps",
    )
    m_g4_spy = compute_metrics(spy_ohlc["r_cc"].loc[strict_post_v1_slice], rf_daily=rf_daily, gross_leverage=1.0, label="G4b_benchmark_SPY")

    return {
        "paper_id": "arXiv:2607.27461v1",
        "arxiv_version_date": "2026-07-29 (v1)",
        "g1_fidelity": (
            "omd_inspired_retrospective_latest_constituent_public_proxy_diversified_combined_book "
            "(private repo ighalp/omd_portfolio, exact July-2026 author constituent snapshot, & shares-outstanding market cap unavailable; "
            f"G1 uses retrospective Nov-2026 latest-constituent proxy [includes post-2026-07-29 additions {post_v1_added_10}; "
            "reconstructed as-of-2026-07-29 surviving-available roster evaluated separately]; "
            "cR conditioned on vol_63 alone, cV conditioned on 9 predictors incl. vol_252 & decile-discretized [n_bins=10] "
            "surrogate-corrected h=21 CMI TE, residual-distance diversified long sleeve; "
            "separates Table-10 2022-2024 cross-source & 2025-2026Jul Yahoo-price-window ['clean' denotes price-source/window label, "
            "not exact source-roster replication] across both 1m and 12m refit cadences)"
        ),
        "lane": "C",
        "title": "Are Three Matrices All You Need To Beat the Market? Observable Matrix Dynamics",
        "authors_year": "Halperin (2026)",
        "universe": f"S&P 500 Equities (N={len(full_hist_cols)} retrospective Nov-2026 latest-constituent Yahoo proxy vs surviving-available PIT S&P 500; dollar-volume size proxy)",
        "claimed_headline": "Table 10 diversified 1m-refit: 0.98 raw SR (2022-2024 vs 0.61 mkt) & 1.44 raw SR (2025-2026Jul vs 1.14 mkt / 1.05 SPY)",
        "G1": m_g1.to_dict(),
        "G1_roster_qualification": {
            "exact_author_jul2026_roster": "unavailable",
            "primary_g1_roster": "retrospective_nov2026_latest_constituents_proxy",
            "completeness_selector_semantics": (
                "retrospective_whole_window_2018_2026Jul_completeness_screen_in_G1_G2_and_asof_sensitivity "
                "(matches source §5 full-window completeness design; excluded from PIT G3's causal forward-only membership promise)"
            ),
            "post_20260729_additions_in_latest_roster": post_v1_added_10,
            "asof_20260729_surviving_roster_count": len(asof_v1_hist_cols_10),
            "clean_window_label_meaning": "price_source_and_date_window_label_only_not_exact_source_roster_replication",
        },
        "G1_asof_20260729_surviving_roster_sensitivity": {
            "2022_2024_1m_refit": m_g1_asof10_22_24.to_dict(),
            "2025_2026Jul_1m_refit": m_g1_asof10_oos2.to_dict(),
        },
        "G1_cross_source_2022_2024_1m_refit": m_g1_22_24.to_dict(),
        "G1_clean_oos2_2025_2026_1m_refit": m_g1_oos2.to_dict(),
        "G1_table1_12m_refit": m_g1_ann.to_dict(),
        "G1_cross_source_2022_2024_12m_refit": m_g1_ann_22_24.to_dict(),
        "G1_clean_oos2_2025_2026_12m_refit": m_g1_ann_oos2.to_dict(),
        "G1_clean_oos2_2025_2026": m_g1_oos2.to_dict(),
        "G1_annual_refit_sensitivity": m_g1_ann.to_dict(),
        "G1_benchmark": m_spy_in.to_dict(),
        "G1_benchmark_cross_source_2022_2024_SPY": m_spy_22_24.to_dict(),
        "G1_benchmark_clean_2025_2026_SPY": m_spy_oos2.to_dict(),
        "G2": {"moo": m_g2_moo.to_dict(), "moc": m_g2_moc.to_dict()},
        "G3": m_g3.to_dict(),
        "G3_ablations": {
            "pit_membership_only_close_lag1_5bps": m_g3_pit_only.to_dict(),
            "gross_cap_1x_only_close_lag1_5bps": m_g3_1x_only.to_dict(),
        },
        "G4": {
            "evaluation_nature": "retrospective_evaluation_of_strict_post_v1_window",
            "post_cutoff_status": "unresolved_day_cutoff_in_july_2026_not_duplicated_as_second_test",
            "post_cutoff_oos_10bps": None,
            "window": "2026-07-30..2026-11-27 (strict post-v1 submission 2026-07-29; exact July data-cutoff day unresolved)",
            "strict_post_pub_window": "2026-07-30..2026-11-27",
            "oos_10bps": m_g4_10.to_dict(),
            "oos_25bps": m_g4_25.to_dict(),
            "benchmark": m_g4_spy.to_dict(),
            "strict_post_pub_10bps": m_g4_10.to_dict(),
            "strict_post_pub_25bps": m_g4_25.to_dict(),
            "strict_post_pub_benchmark": m_g4_spy.to_dict(),
        },
    }


# =============================================================================
# Paper #11: Park (arXiv:2501.12074v2, submitted 2025-01-22)
# =============================================================================

def _slsqp_max_sharpe(mean_rets: np.ndarray, cov_mat: np.ndarray, rf: float = 0.0) -> np.ndarray:
    n = len(mean_rets)
    if n == 1:
        return np.ones(1)

    def neg_sharpe(w: np.ndarray) -> float:
        vol = math.sqrt(max(float(w @ cov_mat @ w), 1e-16))
        return -float(w @ mean_rets - rf) / vol

    res = minimize(
        neg_sharpe,
        x0=np.full(n, 1.0 / n),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0},
    )
    if not res.success or res.x is None:
        return np.full(n, 1.0 / n)
    w = np.clip(res.x, 0.0, 1.0)
    return w / float(w.sum())


def run_paper11_park_kmeans_audit(raw_dir: Path, sp_panel: dict[str, object] | None = None) -> dict:
    """Audit Park (arXiv:2501.12074v2, submitted 2025-01-22) across G1-G4.

    CRITICAL SOURCE ATTRIBUTION SEPARATION:
    - Park Tables 2-3 explicitly publish three clusters `{AMZN, V}`, `{AAPL, NVDA, META, UNH}`, and
      `{MSFT, GOOGL, TSLA, JPM}`, selecting **Cluster 2 `{AAPL: 0.0570, NVDA: 0.7118, META: 0.0000, UNH: 0.2311}`**
      (`140.98%` total return, `24.67%` ann. return, `0.84` raw Sharpe vs `0.73` 10-stock EW over `2020-2023`).
    - Because Park does not publish the exact K-Means feature matrix/seed or frozen Kaggle/Yahoo snapshot,
      a fresh K-Means (`K=3`, `random_state=42`) rerun on `10x10` correlation rows yields different clusters
      (`{8 stocks}`, `{META}`, `{TSLA}`). We therefore:
      1. Evaluate **Park's exact published Table 2-3 Cluster 2 weights** as G1 primary (`published_table3_weights_on_yahoo_proxy`),
         AND re-optimize SLSQP weights on Park's published Table-2 clusters (`published_clusters_reoptimized`),
      2. Report our fresh K-Means rerun (`method_rerun_kmeans_proxy`) separately for `ex_post` vs `ex_ante`
         cluster-selection comparison — NEVER attributing our rerun's `TSLA` cluster to Park §4.4!
    """
    if sp_panel is None:
        sp_panel = _load_sp500_panel(raw_dir / "sp500")

    tickers_10 = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META", "JPM", "V", "UNH"]
    inv_cut_11: dict[str, str] = dict(sp_panel.get("causal_invalid_cutoffs", {}))  # type: ignore[arg-type]
    bad_in_10 = {s: inv_cut_11[s] for s in tickers_10 if s in inv_cut_11 and pd.Timestamp(inv_cut_11[s]) <= pd.Timestamp("2026-11-27")}
    if bad_in_10:
        raise RuntimeError(
            f"Unpriceable quarantined quote in Paper #11 10-stock mega-cap universe: {bad_in_10}; "
            "refusing to forward-fill prices or assign synthetic zero returns across quarantined equity bars"
        )
    ac = sp_panel["adj_close"][tickers_10].loc["2010-01-04":"2026-11-27"]
    cc = sp_panel["r_cc"][tickers_10].loc["2010-01-04":"2026-11-27"].fillna(0.0)
    co = sp_panel["r_co"][tickers_10].loc["2010-01-04":"2026-11-27"].fillna(0.0)
    oc = sp_panel["r_oc"][tickers_10].loc["2010-01-04":"2026-11-27"].fillna(0.0)

    irx_df = pd.read_csv(raw_dir / "IRX.csv", parse_dates=["date"]).set_index("date")
    rf_daily = (irx_df["close"].sort_index().astype(float) / 100.0) / 252.0

    in_train_slice = slice("2010-01-04", "2019-12-31")
    in_test_slice = slice("2020-01-02", "2023-12-29")
    post_cutoff_slice = slice("2024-01-02", "2026-11-27")
    strict_post_v2_slice = slice("2025-01-23", "2026-11-27")

    # 1. Source's EXACT published Table 2 clusters & Table 3 weights (`{AAPL: 0.0570, NVDA: 0.7118, META: 0.0000, UNH: 0.2311}`):
    published_clusters = {
        1: ["AMZN", "V"],
        2: ["AAPL", "NVDA", "META", "UNH"],
        3: ["MSFT", "GOOGL", "TSLA", "JPM"],
    }
    w_pub_table3_vec = pd.Series(0.0, index=tickers_10)
    w_pub_table3_vec["AAPL"] = 0.0570
    w_pub_table3_vec["NVDA"] = 0.7118
    w_pub_table3_vec["META"] = 0.0000
    w_pub_table3_vec["UNH"] = 0.2311
    w_pub_table3_vec = w_pub_table3_vec / float(w_pub_table3_vec.sum())

    # CRITICAL CAUSAL FIT-AVAILABILITY SCHEDULE (`Review §2.6 #11`):
    # A portfolio fitted on `2010-01-04..2019-12-31` does NOT exist until AFTER `Close[2019-12-31]`!
    # Therefore ALL target-weight schedules hold **100% cash (`w = 0`) strictly before `2019-12-31`** (`:"2019-12-30"`),
    # emit the fitted target first at `Close[2019-12-31]`, and date rebalance masks on DECISION dates (`2019-12-31`, `2023-12-29`)
    # so:
    # - `close_lag1` (`G1`) & `next_open` (`G2 MOO` / `G3` / `G4`) enter on `2020-01-02` with initial cash entry turnover `1.0`!
    # - `close_lag2` (`G2 MOC`) holds cash on `2020-01-02` (`0.0` return) and enters at `Close[2020-01-02]`!
    def _park_causal_post2019_book(vec: pd.Series, cols: list[str], idx_ref: pd.Index) -> pd.DataFrame:
        df_w = pd.DataFrame(0.0, index=idx_ref, columns=cols, dtype=float)
        df_w.loc["2019-12-31":] = vec.reindex(cols).fillna(0.0).to_numpy(dtype=float)
        return df_w

    reb_static_2020 = pd.Series(False, index=cc.index, dtype=bool)
    reb_static_2020.loc["2019-12-31"] = True
    w_pub_df = _park_causal_post2019_book(w_pub_table3_vec, tickers_10, cc.index)

    # Evaluate published Table 3 weights under both daily rebalance (`close_lag1`) and buy-and-hold (`rebalance_mask=reb_static_2020`)
    net_pub_bh, to_pub_bh = simulate_multi_asset(w_pub_df, cc, exec_mode="close_lag1", cost_bps=0.0, rebalance_mask=reb_static_2020)
    net_pub_dly, to_pub_dly = simulate_multi_asset(w_pub_df, cc, exec_mode="close_lag1", cost_bps=0.0)
    m_g1_pub_bh = compute_metrics(
        net_pub_bh.loc[in_test_slice],
        rf_daily=rf_daily,
        turnover=to_pub_bh.loc[in_test_slice],
        label="G1_published_Table3_Cluster2_buy_and_hold_2020_2023",
    )
    m_g1_pub_dly = compute_metrics(
        net_pub_dly.loc[in_test_slice],
        rf_daily=rf_daily,
        turnover=to_pub_dly.loc[in_test_slice],
        label="G1_published_Table3_Cluster2_daily_rebal_2020_2023",
    )

    # Also evaluate all 3 published Table-2 clusters using SLSQP on `2010-2019` log returns!
    log_rets_tr = np.log(ac.loc[in_train_slice] / ac.loc[in_train_slice].shift(1)).dropna()
    pub_cluster_train_sr = {}
    pub_cluster_test_metrics = {}
    pub_cluster_weights = {}
    for pcid, members in published_clusters.items():
        sub_lr = log_rets_tr[members].to_numpy(dtype=float)
        mu = sub_lr.mean(axis=0)
        cov = np.cov(sub_lr, rowvar=False) + 1e-10 * np.eye(len(members))
        wc = _slsqp_max_sharpe(mu, cov, rf=0.0)
        sr_tr = float((wc @ mu) / math.sqrt(max(float(wc @ cov @ wc), 1e-12)) * math.sqrt(252.0))
        wv = pd.Series(0.0, index=tickers_10)
        wv[members] = wc
        wdf_p = _park_causal_post2019_book(wv, tickers_10, cc.index)
        nc, tc = simulate_multi_asset(wdf_p, cc, exec_mode="close_lag1", cost_bps=0.0, rebalance_mask=reb_static_2020)
        pub_cluster_train_sr[pcid] = sr_tr
        pub_cluster_weights[f"published_cluster_{pcid}"] = {m: round(float(wv[m]), 4) for m in members}
        pub_cluster_test_metrics[f"published_cluster_{pcid}"] = compute_metrics(
            nc.loc[in_test_slice], rf_daily=rf_daily, turnover=tc.loc[in_test_slice], label=f"Published_Cluster_{pcid}"
        ).to_dict()

    # Source 10-stock Equal-Weight benchmark (also seeded from cash at `2019-12-31` decision so buy-and-hold starts equal-weighted at `2020-01-02`!)
    w_ew10_vec = pd.Series(0.10, index=tickers_10)
    w_ew10_df = _park_causal_post2019_book(w_ew10_vec, tickers_10, cc.index)
    reb_ew = pd.Series(False, index=cc.index, dtype=bool)
    reb_ew.loc["2019-12-31"] = True
    reb_ew.loc["2023-12-29"] = True
    net_ew10_bh, to_ew10_bh = simulate_multi_asset(w_ew10_df, cc, exec_mode="close_lag1", cost_bps=0.0, rebalance_mask=reb_ew)
    net_ew10_dly, to_ew10_dly = simulate_multi_asset(w_ew10_df, cc, exec_mode="close_lag1", cost_bps=0.0)
    m_ew10_bh = compute_metrics(net_ew10_bh.loc[in_test_slice], rf_daily=rf_daily, turnover=to_ew10_bh.loc[in_test_slice], label="G1_benchmark_10stock_EW_buy_and_hold")
    m_ew10_dly = compute_metrics(net_ew10_dly.loc[in_test_slice], rf_daily=rf_daily, turnover=to_ew10_dly.loc[in_test_slice], label="G1_benchmark_10stock_EW_daily_rebal")

    # Note: daily-rebalanced `m_g1_pub_dly` vs `m_ew10_dly` or buy-and-hold `m_g1_pub_bh` vs `m_ew10_bh` — both are emitted!
    m_g1 = m_g1_pub_dly
    m_ew10_in = m_ew10_dly

    # G2: Next-Day MOO and Next-Day MOC on Park's published Table-3 Cluster 2 portfolio (`w_pub_df`, holding cash until `2019-12-31` close!)
    net_g2_moo, to_g2_moo = simulate_multi_asset(w_pub_df, cc, r_co=co, r_oc=oc, exec_mode="next_open", cost_bps=0.0)
    net_g2_moc, to_g2_moc = simulate_multi_asset(w_pub_df, cc, exec_mode="close_lag2", cost_bps=0.0)
    gl_pub_moo = _clock_aligned_gross_leverage(w_pub_df, "next_open")
    gl_pub_moc = _clock_aligned_gross_leverage(w_pub_df, "close_lag2")
    m_g2_moo = compute_metrics(
        net_g2_moo.loc[in_test_slice],
        rf_daily=rf_daily,
        turnover=to_g2_moo.loc[in_test_slice],
        gross_leverage=gl_pub_moo.loc[in_test_slice],
        label="G2_published_Cluster2_moo",
    )
    m_g2_moc = compute_metrics(
        net_g2_moc.loc[in_test_slice],
        rf_daily=rf_daily,
        turnover=to_g2_moc.loc[in_test_slice],
        gross_leverage=gl_pub_moc.loc[in_test_slice],
        label="G2_published_Cluster2_moc",
    )

    # 2. Separate Labeled Method Rerun Proxy (`KMeans(n_clusters=3, random_state=42)` on `2010-2019` correlation matrix):
    corr_tr = log_rets_tr.corr().fillna(0.0).to_numpy(dtype=float)
    km = KMeans(n_clusters=3, random_state=42, n_init=20).fit(corr_tr)
    rerun_train_sr = {}
    rerun_test_metrics = {}
    rerun_members_map = {}
    for cid in range(3):
        members = [tickers_10[i] for i in range(10) if km.labels_[i] == cid]
        rerun_members_map[f"rerun_cluster_{cid}"] = members
        sub_lr = log_rets_tr[members].to_numpy(dtype=float)
        mu = sub_lr.mean(axis=0)
        cov = np.cov(sub_lr, rowvar=False) + 1e-10 * np.eye(len(members)) if len(members) > 1 else np.array([[float(np.var(sub_lr, ddof=1))]])
        w_c = _slsqp_max_sharpe(mu, cov, rf=0.0)
        sr_tr = float((w_c @ mu) / math.sqrt(max(float(w_c @ cov @ w_c), 1e-12)) * math.sqrt(252.0))
        wv = pd.Series(0.0, index=tickers_10)
        wv[members] = w_c
        w_df_c = _park_causal_post2019_book(wv, tickers_10, cc.index)
        nc, tc = simulate_multi_asset(w_df_c, cc, exec_mode="close_lag1", cost_bps=0.0, rebalance_mask=reb_static_2020)
        rerun_train_sr[cid] = sr_tr
        rerun_test_metrics[cid] = compute_metrics(nc.loc[in_test_slice], rf_daily=rf_daily, turnover=tc.loc[in_test_slice], label=f"Rerun_Cluster_{cid}_{'+'.join(members)}")

    rerun_ex_post_cid = max(range(3), key=lambda cid: rerun_test_metrics[cid].sharpe_raw)
    rerun_ex_ante_cid = max(range(3), key=lambda cid: rerun_train_sr[cid])

    # G3 (Controlled on the SAME 10 stocks & Park's published Table-2 clusters first!):
    # Ex-ante training-Sharpe cluster selection among Park's 3 published clusters (fitted on simple excess returns
    # `R - Rf` over `2010-2019`, never peeking at `2020-2023`!) + causal cash seed until `2019-12-31` close + Next-Day MOO + 10 bps cost!
    rf_tr_mean = float(rf_daily.loc[in_train_slice].mean())
    pub_ex_ante_best_sr = -999.0
    pub_ex_ante_winner_id = 1
    w_g3_pub_vec = pd.Series(0.10, index=tickers_10)
    for pcid, members in published_clusters.items():
        sub_r = cc.loc[in_train_slice, members].to_numpy(dtype=float)
        mu = sub_r.mean(axis=0)
        cov = np.cov(sub_r, rowvar=False) + 1e-10 * np.eye(len(members))
        wc = _slsqp_max_sharpe(mu, cov, rf=rf_tr_mean)
        sr_c = float((wc @ mu - rf_tr_mean) / math.sqrt(max(float(wc @ cov @ wc), 1e-12)) * math.sqrt(252.0))
        if sr_c > pub_ex_ante_best_sr:
            pub_ex_ante_best_sr = sr_c
            pub_ex_ante_winner_id = pcid
            w_g3_pub_vec = pd.Series(0.0, index=tickers_10)
            w_g3_pub_vec[members] = wc

    # Also compute ex-ante G3 on the fresh K-Means rerun for comparison:
    rerun_ex_ante_simple_sr = -999.0
    w_g3_rerun_vec = pd.Series(0.10, index=tickers_10)
    for cid in range(3):
        members = [tickers_10[i] for i in range(10) if km.labels_[i] == cid]
        sub_r = cc.loc[in_train_slice, members].to_numpy(dtype=float)
        mu = sub_r.mean(axis=0)
        cov = np.cov(sub_r, rowvar=False) + 1e-10 * np.eye(len(members)) if len(members) > 1 else np.array([[max(float(np.var(sub_r, ddof=1)), 1e-8)]])
        wc = _slsqp_max_sharpe(mu, cov, rf=rf_tr_mean)
        sr_c = float((wc @ mu - rf_tr_mean) / math.sqrt(max(float(wc @ cov @ wc), 1e-12)) * math.sqrt(252.0))
        if sr_c > rerun_ex_ante_simple_sr:
            rerun_ex_ante_simple_sr = sr_c
            w_g3_rerun_vec = pd.Series(0.0, index=tickers_10)
            w_g3_rerun_vec[members] = wc

    # `rebalance_mask` in `simulate_multi_asset` is indexed on DECISION dates (`reb[t-1]` triggers `next_open` / `close_lag1` at `t`!):
    reb_g3 = pd.Series(False, index=cc.index, dtype=bool)
    reb_g3.loc["2019-12-31"] = True
    reb_g3.loc["2023-12-29"] = True

    w_g3_df = _park_causal_post2019_book(w_g3_pub_vec, tickers_10, cc.index)
    net_g3, to_g3 = simulate_multi_asset(
        w_g3_df, cc, r_co=co, r_oc=oc, exec_mode="next_open", cost_bps=10.0, rf_daily=rf_daily, accrue_cash_rf=True, rebalance_mask=reb_g3
    )
    m_g3 = compute_metrics(
        net_g3.loc[in_test_slice], rf_daily=rf_daily, turnover=to_g3.loc[in_test_slice], label="G3_published_clusters_ex_ante_winner_10bps"
    )

    w_g3_rerun_df = _park_causal_post2019_book(w_g3_rerun_vec, tickers_10, cc.index)
    net_g3_rerun, to_g3_rerun = simulate_multi_asset(
        w_g3_rerun_df, cc, r_co=co, r_oc=oc, exec_mode="next_open", cost_bps=10.0, rf_daily=rf_daily, accrue_cash_rf=True, rebalance_mask=reb_g3
    )
    m_g3_rerun = compute_metrics(
        net_g3_rerun.loc[in_test_slice], rf_daily=rf_daily, turnover=to_g3_rerun.loc[in_test_slice], label="G3_method_rerun_kmeans_ex_ante_winner_10bps"
    )

    # Separate labeled broad-universe extension (NOT confounded with 10-stock G3!)
    # CRITICAL CAUSAL 2019 CANDIDATE SELECTION (`Round-8 §2 #11`):
    # Construct the `2019-12-31` candidate set, K-Means clusters, and SLSQP selected weights using ONLY information
    # available on or before `2019-12-31` (`pit_mask.loc["2019-12-31", c]` & `2010-2019` training completeness — NEVER
    # pre-screening by future `2020-2023` index membership or future invalid-quote cutoffs!).
    # Then enforce `_assert_no_unpriceable_quarantined_holding` causally on the actual `w_broad_df` holding window
    # (`2020-01-02..2023-12-29`) BEFORE simulating!
    pit_2019_syms = [
        c
        for c in sp_panel["r_cc"].columns
        if bool(sp_panel["pit_mask"].loc["2019-12-31", c])
        and sp_panel["r_cc"].loc["2010-01-04":"2019-12-31", c].isna().sum() <= 10
    ]
    cc_pit = sp_panel["r_cc"][pit_2019_syms].fillna(0.0)
    km_broad = KMeans(n_clusters=3, random_state=42, n_init=10).fit(cc_pit.loc[in_train_slice].corr().fillna(0.0).to_numpy())
    best_br_sr = -999.0
    w_broad_vec = pd.Series(0.0, index=pit_2019_syms)
    for cid in range(3):
        mems = [pit_2019_syms[i] for i in range(len(pit_2019_syms)) if km_broad.labels_[i] == cid]
        if len(mems) < 2:
            continue
        sub_b = cc_pit.loc[in_train_slice, mems].to_numpy(dtype=float)
        mu_b = sub_b.mean(axis=0)
        cov_b = np.cov(sub_b, rowvar=False) + 1e-8 * np.eye(len(mems))
        wc_b = _slsqp_max_sharpe(mu_b, cov_b, rf=rf_tr_mean)
        sr_b = float((wc_b @ mu_b - rf_tr_mean) / math.sqrt(max(float(wc_b @ cov_b @ wc_b), 1e-12)) * math.sqrt(252.0))
        if sr_b > best_br_sr:
            best_br_sr = sr_b
            w_broad_vec = pd.Series(0.0, index=pit_2019_syms)
            w_broad_vec[mems] = wc_b
    w_broad_df = _park_causal_post2019_book(w_broad_vec, pit_2019_syms, cc_pit.index)
    reb_broad = pd.Series(False, index=cc_pit.index, dtype=bool)
    reb_broad.loc["2019-12-31"] = True
    reb_broad.loc["2023-12-29"] = True
    _assert_no_unpriceable_quarantined_holding(
        w_broad_df, inv_cut_11, "Paper #11 separate PIT S&P 500 broad extension",
        exec_mode="close_lag1", eval_start="2020-01-02", eval_end="2023-12-29", rebalance_mask=reb_broad,
    )
    net_broad, to_broad = simulate_multi_asset(
        w_broad_df.loc[:"2023-12-29"],
        cc_pit.loc[:"2023-12-29"],
        exec_mode="close_lag1",
        cost_bps=10.0,
        rebalance_mask=reb_broad.loc[:"2023-12-29"],
        invalid_cutoffs=_scope_invalid_cutoffs_to_end(inv_cut_11, "2023-12-29"),
        context_label="Paper #11 separate PIT S&P 500 broad extension",
    )
    m_broad_ext = compute_metrics(net_broad.loc[in_test_slice], rf_daily=rf_daily, turnover=to_broad.loc[in_test_slice], label="Separate_extension_PIT_SP500_cluster")

    # G4: Carry cumulative 10-stock G3 forward into `G4a` post-cutoff (`2024-01-02+`) & `G4b` retrospective strict post-v2 (`2025-01-23+`),
    # refitting SLSQP Max-Sharpe causally on trailing 10y (`2014-01-02..2023-12-29`) after `Close[2023-12-29]`!
    train_2024_slice = slice("2014-01-02", "2023-12-29")
    rf_2024_mean = float(rf_daily.loc[train_2024_slice].mean())
    best_2024_sr = -999.0
    w_2024_vec = w_g3_pub_vec.copy()
    for _pcid, members in published_clusters.items():
        sub_r = cc.loc[train_2024_slice, members].to_numpy(dtype=float)
        mu = sub_r.mean(axis=0)
        cov = np.cov(sub_r, rowvar=False) + 1e-10 * np.eye(len(members))
        wc = _slsqp_max_sharpe(mu, cov, rf=rf_2024_mean)
        sr_c = float((wc @ mu - rf_2024_mean) / math.sqrt(max(float(wc @ cov @ wc), 1e-12)) * math.sqrt(252.0))
        if sr_c > best_2024_sr:
            best_2024_sr = sr_c
            w_2024_vec = pd.Series(0.0, index=tickers_10)
            w_2024_vec[members] = wc

    w_g4_df = w_g3_df.copy()
    w_g4_df.loc["2023-12-29":] = w_2024_vec.to_numpy(dtype=float)
    net_g4_10, to_g4_10 = simulate_multi_asset(
        w_g4_df, cc, r_co=co, r_oc=oc, exec_mode="next_open", cost_bps=10.0, rf_daily=rf_daily, accrue_cash_rf=True, rebalance_mask=reb_g3
    )
    net_g4_25, to_g4_25 = simulate_multi_asset(
        w_g4_df, cc, r_co=co, r_oc=oc, exec_mode="next_open", cost_bps=25.0, rf_daily=rf_daily, accrue_cash_rf=True, rebalance_mask=reb_g3
    )
    m_g4_10 = compute_metrics(net_g4_10.loc[post_cutoff_slice], rf_daily=rf_daily, turnover=to_g4_10.loc[post_cutoff_slice], label="G4a_post_cutoff_10bps")
    m_g4_25 = compute_metrics(net_g4_25.loc[post_cutoff_slice], rf_daily=rf_daily, turnover=to_g4_25.loc[post_cutoff_slice], label="G4a_post_cutoff_25bps")
    m_g4_ew10 = compute_metrics(net_ew10_dly.loc[post_cutoff_slice], rf_daily=rf_daily, turnover=to_ew10_dly.loc[post_cutoff_slice], label="G4a_benchmark_10stock_EW")

    m_g4_pub10 = compute_metrics(net_g4_10.loc[strict_post_v2_slice], rf_daily=rf_daily, turnover=to_g4_10.loc[strict_post_v2_slice], label="G4b_retrospective_post_v2_10bps")
    m_g4_pub25 = compute_metrics(net_g4_25.loc[strict_post_v2_slice], rf_daily=rf_daily, turnover=to_g4_25.loc[strict_post_v2_slice], label="G4b_retrospective_post_v2_25bps")
    m_g4_pub_ew10 = compute_metrics(net_ew10_dly.loc[strict_post_v2_slice], rf_daily=rf_daily, turnover=to_ew10_dly.loc[strict_post_v2_slice], label="G4b_strict_post_v2_10stock_EW")

    return {
        "paper_id": "arXiv:2501.12074v2",
        "arxiv_version_date": "2025-01-22 (v2)",
        "g1_fidelity": (
            "published_table3_cluster2_weights_and_method_rerun_proxy "
            "(source K-Means feature matrix/seed & frozen Kaggle snapshot unavailable; "
            "G1 primary evaluates Park's exact published Table-2/3 Cluster 2 {AAPL:.0570, NVDA:.7118, META:0, UNH:.2311}, "
            "while new-seed K-Means rerun is separated as a method-rerun proxy)"
        ),
        "lane": "C",
        "title": "Optimizing Portfolio Performance through Clustering and Sharpe Ratio-Based Optimization",
        "authors_year": "Park (2025)",
        "universe": "10 Hand-Picked S&P 500 Mega-Caps (AAPL, MSFT, GOOGL, AMZN, TSLA, NVDA, META, JPM, V, UNH)",
        "claimed_headline": "0.84 raw Sharpe on Cluster 2 {AAPL,NVDA,META,UNH} (24.67% ann. return vs 20.09% / 0.73 10-stock EW)",
        "G1": m_g1.to_dict(),
        "G1_published_table3_buy_and_hold": m_g1_pub_bh.to_dict(),
        "G1_benchmark": m_ew10_in.to_dict(),
        "G1_benchmark_buy_and_hold": m_ew10_bh.to_dict(),
        "G2": {"moo": m_g2_moo.to_dict(), "moc": m_g2_moc.to_dict()},
        "G3": m_g3.to_dict(),
        "G4": {
            "evaluation_nature": "retrospective_evaluation_of_post_cutoff_and_post_v2_windows",
            "window": "2024-01-02..2026-11-27",
            "strict_post_pub_window": "2025-01-23..2026-11-27",
            "oos_10bps": m_g4_10.to_dict(),
            "oos_25bps": m_g4_25.to_dict(),
            "benchmark": m_g4_ew10.to_dict(),
            "strict_post_pub_10bps": m_g4_pub10.to_dict(),
            "strict_post_pub_25bps": m_g4_pub25.to_dict(),
            "strict_post_pub_benchmark": m_g4_pub_ew10.to_dict(),
        },
        "ablations": {
            "published_clusters_reoptimized_weights": pub_cluster_weights,
            "published_clusters_train_sharpes": pub_cluster_train_sr,
            "published_clusters_test_metrics": pub_cluster_test_metrics,
            "published_clusters_ex_ante_winner_id": int(pub_ex_ante_winner_id),
            "method_rerun_kmeans_clusters": rerun_members_map,
            "method_rerun_ex_post_winner_cluster_id": int(rerun_ex_post_cid),
            "method_rerun_ex_ante_winner_cluster_id": int(rerun_ex_ante_cid),
            "method_rerun_ex_post_winner_metrics": rerun_test_metrics[rerun_ex_post_cid].to_dict(),
            "method_rerun_ex_ante_hygiene_metrics": m_g3_rerun.to_dict(),
            "separate_extension_pit_sp500_cluster": m_broad_ext.to_dict(),
        },
    }


# =============================================================================
# Paper #12: Alexander & Scherer (DOI 10.3390/engproc2023039034 online 2023-06-30; arXiv:2604.03948v1 2026-04-05)
# =============================================================================

def _compute_merton_frontier_params(log_rets: pd.DataFrame, window: int) -> pd.DataFrame:
    R = log_rets.to_numpy(dtype=float)
    T, N = R.shape
    ones = np.ones(N)
    r_mvp = np.full(T, np.nan)
    s_mvp = np.full(T, np.nan)
    u_arr = np.full(T, np.nan)
    r_ew = np.full(T, np.nan)

    for t in range(window - 1, T):
        sub = R[t - window + 1 : t + 1]
        if np.isnan(sub).any():
            continue
        mu = sub.mean(axis=0)
        V = np.cov(sub, rowvar=False) + 1e-7 * np.eye(N)
        Vinv_e = np.linalg.solve(V, ones)
        Vinv_r = np.linalg.solve(V, mu)
        A = max(float(ones @ Vinv_e), 1e-12)
        B = float(mu @ Vinv_e)
        C = max(float(mu @ Vinv_r), B * B / A + 1e-14)
        r_mvp[t] = B / A
        s_mvp[t] = 1.0 / math.sqrt(A)
        u_arr[t] = math.sqrt(max((A * C - B * B) / A, 1e-14))
        r_ew[t] = float(mu.mean())

    return pd.DataFrame({"r_mvp": r_mvp, "s_mvp": s_mvp, "u": u_arr, "r_ew": r_ew}, index=log_rets.index)


def _solve_min_euclidean_distance_r(
    r_tp: float,
    s_tp: float,
    r_mvp: float,
    s_mvp: float,
    u_val: float,
) -> float:
    """Continuous 1D minimization of squared Euclidean distance on current 21d frontier hyperbola (Eq. 7)."""
    u_safe = max(u_val, 1e-6)

    def dist_sq(r_cand: float) -> float:
        sig_c = math.sqrt(((r_cand - r_mvp) / u_safe) ** 2 + s_mvp * s_mvp)
        return (r_tp - r_cand) ** 2 + (s_tp - sig_c) ** 2

    lo = min(r_mvp, r_tp) - 0.10
    hi = max(r_mvp, r_tp) + 0.10
    res = minimize_scalar(dist_sq, bounds=(lo, hi), method="bounded")
    return float(res.x) if res.success else r_mvp


def _build_min_distance_frontier_weights(
    r_cc: pd.DataFrame,
    rf_daily: pd.Series,
    train_start_idx: int = 504,
    unit_gross_1x: bool = False,
    post_hoc_2x: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly causal (`fit_hi = t - 21`) DAILY-updated online VARX (`every day t`, zero `t % 5` throttling!)
    returning `(min_distance_weights, rolling_1mo_tangency_benchmark_weights)`.
    """
    log_rets = np.log1p(r_cc.clip(lower=-0.95))
    f21 = _compute_merton_frontier_params(log_rets, 21)
    f252 = _compute_merton_frontier_params(log_rets, 252)

    R = log_rets.to_numpy(dtype=float)
    T, N = R.shape
    ones = np.ones(N)
    rf_np = rf_daily.reindex(r_cc.index).ffill().fillna(0.0).to_numpy(dtype=float)

    r21 = f21["r_mvp"].to_numpy()
    s21 = f21["s_mvp"].to_numpy()
    u21 = f21["u"].to_numpy()

    r252 = f252["r_mvp"].to_numpy()
    s252 = f252["s_mvp"].to_numpy()
    ew252 = f252["r_ew"].to_numpy()

    y_r = np.roll(r21, -21)
    y_s = np.roll(s21, -21)
    y_u = np.roll(u21, -21)
    y_r[-21:] = np.nan
    y_s[-21:] = np.nan
    y_u[-21:] = np.nan

    # Incremental sufficient statistics for EXACT daily online OLS (`X^T X` and `X^T y` on 2x2 and 3x3 systems!)
    valid_obs = (
        np.isfinite(r252)
        & np.isfinite(s252)
        & np.isfinite(ew252)
        & np.isfinite(y_r)
        & np.isfinite(y_s)
        & np.isfinite(y_u)
    )
    xtx1 = np.zeros((2, 2), dtype=float)
    xty1 = np.zeros(2, dtype=float)
    xtx2 = np.zeros((2, 2), dtype=float)
    xty2 = np.zeros(2, dtype=float)
    xtx3 = np.zeros((3, 3), dtype=float)
    xty3 = np.zeros(3, dtype=float)
    n_obs = 0
    cursor = 0

    w_out = np.zeros((T, N), dtype=float)
    w_tan_out = np.zeros((T, N), dtype=float)
    b_r = np.array([0.0, 1.0])
    b_s = np.array([0.0, 1.0])
    b_u = np.array([0.0, 0.0, 0.1])

    def _scale_1p5(w_raw: np.ndarray, do_2x: bool) -> np.ndarray:
        neg = w_raw < 0.0
        pos = w_raw > 0.0
        w_fin = w_raw.copy()
        if neg.any() and pos.any():
            w_fin[neg] = w_raw[neg] * (0.25 / float(np.sum(np.abs(w_raw[neg]))))
            w_fin[pos] = w_raw[pos] * (1.25 / float(np.sum(w_raw[pos])))
        elif pos.any():
            w_fin = w_raw / float(np.sum(w_raw))
        if do_2x:
            w_fin = 2.0 * w_fin
        return w_fin

    start_t = max(train_start_idx, 280)
    for t in range(start_t, T):
        # Strictly causal 21-day target horizon (`fit_hi = t - 21`), updated EVERY SINGLE DAY `t`!
        fit_hi = t - 21
        while cursor < fit_hi:
            if valid_obs[cursor]:
                v1 = np.array([1.0, float(r252[cursor])])
                v2 = np.array([1.0, float(s252[cursor])])
                v3 = np.array([1.0, float(ew252[cursor]), float(s252[cursor])])
                xtx1 += np.outer(v1, v1)
                xty1 += v1 * float(y_r[cursor])
                xtx2 += np.outer(v2, v2)
                xty2 += v2 * float(y_s[cursor])
                xtx3 += np.outer(v3, v3)
                xty3 += v3 * float(y_u[cursor])
                n_obs += 1
            cursor += 1

        if n_obs > 60:
            b_r = np.linalg.solve(xtx1 + 1e-10 * np.eye(2), xty1)
            b_s = np.linalg.solve(xtx2 + 1e-10 * np.eye(2), xty2)
            b_u = np.linalg.solve(xtx3 + 1e-10 * np.eye(3), xty3)

        if not (np.isfinite(r252[t]) and np.isfinite(r21[t])):
            continue

        r_hat = float(b_r[0] + b_r[1] * r252[t])
        s_hat = max(float(b_s[0] + b_s[1] * s252[t]), 1e-5)
        u_hat = max(float(b_u[0] + b_u[1] * ew252[t] + b_u[2] * s252[t]), 1e-5)
        rf_t = float(rf_np[t])

        denom = r_hat - rf_t
        if abs(denom) < 1e-7:
            denom = 1e-7 if denom >= 0 else -1e-7
        r_tp = (r_hat * r_hat + (u_hat * s_hat) ** 2 - r_hat * rf_t) / denom
        s_tp = math.sqrt(((r_tp - r_hat) / u_hat) ** 2 + s_hat * s_hat)

        r_star = _solve_min_euclidean_distance_r(
            r_tp=r_tp, s_tp=s_tp, r_mvp=float(r21[t]), s_mvp=float(s21[t]), u_val=float(u21[t])
        )

        sub = R[t - 20 : t + 1]
        mu = sub.mean(axis=0)
        V = np.cov(sub, rowvar=False) + 1e-7 * np.eye(N)
        Vinv_e = np.linalg.solve(V, ones)
        Vinv_r = np.linalg.solve(V, mu)
        A = float(ones @ Vinv_e)
        B = float(mu @ Vinv_e)
        C = float(mu @ Vinv_r)
        D = A * C - B * B
        if D <= 1e-16:
            w_raw = Vinv_e / max(A, 1e-12)
        else:
            w_raw = ((C - B * r_star) / D) * Vinv_e + ((A * r_star - B) / D) * Vinv_r

        # Also compute 1-month rolling Tangency benchmark (`w_tan_raw` at `rf_t`)
        Vinv_ex = np.linalg.solve(V, mu - rf_t * ones)
        denom_tan = float(ones @ Vinv_ex)
        if abs(denom_tan) > 1e-8:
            w_tan_raw = Vinv_ex / denom_tan
        else:
            w_tan_raw = Vinv_e / max(A, 1e-12)
        w_tan_out[t] = _scale_1p5(w_tan_raw, do_2x=False)

        if unit_gross_1x:
            g = float(np.sum(np.abs(w_raw)))
            w_fin = w_raw / max(g, 1.0)
        else:
            w_fin = _scale_1p5(w_raw, do_2x=post_hoc_2x)

        w_out[t] = w_fin

    return (
        pd.DataFrame(w_out, index=r_cc.index, columns=r_cc.columns),
        pd.DataFrame(w_tan_out, index=r_cc.index, columns=r_cc.columns),
    )


def _run_alexander_universe_waterfall(
    syms: list[str],
    ohlc_map: dict[str, pd.DataFrame],
    rf_full: pd.Series,
    sp500tr: pd.Series,
    in_start: str,
    in_end: str,
    post_hoc_2x_g1: bool,
    has_intraday_open: bool,
    label_prefix: str,
) -> dict:
    """Execute complete G1-G4 + 4-benchmark waterfall on ONE Alexander & Scherer universe."""
    u_idx = ohlc_map[syms[0]].index
    for s in syms[1:]:
        u_idx = u_idx.intersection(ohlc_map[s].index)
    u_idx = u_idx.sort_values()

    r_cc = pd.DataFrame({s: ohlc_map[s]["r_cc"].reindex(u_idx) for s in syms}).dropna()
    r_co = pd.DataFrame({s: ohlc_map[s]["r_co"].reindex(r_cc.index) for s in syms}).fillna(0.0)
    r_oc = pd.DataFrame({s: ohlc_map[s]["r_oc"].reindex(r_cc.index) for s in syms}).fillna(0.0)
    rf_u = rf_full.reindex(r_cc.index).ffill().fillna(0.0)

    bond_sym = "VFITX" if "VFITX" in r_cc.columns else syms[-1]
    r_6040 = 0.6 * sp500tr.reindex(r_cc.index).fillna(0.0) + 0.4 * r_cc[bond_sym]
    r_ew = r_cc.mean(axis=1)
    r_sp = sp500tr.reindex(r_cc.index).fillna(0.0)

    in_slice = slice(in_start, in_end)
    post_2022_slice = slice("2023-01-03", "2026-11-27")       # G4a: post-2022 data cutoff
    strict_post_doi_slice = slice("2023-07-03", "2026-11-27") # G4b: strict post-DOI online pub (2023-06-30!)
    post_conf_slice = slice("2023-07-17", "2026-11-27")       # post-SIEDS/EngProc Jul 12-14 conference presentation
    strict_post_arxiv_slice = slice("2026-04-06", "2026-11-27")

    tr_idx = int(r_cc.index.searchsorted(pd.Timestamp(in_start)))
    w_g1, w_tan = _build_min_distance_frontier_weights(
        r_cc, rf_u, train_start_idx=tr_idx, unit_gross_1x=False, post_hoc_2x=post_hoc_2x_g1
    )

    net_g1_100, to_g1_100 = simulate_multi_asset(w_g1, r_cc, exec_mode="close_lag1", cost_bps=100.0)
    net_g1_1bp, to_g1_1bp = simulate_multi_asset(w_g1, r_cc, exec_mode="close_lag1", cost_bps=1.0)
    net_tan_100, to_tan_100 = simulate_multi_asset(w_tan, r_cc, exec_mode="close_lag1", cost_bps=100.0)

    gl_g1_12_lag1 = _clock_aligned_gross_leverage(w_g1, "close_lag1")
    gl_g1_12_lag2 = _clock_aligned_gross_leverage(w_g1, "close_lag2")
    gl_tan_12_lag1 = _clock_aligned_gross_leverage(w_tan, "close_lag1")
    m_g1 = compute_metrics(
        net_g1_100.loc[in_slice], rf_daily=rf_u, turnover=to_g1_100.loc[in_slice],
        gross_leverage=gl_g1_12_lag1.loc[in_slice], label=f"{label_prefix}_G1_literal_100bps",
    )
    m_g1_1bp = compute_metrics(
        net_g1_1bp.loc[in_slice], rf_daily=rf_u, turnover=to_g1_1bp.loc[in_slice],
        gross_leverage=gl_g1_12_lag1.loc[in_slice], label=f"{label_prefix}_G1_1bp_typo_sensitivity",
    )
    m_bm_6040 = compute_metrics(r_6040.loc[in_slice], rf_daily=rf_u, gross_leverage=1.0, label=f"{label_prefix}_BM_60_40")
    m_bm_ew = compute_metrics(r_ew.loc[in_slice], rf_daily=rf_u, gross_leverage=1.0, label=f"{label_prefix}_BM_EW")
    m_bm_sp = compute_metrics(r_sp.loc[in_slice], rf_daily=rf_u, gross_leverage=1.0, label=f"{label_prefix}_BM_SP500TR")
    m_bm_tan = compute_metrics(
        net_tan_100.loc[in_slice], rf_daily=rf_u, turnover=to_tan_100.loc[in_slice],
        gross_leverage=gl_tan_12_lag1.loc[in_slice], label=f"{label_prefix}_BM_Tangency_1mo",
    )

    # G2: Next-Day MOO is `unavailable` (`None`) on mutual-fund NAVs (`has_intraday_open=False` — mutual funds
    # strike one daily end-of-day NAV and have no intraday opening auction!); Next-Day MOC (`close_lag2`) is valid on both!
    net_g2_moc, to_g2_moc = simulate_multi_asset(w_g1, r_cc, exec_mode="close_lag2", cost_bps=100.0)
    m_g2_moc = compute_metrics(
        net_g2_moc.loc[in_slice], rf_daily=rf_u, turnover=to_g2_moc.loc[in_slice],
        gross_leverage=gl_g1_12_lag2.loc[in_slice], label=f"{label_prefix}_G2_moc_100bps",
    )
    if has_intraday_open:
        net_g2_moo, to_g2_moo = simulate_multi_asset(w_g1, r_cc, r_co=r_co, r_oc=r_oc, exec_mode="next_open", cost_bps=100.0)
        m_g2_moo_dict = compute_metrics(
            net_g2_moo.loc[in_slice], rf_daily=rf_u, turnover=to_g2_moo.loc[in_slice],
            gross_leverage=_clock_aligned_gross_leverage(w_g1, "next_open").loc[in_slice], label=f"{label_prefix}_G2_moo_100bps",
        ).to_dict()
        moo_note = f"available_on_all_exchange_traded_etf_book (9 SPDR sector ETFs + bond ETF leg {bond_sym})"
    else:
        m_g2_moo_dict = None
        moo_note = "unavailable_on_daily_nav_mutual_funds (GVMC funds strike end-of-day NAV only; next-day NAV fill is MOC)"

    # G3: `1x` unit-gross cap + cash `rf_u` + 50bps short borrow + 10bps institutional fund/ETF friction
    # (`close_lag2` next-day NAV fill for mutual funds, `next_open` for ETFs!)
    w_hyg, _ = _build_min_distance_frontier_weights(
        r_cc, rf_u, train_start_idx=tr_idx, unit_gross_1x=True, post_hoc_2x=False
    )
    hyg_mode = "next_open" if has_intraday_open else "close_lag2"
    gl_hyg_12 = _clock_aligned_gross_leverage(w_hyg, hyg_mode)
    net_g3, to_g3 = simulate_multi_asset(
        w_hyg, r_cc, r_co=r_co if has_intraday_open else None, r_oc=r_oc if has_intraday_open else None,
        exec_mode=hyg_mode, cost_bps=10.0, rf_daily=rf_u, accrue_cash_rf=True, short_borrow_ann=0.005,
    )
    net_g4_25, to_g4_25 = simulate_multi_asset(
        w_hyg, r_cc, r_co=r_co if has_intraday_open else None, r_oc=r_oc if has_intraday_open else None,
        exec_mode=hyg_mode, cost_bps=25.0, rf_daily=rf_u, accrue_cash_rf=True, short_borrow_ann=0.005,
    )
    m_g3 = compute_metrics(
        net_g3.loc[in_slice], rf_daily=rf_u, turnover=to_g3.loc[in_slice],
        gross_leverage=gl_hyg_12.loc[in_slice], label=f"{label_prefix}_G3_1x_cash_rf_10bps",
    )

    m_post22_10 = compute_metrics(
        net_g3.loc[post_2022_slice], rf_daily=rf_u, turnover=to_g3.loc[post_2022_slice],
        gross_leverage=gl_hyg_12.loc[post_2022_slice], label=f"{label_prefix}_G4a_post_2022_10bps",
    )
    m_post22_25 = compute_metrics(
        net_g4_25.loc[post_2022_slice], rf_daily=rf_u, turnover=to_g4_25.loc[post_2022_slice],
        gross_leverage=gl_hyg_12.loc[post_2022_slice], label=f"{label_prefix}_G4a_post_2022_25bps",
    )
    m_post22_6040 = compute_metrics(r_6040.loc[post_2022_slice], rf_daily=rf_u, gross_leverage=1.0, label=f"{label_prefix}_G4a_BM_60_40")

    m_doi_10 = compute_metrics(
        net_g3.loc[strict_post_doi_slice], rf_daily=rf_u, turnover=to_g3.loc[strict_post_doi_slice],
        gross_leverage=gl_hyg_12.loc[strict_post_doi_slice], label=f"{label_prefix}_G4b_strict_post_DOI_20230703_10bps",
    )
    m_doi_25 = compute_metrics(
        net_g4_25.loc[strict_post_doi_slice], rf_daily=rf_u, turnover=to_g4_25.loc[strict_post_doi_slice],
        gross_leverage=gl_hyg_12.loc[strict_post_doi_slice], label=f"{label_prefix}_G4b_strict_post_DOI_20230703_25bps",
    )
    m_doi_6040 = compute_metrics(r_6040.loc[strict_post_doi_slice], rf_daily=rf_u, gross_leverage=1.0, label=f"{label_prefix}_G4b_BM_60_40")

    m_conf_10 = compute_metrics(
        net_g3.loc[post_conf_slice], rf_daily=rf_u, turnover=to_g3.loc[post_conf_slice],
        gross_leverage=gl_hyg_12.loc[post_conf_slice], label=f"{label_prefix}_post_conference_20230717_10bps",
    )
    m_arxiv_10 = compute_metrics(
        net_g3.loc[strict_post_arxiv_slice], rf_daily=rf_u, turnover=to_g3.loc[strict_post_arxiv_slice],
        gross_leverage=gl_hyg_12.loc[strict_post_arxiv_slice], label=f"{label_prefix}_strict_post_arxiv_20260406_10bps",
    )
    m_arxiv_25 = compute_metrics(
        net_g4_25.loc[strict_post_arxiv_slice], rf_daily=rf_u, turnover=to_g4_25.loc[strict_post_arxiv_slice],
        gross_leverage=gl_hyg_12.loc[strict_post_arxiv_slice], label=f"{label_prefix}_strict_post_arxiv_20260406_25bps",
    )

    return {
        "window_in_sample": f"{in_start}..{in_end}",
        "G1": m_g1.to_dict(),
        "G1_1bp_typo_sensitivity": m_g1_1bp.to_dict(),
        "G1_benchmarks": {
            "60_40": m_bm_6040.to_dict(),
            "equal_weight": m_bm_ew.to_dict(),
            "sp500tr": m_bm_sp.to_dict(),
            "tangency_1mo_rolling": m_bm_tan.to_dict(),
        },
        "G2": {"moo": m_g2_moo_dict, "moo_note": moo_note, "moc": m_g2_moc.to_dict()},
        "G3": m_g3.to_dict(),
        "G4": {
            "post_cutoff_window": "2023-01-03..2026-11-27",
            "strict_post_doi_window": "2023-07-03..2026-11-27 (DOI 10.3390/engproc2023039034 published online 2023-06-30)",
            "post_conference_window": "2023-07-17..2026-11-27 (conference presentation 2023-07-12..14)",
            "strict_post_arxiv_window": "2026-04-06..2026-11-27 (arXiv v1 2026-04-05)",
            "post_cutoff_10bps": m_post22_10.to_dict(),
            "post_cutoff_25bps": m_post22_25.to_dict(),
            "post_cutoff_benchmark_6040": m_post22_6040.to_dict(),
            "strict_post_doi_10bps": m_doi_10.to_dict(),
            "strict_post_doi_25bps": m_doi_25.to_dict(),
            "strict_post_doi_benchmark_6040": m_doi_6040.to_dict(),
            "post_conference_10bps": m_conf_10.to_dict(),
            "strict_post_arxiv_10bps": m_arxiv_10.to_dict(),
            "strict_post_arxiv_25bps": m_arxiv_25.to_dict(),
        },
    }


def run_paper12_alexander_frontier_audit(raw_dir: Path) -> dict:
    """Audit Alexander & Scherer (MDPI DOI online 2023-06-30; arXiv:2604.03948v1 2026-04-05) across G1-G4 on BOTH universes."""
    gvmc_syms = ["FDGRX", "FGRIX", "FLPSX", "FOCPX", "HRTVX", "OPOCX", "VFITX"]
    sec_syms = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "VFITX"]

    ff3 = pd.read_csv(raw_dir / "french" / "ff_3factors_daily.csv", parse_dates=["date"]).set_index("date")
    irx_df = pd.read_csv(raw_dir / "IRX.csv", parse_dates=["date"]).set_index("date")
    rf_irx = (irx_df["close"].sort_index().astype(float) / 100.0) / 252.0
    all_dates = ff3.index.union(rf_irx.index).sort_values()
    rf_full = ff3["RF"].reindex(all_dates).combine_first(rf_irx.reindex(all_dates)).ffill().fillna(0.0)
    sp500tr = build_adjusted_ohlc_returns(pd.read_csv(raw_dir / "SP500TR.csv"))["r_cc"]

    gvmc_ohlc = {s: build_adjusted_ohlc_returns(pd.read_csv(raw_dir / f"{s}.csv")) for s in gvmc_syms}
    sec_ohlc = {s: build_adjusted_ohlc_returns(pd.read_csv(raw_dir / f"{s}.csv")) for s in sec_syms}

    u1_waterfall = _run_alexander_universe_waterfall(
        gvmc_syms, gvmc_ohlc, rf_full, sp500tr,
        in_start="2000-01-03", in_end="2022-12-30",
        post_hoc_2x_g1=False, has_intraday_open=False, label_prefix="Universe1_GVMC",
    )
    # CRITICAL DATA-CLOCK INTEGRITY (Review §2.2):
    # Universe 2 (`9 SPDR Sector ETFs + VFITX`) contains `VFITX` (proxying the `FPNIX` mutual fund leg),
    # which strikes a single daily end-of-day NAV (`open == close` across all 8,830 rows — NOT a 9:30 AM opening quote!).
    # Passing `has_intraday_open=False` marks complete-book `MOO` `unavailable` (`None`) and executes G2/G3/G4
    # cleanly on next-day MOC / end-of-day NAV (`close_lag2`) so closing fund NAV is NEVER fed into `next_open`!
    u2_waterfall = _run_alexander_universe_waterfall(
        sec_syms, sec_ohlc, rf_full, sp500tr,
        in_start="2008-01-02", in_end="2022-12-30",
        post_hoc_2x_g1=True, has_intraday_open=False, label_prefix="Universe2_Sectors",
    )
    u2_waterfall["G2"]["moo_note"] = (
        "unavailable_on_mixed_etf_and_daily_nav_bond_fund_book "
        "(bond leg VFITX [proxying FPNIX] strikes end-of-day NAV only with open==close; "
        "complete-book MOO is unavailable without intraday bond-ETF substitution, so G2/G3/G4 use next-day MOC/NAV close_lag2)"
    )

    # Optional exchange-traded ETF-only sensitivity (`IEF` replacing `VFITX`) where all 10 legs have genuine 9:30 AM opening auctions:
    sec_etf_only_syms = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "IEF"]
    sec_etf_only_ohlc = {s: build_adjusted_ohlc_returns(pd.read_csv(raw_dir / f"{s}.csv")) for s in sec_etf_only_syms}
    u2_etf_only_sens = _run_alexander_universe_waterfall(
        sec_etf_only_syms, sec_etf_only_ohlc, rf_full, sp500tr,
        in_start="2008-01-02", in_end="2022-12-30",
        post_hoc_2x_g1=True, has_intraday_open=True, label_prefix="Sensitivity_Universe2_AllETF_IEF",
    )

    return {
        "paper_id": "arXiv:2604.03948v1",
        "arxiv_version_date": "2023-06-30 (MDPI DOI online) / 2023-07-12..14 (conference) / 2026-04-05 (arXiv v1)",
        "g1_fidelity": (
            "public_bond_proxy_daily_online_varx_both_universes "
            "(FPNIX active fund lacks retail Yahoo history -> VFITX daily-NAV bond proxy; "
            "complete-book MOO marked unavailable on both universes due to daily-NAV mutual funds [all-MOC close_lag2 used]; "
            "daily online VARX OLS updates every day t with zero throttling)"
        ),
        "lane": "C",
        "title": "Forecasting Tangency Portfolios and Investing in the Minimum Euclidean Distance Portfolio",
        "authors_year": "Alexander & Scherer (2023 / arXiv 2026)",
        "universe": "Universe 1 (6 GVMC Mutual Funds + VFITX, NAV-only) & Universe 2 (9 SPDR Sector ETFs + VFITX NAV bond fund)",
        "claimed_headline": "1.00 excess Sharpe on GVMC (2000-2022) & 0.76 on Sectors+Bonds (disclosed 2x levered, 2008-2022; literal 1% cost)",
        "universe1_gvmc_full_waterfall": u1_waterfall,
        "universe2_sectors_full_waterfall": u2_waterfall,
        "sensitivity_universe2_all_etf_ief_waterfall": u2_etf_only_sens,
        # Primary top-level G1-G4 mapped to Universe 2 (exchange-traded Sector ETFs) with Universe 1 alongside:
        "G1": u2_waterfall["G1"],
        "G1_universe1_gvmc": u1_waterfall["G1"],
        "G1_benchmark": u2_waterfall["G1_benchmarks"]["60_40"],
        "G1_secondary_benchmark_sp500tr": u2_waterfall["G1_benchmarks"]["sp500tr"],
        "G2": u2_waterfall["G2"],
        "G2_universe1_gvmc": u1_waterfall["G2"],
        "G3": u2_waterfall["G3"],
        "G3_universe1_gvmc": u1_waterfall["G3"],
        "G4": {
            "evaluation_nature": "retrospective_evaluation_of_post_2022_cutoff_and_post_20230630_doi_windows",
            "window": "2023-01-03..2026-11-27 (post-2022 sample cutoff)",
            "strict_post_pub_window": "2023-07-03..2026-11-27 (strict post-2023-06-30 MDPI DOI online publication)",
            "post_conference_window": "2023-07-17..2026-11-27",
            "strict_post_arxiv_window": "2026-04-06..2026-11-27",
            "oos_10bps": u2_waterfall["G4"]["post_cutoff_10bps"],
            "oos_25bps": u2_waterfall["G4"]["post_cutoff_25bps"],
            "benchmark": u2_waterfall["G4"]["post_cutoff_benchmark_6040"],
            "strict_post_pub_10bps": u2_waterfall["G4"]["strict_post_doi_10bps"],
            "strict_post_pub_25bps": u2_waterfall["G4"]["strict_post_doi_25bps"],
            "strict_post_pub_benchmark": u2_waterfall["G4"]["strict_post_doi_benchmark_6040"],
            "post_conference_10bps": u2_waterfall["G4"]["post_conference_10bps"],
            "strict_post_2026_arxiv_10bps": u2_waterfall["G4"]["strict_post_arxiv_10bps"],
            "strict_post_2026_arxiv_25bps": u2_waterfall["G4"]["strict_post_arxiv_25bps"],
        },
        "ablations": {
            "sectors_bonds_1bp_cost_typo_sensitivity": u2_waterfall["G1_1bp_typo_sensitivity"],
            "universe1_gvmc_literal_100bps": u1_waterfall["G1"],
            "universe1_gvmc_1bp_cost_typo_sensitivity": u1_waterfall["G1_1bp_typo_sensitivity"],
            "universe1_gvmc_G3": u1_waterfall["G3"],
            "universe1_gvmc_G4_strict_post_doi_10bps": u1_waterfall["G4"]["strict_post_doi_10bps"],
        },
    }
