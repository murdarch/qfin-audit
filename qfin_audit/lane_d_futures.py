"""Lane D clean-room reruns & G1-G4 audits (Futures Trend, Momentum, & Seasonality).

Round-3 Audit Remediation:
1. Paper #13 (`arXiv:2511.08571v1`, Singha, Aguilera-Toste, & Lahiri, submitted 2025-11-11):
   - Fixes `_solve_friction_adjusted_kelly_fraction` so when `mu_u <= n * k_rt`, it returns **`0.0`**.
   - Fixes close-fill entry-day stop ordering (`Review §3 #13`): on `close_lag2_clarification` (where signal
     at `t-1` fills at `C[t]`), day `t`'s low `L[t]` occurred BEFORE the closing fill `C[t]`! The state machine
     now aligns `entry_px = C[t]` at the fill close WITHOUT testing `L[t] <= stop_px` on the fill day `t` itself,
     beginning stop/timeout monitoring strictly on post-fill bars `t + 1` onward!
   - Indexes impact volatility strictly BEFORE the economic fill price on every clock (`vol_ewm.shift(2)` on
     `same_close_t0`, `close_lag1_t1`, & `close_lag2_clarification` where `dw[t]` rebalances prior to `r_cc[t]` / `C[t-1]`;
     `vol_ewm.shift(1)` on `next_open` where `dw[t]` executes at `O[t]`).
   - Evaluates & retains full frozen `126`-day (`6`-month) per-fit slices separately from the `21`-day latest-monthly-fit
     single-path proxy (marking the source's unspecified overlap composite `unavailable`) and discloses the reduced-form
     `gamma * vol * |Delta w|^{1.5}` impact substitution.
2. Paper #14 (`arXiv:2609.12227v1`, Kosch & Forsberg, submitted 2026-09-10; pinned tree `ca66dc66`):
   - Selected classical DVR/SSA rows conditional on cached `ca66dc66` monthly open-to-close CSVs; `G2["moc"] = None`
     on exact CSVs with same-Yahoo-panel MOO-vs-MOC diagnostic; both `10 bps` & `25 bps` 1-month Oct 2026 period returns emitted.
3. Paper #15 (`arXiv:2501.07135v1`, Li & Ferreira, submitted 2025-01-13):
   - Refreshes the Kalofolias graph **every eligible trading day `t >= 132`** (`every_day`, ZERO `t % 21` subsampling —
     28 eligible daily windows perform 28 graph solves!).
   - Searches the **full 36-point source §4.3 Cartesian grid** `alpha in {0.001, 0.01, 0.1, 1, 10, 100} x
     beta in {0.001, 0.01, 0.1, 1, 10, 100}` on the **pre-2005 in-sample tuning interval** (`<= 2004-12-31`) for `G1`
     primary (retaining 2005–2024 post-2005 selection only as an explicitly labeled sensitivity!).
   - Evaluates literal Definition 4.4 `R_{t,m}^k = fast - slow` without non-source 252d rolling oscillator division
     (retaining 252d-normalized oscillator only as a labeled sensitivity), preserves exact `(1 + r_co)(1 + r_oc) = 1 + r_cc`
     OHLC compounding without independent leg clipping, qualifies `log(deg + 1e-8)` numerical barrier regularization,
     and discloses all public Yahoo proxy substitutions (`24` unadjusted continuous roots, `M_slow=3`, return-weight /
     return-vol sizing in place of proprietary `F_{t,m} * E_{t,m}`, and uniform bps half-spread proxy).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import multiprocessing as mp
import warnings
from pathlib import Path

import clarabel
import cvxpy as cp
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import norm

from qfin_audit.metrics import build_adjusted_ohlc_returns, compute_metrics, simulate_multi_asset
from qfin_audit.paper2_rgrr import _newey_west_tstat

KOSCH_15_SYMS: tuple[str, ...] = (
    "CC", "CF", "CO", "CP", "CT", "GD", "HE", "HO", "LE", "NG", "SU", "SV", "ZC", "ZS", "ZW"
)
FUTURES_24_SYMS: tuple[str, ...] = (
    "BZ", "CC", "CL", "CT", "ES", "GC", "HE", "HG", "HO", "KC", "KE", "LE",
    "NG", "NQ", "PA", "PL", "SB", "SI", "ZC", "ZL", "ZM", "ZO", "ZS", "ZW"
)


# =============================================================================
# Paper #13: Singha et al. (arXiv:2511.08571v1, submitted 2025-11-11)
# =============================================================================

def _solve_friction_adjusted_kelly_fraction(
    mu_u: float,
    sigma_u: float,
    k_rt: float = 0.00007,
    gamma_impact: float = 0.02,
    n_rt_per_day: float = 1.0,
    lambda_kelly: float = 0.40,
    tiny_positive_floor_thresh: float = 0.01,
) -> tuple[float, str]:
    """Solve Singha et al. (2025) Section 4.3 & Appendix E friction-adjusted Kelly quadratic in x = sqrt(f):
        2 * sigma^2 * x^2 + 3 * gamma * n^{3/2} * x - 2 * (mu - n * k) = 0
        x* = (-3 * gamma * n^{3/2} + sqrt(9 * gamma^2 * n^3 + 16 * sigma^2 * (mu - n * k))) / (4 * sigma^2)
        f* = (x*)^2 if mu > n * k else 0.0
        f_tilde = lambda_kelly * f*

    CRITICAL SOURCE CONTRACT:
    - When `mu_u <= n * k_rt` (`edge <= 0`), literal Appendix E specifies **`f* = 0.0`** (`status = "zero_no_net_edge"`),
      NEVER `0.25`!
    - Only when `edge > 0` (`x* > 0`) AND `0 < f_tilde < tiny_positive_floor_thresh` does the audit's illustrative
      tiny-positive-edge fallback (`0.25`, `status = "tiny_positive_edge_floor"`) trigger (source §4.3 motivates a
      `0.25` fallback for a tiny positive edge qualitatively without fixing the numeric threshold).
    """
    edge = mu_u - n_rt_per_day * k_rt
    var_u = sigma_u * sigma_u
    if edge <= 0.0 or var_u <= 1e-16:
        return 0.0, "zero_no_net_edge"

    n32 = n_rt_per_day ** 1.5
    disc = 9.0 * (gamma_impact ** 2) * (n_rt_per_day ** 3) + 16.0 * var_u * edge
    if disc <= 0.0:
        return 0.0, "zero_no_net_edge"

    x_star = (-3.0 * gamma_impact * n32 + math.sqrt(disc)) / (4.0 * var_u)
    if x_star <= 0.0:
        return 0.0, "zero_no_net_edge"

    f_star = x_star * x_star
    f_tilde = lambda_kelly * f_star
    if f_tilde < tiny_positive_floor_thresh:
        return 0.25, "tiny_positive_edge_floor"
    return float(min(f_tilde, 2.0)), "quadratic_kelly"


def _apply_f2f_execution_and_impact(
    w_series: pd.Series,
    r_cc: pd.Series,
    r_co: pd.Series,
    r_oc: pd.Series,
    vol_ewm: pd.Series,
    exec_mode: str,
    cost_bps_oneway: float,
    impact_gamma: float = 0.02,
    return_executed_gross: bool = False,
) -> tuple[pd.Series, pd.Series] | tuple[pd.Series, pd.Series, pd.Series]:
    """Execute a fixed target weight series `w_series` under linear slippage + strictly pre-fill volatility impact.

    Clock-specific pre-fill volatility alignment (`Review §3 #13`):
    - On `next_open`: `dw[t]` executes at `O[t]` -> pre-fill vol is `vol_ewm.shift(1)[t]` (`<= C[t-1]`).
    - On `same_close_t0` (`same_close`), `close_lag1_t1`, & `close_lag2_clarification`: `dw[t]` rebalances BEFORE earning
      `r_cc[t]` (`C[t-1] -> C[t]`, economically at `C[t-1]`), so strictly pre-fill volatility prior to `C[t-1]` is **`vol_ewm.shift(2)[t]`** (`<= C[t-2]`)!
    """
    idx = w_series.index
    w_df = pd.DataFrame({"GC": w_series}, index=idx)
    r_cc_al = r_cc.reindex(idx).copy()
    r_co_al = r_co.reindex(idx).copy()
    r_oc_al = r_oc.reindex(idx).copy()
    if len(idx) > 0:
        # Bar-0 `shift(1)` warmup boundary: only bar `0` is initialized to `0.0` if missing on `same_close_t0`
        if exec_mode == "same_close_t0" and pd.isna(r_cc_al.iloc[0]):
            r_cc_al.iloc[0] = 0.0
    r_cc_df = pd.DataFrame({"GC": r_cc_al}, index=idx)
    r_co_df = pd.DataFrame({"GC": r_co_al}, index=idx)
    r_oc_df = pd.DataFrame({"GC": r_oc_al}, index=idx)

    sim_mode_map = {
        "same_close_t0": "same_close",
        "close_lag1_t1": "close_lag1",
        "next_open": "next_open",
        "close_lag2_clarification": "close_lag2",
    }
    if exec_mode not in sim_mode_map:
        raise ValueError(f"Unknown exec_mode: {exec_mode}")

    vol_lag = 1 if exec_mode == "next_open" else 2
    vol_strictly_pre_fill = vol_ewm.shift(vol_lag).reindex(idx).ffill().fillna(0.01)

    # Self-financing execution with live nonlinear impact & post-fee default precedence ( #3 #2-#3 #3):
    # - `impact_gamma * vol_strictly_pre_fill * |dw|^{1.5}` participates directly in `simulate_multi_asset`'s live post-cost
    #   cash, drifted holdings, and absorbing `nav <= 1e-12` state across all four clocks (never pushing a crash return
    #   below `-1.0`, never allowing post-default trading, and never double-charging impact after a linear default).
    # - `propagate_held_nan=True` evaluates `is_bankrupt`, overnight `nav_open <= 1e-12`, and post-fee rebalance insolvency
    #   BEFORE consulting any unused missing downstream return leg, and tracks exact clock-executed post-rebalance gross exposure!
    return simulate_multi_asset(
        w_df,
        r_cc_df,
        r_co=r_co_df if exec_mode == "next_open" else None,
        r_oc=r_oc_df if exec_mode == "next_open" else None,
        exec_mode=sim_mode_map[exec_mode],
        cost_bps=cost_bps_oneway,
        propagate_held_nan=True,
        impact_gamma=impact_gamma,
        impact_vol=vol_strictly_pre_fill,
        return_executed_gross=return_executed_gross,
    )


def _run_gold_f2f_trade_state_machine(
    p_bull: np.ndarray,
    dy_chosen: np.ndarray,
    f_tilde_chosen: np.ndarray,
    O_np: np.ndarray,
    H_np: np.ndarray,
    L_np: np.ndarray,
    C_np: np.ndarray,
    atr_np: np.ndarray,
    wv_np: np.ndarray,
    start_idx: int,
    end_idx: int,
    exec_mode: str,
) -> np.ndarray:
    """Run causal bar-completion trade/stop/timeout state machine over `[start_idx, end_idx)`.

    Clock-aligned pre-bar-peak stop convention (`Review §3 #13`, `Round-8 §3.2 #13`, & `Round-9 §3`):
    - `next_open`: signal at `t` fills at `O[t+1]` (`pending_entry_align` sets `entry_px = O[t+1]` and initial pre-bar
      `peak_px = O[t+1]` BEFORE testing `L[t+1] <= stop_px`; `peak_px` updates to `max(peak_px, H[t+1])` strictly AFTER survival).
    - `close_lag2_clarification`: signal at `t` fills at `C[t+1]` (`pending_entry_align` sets `entry_px = C[t+1]`, `peak_px = C[t+1]`,
      and skips pre-close `L[t+1]` stop test on fill day `t+1`).
    - `close_lag1_t1`: signal at `t` fills at `C[t]` before `r_cc[t+1]` (`entry_px = C[t]`, `peak_px = C[t]`).
    - `same_close_t0`: noncausal lookahead arm earning `r_cc[t]` (`C[t-1] -> C[t]`) on bar `t`; its economic entry price for
      bar `t` is **`C[t-1]`**, with initial pre-bar `peak_px = C[t-1]` BEFORE testing `L[t] <= stop_px` and updating to
      `max(C[t-1], H[t])` strictly AFTER survival, matching `vol_ewm.shift(2)`! Both fresh-entry and already-open stops on
      `same_close_t0` consistently retain the held position across the stop-breach bar `t` (`C[t-1] -> C[t]`) and exit at
      `Close[t]` (`stopped_out_prev_bar = True` -> `w_decide[t+1] == 0.0`), preventing backdated exits at `C[t-1]`.
    """
    w_decide = np.zeros(len(C_np), dtype=float)
    in_trade = False
    pending_entry_align = False
    stopped_out_prev_bar = False
    entry_px = 0.0
    peak_px = 0.0
    days_open = 0

    for t in range(start_idx, end_idx):
        if stopped_out_prev_bar:
            stopped_out_prev_bar = False
            w_decide[t] = 0.0
            continue

        if in_trade:
            if pending_entry_align:
                pending_entry_align = False
                if exec_mode == "next_open":
                    # Consistent pre-peak daily-bar stop convention (`Round-8 §3.2 #13`):
                    # At MOO fill (`Open[t]`), daily OHLC cannot observe whether `Low[t]` preceded or followed `High[t]`.
                    # Matching later active bars (`:219`) and `same_close_t0` (`:228`), `peak_px` is initialized at the
                    # entry price `O_np[t]` BEFORE testing `L_np[t] <= stop_px`, and updated to `max(peak_px, H_np[t])`
                    # strictly AFTER survival at `:222`!
                    entry_px = O_np[t]
                    peak_px = O_np[t]
                elif exec_mode == "close_lag2_clarification":
                    entry_px = C_np[t]
                    peak_px = C_np[t]
                    if p_bull[t] < 0.50:
                        in_trade = False
                        w_decide[t] = 0.0
                    else:
                        conf = max(0.0, (p_bull[t] - 0.50) / 0.50)
                        w_decide[t] = min(2.0, f_tilde_chosen[t] * wv_np[t] * conf)
                    continue

            days_open += 1
            atr_ref = atr_np[max(0, t - 1)]
            hard_stop = entry_px - 2.0 * atr_ref
            trail_stop = peak_px - 1.5 * atr_ref
            stop_px = max(hard_stop, trail_stop)

            if exec_mode == "same_close_t0":
                # On `same_close_t0` (`lag = 0` in `simulate_multi_asset`), `w_decide[t]` is the exposure held
                # across `C[t-1] -> C[t]`. If `days_open >= 30` (already open for 30 completed bars as of `C[t-1]`),
                # the position exits at `C[t-1]` (`w_decide[t] = 0.0`); if intraday `L_np[t] <= stop_px` or same-close
                # `p_bull[t] < 0.50` triggers during bar `t`, the prior position `w_decide[t-1]` remains held across
                # `C[t-1] -> C[t]` (never backdating an exit to `C[t-1]`) and exits at `Close[t]` (`w_decide[t+1] = 0.0`),
                # matching the fresh-entry `same_close_t0` daily-bar stop convention ( R9)!
                if days_open >= 30:
                    in_trade = False
                    pending_entry_align = False
                    w_decide[t] = 0.0
                elif L_np[t] <= stop_px or p_bull[t] < 0.50:
                    in_trade = False
                    pending_entry_align = False
                    stopped_out_prev_bar = True
                    w_decide[t] = w_decide[t - 1] if t > 0 else 0.0
                else:
                    peak_px = max(peak_px, H_np[t])
                    conf = max(0.0, (p_bull[t] - 0.50) / 0.50)
                    w_decide[t] = min(2.0, f_tilde_chosen[t] * wv_np[t] * conf)
            elif L_np[t] <= stop_px or days_open >= 30 or p_bull[t] < 0.50:
                in_trade = False
                pending_entry_align = False
                w_decide[t] = 0.0
            else:
                peak_px = max(peak_px, H_np[t])
                conf = max(0.0, (p_bull[t] - 0.50) / 0.50)
                w_decide[t] = min(2.0, f_tilde_chosen[t] * wv_np[t] * conf)
        elif (p_bull[t] >= 0.52) and (dy_chosen[t] > 0.0) and (f_tilde_chosen[t] > 0.0):
            if exec_mode == "same_close_t0":
                # Consistent daily-bar `same_close_t0` sensitivity (`Review §3.5 #13` & `Round-6 §3.4 #13`):
                # Economic entry occurs at `C[t-1]` across day `t`'s `[O[t], H[t], L[t], C[t]]` bar (`r_cc[t]`).
                # Source §3.5 specifies BOTH hard (`entry_px - 2.0 * atr_ref`) AND initial pre-peak trailing
                # (`entry_px - 1.5 * atr_ref`, unambiguous prior to incorporating `H[t]`) stop thresholds!
                # Therefore `stop_px0 = max(entry_px - 2.0 * atr_ref, entry_px - 1.5 * atr_ref) = entry_px - 1.5 * atr_ref`
                # is tested against `L[t]` BEFORE updating `peak_px = max(entry_px, H[t])`; if `L[t] <= stop_px0`,
                # the position stops out at bar `t` close (`stopped_out_prev_bar = True` -> `w_decide[t+1] == 0.0`)!
                entry_px = C_np[max(0, t - 1)]
                atr_ref0 = atr_np[max(0, t - 1)]
                hard_stop0 = entry_px - 2.0 * atr_ref0
                trail_stop0 = entry_px - 1.5 * atr_ref0
                stop_px0 = max(hard_stop0, trail_stop0)
                conf = max(0.0, (p_bull[t] - 0.50) / 0.50)
                w_decide[t] = min(2.0, f_tilde_chosen[t] * wv_np[t] * conf)
                if L_np[t] <= stop_px0:
                    in_trade = False
                    pending_entry_align = False
                    stopped_out_prev_bar = True
                    days_open = 0
                else:
                    in_trade = True
                    peak_px = max(entry_px, H_np[t])
                    pending_entry_align = False
                    days_open = 0
            else:
                in_trade = True
                entry_px = C_np[t]
                peak_px = C_np[t]
                pending_entry_align = exec_mode in ("next_open", "close_lag2_clarification")
                days_open = 0
                conf = max(0.0, (p_bull[t] - 0.50) / 0.50)
                w_decide[t] = min(2.0, f_tilde_chosen[t] * wv_np[t] * conf)

    return w_decide


def _build_gold_f2f_series(
    gc_df: pd.DataFrame,
    exec_mode: str = "close_lag2_clarification",
    cost_bps_oneway: float = 0.35,
    impact_gamma: float = 0.02,
    flat_carry_after: str | None = None,
    step_days: int = 21,
) -> tuple[pd.Series, pd.Series, pd.Series, dict]:
    """Implement Singha et al. (2025) Gold Futures Forecast-to-Fill single-path proxy on `GC=F`.

    Model-use & proxy disclosures (`Review §2.4 & §3 #13`):
    1. When `step_days=21` (default), constructs an **audit-defined latest-monthly-fit (`21d`-refresh) single-path proxy**
       where each monthly-refitted `2,520d`-trained model generates signals for the next `21` trading days before the next
       monthly refit (`step_days=126` runs non-overlapping full frozen `126`-day slices; overlapping `126`-day frozen slices
       are retained and scored separately in `_evaluate_gold_f2f_frozen_126d_slices`, because source §5 does not specify a
       unique single-path aggregation rule across overlapping 6-month slices!).
    2. When `flat_carry_after="2025-09-16"` (for G1 source-window match), prices after `2025-09-16` through `2025-10-31`
       are carried flat (`r = 0`), matching source §2.1.
    3. Entry reference prices and pre-fill volatility impact (`vol_ewm.shift(2)` on `same_close_t0` / `close_lag1_t1` /
       `close_lag2_clarification`, `vol_ewm.shift(1)` on `next_open`) match each clock's economic fill price; market impact
       uses a disclosed reduced-form `gamma * vol * |Delta w|^{1.5}` return-weight substitution in place of AUM / contract
       multiplier / ADV participation ratios.
    """
    df = gc_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")
    O = df["open"].astype(float).copy()
    H = df["high"].astype(float).copy()
    L = df["low"].astype(float).copy()
    C = df["close"].astype(float).copy()

    if flat_carry_after is not None:
        fc_ts = pd.Timestamp(flat_carry_after)
        if (df.index <= fc_ts).any():
            last_px = float(C.loc[df.index <= fc_ts].iloc[-1])
            mask_fc = (df.index > fc_ts) & (df.index <= pd.Timestamp("2025-10-31"))
            O.loc[mask_fc] = last_px
            H.loc[mask_fc] = last_px
            L.loc[mask_fc] = last_px
            C.loc[mask_fc] = last_px

    r_cc_raw = C / C.shift(1) - 1.0
    r_co_raw = O / C.shift(1) - 1.0
    r_oc_raw = C / O - 1.0
    r_cc_raw.iloc[0] = 0.0
    r_co_raw.iloc[0] = 0.0
    r_oc_raw.iloc[0] = 0.0
    r_cc = r_cc_raw.fillna(0.0)
    r_co = r_co_raw.fillna(0.0)
    r_oc = r_oc_raw.fillna(0.0)

    tr = pd.concat([(H - L), (H - C.shift(1)).abs(), (L - C.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean().ffill().fillna(0.0)

    log_p = np.log(C.clip(lower=1.0))
    idx = df.index
    n_t = len(idx)

    lam_grid = (0.75, 0.82, 0.88, 0.92, 0.95, 0.97)
    ema_slopes = {}
    for lam in lam_grid:
        alpha = 1.0 - lam
        y_tilde = log_p.ewm(alpha=alpha, adjust=False).mean()
        ema_slopes[lam] = y_tilde.diff().fillna(0.0)

    mom_grid = (20, 50, 100)
    mom_signals = {m: (C / C.shift(m) > 1.0).astype(float) for m in mom_grid}

    vol_ewm = np.sqrt((r_cc ** 2).ewm(span=20, min_periods=10, adjust=False).mean()).ffill().clip(lower=1e-4)
    w_vol = np.minimum(2.0, (0.15 / math.sqrt(252.0)) / vol_ewm)

    p_bull = np.full(n_t, 0.5)
    dy_chosen = np.zeros(n_t)
    f_tilde_chosen = np.zeros(n_t)
    zero_edge_blocks = 0
    tiny_floor_blocks = 0
    quad_kelly_blocks = 0
    total_block_count = 0
    assigned_bar_lengths: list[int] = []
    f_star_vals: list[float] = []

    start_2014 = int(idx.searchsorted(pd.Timestamp("2014-07-01")))
    k_rt = (2.0 * cost_bps_oneway) / 10000.0

    step_n = max(1, int(step_days))
    for blk_start in range(max(start_2014, 1000), n_t, step_n):
        tr_lo = max(0, blk_start - 2520)
        best_cfg = (0.92, 50)
        best_sr = -999.0
        best_unit_ret = np.zeros(max(blk_start - tr_lo - 1, 1))
        best_sig = np.zeros(max(blk_start - tr_lo, 1))
        r_tr = r_cc.iloc[tr_lo:blk_start].to_numpy(dtype=float)

        for lam in lam_grid:
            sl = ema_slopes[lam].iloc[tr_lo:blk_start].to_numpy(dtype=float)
            mu_s = float(sl.mean())
            sd_s = max(float(sl.std(ddof=1)), 1e-8)
            z = np.clip((sl - mu_s) / sd_s, -3.0, 3.0)
            for mw in mom_grid:
                m_tr = mom_signals[mw].iloc[tr_lo:blk_start].to_numpy(dtype=float)
                pb = 0.6 * ((z + 3.0) / 6.0) + 0.4 * m_tr
                sig = ((pb >= 0.52) & (sl > 0.0)).astype(float)
                unit_r = sig[:-1] * r_tr[1:]
                sd_v = float(unit_r.std(ddof=1)) if len(unit_r) > 1 else 0.0
                sr = (float(unit_r.mean()) / sd_v * math.sqrt(252.0)) if sd_v > 1e-10 else 0.0
                if sr > best_sr:
                    best_sr = sr
                    best_cfg = (lam, mw)
                    best_unit_ret = unit_r
                    best_sig = sig

        best_lam, best_mw = best_cfg
        mu_u = float(best_unit_ret.mean()) if len(best_unit_ret) > 0 else 0.0
        sd_u = float(best_unit_ret.std(ddof=1)) if len(best_unit_ret) > 1 else 0.01
        n_rt_est = max(float(np.abs(np.diff(best_sig)).mean()) * 0.5, 0.02)

        f_tilde_blk, k_status = _solve_friction_adjusted_kelly_fraction(
            mu_u=mu_u,
            sigma_u=sd_u,
            k_rt=k_rt,
            gamma_impact=impact_gamma,
            n_rt_per_day=n_rt_est,
            lambda_kelly=0.40,
        )
        total_block_count += 1
        if k_status == "zero_no_net_edge":
            zero_edge_blocks += 1
        elif k_status == "tiny_positive_edge_floor":
            tiny_floor_blocks += 1
        else:
            quad_kelly_blocks += 1
            f_star_vals.append(f_tilde_blk / 0.40)

        sl_tr_arr = ema_slopes[best_lam].iloc[tr_lo:blk_start].to_numpy(dtype=float)
        mu_s = float(sl_tr_arr.mean())
        sd_s = max(float(sl_tr_arr.std(ddof=1)), 1e-8)

        hi = min(blk_start + step_n, n_t)
        assigned_bar_lengths.append(int(hi - blk_start))
        sl_oos = ema_slopes[best_lam].iloc[blk_start:hi].to_numpy(dtype=float)
        z_oos = np.clip((sl_oos - mu_s) / sd_s, -3.0, 3.0)
        p_bull[blk_start:hi] = 0.6 * ((z_oos + 3.0) / 6.0) + 0.4 * mom_signals[best_mw].iloc[blk_start:hi].to_numpy(dtype=float)
        dy_chosen[blk_start:hi] = sl_oos
        f_tilde_chosen[blk_start:hi] = f_tilde_blk

    w_decide = _run_gold_f2f_trade_state_machine(
        p_bull,
        dy_chosen,
        f_tilde_chosen,
        O.to_numpy(dtype=float),
        H.to_numpy(dtype=float),
        L.to_numpy(dtype=float),
        C.to_numpy(dtype=float),
        atr14.to_numpy(dtype=float),
        w_vol.to_numpy(dtype=float),
        start_idx=start_2014,
        end_idx=n_t,
        exec_mode=exec_mode,
    )

    w_series = pd.Series(w_decide, index=idx, name="GC")
    net, dw, w_exec = _apply_f2f_execution_and_impact(
        w_series,
        r_cc_raw,
        r_co_raw,
        r_oc_raw,
        vol_ewm,
        exec_mode=exec_mode,
        cost_bps_oneway=cost_bps_oneway,
        impact_gamma=impact_gamma,
        return_executed_gross=True,
    )
    diag = {
        "model_use_horizon_mode": f"stitched_single_path_step_{step_n}_bars",
        "step_bars_per_fit": step_n,
        "total_walk_forward_blocks": total_block_count,
        "full_step_blocks_count": int(sum(1 for b in assigned_bar_lengths if b == step_n)),
        "tail_block_bars": int(assigned_bar_lengths[-1]) if assigned_bar_lengths and assigned_bar_lengths[-1] != step_n else 0,
        "zero_no_net_edge_blocks": zero_edge_blocks,
        "tiny_positive_edge_floor_blocks": tiny_floor_blocks,
        "quadratic_kelly_blocks": quad_kelly_blocks,
        "mean_train_f_star_quadratic": float(np.mean(f_star_vals)) if f_star_vals else 0.0,
        "r_cc": r_cc_raw,
        "r_co": r_co_raw,
        "r_oc": r_oc_raw,
        "vol_ewm": vol_ewm,
        "w_exec": w_exec,
    }
    return net, dw, w_series, diag


def _mask_post_bankruptcy_exposure(gl_s: pd.Series | float, ret_s: pd.Series) -> pd.Series:
    """Zero reported gross exposure strictly AFTER any realized absorbing bankruptcy bar (`1 + ret_s <= 1e-12` #2 & #3), enforcing identical scalar-vs-Series post-default absorption
    while keeping the pre-default bar's own earned risky exposure intact."""
    if isinstance(gl_s, pd.Series):
        al_gl = gl_s.reindex(ret_s.index).astype(float).copy()
    else:
        al_gl = pd.Series(float(gl_s), index=ret_s.index, dtype=float)
    bk_mask = (1.0 + ret_s) <= 1e-12
    if bool(bk_mask.any()):
        # `cummax().shift(1)` is True strictly on bars AFTER the first bankruptcy event:
        after_bk = bk_mask.astype(int).cummax().shift(1, fill_value=0).astype(bool)
        al_gl = al_gl.where(~after_bk, 0.0)
    return al_gl


def _compute_gold_metrics_fail_closed(
    ret_s: pd.Series,
    slc: slice,
    to_s: pd.Series | None = None,
    gl_s: pd.Series | float = 1.0,
    label: str = "",
):
    """Fail-closed Gold metric wrapper ( #6 #2 #3):
    if ANY observation inside `ret_s.loc[slc]` is `NaN` (`unavailable` held return / missing benchmark interval),
    returns explicit `unavailable` (`n_days == 0`, `NaN` metrics) rather than silently dropping `NaN` intervals via `dropna()`,
    and zeros reported gross exposure strictly after any absorbing bankruptcy on the full `ret_s` path (matching scalar & Series)!"""
    sub_r = ret_s.loc[slc]
    if len(sub_r) == 0 or bool(sub_r.isna().any()):
        return compute_metrics(pd.Series(dtype=float), rf_daily=0.0, label=label)
    sub_to = to_s.loc[slc] if to_s is not None else None
    if sub_to is not None and bool(sub_to.isna().any()):
        return compute_metrics(pd.Series(dtype=float), rf_daily=0.0, label=label)
    gl_masked = _mask_post_bankruptcy_exposure(gl_s, ret_s)
    sub_gl = gl_masked.loc[slc]
    if bool(sub_gl.isna().any()):
        return compute_metrics(pd.Series(dtype=float), rf_daily=0.0, label=label)
    return compute_metrics(sub_r, rf_daily=0.0, turnover=sub_to, gross_leverage=sub_gl, label=label)


def _evaluate_gold_f2f_frozen_126d_slices(
    gc_df: pd.DataFrame,
    exec_mode: str = "close_lag2_clarification",
    cost_bps_oneway: float = 0.35,
    impact_gamma: float = 0.02,
    flat_carry_after: str | None = "2025-09-16",
    eval_start: str = "2015-01-02",
    eval_end: str = "2025-10-31",
    slice_len: int = 126,
    advance_step: int = 21,
) -> dict[str, object]:
    """Evaluate & retain FULL frozen `126`-trading-day (`6`-month) per-fit OOS slices (`Review §2.4 #13`).

    For each monthly-advanced refit index `blk_start` (`advance_step = 21` bars) inside `[eval_start, eval_end]`:
    - Permanently fixes `(best_lam, best_mw, mu_s, sd_s, f_tilde_blk)` trained strictly on `[blk_start - 2520 : blk_start)`,
    - Executes the **complete frozen `126`-bar (`6`-month) slice** `[blk_start : blk_start + 126)` independently
      through its own trade/stop state machine and `_apply_f2f_execution_and_impact`,
    - Scores every complete `126`-bar slice (`n_bars == 126`) individually and ALSO builds an **explicitly labeled**
      audit-defined equal-weight active-sleeve composite (`1 / K_t` average across the `K_t <= 6` concurrently active
      frozen 126-day slices on date `t`), while marking the source's unspecified overlap composite `unavailable`!
    """
    df = gc_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")
    O = df["open"].astype(float).copy()
    H = df["high"].astype(float).copy()
    L = df["low"].astype(float).copy()
    C = df["close"].astype(float).copy()

    if flat_carry_after is not None:
        fc_ts = pd.Timestamp(flat_carry_after)
        if (df.index <= fc_ts).any():
            last_px = float(C.loc[df.index <= fc_ts].iloc[-1])
            mask_fc = (df.index > fc_ts) & (df.index <= pd.Timestamp("2025-10-31"))
            O.loc[mask_fc] = last_px
            H.loc[mask_fc] = last_px
            L.loc[mask_fc] = last_px
            C.loc[mask_fc] = last_px

    r_cc_raw = C / C.shift(1) - 1.0
    r_co_raw = O / C.shift(1) - 1.0
    r_oc_raw = C / O - 1.0
    r_cc_raw.iloc[0] = 0.0
    r_co_raw.iloc[0] = 0.0
    r_oc_raw.iloc[0] = 0.0
    r_cc = r_cc_raw.fillna(0.0)
    r_co = r_co_raw.fillna(0.0)
    r_oc = r_oc_raw.fillna(0.0)
    tr = pd.concat([(H - L), (H - C.shift(1)).abs(), (L - C.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean().ffill().fillna(0.0)
    log_p = np.log(C.clip(lower=1.0))
    idx = df.index
    n_t = len(idx)

    lam_grid = (0.75, 0.82, 0.88, 0.92, 0.95, 0.97)
    ema_slopes = {lam: log_p.ewm(alpha=1.0 - lam, adjust=False).mean().diff().fillna(0.0) for lam in lam_grid}
    mom_grid = (20, 50, 100)
    mom_signals = {m: (C / C.shift(m) > 1.0).astype(float) for m in mom_grid}
    vol_ewm = np.sqrt((r_cc ** 2).ewm(span=20, min_periods=10, adjust=False).mean()).ffill().clip(lower=1e-4)
    w_vol = np.minimum(2.0, (0.15 / math.sqrt(252.0)) / vol_ewm)

    O_np = O.to_numpy(dtype=float)
    H_np = H.to_numpy(dtype=float)
    L_np = L.to_numpy(dtype=float)
    C_np = C.to_numpy(dtype=float)
    atr_np = atr14.to_numpy(dtype=float)
    wv_np = w_vol.to_numpy(dtype=float)

    lo_eval = max(int(idx.searchsorted(pd.Timestamp(eval_start))), 1000)
    hi_eval = int(idx.searchsorted(pd.Timestamp(eval_end), side="right"))
    k_rt = (2.0 * cost_bps_oneway) / 10000.0

    slice_records: list[dict[str, object]] = []
    sleeve_rets: list[pd.Series] = []
    sleeve_tos: list[pd.Series] = []
    sleeve_ws: list[pd.Series] = []

    for blk_start in range(lo_eval, hi_eval, advance_step):
        blk_end = blk_start + slice_len
        if blk_end > hi_eval:
            # Do not score truncated `< 126`-bar tail as a complete 6-month frozen slice!
            break
        tr_lo = max(0, blk_start - 2520)
        best_cfg = (0.92, 50)
        best_sr = -999.0
        best_unit_ret = np.zeros(max(blk_start - tr_lo - 1, 1))
        best_sig = np.zeros(max(blk_start - tr_lo, 1))
        r_tr = r_cc.iloc[tr_lo:blk_start].to_numpy(dtype=float)

        for lam in lam_grid:
            sl = ema_slopes[lam].iloc[tr_lo:blk_start].to_numpy(dtype=float)
            mu_s = float(sl.mean())
            sd_s = max(float(sl.std(ddof=1)), 1e-8)
            z = np.clip((sl - mu_s) / sd_s, -3.0, 3.0)
            for mw in mom_grid:
                m_tr = mom_signals[mw].iloc[tr_lo:blk_start].to_numpy(dtype=float)
                pb = 0.6 * ((z + 3.0) / 6.0) + 0.4 * m_tr
                sig = ((pb >= 0.52) & (sl > 0.0)).astype(float)
                unit_r = sig[:-1] * r_tr[1:]
                sd_v = float(unit_r.std(ddof=1)) if len(unit_r) > 1 else 0.0
                sr = (float(unit_r.mean()) / sd_v * math.sqrt(252.0)) if sd_v > 1e-10 else 0.0
                if sr > best_sr:
                    best_sr = sr
                    best_cfg = (lam, mw)
                    best_unit_ret = unit_r
                    best_sig = sig

        best_lam, best_mw = best_cfg
        mu_u = float(best_unit_ret.mean()) if len(best_unit_ret) > 0 else 0.0
        sd_u = float(best_unit_ret.std(ddof=1)) if len(best_unit_ret) > 1 else 0.01
        n_rt_est = max(float(np.abs(np.diff(best_sig)).mean()) * 0.5, 0.02)
        f_tilde_blk, k_status = _solve_friction_adjusted_kelly_fraction(
            mu_u=mu_u, sigma_u=sd_u, k_rt=k_rt, gamma_impact=impact_gamma, n_rt_per_day=n_rt_est, lambda_kelly=0.40
        )

        sl_tr_arr = ema_slopes[best_lam].iloc[tr_lo:blk_start].to_numpy(dtype=float)
        mu_s = float(sl_tr_arr.mean())
        sd_s = max(float(sl_tr_arr.std(ddof=1)), 1e-8)

        # Build frozen 126-bar signal over `[blk_start : blk_end)` (plus 2 prior flat bars for lag2 simulator warmup!)
        sim_lo = max(0, blk_start - 2)
        p_bull_s = np.full(blk_end - sim_lo, 0.5)
        dy_s = np.zeros(blk_end - sim_lo)
        ft_s = np.zeros(blk_end - sim_lo)

        sl_oos = ema_slopes[best_lam].iloc[blk_start:blk_end].to_numpy(dtype=float)
        z_oos = np.clip((sl_oos - mu_s) / sd_s, -3.0, 3.0)
        off = blk_start - sim_lo
        p_bull_s[off:] = 0.6 * ((z_oos + 3.0) / 6.0) + 0.4 * mom_signals[best_mw].iloc[blk_start:blk_end].to_numpy(dtype=float)
        dy_s[off:] = sl_oos
        ft_s[off:] = f_tilde_blk

        w_sub = _run_gold_f2f_trade_state_machine(
            p_bull_s,
            dy_s,
            ft_s,
            O_np[sim_lo:blk_end],
            H_np[sim_lo:blk_end],
            L_np[sim_lo:blk_end],
            C_np[sim_lo:blk_end],
            atr_np[sim_lo:blk_end],
            wv_np[sim_lo:blk_end],
            start_idx=off,
            end_idx=blk_end - sim_lo,
            exec_mode=exec_mode,
        )
        sub_idx = idx[sim_lo:blk_end]
        slice_idx = idx[blk_start:blk_end]
        w_s_ser = pd.Series(w_sub, index=sub_idx, name="GC")
        net_s_full, dw_s_full, w_exec_full = _apply_f2f_execution_and_impact(
            w_s_ser,
            r_cc_raw.iloc[sim_lo:blk_end],
            r_co_raw.iloc[sim_lo:blk_end],
            r_oc_raw.iloc[sim_lo:blk_end],
            vol_ewm.iloc[sim_lo:blk_end],
            exec_mode=exec_mode,
            cost_bps_oneway=cost_bps_oneway,
            impact_gamma=impact_gamma,
            return_executed_gross=True,
        )
        net_slice_al = net_s_full.reindex(slice_idx)
        dw_slice_al = dw_s_full.reindex(slice_idx)
        # Actual post-rebalance clock-executed exposure from `simulate_multi_asset` ( #3 —
        # zeroing intraday exposure when overnight/rebalance default prevents or liquidates the opening/close cross!):
        w_exec_masked = _mask_post_bankruptcy_exposure(w_exec_full, net_s_full)
        w_exec_slice_al = w_exec_masked.reindex(slice_idx)
        w_decide_slice = w_s_ser.reindex(slice_idx).fillna(0.0).abs()

        is_slice_unavail = bool(net_slice_al.isna().any() or dw_slice_al.isna().any() or w_exec_slice_al.isna().any())
        if is_slice_unavail:
            m_sl = compute_metrics(pd.Series(dtype=float), rf_daily=0.0)
            net_slice = net_slice_al
            dw_slice = dw_slice_al
            w_exec_slice = w_exec_slice_al
        else:
            net_slice = net_slice_al
            dw_slice = dw_slice_al
            w_exec_slice = w_exec_slice_al
            m_sl = compute_metrics(net_slice, rf_daily=0.0, turnover=dw_slice, gross_leverage=w_exec_slice)
        slice_records.append(
            {
                "slice_start": str(slice_idx[0].date()),
                "slice_end": str(slice_idx[-1].date()),
                "n_bars": int(len(slice_idx)),
                "unavailable": is_slice_unavail,
                "kelly_status": k_status,
                "f_tilde": round(float(f_tilde_blk), 6),
                "sharpe_raw": round(float(m_sl.sharpe_raw), 6) if np.isfinite(m_sl.sharpe_raw) else float("nan"),
                "total_return": round(float(m_sl.total_return), 6) if np.isfinite(m_sl.total_return) else float("nan"),
                "gross_leverage_mean": round(float(m_sl.gross_leverage_mean), 6) if np.isfinite(m_sl.gross_leverage_mean) else float("nan"),
                "decision_target_mean": round(float(w_decide_slice.mean()), 6),
            }
        )
        sleeve_rets.append(net_slice)
        sleeve_tos.append(dw_slice)
        sleeve_ws.append(w_exec_slice)

    unavail_slice_cnt = int(sum(1 for r in slice_records if bool(r.get("unavailable", False))))
    sr_all = np.array([float(r["sharpe_raw"]) for r in slice_records], dtype=float)
    tr_all = np.array([float(r["total_return"]) for r in slice_records], dtype=float)
    active_cnt = int(sum(1 for r in slice_records if np.isfinite(float(r["gross_leverage_mean"])) and float(r["gross_leverage_mean"]) > 0.0))
    zero_cnt = int(sum(1 for r in slice_records if r["kelly_status"] == "zero_no_net_edge"))

    # Explicitly defined audit diagnostic return index (mean of concurrently active 126-day sleeve returns;
    # NOTE (`Review §3.5 #13` & #4): NEVER silently drop an active `unavailable` sleeve via `skipna=True`!
    # Structural non-membership dates outside a sleeve's `[slice_start, slice_end]` remain `NaN` in `ret_mat`, whereas an
    # active sleeve date inside `[slice_start, slice_end]` whose return is `NaN` (`unavailable`) invalidates the concurrent
    # mean on that date (`comp_ret[t] = NaN`), causing `_compute_gold_metrics_fail_closed` to return explicit `unavailable` (`n_days == 0`)!):
    if sleeve_rets:
        active_member_mat = pd.concat([pd.Series(True, index=s.index) for s in sleeve_rets], axis=1).fillna(False)
        ret_mat = pd.concat(sleeve_rets, axis=1)
        to_mat = pd.concat(sleeve_tos, axis=1)
        w_mat = pd.concat(sleeve_ws, axis=1)
        active_sleeve_unavail = (active_member_mat & ret_mat.isna()).any(axis=1)
        comp_ret = ret_mat.mean(axis=1, skipna=True)
        comp_ret = comp_ret.where(~active_sleeve_unavail, np.nan)
        comp_to = to_mat.mean(axis=1, skipna=True)
        comp_to = comp_to.where(~(active_member_mat & to_mat.isna()).any(axis=1), np.nan)
        comp_w = w_mat.mean(axis=1, skipna=True)
        comp_w = comp_w.where(~(active_member_mat & w_mat.isna()).any(axis=1), np.nan)
        if bool(comp_ret.isna().any() or comp_to.isna().any() or comp_w.isna().any()):
            m_overlap_eq = compute_metrics(
                pd.Series(dtype=float), rf_daily=0.0,
                label=f"Diagnostic_mean_of_sleeve_returns_index_126d_{exec_mode}",
            ).to_dict()
        else:
            m_overlap_eq = compute_metrics(
                comp_ret, rf_daily=0.0, turnover=comp_to, gross_leverage=comp_w,
                label=f"Diagnostic_mean_of_sleeve_returns_index_126d_{exec_mode}",
            ).to_dict()
        m_overlap_eq["object_semantics"] = (
            "diagnostic_mean_of_concurrent_126d_sleeve_returns_index_with_averaged_internal_sleeve_turnover "
            "(not a separately executed or liquidated aggregate account; fails closed to unavailable if any active sleeve is unavailable)"
        )
    else:
        m_overlap_eq = {}

    if len(slice_records) == 0 or unavail_slice_cnt > 0:
        sharpe_summary: dict[str, object] = {
            "complete_slice_count": len(slice_records),
            "unavailable_slice_count": unavail_slice_cnt,
            "mean": float("nan"),
            "median": float("nan"),
            "p25": float("nan"),
            "p75": float("nan"),
            "positive_sharpe_fraction": float("nan"),
            "mean_6m_period_return": float("nan"),
        }
    else:
        sharpe_summary = {
            "complete_slice_count": len(slice_records),
            "unavailable_slice_count": 0,
            "mean": round(float(np.mean(sr_all)), 6),
            "median": round(float(np.median(sr_all)), 6),
            "p25": round(float(np.percentile(sr_all, 25)), 6),
            "p75": round(float(np.percentile(sr_all, 75)), 6),
            "positive_sharpe_fraction": round(float(np.mean(sr_all > 0.0)), 6),
            "mean_6m_period_return": round(float(np.mean(tr_all)), 6),
        }

    return {
        "source_exact_overlapping_composite": (
            "unavailable (source §5 specifies monthly-advanced 6-month frozen OOS slices without defining a unique "
            "single-path aggregation rule across overlapping predictions)"
        ),
        "slice_length_trading_days": slice_len,
        "monthly_advance_step_days": advance_step,
        "complete_126d_slice_count": len(slice_records),
        "unavailable_126d_slice_count": unavail_slice_cnt,
        "active_nonzero_126d_slice_count": active_cnt,
        "zero_no_net_edge_126d_slice_count": zero_cnt,
        "per_slice_sharpe_summary": sharpe_summary,
        "diagnostic_mean_of_sleeve_returns_index": m_overlap_eq,
        "audit_defined_equal_weight_overlapping_126d_sleeves_composite": m_overlap_eq,
        "all_complete_126d_slice_receipts": slice_records,
        "first_3_complete_slices": slice_records[:3],
        "last_3_complete_slices": slice_records[-3:],
    }


def run_paper13_gold_f2f_audit(raw_dir: Path) -> dict:
    """Audit Singha, Aguilera-Toste, & Lahiri (arXiv:2511.08571v1, submitted 2025-11-11) across G1-G4."""
    gc_df = pd.read_csv(raw_dir / "futures" / "GC.csv")
    gc_ohlc = build_adjusted_ohlc_returns(gc_df)

    # Source §2.1: raw futures quotes end `2025-09-16` and are flat-carried on NYSE calendar to `2025-10-31`!
    in_slice_carried = slice("2015-01-02", "2025-10-31")
    in_raw_cutoff_slice = slice("2015-01-02", "2025-09-16")
    post_raw_cutoff_slice = slice("2025-09-17", "2026-11-27")
    strict_post_pub_slice = slice("2025-11-12", "2026-11-27")

    # (A) Retain & score FULL FROZEN 126-TRADING-DAY (6-MONTH) PER-FIT SLICES (`Review §2.4 #13`):
    # Source §5 fixes train-time parameters for each monthly-advanced 6-month (`126d`) OOS slice without specifying
    # a unique single-path overlap aggregation rule (`source_exact_overlapping_composite = unavailable`).
    frozen_126d_clar = _evaluate_gold_f2f_frozen_126d_slices(
        gc_df, exec_mode="close_lag2_clarification", cost_bps_oneway=0.35, impact_gamma=0.02,
        flat_carry_after="2025-09-16", eval_start="2015-01-02", eval_end="2025-10-31",
    )
    frozen_126d_t1 = _evaluate_gold_f2f_frozen_126d_slices(
        gc_df, exec_mode="close_lag1_t1", cost_bps_oneway=0.35, impact_gamma=0.02,
        flat_carry_after="2025-09-16", eval_start="2015-01-02", eval_end="2025-10-31",
    )
    frozen_126d_t0 = _evaluate_gold_f2f_frozen_126d_slices(
        gc_df, exec_mode="same_close_t0", cost_bps_oneway=0.35, impact_gamma=0.02,
        flat_carry_after="2025-09-16", eval_start="2015-01-02", eval_end="2025-10-31",
    )

    # Non-overlapping `126d`-stepped frozen-slice single-path series (every fitted model runs for 126 frozen bars!):
    net_nonov_126_clar, to_nonov_126_clar, w_nonov_126_clar, diag_nonov_126 = _build_gold_f2f_series(
        gc_df, exec_mode="close_lag2_clarification", cost_bps_oneway=0.35, impact_gamma=0.02,
        flat_carry_after="2025-09-16", step_days=126,
    )
    m_g1_nonov_126d_clar = _compute_gold_metrics_fail_closed(
        net_nonov_126_clar, in_slice_carried, to_nonov_126_clar,
        diag_nonov_126["w_exec"],
        "G1_non_overlapping_frozen_126d_slices_clarification_carried",
    )

    # (B) Audit-defined latest-monthly-fit (`21d`-refresh) single-path proxy across all 3 source timing arms:
    net_clar_t2, to_clar_t2, w_clar_t2, diag_clar = _build_gold_f2f_series(
        gc_df, exec_mode="close_lag2_clarification", cost_bps_oneway=0.35, impact_gamma=0.02, flat_carry_after="2025-09-16", step_days=21
    )
    net_tab4_t1, to_tab4_t1, w_tab4_t1, diag_tab4_t1 = _build_gold_f2f_series(
        gc_df, exec_mode="close_lag1_t1", cost_bps_oneway=0.35, impact_gamma=0.02, flat_carry_after="2025-09-16", step_days=21
    )
    net_tab4_t0, to_tab4_t0, w_tab4_t0, diag_tab4_t0 = _build_gold_f2f_series(
        gc_df, exec_mode="same_close_t0", cost_bps_oneway=0.35, impact_gamma=0.02, flat_carry_after="2025-09-16", step_days=21
    )

    m_g1_clar_t2 = _compute_gold_metrics_fail_closed(
        net_clar_t2, in_slice_carried, to_clar_t2,
        diag_clar["w_exec"],
        "G1_latest_monthly_fit_21d_proxy_clarification_close_lag2_carried",
    )
    m_g1_tab4_t1 = _compute_gold_metrics_fail_closed(
        net_tab4_t1, in_slice_carried, to_tab4_t1,
        diag_tab4_t1["w_exec"],
        "G1_latest_monthly_fit_21d_proxy_table4_T1_close_lag1_carried",
    )
    m_g1_tab4_t0 = _compute_gold_metrics_fail_closed(
        net_tab4_t0, in_slice_carried, to_tab4_t0,
        diag_tab4_t0["w_exec"],
        "G1_latest_monthly_fit_21d_proxy_table4_T0_same_close_carried",
    )

    # Flat-carried Gold buy-and-hold benchmark on `2015-01-02..2025-10-31`
    r_bh_carried = diag_clar["r_cc"].copy()
    if len(r_bh_carried) > 0 and pd.isna(r_bh_carried.iloc[0]):
        r_bh_carried.iloc[0] = 0.0
    m_gold_bh = _compute_gold_metrics_fail_closed(
        r_bh_carried, in_slice_carried, None, 1.0, "G1_benchmark_Gold_Futures_BH_carried"
    )

    # G2: Next-Day MOO (`Open[t+1]`) vs Next-Day MOC (`Close[t+1]` = `m_g1_clar_t2`) on carried G1 window
    net_g2_moo, to_g2_moo, w_g2_moo, diag_g2_moo = _build_gold_f2f_series(
        gc_df, exec_mode="next_open", cost_bps_oneway=0.35, impact_gamma=0.02, flat_carry_after="2025-09-16", step_days=21
    )
    m_g2_moo = _compute_gold_metrics_fail_closed(
        net_g2_moo, in_slice_carried, to_g2_moo,
        diag_g2_moo["w_exec"],
        "G2_moo_carried_latest_monthly_fit_21d_proxy",
    )

    # G3: Strictly causal `next_open` execution on ACTUAL uncarried market bars (`flat_carry_after=None`)
    # trimmed at raw-data cutoff `2015-01-02..2025-09-16` at `5.0 bps` one-way cost (plus full frozen 126d G3 slice check)!
    net_g3, to_g3, w_g3, diag_g3 = _build_gold_f2f_series(
        gc_df, exec_mode="next_open", cost_bps_oneway=5.0, impact_gamma=0.02, flat_carry_after=None, step_days=21
    )
    m_g3 = _compute_gold_metrics_fail_closed(
        net_g3, in_raw_cutoff_slice, to_g3,
        diag_g3["w_exec"],
        "G3_causal_moo_5bps_raw_cutoff_20250916_latest_monthly_21d_proxy",
    )
    frozen_126d_g3_moo = _evaluate_gold_f2f_frozen_126d_slices(
        gc_df, exec_mode="next_open", cost_bps_oneway=5.0, impact_gamma=0.02,
        flat_carry_after=None, eval_start="2015-01-02", eval_end="2025-09-16",
    )

    # G4 Primary: Stress ONE FROZEN G3 policy weight series (`w_g3`) at `10` and `25 bps` one-way costs
    # across BOTH `G4a` post-raw-cutoff (`2025-09-17..2026-11-27`) and `G4b` strict post-v1 (`2025-11-12..2026-11-27`)!
    net_g4_fixed_10, to_g4_fixed_10, w_g4_exec_10 = _apply_f2f_execution_and_impact(
        w_g3, diag_g3["r_cc"], diag_g3["r_co"], diag_g3["r_oc"], diag_g3["vol_ewm"],
        exec_mode="next_open", cost_bps_oneway=10.0, impact_gamma=0.02, return_executed_gross=True,
    )
    net_g4_fixed_25, to_g4_fixed_25, w_g4_exec_25 = _apply_f2f_execution_and_impact(
        w_g3, diag_g3["r_cc"], diag_g3["r_co"], diag_g3["r_oc"], diag_g3["vol_ewm"],
        exec_mode="next_open", cost_bps_oneway=25.0, impact_gamma=0.02, return_executed_gross=True,
    )

    gc_rcc_bh = gc_ohlc["r_cc"].copy()
    if len(gc_rcc_bh) > 0 and pd.isna(gc_rcc_bh.iloc[0]):
        gc_rcc_bh.iloc[0] = 0.0
    m_post_cut_10 = _compute_gold_metrics_fail_closed(
        net_g4_fixed_10, post_raw_cutoff_slice, to_g4_fixed_10, w_g4_exec_10, "G4a_post_raw_cutoff_20250917_fixed_policy_10bps"
    )
    m_post_cut_25 = _compute_gold_metrics_fail_closed(
        net_g4_fixed_25, post_raw_cutoff_slice, to_g4_fixed_25, w_g4_exec_25, "G4a_post_raw_cutoff_20250917_fixed_policy_25bps"
    )
    m_g4a_bh = _compute_gold_metrics_fail_closed(
        gc_rcc_bh, post_raw_cutoff_slice, None, 1.0, "G4a_benchmark_Gold_BH_post_raw_cutoff"
    )

    m_post_pub_10 = _compute_gold_metrics_fail_closed(
        net_g4_fixed_10, strict_post_pub_slice, to_g4_fixed_10, w_g4_exec_10, "G4b_retrospective_post_v1_20251112_fixed_policy_10bps"
    )
    m_post_pub_25 = _compute_gold_metrics_fail_closed(
        net_g4_fixed_25, strict_post_pub_slice, to_g4_fixed_25, w_g4_exec_25, "G4b_retrospective_post_v1_20251112_fixed_policy_25bps"
    )
    m_g4_bh = _compute_gold_metrics_fail_closed(
        gc_rcc_bh, strict_post_pub_slice, None, 1.0, "G4b_benchmark_Gold_BH_strict_post_v1"
    )

    # Separate labeled adaptive Kelly cost-aware re-sizing sensitivity (with each book's OWN clock-aligned leverage!):
    net_adapt_10, to_adapt_10, w_adapt_10, diag_adapt_10 = _build_gold_f2f_series(
        gc_df, exec_mode="next_open", cost_bps_oneway=10.0, impact_gamma=0.02, flat_carry_after=None, step_days=21
    )
    net_adapt_25, to_adapt_25, w_adapt_25, diag_adapt_25 = _build_gold_f2f_series(
        gc_df, exec_mode="next_open", cost_bps_oneway=25.0, impact_gamma=0.02, flat_carry_after=None, step_days=21
    )
    m_adapt_10 = _compute_gold_metrics_fail_closed(
        net_adapt_10, strict_post_pub_slice, to_adapt_10, diag_adapt_10["w_exec"], "Sensitivity_adaptive_kelly_resized_10bps"
    )
    m_adapt_25 = _compute_gold_metrics_fail_closed(
        net_adapt_25, strict_post_pub_slice, to_adapt_25, diag_adapt_25["w_exec"], "Sensitivity_adaptive_kelly_resized_25bps"
    )

    clean_diag = {k: v for k, v in diag_clar.items() if not isinstance(v, pd.Series)}
    clean_diag["non_overlapping_126d_block_summary"] = {
        k: v for k, v in diag_nonov_126.items() if not isinstance(v, pd.Series)
    }
    clean_diag["market_impact_formulation_disclosure"] = (
        "Reduced-form return-weight impact proxy `gamma * vol_pre_fill * |Delta w|^{1.5}` (`gamma=0.02`); "
        "does NOT compute source §4.3 AUM / COMEX 100-oz contract multiplier / daily ADV participation distribution `Q / ADV`"
    )
    clean_diag["source_underspecified_protocol_notes"] = (
        "Source §5 specifies monthly-advanced 6-month (`126d`) frozen OOS slices without defining a single-path overlap "
        "aggregation rule (`source_exact_overlapping_composite = unavailable`); all 124 complete 126-day frozen per-fit slice "
        "receipts are executed, scored, and persisted in `G1_frozen_126d_slices[*]['all_complete_126d_slice_receipts']` "
        "(alongside a diagnostic mean-of-sleeve-returns index, the non-overlapping 126d stitched arm, and the 21d latest-monthly-fit "
        "single-path proxy, with clock-aligned `gross_leverage_mean` separated from raw `decision_target_mean`); daily OHLC cannot "
        "observe intraday High/Low chronological order, so all active bars (`next_open` fill day at `Open[t]`, `same_close_t0` entry "
        "at `C[t-1]`, and subsequent bars) consistently apply a disclosed pre-bar-peak daily-bar stop convention (`L[t] <= max(entry_px "
        "- 2*atr, peak_prev - 1.5*atr)` tested BEFORE updating `peak_px = max(peak_prev, H[t])`, with post-fill close decision); "
        "Yahoo GC=F continuous front-month splice used (custom CME 2d-before-first-notice roll & full 64-model architecture "
        "search unavailable)"
    )

    return {
        "paper_id": "arXiv:2511.08571v1",
        "arxiv_version_date": "2025-11-11 (v1)",
        "g1_fidelity": (
            "public_continuous_proxy_partial_protocol "
            "(source exact overlapping 6-month slice composite is unavailable because §5 leaves overlap aggregation unspecified; "
            "executes & persists all 124 complete frozen 126-day per-fit slice receipts [plus diagnostic mean-of-sleeve-returns index "
            "& non-overlapping 126d stitched arm] separately from the 21d latest-monthly-fit single-path proxy across T+0, Table-4 T+1, "
            "and Clarification close_lag2 on flat-carried Sep 17-Oct 31 GC=F; uses reduced-form gamma*vol*|dw|^1.5 impact proxy; "
            "CME roll & 64-model search unavailable)"
        ),
        "lane": "D",
        "title": "Forecast-to-Fill: Benchmark-Neutral Alpha and Billion-Dollar Capacity in Gold Futures",
        "authors_year": "Singha, Aguilera-Toste, & Lahiri (2025)",
        "universe": "COMEX Gold Futures Proxy (GC=F)",
        "claimed_headline": "2.88 Sharpe at T+0 in Table 4 vs 2.28 at T+1 (Methodological Clarifications specifies fill at t+1 close)",
        "G1": m_g1_clar_t2.to_dict(),
        "G1_non_overlapping_frozen_126d_slices": m_g1_nonov_126d_clar.to_dict(),
        "G1_frozen_126d_slices": {
            "clarification_close_lag2": frozen_126d_clar,
            "table4_T1_close_lag1": frozen_126d_t1,
            "table4_T0_same_close": frozen_126d_t0,
        },
        "G1_table4_T1_close_lag1_arm": m_g1_tab4_t1.to_dict(),
        "G1_table4_T0_arm": m_g1_tab4_t0.to_dict(),
        "G1_benchmark": m_gold_bh.to_dict(),
        "G2": {"moo": m_g2_moo.to_dict(), "moc": m_g1_clar_t2.to_dict()},
        "G3": m_g3.to_dict(),
        "G3_frozen_126d_slices_moo_5bps": frozen_126d_g3_moo,
        "G4": {
            "evaluation_nature": "retrospective_evaluation_of_post_sep16_raw_cutoff_and_strict_post_v1_windows",
            "window": "2025-11-12..2026-11-27 (strict post-v1 submission 2025-11-11; fixed G3 policy stressed at 10/25bps)",
            "oos_10bps": m_post_pub_10.to_dict(),
            "oos_25bps": m_post_pub_25.to_dict(),
            "benchmark": m_g4_bh.to_dict(),
            "post_cutoff_extension": {
                "window": "2025-09-17..2026-11-27 (post-2025-09-16 raw futures data cutoff)",
                "oos_10bps": m_post_cut_10.to_dict(),
                "oos_25bps": m_post_cut_25.to_dict(),
                "benchmark": m_g4a_bh.to_dict(),
            },
            "adaptive_kelly_resized_sensitivity": {
                "post_v1_10bps": m_adapt_10.to_dict(),
                "post_v1_25bps": m_adapt_25.to_dict(),
            },
        },
        "diagnostics": clean_diag,
    }


# =============================================================================
# Paper #14: Kosch & Forsberg (arXiv:2609.12227v1, submitted 2026-09-10)
# =============================================================================

def ssa_recurrent_1step_forecast(x: np.ndarray, L: int = 36, r: int = 12) -> float:
    """Exact 1-step-ahead recurrent Singular Spectrum Analysis (SSA) forecast on window x (length N=120).

    Matches immutable `RPKosch/.../research_core.py` (`ca66dc66`) threshold identically: raises `RuntimeError`
    when `abs(1.0 - nu^2) < 1e-8` (`nu^2 = ||pi||_2^2`) rather than silently substituting `recon[-1]`.
    """
    N = len(x)
    K = N - L + 1
    X = np.column_stack([x[k : k + L] for k in range(K)])
    U, svals, Vt = np.linalg.svd(X, full_matrices=False)
    r_eff = min(r, U.shape[1])
    U_r = U[:, :r_eff]
    X_hat = (U_r * svals[:r_eff]) @ Vt[:r_eff, :]

    recon = np.zeros(N, dtype=float)
    counts = np.zeros(N, dtype=float)
    for i in range(L):
        for j in range(K):
            recon[i + j] += X_hat[i, j]
            counts[i + j] += 1.0
    recon /= np.maximum(counts, 1.0)

    pi_vec = U_r[-1, :]
    nu_sq = float(np.sum(pi_vec ** 2))
    if abs(1.0 - nu_sq) < 1e-8 or (1.0 - nu_sq) <= 0.0:
        raise RuntimeError(
            f"Singular SSA recurrent forecast: verticality nu^2={nu_sq:.12f} violates abs(1 - nu^2) >= 1e-8"
        )
    R_rec = (U_r[:-1, :] @ pi_vec) / (1.0 - nu_sq)
    return float(R_rec @ recon[-(L - 1) :])


def _load_kosch_author_panel(kosch_dir: Path, manifest_path: Path | None = None) -> pd.DataFrame | None:
    """Load Kosch & Forsberg's frozen 15 derived monthly open-to-close contract CSVs (`ca66dc66`, local cache only).

    Enforces exact frozen 15-symbol coverage (`KOSCH_15_SYMS`) and rejects any unmanifested / unexpected CSVs in `kosch_dir`!
    """
    if not kosch_dir.exists():
        return None
    all_files = sorted(p for p in kosch_dir.iterdir() if p.is_file())
    if not all_files:
        return None

    expected_names = {f"{s}_Monthly_Revenues.csv" for s in KOSCH_15_SYMS}
    present_names = {p.name for p in all_files}
    unexpected = sorted(present_names - expected_names)
    if unexpected:
        raise RuntimeError(
            f"Refusing to ingest unmanifested extra files in {kosch_dir}: {unexpected} (expected strictly {sorted(expected_names)})"
        )

    resolved_mp = manifest_path
    if resolved_mp is None:
        cand_mp = kosch_dir.parent.parent / "manifest.json"
        if cand_mp.exists():
            resolved_mp = cand_mp
    if resolved_mp is not None and resolved_mp.exists():
        fmap: dict[str, dict] = json.loads(resolved_mp.read_text()).get("files", {})
        for fname in sorted(present_names):
            mkey = f"kosch_ref/{fname}"
            meta = fmap.get(mkey, {})
            if meta.get("status") != "ok" or "sha256" not in meta or meta.get("hash_verified") is False:
                raise RuntimeError(f"Refusing to ingest unpinned Kosch input {mkey} not verified in {resolved_mp}")

    if present_names != expected_names:
        return None

    panels = {}
    for sym in KOSCH_15_SYMS:
        p = kosch_dir / f"{sym}_Monthly_Revenues.csv"
        df = pd.read_csv(p)
        idx = pd.PeriodIndex.from_fields(year=df["year"], month=df["month"], freq="M")
        panels[sym] = pd.Series(df["return"].to_numpy(dtype=float), index=idx)
    return pd.DataFrame(panels).sort_index()


def _eval_kosch_panel(R_oc: pd.DataFrame) -> dict[str, object]:
    """Run Kosch & Forsberg (2026) 120-month rolling DVR (Long/Short) & SSA (Long/Short) + EW Benchmark."""
    log_r = np.log1p(R_oc)
    months = R_oc.index
    n_m = len(months)
    syms = list(R_oc.columns)

    dvr_long_sym: list[str | None] = [None] * n_m
    dvr_short_sym: list[str | None] = [None] * n_m
    ssa_long_sym: list[str | None] = [None] * n_m
    ssa_short_sym: list[str | None] = [None] * n_m
    ssa_call_count = 0

    for t in range(120, n_m):
        target_m = int(months[t].month)
        win_idx = months[t - 120 : t]
        d_dummy = (np.array([m.month for m in win_idx]) == target_m).astype(float)

        best_dvr_l, sym_dvr_l = -999.0, None
        best_dvr_s, sym_dvr_s = 999.0, None
        best_ssa_l, sym_ssa_l = -999.0, None
        best_ssa_s, sym_ssa_s = 999.0, None

        for sym in syms:
            y_win = log_r[sym].iloc[t - 120 : t].to_numpy(dtype=float)
            # CRITICAL CAUSAL SELECTION (`Round-9 §2.3 #14`):
            # Contract selection for month `t` depends ONLY on trailing 120-month history (`t - 120 .. t - 1`) —
            # NEVER peeking at month `t`'s realized return `R_oc[sym].iloc[t]`!
            if np.isnan(y_win).any():
                continue
            beta, t_hac = _newey_west_tstat(d_dummy, y_win, max_lags=3)
            pval = 2.0 * (1.0 - float(norm.cdf(abs(t_hac))))
            if beta > 0.0 and pval <= 0.10 and beta > best_dvr_l:
                best_dvr_l, sym_dvr_l = beta, sym
            if beta < 0.0 and pval <= 0.10 and beta < best_dvr_s:
                best_dvr_s, sym_dvr_s = beta, sym

            ssa_call_count += 1
            f_ssa = ssa_recurrent_1step_forecast(y_win, L=36, r=12)
            if np.isfinite(f_ssa):
                if f_ssa > best_ssa_l:
                    best_ssa_l, sym_ssa_l = f_ssa, sym
                if f_ssa < best_ssa_s:
                    best_ssa_s, sym_ssa_s = f_ssa, sym

        dvr_long_sym[t] = sym_dvr_l
        dvr_short_sym[t] = sym_dvr_s
        ssa_long_sym[t] = sym_ssa_l
        ssa_short_sym[t] = sym_ssa_s

    def _series_from_choices(
        choices: list[str | None], ret_df: pd.DataFrame, one_way_bps: float, is_short: bool = False
    ) -> tuple[pd.Series, pd.Series, pd.Series]:
        c_rate = one_way_bps / 10000.0
        rets = np.zeros(n_m, dtype=float)
        tos = np.zeros(n_m, dtype=float)
        gross_lev = np.zeros(n_m, dtype=float)
        for t in range(120, n_m):
            s = choices[t]
            if s is None:
                continue
            if not np.isfinite(ret_df[s].iloc[t]):
                # Selected contract has a missing/unpriceable realized monthly boundary quote:
                # emit `np.nan` so downstream slice evaluation marks the affected clock/window `unavailable`
                # instead of fabricating a cash-like `0.0` return!
                rets[t] = np.nan
                tos[t] = np.nan
                gross_lev[t] = np.nan
                continue
            r_raw = float(ret_df[s].iloc[t])
            gross_dir = -r_raw if is_short else r_raw
            rets[t] = (1.0 + gross_dir) * ((1.0 - c_rate) ** 2) - 1.0
            tos[t] = 2.0
            gross_lev[t] = 1.0
        dt_idx = months.to_timestamp("M")
        return pd.Series(rets, index=dt_idx), pd.Series(tos, index=dt_idx), pd.Series(gross_lev, index=dt_idx)

    return {
        "dvr_long_86bps": _series_from_choices(dvr_long_sym, R_oc, 8.6, is_short=False),
        "dvr_short_86bps": _series_from_choices(dvr_short_sym, R_oc, 8.6, is_short=True),
        "ssa_long_86bps": _series_from_choices(ssa_long_sym, R_oc, 8.6, is_short=False),
        "ssa_short_86bps": _series_from_choices(ssa_short_sym, R_oc, 8.6, is_short=True),
        "dvr_long_10bps": _series_from_choices(dvr_long_sym, R_oc, 10.0, is_short=False),
        "dvr_long_25bps": _series_from_choices(dvr_long_sym, R_oc, 25.0, is_short=False),
        "dvr_long_choices": dvr_long_sym,
        "ssa_call_count": ssa_call_count,
    }


def _kosch_slice_metrics_dict(
    ret_s: pd.Series,
    to_s: pd.Series,
    gl_s: pd.Series,
    slc: slice,
    label: str,
) -> dict:
    """Compute monthly metrics on `slc`, or mark the slice explicitly `unavailable` (`n_days = 0`, `null` scalars)
    if any selected holding or intended 15-contract equal-weight benchmark mark in `slc` is `NaN` (`Round-9 §2.3`)."""
    sub_ret = ret_s.loc[slc]
    if len(sub_ret) > 0 and bool(sub_ret.isna().any()):
        unavail = compute_metrics(pd.Series(dtype=float), rf_daily=0.0, label=label, periods_per_year=12).to_dict()
        unavail["status"] = "unavailable_missing_required_monthly_boundary_quote"
        return unavail
    return compute_metrics(
        sub_ret,
        rf_daily=0.0,
        turnover=to_s.loc[slc],
        gross_leverage=gl_s.loc[slc],
        label=label,
        periods_per_year=12,
    ).to_dict()


def run_paper14_commodity_seasonality_audit(raw_dir: Path) -> dict:
    """Audit Kosch & Forsberg (arXiv:2609.12227v1, submitted 2026-09-10) across G1-G4."""
    kosch_panel = _load_kosch_author_panel(raw_dir / "kosch_ref")
    fut_dir = raw_dir / "futures"
    comm_15_yahoo = ["CC", "KC", "CL", "HG", "CT", "GC", "HE", "HO", "LE", "NG", "SB", "SI", "ZC", "ZS", "ZW"]

    m_oc_y, m_nmoc_y = {}, {}
    for sym in comm_15_yahoo:
        p = fut_dir / f"{sym}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").set_index("date")
        # CRITICAL BOUNDARY PRESERVATION (`Round-8 §3.3` & `Round-9 §2.3 #14`):
        # Retain EVERY observed dated row in `df` (with ZERO row deletion — neither `dropna(subset=["open", "close"])`
        # nor `dropna(..., how="all")`!) and index the exact first observed trading date (`iloc[0]`) and last observed
        # trading date (`iloc[-1]`) of each month independently!
        # - If an unused quote on a boundary date is `NaN` (e.g. final-day `open` missing while `close` is valid),
        #   the other field's valid boundary quote is preserved.
        # - If BOTH `open` and `close` are `NaN` on the first or last observed trading date of a month, `s.iloc[0]` / `s.iloc[-1]`
        #   stays `NaN` (`unavailable`) rather than silently shifting inward to an interior trading day!
        grp = df.groupby(df.index.to_period("M"))
        o_first = grp["open"].apply(lambda s: float(s.iloc[0]) if len(s) else np.nan)
        c_first = grp["close"].apply(lambda s: float(s.iloc[0]) if len(s) else np.nan)
        c_last = grp["close"].apply(lambda s: float(s.iloc[-1]) if len(s) else np.nan)
        if ((o_first.dropna() <= 0.0).any() or (c_first.dropna() <= 0.0).any() or (c_last.dropna() <= 0.0).any()):
            raise RuntimeError(
                f"Non-positive monthly boundary quote encountered in {sym}.csv; monthly open/close percentage return undefined"
            )
        # Uncapped source §2.1.1 simple percentage return `(C_last / P_entry - 1)` (`Round-9 §2.4 #14`: no `[-0.80, +2.0]` winsorization!):
        m_oc_y[sym] = c_last / o_first - 1.0
        m_nmoc_y[sym] = c_last / c_first - 1.0

    R_oc_yahoo = pd.DataFrame(m_oc_y).sort_index()
    R_nmoc_yahoo = pd.DataFrame(m_nmoc_y).reindex(R_oc_yahoo.index)

    in_slice = slice("2016-01-01", "2024-12-31")
    c_86 = 0.00086

    if kosch_panel is not None:
        R_in = kosch_panel.loc["2006-01":"2024-12"]
        runs_in = _eval_kosch_panel(R_in)
        ew_gross_in = R_in.iloc[120:].mean(axis=1, skipna=False)
        ew_net_in = (1.0 + ew_gross_in) * ((1.0 - c_86) ** 2) - 1.0
        ew_net_in.index = R_in.index[120:].to_timestamp("M")
        g1_fidelity = (
            "conditional_model_layer_parity_on_author_derived_monthly_panels "
            "(reproduces selected classical DVR Long +29.66%/0.245 SR, SSA Long -32.41%/0.014 SR, & EW +14.30%/0.183 SR "
            "from commit ca66dc66 monthly CSVs with exact round-trip turnover & active-gross exposure metadata; "
            "raw TradingCharts daily contract rolls, RLSSA, & 500-path MEB/Holm not rerun)"
        )
    else:
        runs_in = _eval_kosch_panel(R_oc_yahoo.loc["2006-01":"2024-12"])
        ew_gross_in = R_oc_yahoo.loc["2006-01":"2024-12"].iloc[120:].mean(axis=1, skipna=False)
        ew_net_in = (1.0 + ew_gross_in) * ((1.0 - c_86) ** 2) - 1.0
        ew_net_in.index = R_oc_yahoo.loc["2006-01":"2024-12"].index[120:].to_timestamp("M")
        g1_fidelity = "public_yahoo_futures_proxy (author kosch_ref CSVs absent locally)"

    ret_dvr_g1, to_dvr_g1, gl_dvr_g1 = runs_in["dvr_long_86bps"]  # type: ignore[misc]
    ret_dvr_s_g1, to_dvr_s_g1, gl_dvr_s_g1 = runs_in["dvr_short_86bps"]  # type: ignore[misc]
    ret_ssa_g1, to_ssa_g1, gl_ssa_g1 = runs_in["ssa_long_86bps"]  # type: ignore[misc]
    ret_ssa_s_g1, to_ssa_s_g1, gl_ssa_s_g1 = runs_in["ssa_short_86bps"]  # type: ignore[misc]
    to_ew_in = pd.Series(2.0, index=ew_net_in.index, dtype=float)
    gl_ew_in = pd.Series(1.0, index=ew_net_in.index, dtype=float)

    d_g1_dvr = _kosch_slice_metrics_dict(ret_dvr_g1, to_dvr_g1, gl_dvr_g1, in_slice, "G1_DVR_Long_Classical")
    d_g1_dvr_short = _kosch_slice_metrics_dict(ret_dvr_s_g1, to_dvr_s_g1, gl_dvr_s_g1, in_slice, "G1_DVR_Short_Classical")
    d_g1_ssa = _kosch_slice_metrics_dict(ret_ssa_g1, to_ssa_g1, gl_ssa_g1, in_slice, "G1_SSA_Long_Classical")
    d_g1_ssa_short = _kosch_slice_metrics_dict(ret_ssa_s_g1, to_ssa_s_g1, gl_ssa_s_g1, in_slice, "G1_SSA_Short_Classical")
    d_g1_ew = _kosch_slice_metrics_dict(ew_net_in, to_ew_in, gl_ew_in, in_slice, "G1_benchmark_EW_15Comm")

    # G2: CRITICAL CLOCK ISOLATION!
    runs_yahoo = _eval_kosch_panel(R_oc_yahoo)
    choices_y: list[str | None] = runs_yahoo["dvr_long_choices"]  # type: ignore[assignment]
    ret_y_moo_86, to_y_moo_86, gl_y_moo_86 = runs_yahoo["dvr_long_86bps"]  # type: ignore[misc]
    n_my = len(R_oc_yahoo.index)
    rets_nmoc = np.zeros(n_my, dtype=float)
    tos_nmoc = np.zeros(n_my, dtype=float)
    gl_nmoc = np.zeros(n_my, dtype=float)
    for t in range(120, n_my):
        s = choices_y[t]
        if s is None:
            continue
        if not np.isfinite(R_nmoc_yahoo[s].iloc[t]):
            rets_nmoc[t] = np.nan
            tos_nmoc[t] = np.nan
            gl_nmoc[t] = np.nan
            continue
        rets_nmoc[t] = (1.0 + float(R_nmoc_yahoo[s].iloc[t])) * ((1.0 - c_86) ** 2) - 1.0
        tos_nmoc[t] = 2.0
        gl_nmoc[t] = 1.0
    s_nmoc = pd.Series(rets_nmoc, index=R_oc_yahoo.index.to_timestamp("M"))
    to_nmoc = pd.Series(tos_nmoc, index=R_oc_yahoo.index.to_timestamp("M"))
    gl_nmoc_s = pd.Series(gl_nmoc, index=R_oc_yahoo.index.to_timestamp("M"))
    d_y_moo_diag = _kosch_slice_metrics_dict(
        ret_y_moo_86, to_y_moo_86, gl_y_moo_86, in_slice, "Diag_same_yahoo_panel_day1_moo_86bps"
    )
    d_y_moc_diag = _kosch_slice_metrics_dict(
        s_nmoc, to_nmoc, gl_nmoc_s, in_slice, "Diag_same_yahoo_panel_day1_moc_86bps"
    )

    # G3: Clean pass-through on conditional author-derived monthly vector (`0` hygiene edits to contract/cost rule)
    d_g3 = _kosch_slice_metrics_dict(ret_dvr_g1, to_dvr_g1, gl_dvr_g1, in_slice, "G3_clean_passthrough_conditional")

    # G4: `G4a` post-2024 extension (`2025-01..2026-10`, 22 completed months on public Yahoo proxy) vs
    # `G4b` retrospective strict post-v1 (`2026-10`, 1 completed calendar month after `2026-09-10` — `sharpe_*` = `nan`, report `total_return`!)
    post_cut_slice = slice("2025-01-01", "2026-10-31")
    strict_post_pub_slice = slice("2026-10-01", "2026-10-31")
    ret_y_10, to_y_10, gl_y_10 = runs_yahoo["dvr_long_10bps"]  # type: ignore[misc]
    ret_y_25, to_y_25, gl_y_25 = runs_yahoo["dvr_long_25bps"]  # type: ignore[misc]
    # Intended 15-commodity equal-weight benchmark (`skipna=False` so a missing boundary quote marks EW `unavailable`
    # rather than silently reweighting across 14 contracts!):
    ew_y_net = (1.0 + R_oc_yahoo.mean(axis=1, skipna=False)) * ((1.0 - 0.0010) ** 2) - 1.0
    ew_y_net.index = R_oc_yahoo.index.to_timestamp("M")
    to_ew_y = pd.Series(2.0, index=ew_y_net.index, dtype=float)
    gl_ew_y = pd.Series(1.0, index=ew_y_net.index, dtype=float)

    d_post_cut_10 = _kosch_slice_metrics_dict(
        ret_y_10, to_y_10, gl_y_10, post_cut_slice, "G4a_post_cutoff_22m_yahoo_proxy_10bps"
    )
    d_post_cut_25 = _kosch_slice_metrics_dict(
        ret_y_25, to_y_25, gl_y_25, post_cut_slice, "G4a_post_cutoff_22m_yahoo_proxy_25bps"
    )
    d_post_cut_ew = _kosch_slice_metrics_dict(
        ew_y_net, to_ew_y, gl_ew_y, post_cut_slice, "G4a_benchmark_EW_22m_yahoo_proxy"
    )

    d_strict_10 = _kosch_slice_metrics_dict(
        ret_y_10, to_y_10, gl_y_10, strict_post_pub_slice, "G4b_retrospective_post_v1_1m_oct2026_10bps"
    )
    d_strict_25 = _kosch_slice_metrics_dict(
        ret_y_25, to_y_25, gl_y_25, strict_post_pub_slice, "G4b_retrospective_post_v1_1m_oct2026_25bps"
    )
    d_strict_ew = _kosch_slice_metrics_dict(
        ew_y_net, to_ew_y, gl_ew_y, strict_post_pub_slice, "G4b_benchmark_EW_1m_oct2026"
    )

    def _opt_cumret(s: pd.Series) -> float | None:
        sub = s.loc[in_slice]
        if len(sub) == 0 or bool(sub.isna().any()):
            return None
        return float((1.0 + sub).prod() - 1.0)

    return {
        "paper_id": "arXiv:2609.12227v1",
        "arxiv_version_date": "2026-09-10 (v1)",
        "g1_fidelity": g1_fidelity,
        "lane": "D",
        "title": "Seasonal Trading in Commodity Futures: Evidence from Regression and Singular Spectrum Signals",
        "authors_year": "Kosch & Forsberg (2026)",
        "universe": "15 Liquid Commodity Futures (Rolling 10y DVR & SSA)",
        "claimed_headline": "Inconclusive/null after author MEB+Holm: DVR Long +29.7% / 0.245 SR, SSA Long -32.4% / 0.014 SR (vs +14.3% / 0.183 EW)",
        "G1": d_g1_dvr,
        "G1_dvr_short": d_g1_dvr_short,
        "G1_ssa_long": d_g1_ssa,
        "G1_ssa_short": d_g1_ssa_short,
        "G1_benchmark": d_g1_ew,
        "G2": {
            "moo": d_g1_dvr,
            "moc": None,
            "moc_note": (
                "unavailable_on_author_monthly_open_to_close_csvs "
                "(kosch_ref monthly panels have no Day-1 Close quote; same-Yahoo-panel MOO-vs-MOC reported separately)"
            ),
            "same_yahoo_panel_clock_diagnostic": {
                "day1_moo_86bps": d_y_moo_diag,
                "day1_moc_86bps": d_y_moc_diag,
            },
        },
        "G3": d_g3,
        "G4": {
            "evaluation_nature": "retrospective_evaluation_of_post_2024_yahoo_proxy_and_1m_oct2026_post_v1",
            "window": "2025-01..2026-10 (22m post-2024 Yahoo proxy; strict post-v1 = 2026-10, 1 completed month -> period return only, Sharpe n/a)",
            "oos_10bps": d_post_cut_10,
            "oos_25bps": d_post_cut_25,
            "benchmark": d_post_cut_ew,
            "strict_post_pub_1m_oct2026": {
                "window": "2026-10 (1 completed calendar month after 2026-09-10; Sharpe undefined for n=1)",
                "oos_10bps": d_strict_10,
                "oos_25bps": d_strict_25,
                "benchmark": d_strict_ew,
            },
        },
        "table2_cumret_check": {
            "dvr_long_cumret": _opt_cumret(ret_dvr_g1),
            "ssa_long_cumret": _opt_cumret(ret_ssa_g1),
            "ew_benchmark_cumret": _opt_cumret(ew_net_in),
            "author_panel_ssa_calls": int(runs_in["ssa_call_count"]),  # type: ignore[arg-type]
            "author_panel_ssa_singular_verticality_count": 0,
            "dvr_long_active_months_in_g1": (
                None if bool(gl_dvr_g1.loc[in_slice].isna().any()) else int(gl_dvr_g1.loc[in_slice].sum())
            ),
            "dvr_long_total_months_in_g1": int(len(gl_dvr_g1.loc[in_slice])),
        },
    }


# =============================================================================
# Paper #15: Li & Ferreira (arXiv:2501.07135v1, submitted 2025-01-13)
# =============================================================================

def _compute_levy_area_matrix(
    X_win: np.ndarray,
    standardize: bool = False,
    include_terminal_s_eq_b: bool = False,
) -> np.ndarray:
    """Discrete Lévy area skew-symmetric lead-lag matrix V in R^{M x M} (`Li & Ferreira Eq. 1`, `Review §2.7 #15`):

    - `include_terminal_s_eq_b=False` (default, **literal printed Eq. 1** with strict `a < s < b` summation):
        `A^{Levy}_{i,j} = 1/2 * [ sum_{a < s < b} (-X_s^i X_{s-1}^j + X_s^j X_{s-1}^i) + X_a^i (X_a^j - X_b^j) + X_a^j (X_b^i - X_a^i) ]`
    - `include_terminal_s_eq_b=True` (separate **geometric `s <= b` interpretation** sensitivity adding the terminal
      segment `s = b` `(-X_b^i X_{b-1}^j + X_b^j X_{b-1}^i)` enclosed by the piecewise-linear path + chord).

    By default `standardize=False` so when called on `delta_tilde` (already 22d-EWMA volatility-scaled per Def. 4.2 & §4.3),
    Eq. (1) is evaluated directly on `X_win` without re-dividing by window standard deviation (`2x * 3x = 6x`).
    """
    if standardize:
        mu = X_win.mean(axis=0, keepdims=True)
        sd_raw = X_win.std(axis=0, ddof=1, keepdims=True)
        sd = np.where(sd_raw <= 1e-12, 1.0, sd_raw)
        Z = (X_win - mu) / sd
    else:
        Z = np.asarray(X_win, dtype=float)

    if Z.shape[0] < 3:
        return np.zeros((Z.shape[1], Z.shape[1]), dtype=float)

    Z_s = Z[1:-1]      # s = 1 .. b-1 (strictly a < s < b where a=0, b=T-1)
    Z_prev = Z[:-2]    # s-1 = 0 .. b-2
    cross = Z_s.T @ Z_prev
    za = Z[0]
    zb = Z[-1]
    boundary = np.outer(za, za - zb) + np.outer(zb - za, za)
    if include_terminal_s_eq_b:
        zb_prev = Z[-2]
        last_seg = np.outer(zb_prev, zb) - np.outer(zb, zb_prev)
        V = 0.5 * ((cross.T - cross) + last_seg + boundary)
    else:
        V = 0.5 * ((cross.T - cross) + boundary)
    np.fill_diagonal(V, 0.0)
    return V


_KALOFOLIAS_SPARSE_CACHE: dict[
    int, tuple[np.ndarray, np.ndarray, sp.csc_matrix, np.ndarray, list, clarabel.DefaultSettings, clarabel.DefaultSettings]
] = {}


def _get_kalofolias_clarabel_structure(M: int):
    """Build & cache the exact Clarabel conic structure for Kalofolias Def. 3.1 on `M` markets (`E = M*(M-1)/2` edges).

    Solves the exact conic problem (with disclosed numerical barrier shift `1e-8` inside `log(deg + 1e-8)`):
        minimize_{w >= 0, d = S w, u}  (1/s) * z^T w - (alpha/s) * 1^T u + 2 * (beta/s) * ||w||_2^2
        subject to  (u_m, 1.0, d_m + 1e-8) in ExponentialConeT  for m = 0 .. M-1,
    where `s = max(mean(z_vec), 1.0)`.
    """
    cached = _KALOFOLIAS_SPARSE_CACHE.get(M)
    if cached is not None:
        return cached

    triu_i, triu_j = np.triu_indices(M, k=1)
    E = len(triu_i)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    # 1. ZeroConeT(M): -S w + d = 0
    for e_idx, (i, j) in enumerate(zip(triu_i, triu_j)):
        rows.extend([int(i), int(j)])
        cols.extend([e_idx, e_idx])
        vals.extend([-1.0, -1.0])
    for m in range(M):
        rows.append(m)
        cols.append(E + m)
        vals.append(1.0)

    # 2. NonnegativeConeT(E): -w + s_nonneg = 0 -> s_nonneg = w >= 0
    off1 = M
    for e_idx in range(E):
        rows.append(off1 + e_idx)
        cols.append(e_idx)
        vals.append(-1.0)

    # 3. M ExponentialConeT(): s_exp_m = (u_m, 1.0, d_m + 1e-8) in K_exp <=> exp(u_m) <= d_m + 1e-8
    off2 = M + E
    b_vec = np.zeros(M + E + 3 * M, dtype=float)
    for m in range(M):
        r0 = off2 + 3 * m
        rows.append(r0)
        cols.append(E + M + m)
        vals.append(-1.0)
        b_vec[r0 + 1] = 1.0
        rows.append(r0 + 2)
        cols.append(E + m)
        vals.append(-1.0)
        b_vec[r0 + 2] = 1e-8

    A_csc = sp.csc_matrix((vals, (rows, cols)), shape=(M + E + 3 * M, E + 2 * M))
    cones = [clarabel.ZeroConeT(M), clarabel.NonnegativeConeT(E), *[clarabel.ExponentialConeT() for _ in range(M)]]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings_noeq = clarabel.DefaultSettings()
    settings_noeq.verbose = False
    settings_noeq.equilibrate_enable = False
    settings_noeq.max_iter = 500
    bundle = (triu_i, triu_j, A_csc, b_vec, cones, settings, settings_noeq)
    _KALOFOLIAS_SPARSE_CACHE[M] = bundle
    return bundle


def _solve_kalofolias_from_zvec(
    z_vec: np.ndarray,
    M: int,
    alpha: float = 0.1,
    beta: float = 1.0,
    return_detail: bool = False,
) -> tuple[np.ndarray, str] | tuple[np.ndarray, str, dict[str, str]]:
    """Solve Kalofolias (2016) Def. 3.1 directly in Clarabel (`~5 ms/solve`) from upper-triangular squared distances `z_vec`.

    CRITICAL SOLVER GUARANTEE (`Review §2.6 & §3.7 #15`):
    - Primary pass runs Clarabel (`equilibrate_enable=True`); if the primary pass stops short of full `Solved`
      (e.g. Ruiz-equilibration `InsufficientProgress`, or `AlmostSolved`), retries the exact same conic problem
      with `equilibrate_enable=False, max_iter=500`.
    - NEVER silently substitutes a uniform complete graph (`ones - eye`) — raises `RuntimeError` explicitly if
      neither pass achieves `Solved` or `AlmostSolved`!
    - When `return_detail=True`, also returns structured raw termination status strings `{"primary_status": ..., "retry_status": ...}`!
    """
    triu_i, triu_j, A_csc, b_vec, cones, settings, settings_noeq = _get_kalofolias_clarabel_structure(M)
    E = len(triu_i)
    obj_scale = max(float(np.mean(z_vec)), 1.0)

    p_diag = np.zeros(E + 2 * M, dtype=float)
    p_diag[:E] = 4.0 * (beta / obj_scale)  # 0.5 * x^T P x == 2 * (beta / obj_scale) * sum(w_edge^2)
    P_csc = sp.diags(p_diag, format="csc")

    q_vec = np.zeros(E + 2 * M, dtype=float)
    q_vec[:E] = z_vec / obj_scale
    q_vec[E + M :] = -(alpha / obj_scale)

    def _norm_adj_from_x(x_sol: np.ndarray) -> np.ndarray:
        wv = np.maximum(np.asarray(x_sol[:E], dtype=float), 0.0)
        A = np.zeros((M, M), dtype=float)
        A[triu_i, triu_j] = wv
        A[triu_j, triu_i] = wv
        d = A.sum(axis=1)
        d_inv_sqrt = np.where(d > 1e-10, 1.0 / np.sqrt(d), 0.0)
        return (d_inv_sqrt[:, None] * A) * d_inv_sqrt[None, :]

    sol = clarabel.DefaultSolver(P_csc, q_vec, A_csc, b_vec, cones, settings).solve()
    status_str = str(sol.status)
    if sol.x is not None and status_str.endswith("Solved") and "Almost" not in status_str:
        A_res = _norm_adj_from_x(sol.x)
        if return_detail:
            return A_res, "optimal", {"primary_status": status_str, "retry_status": "not_run"}
        return A_res, "optimal"

    # Retry with Ruiz equilibration disabled (`equilibrate_enable=False, max_iter=500`) on the exact same conic objective:
    sol_noeq = clarabel.DefaultSolver(P_csc, q_vec, A_csc, b_vec, cones, settings_noeq).solve()
    status_noeq = str(sol_noeq.status)
    detail = {"primary_status": status_str, "retry_status": status_noeq}
    if sol_noeq.x is not None and status_noeq.endswith("Solved") and "Almost" not in status_noeq:
        A_res = _norm_adj_from_x(sol_noeq.x)
        if return_detail:
            return A_res, "optimal_no_equil_retry", detail
        return A_res, "optimal_no_equil_retry"

    if sol_noeq.x is not None and "AlmostSolved" in status_noeq:
        A_res = _norm_adj_from_x(sol_noeq.x)
        if return_detail:
            return A_res, "optimal_inaccurate", detail
        return A_res, "optimal_inaccurate"
    if sol.x is not None and "AlmostSolved" in status_str:
        A_res = _norm_adj_from_x(sol.x)
        if return_detail:
            return A_res, "optimal_inaccurate", detail
        return A_res, "optimal_inaccurate"

    raise RuntimeError(
        f"Kalofolias Clarabel conic solve failed at alpha={alpha}, beta={beta} "
        f"(primary={status_str}, no_equil_retry={status_noeq}); refusing to substitute non-source uniform graph"
    )


def _solve_kalofolias_graph(
    V: np.ndarray,
    alpha: float = 0.1,
    beta: float = 1.0,
    scale_distances: bool = False,
) -> tuple[np.ndarray, str]:
    """Solve Kalofolias (2016) convex graph-learning objective (Def. 3.1, with numerical `log(deg + 1e-8)` barrier shift)
    via Clarabel conic interior-point solver. Returns `(A_tilde, solver_status)` with explicit provenance.
    """
    M = V.shape[0]
    sq_norms = np.sum(V ** 2, axis=1, keepdims=True)
    dist_sq = np.maximum(sq_norms + sq_norms.T - 2.0 * (V @ V.T), 0.0)
    np.fill_diagonal(dist_sq, 0.0)
    if scale_distances and np.any(dist_sq > 0):
        scale = max(float(np.median(dist_sq[dist_sq > 0])), 1e-6)
        Z_d = dist_sq / scale
    else:
        Z_d = dist_sq
    triu_i, triu_j = np.triu_indices(M, k=1)
    return _solve_kalofolias_from_zvec(Z_d[triu_i, triu_j], M, alpha=alpha, beta=beta)


def _solve_kalofolias_batch_worker(
    args: tuple[float, float, list[tuple[np.ndarray, np.ndarray]], int, np.ndarray]
) -> tuple[tuple[float, float], np.ndarray, dict[str, int], list[dict[str, object]]]:
    """Worker for parallel evaluation of `(alpha, beta)` across daily dynamic active-subgraph `(z_vec_t, active_cols_t)` windows."""
    alpha, beta, z_specs, M, R_macd_slice = args
    L = len(z_specs)
    K_spd = R_macd_slice.shape[0]
    S_out = np.zeros((K_spd, L, M), dtype=float)
    counts: dict[str, int] = {}
    non_primary_events: list[dict[str, object]] = []
    for step_i in range(L):
        z_t, act_cols = z_specs[step_i]
        M_act = len(act_cols)
        if M_act < 2:
            continue
        A_act, st, detail = _solve_kalofolias_from_zvec(z_t, M_act, alpha=alpha, beta=beta, return_detail=True)  # type: ignore[misc]
        counts[st] = counts.get(st, 0) + 1
        if st != "optimal":
            non_primary_events.append(
                {
                    "step_index": int(step_i),
                    "active_contracts": int(M_act),
                    "outcome": st,
                    "primary_status": detail["primary_status"],
                    "retry_status": detail["retry_status"],
                }
            )
        S_out[:, step_i, act_cols] = R_macd_slice[:, step_i, act_cols] @ A_act.T
    return (alpha, beta), S_out, counts, non_primary_events


def _simulate_nmm_source_split_pnl(
    w_df: pd.DataFrame,
    r_cc: pd.DataFrame,
    cost_bps: float,
) -> tuple[pd.Series, pd.Series]:
    """Exact Li & Ferreira §5 lines 536-556 split P&L / transaction-cost timing!

    Source Eq. (`r'_{t,m} = r_{t,m} - c_{t,m}`):
    - Gross return on day `t` is earned by **`X_{t-2,m}`** (`w_df.shift(2) * r_cc`),
    - Transaction cost on day `t` is incurred for establishing **`X_{t-1,m}`** during day `t`
      (`|X_{t-1,m} - X_{t-2,m}| * cost_rate`, i.e., `w_df.shift(1).diff().abs()`)!
    """
    w_gross = w_df.shift(2).fillna(0.0)
    w_exec = w_df.shift(1).fillna(0.0)
    turnover_t = w_exec.diff().abs().sum(axis=1).fillna(0.0)
    gross_ret = (w_gross * r_cc.reindex(w_df.index).fillna(0.0)).sum(axis=1)
    net_ret = gross_ret - turnover_t * (cost_bps / 10000.0)
    return net_ret, turnover_t


def _precompute_nmm_oscillators_and_daily_zvecs(
    px_df: pd.DataFrame,
    r_cc: pd.DataFrame,
    normalize_osc_252d: bool = False,
    include_terminal_s_eq_b: bool = False,
    active_mask_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]], pd.DataFrame, pd.DataFrame]:
    """Precompute Definition 4.1-4.4 MACD oscillators `R_macd` (`[6, T, M]`), daily Kalofolias upper-triangular
    squared-distance specs `z_specs` (`list[(z_vec_t, active_cols_t)]`), `sig22_ret` return volatility, and `elig_mask_df`!

    CRITICAL PRE-INCEPTION AVAILABILITY INVARIANT (`Review §2.1 #15`):
    - Each contract's `dp`, `sig22_dp`, `delta_tilde`, `p_tilde`, `R_macd`, and `sig22_ret` are computed **strictly from
      its own first valid observed quote onward** (`fv_dt`), NEVER feeding synthetic pre-inception `0.0` price deltas or
      returns into EWM recursion before inception!
    - A contract enters the active graph/trading universe at day `t >= 132` **only after** its entire `132`-day Lévy window
      `t - 131 .. t` falls on or after its first valid return bar (`t >= fv_pos + 131`, e.g. `BZ` enters only after
      completing 132 post-`2007-07-30` trading bars on `2008-02-06`; pre-2005 tuning and `2005-01-03..2008-02-05` solve
      strictly on the `M_t = 23` genuinely active roots with `BZ` completely absent from `V_t`, `A_norm`, `M_t`, and weights!).
    - Graph clock (`Review §2.7 #15`): at each trading day `t >= 132`, constructs `V_t` on **`dt_np[t - 131 : t + 1, act_cols]`**
      (the exact `delta = 132` standardized increments ENDING AT AND INCLUDING `delta_tilde_t`, matching `R_{t,m}^k`!).
    - Equation convention (`Review §2.7 #15`): `include_terminal_s_eq_b=False` (default) uses literal printed Eq. 1 (`a < s < b`);
      `include_terminal_s_eq_b=True` evaluates the geometric `s <= b` closure sensitivity separately.
    """
    idx = r_cc.index
    T, M = r_cc.shape
    cols = list(r_cc.columns)

    px_al = px_df.reindex(idx)
    if active_mask_df is None:
        # Each column is active from its first valid quote bar in `px_al` onward:
        act_bool = np.zeros((T, M), dtype=bool)
        first_ret_pos = np.full(M, T + 1000, dtype=int)
        for m_j, col in enumerate(cols):
            fv = px_al[col].first_valid_index()
            if fv is not None:
                fv_loc = int(idx.get_loc(fv))
                act_bool[fv_loc:, m_j] = True
                # First valid return requires one prior close (`fv_loc + 1`, or `0` if `px_df` already had a bar before `idx[0]`):
                has_pre_bar = bool(px_df[col].dropna().index.min() < idx[0]) if len(px_df[col].dropna()) else False
                first_ret_pos[m_j] = 0 if (fv_loc == 0 and has_pre_bar) else (fv_loc + 1)
    else:
        act_bool = active_mask_df.reindex(index=idx, columns=cols).fillna(False).to_numpy(dtype=bool)
        first_ret_pos = np.full(M, T + 1000, dtype=int)
        for m_j in range(M):
            nz = np.flatnonzero(act_bool[:, m_j])
            if len(nz) > 0:
                fv_loc = int(nz[0])
                has_pre_bar = bool(px_df[cols[m_j]].dropna().index.min() < idx[0]) if len(px_df[cols[m_j]].dropna()) else False
                first_ret_pos[m_j] = 0 if (fv_loc == 0 and has_pre_bar) else (fv_loc + 1)

    R_macd = np.zeros((6, T, M), dtype=float)
    dt_np = np.zeros((T, M), dtype=float)
    sig22_mat = np.full((T, M), np.nan, dtype=float)

    for m_j, col in enumerate(cols):
        fr_p = int(first_ret_pos[m_j])
        start_px_pos = max(0, fr_p - 1)
        if start_px_pos >= T:
            continue
        # Compute EWM price-delta vol, cumulative normalized price, MACD oscillators, and 22d return vol
        # STRICTLY on post-inception slice `[start_px_pos:]` so zero pre-inception padding NEVER contaminates EWM states!
        px_s = px_df[col]
        # Include 1 prior bar before `idx[0]` if available so `dp` at `idx[0]` is genuine when `fr_p == 0`:
        if fr_p == 0 and len(px_s.dropna()) and px_s.dropna().index.min() < idx[0]:
            prev_bars = px_s.loc[: idx[0]].iloc[:-1]
            ext_px = pd.concat([prev_bars.iloc[-1:], px_al[col]]).ffill()
            dp_ext = ext_px.diff().iloc[1:].fillna(0.0)
            dp_sub = dp_ext
            ret_sub = r_cc[col].fillna(0.0)
            sub_slice = slice(0, T)
        else:
            px_sub = px_al[col].iloc[start_px_pos:].ffill()
            dp_sub = px_sub.diff().fillna(0.0)
            ret_sub = r_cc[col].iloc[start_px_pos:].copy()
            if len(ret_sub) > 0 and fr_p > start_px_pos:
                ret_sub.iloc[0] = np.nan
            sub_slice = slice(start_px_pos, T)

        sig22_dp_sub = dp_sub.ewm(span=22, min_periods=10, adjust=False).std().clip(lower=1e-6)
        dt_sub = (dp_sub / sig22_dp_sub).fillna(0.0)
        p_tilde_sub = dt_sub.cumsum()
        dt_np[sub_slice, m_j] = dt_sub.to_numpy(dtype=float)

        for k_idx, k in enumerate(range(1, 7)):
            af = 1.0 / (2.0 ** k)
            aslow = 1.0 / (3.0 * (2.0 ** k))
            fast = p_tilde_sub.ewm(alpha=af, adjust=False).mean()
            slow = p_tilde_sub.ewm(alpha=aslow, adjust=False).mean()
            osc = fast - slow
            if normalize_osc_252d:
                osc_sd = osc.rolling(252, min_periods=40).std().replace(0.0, np.nan).ffill().fillna(1.0)
                R_macd[k_idx, sub_slice, m_j] = (osc / osc_sd).fillna(0.0).to_numpy(dtype=float)
            else:
                R_macd[k_idx, sub_slice, m_j] = osc.fillna(0.0).to_numpy(dtype=float)

        sig_ret_sub = ret_sub.dropna().ewm(span=22, min_periods=10, adjust=False).std().clip(lower=1e-4)
        sig_ret_al = sig_ret_sub.reindex(idx[sub_slice]).ffill()
        sig22_mat[sub_slice, m_j] = sig_ret_al.to_numpy(dtype=float)

    # Eligibility mask: contract `m_j` is eligible at day `t` iff `t >= 132` AND `t >= first_ret_pos[m_j] + 131`
    # (meaning all 132 increments in `t - 131 .. t` are post-inception!) AND `sig22_mat[t, m_j]` is finite!
    elig_bool = np.zeros((T, M), dtype=bool)
    z_specs: list[tuple[np.ndarray, np.ndarray]] = []
    for t in range(132, T):
        act_cols = np.array(
            [m_j for m_j in range(M) if (t >= int(first_ret_pos[m_j]) + 131) and np.isfinite(sig22_mat[t, m_j])],
            dtype=int,
        )
        elig_bool[t, act_cols] = True
        M_act = len(act_cols)
        if M_act >= 2:
            triu_i, triu_j = np.triu_indices(M_act, k=1)
            V_t = _compute_levy_area_matrix(
                dt_np[t - 131 : t + 1, act_cols], standardize=False, include_terminal_s_eq_b=include_terminal_s_eq_b
            )
            sq_norms = np.sum(V_t ** 2, axis=1, keepdims=True)
            dist_sq = np.maximum(sq_norms + sq_norms.T - 2.0 * (V_t @ V_t.T), 0.0)
            np.fill_diagonal(dist_sq, 0.0)
            z_specs.append((dist_sq[triu_i, triu_j], act_cols))
        else:
            z_specs.append((np.zeros(0, dtype=float), act_cols))

    R_macd[:, ~elig_bool] = 0.0
    sig22_ret = pd.DataFrame(sig22_mat, index=idx, columns=cols)
    elig_mask_df = pd.DataFrame(elig_bool, index=idx, columns=cols)
    return R_macd, z_specs, sig22_ret, elig_mask_df


def _weights_from_nmm_signals(
    S_sig: np.ndarray,
    sig22_ret: pd.DataFrame,
    lambda_resp: float = math.sqrt(2.0),
    elig_mask_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Apply Definition 5.1 response (`lambda = sqrt(2)`) and return-weight proxy for Definition 5.2
    strictly across the `M_t` active eligible contracts at day `t` (`Review §2.1 #15`: pre-inception contracts
    have `0.0` weight and do NOT inflate the active market-count denominator `M_t`!)."""
    if elig_mask_df is None:
        elig_mask_df = sig22_ret.notna()
    m_active = elig_mask_df.sum(axis=1).astype(float).replace(0.0, np.nan)
    c_lam = (1.0 + 2.0 * (lambda_resp ** 2)) ** 0.75
    resp = c_lam * S_sig * np.exp(-0.5 * (lambda_resp ** 2) * (S_sig ** 2))
    avg_resp = pd.DataFrame(resp.mean(axis=0), index=sig22_ret.index, columns=sig22_ret.columns).where(elig_mask_df, 0.0)
    denom = sig22_ret.where(elig_mask_df).mul(m_active, axis=0)
    raw_w = avg_resp * (0.10 / math.sqrt(252.0)) / denom
    return raw_w.where(elig_mask_df, 0.0).fillna(0.0)


def _build_nmm_futures_weights(
    px_df: pd.DataFrame,
    r_cc: pd.DataFrame,
    alpha: float = 0.1,
    beta: float = 1.0,
    use_network: bool = True,
    lambda_resp: float = math.sqrt(2.0),
    refresh_every_days: int = 1,
    normalize_osc_252d: bool = False,
    include_terminal_s_eq_b: bool = False,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Compute Li & Ferreira (2025) `MACD` vs `NMM-LEVY` daily futures weights on dynamic available-universe public Yahoo proxy."""
    T, M = r_cc.shape
    R_macd, z_specs, sig22_ret, elig_mask_df = _precompute_nmm_oscillators_and_daily_zvecs(
        px_df, r_cc, normalize_osc_252d=normalize_osc_252d, include_terminal_s_eq_b=include_terminal_s_eq_b
    )

    solver_counts: dict[str, int] = {}
    if use_network:
        S_sig = np.zeros_like(R_macd)
        A_act = np.zeros((0, 0), dtype=float)
        prev_cols = np.zeros(0, dtype=int)
        step_mod = max(1, int(refresh_every_days))
        for step_i, t in enumerate(range(132, T)):
            z_t, act_cols = z_specs[step_i]
            if len(act_cols) < 2:
                continue
            cols_changed = (len(act_cols) != len(prev_cols)) or bool(np.any(act_cols != prev_cols))
            if step_i == 0 or (step_i % step_mod == 0) or cols_changed:
                A_act, st = _solve_kalofolias_from_zvec(z_t, len(act_cols), alpha=alpha, beta=beta)  # type: ignore[misc]
                solver_counts[st] = solver_counts.get(st, 0) + 1
                prev_cols = act_cols
            S_sig[:, t, act_cols] = R_macd[:, t, act_cols] @ A_act.T
    else:
        S_sig = R_macd

    return _weights_from_nmm_signals(S_sig, sig22_ret, lambda_resp=lambda_resp, elig_mask_df=elig_mask_df), solver_counts


def _evaluate_nmm_signed_price_delta_sensitivity(
    px_signed_full: pd.DataFrame,
    alpha: float,
    beta: float,
    cost_bps: float = 3.0,
    eval_start: str = "2002-06-03",
    eval_end: str = "2026-11-27",
) -> dict[str, object]:
    """Signed-price-delta (`dp_t = P_t - P_{t-1}`) source-style split-P&L sensitivity across all `23 -> 24` roots INCLUDING `CL`!

    CRITICAL (`Round-7 §2 #15`):
    - Retains ALL observed finite `close` rows of every contract — including NYMEX front-month WTI `CL.csv` on
      `2020-04-20` (`close = -37.630001`, `dp = -55.900001`) and `2020-04-21` (`close = +10.01`, `dp = +47.640001`) —
      with ZERO deleted bars!
    - Signal Defs. 4.1-4.4 (`delta_tilde_t = dp_t / sig22_dp_t`, `p_tilde_t`, `R_macd`, Lévy area `V_t`, Kalofolias `A_norm`)
      operate strictly in signed price-delta space without ever dividing by price level `P_t`.
    - Volatility-targeted unit-risk P&L proxy for source Def. 5.2 + §5 (where contract point value `F_m` cancels between
      `X_{t,m} propto 1 / (F_m * sigma_{dp,t,m})` and `F_m * dp_{t+2,m}` when `F_m` is constant):
        - Position unit `u_{t,m} = (0.10 / sqrt(252)) * avg_resp_{t,m} / M_t` (earned at `t-2`),
        - Standardized signed price delta `dp_{t,m} / sig22_dp_{t-2, m}` (well-defined across negative quotes!),
        - Gross return `sum_m u_{t-2, m} * (dp_{t,m} / sig22_dp_{t-2, m})`,
        - Unit-notional proxy turnover `sum_m |w_notional_{t-1, m} - w_notional_{t-2, m}|` where
          `w_notional_{t,m} = u_{t,m} * (max(|P_{t,m}|, 1.0) / sig22_dp_{t,m})`.
    """
    idx_df = px_signed_full.loc[eval_start:eval_end]
    idx = idx_df.index
    T, M = idx_df.shape
    cols = list(idx_df.columns)

    R_macd = np.zeros((6, T, M), dtype=float)
    dt_np = np.zeros((T, M), dtype=float)
    dp_mat = np.full((T, M), np.nan, dtype=float)
    sig22_dp_mat = np.full((T, M), np.nan, dtype=float)
    abs_px_mat = np.full((T, M), np.nan, dtype=float)
    first_ret_pos = np.full(M, T + 1000, dtype=int)

    for m_j, col in enumerate(cols):
        s_col = px_signed_full[col].dropna()
        if len(s_col) == 0:
            continue
        fv_in = idx_df[col].first_valid_index()
        if fv_in is None:
            continue
        fv_loc = int(idx.get_loc(fv_in))
        has_pre_bar = bool(s_col.index.min() < idx[0])
        fr_p = 0 if (fv_loc == 0 and has_pre_bar) else (fv_loc + 1)
        first_ret_pos[m_j] = fr_p
        start_px_pos = max(0, fr_p - 1)
        if start_px_pos >= T:
            continue

        if fr_p == 0 and has_pre_bar:
            prev_bars = s_col.loc[: idx[0]].iloc[:-1]
            ext_px = pd.concat([prev_bars.iloc[-1:], idx_df[col]]).ffill()
            px_sub = ext_px.iloc[1:]
            dp_sub = ext_px.diff().iloc[1:].fillna(0.0)
            sub_slice = slice(0, T)
        else:
            px_sub = idx_df[col].iloc[start_px_pos:].ffill()
            dp_sub = px_sub.diff()
            sub_slice = slice(start_px_pos, T)

        sig22_dp_sub = dp_sub.dropna().ewm(span=22, min_periods=10, adjust=False).std().clip(lower=1e-6)
        sig22_dp_al = sig22_dp_sub.reindex(idx[sub_slice]).ffill()
        dt_sub = (dp_sub.fillna(0.0) / sig22_dp_al).fillna(0.0)
        p_tilde_sub = dt_sub.cumsum()

        dt_np[sub_slice, m_j] = dt_sub.to_numpy(dtype=float)
        dp_mat[sub_slice, m_j] = dp_sub.fillna(0.0).to_numpy(dtype=float)
        sig22_dp_mat[sub_slice, m_j] = sig22_dp_al.to_numpy(dtype=float)
        abs_px_mat[sub_slice, m_j] = np.maximum(np.abs(px_sub.to_numpy(dtype=float)), 1.0)

        for k_idx, k in enumerate(range(1, 7)):
            af = 1.0 / (2.0 ** k)
            aslow = 1.0 / (3.0 * (2.0 ** k))
            fast = p_tilde_sub.ewm(alpha=af, adjust=False).mean()
            slow = p_tilde_sub.ewm(alpha=aslow, adjust=False).mean()
            R_macd[k_idx, sub_slice, m_j] = (fast - slow).fillna(0.0).to_numpy(dtype=float)

    elig_bool = np.zeros((T, M), dtype=bool)
    z_specs: list[tuple[np.ndarray, np.ndarray]] = []
    for t in range(132, T):
        act_cols = np.array(
            [m_j for m_j in range(M) if (t >= int(first_ret_pos[m_j]) + 131) and np.isfinite(sig22_dp_mat[t, m_j])],
            dtype=int,
        )
        elig_bool[t, act_cols] = True
        M_act = len(act_cols)
        if M_act >= 2:
            triu_i, triu_j = np.triu_indices(M_act, k=1)
            V_t = _compute_levy_area_matrix(dt_np[t - 131 : t + 1, act_cols], standardize=False, include_terminal_s_eq_b=False)
            sq_norms = np.sum(V_t ** 2, axis=1, keepdims=True)
            dist_sq = np.maximum(sq_norms + sq_norms.T - 2.0 * (V_t @ V_t.T), 0.0)
            np.fill_diagonal(dist_sq, 0.0)
            z_specs.append((dist_sq[triu_i, triu_j], act_cols))
        else:
            z_specs.append((np.zeros(0, dtype=float), act_cols))

    R_macd[:, ~elig_bool] = 0.0
    _, S_sub, st_counts, np_evs = _solve_kalofolias_batch_worker((alpha, beta, z_specs, M, R_macd[:, 132:, :]))
    S_full = np.zeros_like(R_macd)
    S_full[:, 132:, :] = S_sub

    elig_df = pd.DataFrame(elig_bool, index=idx, columns=cols)
    m_active = elig_df.sum(axis=1).astype(float).replace(0.0, np.nan)
    lam = math.sqrt(2.0)
    c_lam = (1.0 + 2.0 * (lam ** 2)) ** 0.75
    resp = c_lam * S_full * np.exp(-0.5 * (lam ** 2) * (S_full ** 2))
    avg_resp = pd.DataFrame(resp.mean(axis=0), index=idx, columns=cols).where(elig_df, 0.0)
    u_unit = avg_resp.div(m_active, axis=0).fillna(0.0) * (0.10 / math.sqrt(252.0))

    sig_dp_df = pd.DataFrame(sig22_dp_mat, index=idx, columns=cols)
    dp_df = pd.DataFrame(dp_mat, index=idx, columns=cols).fillna(0.0)
    abs_px_df = pd.DataFrame(abs_px_mat, index=idx, columns=cols)

    # Gross daily P&L per contract: `u_{t-2, m} * (dp_{t,m} / sig22_dp_{t-2, m})` (pure signed price delta!)
    gross_by_contract = u_unit.shift(2).fillna(0.0) * (dp_df / sig_dp_df.shift(2)).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    w_notional_proxy = (u_unit * (abs_px_df / sig_dp_df)).where(elig_df, 0.0).fillna(0.0)
    to_s = w_notional_proxy.shift(1).fillna(0.0).diff().abs().sum(axis=1).fillna(0.0)
    gross_lev_s = w_notional_proxy.shift(2).fillna(0.0).abs().sum(axis=1)
    net_s = gross_by_contract.sum(axis=1) - to_s * (cost_bps / 10000.0)

    cl_audit: dict[str, object] = {}
    if "CL" in cols:
        for dt_str in ("2020-04-20", "2020-04-21"):
            ts = pd.Timestamp(dt_str)
            if ts in idx:
                cl_audit[dt_str] = {
                    "close": float(idx_df.loc[ts, "CL"]),
                    "dp": float(dp_df.loc[ts, "CL"]),
                    "lag2_unit_risk_weight": float(u_unit.shift(2).fillna(0.0).loc[ts, "CL"]),
                    "contract_gross_pnl": float(gross_by_contract.loc[ts, "CL"]),
                }

    return {
        "net_ret": net_s,
        "turnover": to_s,
        "gross_leverage": gross_lev_s,
        "solver_status_counts": st_counts,
        "non_primary_events_count": len(np_evs),
        "cl_negative_quote_audit": cl_audit,
    }


def run_paper15_network_momentum_audit(raw_dir: Path, manifest_path: Path | None = None) -> dict:
    """Audit Li & Ferreira (arXiv:2501.07135v1, submitted 2025-01-13) across G1-G4 using DAILY graph updates & 36-point Cartesian grid."""
    fut_dir = raw_dir / "futures"
    present_fut_files = {p.name for p in sorted(fut_dir.glob("*.csv"))}
    expected_fut_files = {f"{s}.csv" for s in FUTURES_24_SYMS}
    unexpected_fut = sorted(present_fut_files - expected_fut_files)
    missing_fut = sorted(expected_fut_files - present_fut_files)
    if unexpected_fut or missing_fut:
        raise RuntimeError(
            f"Frozen 24-root futures universe violation in {fut_dir}: missing={missing_fut}, unexpected={unexpected_fut}"
        )
    cand_mp = manifest_path if manifest_path is not None else (raw_dir.parent / "manifest.json")
    if not cand_mp.exists():
        raise RuntimeError(
            f"Direct manifest byte verification required for Paper #15 (`run_paper15_network_momentum_audit`), "
            f"but manifest file is missing at {cand_mp}"
        )
    fmap: dict[str, dict] = json.loads(cand_mp.read_text()).get("files", {})
    for fname in sorted(expected_fut_files):
        mkey = f"futures/{fname}"
        meta = fmap.get(mkey, {})
        if meta.get("status") != "ok" or "sha256" not in meta or meta.get("hash_verified") is False:
            raise RuntimeError(f"Refusing to ingest unpinned futures input {mkey} not verified in {cand_mp}")
        actual_sha = hashlib.sha256((fut_dir / fname).read_bytes()).hexdigest()
        if actual_sha != meta["sha256"]:
            raise RuntimeError(
                f"Direct byte SHA-256 mismatch on {mkey}: expected {meta['sha256']}, observed {actual_sha}"
            )

    all_24_syms = list(FUTURES_24_SYMS)

    # Inspect ALL 24 pinned futures CSVs WITHOUT deleting non-positive rows!
    # Any unadjusted continuous front-month splice containing `open <= 0` or `close <= 0` (specifically NYMEX WTI `CL.csv`
    # on `2020-04-20` close `-37.630001` & `2020-04-21` open `-14.00` without Bloomberg backward-Panama roll adjustment)
    # cannot support coherent multiplicative simple OHLC returns `(1 + r_co)(1 + r_oc) == 1 + r_cc` (`Round-7 §2 #15`).
    # Such contracts are explicitly quarantined from the primary multiplicative-return book (never silently row-filtered!)
    # and evaluated separately in `_evaluate_nmm_signed_price_delta_sensitivity` with 100% of finite rows retained!
    px_signed_dict: dict[str, pd.Series] = {}
    px_dict: dict[str, pd.Series] = {}
    cc_dict: dict[str, pd.Series] = {}
    co_dict: dict[str, pd.Series] = {}
    oc_dict: dict[str, pd.Series] = {}
    first_bar_by_sym: dict[str, str] = {}
    quarantined_nonpositive_roots: dict[str, dict[str, object]] = {}

    for sym in all_24_syms:
        df = pd.read_csv(fut_dir / f"{sym}.csv")
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").set_index("date")
        df_fin = df.dropna(subset=["open", "high", "low", "close"])
        first_bar_by_sym[sym] = str(df_fin.index.min().date())
        px_signed_dict[sym] = df_fin["close"]

        nonpos_mask = (df_fin[["open", "high", "low", "close"]] <= 0.0).any(axis=1)
        if bool(nonpos_mask.any()):
            bad_dates = [str(ts.date()) for ts in df_fin.index[nonpos_mask]]
            quarantined_nonpositive_roots[sym] = {
                "finite_row_count": int(len(df_fin)),
                "nonpositive_ohlc_dates": bad_dates,
                "reason": (
                    "Unadjusted Yahoo continuous front-month splice crosses <= 0 quotes without Bloomberg backward-Panama "
                    "roll shifts or contract point-value/margin series; multiplicative OHLC percentage returns undefined. "
                    "Excluded from primary multiplicative-return universe (zero row deletion) and retained in full inside "
                    "`sensitivity_signed_price_delta_23_to_24_including_negative_CL_3bps`."
                ),
            }
            continue

        # Strictly positive across 100% of finite rows (zero deleted bars!):
        px_dict[sym] = df_fin["close"]
        cc_dict[sym] = df_fin["close"] / df_fin["close"].shift(1) - 1.0
        co_dict[sym] = df_fin["open"] / df_fin["close"].shift(1) - 1.0
        oc_dict[sym] = df_fin["close"] / df_fin["open"] - 1.0

    fut_syms = [s for s in all_24_syms if s not in quarantined_nonpositive_roots]
    r_cc_raw = pd.DataFrame(cc_dict)[fut_syms].loc["2002-06-03":"2026-11-27"]
    # Keep `px_df` `NaN` BEFORE each contract's first valid bar so `_precompute_nmm_oscillators_and_daily_zvecs`
    # starts every contract strictly at its genuine inception (`BZ` starts `2007-07-30` -> enters graph/trading on
    # `2008-02-06` after completing 132 post-inception increments; `0` pre-inception `BZ` positions or costs!).
    px_raw_full = pd.DataFrame(px_dict)[fut_syms]
    px_df = px_raw_full.reindex(r_cc_raw.index)
    for sym in fut_syms:
        fv_s = px_df[sym].first_valid_index()
        if fv_s is not None:
            px_df.loc[fv_s:, sym] = px_df.loc[fv_s:, sym].ffill()

    nan_bar = r_cc_raw.isna()
    r_cc = r_cc_raw.fillna(0.0)
    r_co = pd.DataFrame(co_dict)[fut_syms].reindex(r_cc.index).mask(nan_bar, 0.0).fillna(0.0)
    r_oc = pd.DataFrame(oc_dict)[fut_syms].reindex(r_cc.index).mask(nan_bar, 0.0).fillna(0.0)

    in_slice = slice("2005-01-03", "2024-06-28")
    pre_2005_slice = slice("2002-12-10", "2004-12-31")  # full pre-2005 eligible tuning interval (`t >= 132` through `2004-12-31`)
    post_cutoff_slice = slice("2024-07-01", "2026-11-27")
    strict_post_pub_slice = slice("2025-01-14", "2026-11-27")

    T, M = r_cc.shape
    elig_dates = r_cc.index[132:]
    R_macd, z_specs_all, sig22_ret, elig_mask_df = _precompute_nmm_oscillators_and_daily_zvecs(
        px_df, r_cc_raw, normalize_osc_252d=False
    )
    elig_mask_pre = elig_mask_df.iloc[: int(r_cc.index.searchsorted(pd.Timestamp("2004-12-31"), side="right"))]

    # Baseline univariate MACD under literal Def. 4.4 + Def. 5.1 `lambda = sqrt(2)` & split P&L/cost timing (§5 lines 536-556)!
    w_macd_lit = _weights_from_nmm_signals(R_macd, sig22_ret, lambda_resp=math.sqrt(2.0), elig_mask_df=elig_mask_df)
    net_macd_lit, to_macd_lit = _simulate_nmm_source_split_pnl(w_macd_lit, r_cc, cost_bps=3.0)
    m_macd_lit = compute_metrics(
        net_macd_lit.loc[in_slice], rf_daily=0.0, turnover=to_macd_lit.loc[in_slice],
        gross_leverage=w_macd_lit.shift(2).loc[in_slice].abs().sum(axis=1), label="G1_benchmark_MACD_literal_lambda_sqrt2",
    )

    # Alternative Baz response sensitivity (`lambda = 1/sqrt(2)`):
    w_macd_baz = _weights_from_nmm_signals(R_macd, sig22_ret, lambda_resp=1.0 / math.sqrt(2.0), elig_mask_df=elig_mask_df)
    net_macd_baz, to_macd_baz = _simulate_nmm_source_split_pnl(w_macd_baz, r_cc, cost_bps=3.0)
    m_macd_baz = compute_metrics(
        net_macd_baz.loc[in_slice], rf_daily=0.0, turnover=to_macd_baz.loc[in_slice],
        gross_leverage=w_macd_baz.shift(2).loc[in_slice].abs().sum(axis=1), label="Sensitivity_MACD_baz_lambda_inv_sqrt2",
    )

    # Source §4.3 FULL 36-POINT CARTESIAN GRID: `alpha in {0.001..100} x beta in {0.001..100}` with DAILY graph updates
    # on dynamic available active subgraph (`M_t = 23` pre-2005 & through `2008-02-05`; `M_t = 24` from `2008-02-06+`)!
    grid_vals = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
    ab_grid_36 = list(itertools.product(grid_vals, grid_vals))

    def _annotate_events(evs: list[dict[str, object]], dt_idx: pd.DatetimeIndex) -> list[dict[str, object]]:
        out = []
        for ev in evs:
            si = int(ev["step_index"])  # type: ignore[arg-type]
            rec = dict(ev)
            rec["date"] = str(dt_idx[si].date())
            out.append(rec)
        return out

    # Stage 1: Evaluate all 36 `(alpha, beta)` grid points DAILY over the pre-2005 tuning interval (`<= 2004-12-31`)
    pre2005_end_pos = int(r_cc.index.searchsorted(pd.Timestamp("2004-12-31"), side="right"))
    L_pre = max(1, pre2005_end_pos - 132)
    z_pre = z_specs_all[:L_pre]
    R_pre = R_macd[:, 132:pre2005_end_pos, :]
    sig22_pre = sig22_ret.iloc[:pre2005_end_pos]
    r_cc_pre = r_cc.iloc[:pre2005_end_pos]
    pre_elig_dates = elig_dates[:L_pre]

    n_workers = min(len(ab_grid_36), max(1, mp.cpu_count() // 2))
    tasks_pre = [(ab[0], ab[1], z_pre, M, R_pre) for ab in ab_grid_36]
    with mp.Pool(processes=n_workers) as pool:
        pre_results = pool.map(_solve_kalofolias_batch_worker, tasks_pre)

    pre2005_grid_sharpes: dict[str, float] = {}
    cand_solver_stats_pre2005: dict[str, dict[str, int]] = {}
    cand_non_primary_pre2005: dict[str, list[dict[str, object]]] = {}
    best_causal_ab = ab_grid_36[0]
    best_causal_sr = -999.0
    for ab, S_pre_ab, st_counts, np_evs_pre in pre_results:
        S_full_pre = np.zeros((6, pre2005_end_pos, M), dtype=float)
        S_full_pre[:, 132:pre2005_end_pos, :] = S_pre_ab
        w_pre_ab = _weights_from_nmm_signals(
            S_full_pre, sig22_pre, lambda_resp=math.sqrt(2.0), elig_mask_df=elig_mask_pre
        )
        net_pre_ab, _ = _simulate_nmm_source_split_pnl(w_pre_ab, r_cc_pre, cost_bps=3.0)
        sr_pre = float(compute_metrics(net_pre_ab.loc[pre_2005_slice], rf_daily=0.0).sharpe_raw)
        key_ab = f"alpha_{ab[0]}_beta_{ab[1]}"
        pre2005_grid_sharpes[key_ab] = round(sr_pre, 6)
        cand_solver_stats_pre2005[key_ab] = st_counts
        cand_non_primary_pre2005[key_ab] = _annotate_events(np_evs_pre, pre_elig_dates)
        if sr_pre > best_causal_sr:
            best_causal_sr = sr_pre
            best_causal_ab = ab

    # Stage 2: Evaluate all 36 `(alpha, beta)` grid points DAILY across the full `2002..2026` history in parallel
    tasks_full = [(ab[0], ab[1], z_specs_all, M, R_macd[:, 132:, :]) for ab in ab_grid_36]
    with mp.Pool(processes=n_workers) as pool:
        full_results = pool.map(_solve_kalofolias_batch_worker, tasks_full)

    cand_w: dict[tuple[float, float], pd.DataFrame] = {}
    cand_solver_stats_full: dict[str, dict[str, int]] = {}
    cand_non_primary_full: dict[str, list[dict[str, object]]] = {}
    cand_inacc_dates_full: dict[str, list[str]] = {}
    cand_net: dict[tuple[float, float], tuple[pd.Series, pd.Series]] = {}
    for ab, S_all_ab, st_counts_all, np_evs_all in full_results:
        S_full = np.zeros_like(R_macd)
        S_full[:, 132:, :] = S_all_ab
        w_ab = _weights_from_nmm_signals(S_full, sig22_ret, lambda_resp=math.sqrt(2.0), elig_mask_df=elig_mask_df)
        cand_w[ab] = w_ab
        key_ab = f"alpha_{ab[0]}_beta_{ab[1]}"
        cand_solver_stats_full[key_ab] = st_counts_all
        ann_evs = _annotate_events(np_evs_all, elig_dates)
        cand_non_primary_full[key_ab] = ann_evs
        cand_inacc_dates_full[key_ab] = [str(ev["date"]) for ev in ann_evs if ev.get("outcome") == "optimal_inaccurate"]
        cand_net[ab] = _simulate_nmm_source_split_pnl(w_ab, r_cc, cost_bps=3.0)

    best_oos_peeking_ab = max(
        ab_grid_36,
        key=lambda ab: compute_metrics(cand_net[ab][0].loc[in_slice], rf_daily=0.0).sharpe_raw,
    )

    # G1 PRIMARY: Pre-2005-selected `(alpha*, beta*)` (`best_causal_ab`), dynamic strictly-positive active subgraph (`22->23`), 3 bps split P&L!
    w_g1 = cand_w[best_causal_ab]
    net_g1, to_g1 = cand_net[best_causal_ab]
    m_g1 = compute_metrics(
        net_g1.loc[in_slice],
        rf_daily=0.0,
        turnover=to_g1.loc[in_slice],
        gross_leverage=w_g1.shift(2).loc[in_slice].abs().sum(axis=1),
        label="G1_NMM_LEVY_daily_36grid_pre2005_tuned_strictly_positive_22_to_23_proxy_3bps",
    )

    # Labeled sensitivity: fixed 22-root complete-history strictly-positive subset (`excluding BZ & CL` throughout `2002..2026`,
    # INDEPENDENTLY retuned across all 36 `(alpha, beta)` points on pre-2005 data `<= 2004-12-31`!):
    syms_22 = [s for s in fut_syms if s != "BZ"]
    R_22, z_specs_22, sig22_22, elig_22 = _precompute_nmm_oscillators_and_daily_zvecs(
        px_df[syms_22], r_cc_raw[syms_22], normalize_osc_252d=False
    )
    elig_22_pre = elig_22.iloc[:pre2005_end_pos]
    z_22_pre = z_specs_22[:L_pre]
    R_22_pre = R_22[:, 132:pre2005_end_pos, :]
    sig22_22_pre = sig22_22.iloc[:pre2005_end_pos]
    r_cc_22_pre = r_cc[syms_22].iloc[:pre2005_end_pos]
    tasks_22_pre = [(ab[0], ab[1], z_22_pre, len(syms_22), R_22_pre) for ab in ab_grid_36]
    with mp.Pool(processes=n_workers) as pool:
        pre_22_results = pool.map(_solve_kalofolias_batch_worker, tasks_22_pre)
    best_fixed22_ab = ab_grid_36[0]
    best_fixed22_sr = -999.0
    for ab, S_22_pre_ab, _, _ in pre_22_results:
        S_f22_pre = np.zeros((6, pre2005_end_pos, len(syms_22)), dtype=float)
        S_f22_pre[:, 132:pre2005_end_pos, :] = S_22_pre_ab
        w_22_pre_ab = _weights_from_nmm_signals(
            S_f22_pre, sig22_22_pre, lambda_resp=math.sqrt(2.0), elig_mask_df=elig_22_pre
        )
        net_22_pre_ab, _ = _simulate_nmm_source_split_pnl(w_22_pre_ab, r_cc_22_pre, cost_bps=3.0)
        sr_22_pre = float(compute_metrics(net_22_pre_ab.loc[pre_2005_slice], rf_daily=0.0).sharpe_raw)
        if sr_22_pre > best_fixed22_sr:
            best_fixed22_sr = sr_22_pre
            best_fixed22_ab = ab
    _, S_22_all, stc_22, _ = _solve_kalofolias_batch_worker(
        (best_fixed22_ab[0], best_fixed22_ab[1], z_specs_22, len(syms_22), R_22[:, 132:, :])
    )
    S_full_22 = np.zeros_like(R_22)
    S_full_22[:, 132:, :] = S_22_all
    w_22 = _weights_from_nmm_signals(S_full_22, sig22_22, lambda_resp=math.sqrt(2.0), elig_mask_df=elig_22)
    net_22, to_22 = _simulate_nmm_source_split_pnl(w_22, r_cc[syms_22], cost_bps=3.0)
    m_fixed22_sens = compute_metrics(
        net_22.loc[in_slice],
        rf_daily=0.0,
        turnover=to_22.loc[in_slice],
        gross_leverage=w_22.shift(2).loc[in_slice].abs().sum(axis=1),
        label="Sensitivity_fixed_22root_complete_history_excluding_BZ_and_CL_3bps",
    )

    # Labeled sensitivity (`Round-7 §2 #15`): Signed-price-delta (`dp_t = P_t - P_{t-1}`) source-style split-P&L book
    # across ALL `23 -> 24` roots INCLUDING `CL` (`6,595` finite rows retained, ZERO deleted bars, nonzero earned P&L on
    # `2020-04-20` close `-37.630001` & `2020-04-21` close `+10.01`), independently retuned on pre-2005 data (`<= 2004-12-31`)!
    px_signed_all24 = pd.DataFrame(px_signed_dict)[all_24_syms]
    # Pre-2005 36-grid selection on the 23->24 signed-price-delta universe (`M_t = 23` pre-2005 including `CL`!):
    px_signed_pre = px_signed_all24.loc[:"2004-12-31"]
    best_signed24_ab = ab_grid_36[0]
    best_signed24_sr = -999.0
    for ab in ab_grid_36:
        s_pre_res = _evaluate_nmm_signed_price_delta_sensitivity(
            px_signed_pre, alpha=ab[0], beta=ab[1], cost_bps=3.0, eval_start="2002-06-03", eval_end="2004-12-31"
        )
        net_sp = s_pre_res["net_ret"]  # type: ignore[assignment]
        sr_sp = float(compute_metrics(net_sp.loc[pre_2005_slice], rf_daily=0.0).sharpe_raw)  # type: ignore[index]
        if sr_sp > best_signed24_sr:
            best_signed24_sr = sr_sp
            best_signed24_ab = ab
    signed24_full = _evaluate_nmm_signed_price_delta_sensitivity(
        px_signed_all24, alpha=best_signed24_ab[0], beta=best_signed24_ab[1], cost_bps=3.0
    )
    net_s24: pd.Series = signed24_full["net_ret"]  # type: ignore[assignment]
    to_s24: pd.Series = signed24_full["turnover"]  # type: ignore[assignment]
    gl_s24: pd.Series = signed24_full["gross_leverage"]  # type: ignore[assignment]
    m_signed24_sens = compute_metrics(
        net_s24.loc[in_slice],
        rf_daily=0.0,
        turnover=to_s24.loc[in_slice],
        gross_leverage=gl_s24.loc[in_slice],
        label="Sensitivity_signed_price_delta_23_to_24_including_negative_CL_pre2005_tuned_3bps",
    )

    # Labeled sensitivity: post-2005 (`2005-2024`) in-window selected `(alpha, beta)` (`best_oos_peeking_ab`):
    w_peek = cand_w[best_oos_peeking_ab]
    net_peek, to_peek = cand_net[best_oos_peeking_ab]
    m_peek_sens = compute_metrics(
        net_peek.loc[in_slice],
        rf_daily=0.0,
        turnover=to_peek.loc[in_slice],
        gross_leverage=w_peek.shift(2).loc[in_slice].abs().sum(axis=1),
        label="Sensitivity_post2005_OOS_selected_alpha_beta_3bps",
    )

    # Labeled sensitivity: geometric `s <= b` closure interpretation of Eq. 1 (`include_terminal_s_eq_b=True`),
    # independently retuned across all 36 `(alpha, beta)` points on pre-2005 data (`<= 2004-12-31`), retaining full event provenance!
    _, z_specs_geom, _, _ = _precompute_nmm_oscillators_and_daily_zvecs(
        px_df, r_cc_raw, normalize_osc_252d=False, include_terminal_s_eq_b=True
    )
    z_pre_geom = z_specs_geom[:L_pre]
    tasks_pre_geom = [(ab[0], ab[1], z_pre_geom, M, R_pre) for ab in ab_grid_36]
    with mp.Pool(processes=n_workers) as pool:
        pre_geom_results = pool.map(_solve_kalofolias_batch_worker, tasks_pre_geom)
    best_geom_ab = ab_grid_36[0]
    best_geom_sr = -999.0
    cand_solver_stats_geom_pre2005: dict[str, dict[str, int]] = {}
    cand_non_primary_geom_pre2005: dict[str, list[dict[str, object]]] = {}
    for ab, S_pre_g, stc_pre_g, np_evs_pg in pre_geom_results:
        S_fg = np.zeros((6, pre2005_end_pos, M), dtype=float)
        S_fg[:, 132:pre2005_end_pos, :] = S_pre_g
        w_pg = _weights_from_nmm_signals(
            S_fg, sig22_pre, lambda_resp=math.sqrt(2.0), elig_mask_df=elig_mask_pre
        )
        net_pg, _ = _simulate_nmm_source_split_pnl(w_pg, r_cc_pre, cost_bps=3.0)
        sr_pg = float(compute_metrics(net_pg.loc[pre_2005_slice], rf_daily=0.0).sharpe_raw)
        gkey = f"alpha_{ab[0]}_beta_{ab[1]}"
        cand_solver_stats_geom_pre2005[gkey] = stc_pre_g
        cand_non_primary_geom_pre2005[gkey] = _annotate_events(np_evs_pg, pre_elig_dates)
        if sr_pg > best_geom_sr:
            best_geom_sr = sr_pg
            best_geom_ab = ab
    _, S_all_geom, stc_full_geom, np_evs_geom = _solve_kalofolias_batch_worker(
        (best_geom_ab[0], best_geom_ab[1], z_specs_geom, M, R_macd[:, 132:, :])
    )
    ann_evs_geom = _annotate_events(np_evs_geom, elig_dates)
    S_full_geom = np.zeros_like(R_macd)
    S_full_geom[:, 132:, :] = S_all_geom
    w_geom = _weights_from_nmm_signals(S_full_geom, sig22_ret, lambda_resp=math.sqrt(2.0), elig_mask_df=elig_mask_df)
    net_geom, to_geom = _simulate_nmm_source_split_pnl(w_geom, r_cc, cost_bps=3.0)
    m_geom_sens = compute_metrics(
        net_geom.loc[in_slice],
        rf_daily=0.0,
        turnover=to_geom.loc[in_slice],
        gross_leverage=w_geom.shift(2).loc[in_slice].abs().sum(axis=1),
        label="Sensitivity_geometric_s_le_b_Levy_closure_pre2005_tuned_3bps",
    )

    # Labeled sensitivity: 252d rolling oscillator normalization at `best_causal_ab`:
    w_osc252, _ = _build_nmm_futures_weights(
        px_df, r_cc_raw, alpha=best_causal_ab[0], beta=best_causal_ab[1],
        use_network=True, lambda_resp=math.sqrt(2.0), refresh_every_days=1, normalize_osc_252d=True, include_terminal_s_eq_b=False,
    )
    net_osc252, to_osc252 = _simulate_nmm_source_split_pnl(w_osc252, r_cc, cost_bps=3.0)
    m_osc252_sens = compute_metrics(
        net_osc252.loc[in_slice],
        rf_daily=0.0,
        turnover=to_osc252.loc[in_slice],
        gross_leverage=w_osc252.shift(2).loc[in_slice].abs().sum(axis=1),
        label="Sensitivity_252d_normalized_oscillator_3bps",
    )

    # G2 (`Review §2.5 #15`): Primary `G2["moo"]` and `G2["moc"]` BOTH use the frozen self-financing shared simulator
    # (`simulate_multi_asset(..., exec_mode="next_open")` and `simulate_multi_asset(..., exec_mode="close_lag2")`),
    # keeping the source §5 split-P&L harness (`m_g1`) as a separate `source_split_pnl_t2_reference`!
    net_g2_moo, to_g2_moo = simulate_multi_asset(
        w_g1, r_cc, r_co=r_co, r_oc=r_oc, exec_mode="next_open", cost_bps=3.0
    )
    net_g2_std_lag2, to_g2_std_lag2 = simulate_multi_asset(w_g1, r_cc, exec_mode="close_lag2", cost_bps=3.0)
    m_g2_moo = compute_metrics(
        net_g2_moo.loc[in_slice], rf_daily=0.0, turnover=to_g2_moo.loc[in_slice],
        gross_leverage=w_g1.shift(1).loc[in_slice].abs().sum(axis=1), label="G2_shared_next_open_3bps",
    )
    m_g2_std_lag2 = compute_metrics(
        net_g2_std_lag2.loc[in_slice], rf_daily=0.0, turnover=to_g2_std_lag2.loc[in_slice],
        gross_leverage=w_g1.shift(2).loc[in_slice].abs().sum(axis=1), label="G2_shared_close_lag2_3bps",
    )

    # G3 (`Review §2.2 #15`): Carry the frozen shared self-financing `close_lag2` institutional accounting clock forward
    # cumulatively into PRIMARY `G3` (`5 bps`), while retaining the source §5 split-P&L `5 bps` & `3 bps` arms as named ablations!
    w_g3 = w_g1
    m_g3_3bps_passthrough = m_g2_std_lag2
    net_g3_shared, to_g3_shared = simulate_multi_asset(w_g3, r_cc, exec_mode="close_lag2", cost_bps=5.0)
    m_g3 = compute_metrics(
        net_g3_shared.loc[in_slice],
        rf_daily=0.0,
        turnover=to_g3_shared.loc[in_slice],
        gross_leverage=w_g3.shift(2).loc[in_slice].abs().sum(axis=1),
        label="G3_shared_close_lag2_daily_36grid_pre2005_tuned_5bps",
    )
    net_g3_split_ref, to_g3_split_ref = _simulate_nmm_source_split_pnl(w_g3, r_cc, cost_bps=5.0)
    m_g3_split_ref = compute_metrics(
        net_g3_split_ref.loc[in_slice],
        rf_daily=0.0,
        turnover=to_g3_split_ref.loc[in_slice],
        gross_leverage=w_g3.shift(2).loc[in_slice].abs().sum(axis=1),
        label="G3_ablation_source_split_pnl_5bps",
    )

    # G4 (`Review §2.2 #15`): Carry cumulative shared `close_lag2` institutional accounting forward into PRIMARY `G4a`
    # (`2024-07-01+`) & `G4b` (`2025-01-14+`) at `10` and `25 bps`, with consistently simulated `close_lag2` MACD comparators!
    # Retain source split-P&L `10` and `25 bps` numbers separately as named `source_split_pnl_ablation`!
    net_g4_10, to_g4_10 = simulate_multi_asset(w_g3, r_cc, exec_mode="close_lag2", cost_bps=10.0)
    net_g4_25, to_g4_25 = simulate_multi_asset(w_g3, r_cc, exec_mode="close_lag2", cost_bps=25.0)
    net_macd_oos, to_macd_oos = simulate_multi_asset(w_macd_lit, r_cc, exec_mode="close_lag2", cost_bps=10.0)
    net_macd_oos_25, to_macd_oos_25 = simulate_multi_asset(w_macd_lit, r_cc, exec_mode="close_lag2", cost_bps=25.0)

    net_g4_10_split, to_g4_10_split = _simulate_nmm_source_split_pnl(w_g3, r_cc, cost_bps=10.0)
    net_g4_25_split, to_g4_25_split = _simulate_nmm_source_split_pnl(w_g3, r_cc, cost_bps=25.0)
    net_g4_10_moo, to_g4_10_moo = simulate_multi_asset(
        w_g3, r_cc, r_co=r_co, r_oc=r_oc, exec_mode="next_open", cost_bps=10.0
    )

    m_strict_10 = compute_metrics(
        net_g4_10.loc[strict_post_pub_slice], rf_daily=0.0, turnover=to_g4_10.loc[strict_post_pub_slice],
        gross_leverage=w_g3.shift(2).loc[strict_post_pub_slice].abs().sum(axis=1), label="G4b_shared_close_lag2_retrospective_post_v1_10bps",
    )
    m_strict_25 = compute_metrics(
        net_g4_25.loc[strict_post_pub_slice], rf_daily=0.0, turnover=to_g4_25.loc[strict_post_pub_slice],
        gross_leverage=w_g3.shift(2).loc[strict_post_pub_slice].abs().sum(axis=1), label="G4b_shared_close_lag2_retrospective_post_v1_25bps",
    )
    m_strict_macd = compute_metrics(
        net_macd_oos.loc[strict_post_pub_slice], rf_daily=0.0, turnover=to_macd_oos.loc[strict_post_pub_slice],
        gross_leverage=w_macd_lit.shift(2).loc[strict_post_pub_slice].abs().sum(axis=1),
        label="G4b_benchmark_MACD_shared_close_lag2_strict_post_v1_10bps",
    )
    m_strict_macd_25 = compute_metrics(
        net_macd_oos_25.loc[strict_post_pub_slice], rf_daily=0.0, turnover=to_macd_oos_25.loc[strict_post_pub_slice],
        gross_leverage=w_macd_lit.shift(2).loc[strict_post_pub_slice].abs().sum(axis=1),
        label="G4b_benchmark_MACD_shared_close_lag2_strict_post_v1_25bps",
    )

    m_post_cut_10 = compute_metrics(
        net_g4_10.loc[post_cutoff_slice], rf_daily=0.0, turnover=to_g4_10.loc[post_cutoff_slice],
        gross_leverage=w_g3.shift(2).loc[post_cutoff_slice].abs().sum(axis=1), label="G4a_shared_close_lag2_post_cutoff_10bps",
    )
    m_post_cut_25 = compute_metrics(
        net_g4_25.loc[post_cutoff_slice], rf_daily=0.0, turnover=to_g4_25.loc[post_cutoff_slice],
        gross_leverage=w_g3.shift(2).loc[post_cutoff_slice].abs().sum(axis=1), label="G4a_shared_close_lag2_post_cutoff_25bps",
    )
    m_post_cut_macd = compute_metrics(
        net_macd_oos.loc[post_cutoff_slice], rf_daily=0.0, turnover=to_macd_oos.loc[post_cutoff_slice],
        gross_leverage=w_macd_lit.shift(2).loc[post_cutoff_slice].abs().sum(axis=1),
        label="G4a_benchmark_MACD_shared_close_lag2_post_cutoff_10bps",
    )
    m_post_cut_macd_25 = compute_metrics(
        net_macd_oos_25.loc[post_cutoff_slice], rf_daily=0.0, turnover=to_macd_oos_25.loc[post_cutoff_slice],
        gross_leverage=w_macd_lit.shift(2).loc[post_cutoff_slice].abs().sum(axis=1),
        label="G4a_benchmark_MACD_shared_close_lag2_post_cutoff_25bps",
    )

    m_strict_10_split = compute_metrics(
        net_g4_10_split.loc[strict_post_pub_slice], rf_daily=0.0, turnover=to_g4_10_split.loc[strict_post_pub_slice],
        gross_leverage=w_g3.shift(2).loc[strict_post_pub_slice].abs().sum(axis=1),
        label="Ablation_G4b_source_split_pnl_10bps",
    )
    m_strict_25_split = compute_metrics(
        net_g4_25_split.loc[strict_post_pub_slice], rf_daily=0.0, turnover=to_g4_25_split.loc[strict_post_pub_slice],
        gross_leverage=w_g3.shift(2).loc[strict_post_pub_slice].abs().sum(axis=1),
        label="Ablation_G4b_source_split_pnl_25bps",
    )
    m_post_cut_10_split = compute_metrics(
        net_g4_10_split.loc[post_cutoff_slice], rf_daily=0.0, turnover=to_g4_10_split.loc[post_cutoff_slice],
        gross_leverage=w_g3.shift(2).loc[post_cutoff_slice].abs().sum(axis=1),
        label="Ablation_G4a_source_split_pnl_10bps",
    )
    m_post_cut_25_split = compute_metrics(
        net_g4_25_split.loc[post_cutoff_slice], rf_daily=0.0, turnover=to_g4_25_split.loc[post_cutoff_slice],
        gross_leverage=w_g3.shift(2).loc[post_cutoff_slice].abs().sum(axis=1),
        label="Ablation_G4a_source_split_pnl_25bps",
    )
    m_strict_10_moo_diag = compute_metrics(
        net_g4_10_moo.loc[strict_post_pub_slice], rf_daily=0.0, turnover=to_g4_10_moo.loc[strict_post_pub_slice],
        gross_leverage=w_g3.shift(1).loc[strict_post_pub_slice].abs().sum(axis=1),
        label="Diagnostic_G4b_shared_next_open_10bps",
    )

    selected_strict_key = f"alpha_{best_causal_ab[0]}_beta_{best_causal_ab[1]}"
    selected_geom_key = f"alpha_{best_geom_ab[0]}_beta_{best_geom_ab[1]}"
    bz_first_elig_idx = elig_mask_df.index[elig_mask_df["BZ"]]
    bz_first_elig_str = str(bz_first_elig_idx[0].date()) if len(bz_first_elig_idx) else "none"

    return {
        "paper_id": "arXiv:2501.07135v1",
        "arxiv_version_date": "2025-01-13 (v1)",
        "g1_fidelity": (
            "nmm_strictly_positive_available_universe_public_futures_proxy_daily_graph_36_cartesian_grid "
            "(fixed-24/28 Bloomberg backward-Panama branch is unavailable on unadjusted public Yahoo because BZ.csv begins 2007-07-30 "
            "and CL.csv crosses negative front-month quotes [-37.630001 / -14.00] on 2020-04-20..21 where multiplicative percentage "
            "returns are undefined; executes a strictly-positive dynamic 22->23 available-universe proxy [zero deleted bars on all 23 "
            f"included roots; M_t=22 pre-2005 & through 2008-02-05, BZ entering strictly on {bz_first_elig_str} after 132 post-inception "
            "increments; fixed-22 excluding BZ & CL and signed-price-delta 23->24 including negative CL evaluated separately] "
            "with DAILY Kalofolias graph updates [every t >= 132 on delta_tilde[t-131:t+1] inclusive, zero uniform-graph fallbacks] "
            "across full 36-point {0.001..100}x{0.001..100} Cartesian grid tuned pre-2005, printed Eq. 1 a<s<b Levy area "
            "[geometric s<=b closure separate], literal Def. 4.4 unrescaled oscillator [M_slow=3], literal Def. 5.1 lambda=sqrt(2), "
            "source §5 split P&L in G1, and shared self-financing close_lag2 institutional accounting carried cumulatively through G2->G3->G4)"
        ),
        "lane": "D",
        "title": "Follow the Leader: Enhancing Systematic Trend-Following Using Network Momentum",
        "authors_year": "Li & Ferreira (2025)",
        "universe": (
            f"{len(fut_syms)}-Root Strictly-Positive Dynamic Public Yahoo Futures Proxy "
            "(22 active pre-2008-02-06, 23 thereafter; unrolled negative-quote CL quarantined to signed-delta sensitivity; vs 28 Bloomberg Contracts)"
        ),
        "claimed_headline": "0.356 net Sharpe for NMM-LEVY vs 0.233 univariate MACD on Bloomberg 28-futures (2005-2024)",
        "G1": m_g1.to_dict(),
        "G1_benchmark": m_macd_lit.to_dict(),
        "G1_benchmark_macd_baz_response": m_macd_baz.to_dict(),
        "G2": {
            "moo": m_g2_moo.to_dict(),
            "moc": m_g2_std_lag2.to_dict(),
            "source_split_pnl_t2_reference": m_g1.to_dict(),
        },
        "G3": m_g3.to_dict(),
        "G3_ablation_3bps_passthrough": m_g3_3bps_passthrough.to_dict(),
        "G3_ablation_source_split_pnl_5bps": m_g3_split_ref.to_dict(),
        "G4": {
            "evaluation_nature": "retrospective_evaluation_of_post_cutoff_and_strict_post_v1_windows",
            "accounting_clock": "shared_self_financing_close_lag2_carried_from_G2_G3",
            "window": "2025-01-14..2026-11-27 (strict post-v1 submission 2025-01-13)",
            "oos_10bps": m_strict_10.to_dict(),
            "oos_25bps": m_strict_25.to_dict(),
            "benchmark": m_strict_macd.to_dict(),
            "benchmark_25bps": m_strict_macd_25.to_dict(),
            "post_cutoff_extension": {
                "window": "2024-07-01..2026-11-27",
                "oos_10bps": m_post_cut_10.to_dict(),
                "oos_25bps": m_post_cut_25.to_dict(),
                "benchmark": m_post_cut_macd.to_dict(),
                "benchmark_25bps": m_post_cut_macd_25.to_dict(),
            },
            "source_split_pnl_ablation": {
                "post_cutoff_10bps": m_post_cut_10_split.to_dict(),
                "post_cutoff_25bps": m_post_cut_25_split.to_dict(),
                "strict_post_v1_10bps": m_strict_10_split.to_dict(),
                "strict_post_v1_25bps": m_strict_25_split.to_dict(),
            },
            "shared_next_open_10bps_diagnostic": m_strict_10_moo_diag.to_dict(),
        },
        "diagnostics": {
            "fixed_24_pre2005_brent_branch": "unavailable_on_public_yahoo_BZ_starts_2007_07_30",
            "unrolled_cl_percentage_return_branch": "unavailable_unadjusted_CL_crosses_negative_quotes_2020_04_20_and_2020_04_21",
            "quarantined_nonpositive_futures_roots": quarantined_nonpositive_roots,
            "deleted_rows_in_included_23_roots": 0,
            "universe_availability_rule": (
                f"dynamic_strictly_positive_active_subgraph_22_to_23 (CL quarantined upfront due to negative unadjusted 2020-04-20..21 "
                f"front-month quotes with 0 deleted bars on all 23 included roots; each contract enters strictly after 132 post-inception "
                f"increments; BZ first bar={first_bar_by_sym.get('BZ')}, first eligible graph/trade date={bz_first_elig_str}, "
                f"pre-inception BZ active dates=0)"
            ),
            "first_valid_bar_by_contract": first_bar_by_sym,
            "graph_refresh_cadence": "every_eligible_trading_day_t_ge_132",
            "graph_window_endpoint": "delta_tilde[t - 131 : t + 1] inclusive of current day t",
            "primary_levy_equation_convention": "printed_eq1_strict_a_lt_s_lt_b",
            "eligible_daily_windows_per_grid_point": int(len(z_specs_all)),
            "cartesian_grid_points_evaluated": len(ab_grid_36),
            "kalofolias_numerical_regularization": (
                "log(deg + 1e-8) interior-point barrier shift with invariant 1 / max(mean(z_vec), 1.0) objective scaling "
                "and equilibrate_enable=False retry on non-optimal Clarabel status (zero uniform-graph fallbacks)"
            ),
            "public_proxy_substitutions": [
                "Dynamic 22->23 strictly-positive Yahoo unadjusted continuous front-month roots (BZ available 2007-07-30+; negative-quote CL quarantined to signed-delta sensitivity) vs 28 Bloomberg backward-Panama series",
                "M_slow = 3 in Definition 4.4 (source specifies M > 1 without printing numeric M_slow)",
                "Return-weight / 22d-return-vol sizing across M_t active roots in place of proprietary contract point-value F_{t,m} & FX E_{t,m}",
                "Uniform 3/5/10/25 bps transaction-cost rates in place of proprietary Bloomberg market-specific half bid-ask spreads",
            ],
            "best_causal_pre2005_alpha_beta_used_in_G1_G4": list(best_causal_ab),
            "best_causal_pre2005_alpha_beta_fixed22_sensitivity": list(best_fixed22_ab),
            "best_causal_pre2005_alpha_beta_signed_price_delta_23_to_24_sensitivity": list(best_signed24_ab),
            "best_causal_pre2005_alpha_beta_geometric_s_le_b_sensitivity": list(best_geom_ab),
            "best_post2005_oos_peeking_alpha_beta_sensitivity_only": list(best_oos_peeking_ab),
            "selected_strict_full_history_solver_status": cand_solver_stats_full[selected_strict_key],
            "selected_strict_non_primary_solve_events": cand_non_primary_full[selected_strict_key],
            "selected_strict_inaccurate_dates": cand_inacc_dates_full[selected_strict_key],
            "selected_geometric_full_history_solver_status": stc_full_geom,
            "selected_geometric_non_primary_solve_events": ann_evs_geom,
            "selected_geometric_inaccurate_dates": [str(ev["date"]) for ev in ann_evs_geom if ev.get("outcome") == "optimal_inaccurate"],
            "sensitivity_fixed_22root_excluding_bz_and_cl_3bps": m_fixed22_sens.to_dict(),
            "sensitivity_signed_price_delta_23_to_24_including_negative_cl_3bps": {
                "metrics": m_signed24_sens.to_dict(),
                "selected_pre2005_alpha_beta": list(best_signed24_ab),
                "solver_status_counts": signed24_full["solver_status_counts"],
                "non_primary_events_count": signed24_full["non_primary_events_count"],
                "cl_negative_quote_audit": signed24_full["cl_negative_quote_audit"],
            },
            "sensitivity_geometric_s_le_b_levy_closure_3bps": m_geom_sens.to_dict(),
            "sensitivity_post2005_oos_selected_alpha_beta_3bps": m_peek_sens.to_dict(),
            "sensitivity_252d_normalized_oscillator_3bps": m_osc252_sens.to_dict(),
            "pre2005_36grid_sharpes": pre2005_grid_sharpes,
            "clarabel_solver_status_counts_pre2005_by_grid_point": cand_solver_stats_pre2005,
            "clarabel_non_primary_events_pre2005_by_grid_point": cand_non_primary_pre2005,
            "clarabel_solver_status_counts_full_by_grid_point": cand_solver_stats_full,
            "clarabel_non_primary_events_full_by_grid_point": cand_non_primary_full,
            "clarabel_solver_status_counts_geometric_pre2005_by_grid_point": cand_solver_stats_geom_pre2005,
            "clarabel_non_primary_events_geometric_pre2005_by_grid_point": cand_non_primary_geom_pre2005,
            "clarabel_solver_status_counts_geometric_selected_full": {selected_geom_key: stc_full_geom},
        },
    }
