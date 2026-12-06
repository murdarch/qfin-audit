"""Paper #1 clean-room public-data proxy rerun & G1-G4 audit: Shu, Yu, & Mulvey (arXiv:2402.05272v3, Sep 2024).

Source contract & public-proxy disclosure:
- Primary paper ("Downside Risk Reduction Using Regime-Switching Signals: A Statistical Jump Model
  Approach", v3 PDF header dated September 17, 2024) evaluates Bloomberg SPX Total Return + Global
  Financial Data (GFD) T-bill from 1990-01-02..2023-12-29 using 3000-day (~12y) training,
  exact 3000-day trailing DP inference per day (§3.4.2), 8-year validation (`VAL_WINDOW=2016`),
  6-month refits (`REFIT_STEP=126`), `n_init=10`, 1-day trade implementation delay (`close_lag2`),
  and 10 bps one-way equity transaction cost.
- Licensed Bloomberg/GFD pre-1988 total-return history and the exact unpublished candidate `lambda`
  grid are unavailable in an open public repo; we run on public `^SP500TR` (`1988-01-04..1993-01-29`)
  spliced into `SPY` (`1993-02-01..2026-11-27`) + `^IRX` with an illustrative log-spaced `CANDIDATE_LAMBDAS`
  grid, explicitly labeled `public_proxy` throughout.
- G4 separates:
  (a) `post_cutoff`: `2024-01-02..2026-11-27` (after paper's `2023-12-29` data cutoff), and
  (b) `strict_post_pub`: `2024-09-18..2026-11-27` (strictly after v3 PDF header date `2024-09-17`).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from qfin_audit.metrics import build_adjusted_ohlc_returns, compute_metrics, simulate_multi_asset

TRAIN_WINDOW = 3000   # ~12 years daily training & exact trailing online DP inference window (§3.4.2)
REFIT_STEP = 126      # 6-month refit cadence
VAL_WINDOW = 2016     # 8-year validation lookback
N_INIT_JM = 10        # 10 k-means++ initializations
MAX_ITER_JM = 200     # Coordinate-descent iteration cap with explicit state-equality & 1e-8 objective convergence check
CANDIDATE_LAMBDAS = (10.0, 25.0, 50.0, 75.0, 100.0, 150.0)


def compute_jm_features(excess_ret: pd.Series, log_dd: bool = False) -> pd.DataFrame:
    """Compute Table 2 EWM features (`2402.05272v3` §3.4.1 / Table 2):
    - Primary (`log_dd=False`, literal Table 2): unlogged `EWM-DD(hl=10)`, `Sortino(hl=20)`, `Sortino(hl=60)`.
    - Sensitivity (`log_dd=True`, author `jumpmodels` repo `ver='v0'` variant): `log(EWM-DD(hl=10))`.
    """
    down_sq = np.minimum(excess_ret.to_numpy(dtype=float), 0.0) ** 2
    s_down = pd.Series(down_sq, index=excess_ret.index)

    dd10_raw = np.sqrt(s_down.ewm(halflife=10, adjust=True).mean())
    dd20 = np.sqrt(s_down.ewm(halflife=20, adjust=True).mean()).clip(lower=1e-8)
    dd60 = np.sqrt(s_down.ewm(halflife=60, adjust=True).mean()).clip(lower=1e-8)

    m20 = excess_ret.ewm(halflife=20, adjust=True).mean()
    m60 = excess_ret.ewm(halflife=60, adjust=True).mean()

    feat1 = np.log(dd10_raw.clip(lower=1e-8)) if log_dd else dd10_raw
    col1 = "dd10_log" if log_dd else "dd10"
    feats = pd.DataFrame(
        {
            col1: feat1,
            "sort20": m20 / dd20,
            "sort60": m60 / dd60,
        },
        index=excess_ret.index,
    )
    return feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _dp_viterbi_2state(loss0: np.ndarray, loss1: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """Exact O(T) dynamic programming solver for K=2 Jump Model state sequence."""
    T = len(loss0)
    back0 = np.empty(T, dtype=np.int8)
    back1 = np.empty(T, dtype=np.int8)

    v0 = float(loss0[0])
    v1 = float(loss1[0])
    back0[0] = 0
    back1[0] = 1

    for t in range(1, T):
        l0 = float(loss0[t])
        l1 = float(loss1[t])
        c00 = v0
        c10 = v1 + lam
        if c00 <= c10:
            nv0 = l0 + c00
            back0[t] = 0
        else:
            nv0 = l0 + c10
            back0[t] = 1

        c11 = v1
        c01 = v0 + lam
        if c11 <= c01:
            nv1 = l1 + c11
            back1[t] = 1
        else:
            nv1 = l1 + c01
            back1[t] = 0

        v0, v1 = nv0, nv1

    states = np.empty(T, dtype=np.int8)
    if v0 <= v1:
        states[T - 1] = 0
        best_obj = v0
    else:
        states[T - 1] = 1
        best_obj = v1

    for t in range(T - 1, 0, -1):
        states[t - 1] = back0[t] if states[t] == 0 else back1[t]

    return states, best_obj


def _online_terminal_states_2state(loss0: np.ndarray, loss1: np.ndarray, lam: float) -> np.ndarray:
    """Causal forward DP value filter over prefix `0..t` returning `hat{s}_t = argmin_k V_t(k)`."""
    T = len(loss0)
    out = np.empty(T, dtype=np.int8)
    v0 = float(loss0[0])
    v1 = float(loss1[0])
    out[0] = 0 if v0 <= v1 else 1
    for t in range(1, T):
        nv0 = float(loss0[t]) + (v0 if v0 <= v1 + lam else v1 + lam)
        nv1 = float(loss1[t]) + (v1 if v1 <= v0 + lam else v0 + lam)
        v0, v1 = nv0, nv1
        out[t] = 0 if v0 <= v1 else 1
    return out


def _trailing_window_terminal_states_2state(
    loss0: np.ndarray, loss1: np.ndarray, lam: float, window_len: int, start_eval_idx: int
) -> np.ndarray:
    """Exact §3.4.2 fixed-length `window_len` (`3000d`) trailing DP terminal-state inference for all `t >= start_eval_idx`.

    For each date `j` in `[start_eval_idx, len(loss0))`, runs the forward DP strictly on the exact
    `window_len` observations `[j - window_len + 1 : j + 1]` rather than an expanding refit-block prefix!
    Vectorized across all `M = len - start_eval_idx` evaluation dates in `window_len` steps.
    """
    n_eval = len(loss0) - start_eval_idx
    if n_eval <= 0:
        return np.empty(0, dtype=np.int8)
    # Build (window_len, n_eval) views via sliding_window_view
    # Window ending at `j` has slice `[j - window_len + 1 : j + 1]`, starting at `start_eval_idx - window_len + 1`
    lo_base = start_eval_idx - window_len + 1
    w0 = np.lib.stride_tricks.sliding_window_view(loss0[lo_base:], window_len)  # shape (n_eval, window_len)
    w1 = np.lib.stride_tricks.sliding_window_view(loss1[lo_base:], window_len)

    v0 = w0[:, 0].astype(float, copy=True)
    v1 = w1[:, 0].astype(float, copy=True)
    for step in range(1, window_len):
        nv0 = w0[:, step] + np.minimum(v0, v1 + lam)
        nv1 = w1[:, step] + np.minimum(v1, v0 + lam)
        v0, v1 = nv0, nv1
    return np.where(v0 <= v1, 0, 1).astype(np.int8)


def fit_jump_model_2state_with_stats(
    X_train: np.ndarray,
    excess_train: np.ndarray,
    lam: float,
    rng: np.random.Generator,
    n_init: int = N_INIT_JM,
    max_iter: int = MAX_ITER_JM,
    tol: float = 1e-8,
    init_centers: list[tuple[np.ndarray, np.ndarray]] | None = None,
    state_sort_rule: str = "paper_cum_excess_return",
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Coordinate descent 2-state Jump Model matching pinned `jumpmodels/jump.py:317-344, 505-529`.

    Key source-fidelity guarantees (`Review §2.1 #1`):
    1. **Iterative finite-centroid retention (`jump.py:329`, `weighted_mean_cluster(..., fill_na_mean=centers_)`)**:
       During iterative M-steps, an empty state retains its previous **finite** centroid (`theta0` / `theta1`),
       allowing subsequent Viterbi E-steps to repopulate a temporarily emptied state once the occupied state's
       centroid shifts! Terminal empty states are converted to `NaN` (`+inf` online loss) **only after**
       selecting the minimum-objective initialization across starts.
    2. **Explicit bull/bear state-sorting convention**:
       `state_sort_rule="paper_cum_excess_return"` (default) follows `2402.05272v3` §3.4.1 cumulative excess
       return `sum(excess_train[mask])` (explicitly distinguished from `package_mean_excess_return` `mean(excess_train[mask])`,
       which is non-identical when cluster sample sizes differ).
    """
    T, D = X_train.shape
    best_obj = float("inf")
    best_states = np.zeros(T, dtype=np.int8)
    best_outcome = "hit_max_iter"
    converged_nondegenerate_runs = 0
    degenerate_empty_cluster_runs = 0
    repopulated_runs = 0
    hit_max_iter_runs = 0
    max_iters_used = 0

    starts_to_run = len(init_centers) if init_centers is not None else n_init

    for init_i in range(starts_to_run):
        if init_centers is not None:
            theta0 = np.asarray(init_centers[init_i][0], dtype=float).reshape(D).copy()
            theta1 = np.asarray(init_centers[init_i][1], dtype=float).reshape(D).copy()
        else:
            idx0 = int(rng.integers(0, T))
            c0 = X_train[idx0]
            dist_sq = np.sum((X_train - c0) ** 2, axis=1)
            total_d = float(dist_sq.sum())
            idx1 = int(rng.choice(T, p=dist_sq / total_d)) if total_d > 0 else ((idx0 + T // 2) % T)
            theta0 = c0.copy()
            theta1 = X_train[idx1].copy()

        # Initial E-step (`jump.py:509`): requires finite initial centers
        loss0 = 0.5 * np.sum(np.square(X_train - theta0), axis=1)
        loss1 = 0.5 * np.sum(np.square(X_train - theta1), axis=1)
        states, obj = _dp_viterbi_2state(loss0, loss1, lam)

        saw_empty_mid_loop = not bool((states == 0).any() and (states == 1).any())
        prev_states: np.ndarray | None = None
        prev_obj = float("inf")
        num_iter = 0

        # Exact `jump.py:329, 512-520` M -> E coordinate-descent loop:
        # Empty states retain their previous FINITE centroid (`fill_na_mean=centers_`) during iteration
        # so the subsequent E-step can repopulate the emptied cluster!
        while (
            num_iter < max_iter
            and (prev_states is None or not np.array_equal(states, prev_states))
            and (prev_obj - obj > tol)
        ):
            num_iter += 1
            max_iters_used = max(max_iters_used, num_iter)
            prev_states = states.copy()
            prev_obj = obj

            mask0 = states == 0
            mask1 = ~mask0
            if not (mask0.any() and mask1.any()):
                saw_empty_mid_loop = True
            if mask0.any():
                theta0 = X_train[mask0].mean(axis=0)
            if mask1.any():
                theta1 = X_train[mask1].mean(axis=0)

            loss0 = 0.5 * np.sum(np.square(X_train - theta0), axis=1)
            loss1 = 0.5 * np.sum(np.square(X_train - theta1), axis=1)
            states, obj = _dp_viterbi_2state(loss0, loss1, lam)

        both_occupied = bool((states == 0).any() and (states == 1).any())
        if both_occupied and saw_empty_mid_loop:
            repopulated_runs += 1
        if not both_occupied:
            outcome = "degenerate_empty_cluster"
            degenerate_empty_cluster_runs += 1
        elif num_iter >= max_iter and prev_states is not None and not np.array_equal(states, prev_states) and (prev_obj - obj > tol):
            outcome = "hit_max_iter"
            hit_max_iter_runs += 1
        else:
            outcome = "converged_nondegenerate"
            converged_nondegenerate_runs += 1

        if obj < best_obj:
            best_obj = obj
            best_states = states.copy()
            best_outcome = outcome

    # Recompute terminal centers AFTER selecting the winning initialization (`jump.py:524-529`),
    # exposing genuinely empty terminal states as `NaN` only post-selection!
    mask_b0 = best_states == 0
    mask_b1 = best_states == 1
    best_theta0 = X_train[mask_b0].mean(axis=0) if mask_b0.any() else np.full(D, np.nan)
    best_theta1 = X_train[mask_b1].mean(axis=0) if mask_b1.any() else np.full(D, np.nan)

    stats = {
        "n_init": starts_to_run,
        "best_objective": float(best_obj),
        "winning_outcome": best_outcome,
        "winning_is_nondegenerate": bool(best_outcome == "converged_nondegenerate"),
        "converged_runs": converged_nondegenerate_runs,
        "converged_nondegenerate_runs": converged_nondegenerate_runs,
        "repopulated_after_empty_runs": repopulated_runs,
        "degenerate_empty_cluster_runs": degenerate_empty_cluster_runs,
        "hit_max_iter_runs": hit_max_iter_runs,
        "max_iters_used": max_iters_used,
        "state_sort_rule": state_sort_rule,
    }
    if state_sort_rule == "package_mean_excess_return":
        score0 = float(excess_train[mask_b0].mean()) if mask_b0.any() else float("-inf")
        score1 = float(excess_train[mask_b1].mean()) if mask_b1.any() else float("-inf")
    else:
        score0 = float(excess_train[mask_b0].sum()) if mask_b0.any() else float("-inf")
        score1 = float(excess_train[mask_b1].sum()) if mask_b1.any() else float("-inf")
    if score1 > score0:
        return best_theta1, best_theta0, stats
    return best_theta0, best_theta1, stats


def fit_jump_model_2state(
    X_train: np.ndarray,
    excess_train: np.ndarray,
    lam: float,
    rng: np.random.Generator,
    n_init: int = N_INIT_JM,
    max_iter: int = MAX_ITER_JM,
) -> tuple[np.ndarray, np.ndarray]:
    t0, t1, _ = fit_jump_model_2state_with_stats(X_train, excess_train, lam, rng=rng, n_init=n_init, max_iter=max_iter)
    return t0, t1


def generate_online_regime_table(
    excess_ret: pd.Series,
    lambdas: tuple[float, ...] = CANDIDATE_LAMBDAS,
    train_window: int = TRAIN_WINDOW,
    refit_step: int = REFIT_STEP,
    seed: int = 42,
    log_dd: bool = False,
    clip_std: float | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Generate causal online-inferred bear-state indicators using exact `train_window` trailing DP (§3.4.2).

    Primary (`log_dd=False, clip_std=None`) follows `2402.05272v3` §2 & §3.4.1 / Table 2 literally:
    unlogged `EWM-DD(hl=10)` and direct standardization with NO outlier clipping/winsorization!
    """
    feats = compute_jm_features(excess_ret, log_dd=log_dd)
    F = feats.to_numpy(dtype=float)
    ex = excess_ret.to_numpy(dtype=float)
    n = len(excess_ret)
    rng = np.random.default_rng(seed)

    state_mat = {lam: np.full(n, np.nan, dtype=float) for lam in lambdas}
    total_fits = 0
    total_inits = 0
    total_converged_nondeg = 0
    total_repopulated = 0
    total_degenerate_empty = 0
    total_hit_cap = 0
    winning_nondeg_fits = 0
    winning_degenerate_fits = 0
    global_max_iters = 0

    for refit_idx in range(train_window, n, refit_step):
        tr_start = refit_idx - train_window
        F_tr = F[tr_start:refit_idx]
        ex_tr = ex[tr_start:refit_idx]

        blk_end = min(refit_idx + refit_step, n)
        # Need `[refit_idx - train_window + 1 : blk_end]` so every date `j in [refit_idx, blk_end)`
        # has its exact trailing `train_window` (`3000d`) slice `[j - train_window + 1 : j + 1]`!
        slice_lo = refit_idx - train_window + 1
        F_span_raw = F[slice_lo:blk_end]

        if clip_std is not None:
            mu_raw = F_tr.mean(axis=0)
            sd_raw = F_tr.std(axis=0, ddof=1)
            sd_raw = np.where(sd_raw <= 1e-12, 1.0, sd_raw)
            clip_lo = mu_raw - float(clip_std) * sd_raw
            clip_hi = mu_raw + float(clip_std) * sd_raw
            F_tr_proc = np.clip(F_tr, clip_lo, clip_hi)
            F_span_proc = np.clip(F_span_raw, clip_lo, clip_hi)
        else:
            F_tr_proc = F_tr
            F_span_proc = F_span_raw

        mu = F_tr_proc.mean(axis=0)
        sd = F_tr_proc.std(axis=0, ddof=1)
        sd = np.where(sd <= 1e-12, 1.0, sd)
        X_tr = (F_tr_proc - mu) / sd
        X_span = (F_span_proc - mu) / sd

        for lam in lambdas:
            theta_bull, theta_bear, fit_st = fit_jump_model_2state_with_stats(
                X_tr, ex_tr, lam, rng=rng, n_init=N_INIT_JM, max_iter=MAX_ITER_JM
            )
            total_fits += 1
            total_inits += fit_st["n_init"]
            total_converged_nondeg += fit_st["converged_nondegenerate_runs"]
            total_repopulated += fit_st["repopulated_after_empty_runs"]
            total_degenerate_empty += fit_st["degenerate_empty_cluster_runs"]
            total_hit_cap += fit_st["hit_max_iter_runs"]
            if fit_st["winning_is_nondegenerate"]:
                winning_nondeg_fits += 1
            elif fit_st["winning_outcome"] == "degenerate_empty_cluster":
                winning_degenerate_fits += 1
            global_max_iters = max(global_max_iters, fit_st["max_iters_used"])

            loss0 = (
                0.5 * np.sum(np.square(X_span - theta_bull), axis=1)
                if not np.isnan(theta_bull).any()
                else np.full(len(X_span), float("inf"))
            )
            loss1 = (
                0.5 * np.sum(np.square(X_span - theta_bear), axis=1)
                if not np.isnan(theta_bear).any()
                else np.full(len(X_span), float("inf"))
            )
            online_states = _trailing_window_terminal_states_2state(
                loss0, loss1, lam, window_len=train_window, start_eval_idx=train_window - 1
            )
            state_mat[lam][refit_idx:blk_end] = online_states

    conv_diag = {
        "feature_spec": "log_dd_clipped_3sd_sensitivity" if (log_dd or clip_std is not None) else "published_table2_unlogged_dd_no_clipping",
        "bull_bear_state_naming_rule": (
            "paper_sec34_cumulative_excess_return_sum "
            "(2402.05272v3 §3.4.1 cumulative training excess return, distinct from jumpmodels mean-return sorter when cluster counts differ)"
        ),
        "empty_centroid_iteration_rule": "retain_previous_finite_center_during_M_expose_NaN_only_post_selection",
        "total_refit_lambda_fits": total_fits,
        "winning_nondegenerate_fits": winning_nondeg_fits,
        "winning_degenerate_single_cluster_fits": winning_degenerate_fits,
        "total_kmeanspp_inits": total_inits,
        "converged_nondegenerate_inits": total_converged_nondeg,
        "repopulated_after_empty_inits": total_repopulated,
        "degenerate_empty_cluster_inits": total_degenerate_empty,
        "hit_max_iter_inits": total_hit_cap,
        "converged_nondegenerate_fraction": round(total_converged_nondeg / max(total_inits, 1), 6),
        "degenerate_empty_cluster_fraction": round(total_degenerate_empty / max(total_inits, 1), 6),
        "max_coord_descent_iters_used": global_max_iters,
        "max_iter_cap": MAX_ITER_JM,
    }
    return pd.DataFrame(state_mat, index=excess_ret.index), conv_diag


def select_cv_weights(
    online_bear_states: pd.DataFrame,
    risky_ret: pd.Series,
    rf_ret: pd.Series,
    val_window: int = VAL_WINDOW,
    val_cost_bps: float = 10.0,
) -> pd.Series:
    """Monthly time-series CV over trailing 8y online-inferred states (Section 3.4.3)."""
    common_idx = online_bear_states.dropna(how="all").index
    states = online_bear_states.reindex(common_idx)
    r_risky = risky_ret.reindex(common_idx).fillna(0.0)
    r_rf = rf_ret.reindex(common_idx).fillna(0.0)

    cand_ex_ret = {}
    for lam in states.columns:
        w_cand = (1.0 - states[lam]).clip(0.0, 1.0)
        w_exec = w_cand.shift(2)
        to_oneway = w_exec.diff().abs().fillna(0.0)
        gross = w_exec * r_risky + (1.0 - w_exec) * r_rf
        net = gross - to_oneway * (val_cost_bps / 10000.0)
        cand_ex_ret[lam] = net - r_rf
    cand_ex_df = pd.DataFrame(cand_ex_ret, index=common_idx)

    months = pd.Series(common_idx.to_period("M"), index=common_idx)
    month_starts = common_idx[months != months.shift(1)]

    chosen_lam = pd.Series(np.nan, index=common_idx, dtype=float)
    for m_start in month_starts:
        loc = common_idx.get_loc(m_start)
        if loc < val_window:
            continue
        win_slice = cand_ex_df.iloc[loc - val_window : loc]
        means = win_slice.mean(axis=0)
        stds = win_slice.std(axis=0, ddof=1).replace(0.0, np.nan)
        sharpes = (means / stds) * math.sqrt(252)
        chosen_lam.iloc[loc] = float(sharpes.fillna(-999.0).idxmax())

    active_lam = chosen_lam.ffill()
    valid = active_lam.notna()
    w_target = pd.Series(np.nan, index=common_idx, dtype=float)
    for dt in common_idx[valid]:
        w_target.loc[dt] = 1.0 - float(states.loc[dt, active_lam.loc[dt]])

    return w_target.dropna()


def _clock_aligned_01_risky_exposure(
    w_decide: pd.Series, index_ref: pd.Index, exec_mode: str = "close_lag2"
) -> pd.Series:
    """Return clock-aligned binary risky-asset (`SPY` / `^SP500TR`) exposure earned on each return bar `t` (`Round-10 §2.1`):
    - `close_lag2` (`MOC`): `w_decide.shift(2)` earns `r_cc[t]`,
    - `close_lag1` / `next_open`: `w_decide.shift(1)` earns day `t`'s risky exposure,
    - `same_close`: `w_decide` earns `r_cc[t]`.
    """
    w_al = w_decide.reindex(index_ref).ffill().fillna(0.0)
    lag = 0 if exec_mode == "same_close" else (2 if exec_mode == "close_lag2" else 1)
    return (w_al.shift(lag).fillna(0.0) if lag > 0 else w_al).astype(float)


def _simulate_01_spy_self_financing(
    w_decide: pd.Series,
    spy_ohlc: pd.DataFrame,
    rf_daily: pd.Series,
    exec_mode: str = "close_lag2",
    cost_bps: float = 10.0,
) -> tuple[pd.Series, pd.Series]:
    """Self-financing 0/1 risky-vs-cash simulation via shared `simulate_multi_asset`."""
    w_df = pd.DataFrame({"SPY": w_decide})
    reb = w_decide.diff().abs().fillna(1.0) > 1e-9
    r_cc = pd.DataFrame({"SPY": spy_ohlc["r_cc"]})
    r_co = pd.DataFrame({"SPY": spy_ohlc["r_co"]})
    r_oc = pd.DataFrame({"SPY": spy_ohlc["r_oc"]})
    net, to_oneway = simulate_multi_asset(
        w_df,
        r_cc,
        r_co=r_co,
        r_oc=r_oc,
        exec_mode=exec_mode,
        cost_bps=cost_bps,
        rf_daily=rf_daily,
        accrue_cash_rf=True,
        rebalance_mask=reb,
    )
    return net, to_oneway * 0.5  # Shu's round-trip turnover convention


def run_paper1_audit(raw_dir: Path) -> dict:
    """Execute G1-G4 public-proxy audit on Shu, Yu, & Mulvey (arXiv:2402.05272v3, PDF dated 2024-09-17)."""
    sp500tr = build_adjusted_ohlc_returns(pd.read_csv(raw_dir / "SP500TR.csv"))
    spy = build_adjusted_ohlc_returns(pd.read_csv(raw_dir / "SPY.csv"))
    irx_df = pd.read_csv(raw_dir / "IRX.csv")
    irx_df["date"] = pd.to_datetime(irx_df["date"])
    rf_daily = (irx_df.sort_values("date").set_index("date")["close"].astype(float) / 100.0) / 252.0

    pre_spy = sp500tr.loc[:"1993-01-29", ["r_cc", "r_co", "r_oc"]]
    post_spy = spy.loc["1993-02-01":, ["r_cc", "r_co", "r_oc"]]
    spliced_ohlc = pd.concat([pre_spy, post_spy], axis=0).dropna(subset=["r_cc"])
    rf_al = rf_daily.reindex(spliced_ohlc.index).ffill().fillna(0.0)

    r_tr = spliced_ohlc["r_cc"]
    # Primary G1-G4: published Table-2 unlogged `DD(hl=10)` and unclipped standardization (`log_dd=False, clip_std=None`)!
    online_states, conv_diag = generate_online_regime_table(
        r_tr - rf_al, train_window=TRAIN_WINDOW, refit_step=REFIT_STEP, log_dd=False, clip_std=None
    )
    w_tr = select_cv_weights(online_states, r_tr, rf_al, val_window=VAL_WINDOW, val_cost_bps=10.0)

    # Separate labeled sensitivity: transformed `log(DD)` + `+-3 SD` clipped features (`jumpmodels` repo `v0` variant)
    online_states_logclip, conv_diag_logclip = generate_online_regime_table(
        r_tr - rf_al, train_window=TRAIN_WINDOW, refit_step=REFIT_STEP, log_dd=True, clip_std=3.0
    )
    w_tr_logclip = select_cv_weights(online_states_logclip, r_tr, rf_al, val_window=VAL_WINDOW, val_cost_bps=10.0)

    in_slice = slice("2008-01-02", "2023-12-29")
    post_cutoff_slice = slice("2024-01-02", "2026-11-27")
    post_pub_slice = slice("2024-09-18", "2026-11-27")  # Strictly after v3 PDF header date 2024-09-17!

    common_idx_w = w_tr.index.intersection(spliced_ohlc.index)
    gl_g1 = _clock_aligned_01_risky_exposure(w_tr, common_idx_w, exec_mode="close_lag2")
    gl_g1_lc = _clock_aligned_01_risky_exposure(
        w_tr_logclip, w_tr_logclip.index.intersection(spliced_ohlc.index), exec_mode="close_lag2"
    )
    gl_lag1 = _clock_aligned_01_risky_exposure(w_tr, common_idx_w, exec_mode="close_lag1")
    gl_open = _clock_aligned_01_risky_exposure(w_tr, common_idx_w, exec_mode="next_open")

    net_g1, to_g1 = _simulate_01_spy_self_financing(w_tr, spliced_ohlc, rf_al, exec_mode="close_lag2", cost_bps=10.0)
    m_g1 = compute_metrics(
        net_g1.loc[in_slice],
        rf_daily=rf_al,
        turnover=to_g1.loc[in_slice],
        gross_leverage=gl_g1.loc[in_slice],
        label="G1_public_proxy_SP500TR_SPY_2008_2023_Table2_unlogged_DD",
    )
    net_g1_lc, to_g1_lc = _simulate_01_spy_self_financing(w_tr_logclip, spliced_ohlc, rf_al, exec_mode="close_lag2", cost_bps=10.0)
    m_g1_logclip_sens = compute_metrics(
        net_g1_lc.loc[in_slice],
        rf_daily=rf_al,
        turnover=to_g1_lc.loc[in_slice],
        gross_leverage=gl_g1_lc.loc[in_slice],
        label="Sensitivity_log_DD_clipped_3SD_2008_2023",
    )
    m_bh_in = compute_metrics(r_tr.loc[in_slice], rf_daily=rf_al, gross_leverage=1.0, label="Benchmark_BH_2008_2023")

    net_lag1, to_lag1 = _simulate_01_spy_self_financing(
        w_tr, spliced_ohlc, rf_al, exec_mode="close_lag1", cost_bps=10.0
    )
    net_open, to_open = _simulate_01_spy_self_financing(
        w_tr, spliced_ohlc, rf_al, exec_mode="next_open", cost_bps=10.0
    )
    m_g2_lag1 = compute_metrics(
        net_lag1.loc[in_slice],
        rf_daily=rf_al,
        turnover=to_lag1.loc[in_slice],
        gross_leverage=gl_lag1.loc[in_slice],
        label="G2_close_lag1_10bps",
    )
    m_g2_open = compute_metrics(
        net_open.loc[in_slice],
        rf_daily=rf_al,
        turnover=to_open.loc[in_slice],
        gross_leverage=gl_open.loc[in_slice],
        label="G2_next_open_10bps",
    )

    g4_post_cutoff = {}
    g4_post_pub = {}
    for bps in (10.0, 25.0):
        net_c, to_c = _simulate_01_spy_self_financing(
            w_tr, spliced_ohlc, rf_al, exec_mode="next_open", cost_bps=bps
        )
        g4_post_cutoff[f"oos_{int(bps)}bps"] = compute_metrics(
            net_c.loc[post_cutoff_slice],
            rf_daily=rf_al,
            turnover=to_c.loc[post_cutoff_slice],
            gross_leverage=gl_open.loc[post_cutoff_slice],
            label=f"G4_post_cutoff_{int(bps)}bps",
        ).to_dict()
        g4_post_pub[f"post_pub_{int(bps)}bps"] = compute_metrics(
            net_c.loc[post_pub_slice],
            rf_daily=rf_al,
            turnover=to_c.loc[post_pub_slice],
            gross_leverage=gl_open.loc[post_pub_slice],
            label=f"G4_strict_post_pub_v3_{int(bps)}bps",
        ).to_dict()

    m_bh_cutoff = compute_metrics(r_tr.loc[post_cutoff_slice], rf_daily=rf_al, gross_leverage=1.0, label="BH_post_cutoff")
    m_bh_pub = compute_metrics(r_tr.loc[post_pub_slice], rf_daily=rf_al, gross_leverage=1.0, label="BH_strict_post_pub")

    return {
        "paper_id": "arXiv:2402.05272v3",
        "arxiv_version_date": "2024-09-17 (v3 PDF header)",
        "g1_fidelity": (
            "public_proxy (^SP500TR 1988-1993 + SPY 1993-2026 + ^IRX; published Table-2 unlogged DD(hl=10) & unclipped "
            "features; exact 3000d train & exact 3000d trailing online DP window / 2016d CV / n_init=10 jump.py M-then-E loop "
            "retaining finite empty-state centroids during iteration + §3.4.1 cumulative-excess-return state naming [distinct from "
            "mean-return sorter]; gross_leverage_mean records clock-aligned binary 0/1 risky-asset exposure; "
            "licensed Bloomberg pre-1988 SPX TR & exact unpublished lambda grid unavailable)"
        ),
        "gross_exposure_convention": "clock_aligned_binary_0_1_risky_target_exposure",
        "title": "Downside Risk Reduction Using Regime-Switching Signals: A Statistical Jump Model Approach",
        "authors_year": "Shu, Yu, & Mulvey (2024)",
        "category": "q-fin.PM",
        "convergence_diagnostics": conv_diag,
        "G1_paper_exact": m_g1.to_dict(),
        "G1_sensitivity_log_dd_clipped_3sd": {
            "metrics": m_g1_logclip_sens.to_dict(),
            "convergence_diagnostics": conv_diag_logclip,
        },
        "G1_benchmark_bh": m_bh_in.to_dict(),
        "G2_execution_clock": {
            "close_lag1_10bps": m_g2_lag1.to_dict(),
            "next_open_10bps": m_g2_open.to_dict(),
            "close_lag2_10bps": m_g1.to_dict(),
        },
        "G3_data_hygiene": {
            "proxy_passthrough_note": "Proxy causal 3000d trailing DP + 2016d CV + 1x long-only + R-Rf passed through unchanged (licensed 1990-2023 Bloomberg SPX exact G1 unavailable)",
            "clean_passthrough_moc": m_g1.to_dict(),
            "clean_passthrough_moo": m_g2_open.to_dict(),
        },
        "G4_post_cutoff_oos_and_costs": {
            "window": "2024-01-02..2026-11-27",
            "strict_post_pub_window": "2024-09-18..2026-11-27",
            "benchmark_spy_bh": m_bh_cutoff.to_dict(),
            "benchmark_spy_bh_strict_post_pub": m_bh_pub.to_dict(),
            **g4_post_cutoff,
            **g4_post_pub,
        },
    }
