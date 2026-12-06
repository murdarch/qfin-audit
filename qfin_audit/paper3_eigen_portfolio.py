"""Paper #8 clean-room rerun & G1-G4 audit: Zhou & Luan (arXiv:2508.15586v1, submitted 2025-08-21).

Round-3 / Round-9 Audit Remediation:
1. Causal fit-time entry (`_simulate_from_fit_close` — ZERO pre-fit positioning!):
   - When a portfolio is fitted using returns up through the close preceding `eval_start` (`pos - 1`),
     the book holds **100% cash (`w = 0`) prior to `pos - 1`**, emits the fitted target `w` for the first
     time at the close of `pos - 1`, and pays the initial entry fee ON `eval_start` (`close_rebal` / `next_open`)
     or holds cash on `eval_start` and enters at `Close[eval_start]` (`next_moc`, `close_lag2`)!
2. Disclosed Bankruptcy-Ranking Convention vs Solvent-Only Sensitivity (`Round-9 §2.1`):
   - Source §4.2 Eq. (374) defines training Sharpe via fractional-power terminal wealth `(prod_{t=1}^T (1 + r_t))^(252/T) - 1`.
   - On the pinned 30-stock DJIA training window (`2020-01-02..2024-05-21`), `10` of `30` `sum_to_one` PCs breach
     `1 + r_t <= 0` in train, making the printed fractional-power terminal-product arm `unavailable` on `sum_to_one`
     candidates (`PC 23` has a negative terminal product; `PC 8` has an even number of negative daily wealth factors
     whose sign-flipped product is economically nontradable after default).
   - `G1_audit_bankruptcy_proxy` evaluates our disclosed audit convention (`mu_ann = -1.0` when any `1 + r_t <= 0`,
     with literal signed Eq. 381–384 `alpha_i = S_i / sum_{j in I_N} S_j`), explicitly recording that `2/4` selected
     PCs (`[8, 23]`) and `8/26` unselected PCs (`10/30` total) suffered `1 + r_t <= 0` in train, while archiving
      BOTH `"solvent_pcs_only_signed_sensitivity"` (ranking strictly among the `20/30` solvent PCs with `1 + r_t > 0`)
     AND `"stabilized_floored_positive_alpha_sensitivity"` separately!
3. Frozen G3 continuation into `G4a` and `G4b`:
   - Carries the **exact continuous G3 book (`fit_g3_pit`, fitted once on the first 80% of the pre-cutoff panel)**
     forward as the primary `G4a` (`2025-07-01..2026-11-27`, audit-inferred June 30 cutoff) and primary `G4b`
     (`2025-08-22..2026-11-27`) trajectory, keeping June-30 and August-21 boundary refits strictly as labeled sensitivities!
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from qfin_audit.metrics import build_adjusted_ohlc_returns, compute_metrics, simulate_multi_asset

DJIA_2024_COHORT = (
    "MMM", "AXP", "AMGN", "AMZN", "AAPL", "BA", "CAT", "CVX", "CSCO", "KO",
    "DIS", "DOW", "GS", "HD", "HON", "IBM", "INTC", "JNJ", "JPM", "MCD",
    "MRK", "MSFT", "NKE", "PG", "CRM", "TRV", "UNH", "VZ", "V", "WMT",
)

DJIA_2020_PIT_COHORT = (
    "MMM", "AXP", "AAPL", "BA", "CAT", "CVX", "CSCO", "KO", "DIS", "DOW",
    "XOM", "GS", "HD", "IBM", "INTC", "JNJ", "JPM", "MCD", "MRK", "MSFT",
    "NKE", "PFE", "PG", "TRV", "UNH", "RTX", "VZ", "V", "WBA", "WMT",
)


def _paper_sharpe_from_returns(r: np.ndarray) -> tuple[float, float, float]:
    """Annualized geometric return / annualized vol Sharpe (`rf=0`) with disclosed audit `mu_ann = -1.0` substitute
    whenever any daily wealth factor `1 + r_t <= 0` (`Round-9 §2.1`)."""
    n = len(r)
    if n < 2:
        return 0.0, 0.0, 0.0
    std_ann = float(np.std(r, ddof=1) * math.sqrt(252.0))
    if np.any(1.0 + r <= 0.0):
        mu_ann = -1.0
    else:
        log_wealth = float(np.sum(np.log1p(r)))
        mu_ann = float(math.exp(log_wealth * (252.0 / n)) - 1.0)
    sharpe = (mu_ann / std_ann) if std_ann > 1e-12 else 0.0
    return mu_ann, std_ann, sharpe


def fit_eigen_ensemble(
    R_train: np.ndarray,
    top_n: int = 4,
    norm_mode: str = "sum_to_one",
    alpha_mode: str = "signed_source",
    bankrupt_policy: str = "audit_minus1_substitute",
) -> dict:
    """Fit PCA correlation eigen-portfolios (Sec 2.1-2.4 & 4.2-4.3) on training returns.

    `alpha_mode`:
    - `"signed_source"` (default, §4.2 Eq. 381-384): `alpha_i = S_i / sum_{j in I_N} S_j`
      (preserving negative `S_i` signs without clamping!).
    - `"floored_positive_sensitivity"`: stabilizing audit alternative flooring `max(S_i, 1e-6)` before normalizing.

    `bankrupt_policy` (`Round-9 §2.1`):
    - `"audit_minus1_substitute"` (default): ranks all `K` PCs using `_paper_sharpe_from_returns` (`mu_ann = -1.0`
      when any `1 + r_t <= 0`), explicitly recording `selected_bankrupt_pc_indices`.
    - `"solvent_only_sensitivity"`: restricts candidate selection strictly to solvent PCs satisfying `1 + r_t > 0`
      across every training observation (`selected_bankrupt_pc_indices == []`).
    """
    T, K = R_train.shape
    mu = R_train.mean(axis=0)
    sd = R_train.std(axis=0, ddof=1)
    sd = np.where(sd <= 1e-12, 1.0, sd)
    R_std = (R_train - mu) / sd
    corr = (R_std.T @ R_std) / float(T - 1)

    eigvals, eigvecs = np.linalg.eigh(corr)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]

    pc_weights = []
    pc_sharpes = []
    pc_bankrupt = []

    eigvec_sum_fallback_count = 0
    sharpe_sum_fallback_triggered = False

    for i in range(K):
        q = eigvecs[:, i].copy()
        if norm_mode == "sum_to_one":
            denom = float(np.sum(q))
            if abs(denom) < 1e-8:
                denom = 1e-8 if denom >= 0 else -1e-8
                eigvec_sum_fallback_count += 1
            w_i = q / denom
        elif norm_mode == "unit_gross":
            if float(np.sum(q)) < 0:
                q = -q
            w_i = q / float(np.sum(np.abs(q)))
        else:
            raise ValueError(f"Unknown norm_mode: {norm_mode}")

        r_i = R_train @ w_i
        _mu_i, _vol_i, sh_i = _paper_sharpe_from_returns(r_i)
        pc_weights.append(w_i)
        pc_sharpes.append(sh_i)
        pc_bankrupt.append(bool(np.any(1.0 + r_i <= 0.0)))

    sharpes_arr = np.array(pc_sharpes, dtype=float)
    if bankrupt_policy == "audit_minus1_substitute":
        ranked_idx = [int(x) for x in np.argsort(sharpes_arr)[::-1]]
    elif bankrupt_policy == "solvent_only_sensitivity":
        solvent_candidates = [i for i, b in enumerate(pc_bankrupt) if not b]
        if len(solvent_candidates) < top_n:
            raise RuntimeError(
                f"solvent_only_sensitivity requires >= {top_n} solvent PCs, found {len(solvent_candidates)}"
            )
        ranked_idx = sorted(solvent_candidates, key=lambda idx: float(sharpes_arr[idx]), reverse=True)
    else:
        raise ValueError(f"Unknown bankrupt_policy: {bankrupt_policy}")

    best_single_idx = int(ranked_idx[0])
    w_single = pc_weights[best_single_idx]

    top_idx = [int(x) for x in ranked_idx[:top_n]]
    top_set = set(top_idx)
    bankrupt_all_idx = [i for i, b in enumerate(pc_bankrupt) if b]
    selected_bankrupt_idx = [i for i in top_idx if pc_bankrupt[i]]
    bankrupt_unselected_idx = [i for i in bankrupt_all_idx if i not in top_set]

    raw_top_s = sharpes_arr[top_idx]
    if alpha_mode == "signed_source":
        denom_s = float(np.sum(raw_top_s))
        if abs(denom_s) <= 1e-12:
            alphas = np.full(len(top_idx), 1.0 / len(top_idx), dtype=float)
            sharpe_sum_fallback_triggered = True
        else:
            alphas = raw_top_s / denom_s
    elif alpha_mode == "floored_positive_sensitivity":
        top_s = np.maximum(raw_top_s, 1e-6)
        alphas = top_s / float(np.sum(top_s))
    else:
        raise ValueError(f"Unknown alpha_mode: {alpha_mode}")

    w_ens = np.zeros(K, dtype=float)
    for a_i, idx_i in zip(alphas, top_idx):
        w_ens += float(a_i) * pc_weights[int(idx_i)]

    if norm_mode == "unit_gross":
        gross = float(np.sum(np.abs(w_ens)))
        if gross > 0:
            w_ens = w_ens / gross

    return {
        "w_single": w_single,
        "w_ensemble": w_ens,
        "selected_pc_sharpes": [float(x) for x in raw_top_s],
        "selected_pc_alphas": [float(x) for x in alphas],
        "alpha_mode": alpha_mode,
        "bankrupt_policy": bankrupt_policy,
        "eigvec_sum_near_zero_fallback_count": eigvec_sum_fallback_count,
        "sharpe_sum_near_zero_fallback_triggered": sharpe_sum_fallback_triggered,
        "best_single_pc": best_single_idx,
        "selected_pc_indices": top_idx,
        "selected_bankrupt_pc_indices": selected_bankrupt_idx,
        "bankrupt_pc_indices": bankrupt_all_idx,
        "bankrupt_unselected_pc_indices": bankrupt_unselected_idx,
        "best_single_train_sharpe": float(sharpes_arr[best_single_idx]),
        "n_bankrupt_pcs_in_train": int(len(bankrupt_all_idx)),
        "n_selected_bankrupt_pcs_in_train": int(len(selected_bankrupt_idx)),
        "n_bankrupt_unselected_pcs_in_train": int(len(bankrupt_unselected_idx)),
        "single_gross_leverage": float(np.sum(np.abs(w_single))),
        "ensemble_gross_leverage": float(np.sum(np.abs(w_ens))),
    }


def simulate_constant_weight_book(
    w: np.ndarray,
    r_cc: pd.DataFrame,
    r_co: pd.DataFrame | None = None,
    r_oc: pd.DataFrame | None = None,
    exec_mode: str = "close_rebal",
    cost_bps: float = 0.0,
    short_borrow_ann: float = 0.0,
    rf_daily: pd.Series | float = 0.0,
    accrue_cash_rf: bool = False,
) -> tuple[pd.Series, pd.Series]:
    """Simulate a constant-target-weight equity book using exact self-financing holdings accounting."""
    W_df = pd.DataFrame(np.tile(w, (len(r_cc), 1)), index=r_cc.index, columns=r_cc.columns)
    mapped_mode = {
        "close_rebal": "close_lag1",
        "next_open": "next_open",
        "next_moc": "close_lag2",
    }.get(exec_mode, exec_mode)
    return simulate_multi_asset(
        W_df,
        r_cc,
        r_co=r_co,
        r_oc=r_oc,
        exec_mode=mapped_mode,
        cost_bps=cost_bps,
        rf_daily=rf_daily,
        accrue_cash_rf=accrue_cash_rf,
        short_borrow_ann=short_borrow_ann,
    )


def _simulate_from_fit_close(
    w: np.ndarray,
    full_cc: pd.DataFrame,
    full_co: pd.DataFrame | None,
    full_oc: pd.DataFrame | None,
    eval_start: str | pd.Timestamp,
    eval_end: str | pd.Timestamp,
    exec_mode: str = "close_rebal",
    cost_bps: float = 0.0,
    short_borrow_ann: float = 0.0,
    rf_daily: pd.Series | float = 0.0,
    accrue_cash_rf: bool = False,
) -> tuple[pd.Series, pd.Series]:
    """Causally simulate a newly fitted constant-weight book starting from **100% cash (`w = 0`)**
    when the fit first becomes available after the close immediately preceding `eval_start` (`pos - 1`)!

    Exact causal event timeline when `w` is estimated using closes through `pos - 1`:
    - Before `pos - 1` (`pos - 2`): target weight is **`0.0` (100% cash)** — NEVER `w`!
    - At `pos - 1` close (fit time): target weight becomes **`w`** for the first time.
    - Consequently on `eval_start` (`pos`):
      - `close_rebal` (`close_lag1`): enters `w` at `Close[pos - 1]`, charges initial entry fee & turnover ON `eval_start`!
      - `next_open`: holds cash overnight (`Close[pos - 1] -> Open[pos]`, earning zero risky overnight return!),
        buys `w` at `Open[pos]` charging the initial entry fee ON `eval_start`, and earns `r_oc[pos]`!
      - `next_moc` (`close_lag2`): holds cash through `eval_start` (`Close[pos - 1] -> Close[pos]`, zero risky return),
        then buys `w` at `Close[pos]` and charges the entry fee on `pos + 1`!
    """
    ts_start = pd.Timestamp(eval_start)
    ts_end = pd.Timestamp(eval_end)
    pos = int(full_cc.index.searchsorted(ts_start))
    mapped_mode = {
        "close_rebal": "close_lag1",
        "next_open": "next_open",
        "next_moc": "close_lag2",
    }.get(exec_mode, exec_mode)

    pre_rows = 2 if mapped_mode == "close_lag2" else 1
    pre_pos = max(0, pos - pre_rows)
    sub_cc = full_cc.iloc[pre_pos:].loc[:ts_end]
    sub_co = full_co.iloc[pre_pos:].loc[:ts_end] if full_co is not None else None
    sub_oc = full_oc.iloc[pre_pos:].loc[:ts_end] if full_oc is not None else None

    w_mat = np.tile(w, (len(sub_cc), 1))
    # Any row strictly before the fit close (`pos - 1`) MUST hold 100% cash (`w = 0.0`)!
    fit_close_rel = (pos - 1) - pre_pos
    if fit_close_rel > 0:
        w_mat[:fit_close_rel, :] = 0.0
    W_df = pd.DataFrame(w_mat, index=sub_cc.index, columns=sub_cc.columns)

    ret_s, to_s = simulate_multi_asset(
        W_df,
        sub_cc,
        r_co=sub_co,
        r_oc=sub_oc,
        exec_mode=mapped_mode,
        cost_bps=cost_bps,
        rf_daily=rf_daily,
        accrue_cash_rf=accrue_cash_rf,
        short_borrow_ann=short_borrow_ann,
    )
    return ret_s.loc[ts_start:ts_end], to_s.loc[ts_start:ts_end]


def _load_cohort_frames(
    djia_dir: Path, tickers: tuple[str, ...], start_date: str, end_date: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    cc_dict, co_dict, oc_dict = {}, {}, {}
    loaded, missing = [], []
    for sym in tickers:
        p = djia_dir / f"{sym}.csv"
        if not p.exists():
            missing.append(sym)
            continue
        ohlc = build_adjusted_ohlc_returns(pd.read_csv(p))
        sub = ohlc.loc[start_date:end_date]
        cc_dict[sym] = sub["r_cc"]
        co_dict[sym] = sub["r_co"]
        oc_dict[sym] = sub["r_oc"]
        loaded.append(sym)

    r_cc = pd.DataFrame(cc_dict).dropna(how="any")
    r_co = pd.DataFrame(co_dict).reindex(r_cc.index).fillna(0.0)
    r_oc = pd.DataFrame(oc_dict).reindex(r_cc.index).fillna(0.0)
    return r_cc, r_co, r_oc, loaded, missing


def run_paper3_audit(raw_dir: Path) -> dict:
    """Execute G1-G4 audit on Zhou & Luan (arXiv:2508.15586v1, submitted 2025-08-21)."""
    djia_dir = raw_dir / "djia"
    irx = pd.read_csv(raw_dir / "IRX.csv")
    irx["date"] = pd.to_datetime(irx["date"])
    rf_daily = (irx.sort_values("date").set_index("date")["close"].astype(float) / 100.0) / 252.0

    paper_end = "2025-06-30"
    r_cc_24, r_co_24, r_oc_24, loaded_24, _ = _load_cohort_frames(
        djia_dir, DJIA_2024_COHORT, "2020-01-02", "2026-11-27"
    )
    in_cc_24 = r_cc_24.loc[:paper_end]
    split_idx = int(len(in_cc_24) * 0.8)
    train_24 = in_cc_24.iloc[:split_idx]
    test_start_24 = in_cc_24.index[split_idx]

    # G1 Primary (`G1_audit_bankruptcy_proxy`): Disclosed audit `mu_ann = -1.0` bankruptcy-substitute ranking convention
    # with signed Eq. 381-384 `alpha_i = S_i / sum(S_selected)` (`Round-9 §2.1`; source fractional-power terminal-product
    # formula is unavailable on `sum_to_one` PCs because `10/30` PCs breach `1 + r_t <= 0` in train, including `2/4` selected)!
    fit_g1 = fit_eigen_ensemble(
        train_24.to_numpy(dtype=float),
        top_n=4,
        norm_mode="sum_to_one",
        alpha_mode="signed_source",
        bankrupt_policy="audit_minus1_substitute",
    )
    ret_single_g1, to_single_g1 = _simulate_from_fit_close(
        fit_g1["w_single"], r_cc_24, r_co_24, r_oc_24, test_start_24, paper_end, exec_mode="close_rebal", cost_bps=0.0
    )
    ret_ens_g1, to_ens_g1 = _simulate_from_fit_close(
        fit_g1["w_ensemble"], r_cc_24, r_co_24, r_oc_24, test_start_24, paper_end, exec_mode="close_rebal", cost_bps=0.0
    )

    # Training-solvent-PCs-only signed sensitivity (`1 + r_t > 0` across all training days; `selected_bankrupt_pc_indices == []`;
    # NOTE (`Round-10 §2.3`): training-only solvency does NOT imply OOS solvency — on the 276-day test window, `[0, 5, 4, 28]`
    # carries `86.22x` signed gross leverage and suffers absorbing OOS default `bankrupt=True` on `2025-05-12`!):
    fit_g1_solvent = fit_eigen_ensemble(
        train_24.to_numpy(dtype=float),
        top_n=4,
        norm_mode="sum_to_one",
        alpha_mode="signed_source",
        bankrupt_policy="solvent_only_sensitivity",
    )
    ret_ens_solvent, to_ens_solvent = _simulate_from_fit_close(
        fit_g1_solvent["w_ensemble"], r_cc_24, r_co_24, r_oc_24, test_start_24, paper_end, exec_mode="close_rebal", cost_bps=0.0
    )
    _, _, geo_sr_ens_solvent = _paper_sharpe_from_returns(ret_ens_solvent.to_numpy(dtype=float))
    solv_bad_mask = (1.0 + ret_ens_solvent) <= 0.0
    solv_default_dt = str(ret_ens_solvent.index[solv_bad_mask][0].date()) if bool(solv_bad_mask.any()) else None
    m_g1_solvent_sens = compute_metrics(
        ret_ens_solvent,
        rf_daily=rf_daily,
        turnover=to_ens_solvent,
        gross_leverage=fit_g1_solvent["ensemble_gross_leverage"],
        label="Sensitivity_training_solvent_pcs_only_signed_ensemble_N4_sum1",
    )

    # Stabilizing positive-floored Sharpe sensitivity (`max(S_i, 1e-6)`), kept explicitly separate from `G1_audit_bankruptcy_proxy`!
    fit_g1_floored = fit_eigen_ensemble(
        train_24.to_numpy(dtype=float),
        top_n=4,
        norm_mode="sum_to_one",
        alpha_mode="floored_positive_sensitivity",
        bankrupt_policy="audit_minus1_substitute",
    )
    ret_ens_floored, to_ens_floored = _simulate_from_fit_close(
        fit_g1_floored["w_ensemble"], r_cc_24, r_co_24, r_oc_24, test_start_24, paper_end, exec_mode="close_rebal", cost_bps=0.0
    )
    m_g1_floored_sens = compute_metrics(
        ret_ens_floored,
        rf_daily=rf_daily,
        turnover=to_ens_floored,
        gross_leverage=fit_g1_floored["ensemble_gross_leverage"],
        label="Sensitivity_floored_positive_sharpe_weights_N4_sum1",
    )

    w_ew_24 = np.full(len(loaded_24), 1.0 / len(loaded_24))
    ret_ew_g1, to_ew_g1 = _simulate_from_fit_close(
        w_ew_24, r_cc_24, r_co_24, r_oc_24, test_start_24, paper_end, exec_mode="close_rebal", cost_bps=0.0
    )

    _, _, geo_sr_ens_g1 = _paper_sharpe_from_returns(ret_ens_g1.to_numpy(dtype=float))
    _, _, geo_sr_ew_g1 = _paper_sharpe_from_returns(ret_ew_g1.to_numpy(dtype=float))

    m_g1_single = compute_metrics(
        ret_single_g1, rf_daily=rf_daily, turnover=to_single_g1, gross_leverage=fit_g1["single_gross_leverage"], label="G1_single_best_PC_sum1"
    )
    m_g1_ens = compute_metrics(
        ret_ens_g1,
        rf_daily=rf_daily,
        turnover=to_ens_g1,
        gross_leverage=fit_g1["ensemble_gross_leverage"],
        label="G1_audit_bankruptcy_proxy_signed_ensemble_N4_sum1",
    )
    m_g1_ew = compute_metrics(
        ret_ew_g1, rf_daily=rf_daily, turnover=to_ew_g1, gross_leverage=1.0, label="G1_equal_weight_benchmark"
    )

    # G2: Execution-clock stress on the exact same literal signed `fit_g1["w_ensemble"]` vector & test window (causal entry from cash!)
    ret_ens_g2_open, to_ens_g2_open = _simulate_from_fit_close(
        fit_g1["w_ensemble"], r_cc_24, r_co_24, r_oc_24, test_start_24, paper_end, exec_mode="next_open", cost_bps=0.0
    )
    ret_ens_g2_moc, to_ens_g2_moc = _simulate_from_fit_close(
        fit_g1["w_ensemble"], r_cc_24, r_co_24, r_oc_24, test_start_24, paper_end, exec_mode="next_moc", cost_bps=0.0
    )
    m_g2_open = compute_metrics(
        ret_ens_g2_open, rf_daily=rf_daily, turnover=to_ens_g2_open, gross_leverage=fit_g1["ensemble_gross_leverage"], label="G2_next_open_0bps"
    )
    m_g2_moc = compute_metrics(
        ret_ens_g2_moc, rf_daily=rf_daily, turnover=to_ens_g2_moc, gross_leverage=fit_g1["ensemble_gross_leverage"], label="G2_next_moc_0bps"
    )

    # G3 Controlled Single-Axis Leverage Isolation (same cohort, same literal signed `fit_g1["w_ensemble"]` direction,
    # same `next_open` clock, same `10 bps` cost, same cash RF + 50bps short borrow: `48.29x` signed vs rescaled `1.000x`!):
    w_g1_levered = fit_g1["w_ensemble"]
    w_g1_rescaled_1x = w_g1_levered / float(np.sum(np.abs(w_g1_levered)))

    ret_ctrl_lev, to_ctrl_lev = _simulate_from_fit_close(
        w_g1_levered, r_cc_24, r_co_24, r_oc_24, test_start_24, paper_end,
        exec_mode="next_open", cost_bps=10.0, short_borrow_ann=0.005, rf_daily=rf_daily, accrue_cash_rf=True,
    )
    ret_ctrl_1x, to_ctrl_1x = _simulate_from_fit_close(
        w_g1_rescaled_1x, r_cc_24, r_co_24, r_oc_24, test_start_24, paper_end,
        exec_mode="next_open", cost_bps=10.0, short_borrow_ann=0.005, rf_daily=rf_daily, accrue_cash_rf=True,
    )
    m_ctrl_lev = compute_metrics(
        ret_ctrl_lev, rf_daily=rf_daily, turnover=to_ctrl_lev,
        gross_leverage=float(np.sum(np.abs(w_g1_levered))),
        label="G3_ablation_same_signed_vector_unscaled_next_open_cash_rf_10bps",
    )
    m_ctrl_1x = compute_metrics(
        ret_ctrl_1x, rf_daily=rf_daily, turnover=to_ctrl_1x,
        gross_leverage=1.0,
        label="G3_ablation_same_signed_vector_rescaled_1p00x_next_open_cash_rf_10bps",
    )

    # Also record the same single-axis rescaling control on the stabilized positive-floored vector (`2.06x` -> `1.00x`):
    w_fl_lev = fit_g1_floored["w_ensemble"]
    w_fl_1x = w_fl_lev / float(np.sum(np.abs(w_fl_lev)))
    ret_fl_lev, to_fl_lev = _simulate_from_fit_close(
        w_fl_lev, r_cc_24, r_co_24, r_oc_24, test_start_24, paper_end,
        exec_mode="next_open", cost_bps=10.0, short_borrow_ann=0.005, rf_daily=rf_daily, accrue_cash_rf=True,
    )
    ret_fl_1x, to_fl_1x = _simulate_from_fit_close(
        w_fl_1x, r_cc_24, r_co_24, r_oc_24, test_start_24, paper_end,
        exec_mode="next_open", cost_bps=10.0, short_borrow_ann=0.005, rf_daily=rf_daily, accrue_cash_rf=True,
    )
    m_ctrl_fl_lev = compute_metrics(
        ret_fl_lev, rf_daily=rf_daily, turnover=to_fl_lev, gross_leverage=float(np.sum(np.abs(w_fl_lev))),
        label="Sensitivity_floored_vector_2p06x_next_open_cash_rf_10bps",
    )
    m_ctrl_fl_1x = compute_metrics(
        ret_fl_1x, rf_daily=rf_daily, turnover=to_fl_1x, gross_leverage=1.0,
        label="Sensitivity_floored_vector_rescaled_1p00x_next_open_cash_rf_10bps",
    )

    # Composite G3: Surviving-available 2020-01-02 DJIA subset (WBA HTTP-404 absent, disclosed explicitly) +
    # Unit Gross Exposure (`sum(|w|)=1.0` per PC & ensemble, literal signed alphas on training-selected N=4) +
    # cash collateral accruing `rf_daily` + 50bps/yr short borrow + 10 bps turnover cost!
    r_cc_pit, r_co_pit, r_oc_pit, loaded_pit, missing_pit = _load_cohort_frames(
        djia_dir, DJIA_2020_PIT_COHORT, "2020-01-02", "2026-11-27"
    )
    in_cc_pit = r_cc_pit.loc[:paper_end]
    split_pit = int(len(in_cc_pit) * 0.8)
    test_start_pit = in_cc_pit.index[split_pit]

    fit_g3_pit = fit_eigen_ensemble(
        in_cc_pit.iloc[:split_pit].to_numpy(dtype=float), top_n=4, norm_mode="unit_gross", alpha_mode="signed_source"
    )
    # Simulate the ACTUAL continuous G3 book starting causally from cash at `split_pit - 1` all the way through `2026-11-27`,
    # so `G4a` (`2025-07-01..2026-11-27`) and `G4b` (`2025-08-22..2026-11-27`) are genuine continuations of the frozen G3 policy!
    ret_g3_cont_10, to_g3_cont_10 = _simulate_from_fit_close(
        fit_g3_pit["w_ensemble"],
        r_cc_pit,
        r_co_pit,
        r_oc_pit,
        test_start_pit,
        "2026-11-27",
        exec_mode="next_open",
        cost_bps=10.0,
        short_borrow_ann=0.005,
        rf_daily=rf_daily,
        accrue_cash_rf=True,
    )
    ret_g3_cont_25, to_g3_cont_25 = _simulate_from_fit_close(
        fit_g3_pit["w_ensemble"],
        r_cc_pit,
        r_co_pit,
        r_oc_pit,
        test_start_pit,
        "2026-11-27",
        exec_mode="next_open",
        cost_bps=25.0,
        short_borrow_ann=0.005,
        rf_daily=rf_daily,
        accrue_cash_rf=True,
    )
    m_g3_pit = compute_metrics(
        ret_g3_cont_10.loc[test_start_pit:paper_end],
        rf_daily=rf_daily,
        turnover=to_g3_cont_10.loc[test_start_pit:paper_end],
        gross_leverage=fit_g3_pit["ensemble_gross_leverage"],
        label="G3_composite_PIT_subset_unit_gross_signed_N4_cash_rf_10bps",
    )

    # G4 PRIMARY: Continuation of the frozen G3 policy (`fit_g3_pit`, zero boundary refitting!) across:
    # - `G4a`: `2025-07-01..2026-11-27` (post-audit-inferred June 30 cutoff)
    # - `G4b`: `2025-08-22..2026-11-27` (retrospective strict post-v1 window after `2025-08-21` submission)
    g4_primary_g3_continuation = {
        "g4a_frozen_g3_10bps": compute_metrics(
            ret_g3_cont_10.loc["2025-07-01":"2026-11-27"],
            rf_daily=rf_daily,
            turnover=to_g3_cont_10.loc["2025-07-01":"2026-11-27"],
            gross_leverage=fit_g3_pit["ensemble_gross_leverage"],
            label="G4a_primary_frozen_G3_continuation_20250701_10bps",
        ).to_dict(),
        "g4a_frozen_g3_25bps": compute_metrics(
            ret_g3_cont_25.loc["2025-07-01":"2026-11-27"],
            rf_daily=rf_daily,
            turnover=to_g3_cont_25.loc["2025-07-01":"2026-11-27"],
            gross_leverage=fit_g3_pit["ensemble_gross_leverage"],
            label="G4a_primary_frozen_G3_continuation_20250701_25bps",
        ).to_dict(),
        "g4b_frozen_g3_10bps": compute_metrics(
            ret_g3_cont_10.loc["2025-08-22":"2026-11-27"],
            rf_daily=rf_daily,
            turnover=to_g3_cont_10.loc["2025-08-22":"2026-11-27"],
            gross_leverage=fit_g3_pit["ensemble_gross_leverage"],
            label="G4b_primary_frozen_G3_continuation_20250822_10bps",
        ).to_dict(),
        "g4b_frozen_g3_25bps": compute_metrics(
            ret_g3_cont_25.loc["2025-08-22":"2026-11-27"],
            rf_daily=rf_daily,
            turnover=to_g3_cont_25.loc["2025-08-22":"2026-11-27"],
            gross_leverage=fit_g3_pit["ensemble_gross_leverage"],
            label="G4b_primary_frozen_G3_continuation_20250822_25bps",
        ).to_dict(),
    }

    w_ew_pit = np.full(len(loaded_pit), 1.0 / len(loaded_pit))
    ret_ew_cont, to_ew_cont = _simulate_from_fit_close(
        w_ew_pit, r_cc_pit, r_co_pit, r_oc_pit, test_start_pit, "2026-11-27", exec_mode="close_rebal", cost_bps=0.0
    )
    m_ew_g4a = compute_metrics(
        ret_ew_cont.loc["2025-07-01":"2026-11-27"],
        rf_daily=rf_daily,
        turnover=to_ew_cont.loc["2025-07-01":"2026-11-27"],
        label="Benchmark_EW_DJIA_post_inferred_june_cutoff",
    )
    m_ew_post = compute_metrics(
        ret_ew_cont.loc["2025-08-22":"2026-11-27"],
        rf_daily=rf_daily,
        turnover=to_ew_cont.loc["2025-08-22":"2026-11-27"],
        label="Benchmark_EW_DJIA_post_v1",
    )

    # Separate Labeled Boundary-Refit Sensitivities (starting causally from cash AFTER June 30 close / Aug 21 close!):
    fit_june_refit = fit_eigen_ensemble(
        in_cc_pit.to_numpy(dtype=float), top_n=4, norm_mode="unit_gross", alpha_mode="signed_source"
    )
    pre_sub_pit = r_cc_pit.loc[:"2025-08-21"]
    fit_aug21_refit = fit_eigen_ensemble(
        pre_sub_pit.to_numpy(dtype=float), top_n=4, norm_mode="unit_gross", alpha_mode="signed_source"
    )
    boundary_refit_sensitivities = {}
    for bps in (10.0, 25.0):
        rj, toj = _simulate_from_fit_close(
            fit_june_refit["w_ensemble"],
            r_cc_pit,
            r_co_pit,
            r_oc_pit,
            "2025-07-01",
            "2026-11-27",
            exec_mode="next_open",
            cost_bps=bps,
            short_borrow_ann=0.005,
            rf_daily=rf_daily,
            accrue_cash_rf=True,
        )
        boundary_refit_sensitivities[f"june30_refit_g4a_{int(bps)}bps"] = compute_metrics(
            rj,
            rf_daily=rf_daily,
            turnover=toj,
            gross_leverage=fit_june_refit["ensemble_gross_leverage"],
            label=f"Sensitivity_june30_refit_20250701_{int(bps)}bps",
        ).to_dict()

        raug, toaug = _simulate_from_fit_close(
            fit_aug21_refit["w_ensemble"],
            r_cc_pit,
            r_co_pit,
            r_oc_pit,
            "2025-08-22",
            "2026-11-27",
            exec_mode="next_open",
            cost_bps=bps,
            short_borrow_ann=0.005,
            rf_daily=rf_daily,
            accrue_cash_rf=True,
        )
        boundary_refit_sensitivities[f"aug21_refit_g4b_{int(bps)}bps"] = compute_metrics(
            raug,
            rf_daily=rf_daily,
            turnover=toaug,
            gross_leverage=fit_aug21_refit["ensemble_gross_leverage"],
            label=f"Sensitivity_aug21_refit_20250822_{int(bps)}bps",
        ).to_dict()

    return {
        "paper_id": "arXiv:2508.15586v1",
        "arxiv_version_date": "2025-08-21 (v1)",
        "g1_fidelity": (
            "public_proxy_audit_bankruptcy_ranking_convention "
            "(2024 DJIA 30 cohort; source §4.2 fractional-power terminal-product formula unavailable on sum=1 PCs because "
            "10/30 PCs breach 1+r<=0 in train [2/4 selected PCs [8, 23] + 8/26 unselected: PC 23 has negative terminal product, "
            "PC 8 has nontradable sign-flip product]; evaluates disclosed audit mu=-1 bankruptcy-substitute ranking convention "
            "with signed Eq. 381-384 alpha_i; training-solvent-only [86.2x gross -> OOS absorbing default 2025-05-12, -100% return] "
            "& positive-floored sensitivities archived separately; sample end 2025-06-30 is audit-inferred from June 2025 reference access date)"
        ),
        "title": "Eigen-Portfolios: From Single-Component Models to Ensemble Approaches",
        "authors_year": "Zhou & Luan (2025)",
        "category": "q-fin.MF",
        "G1_audit_bankruptcy_proxy": {
            "source_terminal_product_arm": "unavailable_negative_daily_wealth_factors_on_sum1_pcs",
            "bankruptcy_ranking_convention": "audit_defined_mu_minus1_substitute_on_nonpositive_daily_wealth_factor",
            "ensemble_N4_sum1": m_g1_ens.to_dict(),
            "ensemble_N4_paper_geometric_raw_sharpe": geo_sr_ens_g1,
            "ew_benchmark_paper_geometric_raw_sharpe": geo_sr_ew_g1,
            "single_best_PC_sum1": m_g1_single.to_dict(),
            "equal_weight_benchmark": m_g1_ew.to_dict(),
            "selected_pc_indices": fit_g1["selected_pc_indices"],
            "selected_bankrupt_pc_indices": fit_g1["selected_bankrupt_pc_indices"],
            "selected_pc_sharpes": fit_g1["selected_pc_sharpes"],
            "selected_pc_signed_alphas": fit_g1["selected_pc_alphas"],
            "bankrupt_pc_indices": fit_g1["bankrupt_pc_indices"],
            "bankrupt_unselected_pc_indices": fit_g1["bankrupt_unselected_pc_indices"],
            "n_bankrupt_pcs_in_train_total": fit_g1["n_bankrupt_pcs_in_train"],
            "n_selected_bankrupt_pcs_in_train": fit_g1["n_selected_bankrupt_pcs_in_train"],
            "n_bankrupt_unselected_pcs_in_train": fit_g1["n_bankrupt_unselected_pcs_in_train"],
            "ensemble_gross_leverage": fit_g1["ensemble_gross_leverage"],
            "eigvec_sum_near_zero_fallback_count": fit_g1["eigvec_sum_near_zero_fallback_count"],
            "sharpe_sum_near_zero_fallback_triggered": fit_g1["sharpe_sum_near_zero_fallback_triggered"],
            "singularity_scope_note": "Current nondegenerate cohort triggers zero near-zero eigenvector-sum or Sharpe-sum fallbacks; fallback guards are defensive only and do not establish source fidelity on degenerate panels",
            "solvent_pcs_only_signed_sensitivity": {
                "eligibility_scope": "training_window_only_1_plus_r_positive_not_oos_solvency_guarantee",
                "oos_absorbing_default_date": solv_default_dt,
                "metrics": m_g1_solvent_sens.to_dict(),
                "audit_minus1_bankruptcy_geometric_raw_sharpe_diagnostic": geo_sr_ens_solvent,
                "selected_pc_indices": fit_g1_solvent["selected_pc_indices"],
                "selected_bankrupt_pc_indices": fit_g1_solvent["selected_bankrupt_pc_indices"],
                "selected_pc_sharpes": fit_g1_solvent["selected_pc_sharpes"],
                "selected_pc_signed_alphas": fit_g1_solvent["selected_pc_alphas"],
                "ensemble_gross_leverage": fit_g1_solvent["ensemble_gross_leverage"],
            },
            "stabilized_floored_positive_alpha_sensitivity": m_g1_floored_sens.to_dict(),
        },
        "G2_execution_clock": {
            "close_rebal_0bps": m_g1_ens.to_dict(),
            "next_open_0bps": m_g2_open.to_dict(),
            "next_moc_0bps": m_g2_moc.to_dict(),
        },
        "G3_data_hygiene": {
            "missing_http404_djia_constituents": missing_pit,
            "same_signed_vector_unscaled_ablation": m_ctrl_lev.to_dict(),
            "same_signed_vector_rescaled_1p00x_ablation": m_ctrl_1x.to_dict(),
            "stabilized_floored_vector_2p06x_sensitivity": m_ctrl_fl_lev.to_dict(),
            "stabilized_floored_vector_rescaled_1p00x_sensitivity": m_ctrl_fl_1x.to_dict(),
            "pit_unit_gross_N4_cash_rf_10bps": m_g3_pit.to_dict(),
        },
        "G4_post_cutoff_oos_and_costs": {
            "evaluation_nature": (
                "retrospective_evaluation_carrying_frozen_80pct_G3_policy_forward_without_refitting "
                "(2025-06-30 cutoff is audit-inferred; June-30 and Aug-21 boundary refits reported separately as sensitivities)"
            ),
            "post_cutoff_window": "2025-07-01..2026-11-27 (audit-inferred June 30 cutoff; carries frozen G3 80%-train fit)",
            "post_pub_window": "2025-08-22..2026-11-27 (strict post-v1 submission 2025-08-21; carries frozen G3 80%-train fit)",
            "equal_weight_benchmark_post_cutoff": m_ew_g4a.to_dict(),
            "equal_weight_benchmark_post_pub": m_ew_post.to_dict(),
            **g4_primary_g3_continuation,
            "boundary_refit_sensitivities": boundary_refit_sensitivities,
        },
    }
