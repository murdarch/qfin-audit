"""Core self-financing portfolio simulation, execution-clock lag (G2), and performance metrics."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestMetrics:
    label: str
    start_date: str
    end_date: str
    n_days: int
    total_return: float
    cagr: float
    ann_vol: float
    sharpe_raw: float
    sharpe_excess: float
    sharpe_geometric_raw: float
    sharpe_geometric_excess: float
    sortino_excess: float
    max_drawdown: float
    ann_turnover: float
    gross_leverage_mean: float
    bankrupt: bool

    def to_dict(self) -> dict:
        return asdict(self)


def compute_metrics(
    returns: pd.Series,
    rf_daily: pd.Series | float = 0.0,
    turnover: pd.Series | None = None,
    gross_leverage: pd.Series | float = 1.0,
    label: str = "",
    periods_per_year: int = 252,
) -> BacktestMetrics:
    """Compute standardized G1-G4 audit metrics on a portfolio return series.

    - Includes starting wealth `W_0 = 1.0` in `maximum.accumulate` so an initial day-1 drawdown
      is captured accurately (`[-10%, 0%] -> max_drawdown = -0.10`).
    - Records both realized `total_return` (`prod(1 + r) - 1`, essential when `n_days == 1` so
      single-period returns are never confused with annualized `cagr`) and `cagr`.
    - When `n_days <= 1`, `sharpe_raw`, `sharpe_excess`, `sharpe_geometric_raw`,
      `sharpe_geometric_excess`, `ann_vol`, and `sortino_excess` return `nan` (undefined sample
      dispersion on a single observation, never reported as `0.00`).
    - Reports arithmetic `sharpe_raw` / `sharpe_excess` AND geometric `sharpe_geometric_raw`
      (`CAGR / ann_vol`, Zhou & Luan 2025) / `sharpe_geometric_excess`
      (`((1 + CAGR) / (1 + CAGR_rf) - 1) / ann_vol`, Devanathan, Tzikas, & Boyd 2026).
    """
    ret = returns.dropna().astype(float)
    n = len(ret)
    if n == 0:
        return BacktestMetrics(
            label=label,
            start_date="",
            end_date="",
            n_days=0,
            total_return=float("nan"),
            cagr=float("nan"),
            ann_vol=float("nan"),
            sharpe_raw=float("nan"),
            sharpe_excess=float("nan"),
            sharpe_geometric_raw=float("nan"),
            sharpe_geometric_excess=float("nan"),
            sortino_excess=float("nan"),
            max_drawdown=float("nan"),
            ann_turnover=float("nan"),
            gross_leverage_mean=float("nan"),
            bankrupt=False,
        )

    if isinstance(rf_daily, pd.Series):
        rf = rf_daily.reindex(ret.index).ffill().fillna(0.0).astype(float)
    else:
        rf = pd.Series(float(rf_daily), index=ret.index)

    excess = ret - rf
    years = n / float(periods_per_year)

    bankrupt = bool((1.0 + ret <= 0.0).any())
    if bankrupt:
        tot_ret = -1.0
        cagr = -1.0
        mdd = -1.0
    else:
        wealth_arr = np.concatenate([[1.0], np.cumprod(1.0 + ret.to_numpy(dtype=float))])
        final_w = float(wealth_arr[-1])
        tot_ret = final_w - 1.0
        cagr = float(final_w ** (1.0 / years) - 1.0) if years > 0 and final_w > 0 else -1.0
        peaks = np.maximum.accumulate(wealth_arr)
        mdd = float(np.min(wealth_arr / peaks - 1.0))

    rf_wealth = float(np.prod(1.0 + rf.to_numpy(dtype=float)))
    cagr_rf = float(rf_wealth ** (1.0 / years) - 1.0) if years > 0 and rf_wealth > 0 else 0.0

    if n <= 1:
        ann_vol = float("nan")
        sharpe_raw = float("nan")
        sharpe_excess = float("nan")
        sharpe_geo_raw = float("nan")
        sharpe_geo = float("nan")
        sortino_excess = float("nan")
    else:
        std_raw = float(ret.std(ddof=1))
        std_ex = float(excess.std(ddof=1))
        ann_vol = std_raw * math.sqrt(periods_per_year)
        sharpe_raw = (float(ret.mean()) / std_raw * math.sqrt(periods_per_year)) if std_raw > 0 else 0.0
        sharpe_excess = (float(excess.mean()) / std_ex * math.sqrt(periods_per_year)) if std_ex > 0 else 0.0
        if not bankrupt and ann_vol > 0:
            sharpe_geo_raw = cagr / ann_vol
            sharpe_geo = (((1.0 + cagr) / (1.0 + cagr_rf) - 1.0) / ann_vol) if (1.0 + cagr_rf) > 0 else 0.0
        else:
            sharpe_geo_raw = -1.0 if bankrupt else 0.0
            sharpe_geo = -1.0 if bankrupt else 0.0

        downside = excess[excess < 0.0]
        down_std = float(np.sqrt((downside ** 2).mean())) if len(downside) > 0 else 0.0
        sortino_excess = (float(excess.mean()) / down_std * math.sqrt(periods_per_year)) if down_std > 0 else 0.0

    if turnover is not None:
        to_aligned = turnover.reindex(ret.index).fillna(0.0).astype(float)
        ann_to = float(to_aligned.sum() / years) if years > 0 else 0.0
    else:
        ann_to = 0.0

    if isinstance(gross_leverage, pd.Series):
        gl_mean = float(gross_leverage.reindex(ret.index).dropna().mean())
    else:
        gl_mean = float(gross_leverage)

    return BacktestMetrics(
        label=label,
        start_date=str(ret.index[0])[:10],
        end_date=str(ret.index[-1])[:10],
        n_days=n,
        total_return=tot_ret,
        cagr=cagr,
        ann_vol=ann_vol,
        sharpe_raw=sharpe_raw,
        sharpe_excess=sharpe_excess,
        sharpe_geometric_raw=sharpe_geo_raw,
        sharpe_geometric_excess=sharpe_geo,
        sortino_excess=sortino_excess,
        max_drawdown=mdd,
        ann_turnover=ann_to,
        gross_leverage_mean=gl_mean,
        bankrupt=bankrupt,
    )


def build_adjusted_ohlc_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Return split/dividend-adjusted close-to-close, close-to-open, and open-to-close returns.

    Satisfies the exact daily compounding identity:
        (1 + r_co[d]) * (1 + r_oc[d]) - 1 == r_cc[d]
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date").set_index("date")
    adj_factor = out["adj_close"] / out["close"]
    adj_open = out["open"] * adj_factor
    adj_close = out["adj_close"]

    prev_close = adj_close.shift(1)
    r_cc = adj_close / prev_close - 1.0
    r_co = adj_open / prev_close - 1.0
    r_oc = adj_close / adj_open - 1.0
    return pd.DataFrame(
        {
            "adj_open": adj_open,
            "adj_close": adj_close,
            "raw_close": out["close"],
            "r_cc": r_cc,
            "r_co": r_co,
            "r_oc": r_oc,
        },
        index=out.index,
    )


def simulate_multi_asset(
    target_weights: pd.DataFrame,
    r_cc: pd.DataFrame,
    r_co: pd.DataFrame | None = None,
    r_oc: pd.DataFrame | None = None,
    exec_mode: str = "close_lag1",
    cost_bps: float = 0.0,
    rf_daily: pd.Series | float = 0.0,
    accrue_cash_rf: bool = False,
    short_borrow_ann: float = 0.0,
    margin_spread_ann: float = 0.0,
    rebalance_mask: pd.Series | None = None,
    invalid_cutoffs: dict[str, str] | None = None,
    context_label: str = "multi-asset book",
    propagate_held_nan: bool = False,
    impact_gamma: float = 0.0,
    impact_vol: pd.Series | float = 0.0,
    return_executed_gross: bool = False,
) -> tuple[pd.Series, pd.Series] | tuple[pd.Series, pd.Series, pd.Series]:
    """Exact self-financing multi-asset dollar-holdings & post-fee cash/debt simulator.

    Invariants enforced (verified against an independent absolute-dollar ledger):
    1. Post-intraday and post-overnight drifted holdings are carried into every trade decision,
       charging drift-aware L1 turnover `sum(|w_tgt - w_pretrade|)`.
    2. Transaction fees (linear `cost_bps` AND optional nonlinear reduced-form market impact
       `impact_gamma * impact_vol[t] * (to_t ** 1.5)` #2) are deducted directly from cash
       BEFORE financing carry accrues (`cash_post_fee`), and known post-cost insolvency at the trade clock
       (`1.0 - total_fee <= 1e-12` #3) immediately triggers absorbing `-1.0` default BEFORE
       consulting any unused missing downstream return leg.
    3. Sub-period overnight/intraday compounding on `next_open` uses geometric half-day rates
       `r_sub = (1 + r_daily) ** 0.5 - 1.0` so `(1 + r_sub)^2 - 1 == r_daily` identically on pure cash!
    4. Insolvency (`nav <= 1e-12`) is a strictly **absorbing bankruptcy state** across ALL execution
       modes (`is_bankrupt = True` permanently zeros all subsequent holdings, cash, trades, and returns
       rather than re-capitalizing a dead book on the next rebalance date).
    """
    common_idx = target_weights.index.intersection(r_cc.index)
    target_cols = list(target_weights.columns)
    missing_cc = [c for c in target_cols if c not in r_cc.columns]
    if missing_cc:
        raise KeyError(f"r_cc missing target_weights asset columns: {missing_cc}")

    W_df = target_weights.reindex(index=common_idx, columns=target_cols).ffill().fillna(0.0)
    cc_raw_df = r_cc.reindex(index=common_idx, columns=target_cols)
    cc_isna = cc_raw_df.isna().to_numpy(dtype=bool, copy=True)
    cc_df = cc_raw_df.fillna(0.0)

    if isinstance(rf_daily, pd.Series):
        rf_s = rf_daily.reindex(common_idx).ffill().fillna(0.0).astype(float)
    else:
        rf_s = pd.Series(float(rf_daily), index=common_idx)

    if isinstance(impact_vol, pd.Series):
        ivol_s = impact_vol.reindex(common_idx).ffill().fillna(0.0).astype(float)
    else:
        ivol_s = pd.Series(float(impact_vol), index=common_idx)

    if rebalance_mask is not None:
        reb_s = rebalance_mask.reindex(common_idx).fillna(False).astype(bool)
    else:
        reb_s = pd.Series(True, index=common_idx, dtype=bool)

    W = W_df.to_numpy(dtype=float, copy=True)
    cc = cc_df.to_numpy(dtype=float, copy=True)
    rf = rf_s.to_numpy(dtype=float, copy=True)
    ivol = ivol_s.to_numpy(dtype=float, copy=True)
    reb = reb_s.to_numpy(dtype=bool, copy=True)

    T, K = W.shape
    c_rate = cost_bps / 10000.0
    imp_g = float(impact_gamma)
    borrow_d = short_borrow_ann / 252.0
    mspread_d = margin_spread_ann / 252.0

    net_rets = np.full(T, np.nan, dtype=float)
    turnovers = np.zeros(T, dtype=float)
    exec_gross = np.zeros(T, dtype=float)
    emitted = np.zeros(T, dtype=bool)

    inv_cut_pos = np.full(K, T + 1000, dtype=int)
    if invalid_cutoffs and T > 0:
        for j, col in enumerate(target_cols):
            if col in invalid_cutoffs:
                bad_ts = pd.Timestamp(invalid_cutoffs[col])
                inv_cut_pos[j] = int(common_idx.searchsorted(bad_ts))

    def _check_quarantined_inventory(t_pos: int, w_vec: np.ndarray, leg_desc: str) -> None:
        if not invalid_cutoffs:
            return
        bad_mask = (t_pos >= inv_cut_pos) & (np.abs(w_vec) > 1e-12)
        if np.any(bad_mask):
            j_bad = int(np.flatnonzero(bad_mask)[0])
            sym_bad = target_cols[j_bad]
            raise RuntimeError(
                f"Unpriceable quarantined quote in {context_label} ({exec_mode} {leg_desc} at {common_idx[t_pos].date()}): "
                f"{sym_bad} has causal invalid quote cutoff {invalid_cutoffs[sym_bad]} while actual inventory is "
                f"{float(w_vec[j_bad]):.8f}; refusing to trade or price against zero-filled flat mark"
            )

    def _step_cash_and_borrow(cash_amt: float, w_vec: np.ndarray, rf_val: float, is_half_day: bool = False) -> float:
        """Return updated cash balance after accruing carry on `cash_amt` (post-fee!) and deducting short borrow."""
        new_cash = cash_amt
        if accrue_cash_rf:
            r_eff = ((1.0 + max(rf_val, -0.99)) ** 0.5 - 1.0) if is_half_day else rf_val
            new_cash = cash_amt * (1.0 + r_eff)
            if cash_amt < 0.0 and mspread_d > 0.0:
                sp_eff = ((1.0 + mspread_d) ** 0.5 - 1.0) if is_half_day else mspread_d
                new_cash += cash_amt * sp_eff  # cash_amt < 0 -> increases debit
        if borrow_d > 0.0:
            b_eff = ((1.0 + borrow_d) ** 0.5 - 1.0) if is_half_day else borrow_d
            short_gross = float(np.sum(np.abs(np.minimum(w_vec, 0.0))))
            new_cash -= short_gross * b_eff
        return new_cash

    if exec_mode in ("same_close", "close_lag1", "close_lag2"):
        lag = 0 if exec_mode == "same_close" else (1 if exec_mode == "close_lag1" else 2)
        w_curr = np.zeros(K, dtype=float)
        cash_curr = 1.0
        started = False
        is_bankrupt = False

        for t in range(lag, T):
            emitted[t] = True
            if is_bankrupt:
                net_rets[t] = 0.0
                turnovers[t] = 0.0
                continue

            sig_idx = t - lag
            do_rebal = (not started) or bool(reb[sig_idx])
            to_t = 0.0
            if do_rebal:
                w_tgt = W[sig_idx]
                if exec_mode != "same_close":
                    # Rebalance trade occurs at Close[t - 1] (`lag == 1` or `lag == 2`): if a symbol is already
                    # invalid at `t - 1`, trading out of `w_curr` or into `w_tgt` at Close[t - 1] is unpriceable!
                    if t - 1 >= 0:
                        _check_quarantined_inventory(t - 1, np.nan_to_num(w_curr, nan=0.0), "pre-rebalance close inventory")
                        _check_quarantined_inventory(t - 1, w_tgt, "close rebalance target")
                if propagate_held_nan and (np.any(np.isnan(w_curr)) or not np.isfinite(cash_curr)):
                    # Unknown account state ( #3): NEVER normalize unknown inventory/cash into a new
                    # finite account (`1 - sum(w_tgt) - fee`) by substituting `w_tgt`! Keep `w_curr`, `cash_curr`,
                    # `to_t`, and `exec_gross[t]` unavailable (`NaN`) across all subsequent bars.
                    to_t = np.nan
                    w_curr = np.full(K, np.nan, dtype=float)
                    cash_curr = np.nan
                    started = True
                    net_rets[t] = np.nan
                    turnovers[t] = np.nan
                    exec_gross[t] = np.nan
                    continue
                to_t = float(np.sum(np.abs(w_tgt - w_curr)))
                imp_drag_t = (imp_g * float(ivol[t]) * (to_t ** 1.5)) if (imp_g > 0.0 and to_t > 0.0) else 0.0
                fee_t = to_t * c_rate + imp_drag_t
                w_curr = w_tgt.copy()
                cash_curr = 1.0 - float(np.sum(w_curr)) - fee_t
                started = True
                # Known post-fee default at the trade clock (`nav_post_fee == sum(w_curr) + cash_curr <= 1e-12` #3):
                # evaluate BEFORE consulting any unused missing downstream return leg `cc_isna[t]`!
                if (float(np.sum(w_curr)) + cash_curr) <= 1e-12:
                    net_rets[t] = -1.0
                    turnovers[t] = to_t
                    exec_gross[t] = 0.0
                    w_curr = np.zeros(K, dtype=float)
                    cash_curr = 0.0
                    is_bankrupt = True
                    continue

            exec_gross[t] = (
                float(np.sum(np.abs(w_curr)))
                if (not np.any(np.isnan(w_curr)) and np.isfinite(cash_curr))
                else np.nan
            )
            _check_quarantined_inventory(t, np.nan_to_num(w_curr, nan=0.0), "close-to-close held inventory")
            if propagate_held_nan and (
                np.any(np.isnan(w_curr))
                or not np.isfinite(cash_curr)
                or np.any(cc_isna[t] & (np.abs(w_curr) > 1e-12))
            ):
                net_rets[t] = np.nan
                turnovers[t] = to_t
                w_curr = np.full(K, np.nan, dtype=float)
                cash_curr = np.nan
                continue

            asset_end = w_curr * (1.0 + cc[t])
            cash_end = _step_cash_and_borrow(cash_curr, w_curr, float(rf[t]), is_half_day=False)
            nav_ratio = float(np.sum(asset_end)) + cash_end

            turnovers[t] = to_t
            if nav_ratio <= 1e-12:
                net_rets[t] = -1.0
                w_curr = np.zeros(K, dtype=float)
                cash_curr = 0.0
                is_bankrupt = True
            else:
                net_rets[t] = nav_ratio - 1.0
                w_curr = asset_end / nav_ratio
                cash_curr = cash_end / nav_ratio

    elif exec_mode == "next_open":
        if r_co is None or r_oc is None:
            raise ValueError("next_open requires r_co and r_oc frames")
        missing_co = [c for c in target_cols if c not in r_co.columns]
        missing_oc = [c for c in target_cols if c not in r_oc.columns]
        if missing_co or missing_oc:
            raise KeyError(
                f"r_co/r_oc missing target_weights asset columns: missing_co={missing_co}, missing_oc={missing_oc}"
            )
        co_raw_df = r_co.reindex(index=common_idx, columns=target_cols)
        oc_raw_df = r_oc.reindex(index=common_idx, columns=target_cols)
        co_isna = co_raw_df.isna().to_numpy(dtype=bool, copy=True)
        oc_isna = oc_raw_df.isna().to_numpy(dtype=bool, copy=True)
        co = co_raw_df.fillna(0.0).to_numpy(dtype=float, copy=True)
        oc = oc_raw_df.fillna(0.0).to_numpy(dtype=float, copy=True)

        w_close = np.zeros(K, dtype=float)
        cash_close = 1.0
        started = False
        is_bankrupt = False

        for t in range(1, T):
            emitted[t] = True
            if is_bankrupt:
                net_rets[t] = 0.0
                turnovers[t] = 0.0
                continue

            sig_idx = t - 1
            # 1) Overnight leg: close[t-1] -> open[t] on actual post-close holdings `w_close` and `cash_close`
            _check_quarantined_inventory(t, np.nan_to_num(w_close, nan=0.0), "pre-open carried overnight inventory")
            if propagate_held_nan and (
                np.any(np.isnan(w_close))
                or not np.isfinite(cash_close)
                or np.any(co_isna[t] & (np.abs(w_close) > 1e-12))
            ):
                # Unknown pre-open / post-overnight account state ( #3): NEVER report an unexecuted
                # finite target `sum(|w_tgt|)` as executed gross exposure when `nav_open` / `w_pre_open` is unknown!
                do_rebal_u = (not started) or bool(reb[sig_idx])
                if do_rebal_u:
                    started = True
                    to_u = np.nan
                else:
                    to_u = 0.0
                net_rets[t] = np.nan
                turnovers[t] = to_u
                exec_gross[t] = np.nan
                w_close = np.full(K, np.nan, dtype=float)
                cash_close = np.nan
                continue

            asset_open = w_close * (1.0 + co[t])
            cash_open_pre = _step_cash_and_borrow(cash_close, w_close, float(rf[t]), is_half_day=True)
            nav_open = float(np.sum(asset_open)) + cash_open_pre
            if nav_open <= 1e-12:
                # Known overnight bankruptcy (`nav_open <= 1e-12`): absorbing `-1.0` return with `0` turnover
                # and `0` post-open intraday exposure — NEVER erased by an afternoon missing `r_oc[t] = NaN` ( #3 & #3)!
                net_rets[t] = -1.0
                exec_gross[t] = 0.0
                w_close = np.zeros(K, dtype=float)
                cash_close = 0.0
                is_bankrupt = True
                continue

            w_pre_open = asset_open / nav_open
            cash_pre_open = cash_open_pre / nav_open

            # 2) Opening cross at open[t]: rebalance from `w_pre_open` into `W[t-1]` if rebalance_mask[t-1] is True
            do_rebal = (not started) or bool(reb[sig_idx])
            to_t = 0.0
            if do_rebal:
                w_tgt = W[sig_idx]
                to_t = float(np.sum(np.abs(w_tgt - w_pre_open)))
                imp_drag_t = (imp_g * float(ivol[t]) * (to_t ** 1.5)) if (imp_g > 0.0 and to_t > 0.0) else 0.0
                fee_t = to_t * c_rate + imp_drag_t
                w_open = w_tgt.copy()
                cash_open_post_fee = 1.0 - float(np.sum(w_open)) - fee_t
                started = True
                # Known post-fee default at the opening cross (`nav_open * (sum(w_open) + cash_open_post_fee) <= 1e-12`,
                # #3): evaluate BEFORE consulting any unused missing intraday return leg `oc_isna[t]`!
                nav_open_post_fee = nav_open * (float(np.sum(w_open)) + cash_open_post_fee)
                if nav_open_post_fee <= 1e-12 or (float(np.sum(w_open)) + cash_open_post_fee) <= 1e-12:
                    net_rets[t] = -1.0
                    turnovers[t] = to_t
                    exec_gross[t] = 0.0
                    w_close = np.zeros(K, dtype=float)
                    cash_close = 0.0
                    is_bankrupt = True
                    continue
            else:
                w_open = w_pre_open
                cash_open_post_fee = cash_pre_open

            exec_gross[t] = float(np.sum(np.abs(w_open))) if not np.any(np.isnan(w_open)) else np.nan
            # 3) Intraday leg: open[t] -> close[t] on `w_open` and post-fee `cash_open_post_fee`
            _check_quarantined_inventory(t, np.nan_to_num(w_open, nan=0.0), "post-open intraday inventory")
            if propagate_held_nan and np.any(oc_isna[t] & (np.abs(w_open) > 1e-12)):
                net_rets[t] = np.nan
                turnovers[t] = to_t
                w_close = np.full(K, np.nan, dtype=float)
                cash_close = np.nan
                continue

            asset_close = w_open * (1.0 + oc[t])
            cash_close_end = _step_cash_and_borrow(cash_open_post_fee, w_open, float(rf[t]), is_half_day=True)
            intraday_ratio = float(np.sum(asset_close)) + cash_close_end
            nav_end = nav_open * intraday_ratio

            turnovers[t] = to_t
            if nav_end <= 1e-12 or intraday_ratio <= 1e-12:
                net_rets[t] = -1.0
                w_close = np.zeros(K, dtype=float)
                cash_close = 0.0
                is_bankrupt = True
            else:
                net_rets[t] = nav_end - 1.0
                w_close = asset_close / intraday_ratio
                cash_close = cash_close_end / intraday_ratio
    else:
        raise ValueError(f"Unknown exec_mode: {exec_mode}")

    s_net = pd.Series(net_rets, index=common_idx)
    s_to = pd.Series(turnovers, index=common_idx)
    s_gl = pd.Series(exec_gross, index=common_idx)
    valid = pd.Series(emitted, index=common_idx) if propagate_held_nan else s_net.notna()
    if return_executed_gross:
        return s_net.loc[valid], s_to.loc[valid], s_gl.loc[valid]
    return s_net.loc[valid], s_to.loc[valid]
