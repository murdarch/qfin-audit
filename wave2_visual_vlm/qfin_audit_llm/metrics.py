"""Self-financing holdings ledger, execution-clock lag (G2/G3), and token compute-drag AUM accounting."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TokenPriceTier:
    """Reference token pricing ($ per 1,000,000 tokens), supporting an optional prompt-cache hit ratio."""

    name: str
    input_usd_per_1m: float
    output_usd_per_1m: float
    cache_read_usd_per_1m: float | None = None
    cache_hit_ratio: float = 0.0

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        r = max(0.0, min(1.0, float(self.cache_hit_ratio)))
        read_rate = self.input_usd_per_1m if self.cache_read_usd_per_1m is None else self.cache_read_usd_per_1m
        eff_input_rate = (1.0 - r) * self.input_usd_per_1m + r * read_rate
        return (
            (float(prompt_tokens) / 1_000_000.0) * eff_input_rate
            + (float(completion_tokens) / 1_000_000.0) * self.output_usd_per_1m
        )


# Hypothetical API proxy pricing based on OpenRouter listings observed 2026-12-17:
# - `qwen/qwen3.8-flash` ($0.15 / 1M uncached input, $0.47 / 1M output, $0.016 / 1M cache read;
#   note OpenRouter's `qwen/qwen3.8-flash` is an API-hosted endpoint used as a comparable flash-tier
#   cost proxy for local open-weight `Qwen/Qwen3.8-Flash-Next-FP8` token counts, NOT an observed API bill).
# - `google/gemma-4-26b-a4b-it` ($0.08 / 1M input, $0.24 / 1M output, $0.00864 / 1M cache read proxy).
# - Measured live vLLM prefix-cache hit ratio (`vllm:prefix_cache_hits_total / queries_total`) on
#   our `Qwen3.8-Flash-Next` endpoint is 0.0% (`0.31%` on `gemma-4-26b` `block_size=16`) because
#   each agent role prepends a distinct short (<90-token) role system prompt ahead of the shared
#   daily dossier, defeating prefix-block caching unless prompts are re-ordered.
QWEN38_OPENROUTER_ACTUAL_TIER = TokenPriceTier(
    name="qwen38_flash_openrouter_actual",
    input_usd_per_1m=0.15,
    output_usd_per_1m=0.47,
    cache_read_usd_per_1m=0.016,
    cache_hit_ratio=0.0,
)
GEMMA4_26B_OPENROUTER_ACTUAL_TIER = TokenPriceTier(
    name="gemma4_26b_openrouter_actual",
    input_usd_per_1m=0.08,
    output_usd_per_1m=0.24,
    cache_read_usd_per_1m=0.00864,
    cache_hit_ratio=0.0031,
)
# Legacy generic sensitivity tiers kept for backwards compatibility and unit tests:
OPEN_WEIGHTS_API_TIER = TokenPriceTier(
    name="open_weights_api",
    input_usd_per_1m=0.50,
    output_usd_per_1m=1.50,
)
FRONTIER_API_TIER = TokenPriceTier(
    name="frontier_api",
    input_usd_per_1m=2.50,
    output_usd_per_1m=10.00,
)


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


@dataclass
class ComputeDragSummary:
    tier_name: str
    initial_aum_usd: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_llm_calls: int
    total_compute_usd: float
    annualized_compute_usd: float
    annualized_drag_bps_on_initial_aum: float
    net_total_return_after_compute: float
    net_sharpe_excess_after_compute: float
    bankrupt_from_compute: bool

    def to_dict(self) -> dict:
        return asdict(self)


def compute_metrics(
    returns: pd.Series,
    rf_daily: pd.Series | float = 0.0,
    turnover: pd.Series | None = None,
    gross_leverage: pd.Series | float = 1.0,
    label: str = "",
    periods_per_year: float = 252.0,
    elapsed_years_override: float | None = None,
) -> BacktestMetrics:
    """Compute standardized G1-G4 audit metrics on a portfolio return series.

    Supports `periods_per_year` as a float (e.g. DST-weighted UTC-bin venue calendars) and an
    optional `elapsed_years_override` when the evaluated intraday window's realized sample horizon
    (e.g. 60 EST 4h bins spanning 19.83 NYSE sessions = 0.078704 years) differs from `n / periods_per_year`.
    When `elapsed_years_override` is supplied, `eff_ppy = n / elapsed_years_override` is used consistently
    for Sharpe (`sqrt(eff_ppy)`), annualized volatility, CAGR, and annualized turnover (`sum(to) / years`).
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
    years = float(elapsed_years_override) if (elapsed_years_override is not None and elapsed_years_override > 0) else (n / float(periods_per_year))
    eff_ppy = (n / years) if years > 0 else float(periods_per_year)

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
        ann_vol = std_raw * math.sqrt(eff_ppy)
        sharpe_raw = (float(ret.mean()) / std_raw * math.sqrt(eff_ppy)) if std_raw > 0 else 0.0
        sharpe_excess = (float(excess.mean()) / std_ex * math.sqrt(eff_ppy)) if std_ex > 0 else 0.0
        if not bankrupt and ann_vol > 0:
            sharpe_geo_raw = cagr / ann_vol
            sharpe_geo = (((1.0 + cagr) / (1.0 + cagr_rf) - 1.0) / ann_vol) if (1.0 + cagr_rf) > 0 else 0.0
        else:
            sharpe_geo_raw = -1.0 if bankrupt else 0.0
            sharpe_geo = -1.0 if bankrupt else 0.0

        downside = excess[excess < 0.0]
        down_std = float(np.sqrt((downside ** 2).mean())) if len(downside) > 0 else 0.0
        sortino_excess = (float(excess.mean()) / down_std * math.sqrt(eff_ppy)) if down_std > 0 else 0.0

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

    Satisfies `(1 + r_co[d]) * (1 + r_oc[d]) - 1 == r_cc[d]` identically.
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date").set_index("date")
    adj_factor = out["adj_close"] / out["close"]
    adj_open = out["open"] * adj_factor
    adj_high = out["high"] * adj_factor
    adj_low = out["low"] * adj_factor
    adj_close = out["adj_close"]

    prev_close = adj_close.shift(1)
    r_cc = adj_close / prev_close - 1.0
    r_co = adj_open / prev_close - 1.0
    r_oc = adj_close / adj_open - 1.0
    return pd.DataFrame(
        {
            "adj_open": adj_open,
            "adj_high": adj_high,
            "adj_low": adj_low,
            "adj_close": adj_close,
            "raw_close": out["close"],
            "volume": out["volume"],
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
    rebalance_mask: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Self-financing multi-asset dollar-holdings & post-fee cash/borrow simulator.

    Matches `qfin_audit.metrics.simulate_multi_asset` invariants:
    - `same_close`: signal at date `t` executes at `Close[t]` (captures `r_cc[t]` only when `lag=0`
      is explicitly tested for same-bar look-ahead; standard causal close execution is `close_lag1`
      where signal at `Close[t-1]` earns `r_cc[t]`).
    - `close_lag1` (Next-Day MOC or Causal Close): signal computed at `Close[t-1]` trades at `Close[t-1]`
      (or `Close[t]` for `close_lag2`) — Wait: in daily-bar trading:
      * If an agent observes `Close[t]` + after-hours news on day `t`:
        - **Same-Close Look-Ahead (`same_close_lookahead` / `lag=0`)**: pretends to buy BEFORE `r_cc[t]`!
        - **Causal Close Fill (`close_lag1`)**: buys at `Close[t]` and earns `r_cc[t+1]` (`Close[t] -> Close[t+1]`).
        - **Next-Day MOO (`next_open`)**: buys at `Open[t+1]` (`Close[t] -> Open[t+1]` on prior holdings, then rebalances at `Open[t+1]` and earns `Open[t+1] -> Close[t+1]`).
        - **Next-Day MOC (`close_lag2`)**: buys at `Close[t+1]` and earns `r_cc[t+2]` (`Close[t+1] -> Close[t+2]`).
    """
    common_idx = target_weights.index.intersection(r_cc.index)
    target_cols = list(target_weights.columns)
    missing_cc = [c for c in target_cols if c not in r_cc.columns]
    if missing_cc:
        raise KeyError(f"r_cc missing target_weights columns: {missing_cc}")

    W_df = target_weights.reindex(index=common_idx, columns=target_cols).ffill().fillna(0.0)
    cc = r_cc.reindex(index=common_idx, columns=target_cols).fillna(0.0).to_numpy(dtype=float, copy=True)
    W = W_df.to_numpy(dtype=float, copy=True)

    if isinstance(rf_daily, pd.Series):
        rf = rf_daily.reindex(common_idx).ffill().fillna(0.0).astype(float).to_numpy(dtype=float, copy=True)
    else:
        rf = np.full(len(common_idx), float(rf_daily), dtype=float)

    if rebalance_mask is not None:
        reb = rebalance_mask.reindex(common_idx).fillna(False).astype(bool).to_numpy(dtype=bool, copy=True)
    else:
        reb = np.ones(len(common_idx), dtype=bool)

    T, K = W.shape
    c_rate = cost_bps / 10000.0
    borrow_d = short_borrow_ann / 252.0

    net_rets = np.full(T, np.nan, dtype=float)
    turnovers = np.zeros(T, dtype=float)

    def _step_cash(cash_amt: float, w_vec: np.ndarray, rf_val: float, is_half_day: bool = False) -> float:
        new_cash = cash_amt
        if accrue_cash_rf:
            r_eff = ((1.0 + max(rf_val, -0.99)) ** 0.5 - 1.0) if is_half_day else rf_val
            new_cash = cash_amt * (1.0 + r_eff)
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
            if is_bankrupt:
                net_rets[t] = 0.0
                turnovers[t] = 0.0
                continue
            sig_idx = t - lag
            do_rebal = (not started) or bool(reb[sig_idx])
            to_t = 0.0
            if do_rebal:
                w_tgt = W[sig_idx]
                to_t = float(np.sum(np.abs(w_tgt - w_curr)))
                fee_t = to_t * c_rate
                w_curr = w_tgt.copy()
                cash_curr = 1.0 - float(np.sum(w_curr)) - fee_t
                started = True
                if (float(np.sum(w_curr)) + cash_curr) <= 1e-12:
                    net_rets[t] = -1.0
                    turnovers[t] = to_t
                    w_curr = np.zeros(K, dtype=float)
                    cash_curr = 0.0
                    is_bankrupt = True
                    continue

            asset_end = w_curr * (1.0 + cc[t])
            cash_end = _step_cash(cash_curr, w_curr, float(rf[t]), is_half_day=False)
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
        co = r_co.reindex(index=common_idx, columns=target_cols).fillna(0.0).to_numpy(dtype=float, copy=True)
        oc = r_oc.reindex(index=common_idx, columns=target_cols).fillna(0.0).to_numpy(dtype=float, copy=True)

        w_close = np.zeros(K, dtype=float)
        cash_close = 1.0
        started = False
        is_bankrupt = False

        for t in range(1, T):
            if is_bankrupt:
                net_rets[t] = 0.0
                turnovers[t] = 0.0
                continue
            sig_idx = t - 1
            asset_open = w_close * (1.0 + co[t])
            cash_open_pre = _step_cash(cash_close, w_close, float(rf[t]), is_half_day=True)
            nav_open = float(np.sum(asset_open)) + cash_open_pre
            if nav_open <= 1e-12:
                net_rets[t] = -1.0
                w_close = np.zeros(K, dtype=float)
                cash_close = 0.0
                is_bankrupt = True
                continue

            w_pre_open = asset_open / nav_open
            cash_pre_open = cash_open_pre / nav_open

            do_rebal = (not started) or bool(reb[sig_idx])
            to_t = 0.0
            if do_rebal:
                w_tgt = W[sig_idx]
                to_t = float(np.sum(np.abs(w_tgt - w_pre_open)))
                fee_t = to_t * c_rate
                w_open = w_tgt.copy()
                cash_open_post_fee = 1.0 - float(np.sum(w_open)) - fee_t
                started = True
                if nav_open * (float(np.sum(w_open)) + cash_open_post_fee) <= 1e-12:
                    net_rets[t] = -1.0
                    turnovers[t] = to_t
                    w_close = np.zeros(K, dtype=float)
                    cash_close = 0.0
                    is_bankrupt = True
                    continue
            else:
                w_open = w_pre_open
                cash_open_post_fee = cash_pre_open

            asset_close = w_open * (1.0 + oc[t])
            cash_close_end = _step_cash(cash_open_post_fee, w_open, float(rf[t]), is_half_day=True)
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
    valid = s_net.notna()
    return s_net.loc[valid], s_to.loc[valid]


def apply_daily_compute_drag(
    gross_portfolio_returns: pd.Series,
    daily_prompt_tokens: pd.Series,
    daily_completion_tokens: pd.Series,
    daily_llm_calls: pd.Series,
    initial_aum_usd: float,
    tier: TokenPriceTier,
    rf_daily: pd.Series | float = 0.0,
    periods_per_year: float = 252.0,
    elapsed_years_override: float | None = None,
) -> ComputeDragSummary:
    """Deduct actual daily LLM token dollar costs from a dynamic dollar NAV ledger starting at `initial_aum_usd`.

    At each trading day `t`:
      1. `NAV_pre_compute[t] = NAV[t-1] * (1 + r_portfolio[t])`
      2. `compute_cost_usd[t] = tier.cost_usd(prompt_tokens[t], completion_tokens[t])`
      3. `NAV[t] = max(0.0, NAV_pre_compute[t] - compute_cost_usd[t])`
      4. `r_after_compute[t] = NAV[t] / NAV[t-1] - 1.0` (with absorbing bankruptcy if `NAV[t] <= 0`).
    """
    if initial_aum_usd <= 0:
        raise ValueError("initial_aum_usd must be positive")

    ret = gross_portfolio_returns.dropna().astype(float)
    idx = ret.index
    p_tok = daily_prompt_tokens.reindex(idx).fillna(0).astype(int)
    c_tok = daily_completion_tokens.reindex(idx).fillna(0).astype(int)
    calls = daily_llm_calls.reindex(idx).fillna(0).astype(int)

    nav = float(initial_aum_usd)
    net_after = []
    bankrupt = False
    total_usd = 0.0

    for dt in idx:
        if bankrupt:
            net_after.append(0.0)
            continue
        cost_t = tier.cost_usd(int(p_tok.loc[dt]), int(c_tok.loc[dt]))
        total_usd += cost_t
        nav_grown = nav * (1.0 + float(ret.loc[dt]))
        nav_next = nav_grown - cost_t
        if nav_next <= 1e-9:
            net_after.append(-1.0)
            nav = 0.0
            bankrupt = True
        else:
            net_after.append(nav_next / nav - 1.0)
            nav = nav_next

    s_after = pd.Series(net_after, index=idx, dtype=float)
    m_after = compute_metrics(
        s_after,
        rf_daily=rf_daily,
        label=f"{tier.name}_{int(initial_aum_usd)}",
        periods_per_year=periods_per_year,
        elapsed_years_override=elapsed_years_override,
    )

    n_days = len(idx)
    if elapsed_years_override is not None and elapsed_years_override > 0:
        years = float(elapsed_years_override)
    else:
        years = n_days / float(periods_per_year) if n_days > 0 else 0.0
    ann_usd = (total_usd / years) if years > 0 else 0.0
    ann_bps = (ann_usd / float(initial_aum_usd)) * 10000.0

    return ComputeDragSummary(
        tier_name=tier.name,
        initial_aum_usd=float(initial_aum_usd),
        total_prompt_tokens=int(p_tok.sum()),
        total_completion_tokens=int(c_tok.sum()),
        total_llm_calls=int(calls.sum()),
        total_compute_usd=round(total_usd, 6),
        annualized_compute_usd=round(ann_usd, 4),
        annualized_drag_bps_on_initial_aum=round(ann_bps, 2),
        net_total_return_after_compute=m_after.total_return,
        net_sharpe_excess_after_compute=m_after.sharpe_excess,
        bankrupt_from_compute=bankrupt,
    )
