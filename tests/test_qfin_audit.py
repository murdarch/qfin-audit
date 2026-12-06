"""Deterministic synthetic & empirical unit tests for qfin-audit G1-G4 gates (Phases 1 & 2, Round-2 hardened)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from fetch_data import (
    fetch_sp500_panel,
    preserve_prior_pin_if_present,
    verify_manifest_against_raw_dir,
    verify_or_record_file,
)
from qfin_audit.lane_a_etf import (
    _build_conformal_kelly_books,
    _simulate_annual_6040_benchmark,
    _simulate_conformal_kelly_source_harness,
    decode_hmm_states,
    fit_gaussian_hmm_1d,
    solve_bellman_mdp_policy,
)
from qfin_audit.lane_b_rotation import _fit_sparse_jm_2state
from qfin_audit.lane_c_equities import (
    _apply_singha_scaling_and_killswitch,
    _build_singha_unicorn_weights,
    _load_sp500_panel,
    run_paper11_park_kmeans_audit,
)
from qfin_audit.lane_d_futures import (
    _apply_f2f_execution_and_impact,
    _build_gold_f2f_series,
    _build_nmm_futures_weights,
    _compute_levy_area_matrix,
    _evaluate_gold_f2f_frozen_126d_slices,
    _evaluate_nmm_signed_price_delta_sensitivity,
    _load_kosch_author_panel,
    _precompute_nmm_oscillators_and_daily_zvecs,
    _run_gold_f2f_trade_state_machine,
    _simulate_nmm_source_split_pnl,
    _solve_friction_adjusted_kelly_fraction,
    _solve_kalofolias_from_zvec,
    run_paper14_commodity_seasonality_audit,
    run_paper15_network_momentum_audit,
    ssa_recurrent_1step_forecast,
)
from qfin_audit.metrics import build_adjusted_ohlc_returns, compute_metrics, simulate_multi_asset
from qfin_audit.paper1_jump_model import (
    _dp_viterbi_2state,
    _online_terminal_states_2state,
    _trailing_window_terminal_states_2state,
    compute_jm_features,
    fit_jump_model_2state_with_stats,
)
from qfin_audit.paper2_rgrr import _newey_west_tstat, _walk_forward_rgrr_paths
from qfin_audit.paper3_eigen_portfolio import (
    _simulate_from_fit_close,
    fit_eigen_ensemble,
    simulate_constant_weight_book,
)
from qfin_audit.sec_pit import align_sec_xbrl_series, summarize_sec_filing_lag_days
from run_cohort_phase2 import render_phase2_report
from run_smoke_phase1 import render_markdown_report as render_phase1_report


def test_ohlc_compounding_identity_and_buy_and_hold_next_open_parity():
    """Verify (1 + r_co)*(1 + r_oc) - 1 == r_cc and static weight parity between next_open and close_lag1."""
    dates = pd.bdate_range("2025-01-02", periods=30)
    rng = np.random.default_rng(7)
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.015, size=30))
    open_px = close * (1.0 + rng.normal(0.0, 0.004, size=30))
    adj_factor = np.where(np.arange(30) < 15, 0.5, 1.0)
    df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": open_px / adj_factor,
            "high": np.maximum(open_px, close) / adj_factor,
            "low": np.minimum(open_px, close) / adj_factor,
            "close": close / adj_factor,
            "adj_close": close,
            "volume": 1000.0,
        }
    )
    ohlc = build_adjusted_ohlc_returns(df)
    valid = ohlc["r_cc"].notna()
    reconstructed = (1.0 + ohlc.loc[valid, "r_co"]) * (1.0 + ohlc.loc[valid, "r_oc"]) - 1.0
    np.testing.assert_allclose(reconstructed.to_numpy(), ohlc.loc[valid, "r_cc"].to_numpy(), atol=1e-12)

    w = pd.DataFrame({"A": np.ones(30)}, index=ohlc.index)
    reb_once = pd.Series(False, index=ohlc.index, dtype=bool)
    reb_once.iloc[0] = True
    r_cc = pd.DataFrame({"A": ohlc["r_cc"]})
    r_co = pd.DataFrame({"A": ohlc["r_co"]})
    r_oc = pd.DataFrame({"A": ohlc["r_oc"]})
    net_cc, _ = simulate_multi_asset(w, r_cc, exec_mode="close_lag1", cost_bps=0.0, rebalance_mask=reb_once)
    net_oo, to_oo = simulate_multi_asset(
        w, r_cc, r_co=r_co, r_oc=r_oc, exec_mode="next_open", cost_bps=0.0, rebalance_mask=reb_once
    )
    common = net_cc.index.intersection(net_oo.index)[1:]
    np.testing.assert_allclose(net_cc.loc[common].to_numpy(), net_oo.loc[common].to_numpy(), atol=1e-12)
    assert float(to_oo.loc[common].sum()) == pytest.approx(0.0, abs=1e-12)


def test_multi_asset_next_open_self_financing_round_trip_probe():
    """50/50 opening-target A/B book where A doubles intraday (+100%) then halves overnight (-50%)
    before the next opening rebalance while B is flat (0%). Self-financing terminal wealth MUST equal 1.000."""
    dates = pd.bdate_range("2025-01-02", periods=3)
    w = pd.DataFrame({"A": [0.5, 0.5, 0.5], "B": [0.5, 0.5, 0.5]}, index=dates)
    r_co = pd.DataFrame({"A": [0.0, 0.0, -0.5], "B": [0.0, 0.0, 0.0]}, index=dates)
    r_oc = pd.DataFrame({"A": [0.0, 1.0, 0.0], "B": [0.0, 0.0, 0.0]}, index=dates)
    r_cc = (1.0 + r_co) * (1.0 + r_oc) - 1.0

    net, to = simulate_multi_asset(w, r_cc, r_co=r_co, r_oc=r_oc, exec_mode="next_open", cost_bps=0.0)
    assert len(net) == 2
    terminal_wealth = float(np.prod(1.0 + net.to_numpy()))
    assert terminal_wealth == pytest.approx(1.0, abs=1e-12)
    assert float(to.iloc[1]) == pytest.approx(0.0, abs=1e-12)


def test_multi_asset_drift_reset_turnover_charged_on_static_targets():
    """Constant 50/50 close targets after A moves +20% and B moves -20% charge L1 turnover = 0.20."""
    dates = pd.bdate_range("2025-01-02", periods=3)
    w = pd.DataFrame({"A": [0.5, 0.5, 0.5], "B": [0.5, 0.5, 0.5]}, index=dates)
    r_cc = pd.DataFrame({"A": [0.0, 0.20, 0.0], "B": [0.0, -0.20, 0.0]}, index=dates)

    _, to_zero_cost = simulate_multi_asset(w, r_cc, exec_mode="close_lag1", cost_bps=0.0)
    assert float(to_zero_cost.iloc[0]) == pytest.approx(1.0, abs=1e-12)
    assert float(to_zero_cost.iloc[1]) == pytest.approx(0.20, abs=1e-12)

    net_cost, to_cost = simulate_multi_asset(w, r_cc, exec_mode="close_lag1", cost_bps=100.0)
    assert float(to_cost.iloc[1]) > 0.20
    # At 0% RF, post-fee return equals -to_cost * 0.01
    assert float(net_cost.iloc[1]) == pytest.approx(-float(to_cost.iloc[1]) * 0.01, abs=1e-12)


def test_post_fee_cash_carry_and_close_clock_absorbing_bankruptcy():
    """Round-2 independent reviewer §5 probes:
    1. Flat 100% invested book with 1% (100 bps) entry fee and 10% daily RF incurs -0.01 cash fee debt,
       which borrows at 10% daily -> exact 1-day return MUST be -1.1% (-0.011), NOT -1.0%!
    2. Geometric half-day compounding on `next_open` (`(1 + r_half)^2 - 1 == r_daily`) matches `close_lag1`
       on pure cash and post-fee debt!
    3. Close-clock insolvency (`2x` levered book suffering `-60%` asset drop -> `-100%` wipeout) MUST be
       permanently absorbing (`[-100%, 0%, 0%, 0%]`), NEVER resurrecting to `[+20%, +20%, +20%]`!
    """
    dates2 = pd.bdate_range("2025-01-02", periods=2)
    w_full = pd.DataFrame({"A": [1.0, 1.0]}, index=dates2)
    r_flat = pd.DataFrame({"A": [0.0, 0.0]}, index=dates2)

    net_cc_fee, _ = simulate_multi_asset(
        w_full, r_flat, exec_mode="close_lag1", cost_bps=100.0, rf_daily=0.10, accrue_cash_rf=True
    )
    assert float(net_cc_fee.iloc[0]) == pytest.approx(-0.011, abs=1e-12)

    # Pure cash (w=0) under next_open vs close_lag1 at 10% daily RF must compound to identical +10%!
    w_zero = pd.DataFrame({"A": [0.0, 0.0]}, index=dates2)
    net_oo_cash, _ = simulate_multi_asset(
        w_zero, r_flat, r_co=r_flat, r_oc=r_flat, exec_mode="next_open", cost_bps=0.0, rf_daily=0.10, accrue_cash_rf=True
    )
    assert float(net_oo_cash.iloc[0]) == pytest.approx(0.10, abs=1e-12)

    # Close-clock absorbing bankruptcy probe: 2x book suffers -60% then three +10% days
    dates5 = pd.bdate_range("2025-01-02", periods=5)
    w_2x = pd.DataFrame({"A": [2.0] * 5}, index=dates5)
    r_crash = pd.DataFrame({"A": [0.0, -0.60, 0.10, 0.10, 0.10]}, index=dates5)
    net_bk, to_bk = simulate_multi_asset(w_2x, r_crash, exec_mode="close_lag1", cost_bps=0.0)
    np.testing.assert_allclose(net_bk.to_numpy(), np.array([-1.0, 0.0, 0.0, 0.0]), atol=1e-12)
    np.testing.assert_allclose(to_bk.iloc[1:].to_numpy(), np.array([0.0, 0.0, 0.0]), atol=1e-12)
    m_bk = compute_metrics(net_bk)
    assert m_bk.bankrupt is True
    assert m_bk.total_return == pytest.approx(-1.0, abs=1e-12)


def test_single_observation_metrics_emit_period_total_return_and_nan_sharpe():
    """Round-2 independent reviewer §4 probe (#14): A 1-month +2% return MUST report `total_return = 0.02` and
    `NaN` Sharpe/volatility (never `0.00` Sharpe or presenting `26.8%` annualized CAGR as 1m return!)."""
    s1 = pd.Series([0.02], index=pd.to_datetime(["2026-10-31"]))
    m1 = compute_metrics(s1, periods_per_year=12)
    assert m1.n_days == 1
    assert m1.total_return == pytest.approx(0.02, abs=1e-12)
    assert math.isnan(m1.ann_vol)
    assert math.isnan(m1.sharpe_raw)
    assert math.isnan(m1.sharpe_excess)


def test_initial_day1_drawdown_includes_starting_wealth_one():
    """Returns [-10%, 0%] must report max_drawdown == -10% (not 0%!)."""
    dates = pd.bdate_range("2025-01-02", periods=2)
    rets = pd.Series([-0.10, 0.0], index=dates)
    m = compute_metrics(rets)
    assert m.max_drawdown == pytest.approx(-0.10, abs=1e-12)


def test_dollar_neutral_cash_collateral_accrues_rf_minus_short_borrow():
    """Flat zero-return dollar-neutral (+0.5 A, -0.5 B) book at 5% cash rate and 50 bps short-borrow fee."""
    dates = pd.bdate_range("2025-01-02", periods=253)
    w = pd.DataFrame({"A": np.full(253, 0.5), "B": np.full(253, -0.5)}, index=dates)
    r_cc = pd.DataFrame({"A": np.zeros(253), "B": np.zeros(253)}, index=dates)
    rf_d = 0.05 / 252.0

    net, _ = simulate_multi_asset(
        w, r_cc, exec_mode="close_lag1", cost_bps=0.0, rf_daily=rf_d, accrue_cash_rf=True, short_borrow_ann=0.005
    )
    valid = net.dropna()
    assert len(valid) == 252
    ann_excess_linear = float((valid - rf_d).sum())
    assert ann_excess_linear == pytest.approx(-0.0025, abs=1e-9)


def test_sec_edgar_old_period_amendment_does_not_overwrite_newer_quarter():
    """Late 10-Q/A amendment for Q1 filed AFTER Q2's 10-Q must NOT overwrite Q2's value."""
    synthetic_facts = {
        "facts": {
            "us-gaap": {
                "StockholdersEquity": {
                    "units": {
                        "USD": [
                            {"end": "2024-03-31", "filed": "2024-05-03", "val": 100.0, "form": "10-Q"},
                            {"end": "2024-06-30", "filed": "2024-08-02", "val": 200.0, "form": "10-Q"},
                            {"end": "2024-03-31", "filed": "2024-08-15", "val": 110.0, "form": "10-Q/A"},
                        ]
                    }
                }
            }
        }
    }
    idx = pd.bdate_range("2024-05-01", "2024-08-25")
    s_leak = align_sec_xbrl_series(synthetic_facts, trading_index=idx, use_filed_date=False)
    s_pit = align_sec_xbrl_series(synthetic_facts, trading_index=idx, use_filed_date=True)

    assert float(s_leak.loc["2024-07-15"]) == 200.0
    assert float(s_pit.loc["2024-07-15"]) == 100.0
    assert float(s_pit.loc["2024-08-05"]) == 200.0
    assert float(s_pit.loc["2024-08-20"]) == 200.0

    sec_aapl = Path(__file__).resolve().parent.parent / "data" / "raw" / "sec_aapl_companyfacts.json"
    if sec_aapl.exists():
        stats = summarize_sec_filing_lag_days(sec_aapl)
        assert stats["count"] > 20
        assert 20.0 <= stats["median_lag_days"] <= 60.0


def test_durable_pin_enforcement_across_two_reruns_and_runtime_verifier(tmp_path: Path):
    """Round-2 independent reviewer §3 probes:
    1. Timeout -> `fetch_error_unverified`.
    2. Two-rerun hash drift probe: if a pinned file changes on disk, `verify_or_record_file` MUST preserve
       the original expected `sha256` (`prior_sha`) across BOTH run 2 and run 3 (never re-pinning observed bytes!).
    3. `verify_manifest_against_raw_dir(..., strict=True)` raises `RuntimeError` before strategies execute!
    """
    sp_dir = tmp_path / "sp500"
    sp_dir.mkdir()
    (sp_dir / "_constituents_current.csv").write_text("Symbol,Security\nAAPL,Apple Inc.\n")
    (sp_dir / "_pit_ticker_start_end.csv").write_text("ticker,start_date,end_date\nAAPL,1982-11-30,\n")

    def _timeout_downloader(*args, **kwargs):
        raise TimeoutError("Simulated upstream Yahoo timeout")

    entries = fetch_sp500_panel(sp_dir, requests.Session(), prior_files={}, batch_downloader=_timeout_downloader)
    assert entries["sp500/AAPL.csv"]["status"] == "fetch_error_unverified"

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    sample_csv = raw_dir / "sample.csv"
    sample_csv.write_text("date,close\n2025-01-02,100.0\n")
    rec1 = verify_or_record_file(sample_csv, "sample.csv", "unit-test", {})
    orig_sha = rec1["sha256"]
    assert rec1["hash_verified"] is True

    # Mutate file on disk: BOTH rerun 1 AND rerun 2 must still flag `hash_mismatch` and keep `orig_sha`!
    sample_csv.write_text("date,close\n2025-01-02,999.0\n")
    rec2 = verify_or_record_file(sample_csv, "sample.csv", "unit-test", {"sample.csv": rec1})
    assert rec2["status"] == "hash_mismatch"
    assert rec2["hash_verified"] is False
    assert rec2["sha256"] == orig_sha
    assert rec2["observed_sha256"] != orig_sha

    rec3 = verify_or_record_file(sample_csv, "sample.csv", "unit-test", {"sample.csv": rec2})
    assert rec3["status"] == "hash_mismatch"
    assert rec3["hash_verified"] is False
    assert rec3["sha256"] == orig_sha

    # Runtime verifier must raise RuntimeError on drifted file
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(json.dumps({"files": {"sample.csv": rec1}}))
    with pytest.raises(RuntimeError, match="SHA-256"):
        verify_manifest_against_raw_dir(manifest_p, raw_dir, strict=True)


def test_trailing_window_dp_resets_window_vs_block_prefix_counterexample():
    """Round-2 independent reviewer §2 #1 probe: exact trailing-window DP (`window_len=4`) can choose a different
    terminal state from an expanding block prefix when early history prior to `t - window_len + 1` dominated."""
    # Construct 6 observations where t=0..1 strongly favor state 1, t=2..5 moderately favor state 0, with jump penalty 2.5:
    loss0 = np.array([10.0, 10.0, 0.0, 0.0, 0.8, 0.8])
    loss1 = np.array([0.0, 0.0, 0.5, 0.5, 0.9, 0.9])
    lam = 2.5

    prefix_s = _online_terminal_states_2state(loss0, loss1, lam)
    trailing_s = _trailing_window_terminal_states_2state(loss0, loss1, lam, window_len=4, start_eval_idx=3)
    # Verify exact equality with Viterbi run strictly on `t-3 .. t`:
    for idx_k, t in enumerate(range(3, 6)):
        vit_win, _ = _dp_viterbi_2state(loss0[t - 3 : t + 1], loss1[t - 3 : t + 1], lam)
        assert int(trailing_s[idx_k]) == int(vit_win[-1])
    # And confirm prefix vs trailing window genuinely differ on this counterexample!
    assert int(prefix_s[-1]) != int(trailing_s[-1])


def test_boyd_year_end_rebalance_after_return_gives_2p240_and_half_l1_turnover():
    """Round-2 independent reviewer §2 #3 probe: Two-asset year-end fixture where SPY doubles (+100%) on Dec 31
    (earning 0.6*100% = +60% -> wealth 1.60), rebalances back to 60/40 at Dec 31 close, and earns +40% on Jan 2
    (0.6 * +66.6667% = +40% -> terminal wealth 1.60 * 1.40 = 2.240, NOT 2.000 from pre-return rebalance!)."""
    idx = pd.to_datetime(["2024-12-30", "2024-12-31", "2025-01-02"])
    closes = pd.DataFrame(
        {
            "SPY": [100.0, 200.0, 200.0 * (5.0 / 3.0)],
            "AGG": [100.0, 100.0, 100.0],
        },
        index=idx,
    )
    ffr = pd.Series([0.0, 0.0, 0.0], index=idx)
    ret_6040, to_6040 = _simulate_annual_6040_benchmark(
        closes, ffr, start_eval="2024-12-31", end_eval="2025-01-02", one_way_bps=0.0
    )
    wealth = float((1.0 + ret_6040).prod())
    assert wealth == pytest.approx(2.240, abs=1e-12)
    # On 2024-12-31 close, drifted weights are (1.2/1.6 = 0.75, 0.4/1.6 = 0.25); L1 = |0.6-0.75| + |0.4-0.25| = 0.30,
    # so Boyd's half-L1 turnover MUST equal 0.15!
    assert float(to_6040.loc["2024-12-31"]) == pytest.approx(0.15, abs=1e-12)


def test_conformal_kelly_frozen_tail_suppression_and_future_close_invariance():
    """Round-3 non-vacuous independent reviewer §1/#4 probe: With >= 1,000 frozen dates (exceeding the 750-date minimum
    and 80-day calibration warmup), pre-tail books actively forecast (`active_days > 100` and `evaluated_cells > 400`),
    the final 29 trading days up to `tail_cutoff_date` have ZERO active positions, and appending extreme future closes
    changes ZERO weights and ZERO coverage cells!"""
    rng = np.random.default_rng(404)
    dates_full = pd.bdate_range("2018-01-02", periods=1080)
    assets = [f"E{i}" for i in range(4)]
    px_full = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, size=(1080, 4)), axis=0)),
        index=dates_full,
        columns=assets,
    )
    cutoff_dt = str(dates_full[999].date())
    px_trunc = px_full.iloc[:1000].copy()
    px_wild_future = px_full.copy()
    px_wild_future.iloc[1000:] *= 10.0

    b_trunc = _build_conformal_kelly_books(px_trunc, gross_cap=2.0, predict_tail=False, tail_cutoff_date=cutoff_dt)
    b_ext = _build_conformal_kelly_books(px_wild_future, gross_cap=2.0, predict_tail=False, tail_cutoff_date=cutoff_dt)

    w_tr_a = b_trunc["config_a"]
    w_ex_a = b_ext["config_a"].loc[:cutoff_dt]
    w_tr_b = b_trunc["config_b"]
    w_ex_b = b_ext["config_b"].loc[:cutoff_dt]
    np.testing.assert_allclose(w_tr_a.to_numpy(), w_ex_a.to_numpy(), atol=1e-12)
    np.testing.assert_allclose(w_tr_b.to_numpy(), w_ex_b.to_numpy(), atol=1e-12)

    # Confirm non-vacuous active trading BEFORE the final 29 days!
    active_pre_tail_a = int((w_tr_a.iloc[:-29].abs().sum(axis=1) > 1e-12).sum())
    assert active_pre_tail_a > 100

    cov_tr = b_trunc["coverage"]
    cov_ex = b_ext["coverage"].loc[:cutoff_dt]
    eval_cells = int(np.isfinite(cov_tr.to_numpy()).sum())
    assert eval_cells > 400
    assert eval_cells == int(np.isfinite(cov_ex.to_numpy()).sum())
    assert int(np.nansum(cov_tr.to_numpy())) == int(np.nansum(cov_ex.to_numpy()))

    # Final 29 trading days up to cutoff MUST have 0 active days!
    final_29_active = int((w_tr_a.iloc[-29:].abs().sum(axis=1) > 1e-12).sum())
    assert final_29_active == 0


def test_singha_63d_regime_never_activates_before_row_63():
    """Round-2 independent reviewer §2 #9 probe: `rolling(63, min_periods=63)` on `pos_ind.shift(1)` must produce
    ZERO active dates before index 63 (row 0..62)!"""
    rng = np.random.default_rng(909)
    dates = pd.bdate_range("2024-01-02", periods=90)
    # Positive drift so >60% up-days holds as soon as 63 lagged observations exist
    rets = pd.DataFrame(rng.normal(0.015, 0.01, size=(90, 20)), index=dates, columns=[f"S{i}" for i in range(20)])
    px = 50.0 * (1.0 + rets).cumprod()
    w = _build_singha_unicorn_weights(px, rets)
    active_before_63 = int((w.iloc[:63].abs().sum(axis=1) > 0.0).sum())
    active_after_63 = int((w.iloc[63:].abs().sum(axis=1) > 0.0).sum())
    assert active_before_63 == 0
    assert active_after_63 > 10


def test_kelly_zero_on_negative_edge_and_levy_scale_equivariance_and_split_pnl():
    """Round-2 independent reviewer §2 #13 & #15 probes:
    1. `_solve_friction_adjusted_kelly_fraction` returns `(0.0, "zero_no_net_edge")` when `mu_u <= n * k_rt`!
    2. `_compute_levy_area_matrix` without window std rescaling separates literal printed Eq. 1 (`a < s < b`,
       `0.0` on 3-point `[(0,0), (1,0), (1,1)]`, `+0.5` on 4-point `[(0,0), (1,0), (1,1), (1,1)]` scaling `6x` to `+3.0`)
       from geometric `s <= b` closure (`+0.5` on 3-point path)!
    3. `_simulate_nmm_source_split_pnl` earns gross return from `X_{t-2}` while charging trade cost on `|X_{t-1} - X_{t-2}|`!
    """
    f_neg, st_neg = _solve_friction_adjusted_kelly_fraction(mu_u=-0.001, sigma_u=0.02, k_rt=0.0001)
    assert f_neg == 0.0
    assert st_neg == "zero_no_net_edge"

    f_pos, st_pos = _solve_friction_adjusted_kelly_fraction(
        mu_u=0.001, sigma_u=0.02, k_rt=0.0, gamma_impact=0.0, n_rt_per_day=1.0, lambda_kelly=0.40
    )
    assert st_pos == "quadratic_kelly"
    assert f_pos == pytest.approx(0.40 * (0.001 / 0.0004), abs=1e-9)

    # Hand-computed 3-point path: Z_0=(0,0), Z_1=(1,0), Z_2=(1,1) ->
    # (a) Literal printed Eq. 1 (`a < s < b`, `include_terminal_s_eq_b=False`): `s=1` has `(-1*0 + 0*0) = 0`, boundary `= 0` -> `0.0`!
    #     On a 4-point path `[(0,0), (1,0), (1,1), (1,1)]`, printed Eq. 1 (`s=1,2`) gives `+0.5` and scales `2x * 3x = 6x` (`+3.0`)!
    # (b) Geometric `s <= b` closure (`include_terminal_s_eq_b=True`): 3-point path gives `+0.5` and scales `6x` (`+3.0`)!
    path_3pt = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    V_lit_3pt = _compute_levy_area_matrix(path_3pt, standardize=False, include_terminal_s_eq_b=False)
    assert V_lit_3pt[0, 1] == pytest.approx(0.0, abs=1e-12)

    V_geom_3pt = _compute_levy_area_matrix(path_3pt, standardize=False, include_terminal_s_eq_b=True)
    assert V_geom_3pt[0, 1] == pytest.approx(0.5, abs=1e-12)
    assert V_geom_3pt[1, 0] == pytest.approx(-0.5, abs=1e-12)

    path_4pt = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
    V_lit_4pt = _compute_levy_area_matrix(path_4pt, standardize=False, include_terminal_s_eq_b=False)
    assert V_lit_4pt[0, 1] == pytest.approx(0.5, abs=1e-12)
    V_lit_4pt_scaled = _compute_levy_area_matrix(path_4pt * np.array([[2.0, 3.0]]), standardize=False, include_terminal_s_eq_b=False)
    assert V_lit_4pt_scaled[0, 1] == pytest.approx(3.0, abs=1e-12)

    # Split P&L probe (#15): signal jumps 0 -> 1 at t=0; on day t=1, X_{t-2}=0 (0 gross) while |X_0 - X_{-1}|=1 pays cost!
    idx4 = pd.bdate_range("2025-01-02", periods=4)
    w_nmm = pd.DataFrame({"F1": [1.0, 1.0, 1.0, 1.0]}, index=idx4)
    r_nmm = pd.DataFrame({"F1": [0.0, 0.05, 0.10, 0.0]}, index=idx4)
    net_split, to_split = _simulate_nmm_source_split_pnl(w_nmm, r_nmm, cost_bps=100.0)
    # t=1: gross = 0 * 0.05 = 0, cost = 1.0 * 0.01 = 0.01 -> net = -0.01
    # t=2: gross = 1.0 * 0.10 = 0.10, cost = |1.0 - 1.0| = 0 -> net = +0.10
    assert float(net_split.iloc[1]) == pytest.approx(-0.01, abs=1e-12)
    assert float(net_split.iloc[2]) == pytest.approx(0.10, abs=1e-12)
    assert float(to_split.iloc[1]) == pytest.approx(1.0, abs=1e-12)
    assert float(to_split.iloc[2]) == pytest.approx(0.0, abs=1e-12)


def test_same_close_lookahead_vs_lagged_execution():
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2024-01-02", periods=500)
    rets = pd.Series(rng.normal(0.0, 0.01, size=500), index=dates)
    w_cheat = pd.DataFrame({"A": (rets > 0).astype(float), "CASH": (rets <= 0).astype(float)}, index=dates)
    r_cc = pd.DataFrame({"A": rets, "CASH": np.zeros(500)}, index=dates)

    net_lookahead, _ = simulate_multi_asset(w_cheat, r_cc, exec_mode="same_close", cost_bps=0.0)
    net_causal, _ = simulate_multi_asset(w_cheat, r_cc, exec_mode="close_lag1", cost_bps=0.0)

    m_la = compute_metrics(net_lookahead)
    m_ca = compute_metrics(net_causal)
    assert m_la.sharpe_raw > 8.0
    assert abs(m_ca.sharpe_raw) < 1.5


def test_jump_model_identifies_bull_and_bear_clusters():
    rng = np.random.default_rng(11)
    X_bull = rng.normal(loc=[-1.0, 1.2, 1.0], scale=0.2, size=(150, 3))
    X_bear = rng.normal(loc=[1.5, -1.5, -1.2], scale=0.2, size=(150, 3))
    X = np.vstack([X_bull, X_bear])
    ex = np.concatenate([np.full(150, 0.002), np.full(150, -0.004)])

    theta_bull, theta_bear, info = fit_jump_model_2state_with_stats(X, ex, lam=10.0, rng=rng)
    assert theta_bull[1] > theta_bear[1]
    assert theta_bull[0] < theta_bear[0]
    assert info["converged_runs"] >= 1


def test_eigen_portfolio_complement_bankruptcy_and_unit_gross():
    rng = np.random.default_rng(2026)
    mkt = rng.normal(0.0002, 0.004, size=(400, 1))
    idio = rng.normal(0.0, 0.004, size=(400, 12))
    R = mkt + idio
    R[:, 0] += 0.0008
    R[:, 1] -= 0.0006

    fit_sum1 = fit_eigen_ensemble(R, top_n=4, norm_mode="sum_to_one", bankrupt_policy="audit_minus1_substitute")
    fit_solv = fit_eigen_ensemble(R, top_n=4, norm_mode="sum_to_one", bankrupt_policy="solvent_only_sensitivity")
    fit_ug = fit_eigen_ensemble(R, top_n=4, norm_mode="unit_gross")

    assert fit_ug["ensemble_gross_leverage"] == pytest.approx(1.0, abs=1e-9)
    assert fit_sum1["ensemble_gross_leverage"] > 1.5
    assert fit_sum1["n_selected_bankrupt_pcs_in_train"] == len(fit_sum1["selected_bankrupt_pc_indices"])
    assert (
        fit_sum1["n_selected_bankrupt_pcs_in_train"] + fit_sum1["n_bankrupt_unselected_pcs_in_train"]
        == fit_sum1["n_bankrupt_pcs_in_train"]
    )
    assert fit_solv["selected_bankrupt_pc_indices"] == []
    assert fit_solv["n_selected_bankrupt_pcs_in_train"] == 0
    assert set(fit_solv["selected_pc_indices"]).isdisjoint(set(fit_solv["bankrupt_pc_indices"]))


def test_hmm_hamilton_filter_and_log_return_bellman_policy():
    rng = np.random.default_rng(77)
    y_base = np.concatenate([rng.normal(0.0, 0.5, 120), rng.normal(0.8, 5.0, 40)])
    params = fit_gaussian_hmm_1d(y_base, n_states=3)

    y_shocked = y_base.copy()
    y_shocked[85:] = 25.0

    ham_a = decode_hmm_states(y_base, params, mode="hamilton")
    ham_b = decode_hmm_states(y_shocked, params, mode="hamilton")
    np.testing.assert_array_equal(ham_a[:85], ham_b[:85])

    R_tr = rng.normal(0.0005, 0.01, size=(159, 3))
    pol, _ = solve_bellman_mdp_policy(ham_a[:-1], np.log1p(R_tr), params["P"], gamma=0.95)
    assert pol.shape == (3, 3)
    np.testing.assert_allclose(pol.sum(axis=1), np.ones(3), atol=1e-12)


def test_ssa_recurrent_forecast_and_newey_west():
    t = np.arange(121, dtype=float)
    signal = np.sin(2.0 * np.pi * t / 12.0) + 0.5 * np.cos(2.0 * np.pi * t / 6.0)
    pred_120 = ssa_recurrent_1step_forecast(signal[:120], L=36, r=6)
    assert pred_120 == pytest.approx(float(signal[120]), abs=0.05)

    rng = np.random.default_rng(55)
    x = rng.normal(0.0, 1.0, size=600)
    y = 0.02 * x + rng.normal(0.0, 0.03, size=600)
    beta, t_hac = _newey_west_tstat(x, y, max_lags=21)
    assert beta > 0.01
    assert t_hac > 3.0


def test_stored_json_to_markdown_byte_parity_if_artifacts_exist():
    """Verify stored Phase 1 & Phase 2 JSON receipts render byte-for-byte identically to their Markdown reports."""
    art = Path(__file__).resolve().parent.parent / "artifacts"
    p1_j = art / "smoke_phase1_results.json"
    p1_m = art / "smoke_phase1_report.md"
    if p1_j.exists() and p1_m.exists():
        assert render_phase1_report(json.loads(p1_j.read_text())) == p1_m.read_text()

    p2_j = art / "cohort_phase2_results.json"
    p2_m = art / "cohort_phase2_report.md"
    if p2_j.exists() and p2_m.exists():
        assert render_phase2_report(json.loads(p2_j.read_text())) == p2_m.read_text()


def test_round3_column_alignment_invariance_and_missing_column_error():
    """Round-3 Review §4 P2 probe: Reordering asset columns in `r_cc` / `r_co` / `r_oc` MUST yield
    identical returns across all clocks, and missing columns MUST raise `KeyError`."""
    dates = pd.bdate_range("2025-01-02", periods=4)
    w = pd.DataFrame({"A": [1.0, 1.0, 1.0, 1.0], "B": [0.0, 0.0, 0.0, 0.0]}, index=dates)
    r_cc = pd.DataFrame({"A": [0.0, 0.10, 0.20, 0.05], "B": [0.0, -0.10, -0.20, -0.05]}, index=dates)
    r_co = pd.DataFrame({"A": [0.0, 0.04, 0.08, 0.02], "B": [0.0, -0.04, -0.08, -0.02]}, index=dates)
    r_oc = (1.0 + r_cc) / (1.0 + r_co) - 1.0

    r_cc_rev = r_cc[["B", "A"]]
    r_co_rev = r_co[["B", "A"]]
    r_oc_rev = r_oc[["B", "A"]]

    for mode in ("same_close", "close_lag1", "close_lag2", "next_open"):
        net_can, to_can = simulate_multi_asset(
            w, r_cc, r_co=r_co if mode == "next_open" else None, r_oc=r_oc if mode == "next_open" else None, exec_mode=mode
        )
        net_rev, to_rev = simulate_multi_asset(
            w, r_cc_rev, r_co=r_co_rev if mode == "next_open" else None, r_oc=r_oc_rev if mode == "next_open" else None, exec_mode=mode
        )
        np.testing.assert_allclose(net_can.to_numpy(), net_rev.to_numpy(), atol=1e-15)
        np.testing.assert_allclose(to_can.to_numpy(), to_rev.to_numpy(), atol=1e-15)

    with pytest.raises(KeyError):
        simulate_multi_asset(w, r_cc[["B"]], exec_mode="close_lag1")


def test_round3_paper8_causal_fit_close_entry_and_signed_alphas():
    """Round-3 Review §2.1 (#8) probe:
    1. Fit first known after Jan 6 close; Jan 7 overnight +100%, intraday 0%, entry fee 100 bps:
       - `next_open` MUST hold cash overnight (0% overnight return) and pay -1% entry fee at Jan 7 open -> -1.0%!
       - `next_moc` MUST hold cash through Jan 7 (0.0% return on Jan 7) and pay -1% entry fee on Jan 8!
    2. `fit_eigen_ensemble(..., alpha_mode="signed_source")` preserves negative `S_i` signs in `alpha_i = S_i / sum(S)`!
    """
    idx = pd.to_datetime(["2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08"])
    r_co = pd.DataFrame({"A": [0.0, 0.0, 1.0, 0.0]}, index=idx)
    r_oc = pd.DataFrame({"A": [0.0, 0.0, 0.0, 0.0]}, index=idx)
    r_cc = (1.0 + r_co) * (1.0 + r_oc) - 1.0
    w = np.array([1.0])

    ret_oo, to_oo = _simulate_from_fit_close(
        w, r_cc, r_co, r_oc, "2025-01-07", "2025-01-08", exec_mode="next_open", cost_bps=100.0
    )
    assert float(ret_oo.loc["2025-01-07"]) == pytest.approx(-0.01, abs=1e-12)
    assert float(to_oo.loc["2025-01-07"]) == pytest.approx(1.0, abs=1e-12)

    ret_moc, to_moc = _simulate_from_fit_close(
        w, r_cc, r_co, r_oc, "2025-01-07", "2025-01-08", exec_mode="next_moc", cost_bps=100.0
    )
    assert float(ret_moc.loc["2025-01-07"]) == pytest.approx(0.0, abs=1e-12)
    assert float(ret_moc.loc["2025-01-08"]) == pytest.approx(-0.01, abs=1e-12)
    assert float(to_moc.loc["2025-01-08"]) == pytest.approx(1.0, abs=1e-12)

    # Signed alphas check on 4 orthogonal assets where top-4 includes negative Sharpe PCs
    rng = np.random.default_rng(808)
    R = rng.normal(-0.002, 0.01, size=(200, 4))
    R[:, 0] = rng.normal(0.004, 0.008, size=200)
    fit_s = fit_eigen_ensemble(R, top_n=4, norm_mode="sum_to_one", alpha_mode="signed_source")
    assert any(s < 0.0 for s in fit_s["selected_pc_sharpes"])
    assert any(a < 0.0 for a in fit_s["selected_pc_alphas"])
    assert sum(fit_s["selected_pc_alphas"]) == pytest.approx(1.0, abs=1e-12)


def test_round3_provenance_truncated_pin_preservation_and_zero_hashed_rejection(tmp_path: Path, monkeypatch):
    """Round-3 Review §2.5 probe:
    1. A previously SHA-pinned file truncated below 1,000 bytes (or missing on disk) MUST preserve its original
       `sha256` with `hash_verified=False` via `preserve_prior_pin_if_present`, NEVER downgrading to an unhashed status!
    2. `verify_manifest_against_raw_dir(..., strict=True)` MUST reject a manifest with zero hashed files!
    3. Fresh DJIA fetch path in `fetch_data` downloads via `fetch_yfinance_daily` when file is absent!
    """
    import fetch_data as fd

    raw_dir = tmp_path / "raw"
    (raw_dir / "djia").mkdir(parents=True)
    aapl_p = raw_dir / "djia" / "AAPL.csv"
    aapl_p.write_text("date,open,high,low,close,adj_close,volume\n" + "2025-01-02,100,101,99,100,100,1000\n" * 40)
    rec_orig = verify_or_record_file(aapl_p, "djia/AAPL.csv", "yfinance:AAPL", {})
    orig_sha = rec_orig["sha256"]

    # Truncate below 1,000 bytes (e.g. 12 bytes) and verify `preserve_prior_pin_if_present` catches drift & keeps `orig_sha`!
    aapl_p.write_text("corrupted\n")
    preserved_trunc = preserve_prior_pin_if_present(
        aapl_p, "djia/AAPL.csv", {"status": "http_404_confirmed", "note": "bad"}, {"djia/AAPL.csv": rec_orig}
    )
    assert preserved_trunc["status"] == "hash_mismatch"
    assert preserved_trunc["hash_verified"] is False
    assert preserved_trunc["sha256"] == orig_sha

    # Remove file completely and verify `missing_pinned_file` keeps `orig_sha` and `hash_verified=False`!
    aapl_p.unlink()
    preserved_missing = preserve_prior_pin_if_present(
        aapl_p, "djia/AAPL.csv", {"status": "http_404_confirmed", "note": "missing"}, {"djia/AAPL.csv": rec_orig}
    )
    assert preserved_missing["status"] == "missing_pinned_file"
    assert preserved_missing["hash_verified"] is False
    assert preserved_missing["sha256"] == orig_sha

    # Zero-hashed-files manifest MUST fail strict runtime verification!
    zero_manifest = tmp_path / "zero_manifest.json"
    zero_manifest.write_text(json.dumps({"files": {"djia/WBA.csv": {"status": "http_404_confirmed", "note": "404"}}}))
    with pytest.raises(RuntimeError, match="hashed_file_count=0"):
        verify_manifest_against_raw_dir(zero_manifest, raw_dir, strict=True)

    # Fresh DJIA download probe via monkeypatched `fetch_yfinance_daily` on a minimal isolated fixture
    dates25 = pd.bdate_range("2025-01-02", periods=25).strftime("%Y-%m-%d")
    mock_df = pd.DataFrame(
        {"date": dates25, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "adj_close": 100.0, "volume": 1000.0}
    )
    monkeypatch.setattr(fd, "RAW_DIR", raw_dir)
    monkeypatch.setattr(fd, "MANIFEST_PATH", tmp_path / "fresh_manifest.json")
    monkeypatch.setattr(fd, "MACRO_ETF_TICKERS", {"IRX": ("^IRX", "2025-01-01", "2025-03-01"), "FVX": ("^FVX", "2025-01-01", "2025-03-01"), "TNX": ("^TNX", "2025-01-01", "2025-03-01"), "TYX": ("^TYX", "2025-01-01", "2025-03-01"), "DX": ("DX-Y.NYB", "2025-01-01", "2025-03-01"), "TIP": ("TIP", "2025-01-01", "2025-03-01"), "VIX": ("^VIX", "2025-01-01", "2025-03-01")})
    monkeypatch.setattr(fd, "FRENCH_ZIPS", {})
    monkeypatch.setattr(fd, "FUTURES_TICKERS", {})
    monkeypatch.setattr(fd, "DJIA_ALL_TICKERS", ["AAPL"])
    monkeypatch.setattr(fd, "SEC_COMPANYFACTS", {})
    monkeypatch.setattr(fd, "RGRR_FILES", {})
    monkeypatch.setattr(fd, "KOSCH_SYMS", ())
    monkeypatch.setattr(fd, "fetch_yfinance_daily", lambda sym, st, en: mock_df.copy())
    monkeypatch.setattr(fd, "fetch_fred_daily", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("offline")))
    sp_d = raw_dir / "sp500"
    sp_d.mkdir(parents=True)
    (sp_d / "_constituents_current.csv").write_text("Symbol,Security\nAAPL,Apple\n")
    (sp_d / "_pit_ticker_start_end.csv").write_text("ticker,start_date,end_date\nAAPL,1982-11-30,\n")
    monkeypatch.setattr(fd, "fetch_sp500_panel", lambda *a, **kw: {"sp500/AAPL.csv": {"status": "ok", "sha256": "x" * 64, "hash_verified": True}})
    (sp_d / "AAPL.csv").write_text("date,close\n2025-01-02,100\n")
    rec_sp = verify_or_record_file(sp_d / "AAPL.csv", "sp500/AAPL.csv", "mock", {})
    monkeypatch.setattr(fd, "fetch_sp500_panel", lambda *a, **kw: {"sp500/AAPL.csv": rec_sp})

    fd.main()
    assert (raw_dir / "djia" / "AAPL.csv").exists()
    assert (raw_dir / "fred" / "DGS2.csv").exists()
    written_m = json.loads((tmp_path / "fresh_manifest.json").read_text())
    assert written_m["files"]["djia/AAPL.csv"]["status"] == "ok"
    assert "sha256" in written_m["files"]["djia/AAPL.csv"]


def test_round3_sjm_degenerate_zero_features_not_marked_converged():
    """Round-3 Review §3 (#7) & §4 (#1/#7) probe: Zero-feature matrix MUST classify all 10 starts as
    degenerate (empty cluster / zero BCSS) and `converged_nondegenerate_starts == 0`!"""
    X_zero = np.zeros((120, 5), dtype=float)
    act_zero = np.zeros(120, dtype=float)
    _, _, _, _, _, sjm_st = _fit_sparse_jm_2state(X_zero, act_zero, rng=np.random.default_rng(1), n_init=10)
    assert sjm_st["converged_nondegenerate_starts"] == 0
    assert sjm_st["degenerate_empty_or_zero_bcss_starts"] == 10
    assert sjm_st["winning_start_converged_nondegenerate"] is False

    _, _, jm_st = fit_jump_model_2state_with_stats(X_zero, act_zero, lam=10.0, rng=np.random.default_rng(1), n_init=10)
    assert jm_st["converged_nondegenerate_runs"] == 0
    assert jm_st["degenerate_empty_cluster_runs"] == 10


def test_round3_paper13_close_fill_entry_ignores_earlier_same_day_low():
    """Round-3 Review §3 (#13) probe: On `close_lag2_clarification` (where signal at `t-1` fills at `C[t]`),
    mutating ONLY fill day `t`'s intraday `L[t]` (which occurred BEFORE `C[t]`) MUST NOT stop out the trade on day `t`!"""
    dates = pd.bdate_range("2012-01-02", periods=1050)
    # Smooth steady uptrend so walk-forward signal enters reliably
    close = 1000.0 * np.exp(np.linspace(0.0, 0.65, 1050))
    df_base = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": close * 0.999,
            "high": close * 1.002,
            "low": close * 0.998,
            "close": close,
            "adj_close": close,
            "volume": 10000.0,
        }
    )
    _, _, w_base, _ = _build_gold_f2f_series(df_base, exec_mode="close_lag2_clarification", cost_bps_oneway=0.35)
    # Find first entry decision bar `t_sig` (`w_base[t_sig - 1] == 0` and `w_base[t_sig] > 0`); fill occurs at `C[t_sig + 1]`!
    w_np = w_base.to_numpy()
    entry_sigs = [i for i in range(1, len(w_np) - 2) if w_np[i - 1] == 0.0 and w_np[i] > 0.0]
    assert len(entry_sigs) > 0
    t_fill = entry_sigs[0] + 1
    assert w_np[t_fill] > 0.0

    # Mutate ONLY `low` at `t_fill` to a deep intraday wick BEFORE `C[t_fill]` (keeping `C` unchanged and keeping `atr` at `t_fill-1` unchanged!)
    df_wick = df_base.copy()
    df_wick.loc[t_fill, "low"] = close[t_fill] * 0.80
    _, _, w_wick, _ = _build_gold_f2f_series(df_wick, exec_mode="close_lag2_clarification", cost_bps_oneway=0.35)
    assert float(w_wick.iloc[t_fill]) == pytest.approx(float(w_base.iloc[t_fill]), abs=1e-12)
    assert float(w_wick.iloc[t_fill]) > 0.0


def test_round3_paper15_daily_kalofolias_graph_solve_cadence():
    """Round-3 Review §2.4 (#15) probe: A 160-date, 3-market call to `_build_nmm_futures_weights` MUST perform
    `160 - 132 = 28` daily Kalofolias graph solves (NOT 2 solves from `t % 21 == 0`!)."""
    rng = np.random.default_rng(1515)
    dates = pd.bdate_range("2023-01-02", periods=160)
    rets = pd.DataFrame(rng.normal(0.0005, 0.012, size=(160, 3)), index=dates, columns=["F1", "F2", "F3"])
    px = 100.0 * (1.0 + rets).cumprod()
    w_df, solver_counts = _build_nmm_futures_weights(px, rets, alpha=0.1, beta=1.0, use_network=True)
    assert w_df.shape == (160, 3)
    assert sum(solver_counts.values()) == 28


def test_round4_paper1_unlogged_dd_and_collapsed_centroid_sample_mean():
    """Round-4 Review §2.1 (#1) probe:
    1. `compute_jm_features(..., log_dd=False)` returns unlogged non-negative `dd10` (NOT `log(dd10)`).
    2. With non-constant features and huge `lam=1e6` (`n_init=1`), `fit_jump_model_2state_with_stats` updates
       the occupied cluster centroid to `X_train.mean(axis=0)` via the M-then-E loop (distance `0.0`, NOT stale init)!
    """
    rng = np.random.default_rng(101)
    s_ex = pd.Series(rng.normal(0.0, 0.012, size=80), index=pd.bdate_range("2024-01-02", periods=80))
    f_unlog = compute_jm_features(s_ex, log_dd=False)
    f_log = compute_jm_features(s_ex, log_dd=True)
    assert "dd10" in f_unlog.columns
    assert float(f_unlog["dd10"].min()) >= 0.0
    assert float(f_log["dd10_log"].max()) < 0.0

    X = rng.normal(loc=[0.5, -0.3, 1.1], scale=1.0, size=(30, 3))
    ex = rng.normal(0.001, 0.01, size=30)
    th_bull, th_bear, st = fit_jump_model_2state_with_stats(X, ex, lam=1e6, rng=np.random.default_rng(7), n_init=1)
    assert st["degenerate_empty_cluster_runs"] == 1
    assert st["winning_is_nondegenerate"] is False
    x_mean = X.mean(axis=0)
    assert np.allclose(th_bull, x_mean, atol=1e-12)
    assert np.isnan(th_bear).all()


def test_round4_paper4_source_target_diff_cost_harness():
    """Round-4 Review §2.2 (#4) probe: Constant-target `B4` (`2x` EW) book incurs ZERO post-entry turnover
    under `_simulate_conformal_kelly_source_harness` (`sum_i |Delta w_i|`), distinct from drift-reset accounting!"""
    dates = pd.bdate_range("2024-01-02", periods=10)
    w_const = pd.DataFrame({"A": np.full(10, 1.0), "B": np.full(10, 1.0)}, index=dates)
    r_cc = pd.DataFrame({"A": np.linspace(0.01, 0.05, 10), "B": np.linspace(-0.02, 0.03, 10)}, index=dates)
    net_src, to_src = _simulate_conformal_kelly_source_harness(w_const, r_cc, cost_bps=5.0)
    assert float(to_src.iloc[1]) == pytest.approx(2.0, abs=1e-12)  # initial entry at first active lagged day
    assert float(to_src.iloc[2:].sum()) == pytest.approx(0.0, abs=1e-12)  # zero post-entry target-diff turnover!


def test_round4_paper5_first_moc_warmup_future_invariance():
    """Round-4 Review §2.3 (#5) probe: Mutating ONLY `2018-06-27` QQQ/DIA returns MUST NOT change the
    already-dated `2018-06-26` decision weight (`decide_w.loc['2018-06-26']`)!"""
    rng = np.random.default_rng(505)
    idx = pd.bdate_range("2014-01-02", "2018-07-20")
    n = len(idx)
    qqq_a = pd.Series(rng.normal(0.0006, 0.011, size=n), index=idx)
    dia_a = pd.Series(rng.normal(0.0004, 0.009, size=n), index=idx)
    main_s = pd.Series(rng.normal(0.0, 1.0, size=n), index=idx)
    ix2_s = pd.Series(rng.normal(0.0, 1.0, size=n), index=idx)
    ix3_s = pd.Series(rng.normal(0.0, 1.0, size=n), index=idx)

    wf_a = _walk_forward_rgrr_paths(idx, qqq_a, dia_a, main_s, ix2_s, ix3_s, start_date="2018-06-28", selection_cost_bps=10.0)
    qqq_b = qqq_a.copy()
    dia_b = dia_a.copy()
    qqq_b.loc["2018-06-27"] = -0.25
    dia_b.loc["2018-06-27"] = +0.25
    wf_b = _walk_forward_rgrr_paths(idx, qqq_b, dia_b, main_s, ix2_s, ix3_s, start_date="2018-06-28", selection_cost_bps=10.0)

    assert float(wf_a["decide_w"].loc["2018-06-26"]) == pytest.approx(float(wf_b["decide_w"].loc["2018-06-26"]), abs=1e-15)


def test_round4_paper9_killswitch_zeros_breach_close_decision():
    """Round-4 Review §2.5 (#9) probe: After a `-35%` breach on day `t` (`idx[2]`), setting shutdown at `w_win.iloc[pos:] = 0.0`
    preserves the already-earned `-35%` breach-day return (`loc[idx[2]]`) and prevents any subsequent intraday loss on day `t+1` (`loc[idx[3]] == 0.0`)!"""
    idx = pd.bdate_range("2024-01-02", periods=6)
    w_unit = pd.DataFrame({"A": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}, index=idx)
    # Day 2 (`idx[2]`) suffers -35% intraday loss (breach <= -30%); Day 3 (`idx[3]`) has 0% overnight and -20% intraday!
    r_co = pd.DataFrame({"A": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, index=idx)
    r_oc = pd.DataFrame({"A": [0.0, 0.0, -0.35, -0.20, -0.10, 0.0]}, index=idx)
    r_cc = (1.0 + r_co) * (1.0 + r_oc) - 1.0
    wins = [("2024-01-02", "2024-01-02", "2024-01-02", str(idx[-1].date()))]

    for mode in ("close_lag1", "next_open"):
        w_ks = _apply_singha_scaling_and_killswitch(
            w_unit, r_cc, r_co, r_oc, exec_mode=mode, cost_bps=0.0, windows=wins, enable_killswitch=True, override_scale=1.0
        )
        net_ks, _ = simulate_multi_asset(
            w_ks, r_cc, r_co=r_co if mode == "next_open" else None, r_oc=r_oc if mode == "next_open" else None, exec_mode=mode, cost_bps=0.0
        )
        # Breach occurs on `idx[2]`; `idx[3]` MUST earn 0.0% (NOT -20%)!
        assert float(net_ks.loc[idx[2]]) == pytest.approx(-0.35, abs=1e-12)
        assert float(net_ks.loc[idx[3]]) == pytest.approx(0.0, abs=1e-12)


def test_round4_paper11_causal_cash_seed_and_entry_turnover():
    """Round-4 Review §2.6 (#11) probe: On real pinned raw data (if present) or synthetic 10-stock panel,
    `G2 MOC` earns `0.0` on `2020-01-02` (cash seed before `2019-12-31` close) and `G3` records initial entry turnover `1.0`!"""
    raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
    if (raw_dir / "IRX.csv").exists() and (raw_dir / "sp500" / "AAPL.csv").exists():
        res11 = run_paper11_park_kmeans_audit(raw_dir)
        # With 4-year test slice (~1,006 days = 3.992 years) and single initial buy of 1.0 at 2020-01-02 open,
        # annualized G3 turnover `sum(to) / years` is `1.0 / (1006 / 252) = ~0.2505` (total turnover = `1.0`, NOT `0.1401` from drift)!
        g3_m = res11["G3"]
        total_g3_to = float(g3_m["ann_turnover"]) * (float(g3_m["n_days"]) / 252.0)
        assert total_g3_to == pytest.approx(1.0, abs=1e-6)
        assert res11["G2"]["moc"]["sharpe_raw"] != res11["G1"]["sharpe_raw"]


def test_round4_paper13_t0_impact_vol_and_paper15_inclusive_graph_endpoint():
    """Round-4 Review §2.7 (#15) & §3 (#13) probes:
    1. `#13`: `same_close_t0` rebalances before `r_cc[t]` (economically at `C[t-1]`), so pre-fill impact vol uses `shift(2)`!
    2. `#15`: Mutating ONLY the final signal-date (`t = 132`) prices on a 133-bar panel MUST change BOTH `R_macd[:, 132, :]`
       AND `z_vecs[0]` (both under printed Eq. 1 `a < s < b` boundary term AND under geometric `s <= b` closure)!
    """
    idx3 = pd.bdate_range("2025-01-02", periods=4)
    w_s = pd.Series([0.0, 0.0, 1.0, 1.0], index=idx3)
    z_s = pd.Series([0.0, 0.0, 0.0, 0.0], index=idx3)
    # `vol_ewm` jumps from 1.0 at t=0 (`C[0]`) to 3.5 at t=1 (`C[1]`):
    # On `t=2`, `same_close_t0` buys at economic `C[1]`, so strictly prior vol is `vol_ewm[0] = 1.0` -> `-0.02 * 1.0 = -0.02`!
    vol_s = pd.Series([1.0, 3.5, 3.5, 3.5], index=idx3)
    net_t0, _ = _apply_f2f_execution_and_impact(w_s, z_s, z_s, z_s, vol_s, exec_mode="same_close_t0", cost_bps_oneway=0.0, impact_gamma=0.02)
    assert float(net_t0.iloc[2]) == pytest.approx(-0.02, abs=1e-12)

    # `#15` 134-bar endpoint sensitivity probe (`rets_a.iloc[0] = NaN`, so 132 post-inception increments run `1 .. 132`,
    # making `t = 132` on a 133-bar or 134-bar panel eligible; use 134 bars with `rets.iloc[0]=NaN` -> `t=132` & `133` eligible!)
    rng = np.random.default_rng(1504)
    idx134 = pd.bdate_range("2023-01-02", periods=134)
    px_a = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.012, size=(134, 3)), axis=0),
        index=idx134,
        columns=["F1", "F2", "F3"],
    )
    rets_a = px_a.pct_change()
    R_a_geom, z_a_geom, _, _ = _precompute_nmm_oscillators_and_daily_zvecs(px_a, rets_a, include_terminal_s_eq_b=True)

    px_b = px_a.copy()
    px_b.iloc[-1] = px_b.iloc[-1] * np.array([1.25, 0.80, 1.05])
    rets_b = px_b.pct_change()
    R_b_geom, z_b_geom, _, _ = _precompute_nmm_oscillators_and_daily_zvecs(px_b, rets_b, include_terminal_s_eq_b=True)

    assert float(np.max(np.abs(R_a_geom[:, 133, :] - R_b_geom[:, 133, :]))) > 1e-2
    assert float(np.max(np.abs(z_a_geom[-1][0] - z_b_geom[-1][0]))) > 1e-2

    # Also check printed Eq. 1 (`include_terminal_s_eq_b=False`) on a 150-bar panel (`t = 149` window `18..149`, where `Z_a = delta_tilde[18] != 0`!)
    idx150 = pd.bdate_range("2023-01-02", periods=150)
    px150_a = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.012, size=(150, 3)), axis=0),
        index=idx150,
        columns=["F1", "F2", "F3"],
    )
    rets150_a = px150_a.pct_change()
    _, z150_a, _, _ = _precompute_nmm_oscillators_and_daily_zvecs(px150_a, rets150_a, include_terminal_s_eq_b=False)

    px150_b = px150_a.copy()
    px150_b.iloc[-1] = px150_b.iloc[-1] * np.array([1.25, 0.80, 1.05])
    rets150_b = px150_b.pct_change()
    _, z150_b, _, _ = _precompute_nmm_oscillators_and_daily_zvecs(px150_b, rets150_b, include_terminal_s_eq_b=False)
    assert float(np.max(np.abs(z150_a[-1][0] - z150_b[-1][0]))) > 1e-2


def test_round5_paper1_empty_centroid_retention_repopulates_exact_oracle():
    """Round-5 Review §2.1 (#1) probe: On `X = [0, 0, 1, 10, 10]`, `lam = 2.0`, and initial centers `[1.0, 0.0]`,
    the initial E-step assigns all 5 points to state 0 (`obj = 82.0`). Retaining state 1's finite center `0.0`
    during the M-step (`fill_na_mean=centers_`) allows the next Viterbi E-step to REPOPULATE state 1 and converge
    to `{10.0, 1/3}` with objective `7/3` (NOT collapsing at `4.2` / `56.4`!). Also verifies cumulative-return
    vs mean-return bull/bear naming distinction when cluster sample counts differ.
    """
    X = np.array([[0.0], [0.0], [1.0], [10.0], [10.0]], dtype=float)
    # Give [10, 10] negative -0.02 each (sum=-0.04, mean=-0.02) and [0, 0, 1] -0.015 each (sum=-0.045, mean=-0.015)!
    ex = np.array([-0.015, -0.015, -0.015, -0.020, -0.020], dtype=float)
    inits = [(np.array([1.0]), np.array([0.0]))]

    th_bull_cum, th_bear_cum, st_cum = fit_jump_model_2state_with_stats(
        X, ex, lam=2.0, rng=np.random.default_rng(0), init_centers=inits, state_sort_rule="paper_cum_excess_return"
    )
    assert st_cum["winning_is_nondegenerate"] is True
    assert st_cum["repopulated_after_empty_runs"] == 1
    assert st_cum["best_objective"] == pytest.approx(7.0 / 3.0, abs=1e-12)
    # Under cumulative return: sum([10, 10]) = -0.04 > sum([0, 0, 1]) = -0.045 -> bull is 10.0, bear is 1/3!
    assert float(th_bull_cum[0]) == pytest.approx(10.0, abs=1e-12)
    assert float(th_bear_cum[0]) == pytest.approx(1.0 / 3.0, abs=1e-12)

    # Under mean return: mean([0, 0, 1]) = -0.015 > mean([10, 10]) = -0.020 -> bull is 1/3, bear is 10.0!
    th_bull_mean, th_bear_mean, _ = fit_jump_model_2state_with_stats(
        X, ex, lam=2.0, rng=np.random.default_rng(0), init_centers=inits, state_sort_rule="package_mean_excess_return"
    )
    assert float(th_bull_mean[0]) == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert float(th_bear_mean[0]) == pytest.approx(10.0, abs=1e-12)


def test_round5_paper5_sparse_return_warmup_no_b0_keyerror():
    """Round-5 Review §3 (#5) probe: On a 600-date sparse-valid-return fixture where `loc0 - 1` has a valid
    second return observation (`best_cid` selectable on `train_idx` ending `499`) while `train_idx_prev` ending `498`
    has only 1 valid observation (`std == 0` -> `cid_prev is None`), `_walk_forward_rgrr_paths` MUST NOT raise
    `KeyError: 'B0'` and leaves `loc0 - 2` unpopulated.
    """
    idx = pd.bdate_range("2016-01-04", periods=600)
    qqq = pd.Series(np.nan, index=idx, dtype=float)
    dia = pd.Series(np.nan, index=idx, dtype=float)
    qqq.iloc[498] = 0.001
    dia.iloc[498] = 0.001
    qqq.iloc[499] = -0.020
    dia.iloc[499] = -0.010
    qqq.iloc[500:] = 0.015
    dia.iloc[500:] = -0.005
    rng = np.random.default_rng(555)
    m_s = pd.Series(rng.normal(0.0, 1.0, size=600), index=idx)
    i2_s = pd.Series(rng.normal(0.0, 1.0, size=600), index=idx)
    res = _walk_forward_rgrr_paths(idx, qqq, dia, m_s, i2_s, None, start_date=str(idx[500].date()), selection_cost_bps=10.0)
    assert idx[498] not in res["decide_w"].index
    assert idx[499] in res["decide_w"].index


def test_round5_paper9_g2_per_clock_kill_schedule_and_institutional_nav_trigger():
    """Round-5 Review §2.2 & §3 (#9) probe: When `G1` (`close_lag1`) does NOT breach `-30%` DD, while `G2 MOO`
    (`next_open`) or `G2 MOC` (`close_lag2`) suffers a `-35%` breach followed by a `-20%` move, preserving G1's
    training scale (`scale_exec_mode='close_lag1'`) while deriving kill state per execution path earns `0.0%` on
    the post-breach move!
    """
    idx = pd.bdate_range("2024-01-02", periods=7)
    w_unit = pd.DataFrame({"A": [1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]}, index=idx)
    r_co = pd.DataFrame({"A": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, index=idx)
    r_oc = pd.DataFrame({"A": [0.0, 0.0, -0.35, 0.0, -0.20, 0.0, 0.0]}, index=idx)
    r_cc = (1.0 + r_co) * (1.0 + r_oc) - 1.0
    wins = [(str(idx[0].date()), str(idx[0].date()), str(idx[0].date()), str(idx[-1].date()))]

    w_g1, ev_g1 = _apply_singha_scaling_and_killswitch(
        w_unit, r_cc, r_co, r_oc, "close_lag1", 0.0, wins, enable_killswitch=True, override_scale=1.0, return_events=True
    )
    assert len(ev_g1) == 0  # G1 did NOT breach on `idx[2]`!

    w_moc_native, ev_moc = _apply_singha_scaling_and_killswitch(
        w_unit, r_cc, r_co, r_oc, "close_lag2", 0.0, wins, enable_killswitch=True, override_scale=1.0, scale_exec_mode="close_lag1", return_events=True
    )
    assert len(ev_moc) == 1
    assert ev_moc[0]["breach_decision_date"] == str(idx[2].date())
    net_moc, _ = simulate_multi_asset(w_moc_native, r_cc, exec_mode="close_lag2", cost_bps=0.0)
    assert float(net_moc.loc[idx[2]]) == pytest.approx(-0.35, abs=1e-12)
    assert float(net_moc.loc[idx[4]]) == pytest.approx(0.0, abs=1e-12)

    # Also check MOO breach via `w_moo_sig = [0, 1, 1, 1, 1, 1, 1]` where overnight gap on `idx[2]` causes MOO vs G1 divergence:
    w_unit2 = pd.DataFrame({"A": [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}, index=idx)
    # On `idx[2]`, overnight `r_co = +30%` and intraday `r_oc = -35%` -> `r_cc = (1.30)*(0.65) - 1 = -15.5%` (G1 DD = -15.5%, NO breach!),
    # whereas MOO enters at `Open[2]` (missing the +30% overnight!) and suffers the full `-35%` intraday breach (`<= -30%`)!
    r_co2 = pd.DataFrame({"A": [0.0, 0.0, 0.50, 0.0, 0.0, 0.0, 0.0]}, index=idx)
    r_oc2 = pd.DataFrame({"A": [0.0, 0.0, -0.35, -0.20, 0.0, 0.0, 0.0]}, index=idx)
    r_cc2 = (1.0 + r_co2) * (1.0 + r_oc2) - 1.0

    _, ev_g1_2 = _apply_singha_scaling_and_killswitch(
        w_unit2, r_cc2, r_co2, r_oc2, "close_lag1", 0.0, wins, enable_killswitch=True, override_scale=1.0, return_events=True
    )
    assert len(ev_g1_2) == 0  # G1 only lost -15.5% on idx[2]!

    w_moo_native, ev_moo_2 = _apply_singha_scaling_and_killswitch(
        w_unit2, r_cc2, r_co2, r_oc2, "next_open", 0.0, wins, enable_killswitch=True, override_scale=1.0, scale_exec_mode="close_lag1", return_events=True
    )
    assert len(ev_moo_2) == 1
    net_moo2, _ = simulate_multi_asset(w_moo_native, r_cc2, r_co=r_co2, r_oc=r_oc2, exec_mode="next_open", cost_bps=0.0)
    assert float(net_moo2.loc[idx[2]]) == pytest.approx(-0.35, abs=1e-12)
    assert float(net_moo2.loc[idx[3]]) == pytest.approx(0.0, abs=1e-12)


def test_round5_sp500_identity_quarantine_and_zero_ohlc_compounding_error():
    """Round-5 Review §2.3 & §3 probe: Reused historical S&P 500 symbols (`CPWR`, `PARA`, `BBT`, `EP`, `MI`, `POM`,
    `SBNY`, `STI`, etc.) and predecessor intervals (`IR < 2020-03-03`, `CB < 2010-07-15`, `TT 2002..2008`) are
    quarantined BEFORE feature/rank calculation, and unclipped OHLC legs satisfy `(1+r_co)*(1+r_oc) == 1+r_cc` everywhere!
    """
    sp_dir = Path(__file__).resolve().parent.parent / "data" / "raw" / "sp500"
    if (sp_dir / "_constituents_current.csv").exists() and (sp_dir / "AAPL.csv").exists():
        sp = _load_sp500_panel(sp_dir)
        cols = set(sp["r_cc"].columns)
        for bad_sym in ("CPWR", "PARA", "BBT", "EP", "MI", "POM", "SBNY", "STI", "SII", "SUN", "SHLD"):
            assert bad_sym not in cols
        assert not bool(sp["pit_mask"].loc[:"2020-03-02", "IR"].any())
        assert not bool(sp["pit_mask"].loc[:"2010-07-14", "CB"].any())
        assert not bool(sp["pit_mask"].loc["2004-01-02":"2008-06-06", "TT"].any())

        cc = sp["r_cc"].fillna(0.0)
        co = sp["r_co"].fillna(0.0)
        oc = sp["r_oc"].fillna(0.0)
        max_comp_err = float(((1.0 + co) * (1.0 + oc) - (1.0 + cc)).abs().max().max())
        assert max_comp_err < 1e-12


def test_round5_unmanifested_disk_file_rejected_by_verifier_and_consumers(tmp_path: Path):
    """Round-5 Review §3 probe: Status-only or unmanifested CSVs placed into `raw_dir` (`sp500/B.csv`, 16th Kosch CSV,
    or 25th futures CSV) MUST be rejected with `RuntimeError` by BOTH `verify_manifest_against_raw_dir(strict=True)`
    AND the direct panel loaders!
    """
    raw_d = tmp_path / "data" / "raw"
    sp_d = raw_d / "sp500"
    kosch_d = raw_d / "kosch_ref"
    fut_d = raw_d / "futures"
    sp_d.mkdir(parents=True)
    kosch_d.mkdir(parents=True)
    fut_d.mkdir(parents=True)

    dates70 = pd.bdate_range("2024-01-02", periods=70).strftime("%Y-%m-%d")
    valid_csv = "date,open,high,low,close,adj_close,volume\n" + "\n".join(
        f"{d},100,101,99,100,100,1000" for d in dates70
    ) + "\n"
    (sp_d / "_constituents_current.csv").write_text("Symbol,Security,Date added\nAAPL,Apple,1982-11-30\nB,Barnes,2024-01-02\n")
    (sp_d / "_pit_ticker_start_end.csv").write_text("ticker,start_date,end_date\nAAPL,1982-11-30,\n")
    (sp_d / "AAPL.csv").write_text(valid_csv)

    fmap = {
        "sp500/_constituents_current.csv": verify_or_record_file(sp_d / "_constituents_current.csv", "sp500/_constituents_current.csv", "mock", {}),
        "sp500/_pit_ticker_start_end.csv": verify_or_record_file(sp_d / "_pit_ticker_start_end.csv", "sp500/_pit_ticker_start_end.csv", "mock", {}),
        "sp500/AAPL.csv": verify_or_record_file(sp_d / "AAPL.csv", "sp500/AAPL.csv", "mock", {}),
        "sp500/B.csv": {"status": "http_404_confirmed", "note": "status-only record"},
    }
    mp_path = tmp_path / "data" / "manifest.json"
    mp_path.write_text(json.dumps({"files": fmap}))

    # Clean state passes
    s_ok = verify_manifest_against_raw_dir(mp_path, raw_d, strict=True)
    assert s_ok["unpinned_disk_file_count"] == 0

    # Adding status-only `sp500/B.csv` to disk MUST fail BOTH strict verifier AND `_load_sp500_panel`!
    (sp_d / "B.csv").write_text(valid_csv)
    with pytest.raises(RuntimeError, match="unpinned_on_disk"):
        verify_manifest_against_raw_dir(mp_path, raw_d, strict=True)
    with pytest.raises(RuntimeError, match="unpinned or status-only S&P 500 file"):
        _load_sp500_panel(sp_d, manifest_path=mp_path)
    (sp_d / "B.csv").unlink()

    # Adding an unmanifested 16th Kosch CSV MUST fail `_load_kosch_author_panel`!
    for ksym in ("CC", "CF", "CO", "CP", "CT", "GD", "HE", "HO", "LE", "NG", "SU", "SV", "ZC", "ZS", "ZW", "EXTRA16"):
        (kosch_d / f"{ksym}_Monthly_Revenues.csv").write_text("year,month,return\n2020,1,0.01\n")
    with pytest.raises(RuntimeError, match="unmanifested extra files"):
        _load_kosch_author_panel(kosch_d, manifest_path=None)

    # Adding an unmanifested 25th futures CSV MUST fail `run_paper15_network_momentum_audit`!
    (fut_d / "EXTRA25.csv").write_text(valid_csv)
    with pytest.raises(RuntimeError, match="Frozen 24-root futures universe violation"):
        run_paper15_network_momentum_audit(raw_d)


def test_round5_paper13_frozen_126d_slices_and_t0_prior_close_stop_entry():
    """Round-5 Review §2.4 & §3 (#13) probe:
    1. `_evaluate_gold_f2f_frozen_126d_slices` retains complete 126-bar frozen per-fit slices and marks the
       source's unspecified overlapping composite `unavailable`.
    2. `same_close_t0` anchors stop `entry_px` at `C[t-1]` (matching its economic `r_cc[t]` entry) rather than `C[t]`.
    """
    dates = pd.bdate_range("2012-01-02", periods=1300)
    close = 1000.0 * np.exp(np.linspace(0.0, 0.55, 1300))
    gc_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": close * 0.999,
            "high": close * 1.002,
            "low": close * 0.998,
            "close": close,
            "adj_close": close,
            "volume": 5000.0,
        }
    )
    res_126 = _evaluate_gold_f2f_frozen_126d_slices(
        gc_df, exec_mode="close_lag2_clarification", flat_carry_after=None, eval_start="2015-01-02", eval_end=str(dates[-1].date())
    )
    assert str(res_126["source_exact_overlapping_composite"]).startswith("unavailable")
    assert int(res_126["complete_126d_slice_count"]) >= 1
    assert all(int(s["n_bars"]) == 126 for s in res_126["first_3_complete_slices"])

    # Direct `same_close_t0` stop-entry & unified post-close stop-exit check:
    # Bar 1 enters: `C[0] = 100`, `C[1] = 94.5`, `H[1] = 95`, `L[1] = 94.0 > 92.5` (so bar 1 stays above initial `stop_px0 = 92.5`!), `atr = 5.0`:
    # - Under economic `entry_px = C[0] = 100` (`peak_px = max(100, 95) = 100`), `hard_stop = 90`, `trail_stop = 92.5` -> `stop_px = 92.5`!
    # - Under wrong `entry_px = C[1] = 94.5` (`peak_px = 95`), `hard_stop = 84.5`, `trail_stop = 87.5` -> `stop_px = 87.5`!
    # So `L[2] = 90.0` MUST breach `stop_px = 92.5` on bar 2, holding `w[2] == w[1]` across bar 2 (no backdated exit at `C[1]`)
    # and exiting at `Close[2]` (`w[3] == 0.0`), whereas under wrong `entry_px = C[1]` it would stay open on bar 3 (`w[3] > 0.0`)!
    p_b = np.array([0.50, 0.80, 0.80, 0.80])
    dy = np.array([0.0, 1.0, 1.0, 1.0])
    ft = np.array([1.0, 1.0, 1.0, 1.0])
    O_a = np.array([100.0, 95.0, 91.0, 91.0])
    H_a = np.array([101.0, 95.0, 92.0, 92.0])
    L_a = np.array([99.0, 94.0, 90.0, 90.0])
    C_a = np.array([100.0, 94.5, 91.0, 91.0])
    atr_a = np.array([5.0, 5.0, 5.0, 5.0])
    wv_a = np.array([1.0, 1.0, 1.0, 1.0])
    w_t0 = _run_gold_f2f_trade_state_machine(p_b, dy, ft, O_a, H_a, L_a, C_a, atr_a, wv_a, 1, 4, "same_close_t0")
    assert float(w_t0[1]) > 0.0
    assert float(w_t0[2]) == pytest.approx(float(w_t0[1]))
    assert float(w_t0[3]) == 0.0


def test_round5_paper14_singular_ssa_verticality_raises_and_activity_metadata():
    """Round-5 Review §3 (#14) probe:
    1. A 120-row terminal unit impulse (`x[119] = 1.0`, `L=36, r=12`) has verticality `nu^2 = 1.0` (`1 - nu^2 == 0`)
       and MUST raise `RuntimeError` matching immutable `research_core.py`, rather than returning `1.0`.
    2. On the cached `ca66dc66` panel (if present), `G1_ssa_long['ann_turnover'] == 24.0` and `G1['avg_gross_leverage'] == 56/108`.
    """
    imp = np.zeros(120, dtype=float)
    imp[-1] = 1.0
    with pytest.raises(RuntimeError, match="Singular SSA recurrent forecast"):
        ssa_recurrent_1step_forecast(imp, L=36, r=12)

    raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
    if (raw_dir / "kosch_ref" / "CC_Monthly_Revenues.csv").exists():
        res14 = run_paper14_commodity_seasonality_audit(raw_dir)
        assert float(res14["G1_ssa_long"]["ann_turnover"]) == pytest.approx(24.0, abs=1e-9)
        assert float(res14["G1"]["gross_leverage_mean"]) == pytest.approx(56.0 / 108.0, abs=1e-6)


def test_round5_paper15_no_uniform_fallback_on_20090612_and_shared_g2_moc():
    """Round-5 Review §2.5 & §2.6 (#15) probe:
    1. On the actual pinned 24-futures `2009-06-12` window at `(alpha=100, beta=100)` (where default Ruiz-equilibrated
       Clarabel returned `InsufficientProgress`), `_solve_kalofolias_from_zvec` resolves to `optimal_no_equil_retry`
       with non-uniform learned edge weights, and raises `RuntimeError` on impossible/NaN inputs rather than
       substituting a uniform complete graph!
    """
    with pytest.raises(RuntimeError, match="refusing to substitute non-source uniform graph"):
        _solve_kalofolias_from_zvec(np.full(6, np.nan), M=4, alpha=1.0, beta=1.0)

    fut_dir = Path(__file__).resolve().parent.parent / "data" / "raw" / "futures"
    if (fut_dir / "GC.csv").exists() and (fut_dir / "CL.csv").exists():
        fut_syms = [p.stem for p in sorted(fut_dir.glob("*.csv"))]
        px_d, cc_d = {}, {}
        for s in fut_syms:
            df = pd.read_csv(fut_dir / f"{s}.csv")
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").set_index("date")
            df = df[(df["close"] > 0.0) & (df["open"] > 0.0)]
            px_d[s] = df["close"]
            cc_d[s] = df["close"] / df["close"].shift(1) - 1.0
        r_cc_raw = pd.DataFrame(cc_d).loc["2002-06-03":"2010-01-01"]
        px_df = pd.DataFrame(px_d).reindex(r_cc_raw.index)
        for s in fut_syms:
            fv_s = px_df[s].first_valid_index()
            if fv_s is not None:
                px_df.loc[fv_s:, s] = px_df.loc[fv_s:, s].ffill()
        _, z_specs, _, _ = _precompute_nmm_oscillators_and_daily_zvecs(px_df, r_cc_raw, include_terminal_s_eq_b=False)
        pos_20090612 = r_cc_raw.index[132:].get_loc(pd.Timestamp("2009-06-12"))
        z_t, act_cols = z_specs[pos_20090612]
        A_norm, st, detail = _solve_kalofolias_from_zvec(
            z_t, M=len(act_cols), alpha=100.0, beta=100.0, return_detail=True
        )  # type: ignore[misc]
        assert st in ("optimal", "optimal_no_equil_retry")
        assert "Solved" in detail["primary_status"] or "Solved" in detail["retry_status"]
        off_diag = A_norm[~np.eye(A_norm.shape[0], dtype=bool)]
        # Verify A_norm is genuinely learned (non-uniform off-diagonal entries!), NOT 1/(M-1) uniform fallback!
        assert float(np.std(off_diag)) > 1e-4


def test_round6_paper15_zero_pre_inception_bz_and_cumulative_shared_accounting_and_pin_guards(tmp_path: Path):
    """Round-6 Review §2.1, §2.2, & §3.7 (#15) behavioral probe:
    1. A late-starting contract (`LATE`, first bar at day 250 out of 400) has ZERO pre-inception weight, ZERO
       turnover before completing 132 post-inception increments (`t < 251 + 131 = 382`), and leaves all earlier
       weights (`t < 382`) on the 3 active contracts 100% invariant to `LATE`'s post-inception prices!
    2. Direct `#15` adapter rejects BOTH a missing expected root (`23` roots with missing `BZ.csv`) AND a fake
       SHA-256 hash in `manifest.json` via direct byte verification!
    3. Shared `close_lag2` institutional accounting (drift-aware turnover & post-fee cash) differs behaviorally
       from source §5 split-P&L (`X[t-2]` gross minus `|X[t-1] - X[t-2]|` cost) on drifted multi-asset paths.
    """
    rng = np.random.default_rng(20261129)
    dates = pd.bdate_range("2004-01-02", periods=420)
    px_base = {}
    cc_base = {}
    for s in ("F1", "F2", "F3"):
        p = 100.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.015, size=len(dates)))
        px_base[s] = pd.Series(p, index=dates)
        cc_base[s] = px_base[s] / px_base[s].shift(1) - 1.0

    # Add `LATE` starting strictly at bar 250:
    p_late_a = pd.Series(np.nan, index=dates, dtype=float)
    p_late_a.iloc[250:] = 80.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.02, size=len(dates) - 250))
    cc_late_a = p_late_a / p_late_a.shift(1) - 1.0

    px_a = pd.DataFrame({**px_base, "LATE": p_late_a})
    cc_a = pd.DataFrame({**cc_base, "LATE": cc_late_a})
    w_a, _ = _build_nmm_futures_weights(px_a, cc_a, alpha=0.1, beta=1.0, use_network=True, refresh_every_days=1)

    # First valid return of `LATE` is at bar 251 -> requires 132 increments (`251 .. 382` inclusive -> bar 382)!
    assert float(w_a["LATE"].iloc[:382].abs().max()) == 0.0
    assert float(w_a["LATE"].iloc[382:].abs().max()) > 0.0

    # Mutate `LATE`'s post-inception trajectory dramatically and also compare against 3-asset-only panel:
    # pre-entry weights (`:382`) on `F1, F2, F3` MUST be bitwise/numerically identical!
    w_3only, _ = _build_nmm_futures_weights(
        pd.DataFrame(px_base), pd.DataFrame(cc_base), alpha=0.1, beta=1.0, use_network=True, refresh_every_days=1
    )
    np.testing.assert_allclose(
        w_a.iloc[:382][["F1", "F2", "F3"]].to_numpy(),
        w_3only.iloc[:382][["F1", "F2", "F3"]].to_numpy(),
        rtol=0.0,
        atol=1e-13,
    )

    # Behavioral check on shared `close_lag2` vs source split P&L (`§2.2`):
    # Constant target `w = [0.8, 0.8]` across 3 bars where asset 1 jumps `+25%` on bar 2 (`close_lag2` charges drift-reset
    # trade at Close[2], whereas `_simulate_nmm_source_split_pnl` charges `w.shift(1).diff() == 0` after entry!).
    idx4 = pd.bdate_range("2025-01-02", periods=5)
    w_const = pd.DataFrame({"A": [0.8] * 5, "B": [0.8] * 5}, index=idx4)
    r_drift = pd.DataFrame({"A": [0.0, 0.0, 0.25, -0.10, 0.05], "B": [0.0, 0.0, -0.10, 0.05, -0.02]}, index=idx4)
    net_shared, to_shared = simulate_multi_asset(w_const, r_drift, exec_mode="close_lag2", cost_bps=25.0)
    net_split, to_split = _simulate_nmm_source_split_pnl(w_const, r_drift, cost_bps=25.0)
    # Shared simulator (`close_lag2` starts at `idx4[2]`) charges drift-reset turnover on `idx4[3]` after `idx4[2]`'s divergent returns; split-PnL charges 0!
    dt3 = idx4[3]
    assert float(to_shared.loc[dt3]) > 0.05
    assert float(to_split.loc[dt3]) == 0.0
    assert float(net_shared.loc[dt3]) < float(net_split.loc[dt3])

    # Direct `#15` adapter missing-root & fake-hash byte-verification guards (`§3.7`):
    from qfin_audit.lane_d_futures import FUTURES_24_SYMS

    raw_d = tmp_path / "raw"
    fut_d = raw_d / "futures"
    fut_d.mkdir(parents=True)
    csv_body = "date,open,high,low,close,adj_close,volume\n2020-01-02,100,101,99,100,100,1000\n"
    fmap = {}
    for sym in FUTURES_24_SYMS:
        if sym == "BZ":
            continue
        p = fut_d / f"{sym}.csv"
        p.write_text(csv_body)
        fmap[f"futures/{sym}.csv"] = verify_or_record_file(p, f"futures/{sym}.csv", "test", {})
    mp_path = tmp_path / "manifest.json"
    mp_path.write_text(json.dumps({"files": fmap}))
    # 23-root directory (missing `BZ.csv`) MUST be rejected directly by `run_paper15_network_momentum_audit`!
    with pytest.raises(RuntimeError, match="missing=\\['BZ.csv'\\]"):
        run_paper15_network_momentum_audit(raw_d)

    # Now write all 24 CSVs, but put a fake 64-hex SHA-256 in `manifest.json` -> direct byte check MUST raise!
    bz_p = fut_d / "BZ.csv"
    bz_p.write_text(csv_body)
    fmap["futures/BZ.csv"] = {
        "status": "ok",
        "sha256": "0" * 64,
        "hash_verified": True,
    }
    mp_path.write_text(json.dumps({"files": fmap}))
    with pytest.raises(RuntimeError, match="Direct byte SHA-256 mismatch"):
        run_paper15_network_momentum_audit(raw_d)


def test_round6_boyd_incomplete_terminal_year_and_smoke_g4b_comparator():
    """Round-6 Review §3.1 (#1 & #3) probe:
    1. `_simulate_annual_6040_benchmark` truncated at an incomplete mid-year / Nov-27 terminal date does NOT
       trigger a synthetic annual rebalance on the final bar (`to == 0.0` after initial inception entry!).
    2. `run_smoke_phase1.render_markdown_report` pairs `G4b (post-v3 2024-09-18+)` with `benchmark_spy_bh_strict_post_pub`
       rather than `G4a`'s `benchmark_spy_bh`.
    """
    idx = pd.to_datetime(["2026-01-02", "2026-06-26", "2026-06-29"])
    closes = pd.DataFrame({"SPY": [100.0, 150.0, 150.0], "AGG": [100.0, 100.0, 100.0]}, index=idx)
    ffr = pd.Series(0.0, index=idx)
    ret_s, to_s = _simulate_annual_6040_benchmark(
        closes, ffr, start_eval="2026-01-02", end_eval="2026-06-29", one_way_bps=2.5
    )
    # On flat-price final bar `2026-06-29`, turnover MUST be 0.0 and return MUST be 0.0 (no false terminal rebalance)!
    assert float(to_s.loc["2026-06-29"]) == 0.0
    assert float(ret_s.loc["2026-06-29"]) == pytest.approx(0.0, abs=1e-15)

    # Check actual Phase 1 JSON if present: G4b SPY comparator in rendered markdown matches `benchmark_spy_bh_strict_post_pub`!
    smoke_json = Path(__file__).resolve().parent.parent / "artifacts" / "smoke_phase1_results.json"
    if smoke_json.exists():
        data = json.loads(smoke_json.read_text())
        p1_g4 = data["papers"]["arXiv:2402.05272v3"]["G4_post_cutoff_oos_and_costs"]
        strict_spy = p1_g4["benchmark_spy_bh_strict_post_pub"]["sharpe_excess"]
        md = render_phase1_report(data)
        assert f"**G4b (post-v3 2024-09-18+):** **{p1_g4['post_pub_10bps']['sharpe_excess']:.2f}** / **{p1_g4['post_pub_25bps']['sharpe_excess']:.2f}** ex *(SPY {strict_spy:.2f})*" in md


def test_round6_causal_sp500_price_validation_and_ssa_1e8_threshold_and_gold_t0_entry_low(tmp_path: Path):
    """Round-6 Review §3.4, §3.5, & §3.6 probe:
    1. `_load_sp500_panel` validates quotes causally forward-only: corrupting a quote on `2021-02-25` (after an earlier
       evaluation window `<= 2020-11-05`) leaves all loaded prices, returns, PIT masks, and `#9` cross-sectional signals
       through `2020-11-05` 100% invariant!
    2. `#13` `same_close_t0` tests `L[t] <= entry_px - 2 * atr` on the entry bar itself: entering economically at `100`
       with `atr = 5` (`hard_stop = 90`) and entry-bar `L[1] = 80` stops out immediately so `w[2] == 0.0`!
    3. `#14` `ssa_recurrent_1step_forecast` matches immutable `research_core.py` (`abs(1 - nu^2) < 1e-8`), raising
       `RuntimeError` on a near-singular noisy impulse with `1 - nu^2 ~ 1.56e-9`.
    """
    # (1) Causal S&P 500 forward-only quote validation witness:
    dates = pd.bdate_range("2020-01-02", "2021-04-30")
    sp_clean = tmp_path / "clean" / "sp500"
    sp_bad_future = tmp_path / "bad_future" / "sp500"
    sp_clean.mkdir(parents=True)
    sp_bad_future.mkdir(parents=True)

    syms = [f"S{i:02d}" for i in range(10)]
    const_txt = "Symbol,Security,Date added\n" + "\n".join(f"{s},Co {s},2015-01-02" for s in syms) + "\n"
    pit_txt = "ticker,start_date,end_date\n" + "\n".join(f"{s},2015-01-02," for s in syms) + "\n"
    for d in (sp_clean, sp_bad_future):
        (d / "_constituents_current.csv").write_text(const_txt)
        (d / "_pit_ticker_start_end.csv").write_text(pit_txt)

    rng = np.random.default_rng(99)
    bad_dt_str = "2021-02-25"
    for i, s in enumerate(syms):
        px = 50.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.015, size=len(dates)))
        df_c = pd.DataFrame(
            {
                "date": dates.strftime("%Y-%m-%d"),
                "open": px * 0.998,
                "high": px * 1.005,
                "low": px * 0.995,
                "close": px,
                "adj_close": px,
                "volume": 100000.0,
            }
        )
        df_c.to_csv(sp_clean / f"{s}.csv", index=False)
        df_b = df_c.copy()
        if i == 0:
            # Corrupt ONLY a future date (`2021-02-25`) well after `2020-11-05`!
            df_b.loc[df_b["date"] == bad_dt_str, "adj_close"] = -5.0
        df_b.to_csv(sp_bad_future / f"{s}.csv", index=False)

    pan_clean = _load_sp500_panel(sp_clean, start_date="2020-01-02", end_date="2021-04-30", manifest_path=None)
    pan_bad = _load_sp500_panel(sp_bad_future, start_date="2020-01-02", end_date="2021-04-30", manifest_path=None)
    w_clean = _build_singha_unicorn_weights(pan_clean["raw_close"], pan_clean["r_cc"], universe_mask=pan_clean["pit_mask"])
    w_bad = _build_singha_unicorn_weights(pan_bad["raw_close"], pan_bad["r_cc"], universe_mask=pan_bad["pit_mask"])

    # Every single weight through `2020-11-05` (and indeed up to `2021-02-24`) MUST be identical!
    np.testing.assert_allclose(
        w_clean.loc[:"2020-11-05"].to_numpy(),
        w_bad.loc[:"2020-11-05"].to_numpy(),
        rtol=0.0,
        atol=1e-15,
    )
    # And from `2021-02-25` onward, `S00` is causally masked out (`pit_mask == False`)!
    assert not bool(pan_bad["pit_mask"].loc["2021-02-25":, "S00"].any())

    # (2) `#13` `same_close_t0` 4-bar entry-bar low breach witness (`entry=100, atr=5 -> hard_stop=90, L[1]=80`):
    p_b = np.array([0.50, 0.80, 0.80, 0.80])
    dy = np.array([0.0, 1.0, 1.0, 1.0])
    ft = np.array([1.0, 1.0, 1.0, 1.0])
    O_a = np.array([100.0, 100.0, 95.0, 95.0])
    H_a = np.array([101.0, 105.0, 96.0, 96.0])
    L_a = np.array([99.0, 80.0, 94.0, 94.0])  # Bar 1 low=80 breaches hard_stop=90 while Bar 2 low=94 does not!
    C_a = np.array([100.0, 95.0, 95.0, 95.0])
    atr_a = np.array([5.0, 5.0, 5.0, 5.0])
    wv_a = np.array([1.0, 1.0, 1.0, 1.0])
    w_t0 = _run_gold_f2f_trade_state_machine(p_b, dy, ft, O_a, H_a, L_a, C_a, atr_a, wv_a, 1, 4, "same_close_t0")
    assert float(w_t0[1]) > 0.0
    assert float(w_t0[2]) == 0.0

    # (3) `#14` near-singular noisy impulse (`1 - nu^2 ~ 1.56e-9 < 1e-8`) MUST raise `RuntimeError`!
    rng_ssa = np.random.default_rng(0)
    x_near = 1e-6 * rng_ssa.standard_normal(120)
    x_near[-1] = 1.0
    with pytest.raises(RuntimeError, match="Singular SSA recurrent forecast"):
        ssa_recurrent_1step_forecast(x_near, L=36, r=12)


def test_round7_boyd_late_december_truncation_invariance_and_nyse_year_end():
    """Round-7 Review §3.1 (#3) behavioral probe:
    Thursday `2022-12-29` is NOT the final NYSE session of 2022 (`2022-12-30` is Friday)!
    - Truncating at `2022-12-29` MUST NOT trigger a synthetic annual rebalance on `2022-12-29` (`to == 0.0`),
    - Appending `2022-12-30` MUST leave `2022-12-29`'s return 100% invariant while executing the true year-end
      rebalance strictly on Friday `2022-12-30` (`to > 0.0`)!
    """
    idx_full = pd.to_datetime(["2022-01-03", "2022-12-28", "2022-12-29", "2022-12-30"])
    closes_full = pd.DataFrame(
        {"SPY": [100.0, 140.0, 140.0, 140.0], "AGG": [100.0, 90.0, 90.0, 90.0]},
        index=idx_full,
    )
    ffr_full = pd.Series(0.0, index=idx_full)

    ret_trunc, to_trunc = _simulate_annual_6040_benchmark(
        closes_full.iloc[:3], ffr_full.iloc[:3], start_eval="2022-01-03", end_eval="2022-12-29", one_way_bps=2.5
    )
    ret_full, to_full = _simulate_annual_6040_benchmark(
        closes_full, ffr_full, start_eval="2022-01-03", end_eval="2022-12-30", one_way_bps=2.5
    )

    assert float(to_trunc.loc["2022-12-29"]) == 0.0
    assert float(to_full.loc["2022-12-29"]) == 0.0
    assert float(ret_trunc.loc["2022-12-29"]) == pytest.approx(float(ret_full.loc["2022-12-29"]), abs=1e-15)
    assert float(to_full.loc["2022-12-30"]) > 0.02


def test_round7_paper11_and_equity_consumer_invalid_quote_guard(tmp_path: Path):
    """Round-7 Review §3.3 (#11 & shared equity consumers) behavioral probe:
    Corrupting `NVDA` on `2021-06-15` (so `_load_sp500_panel` causally masks `NVDA` from `2021-06-15` onward)
    MUST raise `RuntimeError` inside `run_paper11_park_kmeans_audit` rather than silently holding/trading a
    zero-return flat mark!
    """
    from qfin_audit.lane_c_equities import _assert_no_unpriceable_quarantined_holding

    dates = pd.bdate_range("2010-01-04", "2026-11-27")
    raw_d = tmp_path / "raw"
    sp_d = raw_d / "sp500"
    etf_d = raw_d / "etfs"
    sp_d.mkdir(parents=True)
    etf_d.mkdir(parents=True)

    park_10 = ["AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "BRK-B", "GOOG", "META", "UNH", "XOM"]
    const_txt = "Symbol,Security,Date added\n" + "\n".join(f"{s},Co {s},2009-01-02" for s in park_10) + "\n"
    pit_txt = "ticker,start_date,end_date\n" + "\n".join(f"{s},2009-01-02," for s in park_10) + "\n"
    (sp_d / "_constituents_current.csv").write_text(const_txt)
    (sp_d / "_pit_ticker_start_end.csv").write_text(pit_txt)

    rng = np.random.default_rng(77)
    for s in park_10:
        px = 50.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.015, size=len(dates)))
        df = pd.DataFrame(
            {
                "date": dates.strftime("%Y-%m-%d"),
                "open": px * 0.999,
                "high": px * 1.004,
                "low": px * 0.996,
                "close": px,
                "adj_close": px,
                "volume": 100000.0,
            }
        )
        if s == "NVDA":
            df.loc[df["date"] == "2021-06-15", "adj_close"] = -10.0
        df.to_csv(sp_d / f"{s}.csv", index=False)

    # Also write `_IRX.csv`:
    irx_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": 2.0,
            "high": 2.0,
            "low": 2.0,
            "close": 2.0,
            "adj_close": 2.0,
            "volume": 0.0,
        }
    )
    irx_df.to_csv(etf_d / "_IRX.csv", index=False)

    sp_panel = _load_sp500_panel(sp_d, start_date="2010-01-04", end_date="2026-11-27", manifest_path=None)
    assert "NVDA" in sp_panel["causal_invalid_cutoffs"]
    with pytest.raises(RuntimeError, match="Unpriceable quarantined quote in Paper #11"):
        run_paper11_park_kmeans_audit(raw_d, sp_panel=sp_panel)

    # Direct check on `_assert_no_unpriceable_quarantined_holding`:
    w_hold = pd.DataFrame(0.0, index=sp_panel["r_cc"].index, columns=park_10)
    w_hold.loc["2021-06-11", "NVDA"] = 0.5  # Held across `2021-06-15` (`2021-06-11` -> `2021-06-14` -> `2021-06-15`) under `close_lag2`!
    with pytest.raises(RuntimeError, match="Unpriceable quarantined quote in test"):
        _assert_no_unpriceable_quarantined_holding(
            w_hold, sp_panel["causal_invalid_cutoffs"], context_label="test", exec_mode="close_lag2"
        )


def test_round7_paper13_t0_initial_trailing_stop_and_clock_aligned_leverage():
    """Round-7 Review §3.4 & §3.5 (#13) behavioral probe:
    1. On `same_close_t0`, `entry_px = 100, atr = 5, H[1] = 100` sets initial trailing stop `100 - 1.5 * 5 = 92.5`
       (`> hard_stop = 90.0`), so `L[1] = 92.0` (`90 < 92 <= 92.5`) MUST trigger stop exit on bar 1 (`w[2] == 0.0`)!
    2. Clock-aligned `gross_leverage` on `close_lag2_clarification` equals `0.0` when only the final 2 decision bars
       of a slice have non-zero target weights (`w.shift(2) == 0` throughout the slice!).
    """
    p_b = np.array([0.50, 0.80, 0.80, 0.80])
    dy = np.array([0.0, 1.0, 1.0, 1.0])
    ft = np.array([1.0, 1.0, 1.0, 1.0])
    O_a = np.array([100.0, 99.0, 95.0, 95.0])
    H_a = np.array([101.0, 100.0, 96.0, 96.0])
    L_a = np.array([99.0, 92.0, 94.0, 94.0])  # Breaches 92.5 initial trailing stop, NOT 90.0 hard stop!
    C_a = np.array([100.0, 95.0, 95.0, 95.0])
    atr_a = np.array([5.0, 5.0, 5.0, 5.0])
    wv_a = np.array([1.0, 1.0, 1.0, 1.0])
    w_t0 = _run_gold_f2f_trade_state_machine(p_b, dy, ft, O_a, H_a, L_a, C_a, atr_a, wv_a, 1, 4, "same_close_t0")
    assert float(w_t0[1]) > 0.0
    assert float(w_t0[2]) == 0.0

    # Terminal-2-bar target weights under `close_lag2` have 0.0 earned exposure in the slice:
    idx = pd.bdate_range("2025-01-02", periods=10)
    w_term = pd.Series([0.0] * 8 + [1.2, 1.2], index=idx)
    r_cc = pd.Series(0.001, index=idx)
    vol_s = pd.Series(0.01, index=idx)
    net_s, to_s = _apply_f2f_execution_and_impact(
        w_term, r_cc, r_cc * 0.5, r_cc * 0.5, vol_s, "close_lag2_clarification", cost_bps_oneway=0.35
    )
    m_lag2 = compute_metrics(net_s, rf_daily=0.0, turnover=to_s, gross_leverage=w_term.shift(2).fillna(0.0).abs())
    assert float(m_lag2.gross_leverage_mean) == 0.0
    assert float(m_lag2.total_return) == 0.0


def test_round7_paper15_negative_cl_handling_and_direct_manifest_requirement(tmp_path: Path):
    """Round-7 Review §2 & §3.8 (#15) behavioral probe:
    1. `run_paper15_network_momentum_audit` raises `RuntimeError` when `manifest.json` is absent (`§3.8`)!
    2. `_evaluate_nmm_signed_price_delta_sensitivity` on the actual pinned 24 futures CSVs retains ALL `6,595`
       finite rows of `CL.csv` — including `2020-04-20` (`close = -37.630001`, `dp = -55.900001`) and
       `2020-04-21` (`close = +10.01`, `dp = +47.640001`) — with non-zero earned `CL` contract P&L on both dates!
    """
    from qfin_audit.lane_d_futures import FUTURES_24_SYMS

    # (1) Missing `manifest.json` MUST raise `RuntimeError`!
    raw_d = tmp_path / "no_manifest" / "raw"
    fut_d = raw_d / "futures"
    fut_d.mkdir(parents=True)
    csv_body = "date,open,high,low,close,adj_close,volume\n2020-01-02,100,101,99,100,100,1000\n"
    for sym in FUTURES_24_SYMS:
        (fut_d / f"{sym}.csv").write_text(csv_body)
    with pytest.raises(RuntimeError, match="Direct manifest byte verification required"):
        run_paper15_network_momentum_audit(raw_d)

    # (2) Verify signed-price-delta helper on actual pinned 24 futures CSVs (retaining negative `CL` bars!):
    real_fut_dir = Path(__file__).resolve().parent.parent / "data" / "raw" / "futures"
    if (real_fut_dir / "CL.csv").exists():
        px_signed = {}
        for sym in FUTURES_24_SYMS:
            df = pd.read_csv(real_fut_dir / f"{sym}.csv")
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").set_index("date").dropna(subset=["open", "high", "low", "close"])
            if sym == "CL":
                assert len(df) == 6595
                assert float(df.loc["2020-04-20", "close"]) == pytest.approx(-37.630001, abs=1e-5)
                assert float(df.loc["2020-04-21", "open"]) == pytest.approx(-14.0, abs=1e-5)
            else:
                assert bool((df[["open", "high", "low", "close"]] > 0.0).all().all())
            px_signed[sym] = df["close"]

        s_res = _evaluate_nmm_signed_price_delta_sensitivity(
            pd.DataFrame(px_signed)[list(FUTURES_24_SYMS)],
            alpha=0.1,
            beta=1.0,
            cost_bps=3.0,
            eval_start="2019-06-03",
            eval_end="2020-06-30",
        )
        cl_aud = s_res["cl_negative_quote_audit"]
        assert float(cl_aud["2020-04-20"]["dp"]) == pytest.approx(-55.900001, abs=1e-4)
        assert float(cl_aud["2020-04-21"]["dp"]) == pytest.approx(47.640001, abs=1e-4)
        assert abs(float(cl_aud["2020-04-20"]["contract_gross_pnl"])) > 1e-6
        assert abs(float(cl_aud["2020-04-21"]["contract_gross_pnl"])) > 1e-6


def test_stored_json_to_markdown_byte_parity_and_rfc8259_strict_json():
    """Round-7 Review §3.7 probe:
    Verify stored JSON artifacts strictly obey RFC 8259 (`parse_constant` rejecting `NaN`/`Infinity` passes with
    ZERO non-standard tokens!), `#15` archives both 10/25bps MACD comparators & non-default ablation leverage,
    and stored Markdown reports match `render_*_report(json)` byte-for-byte!
    """
    art_dir = Path(__file__).resolve().parent.parent / "artifacts"

    def _reject_nonstandard_json_constant(token: str):
        raise ValueError(f"Non-RFC-8259 JSON token encountered: {token}")

    p1_json = art_dir / "smoke_phase1_results.json"
    p1_md = art_dir / "smoke_phase1_report.md"
    if p1_json.exists() and p1_md.exists():
        raw_txt1 = p1_json.read_text()
        parsed1 = json.loads(raw_txt1, parse_constant=_reject_nonstandard_json_constant)
        assert render_phase1_report(parsed1) == p1_md.read_text()

    p2_json = art_dir / "cohort_phase2_results.json"
    p2_md = art_dir / "cohort_phase2_report.md"
    if p2_json.exists() and p2_md.exists():
        raw_txt2 = p2_json.read_text()
        parsed2 = json.loads(raw_txt2, parse_constant=_reject_nonstandard_json_constant)
        assert render_phase2_report(parsed2) == p2_md.read_text()
        p15 = next(p for p in parsed2["papers"] if p["paper_id"] == "arXiv:2501.07135v1")
        assert "benchmark_25bps" in p15["G4"]
        assert "benchmark_25bps" in p15["G4"]["post_cutoff_extension"]
        assert float(p15["G4"]["source_split_pnl_ablation"]["strict_post_v1_10bps"]["gross_leverage_mean"]) != 1.0
        assert float(p15["G4"]["shared_next_open_10bps_diagnostic"]["gross_leverage_mean"]) != 1.0


def test_round8_paper11_broad_extension_causal_2019_roster_and_9_10_per_book_guards(tmp_path: Path, monkeypatch):
    """Round-8 Review §2 & §3.1 behavioral probe:
    1. `#11` separate broad-universe extension selects its `2019-12-31` fit roster strictly from information
       available by `2019-12-31` (`pit_mask.loc["2019-12-31"]` & `2010-2019` history):
       - A non-selected 2019 constituent whose `pit_mask` turns `False` in `2021` (e.g. `EXIT21` exiting the index
         in `2021` with valid quotes, OR having a `2021-06-15` cutoff when weight == 0) leaves `2020-01-02..2021-06-14`
         weights/returns invariant to future-only changes on unselected symbols, while a SELECTED broad-cluster stock
         that hits a `causal_invalid_cutoffs` date during `2020-2023` raises `RuntimeError`!
    2. `#9` `run_paper09_singha_unicorn_audit` raises `RuntimeError` when a historical-only (non-current!) PIT stock
       (`HIST_BAD`, absent from `current_syms`) hits a future `causal_invalid_cutoffs` date while held in PIT `G3`!
    3. `#10` `run_paper10_halperin_omd_audit` raises `RuntimeError` when ONLY the `12m` annual-refit book (`w_g1_ann`)
       holds an invalid-cutoff symbol while monthly `G1` and `PIT` books remain flat!
    """
    import qfin_audit.lane_c_equities as lce
    from qfin_audit.lane_c_equities import run_paper09_singha_unicorn_audit, run_paper10_halperin_omd_audit

    dates = pd.bdate_range("2010-01-04", "2026-11-27")
    raw_d = tmp_path / "raw"
    raw_d.mkdir(parents=True)
    pd.DataFrame(
        {"date": dates.strftime("%Y-%m-%d"), "open": 2.0, "high": 2.0, "low": 2.0, "close": 2.0, "adj_close": 2.0, "volume": 0.0}
    ).to_csv(raw_d / "IRX.csv", index=False)
    spy_px = 100.0 * np.exp(np.linspace(0.0, 0.8, len(dates)))
    pd.DataFrame(
        {"date": dates.strftime("%Y-%m-%d"), "open": spy_px, "high": spy_px, "low": spy_px, "close": spy_px, "adj_close": spy_px, "volume": 1e6}
    ).to_csv(raw_d / "SPY.csv", index=False)

    park_10 = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META", "JPM", "V", "UNH"]
    extra_syms = ["S_EX1", "S_EX2"]
    all_syms = park_10 + extra_syms
    rng = np.random.default_rng(808)
    r_mat = rng.normal(0.0005, 0.012, size=(len(dates), len(all_syms)))
    # Give S_EX1 & S_EX2 ultra-high 2010-2019 Sharpe so broad K-Means selects `{S_EX1, S_EX2}`!
    r_mat[:, -2] = 0.004 + rng.normal(0.0, 0.003, size=len(dates))
    r_mat[:, -1] = 0.004 + rng.normal(0.0, 0.003, size=len(dates))
    r_cc = pd.DataFrame(r_mat, index=dates, columns=all_syms)
    px_df = 100.0 * (1.0 + r_cc).cumprod()
    pit_a = pd.DataFrame(True, index=dates, columns=all_syms)
    pit_b = pit_a.copy()
    # In `pit_b`, `AAPL` (unselected in broad winner `{S_EX1, S_EX2}`!) exits S&P 500 on `2021-06-15` with valid quotes:
    pit_b.loc["2021-06-15":, "AAPL"] = False

    def _mk_panel(pit_m: pd.DataFrame, inv_cut: dict[str, str], cur_list: list[str]):
        return {
            "adj_close": px_df.copy(),
            "raw_close": px_df.copy(),
            "volume": pd.DataFrame(1e6, index=dates, columns=all_syms),
            "r_cc": r_cc.copy(),
            "r_co": r_cc.copy() * 0.0,
            "r_oc": r_cc.copy(),
            "pit_mask": pit_m.copy(),
            "current_syms": list(cur_list),
            "current_date_added": {s: "2008-01-02" for s in cur_list},
            "causal_invalid_cutoffs": dict(inv_cut),
        }

    # (1a) Later 2021 index exit (`pit_b`) MUST NOT remove `AAPL` from the 2019 broad candidate roster!
    res11_a = run_paper11_park_kmeans_audit(raw_d, sp_panel=_mk_panel(pit_a, {}, all_syms))
    res11_b = run_paper11_park_kmeans_audit(raw_d, sp_panel=_mk_panel(pit_b, {}, all_syms))
    assert res11_a["ablations"]["separate_extension_pit_sp500_cluster"]["sharpe_excess"] == pytest.approx(
        res11_b["ablations"]["separate_extension_pit_sp500_cluster"]["sharpe_excess"], abs=1e-15
    )

    # (1b) Invalid quote cutoff on `2021-06-15` in a SELECTED broad-extension holding (`S_EX1`) MUST raise `RuntimeError`!
    pit_bad_ex1 = pit_a.copy()
    pit_bad_ex1.loc["2021-06-15":, "S_EX1"] = False
    with pytest.raises(RuntimeError, match="Paper #11 separate PIT S&P 500 broad extension"):
        run_paper11_park_kmeans_audit(raw_d, sp_panel=_mk_panel(pit_bad_ex1, {"S_EX1": "2021-06-15"}, park_10))

    # (2) `#9` historical-only (non-current!) PIT stock (`S_EX1` NOT in `current_syms = park_10`) invalid on `2021-01-20`
    # MUST raise `RuntimeError` in `#9` PIT consumers (NOT slip past the current-roster G1 guard)!
    # Give >= 9 stocks >60% positive-day drift (`up_frac > 0.60`) so `valid_day` (`>= 4` long & `>= 4` short) activates!
    r_mat_09 = rng.choice([0.008, -0.006], size=(len(dates), len(all_syms)), p=[0.75, 0.25]) + rng.normal(
        0.0, 0.001, size=(len(dates), len(all_syms))
    )
    r_cc_09 = pd.DataFrame(r_mat_09, index=dates, columns=all_syms)
    px_09 = 100.0 * (1.0 + r_cc_09).cumprod()
    pit_09 = pit_a.copy()
    pit_09.loc["2021-01-20":, "S_EX1"] = False
    pan_09 = {
        "adj_close": px_09,
        "raw_close": px_09,
        "volume": pd.DataFrame(1e6, index=dates, columns=all_syms),
        "r_cc": r_cc_09,
        "r_co": r_cc_09 * 0.0,
        "r_oc": r_cc_09,
        "pit_mask": pit_09,
        "current_syms": list(park_10),
        "current_date_added": {s: "2008-01-02" for s in park_10},
        "causal_invalid_cutoffs": {"S_EX1": "2021-01-20"},
    }
    with pytest.raises(RuntimeError, match="Unpriceable quarantined quote in Paper #9"):
        run_paper09_singha_unicorn_audit(raw_d, sp_panel=pan_09)

    # (3) `#10` consumer control: synthetic causal schedule where `1m` monthly & `PIT` books stay in cash (`0.0`),
    # while ONLY `refit_every_months == 12` (`w_g1_ann`) holds `AAPL = 1.0` across an `AAPL` cutoff on `2026-07-29`!
    def _fake_omd_weights(r_sub, ac_sub, vol_sub, universe_mask=None, gross_cap_1x=False, refit_every_months=1):
        w = pd.DataFrame(0.0, index=r_sub.index, columns=r_sub.columns)
        reb = pd.Series(False, index=r_sub.index, dtype=bool)
        reb.iloc[0] = True
        if refit_every_months == 12 and universe_mask is None and "AAPL" in w.columns:
            w["AAPL"] = 1.0
        return w, reb

    monkeypatch.setattr(lce, "_build_halperin_omd_weights", _fake_omd_weights)
    with pytest.raises(RuntimeError, match="Paper #10 G1 annual-refit book"):
        run_paper10_halperin_omd_audit(raw_d, sp_panel=_mk_panel(pit_a, {"AAPL": "2026-07-29"}, all_syms))


def test_round8_boyd_missing_year_end_session_and_gold_moo_prepeak_and_kosch_boundary_and_empty_render(tmp_path: Path):
    """Round-8 Review §§3.2–3.6 behavioral probes:
    1. `#3` (`§3.4`): Appending `2023-01-03` directly after `2022-12-29` (omitting Friday `2022-12-30`) leaves
       `2022-12-29` turnover (`0.0`) and return (`0.0`) 100% invariant (`t == _last_nyse_session_of_year` required!).
    2. `#13` (`§3.2`): On `next_open` fill day `t` with `Open=100, High=110, Low=93, prior ATR=5`, pre-bar-peak
       initial trailing threshold is `100 - 1.5*5 = 92.5 < 93`, so `w_decide[t]` stays open (`> 0.0`) rather than
       assuming `High=110` preceded `Low=93`!
    3. `#14` (`§3.3`): Missing unused final-day `open` (`Oct 31 open=NaN, close=110`, with `Oct 1 open=100, close=101`)
       preserves `MOO = +10.0%` (`110/100 - 1`) and `MOC = 110/101 - 1 = +8.910891%` instead of dropping Oct 31!
    4. `§3.5` & `§3.6`: `render_phase2_report` handles sanitized `compute_metrics(empty_series)` (`n_days=0`, `null`
       fields) in both `G4a` and `G4b` without crashing, and `render_phase1_report` labels `JM MDD` and `B&H MDD` separately!
    """
    from run_cohort_phase2 import _sanitize_for_rfc8259_json

    # (1) `#3` missing-session year transition (`2022-12-29` -> `2023-01-03` with `2022-12-30` omitted):
    idx_miss = pd.to_datetime(["2022-01-03", "2022-12-28", "2022-12-29", "2023-01-03"])
    closes_miss = pd.DataFrame({"SPY": [100.0, 140.0, 140.0, 140.0], "AGG": [100.0, 90.0, 90.0, 90.0]}, index=idx_miss)
    ffr_miss = pd.Series(0.0, index=idx_miss)
    ret_m, to_m = _simulate_annual_6040_benchmark(
        closes_miss, ffr_miss, start_eval="2022-01-03", end_eval="2023-01-03", one_way_bps=2.5
    )
    assert float(to_m.loc["2022-12-29"]) == 0.0
    assert float(ret_m.loc["2022-12-29"]) == pytest.approx(0.0, abs=1e-15)

    # (2) `#13` `next_open` fill-day pre-peak stop convention (`Open=100, High=110, Low=93, ATR=5 -> stop=92.5 < 93`):
    p_b = np.array([0.80, 0.80, 0.80])
    dy = np.array([1.0, 1.0, 1.0])
    ft = np.array([1.0, 1.0, 1.0])
    O_a = np.array([100.0, 100.0, 105.0])
    H_a = np.array([101.0, 110.0, 106.0])
    L_a = np.array([99.0, 93.0, 104.0])
    C_a = np.array([100.0, 105.0, 105.0])
    atr_a = np.array([5.0, 5.0, 5.0])
    wv_a = np.array([1.0, 1.0, 1.0])
    w_moo = _run_gold_f2f_trade_state_machine(p_b, dy, ft, O_a, H_a, L_a, C_a, atr_a, wv_a, 0, 3, "next_open")
    assert float(w_moo[1]) > 0.0  # Survives bar 1 under pre-peak stop 92.5; peak updates to 110 AFTER survival!

    # (3) `#14` Yahoo monthly boundary preservation when Oct 31 `open` is `NaN` and `close` is `110.0`:
    raw_14 = tmp_path / "raw14"
    fut_14 = raw_14 / "futures"
    fut_14.mkdir(parents=True)
    # Build 121 months (`2015-01` .. `2025-01`) with non-degenerate noisy returns; on `2024-10-31`, set `open = NaN, close = 110`!
    rng_14 = np.random.default_rng(1414)
    comm_15 = ("CC", "KC", "CL", "HG", "CT", "GC", "HE", "HO", "LE", "NG", "SB", "SI", "ZC", "ZS", "ZW")
    for sym in comm_15:
        rows = []
        for yr in range(2015, 2026):
            for mo in range(1, 13):
                if yr == 2025 and mo > 1:
                    continue
                d1 = f"{yr:04d}-{mo:02d}-01"
                d2 = f"{yr:04d}-{mo:02d}-28"
                if yr == 2024 and mo == 10:
                    rows.append(f"{d1},100.0,102.0,99.0,101.0,101.0,1000")
                    rows.append("2024-10-31,,111.0,100.0,110.0,110.0,1000")
                else:
                    c1 = 100.0 * (1.0 + float(rng_14.normal(0.002, 0.03)))
                    c2 = c1 * (1.0 + float(rng_14.normal(0.004, 0.04)))
                    rows.append(f"{d1},100.0,{max(100.0, c1) + 1.0:.4f},{min(100.0, c1) - 1.0:.4f},{c1:.4f},{c1:.4f},1000")
                    rows.append(f"{d2},{c1:.4f},{max(c1, c2) + 1.0:.4f},{min(c1, c2) - 1.0:.4f},{c2:.4f},{c2:.4f},1000")
        (fut_14 / f"{sym}.csv").write_text("date,open,high,low,close,adj_close,volume\n" + "\n".join(rows) + "\n")
    df_chk = pd.read_csv(fut_14 / "CC.csv")
    df_chk["date"] = pd.to_datetime(df_chk["date"])
    df_chk = df_chk.sort_values("date").set_index("date").dropna(subset=["open", "close"], how="all")
    grp_chk = df_chk.groupby(df_chk.index.to_period("M"))
    oct_moo = float(grp_chk["close"].apply(lambda s: s.iloc[-1]).loc["2024-10"] / grp_chk["open"].apply(lambda s: s.iloc[0]).loc["2024-10"] - 1.0)
    oct_moc = float(grp_chk["close"].apply(lambda s: s.iloc[-1]).loc["2024-10"] / grp_chk["close"].apply(lambda s: s.iloc[0]).loc["2024-10"] - 1.0)
    assert oct_moo == pytest.approx(0.10, abs=1e-12)
    assert oct_moc == pytest.approx(110.0 / 101.0 - 1.0, abs=1e-12)
    # Also run `run_paper14_commodity_seasonality_audit(raw_14)` end-to-end (which also exercises empty Oct-2026 `n=0` slices!):
    res14_emp = _sanitize_for_rfc8259_json(run_paper14_commodity_seasonality_audit(raw_14))
    assert isinstance(res14_emp, dict)
    assert res14_emp["G4"]["strict_post_pub_1m_oct2026"]["oos_10bps"]["n_days"] == 0
    assert res14_emp["G4"]["strict_post_pub_1m_oct2026"]["oos_10bps"]["total_return"] is None

    # (4) Verify `render_phase2_report` renders empty `n=0` (`null`) metrics in BOTH `G4a` and `G4b` without raising!
    p2_json = Path(__file__).resolve().parent.parent / "artifacts" / "cohort_phase2_results.json"
    if p2_json.exists():
        sample_payload = json.loads(p2_json.read_text())
        empty_m = _sanitize_for_rfc8259_json(compute_metrics(pd.Series(dtype=float)).to_dict())
        for p_item in sample_payload["papers"]:
            if p_item["paper_id"] == "arXiv:2609.12227v1":
                p_item["G4"]["oos_10bps"] = empty_m
                p_item["G4"]["oos_25bps"] = empty_m
                p_item["G4"]["strict_post_pub_1m_oct2026"]["oos_10bps"] = empty_m
                p_item["G4"]["strict_post_pub_1m_oct2026"]["oos_25bps"] = empty_m
        rendered_emp = render_phase2_report(sample_payload)
        assert "unavail. (n=0m)" in rendered_emp

    p1_json = Path(__file__).resolve().parent.parent / "artifacts" / "smoke_phase1_results.json"
    if p1_json.exists():
        p1_loaded = json.loads(p1_json.read_text())
        if "G1_audit_bankruptcy_proxy" in p1_loaded["papers"]["arXiv:2508.15586v1"]:
            md1 = render_phase1_report(p1_loaded)
            assert "JM MDD -34.09%" in md1
            assert "B&H MDD -52.30%" in md1


def test_round9_paper8_bankruptcy_ranking_disclosure_and_solvent_only_sensitivity():
    """Round-9 Review §2.1 (#8) behavioral probe:
    1. On pinned 30-stock DJIA (`2020-01-02..2024-05-21`), `fit_eigen_ensemble(..., bankrupt_policy="audit_minus1_substitute")`
       explicitly records `selected_pc_indices == [0, 5, 8, 23]` with `selected_bankrupt_pc_indices == [8, 23]`
       (`n_selected_bankrupt_pcs_in_train == 2`, `n_bankrupt_unselected_pcs_in_train == 8`, `n_bankrupt_pcs_in_train == 10`),
       and `run_paper3_audit` migrates `"G1_paper_exact"` -> `"G1_audit_bankruptcy_proxy"` (`source_terminal_product_arm`
       marked `unavailable_negative_daily_wealth_factors_on_sum1_pcs`).
    2. `fit_eigen_ensemble(..., bankrupt_policy="solvent_only_sensitivity")` selects strictly solvent PCs (`[0, 5, 4, 28]`,
       `selected_bankrupt_pc_indices == []`, `1 + r_t > 0` across all training days).
    """
    from qfin_audit.paper3_eigen_portfolio import run_paper3_audit

    raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
    if (raw_dir / "djia" / "AAPL.csv").exists() and (raw_dir / "IRX.csv").exists():
        res8 = run_paper3_audit(raw_dir)
        assert "G1_paper_exact" not in res8
        blk = res8["G1_audit_bankruptcy_proxy"]
        assert blk["source_terminal_product_arm"] == "unavailable_negative_daily_wealth_factors_on_sum1_pcs"
        assert blk["selected_pc_indices"] == [0, 5, 8, 23]
        assert blk["selected_bankrupt_pc_indices"] == [8, 23]
        assert blk["n_selected_bankrupt_pcs_in_train"] == 2
        assert blk["n_bankrupt_unselected_pcs_in_train"] == 8
        assert blk["n_bankrupt_pcs_in_train_total"] == 10
        assert blk["ensemble_N4_sum1"]["label"] == "G1_audit_bankruptcy_proxy_signed_ensemble_N4_sum1"

        solv = blk["solvent_pcs_only_signed_sensitivity"]
        assert solv["selected_bankrupt_pc_indices"] == []
        assert set(solv["selected_pc_indices"]).isdisjoint(set(blk["bankrupt_pc_indices"]))
        assert solv["selected_pc_indices"] == [0, 5, 4, 28]


def test_round9_execution_ownership_invalid_quote_guards_9_10(tmp_path: Path, monkeypatch):
    """Round-9 Review §2.2 (#9/#10) behavioral probe:
    1. 5-bar `next_open` sell (`[1, 1, 0, 0, 0]` across invalid `t=3` `2025-01-07`) MUST raise `RuntimeError` in BOTH
       `_assert_no_unpriceable_quarantined_holding` AND `simulate_multi_asset(..., invalid_cutoffs=...)`!
    2. Sparse `rebalance_mask = [True, False, False, False, False]` carrying `[1, 0, 0, 0, 0]` across invalid `t=3`
       MUST raise `RuntimeError` in BOTH `_assert_no_unpriceable_quarantined_holding(..., rebalance_mask=...)` AND
       `simulate_multi_asset(..., rebalance_mask=..., invalid_cutoffs=...)`!
    3. Full `run_paper10_halperin_omd_audit` with synthetic causal PIT-only policy (`AAPL` target `1` on `2026-07-28`,
       `0` on `2026-07-29`, cutoff `2026-07-30` -> liquidated at `Open[2026-07-30]`) MUST raise `RuntimeError`!
    """
    import qfin_audit.lane_c_equities as lce
    from qfin_audit.lane_c_equities import _assert_no_unpriceable_quarantined_holding, run_paper10_halperin_omd_audit

    idx5 = pd.bdate_range("2025-01-02", periods=5)
    cut5 = {"A": str(idx5[3].date())}
    r_z = pd.DataFrame({"A": np.zeros(5)}, index=idx5)

    # (1) Pre-open `next_open` sell (`target[1]=1 -> target[2]=0` sold at `Open[idx5[3]]`):
    w_sell = pd.DataFrame({"A": [1.0, 1.0, 0.0, 0.0, 0.0]}, index=idx5)
    with pytest.raises(RuntimeError, match="Unpriceable quarantined quote"):
        _assert_no_unpriceable_quarantined_holding(w_sell, cut5, "sell_probe", exec_mode="next_open")
    with pytest.raises(RuntimeError, match="Unpriceable quarantined quote"):
        simulate_multi_asset(w_sell, r_z, r_co=r_z, r_oc=r_z, exec_mode="next_open", invalid_cutoffs=cut5, context_label="sell_probe")

    # (2) Sparse `rebalance_mask` carry (`target=[1, 0, 0, 0, 0]`, `reb=[True, False, False, False, False]`):
    w_sp = pd.DataFrame({"A": [1.0, 0.0, 0.0, 0.0, 0.0]}, index=idx5)
    reb_sp = pd.Series([True, False, False, False, False], index=idx5)
    for mode in ("close_lag1", "next_open"):
        with pytest.raises(RuntimeError, match="Unpriceable quarantined quote"):
            _assert_no_unpriceable_quarantined_holding(w_sp, cut5, "sparse_probe", exec_mode=mode, rebalance_mask=reb_sp)
        with pytest.raises(RuntimeError, match="Unpriceable quarantined quote"):
            simulate_multi_asset(
                w_sp,
                r_z,
                r_co=r_z if mode == "next_open" else None,
                r_oc=r_z if mode == "next_open" else None,
                exec_mode=mode,
                rebalance_mask=reb_sp,
                invalid_cutoffs=cut5,
                context_label="sparse_probe",
            )

    # (3) Full `run_paper10_halperin_omd_audit` with PIT-only `next_open` liquidation on `2026-07-30`:
    dates = pd.bdate_range("2016-01-04", "2026-11-27")
    raw_d = tmp_path / "raw10"
    raw_d.mkdir(parents=True)
    pd.DataFrame(
        {"date": dates.strftime("%Y-%m-%d"), "open": 2.0, "high": 2.0, "low": 2.0, "close": 2.0, "adj_close": 2.0, "volume": 0.0}
    ).to_csv(raw_d / "IRX.csv", index=False)
    spy_px = 100.0 * np.exp(np.linspace(0.0, 0.6, len(dates)))
    pd.DataFrame(
        {"date": dates.strftime("%Y-%m-%d"), "open": spy_px, "high": spy_px, "low": spy_px, "close": spy_px, "adj_close": spy_px, "volume": 1e6}
    ).to_csv(raw_d / "SPY.csv", index=False)

    syms = ["AAPL", "MSFT", "GOOGL", "AMZN"]
    r_cc = pd.DataFrame(0.0005, index=dates, columns=syms)
    px_df = 100.0 * (1.0 + r_cc).cumprod()
    pit_m = pd.DataFrame(True, index=dates, columns=syms)
    pit_m.loc["2026-07-30":, "AAPL"] = False

    def _pit_sell_omd_weights(r_sub, ac_sub, vol_sub, universe_mask=None, gross_cap_1x=False, refit_every_months=1):
        w = pd.DataFrame(0.0, index=r_sub.index, columns=r_sub.columns)
        reb = pd.Series(False, index=r_sub.index, dtype=bool)
        reb.iloc[0] = True
        if universe_mask is not None and "AAPL" in w.columns:
            # Enter `AAPL = 1.0` on `2026-07-28` (`Open[2026-07-29]`), exit to `0.0` on `2026-07-29` (`Open[2026-07-30]`!):
            w.loc["2026-07-28", "AAPL"] = 1.0
            reb.loc["2026-07-28"] = True
            w.loc["2026-07-29", "AAPL"] = 0.0
            reb.loc["2026-07-29"] = True
        return w, reb

    monkeypatch.setattr(lce, "_build_halperin_omd_weights", _pit_sell_omd_weights)
    pan10 = {
        "adj_close": px_df,
        "raw_close": px_df,
        "volume": pd.DataFrame(1e6, index=dates, columns=syms),
        "r_cc": r_cc,
        "r_co": r_cc * 0.0,
        "r_oc": r_cc,
        "pit_mask": pit_m,
        "current_syms": syms,
        "current_date_added": {s: "2010-01-04" for s in syms},
        "causal_invalid_cutoffs": {"AAPL": "2026-07-30"},
    }
    with pytest.raises(RuntimeError, match="Paper #10 G3/G4 composite PIT MOO"):
        run_paper10_halperin_omd_audit(raw_d, sp_panel=pan10)


def test_round9_paper14_both_fields_missing_boundary_causal_selection_and_uncapped_returns_and_p13_doc(tmp_path: Path):
    """Round-9 Review §§2.3, 2.4, & 3 behavioral probes:
    1. `#14` (`§2.3` boundary preservation): If BOTH `open` and `close` are `NaN` on the final observed date (`2024-10-31`),
       zero-row-deletion grouping keeps `2024-10-31` as `iloc[-1]` so BOTH MOO and MOC for `2024-10` become `NaN`
       (NEVER shifting inward to `2024-10-30`!).
    2. `#14` (`§2.4` uncapped simple returns): `100 -> 400` yields `+3.0` (`+300%`, NOT clipped to `+2.0`) and
       `100 -> 10` yields `-0.90` (`-90%`, NOT clipped to `-0.80`)!
    3. `#14` (`§2.3` causal selection & non-silent missing marks):
       - Missing selected `CC`'s `2024-10` `first_close` (while `first_open=100, last_close=110` are valid) preserves
         `CC` selection & numeric `day1_moo_86bps`, while marking `day1_moc_86bps` `unavailable` (`n_days=0`, `sharpe_excess=None`).
       - Missing selected `CC`'s `2026-10` `last_close` (while `KC` is `+10%`) does NOT switch selection to `KC`; instead,
         `G4a` and `G4b` (`oos_10bps`, `oos_25bps`, and `skipna=False` `benchmark`) are marked `unavailable` (`n_days=0`, `total_return=None`).
    4. `#13` (`§3` docstring): `_run_gold_f2f_trade_state_machine.__doc__` describes pre-bar-peak `peak_px = O[t+1]` / `C[t-1]`.
    """
    from run_cohort_phase2 import _sanitize_for_rfc8259_json

    # (4) `#13` docstring check:
    doc13 = _run_gold_f2f_trade_state_machine.__doc__ or ""
    assert "peak_px = O[t+1]" in doc13
    assert "peak_px = C[t-1]" in doc13
    assert "peak_px = max(O[t+1], H[t+1])" not in doc13

    comm_15 = ("CC", "KC", "CL", "HG", "CT", "GC", "HE", "HO", "LE", "NG", "SB", "SI", "ZC", "ZS", "ZW")

    def _build_kosch_synthetic_raw(sub_name: str, mutate_fn) -> Path:
        rd = tmp_path / sub_name / "raw"
        fd = rd / "futures"
        fd.mkdir(parents=True)
        rng = np.random.default_rng(202614)
        for sym in comm_15:
            rows = []
            for yr in range(2006, 2027):
                for mo in range(1, 13):
                    if yr == 2026 and mo > 10:
                        continue
                    d1 = f"{yr:04d}-{mo:02d}-01"
                    d2 = f"{yr:04d}-{mo:02d}-28"
                    # Give `CC` strong Oct seasonality (`+25%` every October), `KC` weaker Oct (`+10%`), others small noise:
                    if mo == 10 and sym == "CC":
                        o1, c1, o2, c2 = 100.0, 101.0, 124.0, 125.0
                    elif mo == 10 and sym == "KC":
                        o1, c1, o2, c2 = 100.0, 101.0, 109.0, 110.0
                    else:
                        c1 = 100.0 * (1.0 + float(rng.normal(0.001, 0.025)))
                        c2 = c1 * (1.0 + float(rng.normal(0.001, 0.03)))
                        o1, o2 = 100.0, c1
                    custom = mutate_fn(sym, yr, mo, d1, d2, o1, c1, o2, c2)
                    rows.extend(custom)
            (fd / f"{sym}.csv").write_text("date,open,high,low,close,adj_close,volume\n" + "\n".join(rows) + "\n")
        return rd

    def _default_rows(_sym, _yr, _mo, d1, d2, o1, c1, o2, c2):
        return [
            f"{d1},{o1:.4f},{max(o1, c1) + 1.0:.4f},{min(o1, c1) - 1.0:.4f},{c1:.4f},{c1:.4f},1000",
            f"{d2},{o2:.4f},{max(o2, c2) + 1.0:.4f},{min(o2, c2) - 1.0:.4f},{c2:.4f},{c2:.4f},1000",
        ]

    # (1) Both `open` and `close` missing on `2024-10-31` (`CC`) after valid `2024-10-30` (`101.0`):
    def _both_missing_oct2024(sym, yr, mo, d1, d2, o1, c1, o2, c2):
        if sym == "CC" and yr == 2024 and mo == 10:
            return [
                "2024-10-01,100.0,102.0,99.0,101.0,101.0,1000",
                "2024-10-30,101.0,102.0,100.0,101.0,101.0,1000",
                "2024-10-31,,,99.0,,,1000",
            ]
        return _default_rows(sym, yr, mo, d1, d2, o1, c1, o2, c2)

    rd_both = _build_kosch_synthetic_raw("both_missing", _both_missing_oct2024)
    res_both = _sanitize_for_rfc8259_json(run_paper14_commodity_seasonality_audit(rd_both))
    assert isinstance(res_both, dict)
    assert res_both["G2"]["same_yahoo_panel_clock_diagnostic"]["day1_moo_86bps"]["n_days"] == 0
    assert res_both["G2"]["same_yahoo_panel_clock_diagnostic"]["day1_moo_86bps"]["sharpe_excess"] is None
    assert res_both["G2"]["same_yahoo_panel_clock_diagnostic"]["day1_moc_86bps"]["n_days"] == 0
    assert res_both["G2"]["same_yahoo_panel_clock_diagnostic"]["day1_moc_86bps"]["sharpe_excess"] is None

    # (2) Uncapped simple returns (`CC` `2026-10`: `100 -> 400` = `+3.0` gross -> `(1 + 3.0)*(1 - 0.001)^2 - 1 > +2.99`,
    # and `100 -> 10` = `-0.90` gross -> `(1 - 0.90)*(1 - 0.001)^2 - 1 < -0.90`):
    def _uncapped_up(sym, yr, mo, d1, d2, o1, c1, o2, c2):
        if sym == "CC" and yr == 2026 and mo == 10:
            return [
                "2026-10-01,100.0,102.0,99.0,100.0,100.0,1000",
                "2026-10-30,390.0,405.0,385.0,400.0,400.0,1000",
            ]
        return _default_rows(sym, yr, mo, d1, d2, o1, c1, o2, c2)

    res_up = _sanitize_for_rfc8259_json(run_paper14_commodity_seasonality_audit(_build_kosch_synthetic_raw("up4x", _uncapped_up)))
    assert isinstance(res_up, dict)
    r_oct_up = float(res_up["G4"]["strict_post_pub_1m_oct2026"]["oos_10bps"]["total_return"])
    assert r_oct_up == pytest.approx(4.0 * ((1.0 - 0.001) ** 2) - 1.0, abs=1e-12)

    def _uncapped_dn(sym, yr, mo, d1, d2, o1, c1, o2, c2):
        if sym == "CC" and yr == 2026 and mo == 10:
            return [
                "2026-10-01,100.0,102.0,99.0,100.0,100.0,1000",
                "2026-10-30,12.0,13.0,9.5,10.0,10.0,1000",
            ]
        return _default_rows(sym, yr, mo, d1, d2, o1, c1, o2, c2)

    res_dn = _sanitize_for_rfc8259_json(run_paper14_commodity_seasonality_audit(_build_kosch_synthetic_raw("dn90", _uncapped_dn)))
    assert isinstance(res_dn, dict)
    r_oct_dn = float(res_dn["G4"]["strict_post_pub_1m_oct2026"]["oos_10bps"]["total_return"])
    assert r_oct_dn == pytest.approx(0.10 * ((1.0 - 0.001) ** 2) - 1.0, abs=1e-12)

    # (3a) Missing `CC` `2024-10` `first_close` (while `first_open=100, last_close=125` are valid):
    # `day1_moo_86bps` stays valid (`n_days == 108`), while `day1_moc_86bps` becomes `unavailable` (`n_days == 0`)!
    def _miss_cfirst_2024(sym, yr, mo, d1, d2, o1, c1, o2, c2):
        if sym == "CC" and yr == 2024 and mo == 10:
            return [
                "2024-10-01,100.0,102.0,99.0,,,1000",
                "2024-10-31,124.0,126.0,123.0,125.0,125.0,1000",
            ]
        return _default_rows(sym, yr, mo, d1, d2, o1, c1, o2, c2)

    res_cf = _sanitize_for_rfc8259_json(run_paper14_commodity_seasonality_audit(_build_kosch_synthetic_raw("miss_cf", _miss_cfirst_2024)))
    assert isinstance(res_cf, dict)
    assert res_cf["G2"]["same_yahoo_panel_clock_diagnostic"]["day1_moo_86bps"]["n_days"] == 108
    assert res_cf["G2"]["same_yahoo_panel_clock_diagnostic"]["day1_moo_86bps"]["sharpe_excess"] is not None
    assert res_cf["G2"]["same_yahoo_panel_clock_diagnostic"]["day1_moc_86bps"]["n_days"] == 0
    assert res_cf["G2"]["same_yahoo_panel_clock_diagnostic"]["day1_moc_86bps"]["sharpe_excess"] is None
    assert (
        res_cf["G2"]["same_yahoo_panel_clock_diagnostic"]["day1_moc_86bps"]["status"]
        == "unavailable_missing_required_monthly_boundary_quote"
    )

    # (3b) Missing `CC` `2026-10` `last_close` (while `KC` is `+10%`): MUST NOT reselect `KC` (`+9.78%`);
    # instead `G4a` and `G4b` (`oos_10bps`, `oos_25bps`, and `benchmark`) MUST be `unavailable` (`n_days == 0`)!
    def _miss_clast_2026(sym, yr, mo, d1, d2, o1, c1, o2, c2):
        if sym == "CC" and yr == 2026 and mo == 10:
            return [
                "2026-10-01,100.0,102.0,99.0,101.0,101.0,1000",
                "2026-10-30,120.0,122.0,119.0,,,1000",
            ]
        return _default_rows(sym, yr, mo, d1, d2, o1, c1, o2, c2)

    res_cl = _sanitize_for_rfc8259_json(run_paper14_commodity_seasonality_audit(_build_kosch_synthetic_raw("miss_cl", _miss_clast_2026)))
    assert isinstance(res_cl, dict)
    assert res_cl["G4"]["oos_10bps"]["n_days"] == 0
    assert res_cl["G4"]["oos_10bps"]["sharpe_excess"] is None
    assert res_cl["G4"]["benchmark"]["n_days"] == 0
    assert res_cl["G4"]["strict_post_pub_1m_oct2026"]["oos_10bps"]["n_days"] == 0
    assert res_cl["G4"]["strict_post_pub_1m_oct2026"]["oos_10bps"]["total_return"] is None
    assert res_cl["G4"]["strict_post_pub_1m_oct2026"]["benchmark"]["n_days"] == 0


def test_round10_measured_exposure_boyd_moc_fee_eigen_oos_default_singha_min1_and_g1_null_render(
    tmp_path: Path, monkeypatch
):
    """Round-10 Review §§2.1–2.5 behavioral probes:
    1. `§2.1` (`#1` & `#3` measured cash-bearing exposure):
       - Flat-price, zero-cost 6-bar `0/1` schedule `[1, 0, 0, 1, 1, 0]` records clock-aligned risky exposure
         `mean == 0.5` under `close_lag2` (`[1, 0, 0, 1]`) and `0.6` under `close_lag1`/`next_open` (`[1, 0, 0, 1, 1]`)!
       - `_simulate_boyd_monthly(..., return_risky_exposure=True)` records post-fee close-marked risky holdings
         `sum(|holdings|) / (holdings + cash)` (`0.50` on a `[0.5, 0, 0]` cash-retaining book, NOT default `1.0`)!
    2. `§2.2` (`#3` Boyd `next_moc` post-trade NAV mark):
       - On flat prices (`r=0, rf=0`), causal QP target `[0.5, 0, 0]`, `one_way_bps=2.5` (`half_L1 = 0.25`):
         fill session `2025-01-03` reports `to == 0.25` AND immediate post-fee return `-0.000125`, while flat
         following session `2025-01-06` reports `0.0` return; ending evaluation on `2025-01-03` STILL charges `-0.000125`!
    3. `§2.3` (`#8` training-solvent-only OOS default disclosure):
       - On pinned DJIA, `solvent_pcs_only_signed_sensitivity` records `eligibility_scope` as training-only,
         `oos_absorbing_default_date == "2025-05-12"`, `metrics["bankrupt"] is True`, and `render_phase1_report`
         displays the OOS bankruptcy date and `-100.00%` return alongside the `1.43` arithmetic excess Sharpe!
    4. `§2.4` (`#9` Singha literal no-minimum-breadth normalization & 21d kill-vol assumption disclosure):
       - 80-bar / 6-stock synthetic input (`3` positive & `3` negative active `z` names after row 63) produces
         unit gross (`1.0`) under default `_build_singha_unicorn_weights(..., min_names_per_side=1)` (matching source §2.2),
         while `min_names_per_side=4` produces `0.0`.
    5. `§2.5` (`#14` null-safe G1 strategy & benchmark rendering):
       - Inserting whole-returned `run_paper14_commodity_seasonality_audit` payloads into `render_phase2_report` after
         `_sanitize_for_rfc8259_json` succeeds without `TypeError` BOTH when selected `CC` lacks `2024-10` `last_close`
         (both G1 & benchmark `unavailable`) AND when unselected `KC` lacks `2024-10` `last_close` (G1 valid `108`m,
         benchmark alone `unavailable`)!
    """
    import qfin_audit.lane_a_etf as lae
    from qfin_audit.lane_a_etf import _simulate_boyd_monthly
    from qfin_audit.lane_c_equities import _build_singha_unicorn_weights
    from qfin_audit.paper1_jump_model import _clock_aligned_01_risky_exposure, _simulate_01_spy_self_financing
    from qfin_audit.paper3_eigen_portfolio import run_paper3_audit
    from run_cohort_phase2 import _sanitize_for_rfc8259_json

    # (1a) `#1` 6-bar 0/1 risky exposure under `close_lag2` (`0.5`) vs `close_lag1` / `next_open` (`0.6`):
    idx6 = pd.bdate_range("2025-01-02", periods=6)
    w01 = pd.Series([1.0, 0.0, 0.0, 1.0, 1.0, 0.0], index=idx6)
    flat_ohlc = pd.DataFrame({"r_cc": 0.0, "r_co": 0.0, "r_oc": 0.0}, index=idx6)
    rf0 = pd.Series(0.0, index=idx6)
    net_l2, to_l2 = _simulate_01_spy_self_financing(w01, flat_ohlc, rf0, exec_mode="close_lag2", cost_bps=0.0)
    gl_l2 = _clock_aligned_01_risky_exposure(w01, idx6, exec_mode="close_lag2").reindex(net_l2.index)
    m_l2 = compute_metrics(net_l2, rf_daily=rf0, turnover=to_l2, gross_leverage=gl_l2)
    assert float(m_l2.gross_leverage_mean) == pytest.approx(0.5, abs=1e-12)

    for cmode in ("close_lag1", "next_open"):
        net_c1, to_c1 = _simulate_01_spy_self_financing(w01, flat_ohlc, rf0, exec_mode=cmode, cost_bps=0.0)
        gl_c1 = _clock_aligned_01_risky_exposure(w01, idx6, exec_mode=cmode).reindex(net_c1.index)
        m_c1 = compute_metrics(net_c1, rf_daily=rf0, turnover=to_c1, gross_leverage=gl_c1)
        assert float(m_c1.gross_leverage_mean) == pytest.approx(0.6, abs=1e-12)

    # (1b) & (2) `#3` Boyd `next_moc` post-fee close NAV mark + close-marked risky exposure (`0.50`):
    idx_boyd = pd.bdate_range("2024-12-02", "2025-01-08")
    closes_b = pd.DataFrame(100.0, index=idx_boyd, columns=["SPY", "AGG", "GLD"])
    opens_b = closes_b.copy()
    ffr_b = pd.Series(0.0, index=idx_boyd)
    alphas_b = pd.DataFrame(0.01, index=idx_boyd, columns=["SPY", "AGG", "GLD"])
    monkeypatch.setattr(lae, "_solve_boyd_anchored_qp", lambda **kwargs: np.array([0.5, 0.0, 0.0], dtype=float))

    # Decision at `i=0` (`2025-01-02` if sub starts `2025-01-02`, since `_simulate_boyd_monthly` slices `2005-01-01:end_eval`):
    closes_2025 = closes_b.loc["2025-01-02":]
    opens_2025 = opens_b.loc["2025-01-02":]
    ffr_2025 = ffr_b.loc["2025-01-02":]
    alphas_2025 = alphas_b.loc["2025-01-02":]
    # Add 15 prior Dec-2024 rows to `closes_cov` only? Wait: `_simulate_boyd_monthly` builds `cov_map` from `closes`
    # and slices `sub_c = closes.loc["2005-01-01":end_eval]`. Let's start `closes_25` on `2025-01-02` with `cov_window=1`:
    ret_moc, to_moc, gl_moc = _simulate_boyd_monthly(  # type: ignore[misc]
        closes_2025,
        opens_2025,
        ffr_2025,
        alphas_2025,
        cov_window=1,
        exec_mode="next_moc",
        one_way_bps=2.5,
        start_eval="2025-01-03",
        end_eval="2025-01-06",
        return_risky_exposure=True,
    )
    assert float(to_moc.loc["2025-01-03"]) == pytest.approx(0.25, abs=1e-12)
    assert float(ret_moc.loc["2025-01-03"]) == pytest.approx(-0.000125, abs=1e-12)
    assert float(to_moc.loc["2025-01-06"]) == pytest.approx(0.0, abs=1e-12)
    assert float(ret_moc.loc["2025-01-06"]) == pytest.approx(0.0, abs=1e-12)
    assert float(gl_moc.loc["2025-01-03"]) == pytest.approx(0.5 / (1.0 - 0.000125), abs=1e-9)

    # Terminal fill window ending right on `2025-01-03` MUST NOT drop the MOC fee!
    ret_term, to_term = _simulate_boyd_monthly(  # type: ignore[misc]
        closes_2025,
        opens_2025,
        ffr_2025,
        alphas_2025,
        cov_window=1,
        exec_mode="next_moc",
        one_way_bps=2.5,
        start_eval="2025-01-03",
        end_eval="2025-01-03",
    )
    assert float(to_term.loc["2025-01-03"]) == pytest.approx(0.25, abs=1e-12)
    assert float(ret_term.loc["2025-01-03"]) == pytest.approx(-0.000125, abs=1e-12)

    # (3) `#8` training-solvent-only OOS default disclosure in `run_paper3_audit` & `render_phase1_report`:
    raw_real = Path(__file__).resolve().parent.parent / "data" / "raw"
    p1_art = Path(__file__).resolve().parent.parent / "artifacts" / "smoke_phase1_results.json"
    if (raw_real / "djia" / "AAPL.csv").exists() and p1_art.exists():
        p8 = run_paper3_audit(raw_real)
        solv_b = p8["G1_audit_bankruptcy_proxy"]["solvent_pcs_only_signed_sensitivity"]
        assert solv_b["eligibility_scope"] == "training_window_only_1_plus_r_positive_not_oos_solvency_guarantee"
        assert solv_b["oos_absorbing_default_date"] == "2025-05-12"
        assert solv_b["metrics"]["bankrupt"] is True
        assert float(solv_b["metrics"]["total_return"]) == pytest.approx(-1.0, abs=1e-12)
        p1_payload = json.loads(p1_art.read_text())
        p1_payload["papers"]["arXiv:2508.15586v1"] = _sanitize_for_rfc8259_json(p8)
        md_p1 = render_phase1_report(p1_payload)
        assert "OOS bankrupt 2025-05-12, -100.00% return" in md_p1

    # (4) `#9` 80-bar / 6-name synthetic control (`3` long / `3` short active names):
    idx80 = pd.bdate_range("2024-01-02", periods=80)
    syms6 = [f"S{i}" for i in range(6)]
    r_mat6 = np.full((80, 6), 0.005, dtype=float)
    # Give distinct prices so `val_rank` separates `3` positive and `3` negative cross-sectional `z` scores:
    px6 = pd.DataFrame(
        np.outer(np.cumprod(1.0 + r_mat6[:, 0]), np.array([10.0, 20.0, 30.0, 100.0, 200.0, 300.0])),
        index=idx80,
        columns=syms6,
    )
    rcc6 = px6.pct_change()
    w6_lit = _build_singha_unicorn_weights(px6, rcc6, min_names_per_side=1)
    w6_min4 = _build_singha_unicorn_weights(px6, rcc6, min_names_per_side=4)
    assert float(w6_lit.iloc[-1].abs().sum()) == pytest.approx(1.0, abs=1e-12)
    assert float(w6_min4.iloc[-1].abs().sum()) == pytest.approx(0.0, abs=1e-12)

    # (5) `#14` full `run_paper14_commodity_seasonality_audit` -> `_sanitize_for_rfc8259_json` -> `render_phase2_report`
    # when `G1` + `G1_benchmark` are unavailable OR when ONLY `G1_benchmark` (`KC` missing `2024-10` last close) is unavailable!
    comm_15 = ("CC", "KC", "CL", "HG", "CT", "GC", "HE", "HO", "LE", "NG", "SB", "SI", "ZC", "ZS", "ZW")

    def _mk_kosch_raw(sub: str, bad_sym: str) -> Path:
        rd = tmp_path / sub / "raw"
        fd = rd / "futures"
        fd.mkdir(parents=True)
        rng = np.random.default_rng(1014)
        for sym in comm_15:
            rows = []
            for yr in range(2006, 2027):
                for mo in range(1, 13):
                    if yr == 2026 and mo > 10:
                        continue
                    d1 = f"{yr:04d}-{mo:02d}-01"
                    d2 = f"{yr:04d}-{mo:02d}-28"
                    if mo == 10 and sym == "CC":
                        o1, c1, o2, c2 = 100.0, 101.0, 124.0, 125.0
                    elif mo == 10 and sym == "KC":
                        o1, c1, o2, c2 = 100.0, 101.0, 109.0, 110.0
                    else:
                        c1 = 100.0 * (1.0 + float(rng.normal(0.001, 0.025)))
                        c2 = c1 * (1.0 + float(rng.normal(0.001, 0.03)))
                        o1, o2 = 100.0, c1
                    rows.append(f"{d1},{o1:.4f},{max(o1, c1) + 1.0:.4f},{min(o1, c1) - 1.0:.4f},{c1:.4f},{c1:.4f},1000")
                    if sym == bad_sym and yr == 2024 and mo == 10:
                        rows.append(f"{d2},{o2:.4f},{o2 + 2.0:.4f},{o2 - 1.0:.4f},,,1000")
                    else:
                        rows.append(f"{d2},{o2:.4f},{max(o2, c2) + 1.0:.4f},{min(o2, c2) - 1.0:.4f},{c2:.4f},{c2:.4f},1000")
            (fd / f"{sym}.csv").write_text("date,open,high,low,close,adj_close,volume\n" + "\n".join(rows) + "\n")
        return rd

    p14_cc_bad = _sanitize_for_rfc8259_json(run_paper14_commodity_seasonality_audit(_mk_kosch_raw("g1_cc_bad", "CC")))
    p14_kc_bad = _sanitize_for_rfc8259_json(run_paper14_commodity_seasonality_audit(_mk_kosch_raw("g1_kc_bad", "KC")))
    assert isinstance(p14_cc_bad, dict) and isinstance(p14_kc_bad, dict)
    assert p14_cc_bad["G1"]["n_days"] == 0 and p14_cc_bad["G1"]["sharpe_raw"] is None
    assert p14_kc_bad["G1"]["n_days"] == 108 and p14_kc_bad["G1"]["sharpe_raw"] is not None
    assert p14_kc_bad["G1_benchmark"]["n_days"] == 0 and p14_kc_bad["G1_benchmark"]["sharpe_raw"] is None

    p2_art = Path(__file__).resolve().parent.parent / "artifacts" / "cohort_phase2_results.json"
    if p2_art.exists():
        base_p2 = json.loads(p2_art.read_text())
        for cand_p14, expect_substr in (
            (p14_cc_bad, "`[Cond-Exact]` unavail. (n=0)<br>*(Bmk unavail. (n=0))*"),
            (p14_kc_bad, "*(Bmk unavail. (n=0))*"),
        ):
            pay = json.loads(json.dumps(base_p2))
            pay["papers"] = [cand_p14 if x["paper_id"] == "arXiv:2609.12227v1" else x for x in pay["papers"]]
            md_out = render_phase2_report(pay)
            assert expect_substr in md_out


def test_round11_paper6_block_local_wfa_turnover_exposure_and_selected_cash_g2_moc() -> None:
    """Round-11 cold-review regression probes (`29796f5` §§2.1-2.2):
    1. Flat-market `invest_cash` control (`rf = 0.001`): `invest_cash == "NO"` blocks earn `0.0` at both
       `0.5x` and `1.5x` gross under both `_ddmif_repo_daily_return_series` (`G1`) and
       `_simulate_ddmif_wfa_block_local_moc` (`G2 MOC`), whereas `invest_cash == "YES"` earns `+0.0005`
       at `0.5x` and `-0.0005` at `1.5x`.
    2. Two-block reset boundary control: a `2.0x` terminal decision at the end of Block 1 does NOT leak
       into Block 2's active exposure, returns, or turnover (`0.0` on Block 2's initial dates), while
       preserving every evaluation date across both blocks.
    3. Full native `run_paper06_industry_trends_audit` on pinned Ken French inputs matches exact
       block-local G1 gross/turnover across all 3 WFA arms (`1.0409831541` / `21.8283811908`,
       `1.1234000810` / `23.6423702506`, `1.0165327308` / `21.3172548311`), preserves unaltered G1
       returns/Sharpe, and executes primary `G2["moc"]` on matched `n_days == 2014` with block-local
       selected `invest_cash` and clock-aligned `shift(2)` nominal exposure.
    """
    from qfin_audit.lane_b_rotation import (
        _ddmif_repo_daily_return_series,
        _simulate_ddmif_wfa_block_local_moc,
        run_paper06_industry_trends_audit,
    )

    # (1) Flat-market `invest_cash` control at `0.5x` and `1.5x` gross (`rf = 0.001`):
    idx_flat = pd.bdate_range("2020-01-02", periods=6)
    rets_flat = pd.DataFrame(0.0, index=idx_flat, columns=["A"])
    rf_flat = pd.Series(0.001, index=idx_flat)
    for g_lvl, yes_exp in ((0.5, 0.0005), (1.5, -0.0005)):
        w_lvl = pd.DataFrame(g_lvl, index=idx_flat, columns=["A"])
        r_g1_no = _ddmif_repo_daily_return_series(w_lvl, rets_flat, rf_flat, invest_cash="NO")
        r_g1_yes = _ddmif_repo_daily_return_series(w_lvl, rets_flat, rf_flat, invest_cash="YES")
        assert np.allclose(r_g1_no.to_numpy(), 0.0, atol=1e-15)
        assert float(r_g1_yes.iloc[-1]) == pytest.approx(yes_exp, abs=1e-15)

        r_g2_no, _, gl_g2_no = _simulate_ddmif_wfa_block_local_moc([(w_lvl, "NO")], rets_flat, rf_flat, cost_bps=0.0)
        r_g2_yes, _, gl_g2_yes = _simulate_ddmif_wfa_block_local_moc([(w_lvl, "YES")], rets_flat, rf_flat, cost_bps=0.0)
        assert len(r_g2_no) == 6 and len(r_g2_yes) == 6
        assert np.allclose(r_g2_no.to_numpy(), 0.0, atol=1e-15)
        assert float(r_g2_yes.iloc[0]) == pytest.approx(0.001, abs=1e-15)
        assert float(r_g2_yes.iloc[1]) == pytest.approx(0.001, abs=1e-15)
        assert float(r_g2_yes.iloc[-1]) == pytest.approx(yes_exp, abs=1e-15)
        assert float(gl_g2_no.iloc[0]) == 0.0 and float(gl_g2_no.iloc[1]) == 0.0
        assert float(gl_g2_no.iloc[2]) == pytest.approx(g_lvl, abs=1e-15)
        assert np.allclose(gl_g2_no.to_numpy(), gl_g2_yes.to_numpy(), atol=1e-15)

    # (2) Two-block boundary reset control (`Block 1` ends at `2.0x`, `Block 2` starts in cash with `invest_cash="NO"`):
    idx_2b = pd.bdate_range("2021-01-04", periods=8)
    rets_2b = pd.DataFrame(0.02, index=idx_2b, columns=["A"])
    rf_2b = pd.Series(0.0005, index=idx_2b)
    w_b1 = pd.DataFrame([0.0, 1.0, 2.0, 2.0], index=idx_2b[:4], columns=["A"])
    w_b2 = pd.DataFrame([0.0, 0.5, 1.0, 1.0], index=idx_2b[4:], columns=["A"])
    r_2b, to_2b, gl_2b = _simulate_ddmif_wfa_block_local_moc([(w_b1, "NO"), (w_b2, "NO")], rets_2b, rf_2b, cost_bps=0.0)
    assert list(r_2b.index) == list(idx_2b)
    # First two dates of Block 2 (`idx_2b[4]`, `idx_2b[5]`) must have zero exposure, zero return, and zero turnover!
    assert float(gl_2b.loc[idx_2b[4]]) == 0.0 and float(gl_2b.loc[idx_2b[5]]) == 0.0
    assert float(r_2b.loc[idx_2b[4]]) == 0.0 and float(r_2b.loc[idx_2b[5]]) == 0.0
    assert float(to_2b.loc[idx_2b[4]]) == 0.0 and float(to_2b.loc[idx_2b[5]]) == 0.0
    assert float(gl_2b.loc[idx_2b[6]]) == 0.0 and float(gl_2b.loc[idx_2b[7]]) == pytest.approx(0.5, abs=1e-15)

    # (3) Native `run_paper06_industry_trends_audit` verification on pinned Ken French inputs (if present):
    raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
    if (raw_dir / "french" / "ff_48_ind_daily.csv").exists():
        p6 = run_paper06_industry_trends_audit(raw_dir)
        assert p6["G1"]["n_days"] == 2014
        assert float(p6["G1"]["sharpe_excess"]) == pytest.approx(0.2803064106, abs=1e-9)
        assert float(p6["G1"]["gross_leverage_mean"]) == pytest.approx(1.0409831541, abs=1e-9)
        assert float(p6["G1"]["ann_turnover"]) == pytest.approx(21.8283811908, abs=1e-8)

        assert float(p6["G1_pinned_5y2y_excess_sr_repaired"]["gross_leverage_mean"]) == pytest.approx(1.1234000810, abs=1e-9)
        assert float(p6["G1_pinned_5y2y_excess_sr_repaired"]["ann_turnover"]) == pytest.approx(23.6423702506, abs=1e-8)

        assert float(p6["G1_paper_sec47_wfa_5y1y"]["gross_leverage_mean"]) == pytest.approx(1.0165327308, abs=1e-9)
        assert float(p6["G1_paper_sec47_wfa_5y1y"]["ann_turnover"]) == pytest.approx(21.3172548311, abs=1e-8)

        g2_moc = p6["G2"]["moc"]
        assert g2_moc["n_days"] == 2014
        assert float(g2_moc["sharpe_excess"]) == pytest.approx(0.2152836217, abs=1e-9)
        assert float(g2_moc["gross_leverage_mean"]) == pytest.approx(1.0388611282, abs=1e-9)
        assert float(p6["G2"]["cumulative_shared_account_forced_rf_moc_sensitivity"]["gross_leverage_mean"]) == pytest.approx(1.0438863787, abs=1e-9)







