"""Deterministic unit tests for commercial DTN individual contract roll mechanics (`qfin_audit/dtn_futures_rolls.py`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qfin_audit.dtn_futures_rolls import (
    ContractSeries,
    build_backward_panama_series,
    build_cme_gold_fnd_rolled_series,
    build_kosch_delivery_avoidance_monthly_panel,
    compute_comex_gc_first_notice_date,
    compute_comex_gc_roll_date_2bd_before_fnd,
    parse_contract_symbol_ym,
    sha256_bytes_of_file,
    verify_dtn_archive_manifest,
)


def _make_contract(
    root: str,
    symbol: str,
    y: int,
    m: int,
    dates: pd.DatetimeIndex,
    base_px: float,
    daily_drift: float,
    fnd: pd.Timestamp | None = None,
    exp: pd.Timestamp | None = None,
) -> ContractSeries:
    n = len(dates)
    closes = base_px + daily_drift * np.arange(n, dtype=float)
    opens = closes - 0.25
    highs = closes + 0.50
    lows = closes - 0.50
    df = pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": 10000.0,
            "open_interest": 50000.0,
        },
        index=dates,
    )
    return ContractSeries(
        root=root,
        symbol=symbol,
        expiry_year=y,
        expiry_month=m,
        df=df,
        expiration_date=exp,
        first_notice_date=fnd,
    )


def test_parse_contract_symbol_ym_handles_iqfeed_2digit_and_4digit_formats():
    assert parse_contract_symbol_ym("QGCG24") == ("QGC", 2024, 2)
    assert parse_contract_symbol_ym("@ESZ05") == ("ES", 2005, 12)
    assert parse_contract_symbol_ym("CLM2020") == ("CL", 2020, 6)
    assert parse_contract_symbol_ym("EXH26") == ("EX", 2026, 3)


def test_cme_gold_2bd_before_fnd_eliminates_contango_roll_jump():
    """When April GC trades $20 above February GC (pure contango spread, identical daily dollar/pct moves),
    rolling 2 BD before FND must produce ZERO phantom contango jump on roll day and exact OHLC compounding!"""
    cal = pd.bdate_range("2025-01-02", "2025-03-31")
    # Feb 2025 (G25): FND is last business day of Jan 2025 (2025-01-31); 2 BD before FND is 2025-01-29!
    fnd_feb = compute_comex_gc_first_notice_date(2025, 2, cal)
    roll_feb = compute_comex_gc_roll_date_2bd_before_fnd(fnd_feb, cal)
    assert fnd_feb == pd.Timestamp("2025-01-31")
    assert roll_feb == pd.Timestamp("2025-01-29")

    # Feb contract grows +1% per day from 2000; Apr contract is +$40 higher (+2% constant contango ratio = 1.02x) with identical +1% daily return!
    n = len(cal)
    c_feb_px = 2000.0 * (1.01 ** np.arange(n))
    c_apr_px = 1.02 * c_feb_px  # 2% contango gap on every date, exact same +1.0% daily return!
    c_jun_px = 1.04 * c_feb_px

    def _mk_pct_contract(sym: str, ym: tuple[int, int], px: np.ndarray) -> ContractSeries:
        df = pd.DataFrame(
            {
                "open": px * 0.998,
                "high": px * 1.005,
                "low": px * 0.995,
                "close": px,
                "volume": 50000.0,
                "open_interest": 100000.0,
            },
            index=cal,
        )
        return ContractSeries("QGC", sym, ym[0], ym[1], df)

    c_g25 = _mk_pct_contract("QGCG25", (2025, 2), c_feb_px)
    c_j25 = _mk_pct_contract("QGCJ25", (2025, 4), c_apr_px)
    c_m25 = _mk_pct_contract("QGCM25", (2025, 6), c_jun_px)

    res = build_cme_gold_fnd_rolled_series([c_g25, c_j25, c_m25], start_date="2025-01-02", end_date="2025-03-20")
    df = res["df"].set_index("date")
    assert res["roll_count"] == 1
    # Up through 2025-01-29 (roll_date), earned return is on QGCG25; on 2025-01-30, earned return switches to QGCJ25!
    assert df.loc["2025-01-29", "active_contract"] == "QGCG25"
    assert df.loc["2025-01-30", "active_contract"] == "QGCJ25"
    # Verify NO +2% contango spike on 2025-01-30: every single day `i >= 1` has exact +1.0000% return!
    np.testing.assert_allclose(df["r_cc"].iloc[1:].to_numpy(), 0.01, atol=1e-14)
    # Verify ratio-adjusted OHLC reproduces r_cc, r_co, r_oc identically:
    c_adj = df["close"].to_numpy()
    o_adj = df["open"].to_numpy()
    np.testing.assert_allclose(c_adj[1:] / c_adj[:-1] - 1.0, df["r_cc"].iloc[1:].to_numpy(), atol=1e-14)
    np.testing.assert_allclose((1.0 + df["r_co"].iloc[1:]) * (1.0 + df["r_oc"].iloc[1:]) - 1.0, df["r_cc"].iloc[1:], atol=1e-14)


def test_kosch_delivery_avoidance_selects_nearest_contract_at_least_2m_ahead_with_14d_post_coverage():
    """Verify §2.1.1: Observation month Jan 2025 (2025-01) skips Feb 2025 (+1m) and selects Mar 2025 (+2m) ONLY if
    Mar 2025 has >=14 days coverage after Jan 31 (i.e. >= Feb 14); otherwise selects Apr 2025!"""
    dates_full = pd.bdate_range("2025-01-02", "2025-04-30")
    # Feb 2025 (+1m -> ineligible for Jan 2025 because 2 - 1 = 1 < 2):
    c_feb = _make_contract("CL", "CLG25", 2025, 2, dates_full[:25], 70.0, 0.1)
    # Mar 2025 (+2m -> stops trading 2025-02-10, < 14 days after Jan 31 -> must be skipped!):
    c_mar_short = _make_contract("CL", "CLH25", 2025, 3, dates_full[dates_full <= "2025-02-10"], 75.0, 0.2)
    # Apr 2025 (+3m -> trades through Mar 20 -> eligible for Jan 2025!):
    c_apr_ok = _make_contract("CL", "CLJ25", 2025, 4, dates_full[dates_full <= "2025-03-20"], 80.0, 0.5)

    out = build_kosch_delivery_avoidance_monthly_panel(
        {"CL": [c_feb, c_mar_short, c_apr_ok]},
        obs_start_ym="2025-01",
        obs_end_ym="2025-01",
        min_post_month_coverage_days=14,
    )
    assert out["selected_contracts"]["CL"]["2025-01"] == "CLJ25"
    jan_rows = c_apr_ok.df[(c_apr_ok.df.index.year == 2025) & (c_apr_ok.df.index.month == 1)]
    expected_oc = float(jan_rows["close"].iloc[-1] / jan_rows["open"].iloc[0] - 1.0)
    expected_nmoc = float(jan_rows["close"].iloc[-1] / jan_rows["close"].iloc[0] - 1.0)
    assert abs(float(out["R_oc"].loc[pd.Period("2025-01", "M"), "CL"]) - expected_oc) < 1e-15
    assert abs(float(out["R_nmoc"].loc[pd.Period("2025-01", "M"), "CL"]) - expected_nmoc) < 1e-15


def test_backward_panama_series_preserves_exact_daily_deltas_and_avoids_clk20_expiry_week():
    """Verify backward Panama canal stitch:
    1. `panama_close[t] - panama_close[t-1] == dp[t]` across contract rolls (`0` roll jump!),
    2. Rolling 5 BD before May 2020 `CLK20` expiry (`2020-04-21`) exits `CLK20` BEFORE `2020-04-20`'s `-$37.63` print!"""
    cal = pd.bdate_range("2020-03-16", "2020-05-15")
    # CLK20 (May 2020, expires 2020-04-21): crashes to -37.63 on 2020-04-20!
    clk_px = np.full(len(cal), 22.0)
    idx_apr20 = int(cal.get_loc(pd.Timestamp("2020-04-20")))
    clk_px[idx_apr20] = -37.63
    clk_df = pd.DataFrame({"open": clk_px, "high": clk_px + 1, "low": clk_px - 1, "close": clk_px, "volume": 1000.0, "open_interest": 1000.0}, index=cal)
    c_may = ContractSeries("CL", "CLK20", 2020, 5, clk_df, expiration_date=pd.Timestamp("2020-04-21"))

    # CLM20 (June 2020, expires 2020-05-19): stays strictly positive (+25.0 -> +20.43 on Apr 20)!
    clm_px = 26.0 + 0.15 * np.arange(len(cal))
    clm_px[idx_apr20] = 20.43
    clm_df = pd.DataFrame({"open": clm_px - 0.1, "high": clm_px + 0.5, "low": clm_px - 0.5, "close": clm_px, "volume": 5000.0, "open_interest": 8000.0}, index=cal)
    c_jun = ContractSeries("CL", "CLM20", 2020, 6, clm_df, expiration_date=pd.Timestamp("2020-05-19"))

    # CLN20 (July 2020, expires 2020-06-22):
    cln_px = 29.0 + 0.15 * np.arange(len(cal))
    cln_df = pd.DataFrame({"open": cln_px - 0.1, "high": cln_px + 0.5, "low": cln_px - 0.5, "close": cln_px, "volume": 5000.0, "open_interest": 8000.0}, index=cal)
    c_jul = ContractSeries("CL", "CLN20", 2020, 7, cln_df, expiration_date=pd.Timestamp("2020-06-22"))

    res = build_backward_panama_series([c_may, c_jun, c_jul], start_date="2020-03-16", end_date="2020-05-15", roll_days_before_end=5)
    df = res["df"]
    assert res["any_nonpositive_raw_held_close"] is False
    assert df.loc[pd.Timestamp("2020-04-20"), "active_contract"] == "CLM20"
    assert float(df.loc[pd.Timestamp("2020-04-20"), "raw_close"]) == pytest.approx(20.43)
    # Exact backward-Panama difference identity across EVERY bar including both rolls:
    panama_diffs = np.diff(df["panama_close"].to_numpy())
    np.testing.assert_allclose(panama_diffs, df["dp"].iloc[1:].to_numpy(), atol=1e-13)


def test_verify_dtn_archive_manifest_rejects_tampered_and_unpinned_files(tmp_path: Path):
    f1 = tmp_path / "contracts" / "QGC" / "QGCG24.csv"
    f1.parent.mkdir(parents=True)
    f1.write_text("date,open,high,low,close,volume,open_interest\n2024-01-02,2060,2070,2055,2065,100,200\n")
    h1 = sha256_bytes_of_file(f1)
    sums = tmp_path / "SHA256SUMS"
    sums.write_text(f"{h1}  contracts/QGC/QGCG24.csv\n")

    ok = verify_dtn_archive_manifest(tmp_path)
    assert ok["verified_file_count"] == 1

    # Inject an unpinned extra file -> must fail!
    rogue = tmp_path / "contracts" / "QGC" / "ROGUE.csv"
    rogue.write_text("bad\n")
    with pytest.raises(RuntimeError, match="unpinned_extra=1"):
        verify_dtn_archive_manifest(tmp_path)
    rogue.unlink()

    # Tamper bytes -> must fail!
    f1.write_text("tampered\n")
    with pytest.raises(RuntimeError, match="mismatched=1"):
        verify_dtn_archive_manifest(tmp_path)


def test_lane_d_dtn_upgrade_artifacts_strict_rfc8259_zero_raw_leak_and_report_consistency():
    """Verify committed `lane_d_dtn_upgrade_results.json` and `lane_d_dtn_upgrade_report.md`:
    1. Strict RFC 8259 JSON (`NaN`/`Infinity` rejected),
    2. Zero raw price series or per-bar arrays leaked into committed JSON (`PROHIBITED_HOST_PRIVATE_ONLY`),
    3. Exact re-rendering consistency of `render_dtn_upgrade_markdown(payload, phase2_public)`,
    4. Zero OPSEC-banned substrings across new Lane D upgrade files (`chr`-decoded so the literal never enters source)."""
    import json
    from run_lane_d_dtn_upgrade import ARTIFACTS_DIR, ROOT_DIR, render_dtn_upgrade_markdown

    json_path = ARTIFACTS_DIR / "lane_d_dtn_upgrade_results.json"
    md_path = ARTIFACTS_DIR / "lane_d_dtn_upgrade_report.md"
    assert json_path.is_file()
    assert md_path.is_file()

    def _forbid_nonfinite(constant: str):
        raise ValueError(f"Non-RFC8259 constant in JSON: {constant}")

    payload = json.loads(json_path.read_text(), parse_constant=_forbid_nonfinite)
    assert payload["provenance"]["raw_redistribution"] == "PROHIBITED_HOST_PRIVATE_ONLY"
    assert payload["provenance"]["verified_file_count"] == 7085
    assert payload["provenance"]["contract_csv_count"] == 6990
    assert set(payload["papers"].keys()) == {"arXiv:2511.08571v1", "arXiv:2609.12227v1", "arXiv:2501.07135v1"}

    # Ensure no large array (>40 elements) or raw price/return time series leaked anywhere in the JSON tree:
    def _walk_no_series(node: object, path: str = "") -> None:
        if isinstance(node, list):
            assert len(node) <= 40, f"Unexpected long array ({len(node)} items) at {path}"
            for idx, item in enumerate(node):
                _walk_no_series(item, f"{path}[{idx}]")
        elif isinstance(node, dict):
            assert len(node) <= 50, f"Unexpected wide dict ({len(node)} keys) at {path}"
            for k, v in node.items():
                assert k not in {"open", "high", "low", "close", "raw_close", "panama_close"}, f"Raw price key at {path}.{k}"
                _walk_no_series(v, f"{path}.{k}")

    _walk_no_series(payload)

    # Verify Markdown report matches deterministic renderer output byte-for-byte:
    phase2_pub = json.loads((ARTIFACTS_DIR / "cohort_phase2_results.json").read_text())
    expected_md = render_dtn_upgrade_markdown(payload, phase2_pub)
    assert md_path.read_text() == expected_md

    # Verify zero occurrences of OPSEC-banned word across all Lane D DTN files:
    banned = "".join(chr(c) for c in (99, 97, 112, 115, 116, 111, 110, 101))
    for rel in (
        "qfin_audit/dtn_futures_rolls.py",
        "qfin_audit/metrics.py",
        "qfin_audit/lane_d_futures.py",
        "run_lane_d_dtn_upgrade.py",
        "tests/test_dtn_futures_rolls.py",
        "artifacts/lane_d_dtn_upgrade_results.json",
        "artifacts/lane_d_dtn_upgrade_report.md",
    ):
        txt = (ROOT_DIR / rel).read_text().lower()
        assert banned not in txt, f"Banned substring found in {rel}"

    # Verify R7, R8, R11 gate & report invariants on committed aggregate artifacts:
    p13 = payload["papers"]["arXiv:2511.08571v1"]
    p14 = payload["papers"]["arXiv:2609.12227v1"]
    p15 = payload["papers"]["arXiv:2501.07135v1"]

    # R11: Rule 706.C + Chapter 113 citation & calendar proxy disclosure:
    assert "706.C" in p13["dtn_fidelity"]
    assert "Chapter 113" in p13["dtn_fidelity"]

    # R8: Paper #14 G3 is clean 8.6bps pass-through (`G3 == G1` apart from label), with 10bps cost sensitivity separate:
    assert {k: v for k, v in p14["G3"].items() if k != "label"} == {k: v for k, v in p14["G1"].items() if k != "label"}
    assert "cost_only_10bps_in_sample_sensitivity" in p14

    # R3: Paper #14 G2 MOC freezes G1 OC policy choices (identical active fraction & turnover when quotes are complete):
    assert p14["G2"]["moc"]["gross_leverage_mean"] == pytest.approx(p14["G1"]["gross_leverage_mean"], abs=1e-12)
    assert p14["G2"]["moc"]["ann_turnover"] == pytest.approx(p14["G1"]["ann_turnover"], abs=1e-12)

    # R7: Paper #15 3bps unscaled G1 equals G2 MOC except label (same close_lag2 clock), and report avoids categorical overclaims:
    assert {k: v for k, v in p15["G1_apples_to_apples_3bps_unscaled"].items() if k != "label"} == {
        k: v for k, v in p15["G2"]["moc"].items() if k != "label"
    }
    md_low = expected_md.lower()
    for bad_phrase in ("false positive", "false negative", "nails `t+0` lookahead", "yahoo's fake"):
        assert bad_phrase not in md_low


def test_r1_root_specific_brent_and_canonical_index_lifecycle_schedules():
    """R1 consumer-visible regression:
    1. Canonical `FESX`, `FDAX`, `CAC40` roots match vendor aliases `EX`, `GX`, `MT` identically on 3rd-Friday index rolls
       (`first_day_earning_June_contract == 2024-03-11`, NOT `2024-02-23`).
    2. ICE Brent (`BZ`/`EB`) without explicit `expiration_date` metadata uses the ICE `M - 2` last-business-day schedule
       (`July 2026 -> 2026-05-29`), preserving all June 2026 sessions with zero missing-session flat deltas!"""
    cal_idx = pd.bdate_range("2024-02-01", "2024-03-29")
    for canon, alias in (("FESX", "EX"), ("FDAX", "GX"), ("CAC40", "MT")):
        res_pair = {}
        for rt in (canon, alias):
            cs = []
            for mth, base, slope in ((3, 100.0, 0.1), (6, 120.0, 0.2)):
                c_px = base + slope * np.arange(len(cal_idx))
                df = pd.DataFrame(
                    {"open": c_px - 0.03, "high": c_px + 0.1, "low": c_px - 0.1, "close": c_px, "volume": 1000.0, "open_interest": 5000.0},
                    index=cal_idx,
                )
                cs.append(ContractSeries(rt, f"{rt}-{mth}", 2024, mth, df))
            out = build_backward_panama_series(cs, start_date="2024-02-01", end_date="2024-03-29", roll_days_before_end=5)
            df_o = out["df"]
            res_pair[rt] = str(df_o.index[df_o["active_contract"] == f"{rt}-6"][0].date())
        assert res_pair[canon] == "2024-03-11"
        assert res_pair[alias] == "2024-03-11"

    cal_bz = pd.bdate_range("2026-04-01", "2026-06-30")
    exp_map = {7: pd.Timestamp("2026-05-29"), 8: pd.Timestamp("2026-06-30"), 9: pd.Timestamp("2026-07-31")}
    for with_exp in (False, True):
        cs_bz = []
        for mth in (7, 8, 9):
            dts = cal_bz[cal_bz <= exp_map[mth]]
            px = 50.0 + mth + np.arange(len(dts)) * (0.1 + mth / 100.0)
            df = pd.DataFrame(
                {"open": px - 0.01, "high": px + 0.1, "low": px - 0.1, "close": px, "volume": 5000.0, "open_interest": 8000.0},
                index=dts,
            )
            cs_bz.append(ContractSeries("BZ", f"EB-{mth}", 2026, mth, df, expiration_date=exp_map[mth] if with_exp else None))
        out_bz = build_backward_panama_series(cs_bz, start_date="2026-04-01", end_date="2026-06-30", roll_days_before_end=12)
        f_bz = out_bz["df"]
        missing_june = [d for d in cal_bz[cal_bz >= "2026-06-01"] if d not in f_bz.index]
        assert len(missing_june) == 0
        runner_delta = f_bz["panama_close"].reindex(cal_bz).ffill().diff().fillna(0.0)
        assert float(runner_delta.loc["2026-06-05"]) == pytest.approx(0.18, abs=1e-12)


def test_r2_paper15_close_lag2_execution_fill_price_and_fx_alignment():
    """R2 consumer-visible regression:
    Execute the actual `_eval_book` AST from `run_lane_d_dtn_upgrade.py` and verify `close_lag2` prices
    `dX[t] = |X[t-1] - X[t-2]|` at `Close[t]` and `FX[t]` (not stale `Close[t-1]` / `FX[t-1]`)!"""
    import ast
    import math
    import run_lane_d_dtn_upgrade as runner
    from qfin_audit.metrics import compute_metrics

    src_path = Path(runner.__file__)
    tree = ast.parse(src_path.read_text(), filename=str(src_path))
    outer = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_paper15_dtn_network_momentum_audit")
    kernel = next(n for n in outer.body if isinstance(n, ast.FunctionDef) and n.name == "_eval_book")
    mod = ast.Module(body=[kernel], type_ignores=[])

    T = 4
    cal = pd.bdate_range("2024-01-02", periods=T)
    S = np.full((6, T, 1), 0.5)
    lam = math.sqrt(2.0)
    c_lam = (1.0 + 2.0 * (lam ** 2)) ** 0.75
    K = c_lam * 0.5 * math.exp(-0.5 * (lam ** 2) * (0.5 ** 2)) * 0.10 / math.sqrt(252.0)

    for prices, fx, cost_mode in (
        ([100.0, 200.0, 200.0, 200.0], [1.0, 1.0, 1.0, 1.0], "3bps"),
        ([100.0, 100.0, 100.0, 100.0], [1.0, 2.0, 2.0, 2.0], "0.5tick"),
        ([100.0, 100.0, 100.0, 100.0], [1.0, 1.0, 1.0, 1.0], "3bps"),
    ):
        px = np.asarray(prices, dtype=float)[:, None]
        E = np.asarray(fx, dtype=float)[:, None]
        env = dict(
            np=np, pd=pd, math=math, compute_metrics=compute_metrics,
            cal=cal, elig=np.ones((T, 1), dtype=bool), c_lam=c_lam, lam=lam,
            F_mat=np.ones((T, 1)), E_mat=E, sig22_mat=np.ones((T, 1)),
            dp_mat=np.vstack([np.zeros((1, 1)), np.diff(px, axis=0)]),
            dp_co_mat=np.zeros((T, 1)), dp_oc_mat=np.zeros((T, 1)),
            raw_px_mat=px, raw_open_mat=px, tick_local_mat=np.full((T, 1), 0.01),
        )
        exec(compile(mod, str(src_path), "exec"), env)
        actual = env["_eval_book"](S, slice(None), cost_mode=cost_mode, port_vol_scale_10pct=False, exec_clock="close_lag2")
        lots = K / E
        l1 = np.roll(lots, 1, axis=0); l1[:1] = 0.0
        l2 = np.roll(lots, 2, axis=0); l2[:2] = 0.0
        dX = np.abs(l1 - l2)
        gross = (l2 * env["dp_mat"] * E).sum(axis=1)
        correct_cost = ((dX * px * E).sum(axis=1) * 3.0 / 10000.0) if cost_mode == "3bps" else (dX * 0.5 * 0.01 * E).sum(axis=1)
        expected = float(np.prod(1.0 + gross - correct_cost) - 1.0)
        assert actual.total_return == pytest.approx(expected, abs=1e-15)


def test_r3_r4_r5_paper14_frozen_clock_volume1000_and_boundary_preservation(tmp_path: Path):
    """R3, R4, R5 consumer-visible regressions:
    1. R3: `_evaluate_kosch_frozen_choices_on_panel` freezes G1 `R_oc` policy (`A`) when evaluating `R_nmoc` (`-4.165%`),
       never refitting DVR on `R_nmoc` (`B`, `+6.816%`).
    2. R4: `build_kosch_delivery_avoidance_monthly_panel` enforces `min_avg_volume=1000.0`, skipping 10-volume `CLH25` (`+10%`)
       and selecting 2000-volume `CLJ25` (`+20%`).
    3. R5: `_load_contracts_for_root` + `build_kosch_delivery_avoidance_monthly_panel` retain Day-1 `2025-01-02`
       when `Open=100, Close=0, EndClose=120`, preserving `+20%` `R_oc` MOO while marking `R_nmoc` MOC `NaN` (`unavailable`)."""
    from qfin_audit.lane_d_futures import _eval_kosch_panel
    from run_lane_d_dtn_upgrade import _evaluate_kosch_frozen_choices_on_panel, _load_contracts_for_root

    # R3:
    months = pd.period_range("2006-01", "2016-01", freq="M")
    rng = np.random.default_rng(20261202)
    oc = pd.DataFrame(rng.normal(0.0, 0.002, (len(months), 2)), index=months, columns=["A", "B"])
    moc = oc.copy()
    jan = months.month == 1
    oc.loc[jan, "A"] += 0.20
    oc.loc[jan, "B"] += 0.10
    moc.loc[jan, "A"] -= 0.05
    moc.loc[jan, "B"] += 0.15
    oc.iloc[-1] = [0.02, -0.03]
    moc.iloc[-1] = [-0.04, 0.07]
    open_run = _eval_kosch_panel(oc)
    choices = open_run["dvr_long_choices"]
    assert choices[-1] == "A"
    ret_frozen_moc, _, _ = _evaluate_kosch_frozen_choices_on_panel(choices, moc, one_way_bps=8.6)
    expected_frozen_moc = (1.0 + float(moc.iloc[-1]["A"])) * ((1.0 - 8.6 / 10000.0) ** 2) - 1.0
    assert float(ret_frozen_moc.iloc[-1]) == pytest.approx(expected_frozen_moc, abs=1e-15)

    # R4:
    dts = pd.bdate_range("2025-01-02", "2025-02-14")
    def _mk_seas_c(sym: str, mth: int, vol: float, gain: float) -> ContractSeries:
        j_mask = dts.month == 1
        px = np.full(len(dts), 100.0 * (1.0 + gain))
        px[j_mask] = np.linspace(100.0, 100.0 * (1.0 + gain), int(j_mask.sum()))
        return ContractSeries("CL", sym, 2025, mth, pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "volume": vol, "open_interest": 5000.0}, index=dts))

    near_low_vol = _mk_seas_c("CLH25", 3, 10.0, 0.10)
    far_ok_vol = _mk_seas_c("CLJ25", 4, 2000.0, 0.20)
    pan_vol = build_kosch_delivery_avoidance_monthly_panel({"CL": [near_low_vol, far_ok_vol]}, obs_start_ym="2025-01", obs_end_ym="2025-01")
    assert pan_vol["selected_contracts"]["CL"]["2025-01"] == "CLJ25"
    assert float(pan_vol["R_oc"].iloc[0, 0]) == pytest.approx(0.20, abs=1e-15)

    # R5:
    df_bnd = _mk_seas_c("CLH25", 3, 2000.0, 0.20).df.copy()
    df_bnd.loc[dts[0], ["open", "high", "low", "close"]] = [100.0, 100.0, 0.0, 0.0]
    df_bnd.loc[dts[1]:, ["open", "high", "low", "close"]] = [120.0, 120.0, 120.0, 120.0]
    df_bnd.rename_axis("date").reset_index().to_csv(tmp_path / "bnd.csv", index=False)
    meta_bnd = pd.DataFrame([{"root": "CL", "contract_month": 3, "contract_year": 2025, "contract_symbol": "CLH25", "csv_path": "bnd.csv"}])
    loaded_bnd = _load_contracts_for_root(tmp_path, meta_bnd, "CL", active_months_only=False, strictly_positive_ohlc=True)
    assert str(loaded_bnd[0].df.index[0].date()) == "2025-01-02"
    pan_bnd = build_kosch_delivery_avoidance_monthly_panel({"CL": loaded_bnd}, obs_start_ym="2025-01", obs_end_ym="2025-01")
    assert float(pan_bnd["R_oc"].iloc[0, 0]) == pytest.approx(0.20, abs=1e-15)
    assert np.isnan(float(pan_bnd["R_nmoc"].iloc[0, 0]))


def test_r6_r9_r10_paper13_gold_ohlcv_roll_sensitivity_stop_symmetry_and_fill_capacity():
    """R6, R9, R10 consumer-visible regressions:
    1. R6: Zero-roll 1-contract control (`QGCG28` over `2004..2015`) produces 100% identical OHLCV, weights, and daily returns
       between `roll_bdays_before_fnd=2` and `roll_bdays_before_fnd=5` (`0` target difference days, `0.0` return delta).
    2. R9: `same_close_t0` stop symmetry — an already-open `20%` position facing a `-20%` stop-day return earns `-0.04`
       (matching fresh-entry `-0.04`) and exits at `Close[t]` (`w[t+1] == 0.0`), with zero retroactive backdated exit.
    3. R10: `compute_gold_close_lag2_participation_diagnostics` prices `close_lag2` turnover on row `t` at `Close[t-1]`
       (`q/ADV20 == 500.0` on a `100 -> 1000` jump, NOT `50.0`) and accounts for outgoing+incoming legs on roll days."""
    from qfin_audit.lane_d_futures import (
        _apply_f2f_execution_and_impact,
        _build_gold_f2f_series,
        _run_gold_f2f_trade_state_machine,
    )
    from run_lane_d_dtn_upgrade import compute_gold_close_lag2_participation_diagnostics

    # R6:
    cal = pd.bdate_range("2004-01-02", "2015-06-30")
    x = np.arange(len(cal))
    c_px = 1000.0 * np.exp(0.00025 * x + 0.01 * np.sin(x / 11.0))
    o_px = c_px * 0.9995
    frame = pd.DataFrame({"open": o_px, "high": c_px + 20.0, "low": o_px - 20.0, "close": c_px, "volume": 20000.0, "open_interest": 50000.0}, index=cal)
    cs1 = [ContractSeries("GC", "QGCG28", 2028, 2, frame)]
    r2 = build_cme_gold_fnd_rolled_series(cs1, start_date="2004-01-02", end_date="2015-06-30", roll_bdays_before_fnd=2)
    r5 = build_cme_gold_fnd_rolled_series(cs1, start_date="2004-01-02", end_date="2015-06-30", roll_bdays_before_fnd=5)
    assert r2["roll_count"] == r5["roll_count"] == 0
    df2 = r2["df"][["date", "open", "high", "low", "close", "volume"]]
    df5 = r5["df"][["date", "open", "high", "low", "close", "volume"]]
    pd.testing.assert_frame_equal(df2, df5)
    net2, _, w2, _ = _build_gold_f2f_series(df2, exec_mode="close_lag2_clarification", flat_carry_after=None)
    net5, _, w5, _ = _build_gold_f2f_series(df5, exec_mode="close_lag2_clarification", flat_carry_after=None)
    assert int((w2 - w5).abs().gt(1e-15).sum()) == 0
    assert float((net2 - net5).abs().max()) == 0.0

    # R9:
    idx4 = pd.bdate_range("2025-01-06", periods=4)
    O4 = np.array([100.0, 100.0, 100.0, 80.0])
    H4 = np.array([101.0, 101.0, 101.0, 81.0])
    L4 = np.array([99.0, 99.0, 80.0, 79.0])
    C4 = np.array([100.0, 100.0, 80.0, 80.0])
    r4 = pd.Series([0.0, 0.0, -0.20, 0.0], index=idx4)
    z4 = pd.Series(0.0, index=idx4)

    w_exist = _run_gold_f2f_trade_state_machine(
        np.array([0.50, 0.60, 0.60, 0.50]), np.array([0.0, 1.0, 1.0, 0.0]), np.array([0.0, 1.0, 1.0, 0.0]),
        O4, H4, L4, C4, np.full(4, 10.0), np.ones(4), start_idx=1, end_idx=4, exec_mode="same_close_t0",
    )
    w_fresh = _run_gold_f2f_trade_state_machine(
        np.array([0.50, 0.50, 0.60, 0.50]), np.array([0.0, 0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0, 0.0]),
        O4, H4, L4, C4, np.full(4, 10.0), np.ones(4), start_idx=1, end_idx=4, exec_mode="same_close_t0",
    )
    net_exist, _ = _apply_f2f_execution_and_impact(pd.Series(w_exist, index=idx4), r4, z4, z4, pd.Series(0.01, index=idx4), "same_close_t0", 0.0, 0.0)
    net_fresh, _ = _apply_f2f_execution_and_impact(pd.Series(w_fresh, index=idx4), r4, z4, z4, pd.Series(0.01, index=idx4), "same_close_t0", 0.0, 0.0)
    assert float(net_exist.iloc[2]) == pytest.approx(-0.04, abs=1e-14)
    assert float(net_fresh.iloc[2]) == pytest.approx(-0.04, abs=1e-14)
    assert float(w_exist[3]) == 0.0 and float(w_fresh[3]) == 0.0

    # R10:
    cal22 = pd.bdate_range("2025-01-06", periods=22)
    w22 = pd.Series([0.0] * 10 + [0.5] * 12, index=cal22)
    raw22 = pd.Series([100.0] * 12 + [1000.0] * 10, index=cal22)
    rcc22 = raw22.pct_change().fillna(0.0)
    z22 = pd.Series(0.0, index=cal22)
    _, turn22 = _apply_f2f_execution_and_impact(w22, rcc22, rcc22, z22, pd.Series(0.01, index=cal22), "close_lag2_clarification", 0.0, 0.0)
    rolled_syn = pd.DataFrame(
        {
            "date": cal22.strftime("%Y-%m-%d"),
            "raw_close": raw22.to_numpy(),
            "volume": np.full(22, 100.0),
        }
    )
    cap = compute_gold_close_lag2_participation_diagnostics(rolled_syn, w22, turn22, slice(cal22[12], cal22[12]), aum_usd=1e9, contract_oz=100.0)
    assert cap["trade_days_count"] == 1
    assert cap["median_q_over_adv20_on_trade_days"] == pytest.approx(500.0, abs=1e-12)


def test_cst5cr5_17_7_historical_brent_yearend_and_ice_softs_lifecycle():
    """Consumer-visible R1 boundary regressions:
    1. Historical ICE Brent (`<= 2016-02`, Rule M.1(a)): `Jan 2016 -> 2015-12-16`, `Feb 2016 -> 2016-01-14`,
       with 0 discrepancy days between no-metadata production path and explicit official ICE expiry controls.
    2. Post-Mar-2016 ICE Brent year-end exception (Rule M.1(b)(ii)): `Feb 2017 -> 2016-12-29` (not `2016-12-30`),
       with 0 discrepancy days against explicit official expiry controls.
    3. Product-specific ICE Softs FNDs (`KC` 7 BD before 1st BD of `M`; `CC` 10 BD before 6th BD of `M`;
       `CT` 5 BD before 1st BD of `M`; `OJ` 1st BD of `M`), with 0 discrepancy days against explicit product-FND controls."""
    from qfin_audit.dtn_futures_rolls import compute_contract_lifecycle_anchor_date

    cal_bz = pd.bdate_range("2015-10-01", "2017-02-28")
    for yr, mth, official in (
        (2016, 1, "2015-12-16"),
        (2016, 2, "2016-01-14"),
        (2016, 3, "2016-01-29"),
        (2017, 2, "2016-12-29"),
    ):
        assert compute_contract_lifecycle_anchor_date("BZ", yr, mth, cal_bz) == pd.Timestamp(official)

    def _run_panama(root: str, cal: pd.DatetimeIndex, specs: list[tuple[int, int, str, float, float, str | None]], with_meta: bool) -> pd.DataFrame:
        cs = []
        for yr, mth, exp_s, base, slope, fnd_s in specs:
            dts = cal[cal <= pd.Timestamp(exp_s)]
            px = base + slope * np.arange(len(dts))
            df = pd.DataFrame(
                {"open": px - 0.01, "high": px + 0.1, "low": px - 0.1, "close": px, "volume": 5000.0, "open_interest": 8000.0},
                index=dts,
            )
            cs.append(
                ContractSeries(
                    root, f"{root}-{yr}{mth:02d}", yr, mth, df,
                    expiration_date=pd.Timestamp(exp_s) if with_meta else None,
                    first_notice_date=pd.Timestamp(fnd_s) if (with_meta and fnd_s) else None,
                )
            )
        return build_backward_panama_series(
            cs, start_date=str(cal[0].date()), end_date=str(cal[-1].date()), roll_days_before_end=12 if root == "BZ" else 5
        )["df"]

    cal_hist = pd.bdate_range("2015-10-01", "2016-02-29")
    specs_hist = [
        (2016, 1, "2015-12-16", 60.0, 0.10, None),
        (2016, 2, "2016-01-14", 65.0, 0.20, None),
        (2016, 3, "2016-01-29", 70.0, 0.30, None),
        (2016, 4, "2016-02-29", 75.0, 0.40, None),
        (2016, 5, "2016-03-31", 80.0, 0.50, None),
    ]
    pd.testing.assert_frame_equal(_run_panama("BZ", cal_hist, specs_hist, False), _run_panama("BZ", cal_hist, specs_hist, True))

    cal_ye = pd.bdate_range("2016-11-01", "2017-01-31")
    specs_ye = [
        (2017, 2, "2016-12-29", 60.0, 0.10, None),
        (2017, 3, "2017-01-31", 65.0, 0.20, None),
        (2017, 4, "2017-02-28", 70.0, 0.30, None),
    ]
    pd.testing.assert_frame_equal(_run_panama("BZ", cal_ye, specs_ye, False), _run_panama("BZ", cal_ye, specs_ye, True))

    cal_soft = pd.bdate_range("2026-01-02", "2026-05-29")
    assert compute_contract_lifecycle_anchor_date("KC", 2026, 3, cal_soft) == pd.Timestamp("2026-02-19")
    assert compute_contract_lifecycle_anchor_date("CC", 2026, 3, cal_soft) == pd.Timestamp("2026-02-23")
    for root in ("KC", "CC"):
        specs_s = []
        for mth, base, slope in ((3, 100.0, 0.10), (5, 120.0, 0.20), (7, 140.0, 0.30)):
            m_start = pd.Timestamp(2026, mth, 1)
            bds = pd.bdate_range(m_start, m_start + pd.offsets.MonthEnd(0))
            p_fnd = (bds[0] - pd.offsets.BDay(7)) if root == "KC" else (bds[5] - pd.offsets.BDay(10))
            specs_s.append((2026, mth, f"2026-{mth:02d}-20", base, slope, str(p_fnd.date())))
        pd.testing.assert_frame_equal(_run_panama(root, cal_soft, specs_s, False), _run_panama(root, cal_soft, specs_s, True))


def test_cst5cr5_17_7_literal_zero_stub_never_deletes_missing_boundaries(tmp_path: Path):
    """Consumer-visible R5 missing-boundary regressions:
    `_load_contracts_for_root` + `build_kosch_delivery_avoidance_monthly_panel` must NEVER coerce `NaN` OHLC/volume
    into literal-zero vendor stubs:
    - All-missing OHLC + 0 volume, mixed missing/zero OHLC + 0 volume, all-missing OHLC + missing volume, and
      literal-zero OHLC + positive volume ALL retain `2025-01-02` and yield `NaN` (`unavailable`) `R_oc`/`R_nmoc`.
    - Only a true literal `[0.0, 0.0, 0.0, 0.0, vol=0.0]` non-trading stub is stripped (`+20%` from `2025-01-03`)."""
    from run_lane_d_dtn_upgrade import _load_contracts_for_root

    dts = pd.DatetimeIndex(["2025-01-02", "2025-01-03", "2025-01-31", "2025-02-14"])
    for label, quotes, vol, should_retain in (
        ("all_missing_ohlc_zero_volume", [np.nan, np.nan, np.nan, np.nan], 0.0, True),
        ("mixed_missing_and_zero_zero_volume", [np.nan, 0.0, 0.0, np.nan], 0.0, True),
        ("all_missing_ohlc_missing_volume", [np.nan, np.nan, np.nan, np.nan], np.nan, True),
        ("literal_all_zero_vendor_stub", [0.0, 0.0, 0.0, 0.0], 0.0, False),
        ("literal_zero_ohlc_positive_volume", [0.0, 0.0, 0.0, 0.0], 2000.0, True),
    ):
        frame = pd.DataFrame(
            [
                [*quotes, vol, 5000.0],
                [100.0, 101.0, 99.0, 100.0, 2000.0, 5000.0],
                [120.0, 121.0, 119.0, 120.0, 2000.0, 5000.0],
                [120.0, 121.0, 119.0, 120.0, 2000.0, 5000.0],
            ],
            columns=["open", "high", "low", "close", "volume", "open_interest"],
            index=dts,
        )
        csv_p = tmp_path / f"{label}.csv"
        frame.rename_axis("date").reset_index().to_csv(csv_p, index=False)
        meta = pd.DataFrame([{"root": "CL", "contract_month": 3, "contract_year": 2025, "contract_symbol": "CLH25", "csv_path": csv_p.name}])
        loaded = _load_contracts_for_root(tmp_path, meta, "CL", active_months_only=False, strictly_positive_ohlc=False)
        retained = loaded[0].df.index[0] == dts[0]
        assert retained is should_retain, f"Mismatch on {label}"
        out = build_kosch_delivery_avoidance_monthly_panel({"CL": loaded}, obs_start_ym="2025-01", obs_end_ym="2025-01")
        oc_v = float(out["R_oc"].iloc[0, 0])
        moc_v = float(out["R_nmoc"].iloc[0, 0])
        if should_retain:
            assert np.isnan(oc_v) and np.isnan(moc_v), f"Expected NaN on {label}"
        else:
            assert oc_v == pytest.approx(0.20, abs=1e-14) and moc_v == pytest.approx(0.20, abs=1e-14)


def test_cst5cr5_17_7_capacity_drifted_roll_inventory_and_contract_own_adv():
    """Consumer-visible R10 capacity regressions:
    1. Roll-day outgoing leg liquidates actual drifted pre-trade inventory (`0.5` target + `+100%` bar -> `2/3` actual
       weight -> `65.33333333333333` total two-leg `Q / ADV20`, NOT `57.0` prior-target proxy).
    2. Short-history incoming contract (`4 < 5` volume bars -> `fill_adv20_prev = NaN`) is NEVER silently filled from
       outgoing/stitched ADV (`roll_inclusive_median == None`, `missing_own_adv_trade_or_roll_days_count == 1`)."""
    from qfin_audit.lane_d_futures import _apply_f2f_execution_and_impact
    from run_lane_d_dtn_upgrade import compute_gold_close_lag2_participation_diagnostics

    # 1. Drifted pre-trade roll inventory:
    cal = pd.bdate_range("2025-01-02", periods=25)
    w = pd.Series(0.0, index=cal)
    w.iloc[18:20] = 0.5
    w.iloc[20:] = 0.8
    rcc = pd.Series(0.0, index=cal)
    rcc.iloc[21] = 1.0
    z = pd.Series(0.0, index=cal)
    _, turn = _apply_f2f_execution_and_impact(w, rcc, rcc, z, pd.Series(0.01, index=cal), "close_lag2_clarification", 0.0, 0.0)
    turn = turn.reindex(cal)
    raw = np.full(len(cal), 100.0)
    raw[21] = 200.0
    raw[22:] = 250.0
    fill = np.roll(raw, 1)
    fill[0] = raw[0]
    fill[22] = 250.0
    roll = np.zeros(len(cal), dtype=bool)
    roll[22] = True
    out_c = np.full(len(cal), np.nan)
    out_c[22] = 200.0
    adv = np.full(len(cal), 1000.0)
    rolled = pd.DataFrame(
        {
            "date": cal.strftime("%Y-%m-%d"),
            "raw_close": raw,
            "volume": adv,
            "fill_close_prev": fill,
            "fill_adv20_prev": adv,
            "roll_at_prev_close": roll,
            "outgoing_close_prev": out_c,
            "outgoing_adv20_prev": adv,
        }
    )
    cap = compute_gold_close_lag2_participation_diagnostics(rolled, w, turn, slice(cal[22], cal[22]))
    expected_drift_part = ((2.0 / 3.0) * 1e9) / (200.0 * 100.0 * 1000.0) + (0.8 * 1e9) / (250.0 * 100.0 * 1000.0)
    assert cap["roll_inclusive_median_q_over_adv20_on_trade_or_roll_days"] == pytest.approx(expected_drift_part, abs=1e-12)

    # 2. Short-history incoming contract (<5 bars -> NaN own ADV, zero silent cross-contract fallback):
    cal2 = pd.bdate_range("2025-01-02", "2025-02-07")
    cut = pd.Timestamp("2025-01-29")
    inc_dates = cal2[cal2 <= cut][-4:].append(cal2[cal2 > cut])
    def _mk_gc(dts: pd.DatetimeIndex, px: float, vol: float) -> pd.DataFrame:
        return pd.DataFrame({"open": px, "high": px + 0.1, "low": px - 0.1, "close": px, "volume": vol, "open_interest": 5000.0}, index=dts)

    cs2 = [ContractSeries("GC", "GC-Feb", 2025, 2, _mk_gc(cal2, 100.0, 100.0)), ContractSeries("GC", "GC-Apr", 2025, 4, _mk_gc(inc_dates, 200.0, 1000.0))]
    rolled2 = build_cme_gold_fnd_rolled_series(cs2, start_date="2025-01-02", end_date="2025-02-07")["df"]
    idx2 = pd.DatetimeIndex(pd.to_datetime(rolled2["date"]))
    pos = int(np.flatnonzero(rolled2["roll_at_prev_close"].to_numpy(dtype=bool))[0])
    dt = idx2[pos]
    assert np.isnan(float(rolled2["fill_adv20_prev"].iloc[pos]))
    cap2 = compute_gold_close_lag2_participation_diagnostics(rolled2, pd.Series(0.5, index=idx2), pd.Series(0.0, index=idx2), slice(dt, dt))
    assert cap2["roll_inclusive_median_q_over_adv20_on_trade_or_roll_days"] is None
    assert cap2["missing_own_adv_trade_or_roll_days_count"] == 1


def test_cst5cr5_17_7_missing_prints_never_execute_stale_fills_and_prefix_invariance():
    """R1-C & R1-D consumer-visible regressions:
    1. R1-C (Missing-print execution): When front `GC-Feb25` stops printing after `2025-01-20` while `GC-Apr25` trades
       throughout and roll cutoff is `2025-01-24`:
       - `2025-01-21..2025-01-23` are omitted from `f.index`, and `2025-01-24` emits `observed_close=False` with `raw_close=NaN`
         (never copying `2025-01-20`'s stale `116.5` quote into `raw_close` or `raw_open`).
       - Actual runner reindex (`no ffill on raw_close/raw_open`) + AST-compiled `_eval_book` preserve carried holiday inventory
         (`gross_leverage_mean > 0`) on BOTH `2025-01-21` and `2025-01-24` with **zero** turnover (`0.0`) and **zero** fee (`0.0`),
         deferring execution until `2025-01-27` when `GC-Apr25` prints an observed quote (`ann_turnover > 0`).
    2. R1-D (Prefix invariance): Appending future row `2025-02-03` to unchanged `2025-01-02..2025-01-15` histories leaves
       `compute_contract_lifecycle_anchor_date('GC', 2025, 2, ...)` equal to `2025-01-31` and leaves every `2025-01-02..2025-01-15`
       earned contract and `dp` 100% unchanged!"""
    import ast
    import math
    import run_lane_d_dtn_upgrade as runner
    from qfin_audit.dtn_futures_rolls import compute_contract_lifecycle_anchor_date
    from qfin_audit.metrics import compute_metrics

    def _mk(dates: pd.DatetimeIndex, base: float, slope: float) -> pd.DataFrame:
        p = base + slope * np.arange(len(dates), dtype=float)
        return pd.DataFrame(
            {"open": p - 0.01, "high": p + 0.1, "low": p - 0.1, "close": p, "volume": 5000.0, "open_interest": 8000.0},
            index=dates,
        )

    cal = pd.bdate_range("2024-06-03", "2025-02-07")
    front = ContractSeries("GC", "GC-Feb25", 2025, 2, _mk(cal[cal <= "2025-01-20"], 100.0, 0.1))
    next_c = ContractSeries("GC", "GC-Apr25", 2025, 4, _mk(cal, 120.0, 0.2))
    out = build_backward_panama_series([front, next_c], start_date=str(cal[0].date()), end_date=str(cal[-1].date()), roll_days_before_end=5)
    f = out["df"]
    assert out["unquoted_earned_rows_count"] == 1
    assert bool(f.loc["2025-01-24", "observed_close"]) is False
    assert np.isnan(float(f.loc["2025-01-24", "raw_close"]))
    assert np.isnan(float(f.loc["2025-01-24", "raw_open"]))
    np.testing.assert_allclose(f["panama_close"].diff().iloc[1:].to_numpy(), f["dp"].iloc[1:].to_numpy(), atol=1e-13)

    # Exact runner alignment (no ffill on raw_close / raw_open):
    p_s = f["panama_close"].reindex(cal).ffill()
    raw_c = f["raw_close"].reindex(cal)
    raw_o = f["raw_open"].reindex(cal)
    obs_c = raw_c.notna() & np.isfinite(raw_c) & (raw_c > 0.0)
    dp = p_s.diff().fillna(0.0)
    fv = int(cal.get_loc(raw_c.first_valid_index()))
    sig = dp.iloc[fv + 1 :].ewm(span=22, min_periods=10, adjust=False).std().clip(lower=1e-6).reindex(cal).ffill()
    elig = (np.arange(len(cal)) >= fv + 132) & np.isfinite(sig.to_numpy()) & obs_c.to_numpy()
    assert not bool(elig[cal.get_loc(pd.Timestamp("2025-01-21"))])
    assert not bool(elig[cal.get_loc(pd.Timestamp("2025-01-24"))])

    src_path = Path(runner.__file__)
    outer = next(n for n in ast.parse(src_path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "run_paper15_dtn_network_momentum_audit")
    kernel = next(n for n in outer.body if isinstance(n, ast.FunctionDef) and n.name == "_eval_book")
    lam = math.sqrt(2.0)
    c_lam = (1.0 + 2.0 * (lam ** 2)) ** 0.75
    T = len(cal)
    S = np.full((6, T, 1), 0.5)
    S[:, cal.get_loc(pd.Timestamp("2025-01-20")), :] = 1.5
    S[:, cal.get_loc(pd.Timestamp("2025-01-23")), :] = 1.5
    env = dict(
        np=np, pd=pd, math=math, compute_metrics=compute_metrics,
        cal=cal, elig=elig[:, None], c_lam=c_lam, lam=lam,
        F_mat=np.ones((T, 1)), E_mat=np.ones((T, 1)), sig22_mat=np.ones((T, 1)),
        dp_mat=dp.to_numpy()[:, None], dp_co_mat=np.zeros((T, 1)), dp_oc_mat=np.zeros((T, 1)),
        raw_px_mat=raw_c.to_numpy()[:, None], raw_open_mat=raw_o.to_numpy()[:, None], tick_local_mat=np.full((T, 1), 0.01),
    )
    exec(compile(ast.Module(body=[kernel], type_ignores=[]), str(src_path), "exec"), env)

    for unquoted_day in ("2025-01-21", "2025-01-24"):
        dt = pd.Timestamp(unquoted_day)
        m_close = env["_eval_book"](S, slice(dt, dt), cost_mode="3bps", port_vol_scale_10pct=False, exec_clock="close_lag2")
        m_open = env["_eval_book"](S, slice(dt, dt), cost_mode="3bps", port_vol_scale_10pct=False, exec_clock="next_open")
        assert m_close.ann_turnover == 0.0
        assert m_close.total_return == 0.0
        assert m_close.gross_leverage_mean > 0.0  # Carried holiday inventory preserved!
        assert m_open.ann_turnover == 0.0
        assert m_open.total_return == 0.0
        assert m_open.gross_leverage_mean > 0.0

    # Once GC-Apr25 prints an observed quote on 2025-01-27, the queued target change executes cleanly at the real quote:
    dt_exec = pd.Timestamp("2025-01-27")
    m_exec = env["_eval_book"](S, slice(dt_exec, dt_exec), cost_mode="3bps", port_vol_scale_10pct=False, exec_clock="close_lag2")
    assert m_exec.ann_turnover > 0.0

    # R1-D: Prefix invariance when appending future archive row 2025-02-03:
    partial = pd.bdate_range("2025-01-02", "2025-01-15")
    future = partial.append(pd.DatetimeIndex(["2025-02-03"]))
    assert compute_contract_lifecycle_anchor_date("GC", 2025, 2, partial) == pd.Timestamp("2025-01-31")
    assert compute_contract_lifecycle_anchor_date("GC", 2025, 2, future) == pd.Timestamp("2025-01-31")
    books = []
    for dts in (partial, future):
        cs = [ContractSeries("GC", "GC-Feb25", 2025, 2, _mk(dts, 100.0, 0.1)), ContractSeries("GC", "GC-Apr25", 2025, 4, _mk(dts, 120.0, 0.2))]
        books.append(build_backward_panama_series(cs, start_date=str(dts[0].date()), end_date=str(dts[-1].date()), roll_days_before_end=5)["df"])
    common = books[0].index.intersection(books[1].index)
    assert list(books[0].loc[common, "active_contract"]) == list(books[1].loc[common, "active_contract"])
    np.testing.assert_allclose(books[0].loc[common, "dp"].to_numpy(), books[1].loc[common, "dp"].to_numpy(), atol=1e-15)


def test_cst5cr5_17_8_unquoted_rollover_identity_and_absorbing_bankruptcy_capacity():
    """R1 & R10 consumer-visible regressions:
    1. R1 (Unquoted rollover contract-identity preservation):
       - Case A (Outgoing resumes after gap crossing cutoff): `GC-Feb25` quotes `100` through `2025-01-20`, is absent
         `2025-01-21..2025-01-24` (crossing weekday cutoff `2025-01-24`), and resumes `2025-01-27` at `150`, while
         `GC-Apr25` quotes constant `200` throughout. Builder + runner + AST `_eval_book` retain `GC-Feb25` inventory
         across `2025-01-21..2025-01-24` with `0` turnover, earn the exact `50`-point catchup (`K * 50.0` = `+0.2023743438110954`)
         on `2025-01-27` on BOTH `close_lag2` and `next_open` before rolling at `Close[2025-01-27]`, and only earn `GC-Apr25`
         (`dp == 0`) starting `2025-01-28`!
       - Case B (Permanent outgoing archive truncation while held): If `GC-Feb25` never prints again after `2025-01-20`
         and carried `|h| > 0` crosses `2025-01-24` (`unquoted_permanent_truncation_roll == True`), `_eval_book` fails
         closed (`n_days == 0`, `total_return == NaN` / `unavailable`) on `2025-01-24..` rather than silently switching
         the carried lot count onto `GC-Apr25` without a quote! (When `h == 0`, zero-inventory series remains valid.)
    2. R10 (Absorbing bankruptcy masks BOTH outgoing and incoming roll legs):
       After `w_target = 2.0` + `-75%` bar causes native absorbing bankruptcy on `2025-01-07`, a later roll date
       (`2025-01-16`) reports `trade_or_active_roll_days_count == 0` and `roll_inclusive_median == None` (NOT `1` / `200.0`)."""
    import ast
    import math
    import run_lane_d_dtn_upgrade as runner
    from qfin_audit.lane_d_futures import _apply_f2f_execution_and_impact
    from qfin_audit.metrics import compute_metrics

    src_path = Path(runner.__file__)
    outer = next(n for n in ast.parse(src_path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "run_paper15_dtn_network_momentum_audit")
    kernel = next(n for n in outer.body if isinstance(n, ast.FunctionDef) and n.name == "_eval_book")
    mod = ast.Module(body=[kernel], type_ignores=[])

    cal = pd.bdate_range("2024-06-03", "2025-02-07")
    T = len(cal)
    lam = math.sqrt(2.0)
    c_lam = (1.0 + 2.0 * (lam ** 2)) ** 0.75
    K = c_lam * 0.2 * math.exp(-0.5 * (lam ** 2) * (0.2 ** 2)) * 0.10 / math.sqrt(252.0)

    def _frame(dates: pd.DatetimeIndex, p: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {"open": p, "high": p + 0.1, "low": p - 0.1, "close": p, "volume": 5000.0, "open_interest": 8000.0},
            index=dates,
        )

    # 1A. Outgoing contract resumes at 150 on 2025-01-27 while successor stays flat at 200:
    missing = pd.DatetimeIndex(["2025-01-21", "2025-01-22", "2025-01-23", "2025-01-24"])
    old_dates = cal[~cal.isin(missing)]
    old_px = np.where(old_dates >= pd.Timestamp("2025-01-27"), 150.0, 100.0)
    old_c = ContractSeries("GC", "GC-Feb25", 2025, 2, _frame(old_dates, old_px))
    new_c = ContractSeries("GC", "GC-Apr25", 2025, 4, _frame(cal, np.full(T, 200.0)))
    book = build_backward_panama_series([old_c, new_c], start_date=str(cal[0].date()), end_date=str(cal[-1].date()), roll_days_before_end=5)
    f = book["df"]
    assert book["unquoted_roll_deferrals_count"] == 1
    assert book["unquoted_earned_rows_count"] == 0
    assert f.loc["2025-01-27", "active_contract"] == "GC-Feb25"
    assert float(f.loc["2025-01-27", "dp"]) == pytest.approx(50.0, abs=1e-12)
    assert f.loc["2025-01-28", "active_contract"] == "GC-Apr25"
    assert float(f.loc["2025-01-28", "dp"]) == pytest.approx(0.0, abs=1e-12)

    al = runner._align_panama_root_to_calendar(f, cal)
    elig = (np.arange(T) >= 132) & al["obs_close_pos"].to_numpy()
    S = np.full((6, T, 1), 0.2)
    env = dict(
        np=np, pd=pd, math=math, compute_metrics=compute_metrics,
        cal=cal, elig=elig[:, None], c_lam=c_lam, lam=lam,
        F_mat=np.ones((T, 1)), E_mat=np.ones((T, 1)), sig22_mat=np.ones((T, 1)),
        dp_mat=al["dp"].to_numpy()[:, None], dp_co_mat=al["dp_co"].to_numpy()[:, None], dp_oc_mat=al["dp_oc"].to_numpy()[:, None],
        perm_trunc_roll_mat=al["perm_trunc_roll"].to_numpy()[:, None],
        raw_px_mat=al["raw_close"].to_numpy()[:, None], raw_open_mat=al["raw_open"].to_numpy()[:, None],
        tick_local_mat=np.full((T, 1), 0.01),
    )
    exec(compile(mod, str(src_path), "exec"), env)

    expected_catchup = K * (150.0 - 100.0)
    for mode in ("close_lag2", "next_open"):
        m_gap = env["_eval_book"](S, slice(pd.Timestamp("2025-01-24"), pd.Timestamp("2025-01-24")), cost_mode="0bps", exec_clock=mode)
        m_res = env["_eval_book"](S, slice(pd.Timestamp("2025-01-27"), pd.Timestamp("2025-01-27")), cost_mode="0bps", exec_clock=mode)
        m_nxt = env["_eval_book"](S, slice(pd.Timestamp("2025-01-28"), pd.Timestamp("2025-01-28")), cost_mode="0bps", exec_clock=mode)
        assert m_gap.ann_turnover == 0.0 and m_gap.gross_leverage_mean > 0.0
        assert m_res.total_return == pytest.approx(expected_catchup, abs=1e-15)
        assert m_nxt.total_return == pytest.approx(0.0, abs=1e-15)

    # 1B. Permanent outgoing truncation while holding inventory -> explicit unavailable valuation (NaN / n_days == 0):
    old_trunc = ContractSeries("GC", "GC-Feb25", 2025, 2, _frame(cal[cal <= "2025-01-20"], np.full(int((cal <= "2025-01-20").sum()), 100.0)))
    book_tr = build_backward_panama_series([old_trunc, new_c], start_date=str(cal[0].date()), end_date=str(cal[-1].date()), roll_days_before_end=5)
    f_tr = book_tr["df"]
    assert book_tr["unquoted_permanent_truncation_rolls_count"] == 1
    assert bool(f_tr.loc["2025-01-24", "unquoted_permanent_truncation_roll"]) is True
    al_tr = runner._align_panama_root_to_calendar(f_tr, cal)
    elig_tr = (np.arange(T) >= 132) & al_tr["obs_close_pos"].to_numpy()
    env_tr = dict(
        np=np, pd=pd, math=math, compute_metrics=compute_metrics,
        cal=cal, elig=elig_tr[:, None], c_lam=c_lam, lam=lam,
        F_mat=np.ones((T, 1)), E_mat=np.ones((T, 1)), sig22_mat=np.ones((T, 1)),
        dp_mat=al_tr["dp"].to_numpy()[:, None], dp_co_mat=al_tr["dp_co"].to_numpy()[:, None], dp_oc_mat=al_tr["dp_oc"].to_numpy()[:, None],
        perm_trunc_roll_mat=al_tr["perm_trunc_roll"].to_numpy()[:, None],
        raw_px_mat=al_tr["raw_close"].to_numpy()[:, None], raw_open_mat=al_tr["raw_open"].to_numpy()[:, None],
        tick_local_mat=np.full((T, 1), 0.01),
    )
    exec(compile(mod, str(src_path), "exec"), env_tr)
    for mode in ("close_lag2", "next_open"):
        m_held_tr = env_tr["_eval_book"](S, slice(pd.Timestamp("2025-01-24"), pd.Timestamp("2025-01-28")), cost_mode="3bps", exec_clock=mode)
        assert m_held_tr.n_days == 0 and np.isnan(m_held_tr.total_return)
        # Zero-inventory control before truncation stays valid after truncation resumes:
        S_flat_before = np.zeros((6, T, 1))
        S_flat_before[:, cal >= pd.Timestamp("2025-01-27"), :] = 0.2
        m_flat_tr = env_tr["_eval_book"](S_flat_before, slice(pd.Timestamp("2025-01-27"), pd.Timestamp("2025-01-31")), cost_mode="3bps", exec_clock=mode)
        assert m_flat_tr.n_days > 0 and np.isfinite(m_flat_tr.total_return)

    # 2. Absorbing bankruptcy masks incoming roll leg (`trade_or_active_roll_days_count == 0`, `None`):
    cal2 = pd.bdate_range("2025-01-02", periods=25)
    w2 = pd.Series(2.0, index=cal2)
    rcc2 = pd.Series(0.0, index=cal2)
    rcc2.iloc[3] = -0.75
    z2 = pd.Series(0.0, index=cal2)
    net2, turn2 = _apply_f2f_execution_and_impact(w2, rcc2, rcc2, z2, pd.Series(0.01, index=cal2), "close_lag2_clarification", 0.0, 0.0)
    assert float(net2.loc[cal2[3]]) == -1.0
    assert (net2.loc[cal2[4] :] == 0.0).all() and (turn2.loc[cal2[4] :] == 0.0).all()
    raw2 = np.full(25, 100.0)
    raw2[3:] = 25.0
    raw2[10:] = 100.0
    fill2 = np.roll(raw2, 1)
    fill2[0] = 100.0
    fill2[10] = 100.0
    flags2 = np.zeros(25, dtype=bool)
    flags2[10] = True
    outprice2 = np.full(25, np.nan)
    outprice2[10] = 25.0
    adv2 = np.full(25, 1000.0)
    rolled2 = pd.DataFrame(
        {
            "date": cal2.strftime("%Y-%m-%d"),
            "raw_close": raw2,
            "volume": adv2,
            "r_cc": rcc2.to_numpy(),
            "fill_close_prev": fill2,
            "fill_adv20_prev": adv2,
            "roll_at_prev_close": flags2,
            "outgoing_close_prev": outprice2,
            "outgoing_adv20_prev": adv2,
        }
    )
    cap2 = runner.compute_gold_close_lag2_participation_diagnostics(rolled2, w2, turn2, slice(cal2[10], cal2[10]))
    assert cap2["trade_or_active_roll_days_count"] == 0
    assert cap2["roll_inclusive_median_q_over_adv20_on_trade_or_roll_days"] is None


def test_cst5cr5_17_8_gold_unquoted_roll_deferral_and_clock_specific_open_and_signed_pnl():
    """R1 & R10 Gold outgoing-quote & Paper 15 clock-specific quote regressions:
    1. Gold FND outgoing roll quote:
       - When `GC-Feb25` last prints `2025-01-20` at `100`, is absent on `2025-01-29` (2-BD pre-FND cutoff), and resumes
         `2025-01-30` at `150` while `GC-Apr25` quotes `250`, `build_cme_gold_fnd_rolled_series` defers the roll to
         `Close[2025-01-30]` (observed `150.0` outgoing quote, NOT stale `100.0` from `2025-01-20`), earning `+50%` on
         `2025-01-30` and rolling into `GC-Apr25` on `2025-01-31`.
       - When `GC-Feb25` permanently stops printing after `2025-01-20`, `outgoing_close_prev` on the forced roll row is
         `NaN` (`unavailable`), NEVER stale `100.0`, and `compute_gold_close_lag2_participation_diagnostics` increments
         `missing_own_adv_trade_or_roll_days_count == 1` (`roll_inclusive_median == None`).
    2. Clock-specific signed MOO PnL & nonnegative gross exposure:
       Prior `Close=100`, positive `Open=110`, negative `Close=-10`, `old_lots=0.001`, `pending_moo_lots=0.002` earns
       `0.001 * 10 + 0.002 * (-120) = -0.23` gross minus `0.000033` fee (`-0.230033` net, NOT `-0.000033`), while
       `gross_leverage_mean >= 0.0` on BOTH `next_open` (`+0.02`) and `close_lag2` (`+0.01`).
    3. Observed `Open` when `Close` is missing (`Open=105, Close=NaN`, next day `Open=107, Close=108`):
       Pending `0.001`-lot MOO entry fills at observed `Open=105` (NOT deferred to `107`), earning `+0.003` over the
       two-day window (`108 - 105`) with exact telescoping `dp_co + dp_oc` across resumption."""
    import ast
    import math
    import run_lane_d_dtn_upgrade as runner
    from qfin_audit.lane_d_futures import _apply_f2f_execution_and_impact
    from qfin_audit.metrics import compute_metrics

    # 1A. Gold FND outgoing roll deferred until observed 2025-01-30 close (150.0, never stale 100.0):
    cal_g = pd.bdate_range("2025-01-02", "2025-02-07")
    old_dates = cal_g[(cal_g <= "2025-01-20") | (cal_g >= "2025-01-30")]
    old_price = np.where(old_dates >= pd.Timestamp("2025-01-30"), 150.0, 100.0)
    def _gframe(dates: pd.DatetimeIndex, p: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame({"open": p, "high": p + 0.1, "low": p - 0.1, "close": p, "volume": 1000.0, "open_interest": 5000.0}, index=dates)

    old_gc = ContractSeries("GC", "GC-Feb25", 2025, 2, _gframe(old_dates, old_price))
    new_gc = ContractSeries("GC", "GC-Apr25", 2025, 4, _gframe(cal_g, np.full(len(cal_g), 250.0)))
    res_g = build_cme_gold_fnd_rolled_series([old_gc, new_gc], start_date="2025-01-02", end_date="2025-02-07", roll_bdays_before_fnd=2)
    rolled_g = res_g["df"]
    assert res_g["unquoted_roll_deferrals_count"] > 0
    assert res_g["unquoted_outgoing_roll_count"] == 0
    g_by_dt = rolled_g.set_index("date")
    assert "2025-01-29" not in g_by_dt.index
    assert g_by_dt.loc["2025-01-30", "active_contract"] == "GC-Feb25"
    assert float(g_by_dt.loc["2025-01-30", "r_cc"]) == pytest.approx(0.50, abs=1e-12)
    assert g_by_dt.loc["2025-01-31", "active_contract"] == "GC-Apr25"
    assert bool(g_by_dt.loc["2025-01-31", "roll_at_prev_close"]) is True
    assert float(g_by_dt.loc["2025-01-31", "outgoing_close_prev"]) == pytest.approx(150.0, abs=1e-12)

    # 1B. Gold FND permanent outgoing truncation -> outgoing_close_prev is NaN (never stale 100.0):
    old_gc_trunc = ContractSeries("GC", "GC-Feb25", 2025, 2, _gframe(cal_g[cal_g <= "2025-01-20"], np.full(int((cal_g <= "2025-01-20").sum()), 100.0)))
    res_gt = build_cme_gold_fnd_rolled_series([old_gc_trunc, new_gc], start_date="2025-01-02", end_date="2025-02-07", roll_bdays_before_fnd=2)
    rolled_gt = res_gt["df"]
    assert res_gt["unquoted_outgoing_roll_count"] == 1
    pos_gt = int(np.flatnonzero(rolled_gt["roll_at_prev_close"].to_numpy(dtype=bool))[0])
    assert np.isnan(float(rolled_gt["outgoing_close_prev"].iloc[pos_gt]))
    idx_gt = pd.DatetimeIndex(pd.to_datetime(rolled_gt["date"]))
    t_gt = idx_gt[pos_gt]
    w_gt = pd.Series(0.5, index=idx_gt)
    w_gt.iloc[pos_gt - 2 :] = 0.8
    rcc_gt = pd.Series(rolled_gt["r_cc"].fillna(0.0).to_numpy(), index=idx_gt)
    _, turn_gt = _apply_f2f_execution_and_impact(w_gt, rcc_gt, rcc_gt, pd.Series(0.0, index=idx_gt), pd.Series(0.01, index=idx_gt), "close_lag2_clarification", 0.0, 0.0)
    cap_gt = runner.compute_gold_close_lag2_participation_diagnostics(rolled_gt, w_gt, turn_gt, slice(t_gt, t_gt))
    assert cap_gt["roll_inclusive_median_q_over_adv20_on_trade_or_roll_days"] is None
    assert cap_gt["missing_own_adv_trade_or_roll_days_count"] == 1

    # 2 & 3. Paper 15 signed MOO PnL + nonnegative gross exposure + open-only quote preservation:
    src_path = Path(runner.__file__)
    outer = next(n for n in ast.parse(src_path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "run_paper15_dtn_network_momentum_audit")
    kernel = next(n for n in outer.body if isinstance(n, ast.FunctionDef) and n.name == "_eval_book")
    mod = ast.Module(body=[kernel], type_ignores=[])

    cal = pd.bdate_range("2024-06-03", periods=140)
    T = len(cal)
    lam = math.sqrt(2.0)
    c_lam = (1.0 + 2.0 * (lam ** 2)) ** 0.75
    K = c_lam * 0.2 * math.exp(-0.5 * (lam ** 2) * (0.2 ** 2)) * 0.10 / math.sqrt(252.0)

    def _make_book(O_arr: np.ndarray, C_arr: np.ndarray) -> pd.DataFrame:
        c_safe = np.nan_to_num(C_arr, nan=O_arr)
        f_df = pd.DataFrame(
            {"open": O_arr, "high": np.maximum(O_arr, c_safe) + 1.0, "low": np.minimum(O_arr, c_safe) - 1.0, "close": C_arr, "volume": 5000.0, "open_interest": 8000.0},
            index=cal,
        )
        cs = ContractSeries("GC", "GC-Feb28", 2028, 2, f_df)
        return build_backward_panama_series([cs], start_date=str(cal[0].date()), end_date=str(cal[-1].date()), roll_days_before_end=5)["df"]

    def _native_env(f_df: pd.DataFrame, sig_arr: np.ndarray) -> dict:
        al = runner._align_panama_root_to_calendar(f_df, cal)
        elig = (np.arange(T) >= 132) & al["obs_close_pos"].to_numpy()
        env = dict(
            np=np, pd=pd, math=math, compute_metrics=compute_metrics,
            cal=cal, elig=elig[:, None], c_lam=c_lam, lam=lam,
            F_mat=np.ones((T, 1)), E_mat=np.ones((T, 1)), sig22_mat=sig_arr[:, None],
            dp_mat=al["dp"].to_numpy()[:, None], dp_co_mat=al["dp_co"].to_numpy()[:, None], dp_oc_mat=al["dp_oc"].to_numpy()[:, None],
            perm_trunc_roll_mat=al["perm_trunc_roll"].to_numpy()[:, None],
            raw_px_mat=al["raw_close"].to_numpy()[:, None], raw_open_mat=al["raw_open"].to_numpy()[:, None],
            tick_local_mat=np.full((T, 1), 0.01),
        )
        exec(compile(mod, str(src_path), "exec"), env)
        return env

    # 2. Positive Open=110, non-positive Close=-10:
    O1 = np.full(T, 100.0)
    C1 = np.full(T, 100.0)
    O1[134] = 110.0
    C1[134] = -10.0
    O1[135:] = 20.0
    C1[135:] = 20.0
    f1 = _make_book(O1, C1)
    S1 = np.full((6, T, 1), 0.2)
    tgt1 = np.full(T, 0.001)
    tgt1[133:] = 0.002
    env1 = _native_env(f1, K / tgt1)
    dt1 = cal[134]
    m_open1 = env1["_eval_book"](S1, slice(dt1, dt1), cost_mode="3bps", port_vol_scale_10pct=False, exec_clock="next_open")
    m_close1 = env1["_eval_book"](S1, slice(dt1, dt1), cost_mode="3bps", port_vol_scale_10pct=False, exec_clock="close_lag2")
    expected_gross1 = 0.001 * 10.0 + 0.002 * (-120.0)
    expected_fee1 = (0.002 - 0.001) * 110.0 * 3.0 / 10000.0
    assert m_open1.total_return == pytest.approx(expected_gross1 - expected_fee1, abs=1e-14)
    assert m_open1.gross_leverage_mean == pytest.approx(0.02, abs=1e-14)
    assert m_close1.gross_leverage_mean == pytest.approx(0.01, abs=1e-14)

    # 3. Open-only quote (`Open=105, Close=NaN` followed by `Open=107, Close=108`):
    O2 = np.full(T, 100.0)
    C2 = np.full(T, 100.0)
    O2[134] = 105.0
    C2[134] = np.nan
    O2[135] = 107.0
    C2[135] = 108.0
    O2[136:] = 108.0
    C2[136:] = 108.0
    f2 = _make_book(O2, C2)
    assert cal[134] in f2.index
    assert float(f2.loc[cal[134], "raw_open"]) == pytest.approx(105.0, abs=1e-14)
    assert np.isnan(float(f2.loc[cal[134], "raw_close"]))
    S2 = np.zeros((6, T, 1))
    S2[:, 133:, :] = 0.2
    env2 = _native_env(f2, np.full(T, K / 0.001))
    m_open2 = env2["_eval_book"](S2, slice(cal[134], cal[135]), cost_mode="0bps", port_vol_scale_10pct=False, exec_clock="next_open")
    assert m_open2.total_return == pytest.approx(0.001 * (108.0 - 105.0), abs=1e-14)


def test_cst5cr5_17_9_gold_adjusted_ohlc_and_truncation_consumers_and_null_report_render():
    """Deterministic consumer-visible regressions for all five witnesses:
    1. Gold permanent truncation adjusted OHLC (`c_ratio`, `c_panama`) NEVER backfills finite `250.0` on unquoted
       `2025-01-29` (`close == NaN`, `r_cc == NaN`), NEVER manufactures `+1.5` close return or `+0.75` held native profit
       in `_build_gold_f2f_series` + `_apply_f2f_execution_and_impact`, and propagates `NaN` (`unavailable`) when `|w| > 0`!
    2. Ending the same Gold fixture on `2025-01-29` keeps `diag['r_cc']` `NaN` on `2025-01-29` (no `0.0` substitution)
       and yields `NaN` on `_apply_f2f_execution_and_impact` when `w = 0.5` is held (`0.0` when flat `w = 0.0`).
    3. Paper 15 fail-closed truncation events survive BOTH:
       (a) terminal `Open=105, Close=NaN` on `2025-01-24` cutoff (`perm_trunc_roll == True`, failing closed `n_days == 0`
           on both `close_lag2` and `next_open` when held across `2025-01-24..2025-01-28`), AND
       (b) calendar filtering where `2025-01-24` is omitted from `cal` (`active_cnt >= 15`), preserving the cumulative
           truncation event onto `2025-01-27` so held inventory fails closed (`n_days == 0`) on both clocks!
    4. Markdown report accurately discloses retrospective `[dt, end_date]` archive-availability classification and the
       `26`-root candidate pre-2005 tuning subset (`excluding PA`, noting `DC` first eligibility `2006-08-22`) vs `27`-root
       evaluation universe.
    5. Supplying a real sanitized `n_days == 0` (`null` metrics) result to `Paper 15 G4.oos_10bps` renders cleanly with
       explicit `unavail.` cells in `render_dtn_upgrade_markdown` without `TypeError`."""
    import ast
    import copy
    import json
    import math
    import run_lane_d_dtn_upgrade as runner
    from qfin_audit.lane_d_futures import _apply_f2f_execution_and_impact, _build_gold_f2f_series
    from qfin_audit.metrics import compute_metrics
    from run_cohort_phase2 import _sanitize_for_rfc8259_json

    def _gframe(dates: pd.DatetimeIndex, p: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {"open": p, "high": p + 0.1, "low": p - 0.1, "close": p, "volume": 1000.0, "open_interest": 5000.0},
            index=dates,
        )

    # 1. Gold permanent truncation across 2025-01-29 into flat 250 successor through 2025-02-07:
    cal_g = pd.bdate_range("2025-01-02", "2025-02-07")
    old_gc = ContractSeries("GC", "GC-Feb25", 2025, 2, _gframe(cal_g[cal_g <= "2025-01-20"], np.full(int((cal_g <= "2025-01-20").sum()), 100.0)))
    new_gc = ContractSeries("GC", "GC-Apr25", 2025, 4, _gframe(cal_g, np.full(len(cal_g), 250.0)))
    res_g1 = build_cme_gold_fnd_rolled_series([old_gc, new_gc], start_date="2025-01-02", end_date="2025-02-07", roll_bdays_before_fnd=2)
    df_g1 = res_g1["df"]
    g1_by_dt = df_g1.set_index("date")
    assert np.isnan(float(g1_by_dt.loc["2025-01-29", "raw_close"]))
    assert np.isnan(float(g1_by_dt.loc["2025-01-29", "close"]))  # NEVER backfilled to 250.0!
    assert np.isnan(float(g1_by_dt.loc["2025-01-29", "panama_close"]))

    gc_ohlcv_1 = df_g1[["date", "open", "high", "low", "close", "volume"]].copy()
    _, _, _, diag_1 = _build_gold_f2f_series(gc_ohlcv_1, exec_mode="close_lag2_clarification", flat_carry_after=None)
    assert np.isnan(float(diag_1["r_cc"].loc[pd.Timestamp("2025-01-29")]))  # NEVER +1.5 or 0.0!
    assert np.isnan(float(diag_1["r_cc"].loc[pd.Timestamp("2025-01-30")]))  # Across unquoted gap too!

    idx_1 = diag_1["r_cc"].index
    w_held_1 = pd.Series(0.5, index=idx_1)
    for mode in ("close_lag2_clarification", "next_open", "close_lag1_t1", "same_close_t0"):
        net_h1, _ = _apply_f2f_execution_and_impact(
            w_held_1, diag_1["r_cc"], diag_1["r_co"], diag_1["r_oc"], diag_1["vol_ewm"], mode, 0.0, 0.0
        )
        assert np.isnan(float(net_h1.loc[pd.Timestamp("2025-01-29")]))  # NEVER +0.75 or 0.0!

    # Flat target (`w = 0.0`) remains finite `0.0`:
    net_flat_1, _ = _apply_f2f_execution_and_impact(
        pd.Series(0.0, index=idx_1), diag_1["r_cc"], diag_1["r_co"], diag_1["r_oc"], diag_1["vol_ewm"], "close_lag2_clarification", 0.0, 0.0
    )
    assert float(net_flat_1.loc[pd.Timestamp("2025-01-29")]) == 0.0

    # 2. Fixture ending directly on 2025-01-29 (`end_date="2025-01-29"`):
    res_g2 = build_cme_gold_fnd_rolled_series([old_gc, new_gc], start_date="2025-01-02", end_date="2025-01-29", roll_bdays_before_fnd=2)
    df_g2 = res_g2["df"]
    gc_ohlcv_2 = df_g2[["date", "open", "high", "low", "close", "volume"]].copy()
    _, _, _, diag_2 = _build_gold_f2f_series(gc_ohlcv_2, exec_mode="close_lag2_clarification", flat_carry_after=None)
    assert np.isnan(float(diag_2["r_cc"].loc[pd.Timestamp("2025-01-29")]))
    idx_2 = diag_2["r_cc"].index
    net_h2, to_h2 = _apply_f2f_execution_and_impact(
        pd.Series(0.5, index=idx_2), diag_2["r_cc"], diag_2["r_co"], diag_2["r_oc"], diag_2["vol_ewm"], "close_lag2_clarification", 0.0, 0.0
    )
    assert np.isnan(float(net_h2.loc[pd.Timestamp("2025-01-29")]))
    cap_u1 = runner.compute_gold_close_lag2_participation_diagnostics(
        df_g1, w_held_1, pd.Series(0.0, index=idx_1), slice(pd.Timestamp("2025-01-30"), pd.Timestamp("2025-01-30"))
    )
    assert cap_u1["missing_own_adv_trade_or_roll_days_count"] == 1
    assert cap_u1["roll_inclusive_median_q_over_adv20_on_trade_or_roll_days"] is None

    # 3. Paper 15 terminal Open-only cutoff & calendar-filtered truncation event preservation:
    src_path = Path(runner.__file__)
    outer = next(n for n in ast.parse(src_path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "run_paper15_dtn_network_momentum_audit")
    kernel = next(n for n in outer.body if isinstance(n, ast.FunctionDef) and n.name == "_eval_book")
    mod = ast.Module(body=[kernel], type_ignores=[])

    cal_p = pd.bdate_range("2024-06-03", "2025-02-07")
    T_p = len(cal_p)
    lam = math.sqrt(2.0)
    c_lam = (1.0 + 2.0 * (lam ** 2)) ** 0.75

    # 3(a): Terminal Open=105 / Close=NaN on 2025-01-24 cutoff after last Close=100 on 2025-01-20:
    old_o_dts = cal_p[cal_p <= "2025-01-20"].append(pd.DatetimeIndex(["2025-01-24"]))
    old_o_df = pd.DataFrame(
        {
            "open": np.where(old_o_dts == pd.Timestamp("2025-01-24"), 105.0, 100.0),
            "high": np.where(old_o_dts == pd.Timestamp("2025-01-24"), 106.0, 100.1),
            "low": np.where(old_o_dts == pd.Timestamp("2025-01-24"), 104.0, 99.9),
            "close": np.where(old_o_dts == pd.Timestamp("2025-01-24"), np.nan, 100.0),
            "volume": 5000.0,
            "open_interest": 8000.0,
        },
        index=old_o_dts,
    )
    succ_p = ContractSeries(
        "GC", "GC-Apr25", 2025, 4,
        pd.DataFrame({"open": 200.0, "high": 200.1, "low": 199.9, "close": 200.0, "volume": 5000.0, "open_interest": 8000.0}, index=cal_p),
    )
    book_3a = build_backward_panama_series(
        [ContractSeries("GC", "GC-Feb25", 2025, 2, old_o_df), succ_p],
        start_date=str(cal_p[0].date()), end_date=str(cal_p[-1].date()), roll_days_before_end=5,
    )
    f_3a = book_3a["df"]
    assert book_3a["unquoted_permanent_truncation_rolls_count"] == 1
    assert bool(f_3a.loc["2025-01-24", "unquoted_permanent_truncation_roll"]) is True

    def _run_eval(f_df: pd.DataFrame, target_cal: pd.DatetimeIndex) -> dict:
        al = runner._align_panama_root_to_calendar(f_df, target_cal)
        T_c = len(target_cal)
        elig_c = (np.arange(T_c) >= 132) & al["obs_close_pos"].to_numpy()
        env_c = dict(
            np=np, pd=pd, math=math, compute_metrics=compute_metrics,
            cal=target_cal, elig=elig_c[:, None], c_lam=c_lam, lam=lam,
            F_mat=np.ones((T_c, 1)), E_mat=np.ones((T_c, 1)), sig22_mat=np.ones((T_c, 1)),
            dp_mat=al["dp"].to_numpy()[:, None], dp_co_mat=al["dp_co"].to_numpy()[:, None], dp_oc_mat=al["dp_oc"].to_numpy()[:, None],
            perm_trunc_roll_mat=al["perm_trunc_roll"].to_numpy()[:, None],
            raw_px_mat=al["raw_close"].to_numpy()[:, None], raw_open_mat=al["raw_open"].to_numpy()[:, None],
            tick_local_mat=np.full((T_c, 1), 0.01),
        )
        exec(compile(mod, str(src_path), "exec"), env_c)
        return env_c

    env_3a = _run_eval(f_3a, cal_p)
    S_3a = np.full((6, T_p, 1), 0.2)
    for clk in ("close_lag2", "next_open"):
        m_3a = env_3a["_eval_book"](S_3a, slice(pd.Timestamp("2025-01-24"), pd.Timestamp("2025-01-28")), cost_mode="0bps", exec_clock=clk)
        assert m_3a.n_days == 0 and np.isnan(m_3a.total_return)

    # 3(b): Ordinary permanent truncation aligned onto a panel calendar OMITTING 2025-01-24:
    old_noq = ContractSeries(
        "GC", "GC-Feb25", 2025, 2,
        pd.DataFrame({"open": 100.0, "high": 100.1, "low": 99.9, "close": 100.0, "volume": 5000.0, "open_interest": 8000.0}, index=cal_p[cal_p <= "2025-01-20"]),
    )
    book_3b = build_backward_panama_series([old_noq, succ_p], start_date=str(cal_p[0].date()), end_date=str(cal_p[-1].date()), roll_days_before_end=5)
    f_3b = book_3b["df"]
    cal_omitting_jan24 = cal_p[cal_p != pd.Timestamp("2025-01-24")]
    al_3b = runner._align_panama_root_to_calendar(f_3b, cal_omitting_jan24)
    assert int(al_3b["perm_trunc_roll"].sum()) == 1
    assert bool(al_3b["perm_trunc_roll"].loc[pd.Timestamp("2025-01-27")]) is True
    env_3b = _run_eval(f_3b, cal_omitting_jan24)
    S_3b = np.full((6, len(cal_omitting_jan24), 1), 0.2)
    for clk in ("close_lag2", "next_open"):
        m_3b = env_3b["_eval_book"](S_3b, slice(pd.Timestamp("2025-01-27"), pd.Timestamp("2025-01-28")), cost_mode="0bps", exec_clock=clk)
        assert m_3b.n_days == 0 and np.isnan(m_3b.total_return)

    # 4 & 5. Sanitized `n_days == 0` (`null`) metric renders cleanly in `render_dtn_upgrade_markdown` + candidate tuning disclosures:
    committed_payload = json.loads((runner.ARTIFACTS_DIR / "lane_d_dtn_upgrade_results.json").read_text())
    phase2_public = json.loads((runner.ARTIFACTS_DIR / "cohort_phase2_results.json").read_text())
    md_live = runner.render_dtn_upgrade_markdown(committed_payload, phase2_public)
    assert "26`-root candidate" in md_live
    assert "retrospective `[dt, end_date]`" in md_live

    mut_payload = copy.deepcopy(committed_payload)
    real_unavail_dict = _sanitize_for_rfc8259_json(compute_metrics(pd.Series(dtype=float), rf_daily=0.0, label="unavail_test").to_dict())
    mut_payload["papers"]["arXiv:2501.07135v1"]["G4"]["oos_10bps"] = real_unavail_dict
    mut_payload["papers"]["arXiv:2511.08571v1"]["G1"] = real_unavail_dict
    md_unavail = runner.render_dtn_upgrade_markdown(mut_payload, phase2_public)
    assert "**unavail.** / **" in md_unavail
    assert "**unavail.** (`t+1` close)" in md_unavail


def test_cst5cr5_17_10_filtered_moo_forwarded_truncation_live_bankruptcy_and_shared_gold_consumers(tmp_path: Path):
    """Deterministic actual-consumer regressions for all seven witnesses:
    1. Filtered-date MOO cumulative basis preservation across surviving unquoted panel sessions:
       - `Jan23=100`, omitted `Jan24=110`, surviving `Jan27` unquoted, surviving `Jan28=110` earns `+10` points on BOTH
         `close_lag2` and `next_open` (`K * 10 = +0.040474868762219174`), never erasing `+10` on unquoted `Jan27`.
       - Offsetting `Jan20=100, Jan21=110, Jan23=100, Jan24=100` (missing `Jan22`; `Jan21` & `Jan23` omitted from `cal`)
         emits `0.0` total MOO move (`0.0` return, NOT `-10` points).
    2. Forwarded permanent truncation vs fresh successor entry on `next_open`:
       - No prior position (`0` before `Jan20` -> positive signal on `Jan20` that cannot fill until `Jan27` successor `Open=200`):
         BOTH `close_lag2` and `next_open` allow valid fresh successor entry (`n_days == 1`, `total_return == 0.0`).
       - Old-held inventory exiting to `0` (`positive` before `Jan20` -> `0` signal on `Jan20` across missing `Jan24` outgoing):
         BOTH `close_lag2` and `next_open` fail closed (`n_days == 0`, `NaN` return), never liquidating old lots at successor `200`.
    3. Live per-leg simulator availability vs absorbing bankruptcy:
       - Post-bankruptcy (`2x` * `-75%` -> `-1.0` on `Jan07`): later missing underlying `NaN` on `Jan16` stays `0.0` (absorbing),
         NEVER overwritten with `NaN`.
       - Same-bar MOO overnight bankruptcy (`targets=[2,2,2]`, `r_co=[0,0,-0.75]`, `r_oc=[0,0,NaN]`): returns `-1.0`
         (`bankrupt == True`), NEVER erased by afternoon `r_oc = NaN`.
    4. `_evaluate_gold_f2f_frozen_126d_slices` unavailable propagation:
       - `1,250`-bar deterministic trend with bar `1005` `NaN` (`6` complete slices, `1` unavailable): `unavailable_126d_slice_count == 1`,
         `per_slice_sharpe_summary['mean']` is `NaN`, and `diagnostic_mean_of_sleeve_returns_index['n_days'] == 0` (never silently
         renormalizing across surviving sleeves or returning `0.0` when `1/1` complete slice is unavailable).
    5. Non-roll trade capacity under unknown pre-trade inventory:
       - Permanent outgoing truncation on `Jan29` followed by non-roll target change `0.5 -> 0.8` on `Jan31`: even when caller passes
         zero-filled `dw_turnover = 0.3`, `median_q_over_adv20_on_trade_days` is `None` and `missing_own_adv_signal_trade_days_count == 1`.
    6. Shared public `run_paper13_gold_f2f_audit` fail-closed benchmark/metric contract:
       - Synthetic 5-bar Jan 2015 `GC.csv` with `[100, 100, NaN, 110, 110]` yields `G1_benchmark['n_days'] == 0` (`NaN`), never `n_days == 3`.
    7. Public Yahoo `GC.csv` compatibility & explicit side-by-side `T+0` labeling:
       - Causal `G1, G2, G3, G4` match frozen `58c89ea` identically, while `lane_d_dtn_upgrade_results.json` & Markdown report
         expose current same-policy unified-stop Yahoo `T+0` (`~1.32` SR) alongside labeled frozen `58c89ea` pre-R9 `3.83` SR."""
    import ast
    import json
    import math
    import run_lane_d_dtn_upgrade as runner
    from qfin_audit.lane_d_futures import (
        _apply_f2f_execution_and_impact,
        _evaluate_gold_f2f_frozen_126d_slices,
        run_paper13_gold_f2f_audit,
    )
    from qfin_audit.metrics import compute_metrics

    src_path = Path(runner.__file__)
    outer = next(n for n in ast.parse(src_path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "run_paper15_dtn_network_momentum_audit")
    kernel = next(n for n in outer.body if isinstance(n, ast.FunctionDef) and n.name == "_eval_book")
    mod = ast.Module(body=[kernel], type_ignores=[])

    lam = math.sqrt(2.0)
    c_lam = (1.0 + 2.0 * (lam ** 2)) ** 0.75
    K = c_lam * 0.2 * math.exp(-0.5 * (lam ** 2) * (0.2 ** 2)) * 0.10 / math.sqrt(252.0)

    def _run_p15_env(f_df: pd.DataFrame, target_cal: pd.DatetimeIndex) -> dict:
        al = runner._align_panama_root_to_calendar(f_df, target_cal)
        T_c = len(target_cal)
        elig_c = (np.arange(T_c) >= 132) & al["obs_close_pos"].to_numpy()
        env_c = dict(
            np=np, pd=pd, math=math, compute_metrics=compute_metrics,
            cal=target_cal, elig=elig_c[:, None], c_lam=c_lam, lam=lam,
            F_mat=np.ones((T_c, 1)), E_mat=np.ones((T_c, 1)), sig22_mat=np.ones((T_c, 1)),
            dp_mat=al["dp"].to_numpy()[:, None], dp_co_mat=al["dp_co"].to_numpy()[:, None], dp_oc_mat=al["dp_oc"].to_numpy()[:, None],
            perm_trunc_roll_mat=al["perm_trunc_roll"].to_numpy()[:, None],
            perm_trunc_direct_mat=al["perm_trunc_direct"].to_numpy()[:, None],
            perm_trunc_fwd_mat=al["perm_trunc_forwarded"].to_numpy()[:, None],
            raw_px_mat=al["raw_close"].to_numpy()[:, None], raw_open_mat=al["raw_open"].to_numpy()[:, None],
            tick_local_mat=np.full((T_c, 1), 0.01),
        )
        exec(compile(mod, str(src_path), "exec"), env_c)
        return env_c

    # 1A. Filtered Jan24=110 followed by unquoted surviving Jan27 and resumed Jan28=110:
    cal_base = pd.bdate_range("2024-06-03", "2025-01-31")
    src_dts_1a = cal_base[cal_base != pd.Timestamp("2025-01-27")]
    px_1a = np.where(src_dts_1a >= pd.Timestamp("2025-01-24"), 110.0, 100.0)
    c_1a = ContractSeries(
        "GC", "GC-Apr25", 2025, 4,
        pd.DataFrame({"open": px_1a, "high": px_1a + 0.1, "low": px_1a - 0.1, "close": px_1a, "volume": 5000.0, "open_interest": 8000.0}, index=src_dts_1a),
    )
    f_1a = build_backward_panama_series([c_1a], start_date=str(cal_base[0].date()), end_date=str(cal_base[-1].date()), roll_days_before_end=5)["df"]
    cal_filt_1a = cal_base[cal_base != pd.Timestamp("2025-01-24")]
    env_1a = _run_p15_env(f_1a, cal_filt_1a)
    S_1a = np.full((6, len(cal_filt_1a), 1), 0.2)
    m_moc_1a = env_1a["_eval_book"](S_1a, slice(pd.Timestamp("2025-01-27"), pd.Timestamp("2025-01-28")), cost_mode="0bps", exec_clock="close_lag2")
    m_moo_1a = env_1a["_eval_book"](S_1a, slice(pd.Timestamp("2025-01-27"), pd.Timestamp("2025-01-28")), cost_mode="0bps", exec_clock="next_open")
    assert m_moc_1a.total_return == pytest.approx(K * 10.0, abs=1e-14)
    assert m_moo_1a.total_return == pytest.approx(K * 10.0, abs=1e-14)

    # 1B. Offsetting Jan20=100, Jan21=110, Jan23=100, Jan24=100 (missing Jan22; omit Jan21 & Jan23 from cal):
    src_dts_1b = cal_base[cal_base != pd.Timestamp("2025-01-22")]
    px_1b = np.where(src_dts_1b == pd.Timestamp("2025-01-21"), 110.0, 100.0)
    c_1b = ContractSeries(
        "GC", "GC-Apr25", 2025, 4,
        pd.DataFrame({"open": px_1b, "high": px_1b + 0.1, "low": px_1b - 0.1, "close": px_1b, "volume": 5000.0, "open_interest": 8000.0}, index=src_dts_1b),
    )
    f_1b = build_backward_panama_series([c_1b], start_date=str(cal_base[0].date()), end_date=str(cal_base[-1].date()), roll_days_before_end=5)["df"]
    cal_filt_1b = cal_base[~cal_base.isin(pd.DatetimeIndex(["2025-01-21", "2025-01-23"]))]
    env_1b = _run_p15_env(f_1b, cal_filt_1b)
    S_1b = np.full((6, len(cal_filt_1b), 1), 0.2)
    m_moo_1b = env_1b["_eval_book"](S_1b, slice(pd.Timestamp("2025-01-22"), pd.Timestamp("2025-01-24")), cost_mode="0bps", exec_clock="next_open")
    assert m_moo_1b.total_return == pytest.approx(0.0, abs=1e-14)

    # 2. Forwarded permanent truncation event vs fresh successor entry vs pending zero exit:
    old_2 = ContractSeries(
        "GC", "GC-Feb25", 2025, 2,
        pd.DataFrame({"open": 100.0, "high": 100.1, "low": 99.9, "close": 100.0, "volume": 5000.0, "open_interest": 8000.0}, index=cal_base[cal_base <= "2025-01-20"]),
    )
    succ_2 = ContractSeries(
        "GC", "GC-Apr25", 2025, 4,
        pd.DataFrame({"open": 200.0, "high": 200.1, "low": 199.9, "close": 200.0, "volume": 5000.0, "open_interest": 8000.0}, index=cal_base),
    )
    f_2 = build_backward_panama_series([old_2, succ_2], start_date=str(cal_base[0].date()), end_date=str(cal_base[-1].date()), roll_days_before_end=5)["df"]
    cal_2 = cal_base[cal_base != pd.Timestamp("2025-01-24")]
    env_2 = _run_p15_env(f_2, cal_2)
    # 2A: Fresh entry (0 before Jan20, turns positive on Jan20 so first executable fill is Jan27 successor):
    S_fresh = np.zeros((6, len(cal_2), 1))
    S_fresh[:, cal_2 >= pd.Timestamp("2025-01-20"), :] = 0.2
    for clk in ("close_lag2", "next_open"):
        m_fr = env_2["_eval_book"](S_fresh, slice(pd.Timestamp("2025-01-27"), pd.Timestamp("2025-01-27")), cost_mode="0bps", exec_clock=clk)
        assert m_fr.n_days == 1 and m_fr.total_return == pytest.approx(0.0, abs=1e-14)
    # 2B: Old-held inventory with pending zero target from Jan20 (must fail closed on BOTH clocks!):
    S_exit = np.zeros((6, len(cal_2), 1))
    S_exit[:, cal_2 < pd.Timestamp("2025-01-20"), :] = 0.2
    for clk in ("close_lag2", "next_open"):
        m_ex = env_2["_eval_book"](S_exit, slice(pd.Timestamp("2025-01-27"), pd.Timestamp("2025-01-27")), cost_mode="3bps", exec_clock=clk)
        assert m_ex.n_days == 0 and np.isnan(m_ex.total_return)

    # 3. Live per-leg simulator availability vs absorbing bankruptcy:
    idx_b = pd.bdate_range("2025-01-02", periods=15)
    w_b = pd.Series(2.0, index=idx_b)
    rcc_b = pd.Series(0.0, index=idx_b)
    rcc_b.iloc[3] = -0.75
    rcc_b.iloc[10] = np.nan
    rco_b = rcc_b.copy()
    roc_b = pd.Series(0.0, index=idx_b)
    roc_b.iloc[10] = np.nan
    for mode in ("close_lag2_clarification", "next_open"):
        net_b, to_b = _apply_f2f_execution_and_impact(w_b, rcc_b, rco_b, roc_b, pd.Series(0.01, index=idx_b), mode, 0.0, 0.0)
        assert float(net_b.loc[idx_b[3]]) == -1.0
        assert float(net_b.loc[idx_b[10]]) == 0.0  # Absorbing post-bankruptcy 0.0, NEVER NaN!
        assert not bool(net_b.isna().any())

    # Same-bar MOO overnight bankruptcy (`r_co = -0.75` at 2x, `r_oc = NaN`):
    idx_sb = pd.bdate_range("2025-01-02", periods=3)
    w_sb = pd.Series([2.0, 2.0, 2.0], index=idx_sb)
    rco_sb = pd.Series([0.0, 0.0, -0.75], index=idx_sb)
    roc_sb = pd.Series([0.0, 0.0, np.nan], index=idx_sb)
    rcc_sb = pd.Series([0.0, 0.0, np.nan], index=idx_sb)
    net_sb, _ = _apply_f2f_execution_and_impact(w_sb, rcc_sb, rco_sb, roc_sb, pd.Series(0.01, index=idx_sb), "next_open", 0.0, 0.0)
    assert float(net_sb.loc[idx_sb[2]]) == -1.0
    m_sb = runner._compute_gold_metrics_fail_closed(net_sb, slice(idx_sb[1], idx_sb[2])) if hasattr(runner, "_compute_gold_metrics_fail_closed") else compute_metrics(net_sb)
    assert m_sb.bankrupt is True and m_sb.total_return == -1.0

    # 4. Frozen 126d slices unavailable propagation:
    dts_4 = pd.bdate_range("2010-01-04", periods=1250)
    ii = np.arange(1250, dtype=float)
    C_4 = 1000.0 * np.exp(0.0005 * ii + 0.002 * np.sin(ii / 7.0))
    df_4 = pd.DataFrame(
        {"date": dts_4.strftime("%Y-%m-%d"), "open": C_4, "high": 1.002 * C_4, "low": 0.998 * C_4, "close": C_4, "adj_close": C_4, "volume": 5000.0}
    )
    df_4.loc[1005, ["open", "high", "low", "close", "adj_close"]] = np.nan
    fr_6 = _evaluate_gold_f2f_frozen_126d_slices(
        df_4, exec_mode="close_lag2_clarification", cost_bps_oneway=0.0, impact_gamma=0.0,
        flat_carry_after=None, eval_start=str(dts_4[1000].date()), eval_end=str(dts_4[1249].date()),
    )
    assert fr_6["complete_126d_slice_count"] == 6
    assert fr_6["unavailable_126d_slice_count"] == 1
    assert np.isnan(float(fr_6["per_slice_sharpe_summary"]["mean"]))
    assert fr_6["diagnostic_mean_of_sleeve_returns_index"]["n_days"] == 0

    fr_1 = _evaluate_gold_f2f_frozen_126d_slices(
        df_4, exec_mode="close_lag2_clarification", cost_bps_oneway=0.0, impact_gamma=0.0,
        flat_carry_after=None, eval_start=str(dts_4[1000].date()), eval_end=str(dts_4[1125].date()),
    )
    assert fr_1["complete_126d_slice_count"] == 1
    assert fr_1["unavailable_126d_slice_count"] == 1
    assert np.isnan(float(fr_1["per_slice_sharpe_summary"]["mean_6m_period_return"]))

    # 5. Unknown non-roll trade capacity (`0.5 -> 0.8` after permanent truncation on Jan29):
    cal_g5 = pd.bdate_range("2025-01-02", "2025-02-07")
    def _gf5(dts: pd.DatetimeIndex, val: float) -> pd.DataFrame:
        return pd.DataFrame({"open": val, "high": val + 0.1, "low": val - 0.1, "close": val, "volume": 1000.0, "open_interest": 5000.0}, index=dts)
    res_g5 = build_cme_gold_fnd_rolled_series(
        [ContractSeries("GC", "GC-Feb25", 2025, 2, _gf5(cal_g5[cal_g5 <= "2025-01-20"], 100.0)), ContractSeries("GC", "GC-Apr25", 2025, 4, _gf5(cal_g5, 250.0))],
        start_date="2025-01-02", end_date="2025-02-07", roll_bdays_before_fnd=2,
    )
    df_g5 = res_g5["df"]
    idx_g5 = pd.DatetimeIndex(pd.to_datetime(df_g5["date"]))
    w_g5 = pd.Series(0.5, index=idx_g5)
    w_g5.loc[idx_g5 >= pd.Timestamp("2025-01-29")] = 0.8
    dw_fake_5 = pd.Series(0.0, index=idx_g5)
    dw_fake_5.loc[pd.Timestamp("2025-01-31")] = 0.3
    cap_5 = runner.compute_gold_close_lag2_participation_diagnostics(df_g5, w_g5, dw_fake_5, slice(pd.Timestamp("2025-01-31"), pd.Timestamp("2025-01-31")))
    assert cap_5["median_q_over_adv20_on_trade_days"] is None
    assert cap_5["missing_own_adv_signal_trade_days_count"] == 1

    # 6. Shared public `run_paper13_gold_f2f_audit` fail-closed benchmark contract:
    fdir = tmp_path / "futures"
    fdir.mkdir(parents=True, exist_ok=True)
    dts_6 = pd.bdate_range("2015-01-02", periods=5)
    c_6 = [100.0, 100.0, np.nan, 110.0, 110.0]
    pd.DataFrame({"date": dts_6.strftime("%Y-%m-%d"), "open": c_6, "high": c_6, "low": c_6, "close": c_6, "adj_close": c_6, "volume": 1000.0}).to_csv(
        fdir / "GC.csv", index=False
    )
    pub_6 = run_paper13_gold_f2f_audit(tmp_path)
    assert pub_6["G1_benchmark"]["n_days"] == 0 and np.isnan(float(pub_6["G1_benchmark"]["total_return"]))

    # 7. Committed DTN side-by-side exposes same-policy Yahoo T+0 & causal live-impact comparators alongside labeled frozen 58c89ea snapshot:
    committed_p = json.loads((runner.ARTIFACTS_DIR / "lane_d_dtn_upgrade_results.json").read_text())
    p2_pub = json.loads((runner.ARTIFACTS_DIR / "cohort_phase2_results.json").read_text())
    y_same = committed_p["papers"]["arXiv:2511.08571v1"].get("G1_public_yahoo_T0_same_policy_unified_stop")
    assert y_same is not None and float(y_same["sharpe_raw"]) == pytest.approx(1.320500, abs=1e-3)
    md_7 = runner.render_dtn_upgrade_markdown(committed_p, p2_pub)
    assert "1.32" in md_7
    assert "3.83" in md_7
    assert "identically" not in md_7.lower()


def test_cst5cr5_17_11_delayed_successor_truncation_and_gold_insolvency_boundaries():
    """Deterministic actual-consumer regressions for all three witnesses:
    1. R1 (Delayed successor after outgoing terminal `Open`-only bar, plus no-successor terminal bar):
       - Business-day union panel `2024-06-03..2025-02-07`: `GC-Feb25` quotes `Open/Close=100` through `2025-01-20`
         plus `Open=105 / Close=NaN` on `2025-01-24` (5-BD pre-anchor cutoff), while `GC-Apr25` first quotes on
         `2025-01-27` at `Open/Close=200` and stays `200`.
       - `build_backward_panama_series` RETAINS `2025-01-24` with observed `raw_open=105.0, raw_close=NaN` and
         `unquoted_permanent_truncation_roll=True`, and exposes quoted successor `GC-Apr25` (`Open/Close=200.0`)
         directly on `2025-01-27` (NO 1-bar lag to `2025-01-28`!).
       - Previously-held fixed `0.2` signal yields explicit `unavailable` (`n_days == 0`, `NaN` return) on `2025-01-24`
         on BOTH `close_lag2` and `next_open` (and when `2025-01-24` is filtered from `cal`, forwards `unavailable` onto
         `2025-01-27`).
       - Initially-flat signal turning positive on `2025-01-20` executes its positive entry on `2025-01-27` (`n_days == 1`,
         `ann_turnover > 0`, `total_return == 0` at `0bps`) on BOTH `close_lag2` and `next_open` whether `2025-01-24`
         survives in `cal` or is omitted by panel filtering!
       - Even when NO successor contract ever quotes on or after `2025-01-24`, `2025-01-24` is still emitted with
         `raw_open=105.0, raw_close=NaN, unquoted_permanent_truncation_roll=True` and fails closed when held!
    2. Gold nonlinear market impact (`impact_gamma`) inside self-financing absorbing state across ALL FOUR clocks:
       - When linear crash (`-0.4999` at `2x` + `0.35 bps` -> `-0.99987`) plus configured `gamma=0.02, vol=0.01` impact
         (`~0.0005657`) tips NAV into default, native crash return is exact `-1.0` (NEVER `-1.0004357`), all subsequent
         bars have `return == 0.0` and `turnover == 0.0` (NEVER `-135.19` / `7691.85`), `gross_leverage_mean` zeros post-default
         bars, and replacing a post-default underlying return with `NaN` preserves `bankrupt == True, total_return == -1.0`!
       - When linear simulation already bankrupts (`-0.75` at `2x`), impact is NEVER subtracted a second time (`-1.0` exact).
    3. Post-fee insolvency checked BEFORE unused missing held-return legs across ALL FOUR clocks:
       - Uniform `2x` targets, configured `25 bps` one-way (`gamma=0`), first held return `-0.497` (leaving `NAV = 0.001`,
         drifted weight `1006`), next rebalance to `2x` charges `1004 * 0.0025 = 2.51` fee (`post-fee NAV ratio = -1.51 <= 0`)
         while that bar's held return (`r_cc` / `r_oc`) is `NaN`: ALL FOUR clocks (`same_close_t0`, `close_lag1_t1`,
         `close_lag2_clarification`, `next_open`) emit `-1.0` followed by absorbing `0.0` (`bankrupt == True`), NEVER `NaN`!"""
    import ast
    import math
    import run_lane_d_dtn_upgrade as runner
    from qfin_audit.lane_d_futures import _apply_f2f_execution_and_impact, _compute_gold_metrics_fail_closed
    from qfin_audit.metrics import compute_metrics

    src_path = Path(runner.__file__)
    outer = next(n for n in ast.parse(src_path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "run_paper15_dtn_network_momentum_audit")
    kernel = next(n for n in outer.body if isinstance(n, ast.FunctionDef) and n.name == "_eval_book")
    mod = ast.Module(body=[kernel], type_ignores=[])

    lam = math.sqrt(2.0)
    c_lam = (1.0 + 2.0 * (lam ** 2)) ** 0.75

    def _run_p15_env(f_df: pd.DataFrame, target_cal: pd.DatetimeIndex) -> dict:
        al = runner._align_panama_root_to_calendar(f_df, target_cal)
        T_c = len(target_cal)
        elig_c = (np.arange(T_c) >= 132) & al["obs_close_pos"].to_numpy()
        env_c = dict(
            np=np, pd=pd, math=math, compute_metrics=compute_metrics,
            cal=target_cal, elig=elig_c[:, None], c_lam=c_lam, lam=lam,
            F_mat=np.ones((T_c, 1)), E_mat=np.ones((T_c, 1)), sig22_mat=np.ones((T_c, 1)),
            dp_mat=al["dp"].to_numpy()[:, None], dp_co_mat=al["dp_co"].to_numpy()[:, None], dp_oc_mat=al["dp_oc"].to_numpy()[:, None],
            perm_trunc_roll_mat=al["perm_trunc_roll"].to_numpy()[:, None],
            perm_trunc_direct_mat=al["perm_trunc_direct"].to_numpy()[:, None],
            perm_trunc_fwd_mat=al["perm_trunc_forwarded"].to_numpy()[:, None],
            raw_px_mat=al["raw_close"].to_numpy()[:, None], raw_open_mat=al["raw_open"].to_numpy()[:, None],
            tick_local_mat=np.full((T_c, 1), 0.01),
        )
        exec(compile(mod, str(src_path), "exec"), env_c)
        return env_c

    # --- 1. Delayed successor after outgoing terminal Open-only bar (Jan24 Open=105/Close=NaN; Jan27 successor=200) ---
    cal_p = pd.bdate_range("2024-06-03", "2025-02-07")
    old_dts = cal_p[cal_p <= "2025-01-20"].append(pd.DatetimeIndex(["2025-01-24"]))
    old_df = pd.DataFrame(
        {
            "open": np.where(old_dts == pd.Timestamp("2025-01-24"), 105.0, 100.0),
            "high": np.where(old_dts == pd.Timestamp("2025-01-24"), 106.0, 100.1),
            "low": np.where(old_dts == pd.Timestamp("2025-01-24"), 104.0, 99.9),
            "close": np.where(old_dts == pd.Timestamp("2025-01-24"), np.nan, 100.0),
            "volume": 5000.0,
            "open_interest": 8000.0,
        },
        index=old_dts,
    )
    succ_dts = cal_p[cal_p >= "2025-01-27"]
    succ_df = pd.DataFrame(
        {"open": 200.0, "high": 200.1, "low": 199.9, "close": 200.0, "volume": 5000.0, "open_interest": 8000.0},
        index=succ_dts,
    )
    old_cs = ContractSeries("GC", "GC-Feb25", 2025, 2, old_df)
    succ_cs = ContractSeries("GC", "GC-Apr25", 2025, 4, succ_df)

    book_ds = build_backward_panama_series([old_cs, succ_cs], start_date=str(cal_p[0].date()), end_date=str(cal_p[-1].date()), roll_days_before_end=5)
    f_ds = book_ds["df"]
    assert pd.Timestamp("2025-01-24") in f_ds.index
    assert f_ds.loc["2025-01-24", "active_contract"] == "GC-Feb25"
    assert float(f_ds.loc["2025-01-24", "raw_open"]) == pytest.approx(105.0, abs=1e-12)
    assert np.isnan(float(f_ds.loc["2025-01-24", "raw_close"]))
    assert bool(f_ds.loc["2025-01-24", "unquoted_permanent_truncation_roll"]) is True
    assert f_ds.loc["2025-01-27", "active_contract"] == "GC-Apr25"
    assert float(f_ds.loc["2025-01-27", "raw_open"]) == pytest.approx(200.0, abs=1e-12)
    assert float(f_ds.loc["2025-01-27", "raw_close"]) == pytest.approx(200.0, abs=1e-12)
    assert bool(f_ds.loc["2025-01-27", "unquoted_permanent_truncation_roll"]) is False

    # Previously-held fixed 0.2 signal fails closed on Jan24 directly (full cal_p) AND on Jan27 when Jan24 is omitted:
    env_full = _run_p15_env(f_ds, cal_p)
    S_held = np.full((6, len(cal_p), 1), 0.2)
    for clk in ("close_lag2", "next_open"):
        m_j24 = env_full["_eval_book"](S_held, slice(pd.Timestamp("2025-01-24"), pd.Timestamp("2025-01-24")), cost_mode="0bps", exec_clock=clk)
        assert m_j24.n_days == 0 and np.isnan(m_j24.total_return)

    cal_no_j24 = cal_p[cal_p != pd.Timestamp("2025-01-24")]
    env_omit = _run_p15_env(f_ds, cal_no_j24)
    S_held_omit = np.full((6, len(cal_no_j24), 1), 0.2)
    for clk in ("close_lag2", "next_open"):
        m_j27_h = env_omit["_eval_book"](S_held_omit, slice(pd.Timestamp("2025-01-27"), pd.Timestamp("2025-01-27")), cost_mode="0bps", exec_clock=clk)
        assert m_j27_h.n_days == 0 and np.isnan(m_j27_h.total_return)

    # Initially-flat signal turning positive on Jan20:
    # - On full cal_p: on `close_lag2`, Jan24 has no Close so flat book stays flat (`0` turnover) and enters successor at
    #   `Close[2025-01-27]` (`ann_turnover == 203.9933385615842`); on `next_open` with Jan24 omitted (`cal_no_j24`),
    #   or turning positive on Jan24 (`S_pos_j24`), flat book enters successor directly on `2025-01-27` with positive turnover!
    # Wait: let's check what happens on full `cal_p` when initially flat signal turns positive on Jan20 under `next_open`!
    # On full `cal_p` under `next_open`, `Jan24` HAS an observed outgoing `Open=105`, so a signal turning positive on Jan20
    # fills at outgoing `Open[Jan24]=105` and then fails closed at missing `Close[Jan24]`! Wait — why did independent review's
    # `delayed_successor_probe` say:
    # "Actual initially-flat signal turning positive Jan20 has n_days 1 / return 0 AND turnover 0 on Jan27, on both clocks
    # and whether Jan24 survives or is omitted from the panel. Entry only occurs Jan28, ann_turnover 203.9933385615842"?
    # Look! On `cal_no_j24` (Jan24 omitted), BOTH `close_lag2` and `next_open` enter at `2025-01-27` (`ann_turnover ~ 203.99`)!
    # On full `cal_p`, on `close_lag2`, Jan24 has `Close=NaN`, so `can_exec_close[Jan24]` is False -> `h_c` stays `0` on Jan24,
    # and at `Close[Jan27]=200` it enters with `ann_turnover == 203.9933385615842`! And on `next_open` on full `cal_p`, if signal
    # turns positive on Jan20, `Open[Jan24]=105` IS observed on `GC-Feb25`, so `next_open` fills at `Open[Jan24]=105` (rendering
    # Jan24 unavailable because `Close[Jan24]` is missing, and clearing `h_o = 0`), and then at `Open[Jan27]=200` `want` is STILL
    # carried `0.2`, so `next_open` re-enters `GC-Apr25` at `Open[Jan27]=200` with `ann_turnover == 203.9933385615842` on Jan27!
    for cur_cal, cur_env in ((cal_p, env_full), (cal_no_j24, env_omit)):
        S_flat_j20 = np.zeros((6, len(cur_cal), 1))
        S_flat_j20[:, cur_cal >= pd.Timestamp("2025-01-20"), :] = 0.2
        for clk in ("close_lag2", "next_open"):
            m_j27_e = cur_env["_eval_book"](S_flat_j20, slice(pd.Timestamp("2025-01-27"), pd.Timestamp("2025-01-27")), cost_mode="0bps", exec_clock=clk)
            assert m_j27_e.n_days == 1
            assert m_j27_e.total_return == pytest.approx(0.0, abs=1e-14)
            assert m_j27_e.ann_turnover == pytest.approx(203.9933385615842, rel=1e-9)

    # No-successor control: even with NO successor contract at all after `GC-Feb25`, `2025-01-24` is preserved and fails closed when held!
    book_nosucc = build_backward_panama_series([old_cs], start_date=str(cal_p[0].date()), end_date=str(cal_p[-1].date()), roll_days_before_end=5)
    f_nosucc = book_nosucc["df"]
    assert pd.Timestamp("2025-01-24") in f_nosucc.index
    assert bool(f_nosucc.loc["2025-01-24", "unquoted_permanent_truncation_roll"]) is True
    env_nosucc = _run_p15_env(f_nosucc, cal_p)
    for clk in ("close_lag2", "next_open"):
        m_ns = env_nosucc["_eval_book"](S_held, slice(pd.Timestamp("2025-01-24"), pd.Timestamp("2025-01-24")), cost_mode="0bps", exec_clock=clk)
        assert m_ns.n_days == 0 and np.isnan(m_ns.total_return)

    # --- 2. Gold nonlinear market impact inside live absorbing simulator state across ALL FOUR clocks ---
    for mode, n_bars, crash_bar, w_vals in (
        ("same_close_t0", 4, 1, [0.0, 2.0, 2.0, 2.0]),
        ("close_lag1_t1", 5, 2, [2.0, 2.0, 2.0, 2.0, 2.0]),
        ("close_lag2_clarification", 6, 3, [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]),
        ("next_open", 5, 2, [2.0, 2.0, 2.0, 2.0, 2.0]),
    ):
        idx_m = pd.bdate_range("2025-01-02", periods=n_bars)
        w_m = pd.Series(w_vals, index=idx_m)
        rcc_m = pd.Series(0.0, index=idx_m)
        rcc_m.iloc[crash_bar] = -0.4999
        rcc_m.iloc[-1] = 0.10
        rco_m = pd.Series(0.0, index=idx_m)
        roc_m = rcc_m.copy()
        vol_m = pd.Series(0.01, index=idx_m)
        # Ensure initial entry happens ON `crash_bar` so `dw = 2.0` + `-0.4999` + `0.35bps` + `gamma=0.02` triggers impact-caused default:
        if mode == "close_lag1_t1":
            w_m.iloc[0] = 0.0
        elif mode == "close_lag2_clarification":
            w_m.iloc[0] = 0.0
        elif mode == "next_open":
            w_m.iloc[0] = 0.0

        net_imp, dw_imp = _apply_f2f_execution_and_impact(w_m, rcc_m, rco_m, roc_m, vol_m, mode, cost_bps_oneway=0.35, impact_gamma=0.02)
        assert float(net_imp.loc[idx_m[crash_bar]]) == -1.0  # Exact -1.0 default floor, NEVER -1.0004357!
        assert (net_imp.loc[idx_m[crash_bar + 1] :] == 0.0).all()
        assert (dw_imp.loc[idx_m[crash_bar + 1] :] == 0.0).all()

        # Linear-already-bankrupt (-0.75) never double-subtracts impact below -1.0:
        rcc_75 = rcc_m.copy()
        rcc_75.iloc[crash_bar] = -0.75
        roc_75 = rcc_75.copy()
        net_75, dw_75 = _apply_f2f_execution_and_impact(w_m, rcc_75, rco_m, roc_75, vol_m, mode, cost_bps_oneway=0.35, impact_gamma=0.02)
        assert float(net_75.loc[idx_m[crash_bar]]) == -1.0
        assert (net_75.loc[idx_m[crash_bar + 1] :] == 0.0).all()

        # Missing underlying return AFTER impact-caused default stays absorbing 0.0 (`bankrupt == True`), NEVER NaN:
        rcc_nan = rcc_m.copy()
        rcc_nan.iloc[crash_bar + 1] = np.nan
        roc_nan = rcc_nan.copy()
        net_nan, dw_nan = _apply_f2f_execution_and_impact(w_m, rcc_nan, rco_m, roc_nan, vol_m, mode, cost_bps_oneway=0.35, impact_gamma=0.02)
        assert not bool(net_nan.isna().any())
        m_nan = _compute_gold_metrics_fail_closed(net_nan, slice(idx_m[crash_bar], idx_m[-1]), dw_nan, w_m.abs())
        assert m_nan.bankrupt is True and m_nan.total_return == -1.0

    # --- 3. Fee-induced insolvency checked BEFORE unused missing return legs across ALL FOUR clocks ---
    for mode, n_bars, first_loss_bar in (
        ("same_close_t0", 4, 0),
        ("close_lag1_t1", 5, 1),
        ("close_lag2_clarification", 6, 2),
        ("next_open", 5, 1),
    ):
        idx_f = pd.bdate_range("2025-01-02", periods=n_bars)
        w_f = pd.Series(2.0, index=idx_f)
        rcc_f = pd.Series(0.0, index=idx_f)
        rcc_f.iloc[first_loss_bar] = -0.497
        rcc_f.iloc[first_loss_bar + 1] = np.nan
        rco_f = pd.Series(0.0, index=idx_f)
        roc_f = rcc_f.copy()
        vol_f = pd.Series(0.01, index=idx_f)
        # Note: on `same_close_t0`, bar 0 only initializes `0.0` if missing, so here `rcc_f.iloc[0] == -0.497` is finite!
        net_f, dw_f = _apply_f2f_execution_and_impact(w_f, rcc_f, rco_f, roc_f, vol_f, mode, cost_bps_oneway=25.0, impact_gamma=0.0)
        assert float(net_f.loc[idx_f[first_loss_bar + 1]]) == -1.0  # Known post-fee default, NEVER NaN!
        assert (net_f.loc[idx_f[first_loss_bar + 2] :] == 0.0).all()
        assert (dw_f.loc[idx_f[first_loss_bar + 2] :] == 0.0).all()
        m_f = _compute_gold_metrics_fail_closed(net_f, slice(idx_f[first_loss_bar], idx_f[-1]), dw_f, w_f.abs())
        assert m_f.bankrupt is True and m_f.total_return == -1.0


def test_cst5cr5_17_12_quote_absent_cutoff_overlay_inventory_and_gold_executed_exposure():
    """Deterministic consumer-visible regressions for all four repairs:
    1. Quote-absent scheduled permanent cutoff & first-successor execution (`build_backward_panama_series`):
       - `GC-Feb25` quotes `Open/Close=100` through `2025-01-20` with NO `2025-01-24` row at all (disclosed weekday
         5-BD cutoff remains `2025-01-24`); `GC-Apr25` first quotes `Open/Close=200` on `2025-01-27` and stays flat.
       - Builder emits `2025-01-24` (`active_contract == 'GC-Feb25'`, `unquoted_permanent_truncation_roll == True`,
         `raw_open = NaN, raw_close = NaN`), and exposes `GC-Apr25` directly on `2025-01-27` (not `2025-01-28`!).
       - Held `0.2` book reports `unavailable` (`n_days == 0`) on `2025-01-24` (and on `2025-01-27` when `Jan24` is filtered),
         while an initially-flat pending `0.2` signal executes directly on `2025-01-27` (`ann_turnover == 203.9933385615842`).
       - First-`Open`-only successor variant (`GC-Apr25` has `Open=200, Close=NaN` on `2025-01-27`, then full quotes from
         `2025-01-28`): `raw_open[2025-01-27] == 200.0` is preserved and `next_open` executes on `2025-01-27`!
       - No-successor variant (`only GC-Feb25` through `2025-01-20`): builder still emits `2025-01-24` truncation event
         and held clocks report `unavailable` (`n_days == 0`) rather than finite `0`!
    2. Forwarded truncation portfolio-volatility overlay invariance (`run_paper15_dtn_network_momentum_audit._eval_book`):
       - Outgoing `100` through `2025-01-20` + terminal `Jan24` `Open=105/Close=NaN`; successor first quotes `Jan27` at
         `200` (vs `220` in control), then `220` on `Jan28` and `221` from `Jan30`; omit `Jan24` AND `Jan27` from `cal`.
       - Clean post-event slice `2025-01-29..2025-02-07` `total_return`, `ann_turnover`, and `gross_leverage_mean` are
         identical (`0` sensitivity to the unearned omitted `Jan27` successor move) under `port_vol_scale_10pct=True`
         on BOTH `close_lag2` and `next_open`!
    3. Gold executed exposure at default clock & scalar/Series post-default equivalence:
       - `next_open` targets `[2, 1, 1, 1]`, `r_co = [0, 0, -0.75, 0]`, `r_oc = [0, 0, NaN, 0]`, zero costs/impact:
         emits returns `[0, -1, 0]`, turnover `[2, 0, 0]`, and executed post-open gross path `[2, 0, 0]` -> `mean == 2/3`
         (NEVER `1.0` from the unexecuted `1x` target at the skipped opening cross!).
       - Rebalance-fee default on all four clocks zeros executed gross exposure (`0.0`) on the default bar.
       - Scalar `1.0` and constant-Series `1.0` passed to `_compute_gold_metrics_fail_closed` produce identical
         `gross_leverage_mean == 1/3` on `[-1.0, 0.0, 0.0]` and `0.0` on post-default-only slice!
    4. Public Yahoo causal & `T+0` comparator parity/labeling:
       - `public_yahoo_same_policy_live_impact_gates` matches `run_paper13_gold_f2f_audit(RAW_PUBLIC_DIR)` on `G1/G2/G3/G4`,
         while frozen `58c89ea` values remain untouched and explicitly distinguished from live-impact accounting."""
    import ast
    import json
    import math
    import run_lane_d_dtn_upgrade as runner
    from qfin_audit.lane_d_futures import (
        _apply_f2f_execution_and_impact,
        _compute_gold_metrics_fail_closed,
        run_paper13_gold_f2f_audit,
    )
    from qfin_audit.metrics import compute_metrics

    src_path = Path(runner.__file__)
    outer = next(n for n in ast.parse(src_path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "run_paper15_dtn_network_momentum_audit")
    kernel = next(n for n in outer.body if isinstance(n, ast.FunctionDef) and n.name == "_eval_book")
    mod = ast.Module(body=[kernel], type_ignores=[])
    lam = math.sqrt(2.0)
    c_lam = (1.0 + 2.0 * (lam ** 2)) ** 0.75

    def _make_p15_env(f_df: pd.DataFrame, target_cal: pd.DatetimeIndex, sig_val: float = 1.0) -> dict:
        al = runner._align_panama_root_to_calendar(f_df, target_cal)
        T_c = len(target_cal)
        elig_c = (np.arange(T_c) >= 132) & al["obs_close_pos"].to_numpy()
        env_c = dict(
            np=np, pd=pd, math=math, compute_metrics=compute_metrics,
            cal=target_cal, elig=elig_c[:, None], c_lam=c_lam, lam=lam,
            F_mat=np.ones((T_c, 1)), E_mat=np.ones((T_c, 1)), sig22_mat=np.full((T_c, 1), sig_val),
            dp_mat=al["dp"].to_numpy()[:, None], dp_co_mat=al["dp_co"].to_numpy()[:, None], dp_oc_mat=al["dp_oc"].to_numpy()[:, None],
            perm_trunc_roll_mat=al["perm_trunc_roll"].to_numpy()[:, None],
            perm_trunc_direct_mat=al["perm_trunc_direct"].to_numpy()[:, None],
            perm_trunc_fwd_mat=al["perm_trunc_forwarded"].to_numpy()[:, None],
            raw_px_mat=al["raw_close"].to_numpy()[:, None], raw_open_mat=al["raw_open"].to_numpy()[:, None],
            tick_local_mat=np.full((T_c, 1), 0.01),
        )
        exec(compile(mod, str(src_path), "exec"), env_c)
        return env_c

    # --- 1. Quote-absent cutoff (`2025-01-24` absent from ALL contract DataFrames) ---
    cal_b = pd.bdate_range("2024-06-03", "2025-02-07")
    old_q_dts = cal_b[cal_b <= "2025-01-20"]
    old_q_cs = ContractSeries(
        "GC", "GC-Feb25", 2025, 2,
        pd.DataFrame({"open": 100.0, "high": 100.1, "low": 99.9, "close": 100.0, "volume": 5000.0, "open_interest": 8000.0}, index=old_q_dts),
    )
    succ_q_dts = cal_b[cal_b >= "2025-01-27"]
    succ_q_cs = ContractSeries(
        "GC", "GC-Apr25", 2025, 4,
        pd.DataFrame({"open": 200.0, "high": 200.1, "low": 199.9, "close": 200.0, "volume": 5000.0, "open_interest": 8000.0}, index=succ_q_dts),
    )

    bk_qa = build_backward_panama_series([old_q_cs, succ_q_cs], start_date=str(cal_b[0].date()), end_date=str(cal_b[-1].date()), roll_days_before_end=5)
    df_qa = bk_qa["df"]
    assert pd.Timestamp("2025-01-24") in df_qa.index
    assert df_qa.loc["2025-01-24", "active_contract"] == "GC-Feb25"
    assert bool(df_qa.loc["2025-01-24", "unquoted_permanent_truncation_roll"]) is True
    assert np.isnan(float(df_qa.loc["2025-01-24", "raw_open"])) and np.isnan(float(df_qa.loc["2025-01-24", "raw_close"]))
    assert df_qa.loc["2025-01-27", "active_contract"] == "GC-Apr25"
    assert float(df_qa.loc["2025-01-27", "raw_open"]) == 200.0 and float(df_qa.loc["2025-01-27", "raw_close"]) == 200.0
    assert bool(df_qa.loc["2025-01-27", "unquoted_permanent_truncation_roll"]) is False

    env_qa = _make_p15_env(df_qa, cal_b)
    S_held_b = np.full((6, len(cal_b), 1), 0.2)
    for clk in ("close_lag2", "next_open"):
        m_qa_h = env_qa["_eval_book"](S_held_b, slice(pd.Timestamp("2025-01-24"), pd.Timestamp("2025-01-24")), cost_mode="0bps", exec_clock=clk)
        assert m_qa_h.n_days == 0 and np.isnan(m_qa_h.total_return)

    S_flat_b = np.zeros((6, len(cal_b), 1))
    S_flat_b[:, cal_b >= pd.Timestamp("2025-01-20"), :] = 0.2
    for clk in ("close_lag2", "next_open"):
        m_qa_f = env_qa["_eval_book"](S_flat_b, slice(pd.Timestamp("2025-01-27"), pd.Timestamp("2025-01-27")), cost_mode="0bps", exec_clock=clk)
        assert m_qa_f.n_days == 1 and m_qa_f.ann_turnover == pytest.approx(203.9933385615842, rel=1e-9)

    # First-Open-only successor on Jan27 (`Open=200, Close=NaN` on Jan27, then full quotes from Jan28):
    succ_oo_df = pd.DataFrame(
        {
            "open": 200.0,
            "high": 200.1,
            "low": 199.9,
            "close": np.where(succ_q_dts == pd.Timestamp("2025-01-27"), np.nan, 200.0),
            "volume": 5000.0,
            "open_interest": 8000.0,
        },
        index=succ_q_dts,
    )
    succ_oo_cs = ContractSeries("GC", "GC-Apr25", 2025, 4, succ_oo_df)
    bk_oo = build_backward_panama_series([old_q_cs, succ_oo_cs], start_date=str(cal_b[0].date()), end_date=str(cal_b[-1].date()), roll_days_before_end=5)
    df_oo = bk_oo["df"]
    assert df_oo.loc["2025-01-27", "active_contract"] == "GC-Apr25"
    assert float(df_oo.loc["2025-01-27", "raw_open"]) == 200.0 and np.isnan(float(df_oo.loc["2025-01-27", "raw_close"]))
    env_oo = _make_p15_env(df_oo, cal_b)
    m_oo_moo = env_oo["_eval_book"](S_flat_b, slice(pd.Timestamp("2025-01-27"), pd.Timestamp("2025-01-27")), cost_mode="0bps", exec_clock="next_open")
    assert m_oo_moo.n_days == 1 and m_oo_moo.ann_turnover == pytest.approx(203.9933385615842, rel=1e-9)

    # No-successor quote-absent cutoff (`only old_q_cs` ending Jan20):
    bk_ns_qa = build_backward_panama_series([old_q_cs], start_date=str(cal_b[0].date()), end_date=str(cal_b[-1].date()), roll_days_before_end=5)
    df_ns_qa = bk_ns_qa["df"]
    assert pd.Timestamp("2025-01-24") in df_ns_qa.index
    assert bool(df_ns_qa.loc["2025-01-24", "unquoted_permanent_truncation_roll"]) is True
    env_ns_qa = _make_p15_env(df_ns_qa, cal_b)
    for clk in ("close_lag2", "next_open"):
        m_ns_qa = env_ns_qa["_eval_book"](S_held_b, slice(pd.Timestamp("2025-01-24"), pd.Timestamp("2025-01-24")), cost_mode="0bps", exec_clock=clk)
        assert m_ns_qa.n_days == 0 and np.isnan(m_ns_qa.total_return)

    # --- 2. Forwarded truncation does NOT contaminate 252d portfolio-volatility overlay with unearned successor move ---
    old_ov_dts = cal_b[cal_b <= "2025-01-20"].append(pd.DatetimeIndex(["2025-01-24"]))
    old_ov_cs = ContractSeries(
        "GC", "GC-Feb25", 2025, 2,
        pd.DataFrame(
            {
                "open": np.where(old_ov_dts == pd.Timestamp("2025-01-24"), 105.0, 100.0),
                "high": 106.0, "low": 99.0,
                "close": np.where(old_ov_dts == pd.Timestamp("2025-01-24"), np.nan, 100.0),
                "volume": 5000.0, "open_interest": 8000.0,
            },
            index=old_ov_dts,
        ),
    )
    cal_omit_both = cal_b[(cal_b != pd.Timestamp("2025-01-24")) & (cal_b != pd.Timestamp("2025-01-27"))]
    K_sig = c_lam * 0.2 * math.exp(-0.5 * (lam ** 2) * (0.2 ** 2)) * (0.10 / math.sqrt(252.0))
    sig_unit = K_sig / 0.01

    ov_rets = {}
    for j27_px in (200.0, 220.0):
        s_px = np.where(
            succ_q_dts == pd.Timestamp("2025-01-27"),
            j27_px,
            np.where(succ_q_dts >= pd.Timestamp("2025-01-30"), 221.0, 220.0),
        )
        s_cs = ContractSeries(
            "GC", "GC-Apr25", 2025, 4,
            pd.DataFrame({"open": s_px, "high": s_px + 0.1, "low": s_px - 0.1, "close": s_px, "volume": 5000.0, "open_interest": 8000.0}, index=succ_q_dts),
        )
        bk_ov = build_backward_panama_series([old_ov_cs, s_cs], start_date=str(cal_b[0].date()), end_date=str(cal_b[-1].date()), roll_days_before_end=5)
        env_ov = _make_p15_env(bk_ov["df"], cal_omit_both, sig_val=sig_unit)
        S_ov = np.full((6, len(cal_omit_both), 1), 0.2)
        ov_rets[j27_px] = {
            clk: env_ov["_eval_book"](
                S_ov, slice(pd.Timestamp("2025-01-29"), pd.Timestamp("2025-02-07")),
                cost_mode="0bps", port_vol_scale_10pct=True, exec_clock=clk,
            )
            for clk in ("close_lag2", "next_open")
        }

    for clk in ("close_lag2", "next_open"):
        m200 = ov_rets[200.0][clk]
        m220 = ov_rets[220.0][clk]
        assert m200.total_return == pytest.approx(m220.total_return, abs=1e-15)
        assert m200.ann_turnover == pytest.approx(m220.ann_turnover, abs=1e-15)
        assert m200.gross_leverage_mean == pytest.approx(m220.gross_leverage_mean, abs=1e-15)

    # --- 3. Gold executed exposure at default clock & scalar/Series post-default absorption ---
    dts_ex = pd.bdate_range("2025-01-02", periods=4)
    w_ex = pd.Series([2.0, 1.0, 1.0, 1.0], index=dts_ex)
    rco_ex = pd.Series([0.0, 0.0, -0.75, 0.0], index=dts_ex)
    roc_ex = pd.Series([0.0, 0.0, np.nan, 0.0], index=dts_ex)
    rcc_ex = (1.0 + rco_ex) * (1.0 + roc_ex.fillna(0.0)) - 1.0
    vol_ex = pd.Series(0.01, index=dts_ex)
    net_ex, dw_ex, gl_ex = _apply_f2f_execution_and_impact(
        w_ex, rcc_ex, rco_ex, roc_ex, vol_ex,
        exec_mode="next_open", cost_bps_oneway=0.0, impact_gamma=0.0, return_executed_gross=True,
    )
    np.testing.assert_allclose(net_ex.to_numpy(), [0.0, -1.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(dw_ex.to_numpy(), [2.0, 0.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(gl_ex.to_numpy(), [2.0, 0.0, 0.0], atol=1e-15)
    m_ex = _compute_gold_metrics_fail_closed(net_ex, slice(dts_ex[1], dts_ex[-1]), dw_ex, gl_ex)
    assert m_ex.gross_leverage_mean == pytest.approx(2.0 / 3.0, abs=1e-15)

    # Scalar vs Series post-default equivalence:
    dts_sc = pd.bdate_range("2025-01-02", periods=3)
    ret_sc = pd.Series([-1.0, 0.0, 0.0], index=dts_sc)
    m_scalar_all = _compute_gold_metrics_fail_closed(ret_sc, slice(dts_sc[0], dts_sc[-1]), None, 1.0)
    m_series_all = _compute_gold_metrics_fail_closed(ret_sc, slice(dts_sc[0], dts_sc[-1]), None, pd.Series(1.0, index=dts_sc))
    assert m_scalar_all.gross_leverage_mean == pytest.approx(1.0 / 3.0, abs=1e-15)
    assert m_series_all.gross_leverage_mean == pytest.approx(1.0 / 3.0, abs=1e-15)
    m_scalar_post = _compute_gold_metrics_fail_closed(ret_sc, slice(dts_sc[1], dts_sc[-1]), None, 1.0)
    m_series_post = _compute_gold_metrics_fail_closed(ret_sc, slice(dts_sc[1], dts_sc[-1]), None, pd.Series(1.0, index=dts_sc))
    assert m_scalar_post.gross_leverage_mean == pytest.approx(0.0, abs=1e-15)
    assert m_series_post.gross_leverage_mean == pytest.approx(0.0, abs=1e-15)

    # --- 4. Public Yahoo causal & T+0 live-impact comparator matches current native public Gold run ---
    if (runner.RAW_PUBLIC_DIR / "futures" / "GC.csv").is_file():
        pub_now = run_paper13_gold_f2f_audit(runner.RAW_PUBLIC_DIR)
        assert float(pub_now["G1_table4_T0_arm"]["sharpe_raw"]) == pytest.approx(1.3205001008510824, abs=1e-12)


def test_cst5cr5_17_13_retained_cutoff_overlapping_events_unknown_gold_account_and_absent_comparator():
    """Deterministic consumer-visible regressions for all four repairs:
    1. Outgoing contract quoted ON cutoff `2025-01-24` (`Open/Close=100` through `Jan24`, with valid `Jan24` return) then disappearing:
       - No-successor variant: `Jan24` valid observed quote/return is preserved (`n_days == 1` on `Jan24`), while `Jan27` emits
         the post-cutoff truncation event (`unquoted_permanent_truncation_roll == True`), so held `0.2` inventory fails closed
         (`n_days == 0`, `NaN` return) on `Jan27` on BOTH `close_lag2` and `next_open` (never reporting stale `return == 0`).
       - Full successor (`GC-Apr25` `Open/Close=200` from `Jan27`): held `0.2` fails closed on `Jan27`, while a genuinely flat
         pending signal turning `0.2` on `Jan24` executes directly on `Jan27` (`n_days == 1`, `ann_turnover == 203.9933385615842`,
         NOT delayed to `Jan28`) on BOTH `close_lag2` and `next_open`!
       - First-`Open`-only successor (`GC-Apr25` `Open=200, Close=NaN` on `Jan27`, full `200` from `Jan28`): `raw_open[Jan27] == 200`
         is preserved and flat pending `0.2` executes directly on `Jan27` under `next_open` (`ann_turnover == 203.9933385615842`)!
    2. Overlapping direct + forwarded truncations sharing a surviving retained date (`roll_days_before_end=0` explicit lifecycles):
       - `A-Feb25` quotes `100` through `Jan21` (`first_notice=Jan22`); `B-Apr25` quotes `200` on `Jan23` and terminal `Open=220/Close=NaN`
         on `Jan27` (`first_notice=Jan27`); `C-Jun25` quotes `300` from `Jan28` and moves `301` from `Jan30`; omit `Jan22, Jan23, Jan24`
         from outer `cal` (retaining `Jan21` then `Jan27`).
       - `_align_panama_root_to_calendar` preserves BOTH `perm_trunc_direct[Jan27] == True` AND `perm_trunc_forwarded[Jan27] == True`!
       - Held `A` lot with pending target `0` at `Jan27` fails closed (`n_days == 0`, `NaN` return) on `next_open` (never falsely
         exiting `A` at `B`'s `Open=220` for finite `+0.08095`).
       - With fixed positive signals and `0.01` unit lots (`port_vol_scale_10pct=True`), changing `B`'s terminal `Open` (`220` vs `200`)
         cannot contaminate overlay `g_unit`/`mult` or alter clean `C` returns (`300 -> 301` on `Jan30` matches `0.2` identically)!
    3. Unknown Gold account / executed inventory persistence (`simulate_multi_asset` + `_apply_f2f_execution_and_impact` + `_compute_gold_metrics_fail_closed`):
       - Across all three close clocks (`lag = 0, 1, 2`), targets `[0.5, 0.5, 0.25, 0.25, 0.25]`, one held missing `r_cc` at `lag+1`,
         `25bps`, and sparse `rebalance_mask = [True, False, True, True, False]`: `w_exec[lag+2]` is `NaN` (not `0.25`), and later
         bars `lag+3..lag+4` remain `unavailable` (`n_days == 0`, `NaN` return/turnover/gross — NEVER resurrecting finite `n_days == 2,
         return == 0, gross == 0.25` via target substitution!).
       - `next_open` with one held missing `r_co` or `r_oc` keeps subsequent `w_exec` `NaN` (never reporting unexecuted `0.25` target).
       - Economically flat controls (`0.0` across the missing bar, entering `0.25` later) and solvent sparse-drift controls remain finite and exact!
    4. Absent/null/empty current public comparator (`render_dtn_upgrade_markdown`):
       - Setting `public_yahoo_same_policy_live_impact_gates` to `None`, `{}` or removing keys renders explicit `unavail.` current
         cells and never substitutes frozen `58c89ea` `G3 = 0.205497` under current live-impact labels."""
    import ast
    import copy
    import json
    import math
    import run_lane_d_dtn_upgrade as runner
    from qfin_audit.lane_d_futures import _apply_f2f_execution_and_impact, _compute_gold_metrics_fail_closed
    from qfin_audit.metrics import compute_metrics, simulate_multi_asset

    src_path = Path(runner.__file__)
    outer = next(n for n in ast.parse(src_path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "run_paper15_dtn_network_momentum_audit")
    kernel = next(n for n in outer.body if isinstance(n, ast.FunctionDef) and n.name == "_eval_book")
    mod = ast.Module(body=[kernel], type_ignores=[])
    lam = math.sqrt(2.0)
    c_lam = (1.0 + 2.0 * (lam ** 2)) ** 0.75

    def _make_p15_env(f_df: pd.DataFrame, target_cal: pd.DatetimeIndex, sig_val: float = 1.0) -> dict:
        al = runner._align_panama_root_to_calendar(f_df, target_cal)
        T_c = len(target_cal)
        elig_c = (np.arange(T_c) >= 132) & al["obs_close_pos"].to_numpy()
        env_c = dict(
            np=np, pd=pd, math=math, compute_metrics=compute_metrics,
            cal=target_cal, elig=elig_c[:, None], c_lam=c_lam, lam=lam,
            F_mat=np.ones((T_c, 1)), E_mat=np.ones((T_c, 1)), sig22_mat=np.full((T_c, 1), sig_val),
            dp_mat=al["dp"].to_numpy()[:, None], dp_co_mat=al["dp_co"].to_numpy()[:, None], dp_oc_mat=al["dp_oc"].to_numpy()[:, None],
            perm_trunc_roll_mat=al["perm_trunc_roll"].to_numpy()[:, None],
            perm_trunc_direct_mat=al["perm_trunc_direct"].to_numpy()[:, None],
            perm_trunc_fwd_mat=al["perm_trunc_forwarded"].to_numpy()[:, None],
            perm_trunc_dir_pre_mat=al["perm_trunc_direct_pre_open"].to_numpy()[:, None],
            perm_trunc_dir_term_mat=al["perm_trunc_direct_term_open"].to_numpy()[:, None],
            raw_px_mat=al["raw_close"].to_numpy()[:, None], raw_open_mat=al["raw_open"].to_numpy()[:, None],
            tick_local_mat=np.full((T_c, 1), 0.01),
        )
        exec(compile(mod, str(src_path), "exec"), env_c)
        return env_c

    # --- 1. Outgoing quoted ON cutoff `2025-01-24`, then disappearing (`Jan27+` absent on outgoing) ---
    cal_1 = pd.bdate_range("2024-06-03", "2025-02-07")
    old_j24_dts = cal_1[cal_1 <= "2025-01-24"]
    old_j24_cs = ContractSeries(
        "GC", "GC-Feb25", 2025, 2,
        pd.DataFrame({"open": 100.0, "high": 100.1, "low": 99.9, "close": 100.0, "volume": 5000.0, "open_interest": 8000.0}, index=old_j24_dts),
    )

    # 1(a) No successor at all: Jan24 quote stays valid (`n_days == 1`), Jan27 emits truncation (`n_days == 0` when held):
    bk_1a = build_backward_panama_series([old_j24_cs], start_date=str(cal_1[0].date()), end_date=str(cal_1[-1].date()), roll_days_before_end=5)
    df_1a = bk_1a["df"]
    assert bk_1a["unquoted_permanent_truncation_rolls_count"] == 1
    assert bool(df_1a.loc["2025-01-24", "unquoted_permanent_truncation_roll"]) is False
    assert float(df_1a.loc["2025-01-24", "raw_close"]) == 100.0
    assert pd.Timestamp("2025-01-27") in df_1a.index
    assert bool(df_1a.loc["2025-01-27", "unquoted_permanent_truncation_roll"]) is True
    env_1a = _make_p15_env(df_1a, cal_1)
    S_held_1 = np.full((6, len(cal_1), 1), 0.2)
    for clk in ("close_lag2", "next_open"):
        m_j24_ok = env_1a["_eval_book"](S_held_1, slice(pd.Timestamp("2025-01-24"), pd.Timestamp("2025-01-24")), cost_mode="0bps", exec_clock=clk)
        assert m_j24_ok.n_days == 1 and m_j24_ok.total_return == pytest.approx(0.0, abs=1e-15)
        m_j27_bad = env_1a["_eval_book"](S_held_1, slice(pd.Timestamp("2025-01-27"), pd.Timestamp("2025-01-27")), cost_mode="0bps", exec_clock=clk)
        assert m_j27_bad.n_days == 0 and np.isnan(m_j27_bad.total_return)

    # 1(b) Full successor starting Jan27 at 200: held fails closed on Jan27; flat pending turning 0.2 on Jan24 enters Jan27!
    succ_j27_dts = cal_1[cal_1 >= "2025-01-27"]
    succ_j27_cs = ContractSeries(
        "GC", "GC-Apr25", 2025, 4,
        pd.DataFrame({"open": 200.0, "high": 200.1, "low": 199.9, "close": 200.0, "volume": 5000.0, "open_interest": 8000.0}, index=succ_j27_dts),
    )
    bk_1b = build_backward_panama_series([old_j24_cs, succ_j27_cs], start_date=str(cal_1[0].date()), end_date=str(cal_1[-1].date()), roll_days_before_end=5)
    df_1b = bk_1b["df"]
    assert df_1b.loc["2025-01-27", "active_contract"] == "GC-Apr25"
    assert float(df_1b.loc["2025-01-27", "raw_open"]) == 200.0 and float(df_1b.loc["2025-01-27", "raw_close"]) == 200.0
    assert bool(df_1b.loc["2025-01-27", "unquoted_permanent_truncation_roll"]) is True
    assert bool(df_1b.loc["2025-01-27", "permanent_truncation_pre_open"]) is True

    env_1b = _make_p15_env(df_1b, cal_1)
    S_flat_j24 = np.zeros((6, len(cal_1), 1))
    S_flat_j24[:, cal_1 >= pd.Timestamp("2025-01-24"), :] = 0.2
    for clk in ("close_lag2", "next_open"):
        m_1b_h = env_1b["_eval_book"](S_held_1, slice(pd.Timestamp("2025-01-27"), pd.Timestamp("2025-01-27")), cost_mode="0bps", exec_clock=clk)
        assert m_1b_h.n_days == 0 and np.isnan(m_1b_h.total_return)
        m_1b_f = env_1b["_eval_book"](S_flat_j24, slice(pd.Timestamp("2025-01-27"), pd.Timestamp("2025-01-27")), cost_mode="0bps", exec_clock=clk)
        assert m_1b_f.n_days == 1 and m_1b_f.ann_turnover == pytest.approx(203.9933385615842, rel=1e-9)

    # 1(c) First-Open-only successor on Jan27 (`Open=200, Close=NaN` on Jan27, full `200` from Jan28):
    succ_1c_cs = ContractSeries(
        "GC", "GC-Apr25", 2025, 4,
        pd.DataFrame(
            {
                "open": 200.0, "high": 200.1, "low": 199.9,
                "close": np.where(succ_j27_dts == pd.Timestamp("2025-01-27"), np.nan, 200.0),
                "volume": 5000.0, "open_interest": 8000.0,
            },
            index=succ_j27_dts,
        ),
    )
    bk_1c = build_backward_panama_series([old_j24_cs, succ_1c_cs], start_date=str(cal_1[0].date()), end_date=str(cal_1[-1].date()), roll_days_before_end=5)
    df_1c = bk_1c["df"]
    assert df_1c.loc["2025-01-27", "active_contract"] == "GC-Apr25"
    assert float(df_1c.loc["2025-01-27", "raw_open"]) == 200.0 and np.isnan(float(df_1c.loc["2025-01-27", "raw_close"]))
    env_1c = _make_p15_env(df_1c, cal_1)
    m_1c_moo = env_1c["_eval_book"](S_flat_j24, slice(pd.Timestamp("2025-01-27"), pd.Timestamp("2025-01-27")), cost_mode="0bps", exec_clock="next_open")
    assert m_1c_moo.n_days == 1 and m_1c_moo.ann_turnover == pytest.approx(203.9933385615842, rel=1e-9)

    # --- 2. Overlapping direct + forwarded truncations sharing retained date `Jan27` (`roll_days_before_end=0`) ---
    a_dts = cal_1[cal_1 <= "2025-01-21"]
    a_cs = ContractSeries(
        "GC", "A-Feb25", 2025, 2,
        pd.DataFrame({"open": 100.0, "high": 100.1, "low": 99.9, "close": 100.0, "volume": 5000.0, "open_interest": 8000.0}, index=a_dts),
        first_notice_date=pd.Timestamp("2025-01-22"),
    )
    b_dts = pd.DatetimeIndex(["2025-01-23", "2025-01-27"])
    c_dts = cal_1[cal_1 >= "2025-01-28"]
    c_px = np.where(c_dts >= pd.Timestamp("2025-01-30"), 301.0, 300.0)
    c_cs = ContractSeries(
        "GC", "C-Jun25", 2025, 6,
        pd.DataFrame({"open": c_px, "high": c_px + 0.1, "low": c_px - 0.1, "close": c_px, "volume": 5000.0, "open_interest": 8000.0}, index=c_dts),
        first_notice_date=pd.Timestamp("2025-05-30"),
    )
    cal_ret = cal_1[~cal_1.isin(pd.DatetimeIndex(["2025-01-22", "2025-01-23", "2025-01-24"]))]
    K_sig = c_lam * 0.2 * math.exp(-0.5 * (lam ** 2) * (0.2 ** 2)) * (0.10 / math.sqrt(252.0))
    sig_u = K_sig / 0.01

    clean_c_rets = {}
    for b_open in (220.0, 200.0):
        b_cs = ContractSeries(
            "GC", "B-Apr25", 2025, 4,
            pd.DataFrame(
                {
                    "open": [200.0, b_open], "high": [201.0, b_open + 1.0], "low": [199.0, 199.0],
                    "close": [200.0, np.nan], "volume": 5000.0, "open_interest": 8000.0,
                },
                index=b_dts,
            ),
            first_notice_date=pd.Timestamp("2025-01-27"),
        )
        bk_2 = build_backward_panama_series([a_cs, b_cs, c_cs], start_date=str(cal_1[0].date()), end_date=str(cal_1[-1].date()), roll_days_before_end=0)
        al_2 = runner._align_panama_root_to_calendar(bk_2["df"], cal_ret)
        assert bool(al_2["perm_trunc_direct"].loc[pd.Timestamp("2025-01-27")]) is True
        assert bool(al_2["perm_trunc_forwarded"].loc[pd.Timestamp("2025-01-27")]) is True

        env_2 = _make_p15_env(bk_2["df"], cal_ret, sig_val=sig_u)
        # Held A lot exiting to 0 at Jan27 MUST fail closed (`n_days == 0`), NEVER falsely exit at B's Open!
        S_exit_a = np.zeros((6, len(cal_ret), 1))
        S_exit_a[:, cal_ret < pd.Timestamp("2025-01-21"), :] = 0.2
        m_exit_moo = env_2["_eval_book"](S_exit_a, slice(pd.Timestamp("2025-01-27"), pd.Timestamp("2025-01-27")), cost_mode="0bps", exec_clock="next_open")
        assert m_exit_moo.n_days == 0 and np.isnan(m_exit_moo.total_return)

        # Fixed positive signals with 10% vol overlay: clean C return on Jan30 (`300 -> 301`) must equal `0.2` (`g_unit == 0, mult == 20`)!
        S_pos_2 = np.full((6, len(cal_ret), 1), 0.2)
        m_c_moo = env_2["_eval_book"](
            S_pos_2, slice(pd.Timestamp("2025-01-30"), pd.Timestamp("2025-01-30")),
            cost_mode="0bps", port_vol_scale_10pct=True, exec_clock="next_open",
        )
        m_c_moc = env_2["_eval_book"](
            S_pos_2, slice(pd.Timestamp("2025-01-30"), pd.Timestamp("2025-01-30")),
            cost_mode="0bps", port_vol_scale_10pct=True, exec_clock="close_lag2",
        )
        assert m_c_moo.total_return == pytest.approx(0.2, abs=1e-14)
        assert m_c_moc.total_return == pytest.approx(0.2, abs=1e-14)
        clean_c_rets[b_open] = m_c_moo.total_return

    assert clean_c_rets[220.0] == pytest.approx(clean_c_rets[200.0], abs=1e-15)

    # --- 3. Unknown Gold account / executed inventory stays unavailable across close & open clocks ---
    for close_mode, g_mode, lag in (
        ("same_close", "same_close_t0", 0),
        ("close_lag1", "close_lag1_t1", 1),
        ("close_lag2", "close_lag2_clarification", 2),
    ):
        n_bars = lag + 5
        dts_u = pd.bdate_range("2025-01-02", periods=n_bars)
        base_tgts = [0.5, 0.5, 0.25, 0.25, 0.25] + [0.25] * lag
        base_reb = [True, False, True, True, False] + [False] * lag
        w_df_u = pd.DataFrame({"GC": base_tgts[:n_bars]}, index=dts_u)
        reb_s_u = pd.Series(base_reb[:n_bars], index=dts_u)
        rcc_u = pd.Series(0.0, index=dts_u)
        rcc_u.iloc[lag + 1] = np.nan
        r_df_u = pd.DataFrame({"GC": rcc_u}, index=dts_u)

        net_u, to_u, gl_u = simulate_multi_asset(
            w_df_u, r_df_u, exec_mode=close_mode, cost_bps=25.0, rebalance_mask=reb_s_u,
            propagate_held_nan=True, return_executed_gross=True,
        )
        # Intermediate bar `lag + 2` AND subsequent rebalance bars `lag + 3 .. lag + 4` stay unavailable (`NaN`):
        for k_pos in range(lag + 1, n_bars):
            assert np.isnan(float(net_u.loc[dts_u[k_pos]]))
        assert np.isnan(float(gl_u.loc[dts_u[lag + 2]]))
        assert np.isnan(float(gl_u.loc[dts_u[lag + 3]]))
        m_late_sim = _compute_gold_metrics_fail_closed(net_u, slice(dts_u[lag + 3], dts_u[lag + 4]), to_u, gl_u)
        assert m_late_sim.n_days == 0 and np.isnan(m_late_sim.total_return) and np.isnan(m_late_sim.gross_leverage_mean)

        # Also check `_apply_f2f_execution_and_impact` directly (daily rebalance):
        net_gw, to_gw, gl_gw = _apply_f2f_execution_and_impact(
            w_df_u["GC"], rcc_u, rcc_u, pd.Series(0.0, index=dts_u), pd.Series(0.01, index=dts_u),
            exec_mode=g_mode, cost_bps_oneway=25.0, impact_gamma=0.0, return_executed_gross=True,
        )
        assert np.isnan(float(gl_gw.loc[dts_u[lag + 2]]))
        m_late_gw = _compute_gold_metrics_fail_closed(net_gw, slice(dts_u[lag + 3], dts_u[lag + 4]), to_gw, gl_gw)
        assert m_late_gw.n_days == 0 and np.isnan(m_late_gw.total_return)

        # Economically flat control across missing `lag + 1`, then entering `0.25`: stays finite and executes cleanly!
        w_flat_ctrl = pd.Series([0.0] * (lag + 2) + [0.25] * (n_bars - (lag + 2)), index=dts_u)
        net_fc, to_fc, gl_fc = _apply_f2f_execution_and_impact(
            w_flat_ctrl, rcc_u, rcc_u, pd.Series(0.0, index=dts_u), pd.Series(0.01, index=dts_u),
            exec_mode=g_mode, cost_bps_oneway=25.0, impact_gamma=0.0, return_executed_gross=True,
        )
        assert not bool(net_fc.isna().any()) and not bool(gl_fc.isna().any())
        m_fc = _compute_gold_metrics_fail_closed(net_fc, slice(dts_u[lag + 3], dts_u[lag + 4]), to_fc, gl_fc)
        assert m_fc.n_days > 0 and np.isfinite(m_fc.total_return)

    # `next_open` with one held missing intraday mark `r_oc` keeps later executed gross `NaN` (not unexecuted `0.25`):
    dts_no = pd.bdate_range("2025-01-02", periods=6)
    w_no = pd.Series([0.5, 0.5, 0.25, 0.25, 0.25, 0.25], index=dts_no)
    rco_no = pd.Series(0.0, index=dts_no)
    roc_no = pd.Series([0.0, 0.0, np.nan, 0.0, 0.0, 0.0], index=dts_no)
    rcc_no = pd.Series([0.0, 0.0, np.nan, 0.0, 0.0, 0.0], index=dts_no)
    net_no, to_no, gl_no = _apply_f2f_execution_and_impact(
        w_no, rcc_no, rco_no, roc_no, pd.Series(0.01, index=dts_no),
        exec_mode="next_open", cost_bps_oneway=25.0, impact_gamma=0.0, return_executed_gross=True,
    )
    assert float(gl_no.loc[dts_no[2]]) == pytest.approx(0.5, abs=1e-15)  # Valid opening cross BEFORE missing close[2]
    assert np.isnan(float(gl_no.loc[dts_no[3]]))  # Post-missing bar has unknown pre-open account -> executed gross is NaN!
    assert np.isnan(float(net_no.loc[dts_no[3]])) and np.isnan(float(to_no.loc[dts_no[3]]))

    # --- 4. Absent/null/empty current public comparator renders explicit `unavail.` cells (never frozen values as current) ---
    committed_payload = json.loads((runner.ARTIFACTS_DIR / "lane_d_dtn_upgrade_results.json").read_text())
    phase2_public = json.loads((runner.ARTIFACTS_DIR / "cohort_phase2_results.json").read_text())
    frozen_g3_6 = f"{float(phase2_public['papers'][12]['G3']['sharpe_raw']):.6f}"
    for bad_gates in (None, {}, "missing_key"):
        mut = copy.deepcopy(committed_payload)
        p13_mut = mut["papers"]["arXiv:2511.08571v1"]
        p13_mut["G1_public_yahoo_T0_same_policy_unified_stop"] = None
        if bad_gates == "missing_key":
            p13_mut.pop("public_yahoo_same_policy_live_impact_gates", None)
        else:
            p13_mut["public_yahoo_same_policy_live_impact_gates"] = bad_gates
        md_absent = runner.render_dtn_upgrade_markdown(mut, phase2_public)
        yahoo_p13_line = next(ln for ln in md_absent.splitlines() if "Public Yahoo `GC=F` front-month splice" in ln)
        assert f"vs current `{frozen_g3_6}`" not in yahoo_p13_line
        assert "vs current `unavail.`" in yahoo_p13_line
        assert "Current same-policy causal `G1/G2/G3/G4` incorporate live-cash" not in yahoo_p13_line


def test_cst5cr5_17_14_post_cutoff_final_quote_disappearance_independent_of_successor():
    """Deterministic consumer-visible regressions for:
    Outgoing contract prints valid quotes ON and AFTER cutoff (`cut_dt` = `2025-01-24`, then prints on `Jan27` or `Jan29`),
    and then permanently disappears:
    1. No-successor (`GC-Feb25` `O/C=100` through `Jan24`, genuine `O/C=110` on `Jan27`, never quoted again):
       - Valid `Jan24` (`return == 0.0`) and valid `Jan27` (`+0.040474868762219174` held return) remain valid on BOTH clocks!
       - Builder emits the post-terminal-quote truncation event directly on `Jan28` (`unquoted_permanent_truncation_rolls_count == 1`,
         `unquoted_permanent_truncation_roll[Jan28] == True`), so held `0.2` book reports `n_days == 0` (`unavailable`, `NaN`)
         on `Jan28` on BOTH `close_lag2` and `next_open` (AND on `Jan29` when `Jan28` is omitted by filtered-date alignment)!
    2. Delayed-successor control (`GC-Apr25` first full quotes `Feb03` at `200`, or `Open`-only `Feb03` at `200` + full from `Feb04`):
       - Missing outgoing state is emitted at `Jan28` (NOT delayed until `Feb03`!), so `Jan28` held valuation is `unavailable`
         (`n_days == 0`) rather than stale finite `0` on BOTH clocks!
       - Genuinely flat pending target formed on quoted `Jan27` (`0` before `Jan27`, `0.2` from `Jan27`) executes cleanly at the
         first `Feb03` successor quote (`ann_turnover == 203.9933385615842`) on both full and `Open`-only `Feb03` variants!
    3. Multi-session post-cutoff control (`GC-Feb25` quotes through `Jan29`, `cutoff + 3 BDays`, then disappears):
       - Proves general `last_obs_c_dt + 1 BDay` timing (NOT a fixed `cutoff + 2 BDays` offset): `Jan27, Jan28, Jan29` stay
         valid while `Jan30` emits the truncation event and fails closed (`n_days == 0`) when held!"""
    import ast
    import math
    import run_lane_d_dtn_upgrade as runner
    from qfin_audit.metrics import compute_metrics

    src_path = Path(runner.__file__)
    outer = next(n for n in ast.parse(src_path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "run_paper15_dtn_network_momentum_audit")
    kernel = next(n for n in outer.body if isinstance(n, ast.FunctionDef) and n.name == "_eval_book")
    mod = ast.Module(body=[kernel], type_ignores=[])
    lam = math.sqrt(2.0)
    c_lam = (1.0 + 2.0 * (lam ** 2)) ** 0.75
    K_02 = c_lam * 0.2 * math.exp(-0.5 * (lam ** 2) * (0.2 ** 2)) * (0.10 / math.sqrt(252.0))

    def _make_p15_env(f_df: pd.DataFrame, target_cal: pd.DatetimeIndex, sig_val: float = 1.0) -> dict:
        al = runner._align_panama_root_to_calendar(f_df, target_cal)
        T_c = len(target_cal)
        elig_c = (np.arange(T_c) >= 132) & al["obs_close_pos"].to_numpy()
        env_c = dict(
            np=np, pd=pd, math=math, compute_metrics=compute_metrics,
            cal=target_cal, elig=elig_c[:, None], c_lam=c_lam, lam=lam,
            F_mat=np.ones((T_c, 1)), E_mat=np.ones((T_c, 1)), sig22_mat=np.full((T_c, 1), sig_val),
            dp_mat=al["dp"].to_numpy()[:, None], dp_co_mat=al["dp_co"].to_numpy()[:, None], dp_oc_mat=al["dp_oc"].to_numpy()[:, None],
            perm_trunc_roll_mat=al["perm_trunc_roll"].to_numpy()[:, None],
            perm_trunc_direct_mat=al["perm_trunc_direct"].to_numpy()[:, None],
            perm_trunc_fwd_mat=al["perm_trunc_forwarded"].to_numpy()[:, None],
            perm_trunc_dir_pre_mat=al["perm_trunc_direct_pre_open"].to_numpy()[:, None],
            perm_trunc_dir_term_mat=al["perm_trunc_direct_term_open"].to_numpy()[:, None],
            raw_px_mat=al["raw_close"].to_numpy()[:, None], raw_open_mat=al["raw_open"].to_numpy()[:, None],
            tick_local_mat=np.full((T_c, 1), 0.01),
        )
        exec(compile(mod, str(src_path), "exec"), env_c)
        return env_c

    cal = pd.bdate_range("2024-06-03", "2025-02-07")
    old_j27_dts = cal[cal <= "2025-01-27"]
    old_j27_px = np.where(old_j27_dts == pd.Timestamp("2025-01-27"), 110.0, 100.0)
    old_j27_cs = ContractSeries(
        "GC", "GC-Feb25", 2025, 2,
        pd.DataFrame({"open": old_j27_px, "high": old_j27_px + 0.1, "low": old_j27_px - 0.1, "close": old_j27_px, "volume": 5000.0, "open_interest": 8000.0}, index=old_j27_dts),
    )

    # --- 1. No-successor post-cutoff disappearance after genuine `Jan27` quote (`110`) ---
    bk_ns = build_backward_panama_series([old_j27_cs], start_date=str(cal[0].date()), end_date=str(cal[-1].date()), roll_days_before_end=5)
    df_ns = bk_ns["df"]
    assert bk_ns["unquoted_permanent_truncation_rolls_count"] == 1
    assert pd.Timestamp("2025-01-28") in df_ns.index
    assert bool(df_ns.loc["2025-01-27", "unquoted_permanent_truncation_roll"]) is False
    assert bool(df_ns.loc["2025-01-28", "unquoted_permanent_truncation_roll"]) is True

    env_ns = _make_p15_env(df_ns, cal, sig_val=1.0)
    S_held = np.full((6, len(cal), 1), 0.2)
    for clk in ("close_lag2", "next_open"):
        m_j24 = env_ns["_eval_book"](S_held, slice(pd.Timestamp("2025-01-24"), pd.Timestamp("2025-01-24")), cost_mode="0bps", exec_clock=clk)
        m_j27 = env_ns["_eval_book"](S_held, slice(pd.Timestamp("2025-01-27"), pd.Timestamp("2025-01-27")), cost_mode="0bps", exec_clock=clk)
        m_j28 = env_ns["_eval_book"](S_held, slice(pd.Timestamp("2025-01-28"), pd.Timestamp("2025-01-28")), cost_mode="0bps", exec_clock=clk)
        assert m_j24.n_days == 1 and m_j24.total_return == pytest.approx(0.0, abs=1e-15)
        assert m_j27.n_days == 1 and m_j27.total_return == pytest.approx(K_02 * 10.0, abs=1e-14)
        assert m_j28.n_days == 0 and np.isnan(m_j28.total_return)

    # Filtered-date alignment control omitting `Jan28` forwards the state event onto `Jan29`:
    cal_omit_j28 = cal[cal != pd.Timestamp("2025-01-28")]
    env_ns_omit = _make_p15_env(df_ns, cal_omit_j28, sig_val=1.0)
    S_held_omit = np.full((6, len(cal_omit_j28), 1), 0.2)
    for clk in ("close_lag2", "next_open"):
        m_j29_f = env_ns_omit["_eval_book"](S_held_omit, slice(pd.Timestamp("2025-01-29"), pd.Timestamp("2025-01-29")), cost_mode="0bps", exec_clock=clk)
        assert m_j29_f.n_days == 0 and np.isnan(m_j29_f.total_return)

    # --- 2. Delayed-successor control (`GC-Apr25` first quotes `Feb03` at `200`, both full and first-`Open`-only) ---
    feb03_dts = cal[cal >= "2025-02-03"]
    succ_full_cs = ContractSeries(
        "GC", "GC-Apr25", 2025, 4,
        pd.DataFrame({"open": 200.0, "high": 200.1, "low": 199.9, "close": 200.0, "volume": 5000.0, "open_interest": 8000.0}, index=feb03_dts),
    )
    bk_ds = build_backward_panama_series([old_j27_cs, succ_full_cs], start_date=str(cal[0].date()), end_date=str(cal[-1].date()), roll_days_before_end=5)
    df_ds = bk_ds["df"]
    assert bk_ds["unquoted_permanent_truncation_rolls_count"] == 1
    assert pd.Timestamp("2025-01-28") in df_ds.index
    assert bool(df_ds.loc["2025-01-28", "unquoted_permanent_truncation_roll"]) is True
    assert df_ds.loc["2025-02-03", "active_contract"] == "GC-Apr25"
    assert bool(df_ds.loc["2025-02-03", "unquoted_permanent_truncation_roll"]) is False

    env_ds = _make_p15_env(df_ds, cal, sig_val=1.0)
    S_flat_j27 = np.zeros((6, len(cal), 1))
    S_flat_j27[:, cal >= pd.Timestamp("2025-01-27"), :] = 0.2
    for clk in ("close_lag2", "next_open"):
        # Held book fails closed directly at `Jan28` (NOT stale 0 on Jan28 waiting until Feb03!):
        m_ds_j28 = env_ds["_eval_book"](S_held, slice(pd.Timestamp("2025-01-28"), pd.Timestamp("2025-01-28")), cost_mode="0bps", exec_clock=clk)
        assert m_ds_j28.n_days == 0 and np.isnan(m_ds_j28.total_return)
        # Filtered panel omitting `Jan28..Jan31` forwards `Jan28` event onto `Feb03` so held `Feb03` also fails closed:
        cal_jump_feb03 = cal[~cal.isin(pd.bdate_range("2025-01-28", "2025-01-31"))]
        env_jump = _make_p15_env(df_ds, cal_jump_feb03, sig_val=1.0)
        m_jump_h = env_jump["_eval_book"](np.full((6, len(cal_jump_feb03), 1), 0.2), slice(pd.Timestamp("2025-02-03"), pd.Timestamp("2025-02-03")), cost_mode="0bps", exec_clock=clk)
        assert m_jump_h.n_days == 0 and np.isnan(m_jump_h.total_return)
        # Flat pending target formed on quoted `Jan27` executes cleanly at first `Feb03` successor quote (`ann_turnover == 203.9933385615842`):
        m_ds_feb03 = env_ds["_eval_book"](S_flat_j27, slice(pd.Timestamp("2025-02-03"), pd.Timestamp("2025-02-03")), cost_mode="0bps", exec_clock=clk)
        assert m_ds_feb03.n_days == 1 and m_ds_feb03.ann_turnover == pytest.approx(203.9933385615842, rel=1e-6)

    # First-`Open`-only delayed successor on `Feb03`:
    succ_oo_cs = ContractSeries(
        "GC", "GC-Apr25", 2025, 4,
        pd.DataFrame(
            {
                "open": 200.0, "high": 200.1, "low": 199.9,
                "close": np.where(feb03_dts == pd.Timestamp("2025-02-03"), np.nan, 200.0),
                "volume": 5000.0, "open_interest": 8000.0,
            },
            index=feb03_dts,
        ),
    )
    bk_oo = build_backward_panama_series([old_j27_cs, succ_oo_cs], start_date=str(cal[0].date()), end_date=str(cal[-1].date()), roll_days_before_end=5)
    env_oo = _make_p15_env(bk_oo["df"], cal, sig_val=1.0)
    m_oo_feb03 = env_oo["_eval_book"](S_flat_j27, slice(pd.Timestamp("2025-02-03"), pd.Timestamp("2025-02-03")), cost_mode="0bps", exec_clock="next_open")
    assert m_oo_feb03.n_days == 1 and m_oo_feb03.ann_turnover == pytest.approx(203.9933385615842, rel=1e-6)

    # --- 3. Arbitrary multi-session post-cutoff disappearance (`Jan29` final close -> `Jan30` truncation, NOT fixed offset) ---
    old_j29_dts = cal[cal <= "2025-01-29"]
    old_j29_cs = ContractSeries(
        "GC", "GC-Feb25", 2025, 2,
        pd.DataFrame({"open": 100.0, "high": 100.1, "low": 99.9, "close": 100.0, "volume": 5000.0, "open_interest": 8000.0}, index=old_j29_dts),
    )
    bk_j29 = build_backward_panama_series([old_j29_cs], start_date=str(cal[0].date()), end_date=str(cal[-1].date()), roll_days_before_end=5)
    df_j29 = bk_j29["df"]
    assert pd.Timestamp("2025-01-30") in df_j29.index
    assert bool(df_j29.loc["2025-01-29", "unquoted_permanent_truncation_roll"]) is False
    assert bool(df_j29.loc["2025-01-30", "unquoted_permanent_truncation_roll"]) is True
    env_j29 = _make_p15_env(df_j29, cal, sig_val=1.0)
    for clk in ("close_lag2", "next_open"):
        m_j29_ok = env_j29["_eval_book"](S_held, slice(pd.Timestamp("2025-01-27"), pd.Timestamp("2025-01-29")), cost_mode="0bps", exec_clock=clk)
        m_j30_tr = env_j29["_eval_book"](S_held, slice(pd.Timestamp("2025-01-30"), pd.Timestamp("2025-01-30")), cost_mode="0bps", exec_clock=clk)
        assert m_j29_ok.n_days == 3 and m_j29_ok.total_return == pytest.approx(0.0, abs=1e-15)
        assert m_j30_tr.n_days == 0 and np.isnan(m_j30_tr.total_return)











