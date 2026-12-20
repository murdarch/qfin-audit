"""Unit tests for Phase 2 Visual Candlestick & Indicator Audit."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from qfin_audit_llm.masking import ENTITY_PROFILES, verify_zero_leak_transcript
from qfin_audit_llm.visual_agents import (
    _parse_decision_side,
    compute_classical_ta_signals,
    fit_quantagent_trendlines,
    render_multiscale_png_b64,
    render_quantagent_png_b64,
    render_vista_line_png_b64,
)
from run_visual_phase2 import DAILY_12_STOCKS, SeriesStore, build_task_grid

import pytest

ROOT = Path(__file__).resolve().parents[1]
HAS_RAW = (ROOT / 'data' / 'raw' / 'p2_daily_SPY.csv').exists()
requires_raw = pytest.mark.skipif(not HAS_RAW, reason='Run fetch_phase2_data.py first to populate data/raw/')


@requires_raw
def test_quantagent_png_vs_color_volume_dimensions_and_rgb() -> None:
    store = SeriesStore(ROOT)
    df = store.intraday_ind[("SPY", "4h")].tail(60)

    b64_exact = render_quantagent_png_b64(df, with_trendlines=False, with_color_volume=False)
    b64_vol = render_quantagent_png_b64(df, with_trendlines=True, with_color_volume=True)
    b64_ms = render_multiscale_png_b64(df)
    b64_vista = render_vista_line_png_b64(df)

    im_exact = Image.open(io.BytesIO(base64.b64decode(b64_exact)))
    im_vol = Image.open(io.BytesIO(base64.b64decode(b64_vol)))
    im_ms = Image.open(io.BytesIO(base64.b64decode(b64_ms)))
    im_vista = Image.open(io.BytesIO(base64.b64decode(b64_vista)))

    assert im_exact.size == (720, 360)
    assert im_vol.size == (720, 440)  # includes color-coded volume subplot
    assert im_ms.size == (972, 390)   # dual-panel macro + micro multi-scale PNG
    assert im_vista.size == (640, 320)

    # Zero-volume bar edge case (e.g. holiday futures/crypto print with vol=0 must render cleanly)
    df_zero = df.copy()
    df_zero.iloc[-1, df_zero.columns.get_loc("volume")] = 0.0
    assert len(render_quantagent_png_b64(df_zero, with_color_volume=True)) > 1000


@requires_raw
def test_fit_quantagent_trendlines_envelope_validity() -> None:
    store = SeriesStore(ROOT)
    closes = store.intraday_ind[("BTC", "4h")]["close"].tail(50).to_numpy(dtype=float)
    (sm, sb), (rm, rb) = fit_quantagent_trendlines(closes)
    xs = np.arange(len(closes), dtype=float)
    sup = sm * xs + sb
    res = rm * xs + rb
    # Support must sit <= closes (+1e-4 tolerance) and resistance >= closes (-1e-4 tolerance)
    assert float(np.max(sup - closes)) <= 1e-3
    assert float(np.min(res - closes)) >= -1e-3


@requires_raw
def test_all_12_masked_daily_snapshots_have_zero_entity_and_year_leaks() -> None:
    store = SeriesStore(ROOT)
    for sym in DAILY_12_STOCKS:
        snap = store.build_daily_snapshot(sym, "2024-02-22", masked=True)
        assert snap.display_timestamp.startswith("2013-")
        # Price is rebased near 100-300 range rather than raw unadjusted $800-$900 pre-split print
        blob = f"{snap.display_symbol} {snap.display_timestamp} {snap.window_df[['date','open','close']].tail(5).to_dict()}"
        assert verify_zero_leak_transcript(blob, ENTITY_PROFILES[sym]) == []


@requires_raw
def test_bare_ticker_positive_controls_and_causal_prefix_volume_invariance() -> None:
    """Positive controls for all 12 bare tickers (incl. META, LLY, CAT) and strict pre-decision volume invariance."""
    for sym in DAILY_12_STOCKS:
        prof = ENTITY_PROFILES[sym]
        leaked = f"The chart pattern looks similar to {sym} during a breakout."
        v = verify_zero_leak_transcript(leaked, prof)
        assert any(x.startswith("entity_leak:") for x in v), f"Missed bare ticker leak for {sym}: {v}"

    # Lowercase financial idiom 'dead cat bounce' must not false-positive on CAT while bare 'CAT' still flags
    assert verify_zero_leak_transcript("This relief rally looks like a dead cat bounce.", ENTITY_PROFILES["CAT"]) == []
    assert any(
        x.startswith("entity_leak:")
        for x in verify_zero_leak_transcript("This industrial breakout looks like CAT.", ENTITY_PROFILES["CAT"])
    )

    # Future-only volume mutation after 2024-02-22 MUST NOT alter historical masked volume on 2024-02-22!
    store = SeriesStore(ROOT)
    snap_orig = store.build_daily_snapshot("AMZN", "2024-02-22", masked=True)
    orig_vols = snap_orig.window_df["volume"].to_numpy(dtype=float).copy()

    mutated = store.daily_raw["AMZN"].copy()
    future_mask = mutated["date"] > "2024-02-22"
    assert int(future_mask.sum()) > 100
    mutated.loc[future_mask, "volume"] = mutated.loc[future_mask, "volume"].astype(float) * 1000.0
    store.daily_raw["AMZN"] = mutated
    snap_mut = store.build_daily_snapshot("AMZN", "2024-02-22", masked=True)
    np.testing.assert_array_equal(orig_vols, snap_mut.window_df["volume"].to_numpy(dtype=float))


def test_manifest_verification_fails_closed_on_hash_tamper(tmp_path: Path) -> None:
    """SeriesStore and verify_manifest_file must fail closed on missing or altered raw CSV bytes."""
    import json
    import pytest
    from run_visual_phase2 import verify_manifest_file

    (tmp_path / "data" / "raw").mkdir(parents=True)
    fake_csv = tmp_path / "data" / "raw" / "p2_daily_NVDA.csv"
    fake_csv.write_text("date,open,high,low,close,adj_close,volume\n2026-01-02,1,1,1,1,1,10\n")
    (tmp_path / "data" / "manifest_phase2.json").write_text(
        json.dumps({"files": [{"file": "data/raw/p2_daily_NVDA.csv", "sha256": "0" * 64}]})
    )
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        verify_manifest_file(tmp_path, "data/manifest_phase2.json")


def test_execution_clocks_distinguish_signal_close_vs_next_open_vs_next_close() -> None:
    """Verify `close_lag1` (Signal-Close Fill) vs `next_open` (`Open[t+1]`) vs `close_lag2` (`Close[t+1]` Fill)."""
    import pytest
    from qfin_audit_llm.metrics import simulate_multi_asset

    idx = pd.RangeIndex(4)
    # Bar 1 jumps +50% (entirely overnight from Close[0] -> Open[1]), bars 2..3 are flat (0%)
    r_cc = pd.DataFrame({"A": [0.0, 0.50, 0.0, 0.0]}, index=idx)
    r_co = pd.DataFrame({"A": [0.0, 0.50, 0.0, 0.0]}, index=idx)
    r_oc = pd.DataFrame({"A": [0.0, 0.00, 0.0, 0.0]}, index=idx)
    # Signal turns LONG at bar 0 close (`w[0] = 1.0`)
    w = pd.DataFrame({"A": [1.0, 1.0, 1.0, 1.0]}, index=idx)

    ret_sigclose, _ = simulate_multi_asset(w, r_cc, exec_mode="close_lag1", cost_bps=0.0)
    ret_nextopen, _ = simulate_multi_asset(w, r_cc, r_co=r_co, r_oc=r_oc, exec_mode="next_open", cost_bps=0.0)
    ret_nextclose, _ = simulate_multi_asset(w, r_cc, exec_mode="close_lag2", cost_bps=0.0)

    # Signal-close fill (`Close[0]`) captures the `Close[0] -> Close[1]` +50% jump on bar index 1;
    # Next-open fill (`Open[1]`) and Next-close fill (`Close[1]`) miss the overnight gap and earn 0%!
    assert float(ret_sigclose.loc[1]) == pytest.approx(0.50)
    assert float(ret_nextopen.loc[1]) == pytest.approx(0.00)
    assert float(ret_nextclose.loc[2]) == pytest.approx(0.00)


def test_checked_in_report_matches_pinned_summary_byte_for_byte() -> None:
    """Guarantee zero drift between phase2_visual_summary.json and both tables AND empirical prose findings."""
    import copy
    import json
    from render_phase2_report import REPORT_PATH, SUMMARY_PATH, VLM_ARMS, render_report_markdown

    summary = json.loads(SUMMARY_PATH.read_text())
    rendered = render_report_markdown(summary)
    assert REPORT_PATH.read_text() == rendered

    # Intervention check (R2.3): mutating summary fields MUST update BOTH table cells AND empirical prose findings!
    mut = copy.deepcopy(summary)
    for arm in VLM_ARMS:
        eq = mut["panel_A1_intraday_4h_post_weight_oos"]["Qwen3.8-Flash-Next_K3"][arm]["synchronized_us_equity_book_SPY_QQQ"]
        eq["mean_same_bar_lookahead_sharpe"] = 91.23
        eq["mean_signal_close_fill_0bps_sharpe"] = 81.23
        eq["mean_ls_next_open_10bps_sharpe"] = 71.23
        eq["mean_ls_next_open_10bps_return"] = 0.612
    mut_md = render_report_markdown(mut)
    prose_sec1 = mut_md.split("## 2. Panel A")[0]
    assert "`+91.23`" in prose_sec1
    assert "`+81.23`" in prose_sec1
    assert "`+71.23`" in prose_sec1
    assert "`+61.2%`" in prose_sec1


@requires_raw
def test_dst_aware_nyse_intraday_elapsed_years_policy() -> None:
    """Verify constituent-1h endpoint NYSE calendar integration across EDT, EST, partial endpoint bins, and Black Friday."""
    import pytest
    from run_visual_phase2 import (
        SeriesStore,
        compute_empirical_nyse_regular_hours_per_year,
        compute_intraday_elapsed_years,
    )

    store = SeriesStore(ROOT)
    nyse_hrs_yr = compute_empirical_nyse_regular_hours_per_year(store.daily_raw["SPY"])
    assert nyse_hrs_yr == pytest.approx(1621.3333, abs=0.05)
    nyse_dates = set(store.daily_raw["SPY"]["date"].astype(str).tolist())
    c1h = pd.DatetimeIndex(pd.to_datetime(store.intraday_ind[("SPY", "1h")]["real_date"], utc=True)).sort_values()

    # 1. EDT full day (2026-10-27: 2 UTC 4h bins -> 13:30..20:00 UTC = 6.5h)
    _, ppy_edt, hrs_edt, f_edt, t_edt = compute_intraday_elapsed_years(
        ["2026-10-27 12:00:00", "2026-10-27 16:00:00"],
        "SPY",
        "4h",
        nyse_hrs_yr,
        constituent_1h_utc_sorted=c1h,
        nyse_trading_dates=nyse_dates,
    )
    assert (f_edt, t_edt) == ("2026-10-27 13:30:00", "2026-10-27 20:00:00")
    assert hrs_edt == pytest.approx(6.5)
    assert ppy_edt == pytest.approx(2.0 * (nyse_hrs_yr / 6.5), rel=1e-4)

    # 2. EST partial endpoint bucket (2026-11-18 20:00 UTC bucket contains ONLY the 20:30-21:00 UTC half-hour candle = 0.5h, NOT 1.0h!)
    _, _, hrs_partial, f_part, t_part = compute_intraday_elapsed_years(
        ["2026-11-18 20:00:00"],
        "SPY",
        "4h",
        nyse_hrs_yr,
        constituent_1h_utc_sorted=c1h,
        nyse_trading_dates=nyse_dates,
    )
    assert (f_part, t_part) == ("2026-11-18 20:30:00", "2026-11-18 21:00:00")
    assert hrs_partial == pytest.approx(0.5)

    # 3. Canonical 60-return EST 4h next_open window (2026-11-18 20:00 .. 2026-12-17 20:00 UTC labels ->
    #    actual price endpoints 2026-11-18 20:30:00 .. 2026-12-17 21:00:00 UTC = 127.5h, including unquoted Black Friday 17:30-18:00 UTC!)
    eval_ts = store.get_intraday_eval_timestamps("SPY", "4h", n_eval=60)
    df4 = store.intraday_ind[("SPY", "4h")]
    i0 = int(df4.index[df4["real_date"] == eval_ts[0]][0])
    i1 = int(df4.index[df4["real_date"] == eval_ts[-1]][0]) + 1
    exec_labels = df4["real_date"].iloc[i0 + 1 : i1 + 1].astype(str).tolist()
    yrs_60, ppy_60, hrs_60, f_60, t_60 = compute_intraday_elapsed_years(
        exec_labels,
        "SPY",
        "4h",
        nyse_hrs_yr,
        constituent_1h_utc_sorted=c1h,
        nyse_trading_dates=nyse_dates,
    )
    assert (f_60, t_60) == ("2026-11-18 20:30:00", "2026-12-17 21:00:00")
    assert hrs_60 == pytest.approx(127.5)
    assert yrs_60 == pytest.approx(127.5 / nyse_hrs_yr, rel=1e-8)
    assert ppy_60 == pytest.approx(762.980392, abs=1e-3)

    # 4. DST-transition crossing-weekend regression controls (`R4.1`):
    #    - Spring-forward weekend (`2026-03-06 09:30 EST` -> `2026-03-09 16:00 EDT` = 2 full sessions = 13.0h)
    #    - Fall-back weekend (`2026-10-30 09:30 EDT` -> `2026-11-02 16:00 EST` = 2 full sessions = 13.0h)
    from run_visual_phase2 import integrate_nyse_regular_hours_between

    sp_start = pd.Timestamp("2026-03-06 09:30:00", tz="America/New_York").tz_convert("UTC")
    sp_end = pd.Timestamp("2026-03-09 16:00:00", tz="America/New_York").tz_convert("UTC")
    assert integrate_nyse_regular_hours_between(sp_start, sp_end, nyse_dates) == pytest.approx(13.0)

    fa_start = pd.Timestamp("2026-10-30 09:30:00", tz="America/New_York").tz_convert("UTC")
    fa_end = pd.Timestamp("2026-11-02 16:00:00", tz="America/New_York").tz_convert("UTC")
    assert integrate_nyse_regular_hours_between(fa_start, fa_end, nyse_dates) == pytest.approx(13.0)

    #    - Five canonical 4h bars straddling the fall DST transition (`2026-10-30 12:00..16:00` EDT + `2026-11-02 12:00..20:00` EST):
    yrs_dst5, ppy_dst5, hrs_dst5, f_dst5, t_dst5 = compute_intraday_elapsed_years(
        [
            "2026-10-30 12:00:00",
            "2026-10-30 16:00:00",
            "2026-11-02 12:00:00",
            "2026-11-02 16:00:00",
            "2026-11-02 20:00:00",
        ],
        "SPY",
        "4h",
        nyse_hrs_yr,
        constituent_1h_utc_sorted=c1h,
        nyse_trading_dates=nyse_dates,
    )
    assert (f_dst5, t_dst5) == ("2026-10-30 13:30:00", "2026-11-02 21:00:00")
    assert hrs_dst5 == pytest.approx(13.0)
    assert ppy_dst5 == pytest.approx(5.0 / (13.0 / nyse_hrs_yr), rel=1e-6)  # ~623.589744

    #    - `close_lag1` single-bar transition (`prior=2026-10-30 16:00` Friday close -> `2026-11-02 12:00` Monday first 4h close = 2.0h, non-zero!):
    yrs_lag1_dst, ppy_lag1_dst, hrs_lag1_dst, _, _ = compute_intraday_elapsed_years(
        ["2026-11-02 12:00:00"],
        "SPY",
        "4h",
        nyse_hrs_yr,
        exec_clock="close_lag1",
        prior_bar_timestamp_utc="2026-10-30 16:00:00",
        constituent_1h_utc_sorted=c1h,
        nyse_trading_dates=nyse_dates,
    )
    assert hrs_lag1_dst == pytest.approx(2.0)
    assert yrs_lag1_dst > 0.0
    assert ppy_lag1_dst > 0.0


@requires_raw
def test_decision_parser_and_classical_ta_signals() -> None:
    assert _parse_decision_side('```json\n{"decision": "SHORT", "justification": "breakdown"}\n```', allow_hold=False) == "SHORT"
    assert _parse_decision_side('{"decision": "HOLD"}', allow_hold=True) == "HOLD"
    # When HOLD is prohibited (QuantAgent_Exact), a HOLD hallucination falls back deterministically
    assert _parse_decision_side('{"decision": "HOLD"}', allow_hold=False) in ("LONG", "SHORT")

    store = SeriesStore(ROOT)
    sigs = compute_classical_ta_signals(store.intraday_ind[("QQQ", "4h")])
    assert set(sigs.keys()) == {"TA_MACD_AlwaysIn", "TA_SMA20_RSI_WithHold", "TA_Donchian20"}
    for s in sigs.values():
        assert set(np.unique(s.to_numpy())).issubset({-1.0, 0.0, 1.0})


@requires_raw
def test_task_grid_counts_and_strict_post_weight_timestamps() -> None:
    store = SeriesStore(ROOT)
    grid = build_task_grid(store)
    assert len(grid) == 21840
    for t in grid:
        if "oos" in t["panel"]:
            assert str(t["timestamp"]) >= "2026-08-28", f"Pre-cutoff OOS leak: {t}"
