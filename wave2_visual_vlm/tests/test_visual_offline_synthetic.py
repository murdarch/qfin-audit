"""Synthetic offline unit tests requiring zero network and zero raw Yahoo CSVs (`data/raw/`).

Ensures someone cloning `wave2_visual_vlm/` runs real chart-rendering, trendline-fitting,
date-shift, zero-leak regex, execution-clock, and token compute-drag assertions out of the box.
"""

from __future__ import annotations

import base64
import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from qfin_audit_llm.data_feed import compute_technical_indicators
from qfin_audit_llm.masking import (
    DEFAULT_DATE_SHIFT_DAYS,
    ENTITY_PROFILES,
    rebase_ohlcv_panel,
    shift_date_iso,
    unshift_date_iso,
    verify_zero_leak_transcript,
)
from qfin_audit_llm.metrics import (
    FRONTIER_API_TIER,
    QWEN38_OPENROUTER_ACTUAL_TIER,
    apply_daily_compute_drag,
    build_adjusted_ohlc_returns,
    simulate_multi_asset,
)
from qfin_audit_llm.visual_agents import (
    _parse_decision_side,
    compute_classical_ta_signals,
    fit_quantagent_trendlines,
    render_multiscale_png_b64,
    render_quantagent_png_b64,
    render_vista_line_png_b64,
)
from reproduce_visual_tables import verify_visual_vlm_tables


def _synthetic_ohlcv(n: int = 130) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-06-01", periods=n, freq="B").strftime("%Y-%m-%d")
    steps = rng.normal(0.001, 0.015, size=n)
    close = 100.0 * np.cumprod(1.0 + steps)
    open_p = close * (1.0 + rng.normal(0.0, 0.004, size=n))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.006, size=n)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0, 0.006, size=n)))
    vol = rng.integers(500_000, 5_000_000, size=n).astype(float)
    df = pd.DataFrame(
        {
            "date": dates,
            "real_date": dates,
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "adj_close": close,
            "volume": vol,
        }
    )
    return compute_technical_indicators(df)


def test_offline_synthetic_chart_renderers_and_trendlines() -> None:
    df = _synthetic_ohlcv(130)
    b64_exact = render_quantagent_png_b64(df.tail(60), with_trendlines=False, with_color_volume=False)
    b64_vol = render_quantagent_png_b64(df.tail(60), with_trendlines=True, with_color_volume=True)
    b64_ms = render_multiscale_png_b64(df)
    b64_vista = render_vista_line_png_b64(df.tail(60))

    assert Image.open(io.BytesIO(base64.b64decode(b64_exact))).size == (720, 360)
    assert Image.open(io.BytesIO(base64.b64decode(b64_vol))).size == (720, 440)
    assert Image.open(io.BytesIO(base64.b64decode(b64_ms))).size == (972, 390)
    assert Image.open(io.BytesIO(base64.b64decode(b64_vista))).size == (640, 320)

    closes = df["close"].tail(50).to_numpy(dtype=float)
    (sm, sb), (rm, rb) = fit_quantagent_trendlines(closes)
    xs = np.arange(len(closes), dtype=float)
    assert float(np.max((sm * xs + sb) - closes)) <= 1e-3
    assert float(np.min((rm * xs + rb) - closes)) >= -1e-3


def test_offline_rebase_invariance_and_weekday_shift() -> None:
    assert DEFAULT_DATE_SHIFT_DAYS % 7 == 0
    orig = "2024-02-22"
    shifted = shift_date_iso(orig)
    assert pd.Timestamp(orig).day_of_week == pd.Timestamp(shifted).day_of_week
    assert shifted.startswith("2013-")
    assert unshift_date_iso(shifted) == orig

    df = _synthetic_ohlcv(80)
    masked, _ = rebase_ohlcv_panel(df, anchor_base=100.0)
    assert abs(float(masked["close"].iloc[0]) - 100.0) < 1e-6
    ind_m = compute_technical_indicators(masked)
    np.testing.assert_allclose(df["ret_1d"].dropna().to_numpy(), ind_m["ret_1d"].dropna().to_numpy(), atol=1e-5)
    np.testing.assert_allclose(df["rsi_14"].iloc[25:].to_numpy(), ind_m["rsi_14"].iloc[25:].to_numpy(), atol=1e-3)


def test_offline_bare_ticker_leak_guards_and_dead_cat_idiom() -> None:
    for sym, prof in ENTITY_PROFILES.items():
        v = verify_zero_leak_transcript(f"This setup mirrors {sym} price action.", prof)
        assert any(x.startswith("entity_leak:") for x in v), f"Missed bare ticker {sym}"
    assert verify_zero_leak_transcript("Classic dead cat bounce into resistance.", ENTITY_PROFILES["CAT"]) == []


def test_offline_ohlc_compounding_and_compute_drag_bps() -> None:
    df = _synthetic_ohlcv(30)
    ohlc = build_adjusted_ohlc_returns(df).dropna()
    np.testing.assert_allclose(((1.0 + ohlc["r_co"]) * (1.0 + ohlc["r_oc"]) - 1.0).to_numpy(), ohlc["r_cc"].to_numpy(), atol=1e-9)

    idx = pd.date_range("2026-09-01", periods=20, freq="B")
    gross_ret = pd.Series(0.001, index=idx)
    p_tok = pd.Series(30_000, index=idx)
    c_tok = pd.Series(6_000, index=idx)
    calls = pd.Series(24, index=idx)
    d_front = apply_daily_compute_drag(gross_ret, p_tok, c_tok, calls, initial_aum_usd=10_000.0, tier=FRONTIER_API_TIER)
    d_qwen = apply_daily_compute_drag(gross_ret, p_tok, c_tok, calls, initial_aum_usd=10_000.0, tier=QWEN38_OPENROUTER_ACTUAL_TIER)
    assert d_front.annualized_drag_bps_on_initial_aum == pytest.approx(34.02, abs=0.05)
    assert d_qwen.annualized_drag_bps_on_initial_aum == pytest.approx(1.84, abs=0.02)


def test_offline_classical_signals_and_receipt_verifier() -> None:
    df = _synthetic_ohlcv(80)
    sigs = compute_classical_ta_signals(df)
    assert set(sigs.keys()) == {"TA_MACD_AlwaysIn", "TA_SMA20_RSI_WithHold", "TA_Donchian20"}
    assert _parse_decision_side('{"decision": "HOLD"}', allow_hold=True) == "HOLD"
    assert _parse_decision_side('{"decision": "HOLD"}', allow_hold=False) in ("LONG", "SHORT")

    res = verify_visual_vlm_tables()
    assert res["decision_points_verified"] == 21840
    assert res["vlm_llm_calls_verified"] == 49920
    assert res["report_byte_parity"] is True
