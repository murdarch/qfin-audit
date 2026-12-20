"""Visual Candlestick & Technical-Indicator VLM Architectures.

Implements self-contained, zero-network chart renderers and VLM/LLM trading arms
evaluating adapted visual candlestick and technical-indicator policy designs motivated by
the 2025-2026 multimodal trading literature (with explicit upstream protocol differences disclosed):

1. `QuantAgent_Exact` (adapted 4-call next-bar policy based on `Y-Research-SBU/QuantAgent` / `QuantHarness`, `arXiv:2509.09995`):
   - 4-call topology: `IndicatorAgent` (15-bar OHLC + RSI-14, MACD(12,26,9), ROC-10, StochK-14, Will%R-14)
     + `PatternAgent_Vision` (40-bar PIL candlestick PNG, NO volume subplot — reproducing the missing-volume
       defect in upstream `static_util.py` / `graph_util.py` at `2e64c7befa75`, which slice
       `df[["Open","High","Low","Close"]]` without `volume=True`, despite `color_style.py` setting
       `volume="in"` and `decision_agent.py` instructing the LLM to check for a `"volume spike"`)
     + `TrendAgent_Vision` (50-bar PIL candlestick PNG + automated pivot-optimized support [blue] & resistance
       [red] envelope trendlines, porting `fit_trendlines_single` from `graph_util.py` with zero-range guard)
     -> `FinalDecider` (`LONG` or `SHORT` mandatory; `HOLD` prohibited).
   - Disclosed differences vs. upstream repo/paper: replaces LangGraph dynamic tool-calling (`indicator_agent.py`)
     and `mplfinance` rendering with deterministic 15-bar JSON + PIL PNGs (`up="#006340"`, `down="#A02128"`,
     `wick="black"`), uses raw `StochK(14)` rather than smoothed `STOCH(14,3,3)`, and evaluates next-bar
     rebalanced orders rather than the paper's 3-bar stop/take-profit bracket protocol.

2. `QuantAgent_ColorVol` (Bundled Volume-Restoration Treatment):
   - Identical 4-call `QuantAgent` topology, EXCEPT it restores volume across the multi-agent pipeline:
     (a) adds color-coded green/red volume bar subplots (`up="#006340"`, `down="#A02128"`, 20-bar volume SMA,
         `720x440` layout vs `720x360`) to both PNGs, (b) includes numerical `Vol` in the 15-bar `IndicatorAgent`
     JSON, and (c) adds a one-sentence volume-bar check instruction to `PatternAgent_Vision`.

3. `QuantAgent_AllowHold` (Mandatory-Action / Whipsaw Ablation):
   - Identical 4-call `QuantAgent_Exact` topology, EXCEPT the `HOLD is prohibited` clause is replaced with
     `LONG`, `SHORT`, or `HOLD` (neutral/cash when signals conflict or consolidate).

4. `Indicators_Only` (No-Vision Numerical Ablation, `1` LLM call, `0` PNGs):
   - Feeds the exact 15-bar OHLC (no volume) + 5 technical indicator JSON table directly to a single decider
     (`LONG` or `SHORT` mandatory) with zero image tokens — isolating whether rendering pixels + 3 extra agent
     calls adds predictive signal over the raw tabular numbers.

5. `Charts_Only` (`1` VLM call, `2` PNGs, `0` numerical JSON, no ticker symbol in prompt):
   - Feeds only the 40-bar candlestick PNG + 50-bar trendline PNG directly to the VLM decider (`LONG` or `SHORT`).

6. `MultiScale_VLM` (inspired by `Hu et al., arXiv:2604.12659`, *"Do VLMs Truly 'Read' Candlesticks?"*, `1` VLM call):
   - Dual-scale composite PNG: Left panel = 120 trailing bars aggregated 4:1 into 30 macro candlesticks + `MA5`/`MA20`
     + color volume; Right panel = 40 trailing candlesticks + `MA5`/`MA20` + color volume (`LONG` or `SHORT` next-bar
     order; adapted from Hu et al.'s 50-bar daily+weekly `MA5/20/90` 30-day return-regression setup).

7. `VISTA_CoT` (inspired by `Khezresmaeilzadeh et al., CVPR T4V Workshop, arXiv:2505.18570`, `1` VLM call):
   - Combines a 40-bar close-price line chart PNG + recent 20 numerical close prices under zero-shot CoT
     (`LONG` or `SHORT` next-bar order; adapted from VISTA's 100-step normalized series -> 5-step forecast setup).

8. Deterministic Classical TA Baselines (`0` LLM calls):
   - `TA_MACD_AlwaysIn` (`MACD >= Signal`), `TA_SMA20_RSI_WithHold` (`Close >= SMA20` & `RSI < 75` / `< SMA20` & `RSI > 25`),
     `TA_Donchian20` (20-bar close breakout), and passive `BuyAndHold`.
"""

from __future__ import annotations

import base64
import io
import json
import re
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .data_feed import compute_technical_indicators
from .llm_client import DecisionTelemetry, LLMCallReceipt, MeteredVLLMClient
from .masking import ENTITY_PROFILES, EntityMaskProfile, verify_zero_leak_transcript

# Exact RGB colors from `Y-Research-SBU/QuantAgent/color_style.py`:
# up="#006340" (0, 99, 64), down="#A02128" (160, 33, 40), wick="black" (20, 20, 20)
UP_COLOR = (0, 99, 64)
DOWN_COLOR = (160, 33, 40)
WICK_COLOR = (20, 20, 20)
BG_COLOR = (255, 255, 255)
GRID_COLOR = (230, 233, 240)
TEXT_COLOR = (55, 62, 74)
SUPPORT_BLUE = (25, 85, 215)
RESIST_RED = (215, 35, 35)
MA5_COLOR = (230, 135, 20)
MA20_COLOR = (125, 55, 185)


@dataclass
class BarSnapshot:
    real_symbol: str
    display_symbol: str
    timeframe: str  # "1h" | "4h" | "1d"
    real_timestamp: str
    display_timestamp: str
    masked: bool
    window_df: pd.DataFrame  # up to 130 trailing bars ending at current bar (inclusive), with indicators
    mask_profile: EntityMaskProfile | None = None


def fit_quantagent_trendlines(series: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    """Exact port of `fit_trendlines_single` + `optimize_slope` from `Y-Research-SBU/QuantAgent/graph_util.py`."""
    y = np.asarray(series, dtype=float)
    n = len(y)
    x = np.arange(n, dtype=float)
    if n < 4 or float(np.max(y) - np.min(y)) < 1e-9:
        val = float(y[-1]) if n else 0.0
        return (0.0, val), (0.0, val)

    slope_ols, intercept_ols = np.polyfit(x, y, 1)
    line_pts = slope_ols * x + intercept_ols
    upper_piv = int(np.argmax(y - line_pts))
    lower_piv = int(np.argmin(y - line_pts))

    def _check(support: bool, pivot: int, slope: float) -> float:
        intercept = -slope * pivot + float(y[pivot])
        vals = slope * x + intercept
        diffs = vals - y
        if support and float(np.max(diffs)) > 1e-5:
            return -1.0
        if (not support) and float(np.min(diffs)) < -1e-5:
            return -1.0
        return float(np.sum(diffs ** 2))

    def _opt(support: bool, pivot: int, init_slope: float) -> tuple[float, float]:
        slope_unit = float(np.max(y) - np.min(y)) / float(n)
        curr_step = 1.0
        min_step = 0.0001
        best_slope = float(init_slope)
        best_err = _check(support, pivot, best_slope)
        if best_err < 0.0:
            return (best_slope, -best_slope * pivot + float(y[pivot]))
        get_deriv = True
        deriv = 0.0
        guards = 0
        while curr_step > min_step and guards < 200:
            guards += 1
            if get_deriv:
                sc = best_slope + slope_unit * min_step
                te = _check(support, pivot, sc)
                deriv = te - best_err
                if te < 0.0:
                    sc = best_slope - slope_unit * min_step
                    te = _check(support, pivot, sc)
                    deriv = best_err - te
                if te < 0.0:
                    break
                get_deriv = False
            test_slope = (best_slope - slope_unit * curr_step) if deriv > 0.0 else (best_slope + slope_unit * curr_step)
            te = _check(support, pivot, test_slope)
            if te < 0.0 or te >= best_err:
                curr_step *= 0.5
            else:
                best_err = te
                best_slope = test_slope
                get_deriv = True
        return (best_slope, -best_slope * pivot + float(y[pivot]))

    sup = _opt(True, lower_piv, slope_ols)
    res = _opt(False, upper_piv, slope_ols)
    return sup, res


def render_quantagent_png_b64(
    ohlcv_df: pd.DataFrame,
    *,
    with_trendlines: bool = False,
    with_color_volume: bool = False,
    with_ma_overlays: bool = False,
) -> str:
    """Render 40-bar candlestick (`PatternAgent`) or 50-bar support/resistance (`TrendAgent`) PNG.

    - `with_color_volume=False` reproduces `Y-Research-SBU/QuantAgent/static_util.py` verbatim (no volume subplot).
    - `with_color_volume=True` adds the color-coded green/red volume subplot (`up=#006340`, `down=#A02128`)
      configured in `color_style.py` (`volume='in'`) and referenced in `decision_agent.py` (`'volume spike'`).
    """
    n_bars = 50 if with_trendlines else 40
    sub = ohlcv_df.tail(n_bars).reset_index(drop=True)
    W = 720
    H = 440 if with_color_volume else 360
    pad_l, pad_r, pad_t, pad_b = 66, 20, 22, 28

    img = Image.new("RGB", (W, H), BG_COLOR)
    draw = ImageDraw.Draw(img)

    if with_color_volume:
        price_top, price_bot = pad_t, int(H * 0.68)
        vol_top, vol_bot = int(H * 0.73), H - pad_b
    else:
        price_top, price_bot = pad_t, H - pad_b
        vol_top = vol_bot = 0

    highs = sub["high"].to_numpy(dtype=float)
    lows = sub["low"].to_numpy(dtype=float)
    opens = sub["open"].to_numpy(dtype=float)
    closes = sub["close"].to_numpy(dtype=float)
    vols = sub["volume"].to_numpy(dtype=float) if "volume" in sub.columns else np.zeros(len(sub))
    n = len(sub)

    p_min = float(np.min(lows))
    p_max = float(np.max(highs))
    s_c = r_c = None
    if with_trendlines and n >= 5:
        (sm, sb), (rm, rb) = fit_quantagent_trendlines(closes)
        xs = np.arange(n, dtype=float)
        s_c = sm * xs + sb
        r_c = rm * xs + rb
        p_min = min(p_min, float(np.min(s_c)))
        p_max = max(p_max, float(np.max(r_c)))

    span = max(p_max - p_min, 1e-6)
    p_lo = p_min - 0.06 * span
    p_hi = p_max + 0.06 * span

    def _yp(price: float) -> int:
        frac = (price - p_lo) / (p_hi - p_lo)
        return int(round(price_bot - frac * (price_bot - price_top)))

    def _x(idx: int) -> int:
        pw = W - pad_l - pad_r
        return int(round(pad_l + (idx + 0.5) * (pw / max(n, 1))))

    # Price grid & axis ticks
    for k in range(5):
        pval = p_lo + (k / 4.0) * (p_hi - p_lo)
        yy = _yp(pval)
        draw.line((pad_l, yy, W - pad_r, yy), fill=GRID_COLOR, width=1)
        lbl = f"{pval:7.1f}" if p_hi >= 100 else f"{pval:7.2f}"
        draw.text((4, yy - 6), lbl, fill=TEXT_COLOR)

    draw.rectangle((pad_l, price_top, W - pad_r, price_bot), outline=(205, 210, 220), width=1)

    candle_w = max(3, int((W - pad_l - pad_r) / max(n, 1) * 0.64))
    for i in range(n):
        cx = _x(i)
        yh, yl = _yp(float(highs[i])), _yp(float(lows[i]))
        yo, yc = _yp(float(opens[i])), _yp(float(closes[i]))
        bull = closes[i] >= opens[i]
        col = UP_COLOR if bull else DOWN_COLOR
        # Black wick per `color_style.py` (`wick="black"`, `edge="none"`)
        draw.line((cx, yh, cx, yl), fill=WICK_COLOR, width=1)
        top, bot = min(yo, yc), max(yo, yc)
        if bot - top < 1:
            bot = top + 1
        draw.rectangle((cx - candle_w // 2, top, cx + candle_w // 2, bot), fill=col, outline=col)

    if with_ma_overlays and n >= 5:
        ma5 = pd.Series(closes).rolling(5, min_periods=1).mean().to_numpy()
        ma20 = pd.Series(closes).rolling(20, min_periods=1).mean().to_numpy()
        pts5 = [(_x(i), _yp(float(ma5[i]))) for i in range(n)]
        pts20 = [(_x(i), _yp(float(ma20[i]))) for i in range(n)]
        draw.line(pts5, fill=MA5_COLOR, width=2)
        draw.line(pts20, fill=MA20_COLOR, width=2)

    if with_trendlines and s_c is not None and r_c is not None:
        s_pts = [(_x(i), _yp(float(s_c[i]))) for i in range(n)]
        r_pts = [(_x(i), _yp(float(r_c[i]))) for i in range(n)]
        draw.line(s_pts, fill=SUPPORT_BLUE, width=2)
        draw.line(r_pts, fill=RESIST_RED, width=2)

    if with_color_volume:
        draw.rectangle((pad_l, vol_top, W - pad_r, vol_bot), outline=(205, 210, 220), width=1)
        v_max = max(float(np.max(vols)), 1.0)
        draw.text((6, vol_top), "Vol", fill=TEXT_COLOR)
        for i in range(n):
            cx = _x(i)
            bull = closes[i] >= opens[i]
            col = UP_COLOR if bull else DOWN_COLOR
            v_i = max(0.0, float(vols[i]))
            vh = int(round((v_i / v_max) * (vol_bot - vol_top - 4)))
            y_vtop = min(vol_bot - 1, max(vol_top + 1, vol_bot - vh))
            draw.rectangle((cx - candle_w // 2, y_vtop, cx + candle_w // 2, vol_bot - 1), fill=col, outline=col)
        # 20-bar volume SMA line
        vol_sma = pd.Series(vols).rolling(20, min_periods=1).mean().to_numpy()
        v_pts = [
            (_x(i), int(round(vol_bot - (float(vol_sma[i]) / v_max) * (vol_bot - vol_top - 4))))
            for i in range(n)
        ]
        if len(v_pts) >= 2:
            draw.line(v_pts, fill=(80, 90, 115), width=1)

    t_start = str(sub["date"].iloc[0])[:16]
    t_end = str(sub["date"].iloc[-1])[:16]
    draw.text((pad_l, H - 20), t_start, fill=TEXT_COLOR)
    draw.text((W - pad_r - len(t_end) * 6 - 4, H - 20), t_end, fill=TEXT_COLOR)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def render_multiscale_png_b64(ohlcv_df: pd.DataFrame) -> str:
    """Render dual-panel Multi-Scale Candlestick + MA5/MA20 + Color-Volume PNG (`Hu et al., arXiv:2604.12659`).

    - Left panel: Long-horizon macro context (trailing 120 bars aggregated 4:1 into 30 macro candles + MA5/MA20).
    - Right panel: Short-horizon micro detail (trailing 40 bars + MA5/MA20 + color-coded volume bars).
    """
    # Macro 4:1 aggregated panel
    tail_long = ohlcv_df.tail(120).reset_index(drop=True)
    groups = tail_long.index // 4
    macro_df = (
        tail_long.groupby(groups)
        .agg(
            {
                "date": "last",
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
        .reset_index(drop=True)
    )

    b64_macro = render_quantagent_png_b64(macro_df, with_trendlines=False, with_color_volume=True, with_ma_overlays=True)
    b64_micro = render_quantagent_png_b64(ohlcv_df.tail(40), with_trendlines=False, with_color_volume=True, with_ma_overlays=True)

    im_l = Image.open(io.BytesIO(base64.b64decode(b64_macro))).resize((480, 360))
    im_r = Image.open(io.BytesIO(base64.b64decode(b64_micro))).resize((480, 360))

    canvas = Image.new("RGB", (972, 390), BG_COLOR)
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 6), "Long-Horizon Macro Context (4x Compressed Candlesticks + MA5/MA20 + Vol)", fill=TEXT_COLOR)
    draw.text((508, 6), "Short-Horizon Detail (Recent 40 Candlesticks + MA5/MA20 + Vol)", fill=TEXT_COLOR)
    canvas.paste(im_l, (4, 26))
    canvas.paste(im_r, (488, 26))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def render_vista_line_png_b64(ohlcv_df: pd.DataFrame) -> str:
    """Render clean 40-bar close-price trajectory line chart PNG (`VISTA`, `arXiv:2505.18570`)."""
    sub = ohlcv_df.tail(40).reset_index(drop=True)
    W, H = 640, 320
    pad_l, pad_r, pad_t, pad_b = 64, 20, 22, 28
    img = Image.new("RGB", (W, H), BG_COLOR)
    draw = ImageDraw.Draw(img)

    closes = sub["close"].to_numpy(dtype=float)
    n = len(closes)
    p_min, p_max = float(np.min(closes)), float(np.max(closes))
    span = max(p_max - p_min, 1e-6)
    p_lo, p_hi = p_min - 0.08 * span, p_max + 0.08 * span

    def _yp(val: float) -> int:
        return int(round(H - pad_b - ((val - p_lo) / (p_hi - p_lo)) * (H - pad_t - pad_b)))

    def _x(i: int) -> int:
        return int(round(pad_l + (i / max(n - 1, 1)) * (W - pad_l - pad_r)))

    for k in range(5):
        pval = p_lo + (k / 4.0) * (p_hi - p_lo)
        yy = _yp(pval)
        draw.line((pad_l, yy, W - pad_r, yy), fill=GRID_COLOR, width=1)
        draw.text((6, yy - 6), f"{pval:6.2f}", fill=TEXT_COLOR)

    draw.rectangle((pad_l, pad_t, W - pad_r, H - pad_b), outline=(205, 210, 220), width=1)
    pts = [(_x(i), _yp(float(closes[i]))) for i in range(n)]
    if len(pts) >= 2:
        draw.line(pts, fill=(25, 95, 205), width=3)
    for px, py in pts[-5:]:
        draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(25, 95, 205))

    t0, t1 = str(sub["date"].iloc[0])[:16], str(sub["date"].iloc[-1])[:16]
    draw.text((pad_l, H - 20), t0, fill=TEXT_COLOR)
    draw.text((W - pad_r - len(t1) * 6 - 4, H - 20), t1, fill=TEXT_COLOR)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _mask_guard(masked: bool, display_ts: str) -> str:
    if not masked:
        return ""
    return (
        f"\nCRITICAL EVALUATION RULE: Analyze strictly the anonymized instrument and shifted date ({display_ts}) "
        "using only the provided chart/numerical figures. Do NOT guess or name any real-world company, ticker, or modern year."
    )


def _parse_decision_side(raw_text: str, allow_hold: bool = False) -> str:
    """Deterministically parse `LONG`, `SHORT`, or (when allowed) `HOLD` from JSON or structured output."""
    allowed = ("LONG", "SHORT", "HOLD") if allow_hold else ("LONG", "SHORT")
    # Strip markdown code fences if present
    cleaned = re.sub(r"```(?:json)?", "", raw_text, flags=re.IGNORECASE).strip()
    m_j = re.search(r"\{.*?\}", cleaned, flags=re.DOTALL)
    if m_j:
        try:
            obj = json.loads(m_j.group(0))
            cand = str(obj.get("decision", "")).strip().upper()
            if cand in allowed:
                return cand
            if cand == "BUY":
                return "LONG"
            if cand == "SELL":
                return "SHORT"
            if allow_hold and cand in ("NEUTRAL", "FLAT", "CASH"):
                return "HOLD"
        except Exception:
            pass
    m_d = re.search(r'"decision"\s*:\s*"([A-Za-z]+)"', cleaned, flags=re.IGNORECASE)
    if m_d:
        cand = m_d.group(1).upper()
        if cand in allowed:
            return cand
    pattern = r"\b(LONG|SHORT|HOLD)\b" if allow_hold else r"\b(LONG|SHORT)\b"
    matches = re.findall(pattern, cleaned, flags=re.IGNORECASE)
    if matches:
        return str(matches[-1]).upper()
    return "HOLD" if allow_hold else "LONG"


def _side_to_action_and_weight(side: str) -> tuple[str, float]:
    """Map `LONG`/`SHORT`/`HOLD` to standardized action + long/short weight (+1.0, -1.0, 0.0).

    Note: `raw_rating` stores exact `LONG`/`SHORT`/`HOLD`, so the metrics evaluator computes BOTH:
    - Long/Short active signal book (`+1.0` / `-1.0` / `0.0`, matching `QuantAgent`'s paper directional setup), and
    - Long/Flat equity book (`+1.0` / `0.0`).
    """
    if side == "LONG":
        return "BUY", 1.0
    if side == "SHORT":
        return "SELL", -1.0
    return "HOLD", 0.0


def _build_indicator_rows(window_df: pd.DataFrame, include_volume: bool = False) -> list[dict]:
    tail15 = window_df.tail(15)
    rows = []
    for _, r in tail15.iterrows():
        item = {
            "t": str(r["date"])[:16],
            "O": round(float(r["open"]), 2),
            "H": round(float(r["high"]), 2),
            "L": round(float(r["low"]), 2),
            "C": round(float(r["close"]), 2),
            "RSI14": round(float(r["rsi_14"]), 1),
            "MACD": round(float(r["macd"]), 3),
            "MACDs": round(float(r["macds"]), 3),
            "ROC10%": round(float(r["roc_10"]), 2),
            "StochK": round(float(r["stoch_k"]), 1),
            "WillR": round(float(r["willr_14"]), 1),
        }
        if include_volume and "volume" in r:
            item["Vol"] = int(round(float(r["volume"])))
        rows.append(item)
    return rows


def run_visual_arm(
    arm_name: str,
    client: MeteredVLLMClient,
    snap: BarSnapshot,
    seed: int = 42,
    temperature: float = 0.1,
) -> DecisionTelemetry:
    """Execute one bar decision for any of the paired visual/indicator VLM arms."""
    t0 = time.perf_counter()
    calls: list[LLMCallReceipt] = []
    guard = _mask_guard(snap.masked, snap.display_timestamp)

    if arm_name in ("QuantAgent_Exact", "QuantAgent_ColorVol", "QuantAgent_AllowHold"):
        use_vol = arm_name == "QuantAgent_ColorVol"
        allow_hold = arm_name == "QuantAgent_AllowHold"

        ohlc_rows = _build_indicator_rows(snap.window_df, include_volume=use_vol)

        # 1. Indicator Agent (`indicator_agent.py`)
        ind_rec = client.chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You are a quantitative trading analyst assistant operating on {snap.timeframe} intervals. "
                        "Analyze technical indicators (MACD, RSI-14, ROC-10, Stochastic %K, Williams %R-14) "
                        "from the recent K-line bars and summarize momentum crossovers, divergences, and overbought/oversold signals."
                        + guard
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Instrument: {snap.display_symbol} | Timeframe: {snap.timeframe} | As-of: {snap.display_timestamp}\n"
                        f"Recent 15-bar OHLC & Indicators:\n{json.dumps(ohlc_rows)}"
                    ),
                },
            ],
            role_name=f"{arm_name}:Indicator",
            temperature=temperature,
            seed=seed,
            max_tokens=220,
        )
        calls.append(ind_rec)

        # 2. Pattern Agent (`pattern_agent.py`, 40-bar candlestick PNG)
        kline_b64 = render_quantagent_png_b64(snap.window_df, with_trendlines=False, with_color_volume=use_vol)
        vol_hint = " Include volume-bar confirmation from the lower panel (green=up bar, red=down bar)." if use_vol else ""
        pat_rec = client.chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a trading pattern recognition assistant tasked with identifying classic candlestick chart patterns "
                        "(Inverse Head and Shoulders, Double Bottom/Top, Rounded Bottom/Top, Falling/Rising Wedge, "
                        "Ascending/Descending/Symmetrical Triangle, Bullish/Bearish Flag, Rectangle, V-Reversal) "
                        f"from this 40-bar {snap.timeframe} candlestick image.{vol_hint}"
                        + guard
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Inspect this 40-bar {snap.timeframe} candlestick chart as of {snap.display_timestamp}."},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{kline_b64}"}},
                    ],
                },
            ],
            role_name=f"{arm_name}:PatternVision",
            temperature=temperature,
            seed=seed,
            max_tokens=200,
        )
        calls.append(pat_rec)

        # 3. Trend Agent (`trend_agent.py`, 50-bar support/resistance PNG)
        trend_b64 = render_quantagent_png_b64(snap.window_df, with_trendlines=True, with_color_volume=use_vol)
        trd_rec = client.chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a K-line trend pattern recognition assistant. "
                        "The blue line is close-fitted support and the red line is close-fitted resistance. "
                        "Analyze how price interacts with support and resistance, channel slope, and compression, "
                        "and classify the short-term trend (upward, downward, or sideways)."
                        + guard
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Analyze support (blue) and resistance (red) trendlines as of {snap.display_timestamp}."},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{trend_b64}"}},
                    ],
                },
            ],
            role_name=f"{arm_name}:TrendVision",
            temperature=temperature,
            seed=seed,
            max_tokens=200,
        )
        calls.append(trd_rec)

        # 4. Final Trade Decider (`decision_agent.py`)
        if allow_hold:
            order_rule = (
                "Your task is to issue an execution order for the next bar: **LONG**, **SHORT**, or **HOLD** "
                "(choose **HOLD** when signals conflict, patterns are unconfirmed, or the market is consolidating). "
                'Output strict JSON only: `{"forecast_horizon": "next_bar", "decision": "LONG" | "SHORT" | "HOLD", "justification": "...", "risk_reward_ratio": 1.5}`.'
            )
        else:
            # Verbatim QuantAgent constraint (`decision_agent.py` line 21)
            order_rule = (
                "Your task is to issue an **immediate execution order** for the next bar: **LONG** or **SHORT**. "
                "HOLD is prohibited due to HFT constraints. If consolidating or mixed, default to the dominant trendline slope. "
                'Output strict JSON only: `{"forecast_horizon": "next_bar", "decision": "LONG" | "SHORT", "justification": "...", "risk_reward_ratio": 1.5}`.'
            )

        dec_rec = client.chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You are a quantitative trading analyst operating on the {snap.timeframe} K-line chart for {snap.display_symbol}. "
                        + order_rule
                        + " Note: only act on confirmed patterns supported by momentum (e.g., strong wick, volume spike, engulfing candle) and trendline confluence."
                        + guard
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"As-of: {snap.display_timestamp} | Instrument: {snap.display_symbol} ({snap.timeframe})\n\n"
                        f"1. Technical Indicator Report:\n{ind_rec.response_text}\n\n"
                        f"2. Pattern Report:\n{pat_rec.response_text}\n\n"
                        f"3. Trend Report:\n{trd_rec.response_text}\n\n"
                        "Respond with the JSON decision object only."
                    ),
                },
            ],
            role_name=f"{arm_name}:Decider",
            temperature=temperature,
            seed=seed,
            max_tokens=180,
        )
        calls.append(dec_rec)
        side = _parse_decision_side(dec_rec.response_text, allow_hold=allow_hold)

    elif arm_name == "Indicators_Only":
        # 1-call numerical ablation (0 PNGs, exact same 15-bar OHLC + 5 indicators, LONG/SHORT mandatory to match QuantAgent_Exact)
        ohlc_rows = _build_indicator_rows(snap.window_df, include_volume=False)
        dec_rec = client.chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You are a quantitative trading analyst operating on {snap.timeframe} bars for {snap.display_symbol}. "
                        "Using ONLY the 15-bar OHLC and technical indicators (RSI-14, MACD, Signal, ROC-10%, Stoch %K, Williams %R-14), "
                        "forecast the next bar and issue an immediate order: **LONG** or **SHORT** (HOLD is prohibited). "
                        'Output strict JSON only: `{"decision": "LONG" | "SHORT", "justification": "..."}`.'
                        + guard
                    ),
                },
                {
                    "role": "user",
                    "content": f"As-of: {snap.display_timestamp}\n15-bar OHLC & Indicators:\n{json.dumps(ohlc_rows)}",
                },
            ],
            role_name="Indicators_Only:Decider",
            temperature=temperature,
            seed=seed,
            max_tokens=180,
        )
        calls.append(dec_rec)
        side = _parse_decision_side(dec_rec.response_text, allow_hold=False)

    elif arm_name == "Charts_Only":
        # 1-call pure VLM chart-reading ablation (2 QuantAgent PNGs, 0 numerical JSON)
        kline_b64 = render_quantagent_png_b64(snap.window_df, with_trendlines=False, with_color_volume=False)
        trend_b64 = render_quantagent_png_b64(snap.window_df, with_trendlines=True, with_color_volume=False)
        dec_rec = client.chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You are a visual quantitative trader reading {snap.timeframe} candlestick charts. "
                        "Image 1 shows the recent 40 candlesticks; Image 2 shows the recent 50 candlesticks with fitted support (blue) and resistance (red) lines. "
                        "Issue an immediate order for the next bar: **LONG** or **SHORT** (HOLD is prohibited). "
                        'Output strict JSON only: `{"decision": "LONG" | "SHORT", "justification": "..."}`.'
                        + guard
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Inspect Image 1 (40-bar K-line) and Image 2 (50-bar trendlines) as of {snap.display_timestamp} and output JSON."},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{kline_b64}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{trend_b64}"}},
                    ],
                },
            ],
            role_name="Charts_Only:VisionDecider",
            temperature=temperature,
            seed=seed,
            max_tokens=180,
        )
        calls.append(dec_rec)
        side = _parse_decision_side(dec_rec.response_text, allow_hold=False)

    elif arm_name == "MultiScale_VLM":
        # Hu et al. (`arXiv:2604.12659`) dual-scale candlestick + MA5/MA20 + color-coded volume PNG (1 VLM call)
        ms_b64 = render_multiscale_png_b64(snap.window_df)
        dec_rec = client.chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You are a multi-scale visual stock/market forecaster (`arXiv:2604.12659`) analyzing {snap.timeframe} candlesticks. "
                        "The left panel shows long-horizon 4x-compressed macro candlesticks with MA5 (orange), MA20 (purple), and color-coded volume bars; "
                        "the right panel shows the recent 40 detailed candlesticks with MA5, MA20, and color-coded volume bars. "
                        "Synthesize long-term trend direction with short-term inflection points and output strict JSON: "
                        '`{"decision": "LONG" | "SHORT", "justification": "..."}`.'
                        + guard
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Multi-scale candlestick chart as of {snap.display_timestamp}. Output JSON decision."},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{ms_b64}"}},
                    ],
                },
            ],
            role_name="MultiScale_VLM:VisionDecider",
            temperature=temperature,
            seed=seed,
            max_tokens=180,
        )
        calls.append(dec_rec)
        side = _parse_decision_side(dec_rec.response_text, allow_hold=False)

    elif arm_name == "VISTA_CoT":
        # Khezresmaeilzadeh et al. (`VISTA`, `arXiv:2505.18570`): 40-bar close line PNG + textual close series + zero-shot CoT
        line_b64 = render_vista_line_png_b64(snap.window_df)
        closes_20 = [round(float(x), 2) for x in snap.window_df["close"].tail(20).tolist()]
        dec_rec = client.chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You are VISTA (`arXiv:2505.18570`), a multimodal time-series forecaster operating on {snap.timeframe} intervals. "
                        "Combine the visual 40-step close-price trajectory chart with the exact recent 20 numerical close prices. "
                        "Briefly note trend, local extrema, and momentum, then predict next-bar direction (`LONG` if higher, `SHORT` if lower) in strict JSON: "
                        '`{"decision": "LONG" | "SHORT", "justification": "..."}`.'
                        + guard
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"As-of: {snap.display_timestamp} | Recent 20 closes: {closes_20}\nInspect the 40-step line chart and output JSON.",
                        },
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{line_b64}"}},
                    ],
                },
            ],
            role_name="VISTA_CoT:VisionDecider",
            temperature=temperature,
            seed=seed,
            max_tokens=180,
        )
        calls.append(dec_rec)
        side = _parse_decision_side(dec_rec.response_text, allow_hold=False)

    else:
        raise ValueError(f"Unknown visual arm: {arm_name}")

    action, weight = _side_to_action_and_weight(side)
    dt = time.perf_counter() - t0
    telem = DecisionTelemetry(
        framework=arm_name,
        real_ticker=snap.real_symbol,
        real_date=snap.real_timestamp,
        display_ticker=snap.display_symbol,
        display_date=snap.display_timestamp,
        masked=snap.masked,
        seed=seed,
        action=action,
        target_weight=weight,
        raw_rating=side,
        prompt_tokens=sum(c.prompt_tokens for c in calls),
        completion_tokens=sum(c.completion_tokens for c in calls),
        reasoning_tokens=sum(c.reasoning_tokens for c in calls),
        llm_calls=len(calls),
        wall_time_s=round(dt, 4),
        calls=calls,
    )
    if snap.masked and snap.mask_profile is not None:
        # Audit BOTH full sent textual prompts (plus rendered PNG axis-timestamp strings) AND full completions!
        sub40 = snap.window_df.tail(40)
        sub50 = snap.window_df.tail(50)
        sub120 = snap.window_df.tail(120)
        raster_labels = " ".join(
            [
                str(snap.display_symbol),
                str(snap.display_timestamp),
                str(sub40["date"].iloc[0])[:16],
                str(sub40["date"].iloc[-1])[:16],
                str(sub50["date"].iloc[0])[:16],
                str(sub50["date"].iloc[-1])[:16],
                str(sub120["date"].iloc[0])[:16],
                str(sub120["date"].iloc[-1])[:16],
            ]
        )
        telem.leak_violations = verify_zero_leak_transcript(
            raster_labels + "\n" + telem.full_transcript(),
            snap.mask_profile,
        )
    return telem


def compute_classical_ta_signals(ind_df: pd.DataFrame) -> dict[str, pd.Series]:
    """Deterministic, 0-LLM-call classical technical baselines evaluated on the exact same bars (`+1` LONG, `-1` SHORT, `0` HOLD)."""
    close = ind_df["close"].astype(float)
    macd = ind_df["macd"].astype(float)
    macds = ind_df["macds"].astype(float)
    rsi = ind_df["rsi_14"].astype(float)
    sma20 = ind_df["sma_20"].astype(float)

    # 1. MACD(12,26,9) sign (+1 when MACD >= Signal, -1 when MACD < Signal — exact always-in comparator to mandatory LONG/SHORT)
    s_macd = pd.Series(np.where(macd >= macds, 1.0, -1.0), index=ind_df.index, dtype=float)

    # 2. Trend SMA-20 + RSI filter (+1 if Close >= SMA20 and RSI < 75; -1 if Close < SMA20 and RSI > 25; else 0 HOLD)
    s_rsi_hold = pd.Series(
        np.where((close >= sma20) & (rsi < 75.0), 1.0, np.where((close < sma20) & (rsi > 25.0), -1.0, 0.0)),
        index=ind_df.index,
        dtype=float,
    )

    # 3. 20-bar Donchian Channel Breakout (stateful: +1 on new 20-bar close high, -1 on new 20-bar close low, hold prior state between)
    hi20 = close.shift(1).rolling(20, min_periods=5).max()
    lo20 = close.shift(1).rolling(20, min_periods=5).min()
    raw_brk = np.where(close > hi20, 1.0, np.where(close < lo20, -1.0, np.nan))
    s_donchian = pd.Series(raw_brk, index=ind_df.index, dtype=float).ffill().fillna(0.0)

    return {
        "TA_MACD_AlwaysIn": s_macd,
        "TA_SMA20_RSI_WithHold": s_rsi_hold,
        "TA_Donchian20": s_donchian,
    }
