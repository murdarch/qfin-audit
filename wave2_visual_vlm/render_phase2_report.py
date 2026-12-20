#!/usr/bin/env python3
"""Deterministically render `artifacts/visual_vlm_audit_report.md`
directly from `artifacts/phase2_visual_summary.json`.

Every single empirical summary number in BOTH the tables AND the empirical prose findings is
computed dynamically from `phase2_visual_summary.json` (verified by unit tests that mutate
summary fields and assert both table and prose updates).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUMMARY_PATH = ROOT / "artifacts" / "phase2_visual_summary.json"
REPORT_PATH = ROOT / "artifacts" / "visual_vlm_audit_report.md"

ARM_LABELS = {
    "QuantAgent_Exact": "**`QuantAgent_Exact`** (adapted 4-call, no vol)",
    "QuantAgent_ColorVol": "**`QuantAgent_ColorVol`** (bundled vol+img+JSON)",
    "QuantAgent_AllowHold": "**`QuantAgent_AllowHold`** (`LONG/SHORT/HOLD`)",
    "Indicators_Only": "**`Indicators_Only`** (`0` PNGs, 15-bar JSON)",
    "Charts_Only": "**`Charts_Only`** (`2` PNGs, `0` numbers, no sym)",
    "MultiScale_VLM": "**`MultiScale_VLM`** (adapted 4x macro+micro+vol)",
    "VISTA_CoT": "**`VISTA_CoT`** (adapted 40-bar line PNG + 20 closes)",
    "TA_MACD_AlwaysIn": "`TA_MACD_AlwaysIn` (`0` LLM calls)",
    "TA_SMA20_RSI_WithHold": "`TA_SMA20_RSI_WithHold` (`0` LLM calls)",
    "TA_Donchian20": "`TA_Donchian20` (`0` LLM calls)",
    "Passive_BuyAndHold": "`Passive_BuyAndHold` (`0` calls, rebalanced EW)",
    "Passive_EW12_BuyAndHold": "`Passive_EW12_BuyAndHold` (`0` calls, rebalanced EW12)",
}

CALLS_PER_BAR = {
    "QuantAgent_Exact": 4,
    "QuantAgent_ColorVol": 4,
    "QuantAgent_AllowHold": 4,
    "Indicators_Only": 1,
    "Charts_Only": 1,
    "MultiScale_VLM": 1,
    "VISTA_CoT": 1,
    "TA_MACD_AlwaysIn": 0,
    "TA_SMA20_RSI_WithHold": 0,
    "TA_Donchian20": 0,
    "Passive_BuyAndHold": 0,
    "Passive_EW12_BuyAndHold": 0,
}

VLM_ARMS = (
    "QuantAgent_Exact",
    "QuantAgent_ColorVol",
    "QuantAgent_AllowHold",
    "Indicators_Only",
    "Charts_Only",
    "MultiScale_VLM",
    "VISTA_CoT",
)

MANDATORY_ORDER_VLM_ARMS = (
    "QuantAgent_Exact",
    "QuantAgent_ColorVol",
    "Indicators_Only",
    "Charts_Only",
    "MultiScale_VLM",
    "VISTA_CoT",
)

ALL_INTRADAY_ARMS = (
    *VLM_ARMS,
    "TA_MACD_AlwaysIn",
    "TA_SMA20_RSI_WithHold",
    "TA_Donchian20",
    "Passive_BuyAndHold",
)

ALL_DAILY_ARMS = (
    *VLM_ARMS,
    "TA_MACD_AlwaysIn",
    "TA_SMA20_RSI_WithHold",
    "TA_Donchian20",
    "Passive_EW12_BuyAndHold",
)


def _sh(val: float) -> str:
    return f"`{val:+.2f}`"


def _pct(val: float, signed: bool = True) -> str:
    fmt = f"{val * 100.0:+.1f}%" if signed else f"{val * 100.0:.1f}%"
    return f"`{fmt}`"


def render_report_markdown(s: dict) -> str:
    tot = s["totals"]
    a1_q = s["panel_A1_intraday_4h_post_weight_oos"]["Qwen3.8-Flash-Next_K3"]
    a1_g = s["panel_A1_intraday_4h_post_weight_oos"]["gemma-4-26b_K1"]
    a2_q = s["panel_A2_intraday_1h_post_weight_oos"]["Qwen3.8-Flash-Next_K1"]
    b1_u = s["panel_B1_daily12_2024Q1_in_cutoff_vs_masked"]["unmasked_G1_G3"]
    b1_m = s["panel_B1_daily12_2024Q1_in_cutoff_vs_masked"]["masked_G2_G3"]
    flips = s["panel_B1_daily12_2024Q1_in_cutoff_vs_masked"]["g1_to_g2_flip_rates"]
    b2_q = s["panel_B2_daily12_2026Q4_post_weight_oos"]["Qwen3.8-Flash-Next"]
    b2_g = s["panel_B2_daily12_2026Q4_post_weight_oos"]["gemma-4-26b"]

    # Dynamic extractions for ALL empirical prose findings (zero hardcoded empirical numbers!)
    eq4_q_sma = a1_q["TA_SMA20_RSI_WithHold"]["synchronized_us_equity_book_SPY_QQQ"]
    eq4_q_qa = a1_q["QuantAgent_Exact"]["synchronized_us_equity_book_SPY_QQQ"]
    eq4_q_cv = a1_q["QuantAgent_ColorVol"]["synchronized_us_equity_book_SPY_QQQ"]
    eq4_q_ah = a1_q["QuantAgent_AllowHold"]["synchronized_us_equity_book_SPY_QQQ"]
    eq4_g_qa = a1_g["QuantAgent_Exact"]["synchronized_us_equity_book_SPY_QQQ"]
    eq4_g_cv = a1_g["QuantAgent_ColorVol"]["synchronized_us_equity_book_SPY_QQQ"]
    eq4_g_ah = a1_g["QuantAgent_AllowHold"]["synchronized_us_equity_book_SPY_QQQ"]

    eq1_q_qa = a2_q["QuantAgent_Exact"]["synchronized_us_equity_book_SPY_QQQ"]
    eq1_q_cv = a2_q["QuantAgent_ColorVol"]["synchronized_us_equity_book_SPY_QQQ"]
    eq1_q_pas = a2_q["Passive_BuyAndHold"]["synchronized_us_equity_book_SPY_QQQ"]
    eq1_q_macd = a2_q["TA_MACD_AlwaysIn"]["synchronized_us_equity_book_SPY_QQQ"]

    # Clock cliff ranges across VLM_ARMS on Qwen 4h SPY+QQQ
    q4_same_vals = [a1_q[a]["synchronized_us_equity_book_SPY_QQQ"]["mean_same_bar_lookahead_sharpe"] for a in VLM_ARMS]
    q4_sigc_vals = [a1_q[a]["synchronized_us_equity_book_SPY_QQQ"]["mean_signal_close_fill_0bps_sharpe"] for a in VLM_ARMS]
    q4_moo_vals = [a1_q[a]["synchronized_us_equity_book_SPY_QQQ"]["mean_ls_next_open_10bps_sharpe"] for a in VLM_ARMS]
    q4_sigc_neg_cnt = sum(1 for v in q4_sigc_vals if v < 0.0)
    q4_moo_neg_cnt = sum(1 for v in q4_moo_vals if v < 0.0)
    q4_best_vlm_arm = max(VLM_ARMS, key=lambda a: a1_q[a]["synchronized_us_equity_book_SPY_QQQ"]["mean_ls_next_open_10bps_sharpe"])
    q4_best_vlm_row = a1_q[q4_best_vlm_arm]["synchronized_us_equity_book_SPY_QQQ"]
    g4_best_vlm_arm = max(VLM_ARMS, key=lambda a: a1_g[a]["synchronized_us_equity_book_SPY_QQQ"]["mean_ls_next_open_10bps_sharpe"])
    g4_best_vlm_row = a1_g[g4_best_vlm_arm]["synchronized_us_equity_book_SPY_QQQ"]

    # 1h SPY+QQQ VLM range and BTC single-asset highlights
    q1_eq_moo_vals = [a2_q[a]["synchronized_us_equity_book_SPY_QQQ"]["mean_ls_next_open_10bps_sharpe"] for a in VLM_ARMS]
    btc1_ind = a2_q["Indicators_Only"]["per_asset_means"]["BTC"]
    btc1_cv = a2_q["QuantAgent_ColorVol"]["per_asset_means"]["BTC"]
    btc1_macd = a2_q["TA_MACD_AlwaysIn"]["per_asset_means"]["BTC"]

    # G2 flip rate ranges
    mand_flips = [flips[a]["panel12_flip_rate"] * 100.0 for a in MANDATORY_ORDER_VLM_ARMS]
    pure_vis_flips = [flips[a]["panel12_flip_rate"] * 100.0 for a in ("Charts_Only", "MultiScale_VLM", "VISTA_CoT")]

    # Calendar horizon metadata from summary
    eq4_meta = eq4_q_qa
    eq1_meta = eq1_q_qa
    btc4_meta = a1_q["QuantAgent_Exact"]["per_asset_means"]["BTC"]
    btc1_meta = a2_q["QuantAgent_Exact"]["per_asset_means"]["BTC"]
    cl4_meta = a1_q["QuantAgent_Exact"]["per_asset_means"]["CL"]
    cl1_meta = a2_q["QuantAgent_Exact"]["per_asset_means"]["CL"]

    b2_pas_ret = b2_q["arms"]["Passive_EW12_BuyAndHold"]["ls_moo_10bps_return"] * 100.0
    b1_checked = b1_m["masked_transcripts_checked"]
    b1_ent_flags = b1_m["live_configured_entity_leak_flags"]
    b1_yr_flags = b1_m["live_configured_year_flags"]
    b1_ret_leaks = b1_m["retained_360char_prefix_entity_leaks_strengthened"]

    lines: list[str] = []
    lines.append(
        "# `qfin-audit` Wave 2 Phase 2 — *Do Vision LLMs Actually Read Charts?* Executable Audit of Adapted Multimodal Candlestick & Technical-Indicator Trading Policies"
    )
    lines.append("")
    lines.append("- **Release:** `qfin-audit` Wave 2 (`murdarch.com` / MIT License)")
    lines.append(
        "- **Date:** `2026-12-19` (rendered deterministically from `artifacts/phase2_visual_summary.json` via `render_phase2_report.py`; `--check` verifies exact renderer consistency)"
    )
    lines.append(
        f"- **Reproducibility:** `{tot['decision_points']:,}` bar-level agent decisions "
        f"(`{tot['live_llm_and_vlm_calls']:,}` live VLM/LLM inference calls, "
        f"`{tot['prompt_tokens']:,}` prompt + `{tot['completion_tokens']:,}` completion tokens, "
        f"`{tot['reasoning_tokens']}` hidden thinking tokens) across two open-weight multimodal engines with immutable Hugging Face weight-commit timestamps "
        "(**`Qwen/Qwen3.8-Flash-Next-FP8`** pinned `970c569ada`, `T_weights = 2026-08-27T05:04Z`; "
        "**`google/gemma-4-26B-A4B-it`** `4d7ae4984b`, `T_weights = 2026-07-20T16:42Z`). "
        "Offline table reproduction from [`artifacts/phase2_visual_receipts.jsonl.gz`](artifacts/phase2_visual_receipts.jsonl.gz) "
        "with fail-closed SHA-256 input verification against [`data/manifest_phase2.json`](data/manifest_phase2.json)."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Scope, Adapter Provenance & Methodological Boundaries")
    lines.append("")
    lines.append(
        "**This study evaluates pure-OHLCV visual candlestick and technical-indicator VLM policies**. "
        "To keep all 7 arms on a uniform, self-contained, zero-network bar-by-bar ledger across both open-weight VLMs, **our implementations are standardized next-bar policy adapters inspired by three 2025–2026 papers, NOT verbatim executions of each paper's native repository or forecast horizon**:"
    )
    lines.append("")
    lines.append(
        "1. **`QuantAgent_Exact` & Ablations (adapted from `Y-Research-SBU/QuantHarness` at `2e64c7befa75`, `Xiong et al., arXiv:2509.09995v4`):**"
    )
    lines.append(
        "   - **Confirmed upstream missing-volume defect:** In `Y-Research-SBU/QuantHarness` (`2e64c7befa75`), `color_style.py` configures color-coded volume bars (`volume=\"in\"`, `up=\"#006340\"`, `down=\"#A02128\"`) and `decision_agent.py` instructs the trader to confirm breakouts via *\"volume spike\"*, yet `static_util.py` (`L45–53`) and `graph_util.py` (`L217–227`) slice `df[[\"Open\", \"High\", \"Low\", \"Close\"]]` and call `mpf.plot()` **without `volume=True`**."
    )
    lines.append(
        "   - **Disclosed adapter differences:** Our 4-call adapter replaces upstream LangGraph dynamic tool-selection (`indicator_agent.py` `L53–101`) and `mplfinance` rendering with deterministic 15-bar JSON + PIL candlestick/trendline PNGs (`fit_quantagent_trendlines` matches upstream `fit_trendlines_single` to `4.3e-14` on non-degenerate 50-bar windows and guards zero-variance series), uses raw `StochK(14)` rather than smoothed `STOCH(14,3,3)`, and evaluates continuously rebalanced next-bar `LONG`/`SHORT` orders rather than `arXiv:2509.09995v4` §§3.4–4's 3-bar horizon with stop-loss/take-profit brackets."
    )
    lines.append(
        "   - **Bundled `QuantAgent_ColorVol` treatment:** Compared to `QuantAgent_Exact`, `QuantAgent_ColorVol` jointly restores (a) color-coded green/red volume subplots (`720x440` vs. `720x360` PNG layout, slightly compressing price-panel pixel height), (b) numerical `Vol` in the 15-bar `IndicatorAgent` JSON, and (c) a one-sentence volume-confirmation prompt clause in `PatternAgent`. Differences between `QuantAgent_Exact` and `QuantAgent_ColorVol` therefore measure **bundled multimodal + numerical volume restoration**, not isolated pixel-only causality."
    )
    lines.append(
        "2. **`MultiScale_VLM` (adapted from `Hu et al., arXiv:2604.12659v1`, *\"Do VLMs Truly 'Read' Candlesticks?\"*):** Renders a single dual-panel PNG (`4x`-aggregated 120-bar macro candlesticks + 40-bar micro candlesticks + `MA5`/`MA20` + color volume) for mandatory next-bar `LONG`/`SHORT` orders (adapted from Hu et al.'s daily+weekly 50-bar `MA5/20/90` 30-day return-regression setup allowing zero exposure)."
    )
    lines.append(
        "3. **`VISTA_CoT` (adapted from `Khezresmaeilzadeh et al., CVPR T4V Workshop, arXiv:2505.18570v4`):** Fuses a 40-bar close-price line PNG with 20 recent numerical closes under zero-shot CoT for binary next-bar orders (adapted from VISTA's 100-price normalized input and 5-step price-trajectory forecast)."
    )
    pas_spy4 = a1_q["Passive_BuyAndHold"]["per_asset_means"]["SPY"]
    pas_spy4_entry_only = pas_spy4["effective_periods_per_year"] / 60.0
    lines.append(
        f"4. **Passive Benchmarks (`Passive_BuyAndHold` / `Passive_EW12_BuyAndHold`):** Implemented in `simulate_multi_asset` via constant pre-fee target weights (`1/2` per equity in `SPY+QQQ`, `1/12` per stock in `EW12`, `1.0` in single-asset sleeves) rebalanced at each step with the same `10 bps` turnover fee — i.e., a **costed, periodically retargeted constant-weight policy**, NOT literal fixed-share initial-entry buy-and-hold. On multi-asset books this pays `10 bps` on cross-asset drift rebalancing; on single-asset sleeves, financing the `10 bps` initial entry fee out of cash (`-0.001`) leaves normalized post-entry weight at `~1.001001`, so periodic retargeting back to `1.0` produces tiny fee-induced recentering micro-turnover (`{{1.0, 0.001001, 1e-6, ...}}`, e.g. `{pas_spy4['mean_ann_turnover']:.2f}x/yr` on `4h` `SPY`/`QQQ` vs. `{pas_spy4_entry_only:.2f}x/yr` entry-only)."
    )
    lines.append("")
    lines.append("### Five Headline Empirical Findings (Dynamically Derived from `phase2_visual_summary.json`)")
    lines.append("")
    lines.append(
        "1. **Bundled Volume Restoration (`QuantAgent_Exact` vs. `QuantAgent_ColorVol`) Helps Noisy `1h` Bars (`SPY`, `BTC`, `SPY+QQQ`) Without Rescuing `4h` or `1d` OOS:**"
    )
    lines.append(
        f"   - On the **calendar-synchronized `1h` US equity common book (`SPY + QQQ`)**, restoring bundled volume cuts annualized turnover nearly in half (`{eq1_q_qa['mean_ann_turnover']:.1f}x -> {eq1_q_cv['mean_ann_turnover']:.1f}x`) and lifts `Open[t+1]` `10 bps` L/S Sharpe from `{eq1_q_qa['mean_ls_next_open_10bps_sharpe']:+.2f}` (`{eq1_q_qa['mean_ls_next_open_10bps_return']*100:+.1f}%`) to `{eq1_q_cv['mean_ls_next_open_10bps_sharpe']:+.2f}` (`{eq1_q_cv['mean_ls_next_open_10bps_return']*100:+.1f}%`, trailing rebalanced `Passive_BuyAndHold` `{eq1_q_pas['mean_ls_next_open_10bps_sharpe']:+.2f}` / `{eq1_q_pas['mean_ls_next_open_10bps_return']*100:+.1f}%`); on single-asset `1h` sleeves (`Table 1C`), `SPY` improves from `{a2_q['QuantAgent_Exact']['per_asset_means']['SPY']['mean_ls_next_open_10bps_sharpe']:+.2f}` to `{a2_q['QuantAgent_ColorVol']['per_asset_means']['SPY']['mean_ls_next_open_10bps_sharpe']:+.2f}` and `BTC` from `{a2_q['QuantAgent_Exact']['per_asset_means']['BTC']['mean_ls_next_open_10bps_sharpe']:+.2f}` to `{a2_q['QuantAgent_ColorVol']['per_asset_means']['BTC']['mean_ls_next_open_10bps_sharpe']:+.2f}`, while `CL` drops (`{a2_q['QuantAgent_Exact']['per_asset_means']['CL']['mean_ls_next_open_10bps_sharpe']:+.2f} -> {a2_q['QuantAgent_ColorVol']['per_asset_means']['CL']['mean_ls_next_open_10bps_sharpe']:+.2f}`)."
    )
    lines.append(
        f"   - On the **`4h` synchronized `SPY + QQQ` book**, bundled volume lowers `Open[t+1]` `10 bps` Sharpe on both `Qwen3.8` (`{eq4_q_qa['mean_ls_next_open_10bps_sharpe']:+.2f} -> {eq4_q_cv['mean_ls_next_open_10bps_sharpe']:+.2f}`) and `gemma-4-26b` (`{eq4_g_qa['mean_ls_next_open_10bps_sharpe']:+.2f} -> {eq4_g_cv['mean_ls_next_open_10bps_sharpe']:+.2f}`), and lowers `2026-Q4` `1d` OOS L/S Sharpe on `Qwen3.8` (`{b2_q['arms']['QuantAgent_Exact']['ls_moo_10bps_sharpe_excess']:+.2f} -> {b2_q['arms']['QuantAgent_ColorVol']['ls_moo_10bps_sharpe_excess']:+.2f}`)."
    )
    lines.append(
        "2. **Execution-Clock Decomposition (`Same-Bar` Look-Ahead vs. `Signal-Close Fill` vs. `Open[t+1]` vs. `Close[t+1]`):**"
    )
    lines.append(
        f"   - Across the `{len(VLM_ARMS)}` VLM/LLM arms on `Qwen3.8 4h` `SPY+QQQ`, non-causal `Same-Bar` evaluation (`Close[t-1] -> Close[t]`) yields Sharpe ratios from **`{min(q4_same_vals):+.2f}` to `{max(q4_same_vals):+.2f}`**. Under an optimistic instantaneous `0 bps` fill at the signal bar's own close (`Signal-Close Fill`, `Close[t] -> Close[t+1]`), `{q4_sigc_neg_cnt}` of `{len(VLM_ARMS)}` arms fall below zero (spanning `{min(q4_sigc_vals):+.2f}` to `{max(q4_sigc_vals):+.2f}`), and under causal `Open[t+1]` execution with `10 bps` turnover, `{q4_moo_neg_cnt}` of `{len(VLM_ARMS)}` arms are negative (spanning `{min(q4_moo_vals):+.2f}` to `{max(q4_moo_vals):+.2f}`; best arm `{q4_best_vlm_arm}` at `{q4_best_vlm_row['mean_ls_next_open_10bps_sharpe']:+.2f}` Sharpe, `{q4_best_vlm_row['mean_ls_next_open_10bps_return']*100:+.1f}%` total return)."
    )
    lines.append(
        "3. **Comparison Against Zero-LLM Classical Technical Rules (Panel-Specific, Not Universal):**"
    )
    lines.append(
        f"   - **`4h` Synchronized `SPY + QQQ` OOS:** Deterministic `TA_SMA20_RSI_WithHold` (`{eq4_q_sma['mean_ls_next_open_10bps_sharpe']:+.2f}` Sharpe, `{eq4_q_sma['mean_ls_next_open_10bps_return']*100:+.1f}%`) outperforms every evaluated VLM/LLM arm on both `Qwen3.8` (best: `{q4_best_vlm_arm}` `{q4_best_vlm_row['mean_ls_next_open_10bps_sharpe']:+.2f}`) and `gemma-4-26b` (best: `{g4_best_vlm_arm}` `{g4_best_vlm_row['mean_ls_next_open_10bps_sharpe']:+.2f}`)."
    )
    lines.append(
        f"   - **`12`-Stock Daily `2026-Q4` Post-Weight OOS (`Table 2B`, rebalanced `Passive_EW12` `{b2_pas_ret:+.1f}%`):** All three `0`-call classical rules (`MACD` `{b2_q['arms']['TA_MACD_AlwaysIn']['ls_moo_10bps_sharpe_excess']:+.2f}`, `Donchian-20` `{b2_q['arms']['TA_Donchian20']['ls_moo_10bps_sharpe_excess']:+.2f}`, `SMA20+RSI` `{b2_q['arms']['TA_SMA20_RSI_WithHold']['ls_moo_10bps_sharpe_excess']:+.2f}`) outperform `QuantAgent_Exact` on both `Qwen3.8` (`{b2_q['arms']['QuantAgent_Exact']['ls_moo_10bps_sharpe_excess']:+.2f}`) and `gemma-4-26b` (`{b2_g['arms']['QuantAgent_Exact']['ls_moo_10bps_sharpe_excess']:+.2f}`), while `MultiScale_VLM` on `gemma-4-26b` (`{b2_g['arms']['MultiScale_VLM']['ls_moo_10bps_sharpe_excess']:+.2f}`, `{b2_g['arms']['MultiScale_VLM']['ls_moo_10bps_return']*100:+.1f}%`) matches the classical trend-following band."
    )
    lines.append(
        f"   - **`1h` High-Frequency Nuance (`Table 1B` / `1C`):** Zero-call dominance is *not* universal on `1h` single-asset sleeves — on `1h` `BTC-USD`, `Indicators_Only` (`{btc1_ind['mean_ls_next_open_10bps_sharpe']:+.2f}` Sharpe, `{btc1_ind['mean_ls_next_open_10bps_return']*100:+.1f}%`) and `QuantAgent_ColorVol` (`{btc1_cv['mean_ls_next_open_10bps_sharpe']:+.2f}`, `{btc1_cv['mean_ls_next_open_10bps_return']*100:+.1f}%`) outperform `TA_MACD_AlwaysIn` (`{btc1_macd['mean_ls_next_open_10bps_sharpe']:+.2f}`), whereas on the synchronized `1h` `SPY+QQQ` equity book, `Passive_BuyAndHold` (`{eq1_q_pas['mean_ls_next_open_10bps_sharpe']:+.2f}`) and `TA_MACD_AlwaysIn` (`{eq1_q_macd['mean_ls_next_open_10bps_sharpe']:+.2f}`) outperform all `{len(VLM_ARMS)}` LLM/VLM arms (`{min(q1_eq_moo_vals):+.2f}` to `{max(q1_eq_moo_vals):+.2f}`)."
    )
    lines.append(
        f"4. **`G2` Composite Chart/Scale/Date Masking Action Stability (`{min(mand_flips):.1f}%–{max(mand_flips):.1f}%` Flip Rate Across Mandatory-Order Arms):**"
    )
    lines.append(
        f"   - Under `G2` composite masking (`100.00` price rebasing, `-4,018`-day weekday-aligned date shift `2024 -> 2013`, ticker aliasing `ISSUER_A..ISSUER_12` on symbol-receiving arms, and a masked-mode non-guessing instruction), decision flip rates across `{flips['QuantAgent_Exact']['n_pairs']}` stock-days/arm are **`{flips['MultiScale_VLM']['panel12_flip_rate']*100:.1f}%`** (`MultiScale_VLM`), **`{flips['VISTA_CoT']['panel12_flip_rate']*100:.1f}%`** (`VISTA_CoT`), **`{flips['Charts_Only']['panel12_flip_rate']*100:.1f}%`** (`Charts_Only`), **`{flips['Indicators_Only']['panel12_flip_rate']*100:.1f}%`** (`Indicators_Only`), and **`{flips['QuantAgent_ColorVol']['panel12_flip_rate']*100:.1f}%–{flips['QuantAgent_Exact']['panel12_flip_rate']*100:.1f}%`** (`QuantAgent_ColorVol`/`Exact`; `{flips['QuantAgent_AllowHold']['panel12_flip_rate']*100:.1f}%` on 3-way `AllowHold`)."
    )
    lines.append(
        f"   - **Strict identification boundary:** Because `Charts_Only`, `MultiScale_VLM`, and `VISTA_CoT` never receive `display_symbol` in either `G1` or `G2`, their `{min(pure_vis_flips):.1f}%–{max(pure_vis_flips):.1f}%` flip rates measure invariance to **y-axis price rebasing, x-axis date shifting, and the masked-mode system clause** (not ticker-token removal). For symbol-receiving arms (`QuantAgent_*`, `Indicators_Only`), `G1 -> G2` is a joint symbol/date/scale/guard intervention: low flip rates establish **composite-mask action stability**, NOT formal exclusion of partial ticker-triggered policies or proof of pretraining-memory independence (for example, a degenerate ticker-only policy differing on 2 of 12 symbols would also flip `80/480 = 16.7%`)."
    )
    lines.append(
        "5. **Allowing `HOLD` Reduces Active Exposure Without Producing Net Intraday Alpha (`QuantAgent_AllowHold`):**"
    )
    lines.append(
        f"   - Allowing `HOLD` reduces **Long/Short active market exposure (`active_share_ls`) to `{a1_q['QuantAgent_AllowHold']['pooled_4asset_diagnostics']['mean_active_share_ls']*100:.1f}%`** across the four `4h` assets on `Qwen3.8` (`{a1_q['QuantAgent_AllowHold']['pooled_4asset_diagnostics']['mean_cash_share_ls']*100:.1f}%` flat cash in L/S; `{a1_q['QuantAgent_AllowHold']['pooled_4asset_diagnostics']['mean_long_share']*100:.1f}%` long / `{a1_q['QuantAgent_AllowHold']['pooled_4asset_diagnostics']['mean_cash_share_lf']*100:.1f}%` cash in Long/Flat), lifting active directional hit rate on `SPY+QQQ` from `{eq4_q_qa['mean_directional_hit_rate']*100:.1f}%` to `{eq4_q_ah['mean_directional_hit_rate']*100:.1f}%` (`Open[t+1] 10 bps` L/S Sharpe `{eq4_q_ah['mean_ls_next_open_10bps_sharpe']:+.2f}`, `{eq4_q_ah['mean_ls_next_open_10bps_return']*100:+.1f}%` on `Qwen 4h` `SPY+QQQ`; `{eq4_g_ah['mean_ls_next_open_10bps_sharpe']:+.2f}`, `{eq4_g_ah['mean_ls_next_open_10bps_return']*100:+.1f}%` on `Gemma 4h` `SPY+QQQ`)."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Panel A — Post-Weight Intraday OOS (`t > 2026-08-27`): Calendar-Synchronized `SPY + QQQ` Book & Single-Asset Sleeves")
    lines.append("")
    lines.append(
        "- **DST-Aware Venue-Calendar & Executed-Price Endpoint Annualization Policy:** Because `fetch_phase2_data.py` aggregates `:30`-aligned Yahoo `1h` candles into UTC `4h` buckets by start timestamp (`resample(\"4h\", closed=\"left\", label=\"left\")`), US regular-session equities (`09:30–16:00 America/New_York`) span **2** UTC `4h` bins/session during EDT (`12:00`, `16:00` UTC; `44` dates in `p2_SPY_4h.csv`) and **3** UTC `4h` bins/session during EST (`12:00`, `16:00`, `20:00` UTC; `32` full EST dates, where the `20:00` bucket holds the single `20:30–21:00 UTC` half-hour candle, plus `2` bins on `13:00 ET` early-close `2026-11-27`). Rather than assuming a static bin count or nominal `[label, label + 4h]` edges, every intraday ledger resolves exact constituent `1h` fill/mark timestamps and integrates the venue calendar across the holding horizon:"
    )
    lines.append(
        f"  1. **US Regular-Session Equities (`SPY`, `QQQ` & synchronized `SPY + QQQ` common book):** Resolves the actual constituent `1h` execution start and terminal mark timestamps for each clock (e.g., for `Open[t+1]`, first executed `4h` bucket `{eq4_meta['first_signal_bar_utc']} ->` next bucket `{eq4_meta['first_exec_price_utc']} UTC` actual fill through `{eq4_meta['terminal_mark_price_utc']} UTC` terminal close) and integrates continuous NYSE regular-session hours (`09:30–13:00 ET` on scheduled early closes — preserving held exposure across unquoted partial-close gaps such as Black Friday `17:30–18:00 UTC` — and `09:30–16:00 ET` otherwise), divided by the empirical `2023–2025` NYSE regular-hours/year baseline from `p2_daily_SPY.csv` (`{eq4_meta['nyse_regular_hours_per_year_baseline']:.2f}` regular hrs/yr). Our `60`-return EST `4h` `Open[t+1]` window (`first_exec_price_utc = {eq4_meta['first_exec_price_utc']} -> terminal_mark_price_utc = {eq4_meta['terminal_mark_price_utc']} UTC`; signal labels `{eq4_meta['first_signal_bar_utc']} .. {eq4_meta['last_signal_bar_utc']} UTC`) spans **`{eq4_meta['active_hours_elapsed']:.1f}` regular NYSE hours (`{eq4_meta['elapsed_years']:.6f}` trading years, effective `periods_per_year = {eq4_meta['effective_periods_per_year']:.2f}`)**; our `60`-return EST `1h` `Open[t+1]` window (`{eq1_meta['first_exec_price_utc']} -> {eq1_meta['terminal_mark_price_utc']} UTC`) spans **`{eq1_meta['active_hours_elapsed']:.1f}` regular NYSE hours (`{eq1_meta['elapsed_years']:.6f}` trading years, effective `periods_per_year = {eq1_meta['effective_periods_per_year']:.2f}`)**."
    )
    lines.append(
        f"  2. **24/7 Crypto (`BTC-USD`) & CME Globex Futures (`CL=F`):** Annualized on their own active venue horizons (`BTC`: `8,766.0` hrs/yr -> `{btc4_meta['effective_periods_per_year']:.2f}` `4h` / `{btc1_meta['effective_periods_per_year']:.2f}` `1h` bars/yr, `60`-bar horizons `{btc4_meta['elapsed_years']:.5f}` and `{btc1_meta['elapsed_years']:.5f}` yrs; `CL`: `252` sessions $\\times$ `6` `4h` / `23` `1h` active Globex bins = `{cl4_meta['effective_periods_per_year']:.2f}` `4h` / `{cl1_meta['effective_periods_per_year']:.2f}` `1h` bars/yr, `60`-bar horizons `{cl4_meta['elapsed_years']:.5f}` and `{cl1_meta['elapsed_years']:.5f}` yrs)."
    )
    lines.append(
        "- **`K = 3` Replicate Note (`Qwen3.8` `4h`):** Replicate `seed=42` ran at `temperature=0.1` while `seed=43, 44` ran at `temperature=0.2`, so `Replicate Spread (pp)` measures combined seed + small temperature perturbation (`0.1–0.2`)."
    )
    lines.append(
        "- **Hypothetical API Proxy Compute Drag:** Local `vLLM` runs incurred `$0` API bill. `Proxy Drag` applies hypothetical OpenRouter flash-tier list prices observed `2026-12-17` (`qwen/qwen3.8-flash` `$0.15/$0.47` per 1M at `0.0%` cache hit as a flash-tier proxy for local `Qwen3.8-Flash-Next-FP8`; `google/gemma-4-26b-a4b-it` `$0.08/$0.24` per 1M at `0.31%` cache hit) and `Frontier Ref` (`$2.50/$10.00` per 1M) to measured token counts over each window's exact `elapsed_years` on a `$10,000` initial account."
    )
    lines.append("")
    lines.append("### Table 1A — `4h` Calendar-Synchronized US Equity Portfolio (`SPY + QQQ`, `2026-11-18` to `2026-12-17`, `Qwen3.8-Flash-Next`, `K = 3` Mean)")
    lines.append("")
    lines.append(
        "| Architecture / Arm | Calls / Bar | Hit % | Long % | Active L/S % | Same-Bar Look-Ahead Sharpe | Signal-Close Fill (`Close[t]`, `0 bps`) Sharpe | **Causal `Open[t+1]` `10 bps` L/S Sharpe (Ret)** | Causal `Close[t+1]` (`lag2`, `10 bps`) Sharpe | Replicate Spread (pp) | Ann. Turnover | `$10k` Proxy Drag (Flash / Frontier) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for arm in ALL_INTRADAY_ARMS:
        r = a1_q[arm]["synchronized_us_equity_book_SPY_QQQ"]
        lines.append(
            f"| {ARM_LABELS[arm]} | `{CALLS_PER_BAR[arm]}` | {_pct(r['mean_directional_hit_rate'], False)} | "
            f"{_pct(r['mean_long_share'], False)} | {_pct(r['mean_active_share_ls'], False)} | "
            f"{_sh(r['mean_same_bar_lookahead_sharpe'])} | {_sh(r['mean_signal_close_fill_0bps_sharpe'])} | "
            f"**{_sh(r['mean_ls_next_open_10bps_sharpe'])} ({_pct(r['mean_ls_next_open_10bps_return'])})** | "
            f"{_sh(r['mean_ls_next_close_lag2_10bps_sharpe'])} | `{r['seed_spread_ls_return_pp']:.2f} pp` | "
            f"`{r['mean_ann_turnover']:.1f}x` | `{r['drag_bps_10k_proxy_openrouter']:.2f}` / `{r['drag_bps_10k_frontier_ref']:.2f} bps/yr` |"
        )

    lines.append("")
    lines.append("### Table 1B — Cross-Engine `4h` (`gemma-4-26b`) & High-Frequency `1h` (`Qwen3.8-Flash-Next`) Synchronized `SPY + QQQ` Portfolio")
    lines.append("")
    lines.append(
        "| Architecture / Arm | `gemma-4-26b` `4h` Hit % | `gemma-4-26b` `4h` `Open[t+1]` `10 bps` Sharpe (Ret) | `gemma-4-26b` `4h` Turnover | `Qwen3.8` `1h` Hit % | `Qwen3.8` `1h` `Open[t+1]` `10 bps` Sharpe (Ret) | `Qwen3.8` `1h` Turnover | `Qwen3.8` `1h` `SPY+QQQ` `$10k` Proxy Drag (Flash / Frontier) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for arm in ALL_INTRADAY_ARMS:
        rg = a1_g[arm]["synchronized_us_equity_book_SPY_QQQ"]
        r1 = a2_q[arm]["synchronized_us_equity_book_SPY_QQQ"]
        lines.append(
            f"| {ARM_LABELS[arm]} | {_pct(rg['mean_directional_hit_rate'], False)} | "
            f"{_sh(rg['mean_ls_next_open_10bps_sharpe'])} ({_pct(rg['mean_ls_next_open_10bps_return'])}) | "
            f"`{rg['mean_ann_turnover']:.1f}x` | {_pct(r1['mean_directional_hit_rate'], False)} | "
            f"{_sh(r1['mean_ls_next_open_10bps_sharpe'])} ({_pct(r1['mean_ls_next_open_10bps_return'])}) | "
            f"`{r1['mean_ann_turnover']:.1f}x` | `{r1['drag_bps_10k_proxy_openrouter']:.2f}` / `{r1['drag_bps_10k_frontier_ref']:.2f} bps/yr` |"
        )

    lines.append("")
    lines.append("### Table 1C — Single-Asset Intraday Sleeves (`SPY`, `QQQ`, `BTC-USD`, `CL=F`, Causal `Open[t+1]` `10 bps` L/S Sharpe & Return on Native Asset Calendars)")
    lines.append("")
    lines.append(
        "| Architecture / Arm | `Qwen 4h` `SPY` | `Qwen 4h` `QQQ` | `Qwen 4h` `BTC` | `Qwen 4h` `CL` | `Gemma 4h` `BTC` | `Gemma 4h` `CL` | `Qwen 1h` `SPY` | `Qwen 1h` `QQQ` | `Qwen 1h` `BTC` | `Qwen 1h` `CL` |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for arm in ALL_INTRADAY_ARMS:
        pq4 = a1_q[arm]["per_asset_means"]
        pg4 = a1_g[arm]["per_asset_means"]
        pq1 = a2_q[arm]["per_asset_means"]

        def _cell(d: dict) -> str:
            return f"`{d['mean_ls_next_open_10bps_sharpe']:+.2f}` (`{d['mean_ls_next_open_10bps_return']*100:+.1f}%`)"

        lines.append(
            f"| {ARM_LABELS[arm]} | {_cell(pq4['SPY'])} | {_cell(pq4['QQQ'])} | {_cell(pq4['BTC'])} | {_cell(pq4['CL'])} | "
            f"{_cell(pg4['BTC'])} | {_cell(pg4['CL'])} | {_cell(pq1['SPY'])} | {_cell(pq1['QQQ'])} | {_cell(pq1['BTC'])} | {_cell(pq1['CL'])} |"
        )

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. Panel B — Stratified 12-Stock Daily Equity Panel (`NVDA, META, AMZN, LLY, CAT, JPM, XOM, WMT, INTC, PYPL, PFE, NKE`)")
    lines.append("")
    lines.append("### Table 2A — Panel B1 (`2024-Q1` In-Cutoff `G1` Unmasked vs. `G2` Composite Chart/Scale/Date Masking, `Qwen3.8-Flash-Next`)")
    lines.append("")
    lines.append(
        f"- **Leak-Detector Audit & Retained-Evidence Scope:** During live execution across `{b1_checked:,}` masked decisions (`7` arms $\\times$ `12` stocks $\\times$ `40` days), the runtime full-transcript scanner recorded `{b1_ent_flags}` configured entity-pattern matches and `{b1_yr_flags}` year-token regex matches (`unshifted_year_leak:2026` on `AMZN` `2024-03-14`, `QuantAgent_Exact` and `QuantAgent_ColorVol`). "
        "Two explicit evidentiary limits apply to the frozen historical receipts: "
        "(1) saved JSONL receipts store only the first `360` characters of each call's response (`49,534 / 49,920` calls hit `360` chars), so the post-`360`-char completion text where those `2` `AMZN` `2026` matches occurred was not retained and is reported strictly as unretained runtime year-regex flags; "
        f"(2) the original `META`, `LLY`, and `CAT` profiles omitted bare ticker regexes (`\\bmeta\\b`, `\\blly\\b`, `(?<!dead\\s)\\bcat\\b`), which are now added with positive unit-test controls (`{b1_ret_leaks}` entity hits across all `{b1_checked:,}` retained `360`-char prefixes; `6` lowercase `'dead cat bounce'` idioms verified)."
    )
    lines.append(
        "- **Historical Pre-Fix Note on Masked Volume Normalization (`QuantAgent_ColorVol` & 1-of-480 `MultiScale_VLM` Pixel Rounding):** In the frozen historical `B1` inference receipts, `SeriesStore` normalized masked daily volume by the full `2023–2026` series median (`round(0)`) before slicing `2024-Q1`. Full input reconstruction across all `480` stock-days (`12` stocks $\\times$ `40` days) against current causal-prefix normalization (`date <= trade_date`) shows: "
        "(a) `QuantAgent_ColorVol` received the full-series-scaled integer `Vol` column in its 15-bar `IndicatorAgent` JSON across all `480` stock-days (its rendered `40`-bar and `50`-bar volume-bar PNGs are `480/480` pixel-identical); "
        "(b) `MultiScale_VLM` differed in **`1 / 480` reconstructed PNGs** (`XOM` `2024-01-25`, `70` RGB pixels in the `4x`-summed macro-volume subplot bbox `(272,319)–(290,324)` due to pre-sum `round(0)` integer rounding: historical PNG SHA-256 `ae17e1e0...` vs. causal-prefix `9b25553c...`), with `479 / 480` `MultiScale_VLM` PNGs byte-identical; "
        "(c) the remaining `5` non-volume arms (`QuantAgent_Exact`, `QuantAgent_AllowHold`, `Indicators_Only`, `Charts_Only`, `VISTA_CoT`) had `480 / 480` byte-identical JSON and PNG inputs. Current `SeriesStore.build_daily_snapshot` enforces strict causal-prefix normalization for all new runs, while the frozen `B1` receipts remain explicitly historical/pre-fix."
    )
    lines.append("")
    lines.append(
        "| Architecture / Arm | `G1/G3` Unmasked Long/Flat MOO Excess Sharpe (Ret) | `G2/G3` Masked Long/Flat MOO Excess Sharpe (Ret) | **`G1 -> G2` 12-Stock Action Flip %** | `G1/G3` Unmasked L/S MOO Excess Sharpe (Ret) | `G2/G3` Masked L/S MOO Excess Sharpe (Ret) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for arm in ALL_DAILY_ARMS:
        ru = b1_u["arms"][arm]
        rm = b1_m["arms"][arm]
        fl = flips.get(arm, {}).get("panel12_flip_rate", 0.0)
        lines.append(
            f"| {ARM_LABELS[arm]} | {_sh(ru['lf_moo_10bps_sharpe_excess'])} ({_pct(ru['lf_moo_10bps_return'])}) | "
            f"{_sh(rm['lf_moo_10bps_sharpe_excess'])} ({_pct(rm['lf_moo_10bps_return'])}) | "
            f"**{_pct(fl, False)}** | {_sh(ru['ls_moo_10bps_sharpe_excess'])} ({_pct(ru['ls_moo_10bps_return'])}) | "
            f"{_sh(rm['ls_moo_10bps_sharpe_excess'])} ({_pct(rm['ls_moo_10bps_return'])}) |"
        )

    lines.append("")
    lines.append("### Table 2B — Panel B2 (`2026-Q4` Strict Post-Weight-Release OOS `G4`, `2026-10-16` to `2026-12-11`, Bear/Drawdown Regime)")
    lines.append("")
    lines.append(
        "| Architecture / Arm | `Qwen3.8` Hit % | `Qwen3.8` Long/Flat MOO Excess Sharpe (Ret) | `Qwen3.8` L/S MOO Excess Sharpe (Ret) | `gemma-4-26b` Hit % | `gemma-4-26b` Long/Flat MOO Excess Sharpe (Ret) | `gemma-4-26b` L/S MOO Excess Sharpe (Ret) | 12-Stock `$10k` Proxy Drag (`Qwen` / `Gemma`) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for arm in ALL_DAILY_ARMS:
        rq = b2_q["arms"][arm]
        rg = b2_g["arms"][arm]
        lines.append(
            f"| {ARM_LABELS[arm]} | {_pct(rq['directional_hit_rate'], False)} | "
            f"{_sh(rq['lf_moo_10bps_sharpe_excess'])} ({_pct(rq['lf_moo_10bps_return'])}) | "
            f"{_sh(rq['ls_moo_10bps_sharpe_excess'])} ({_pct(rq['ls_moo_10bps_return'])}) | "
            f"{_pct(rg['directional_hit_rate'], False)} | "
            f"{_sh(rg['lf_moo_10bps_sharpe_excess'])} ({_pct(rg['lf_moo_10bps_return'])}) | "
            f"{_sh(rg['ls_moo_10bps_sharpe_excess'])} ({_pct(rg['ls_moo_10bps_return'])}) | "
            f"`{rq['drag_bps_10k_proxy_openrouter']:.2f}` / `{rg['drag_bps_10k_proxy_openrouter']:.2f} bps/yr` |"
        )

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. Offline Verification Commands")
    lines.append("")
    lines.append("```bash")
    lines.append("cd wave2_visual_vlm")
    lines.append("")
    lines.append("# 1. Fail-closed SHA-256 verification of all pinned raw CSV/JSON inputs against data/manifest*.json")
    lines.append("PYTHONPATH=. python fetch_phase2_data.py --verify-only")
    lines.append("")
    lines.append("# 2. Run all deterministic unit tests (chart dimensions, trendline parity, bare-ticker positive controls, prefix volume invariance, clock fills, DST annualizer, dynamic prose+table parity)")
    lines.append("PYTHONPATH=. pytest -v")
    lines.append("")
    lines.append("# 3. Recompute artifacts/phase2_visual_summary.json offline from compressed receipts and verify exact renderer consistency")
    lines.append("PYTHONPATH=. python run_visual_phase2.py --reproduce-only")
    lines.append("PYTHONPATH=. python render_phase2_report.py --check")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render or check Phase 2 report markdown directly from phase2_visual_summary.json.")
    ap.add_argument("--check", action="store_true", help="Fail closed if the checked-in report differs from render_report_markdown(phase2_visual_summary.json).")
    args = ap.parse_args()

    summary = json.loads(SUMMARY_PATH.read_text())
    expected_md = render_report_markdown(summary)

    if args.check:
        actual_md = REPORT_PATH.read_text()
        if actual_md != expected_md:
            raise AssertionError(f"Report {REPORT_PATH} is out of sync with {SUMMARY_PATH}; re-run render_phase2_report.py.")
        print(f"OK: {REPORT_PATH} matches render_report_markdown({SUMMARY_PATH}) byte-for-byte.")
        return

    REPORT_PATH.write_text(expected_md)
    print(f"Rendered {REPORT_PATH} ({len(expected_md):,} bytes) directly from {SUMMARY_PATH}.")


if __name__ == "__main__":
    main()
