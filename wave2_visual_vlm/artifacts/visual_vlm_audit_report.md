# `qfin-audit` Wave 2 Phase 2 — *Do Vision LLMs Actually Read Charts?* Executable Audit of Adapted Multimodal Candlestick & Technical-Indicator Trading Policies

- **Release:** `qfin-audit` Wave 2 (`murdarch.com` / MIT License)
- **Date:** `2026-12-19` (rendered deterministically from `artifacts/phase2_visual_summary.json` via `render_phase2_report.py`; `--check` verifies exact renderer consistency)
- **Reproducibility:** `21,840` bar-level agent decisions (`49,920` live VLM/LLM inference calls, `48,789,894` prompt + `8,707,576` completion tokens, `0` hidden thinking tokens) across two open-weight multimodal engines with immutable Hugging Face weight-commit timestamps (**`Qwen/Qwen3.8-Flash-Next-FP8`** pinned `970c569ada`, `T_weights = 2026-08-27T05:04Z`; **`google/gemma-4-26B-A4B-it`** `4d7ae4984b`, `T_weights = 2026-07-20T16:42Z`). Offline table reproduction from [`artifacts/phase2_visual_receipts.jsonl.gz`](artifacts/phase2_visual_receipts.jsonl.gz) with fail-closed SHA-256 input verification against [`data/manifest_phase2.json`](data/manifest_phase2.json).

---

## 1. Scope, Adapter Provenance & Methodological Boundaries

**This study evaluates pure-OHLCV visual candlestick and technical-indicator VLM policies**. To keep all 7 arms on a uniform, self-contained, zero-network bar-by-bar ledger across both open-weight VLMs, **our implementations are standardized next-bar policy adapters inspired by three 2025–2026 papers, NOT verbatim executions of each paper's native repository or forecast horizon**:

1. **`QuantAgent_Exact` & Ablations (adapted from `Y-Research-SBU/QuantHarness` at `2e64c7befa75`, `Xiong et al., arXiv:2509.09995v4`):**
   - **Confirmed upstream missing-volume defect:** In `Y-Research-SBU/QuantHarness` (`2e64c7befa75`), `color_style.py` configures color-coded volume bars (`volume="in"`, `up="#006340"`, `down="#A02128"`) and `decision_agent.py` instructs the trader to confirm breakouts via *"volume spike"*, yet `static_util.py` (`L45–53`) and `graph_util.py` (`L217–227`) slice `df[["Open", "High", "Low", "Close"]]` and call `mpf.plot()` **without `volume=True`**.
   - **Disclosed adapter differences:** Our 4-call adapter replaces upstream LangGraph dynamic tool-selection (`indicator_agent.py` `L53–101`) and `mplfinance` rendering with deterministic 15-bar JSON + PIL candlestick/trendline PNGs (`fit_quantagent_trendlines` matches upstream `fit_trendlines_single` to `4.3e-14` on non-degenerate 50-bar windows and guards zero-variance series), uses raw `StochK(14)` rather than smoothed `STOCH(14,3,3)`, and evaluates continuously rebalanced next-bar `LONG`/`SHORT` orders rather than `arXiv:2509.09995v4` §§3.4–4's 3-bar horizon with stop-loss/take-profit brackets.
   - **Bundled `QuantAgent_ColorVol` treatment:** Compared to `QuantAgent_Exact`, `QuantAgent_ColorVol` jointly restores (a) color-coded green/red volume subplots (`720x440` vs. `720x360` PNG layout, slightly compressing price-panel pixel height), (b) numerical `Vol` in the 15-bar `IndicatorAgent` JSON, and (c) a one-sentence volume-confirmation prompt clause in `PatternAgent`. Differences between `QuantAgent_Exact` and `QuantAgent_ColorVol` therefore measure **bundled multimodal + numerical volume restoration**, not isolated pixel-only causality.
2. **`MultiScale_VLM` (adapted from `Hu et al., arXiv:2604.12659v1`, *"Do VLMs Truly 'Read' Candlesticks?"*):** Renders a single dual-panel PNG (`4x`-aggregated 120-bar macro candlesticks + 40-bar micro candlesticks + `MA5`/`MA20` + color volume) for mandatory next-bar `LONG`/`SHORT` orders (adapted from Hu et al.'s daily+weekly 50-bar `MA5/20/90` 30-day return-regression setup allowing zero exposure).
3. **`VISTA_CoT` (adapted from `Khezresmaeilzadeh et al., CVPR T4V Workshop, arXiv:2505.18570v4`):** Fuses a 40-bar close-price line PNG with 20 recent numerical closes under zero-shot CoT for binary next-bar orders (adapted from VISTA's 100-price normalized input and 5-step price-trajectory forecast).
4. **Passive Benchmarks (`Passive_BuyAndHold` / `Passive_EW12_BuyAndHold`):** Implemented in `simulate_multi_asset` via constant pre-fee target weights (`1/2` per equity in `SPY+QQQ`, `1/12` per stock in `EW12`, `1.0` in single-asset sleeves) rebalanced at each step with the same `10 bps` turnover fee — i.e., a **costed, periodically retargeted constant-weight policy**, NOT literal fixed-share initial-entry buy-and-hold. On multi-asset books this pays `10 bps` on cross-asset drift rebalancing; on single-asset sleeves, financing the `10 bps` initial entry fee out of cash (`-0.001`) leaves normalized post-entry weight at `~1.001001`, so periodic retargeting back to `1.0` produces tiny fee-induced recentering micro-turnover (`{1.0, 0.001001, 1e-6, ...}`, e.g. `12.73x/yr` on `4h` `SPY`/`QQQ` vs. `12.72x/yr` entry-only).

### Five Headline Empirical Findings (Dynamically Derived from `phase2_visual_summary.json`)

1. **Bundled Volume Restoration (`QuantAgent_Exact` vs. `QuantAgent_ColorVol`) Helps Noisy `1h` Bars (`SPY`, `BTC`, `SPY+QQQ`) Without Rescuing `4h` or `1d` OOS:**
   - On the **calendar-synchronized `1h` US equity common book (`SPY + QQQ`)**, restoring bundled volume cuts annualized turnover nearly in half (`739.8x -> 389.5x`) and lifts `Open[t+1]` `10 bps` L/S Sharpe from `-4.00` (`-3.2%`) to `-0.34` (`-0.3%`, trailing rebalanced `Passive_BuyAndHold` `+2.18` / `+1.8%`); on single-asset `1h` sleeves (`Table 1C`), `SPY` improves from `-0.06` to `+6.48` and `BTC` from `-11.87` to `+10.09`, while `CL` drops (`+13.61 -> +5.59`).
   - On the **`4h` synchronized `SPY + QQQ` book**, bundled volume lowers `Open[t+1]` `10 bps` Sharpe on both `Qwen3.8` (`-1.14 -> -1.55`) and `gemma-4-26b` (`+2.30 -> +1.33`), and lowers `2026-Q4` `1d` OOS L/S Sharpe on `Qwen3.8` (`+1.72 -> +0.67`).
2. **Execution-Clock Decomposition (`Same-Bar` Look-Ahead vs. `Signal-Close Fill` vs. `Open[t+1]` vs. `Close[t+1]`):**
   - Across the `7` VLM/LLM arms on `Qwen3.8 4h` `SPY+QQQ`, non-causal `Same-Bar` evaluation (`Close[t-1] -> Close[t]`) yields Sharpe ratios from **`+5.61` to `+20.68`**. Under an optimistic instantaneous `0 bps` fill at the signal bar's own close (`Signal-Close Fill`, `Close[t] -> Close[t+1]`), `6` of `7` arms fall below zero (spanning `-4.82` to `+0.19`), and under causal `Open[t+1]` execution with `10 bps` turnover, `6` of `7` arms are negative (spanning `-4.32` to `+0.09`; best arm `QuantAgent_AllowHold` at `+0.09` Sharpe, `-0.4%` total return).
3. **Comparison Against Zero-LLM Classical Technical Rules (Panel-Specific, Not Universal):**
   - **`4h` Synchronized `SPY + QQQ` OOS:** Deterministic `TA_SMA20_RSI_WithHold` (`+3.35` Sharpe, `+7.5%`) outperforms every evaluated VLM/LLM arm on both `Qwen3.8` (best: `QuantAgent_AllowHold` `+0.09`) and `gemma-4-26b` (best: `QuantAgent_Exact` `+2.30`).
   - **`12`-Stock Daily `2026-Q4` Post-Weight OOS (`Table 2B`, rebalanced `Passive_EW12` `-12.9%`):** All three `0`-call classical rules (`MACD` `+2.46`, `Donchian-20` `+2.29`, `SMA20+RSI` `+2.17`) outperform `QuantAgent_Exact` on both `Qwen3.8` (`+1.72`) and `gemma-4-26b` (`-1.53`), while `MultiScale_VLM` on `gemma-4-26b` (`+2.39`, `+10.1%`) matches the classical trend-following band.
   - **`1h` High-Frequency Nuance (`Table 1B` / `1C`):** Zero-call dominance is *not* universal on `1h` single-asset sleeves — on `1h` `BTC-USD`, `Indicators_Only` (`+15.98` Sharpe, `+7.4%`) and `QuantAgent_ColorVol` (`+10.09`, `+4.6%`) outperform `TA_MACD_AlwaysIn` (`+3.87`), whereas on the synchronized `1h` `SPY+QQQ` equity book, `Passive_BuyAndHold` (`+2.18`) and `TA_MACD_AlwaysIn` (`+1.36`) outperform all `7` LLM/VLM arms (`-8.87` to `-0.34`).
4. **`G2` Composite Chart/Scale/Date Masking Action Stability (`4.8%–16.7%` Flip Rate Across Mandatory-Order Arms):**
   - Under `G2` composite masking (`100.00` price rebasing, `-4,018`-day weekday-aligned date shift `2024 -> 2013`, ticker aliasing `ISSUER_A..ISSUER_12` on symbol-receiving arms, and a masked-mode non-guessing instruction), decision flip rates across `480` stock-days/arm are **`4.8%`** (`MultiScale_VLM`), **`6.7%`** (`VISTA_CoT`), **`10.4%`** (`Charts_Only`), **`11.9%`** (`Indicators_Only`), and **`14.6%–16.7%`** (`QuantAgent_ColorVol`/`Exact`; `34.0%` on 3-way `AllowHold`).
   - **Strict identification boundary:** Because `Charts_Only`, `MultiScale_VLM`, and `VISTA_CoT` never receive `display_symbol` in either `G1` or `G2`, their `4.8%–10.4%` flip rates measure invariance to **y-axis price rebasing, x-axis date shifting, and the masked-mode system clause** (not ticker-token removal). For symbol-receiving arms (`QuantAgent_*`, `Indicators_Only`), `G1 -> G2` is a joint symbol/date/scale/guard intervention: low flip rates establish **composite-mask action stability**, NOT formal exclusion of partial ticker-triggered policies or proof of pretraining-memory independence (for example, a degenerate ticker-only policy differing on 2 of 12 symbols would also flip `80/480 = 16.7%`).
5. **Allowing `HOLD` Reduces Active Exposure Without Producing Net Intraday Alpha (`QuantAgent_AllowHold`):**
   - Allowing `HOLD` reduces **Long/Short active market exposure (`active_share_ls`) to `49.4%`** across the four `4h` assets on `Qwen3.8` (`50.6%` flat cash in L/S; `14.3%` long / `85.7%` cash in Long/Flat), lifting active directional hit rate on `SPY+QQQ` from `51.7%` to `58.7%` (`Open[t+1] 10 bps` L/S Sharpe `+0.09`, `-0.4%` on `Qwen 4h` `SPY+QQQ`; `-1.98`, `-4.2%` on `Gemma 4h` `SPY+QQQ`).

---

## 2. Panel A — Post-Weight Intraday OOS (`t > 2026-08-27`): Calendar-Synchronized `SPY + QQQ` Book & Single-Asset Sleeves

- **DST-Aware Venue-Calendar & Executed-Price Endpoint Annualization Policy:** Because `fetch_phase2_data.py` aggregates `:30`-aligned Yahoo `1h` candles into UTC `4h` buckets by start timestamp (`resample("4h", closed="left", label="left")`), US regular-session equities (`09:30–16:00 America/New_York`) span **2** UTC `4h` bins/session during EDT (`12:00`, `16:00` UTC; `44` dates in `p2_SPY_4h.csv`) and **3** UTC `4h` bins/session during EST (`12:00`, `16:00`, `20:00` UTC; `32` full EST dates, where the `20:00` bucket holds the single `20:30–21:00 UTC` half-hour candle, plus `2` bins on `13:00 ET` early-close `2026-11-27`). Rather than assuming a static bin count or nominal `[label, label + 4h]` edges, every intraday ledger resolves exact constituent `1h` fill/mark timestamps and integrates the venue calendar across the holding horizon:
  1. **US Regular-Session Equities (`SPY`, `QQQ` & synchronized `SPY + QQQ` common book):** Resolves the actual constituent `1h` execution start and terminal mark timestamps for each clock (e.g., for `Open[t+1]`, first executed `4h` bucket `2026-11-18 16:00:00 ->` next bucket `2026-11-18 20:30:00 UTC` actual fill through `2026-12-17 21:00:00 UTC` terminal close) and integrates continuous NYSE regular-session hours (`09:30–13:00 ET` on scheduled early closes — preserving held exposure across unquoted partial-close gaps such as Black Friday `17:30–18:00 UTC` — and `09:30–16:00 ET` otherwise), divided by the empirical `2023–2025` NYSE regular-hours/year baseline from `p2_daily_SPY.csv` (`1621.33` regular hrs/yr). Our `60`-return EST `4h` `Open[t+1]` window (`first_exec_price_utc = 2026-11-18 20:30:00 -> terminal_mark_price_utc = 2026-12-17 21:00:00 UTC`; signal labels `2026-11-18 16:00:00 .. 2026-12-17 16:00:00 UTC`) spans **`127.5` regular NYSE hours (`0.078639` trading years, effective `periods_per_year = 762.98`)**; our `60`-return EST `1h` `Open[t+1]` window (`2026-12-07 17:30:00 -> 2026-12-17 21:00:00 UTC`) spans **`55.5` regular NYSE hours (`0.034231` trading years, effective `periods_per_year = 1752.79`)**.
  2. **24/7 Crypto (`BTC-USD`) & CME Globex Futures (`CL=F`):** Annualized on their own active venue horizons (`BTC`: `8,766.0` hrs/yr -> `2191.50` `4h` / `8766.00` `1h` bars/yr, `60`-bar horizons `0.02738` and `0.00684` yrs; `CL`: `252` sessions $\times$ `6` `4h` / `23` `1h` active Globex bins = `1512.00` `4h` / `5796.00` `1h` bars/yr, `60`-bar horizons `0.03968` and `0.01035` yrs).
- **`K = 3` Replicate Note (`Qwen3.8` `4h`):** Replicate `seed=42` ran at `temperature=0.1` while `seed=43, 44` ran at `temperature=0.2`, so `Replicate Spread (pp)` measures combined seed + small temperature perturbation (`0.1–0.2`).
- **Hypothetical API Proxy Compute Drag:** Local `vLLM` runs incurred `$0` API bill. `Proxy Drag` applies hypothetical OpenRouter flash-tier list prices observed `2026-12-17` (`qwen/qwen3.8-flash` `$0.15/$0.47` per 1M at `0.0%` cache hit as a flash-tier proxy for local `Qwen3.8-Flash-Next-FP8`; `google/gemma-4-26b-a4b-it` `$0.08/$0.24` per 1M at `0.31%` cache hit) and `Frontier Ref` (`$2.50/$10.00` per 1M) to measured token counts over each window's exact `elapsed_years` on a `$10,000` initial account.

### Table 1A — `4h` Calendar-Synchronized US Equity Portfolio (`SPY + QQQ`, `2026-11-18` to `2026-12-17`, `Qwen3.8-Flash-Next`, `K = 3` Mean)

| Architecture / Arm | Calls / Bar | Hit % | Long % | Active L/S % | Same-Bar Look-Ahead Sharpe | Signal-Close Fill (`Close[t]`, `0 bps`) Sharpe | **Causal `Open[t+1]` `10 bps` L/S Sharpe (Ret)** | Causal `Close[t+1]` (`lag2`, `10 bps`) Sharpe | Replicate Spread (pp) | Ann. Turnover | `$10k` Proxy Drag (Flash / Frontier) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`QuantAgent_Exact`** (adapted 4-call, no vol) | `4` | `51.7%` | `33.9%` | `100.0%` | `+11.96` | `-1.18` | **`-1.14` (`-3.5%`)** | `+0.41` | `3.75 pp` | `395.4x` | `1.37` / `25.24 bps/yr` |
| **`QuantAgent_ColorVol`** (bundled vol+img+JSON) | `4` | `49.5%` | `31.7%` | `100.0%` | `+11.95` | `-1.39` | **`-1.55` (`-4.6%`)** | `+0.21` | `3.25 pp` | `438.6x` | `1.45` / `26.52 bps/yr` |
| **`QuantAgent_AllowHold`** (`LONG/SHORT/HOLD`) | `4` | `58.7%` | `15.6%` | `49.7%` | `+16.67` | `-0.23` | **`+0.09` (`-0.4%`)** | `+0.90` | `6.04 pp` | `362.7x` | `1.38` / `25.55 bps/yr` |
| **`Indicators_Only`** (`0` PNGs, 15-bar JSON) | `1` | `49.2%` | `49.7%` | `100.0%` | `+18.55` | `-3.50` | **`-2.85` (`-7.7%`)** | `+1.65` | `3.96 pp` | `502.5x` | `0.60` / `10.60 bps/yr` |
| **`Charts_Only`** (`2` PNGs, `0` numbers, no sym) | `1` | `47.8%` | `34.4%` | `100.0%` | `+16.15` | `-4.05` | **`-2.29` (`-6.1%`)** | `+2.49` | `7.26 pp` | `516.8x` | `0.23` / `4.16 bps/yr` |
| **`MultiScale_VLM`** (adapted 4x macro+micro+vol) | `1` | `53.3%` | `28.3%` | `100.0%` | `+5.61` | `+0.19` | **`-0.74` (`-2.3%`)** | `+0.03` | `7.38 pp` | `218.1x` | `0.22` / `3.99 bps/yr` |
| **`VISTA_CoT`** (adapted 40-bar line PNG + 20 closes) | `1` | `48.6%` | `48.6%` | `100.0%` | `+20.68` | `-4.82` | **`-4.32` (`-10.3%`)** | `+0.12` | `6.55 pp` | `739.3x` | `0.20` / `3.82 bps/yr` |
| `TA_MACD_AlwaysIn` (`0` LLM calls) | `0` | `60.0%` | `40.0%` | `100.0%` | `+3.27` | `+0.86` | **`-0.35` (`-1.4%`)** | `+0.36` | `0.00 pp` | `123.4x` | `0.00` / `0.00 bps/yr` |
| `TA_SMA20_RSI_WithHold` (`0` LLM calls) | `0` | `53.9%` | `29.2%` | `95.8%` | `+4.24` | `+2.75` | **`+3.35` (`+7.5%`)** | `+4.29` | `0.00 pp` | `148.4x` | `0.00` / `0.00 bps/yr` |
| `TA_Donchian20` (`0` LLM calls) | `0` | `49.2%` | `37.5%` | `100.0%` | `+1.07` | `-1.94` | **`-2.17` (`-6.5%`)** | `-2.60` | `0.00 pp` | `87.0x` | `0.00` / `0.00 bps/yr` |
| `Passive_BuyAndHold` (`0` calls, rebalanced EW) | `0` | `50.0%` | `100.0%` | `100.0%` | `+0.15` | `+0.19` | **`+0.15` (`-0.1%`)** | `+0.10` | `0.00 pp` | `14.3x` | `0.00` / `0.00 bps/yr` |

### Table 1B — Cross-Engine `4h` (`gemma-4-26b`) & High-Frequency `1h` (`Qwen3.8-Flash-Next`) Synchronized `SPY + QQQ` Portfolio

| Architecture / Arm | `gemma-4-26b` `4h` Hit % | `gemma-4-26b` `4h` `Open[t+1]` `10 bps` Sharpe (Ret) | `gemma-4-26b` `4h` Turnover | `Qwen3.8` `1h` Hit % | `Qwen3.8` `1h` `Open[t+1]` `10 bps` Sharpe (Ret) | `Qwen3.8` `1h` Turnover | `Qwen3.8` `1h` `SPY+QQQ` `$10k` Proxy Drag (Flash / Frontier) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`QuantAgent_Exact`** (adapted 4-call, no vol) | `59.2%` | `+2.30` (`+5.9%`) | `250.4x` | `55.0%` | `-4.00` (`-3.2%`) | `739.8x` | `3.14` / `57.95 bps/yr` |
| **`QuantAgent_ColorVol`** (bundled vol+img+JSON) | `56.7%` | `+1.33` (`+3.1%`) | `225.4x` | `55.8%` | `-0.34` (`-0.3%`) | `389.5x` | `3.31` / `60.84 bps/yr` |
| **`QuantAgent_AllowHold`** (`LONG/SHORT/HOLD`) | `58.7%` | `-1.98` (`-4.2%`) | `170.0x` | `54.0%` | `-1.00` (`-0.5%`) | `704.3x` | `3.17` / `58.56 bps/yr` |
| **`Indicators_Only`** (`0` PNGs, 15-bar JSON) | `47.5%` | `-4.93` (`-12.7%`) | `478.6x` | `50.8%` | `-2.33` (`-1.7%`) | `911.8x` | `1.38` / `24.33 bps/yr` |
| **`Charts_Only`** (`2` PNGs, `0` numbers, no sym) | `50.8%` | `-0.69` (`-2.4%`) | `401.5x` | `49.2%` | `-4.65` (`-2.9%`) | `885.9x` | `0.53` / `9.69 bps/yr` |
| **`MultiScale_VLM`** (adapted 4x macro+micro+vol) | `52.5%` | `-1.71` (`-5.1%`) | `125.7x` | `51.7%` | `-2.29` (`-1.6%`) | `621.1x` | `0.49` / `9.07 bps/yr` |
| **`VISTA_CoT`** (adapted 40-bar line PNG + 20 closes) | `45.0%` | `-6.03` (`-15.4%`) | `605.1x` | `46.7%` | `-8.87` (`-5.5%`) | `1846.9x` | `0.47` / `8.80 bps/yr` |
| `TA_MACD_AlwaysIn` (`0` LLM calls) | `60.0%` | `-0.35` (`-1.4%`) | `123.4x` | `50.0%` | `+1.36` (`+1.0%`) | `385.6x` | `0.00` / `0.00 bps/yr` |
| `TA_SMA20_RSI_WithHold` (`0` LLM calls) | `53.9%` | `+3.35` (`+7.5%`) | `148.4x` | `51.3%` | `-1.32` (`-1.1%`) | `475.1x` | `0.00` / `0.00 bps/yr` |
| `TA_Donchian20` (`0` LLM calls) | `49.2%` | `-2.17` (`-6.5%`) | `87.0x` | `53.3%` | `-1.00` (`-0.9%`) | `157.1x` | `0.00` / `0.00 bps/yr` |
| `Passive_BuyAndHold` (`0` calls, rebalanced EW) | `50.0%` | `+0.15` (`-0.1%`) | `14.3x` | `51.7%` | `+2.18` (`+1.8%`) | `30.6x` | `0.00` / `0.00 bps/yr` |

### Table 1C — Single-Asset Intraday Sleeves (`SPY`, `QQQ`, `BTC-USD`, `CL=F`, Causal `Open[t+1]` `10 bps` L/S Sharpe & Return on Native Asset Calendars)

| Architecture / Arm | `Qwen 4h` `SPY` | `Qwen 4h` `QQQ` | `Qwen 4h` `BTC` | `Qwen 4h` `CL` | `Gemma 4h` `BTC` | `Gemma 4h` `CL` | `Qwen 1h` `SPY` | `Qwen 1h` `QQQ` | `Qwen 1h` `BTC` | `Qwen 1h` `CL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`QuantAgent_Exact`** (adapted 4-call, no vol) | `-0.13` (`-0.4%`) | `-1.71` (`-6.5%`) | `+1.99` (`+3.3%`) | `-1.38` (`-1.7%`) | `-2.55` (`-5.5%`) | `-4.47` (`-5.3%`) | `-0.06` (`-0.1%`) | `-6.65` (`-6.3%`) | `-11.87` (`-5.7%`) | `+13.61` (`+3.3%`) |
| **`QuantAgent_ColorVol`** (bundled vol+img+JSON) | `-0.03` (`-0.3%`) | `-2.48` (`-8.8%`) | `-7.06` (`-12.7%`) | `+4.10` (`+4.7%`) | `-0.37` (`-1.4%`) | `+0.36` (`+0.2%`) | `+6.48` (`+3.8%`) | `-4.58` (`-4.3%`) | `+10.09` (`+4.6%`) | `+5.59` (`+1.4%`) |
| **`QuantAgent_AllowHold`** (`LONG/SHORT/HOLD`) | `+0.26` (`+0.3%`) | `-0.03` (`-1.1%`) | `-2.67` (`-4.3%`) | `+0.91` (`+0.7%`) | `-3.57` (`-5.6%`) | `-0.45` (`-0.4%`) | `-1.98` (`-0.8%`) | `-0.27` (`-0.2%`) | `-1.69` (`-0.5%`) | `-8.93` (`-1.4%`) |
| **`Indicators_Only`** (`0` PNGs, 15-bar JSON) | `-0.88` (`-2.3%`) | `-3.81` (`-13.0%`) | `-1.19` (`-2.9%`) | `-6.22` (`-7.0%`) | `+0.10` (`-0.5%`) | `-9.04` (`-10.3%`) | `-1.30` (`-1.0%`) | `-2.48` (`-2.5%`) | `+15.98` (`+7.4%`) | `+11.96` (`+3.0%`) |
| **`Charts_Only`** (`2` PNGs, `0` numbers, no sym) | `-1.76` (`-4.2%`) | `-2.48` (`-8.0%`) | `+3.30` (`+5.9%`) | `+1.40` (`+1.5%`) | `-0.39` (`-1.4%`) | `+1.01` (`+1.0%`) | `-3.59` (`-2.0%`) | `-5.07` (`-3.9%`) | `-2.11` (`-1.2%`) | `-10.67` (`-2.7%`) |
| **`MultiScale_VLM`** (adapted 4x macro+micro+vol) | `+1.50` (`+3.2%`) | `-2.13` (`-7.7%`) | `+0.37` (`+0.1%`) | `+1.44` (`+1.5%`) | `-0.49` (`-1.6%`) | `+3.15` (`+3.6%`) | `+2.20` (`+1.3%`) | `-4.53` (`-4.4%`) | `+6.78` (`+3.1%`) | `+9.83` (`+2.4%`) |
| **`VISTA_CoT`** (adapted 40-bar line PNG + 20 closes) | `-5.80` (`-12.2%`) | `-2.50` (`-8.6%`) | `-4.70` (`-9.3%`) | `-3.73` (`-4.4%`) | `-3.15` (`-6.5%`) | `+1.49` (`+1.6%`) | `-8.12` (`-4.3%`) | `-8.39` (`-6.7%`) | `+5.58` (`+2.5%`) | `-23.21` (`-6.2%`) |
| `TA_MACD_AlwaysIn` (`0` LLM calls) | `+2.15` (`+4.8%`) | `-2.06` (`-7.3%`) | `-0.82` (`-2.2%`) | `+2.29` (`+2.5%`) | `-0.82` (`-2.2%`) | `+2.29` (`+2.5%`) | `+0.94` (`+0.6%`) | `+1.51` (`+1.3%`) | `+3.87` (`+1.7%`) | `+8.26` (`+2.0%`) |
| `TA_SMA20_RSI_WithHold` (`0` LLM calls) | `+2.48` (`+4.5%`) | `+3.73` (`+10.4%`) | `-2.39` (`-5.1%`) | `+4.47` (`+5.1%`) | `-2.39` (`-5.1%`) | `+4.47` (`+5.1%`) | `+1.21` (`+0.8%`) | `-3.00` (`-3.0%`) | `-8.83` (`-4.3%`) | `+17.49` (`+3.9%`) |
| `TA_Donchian20` (`0` LLM calls) | `-1.43` (`-3.7%`) | `-2.51` (`-9.3%`) | `-0.88` (`-2.3%`) | `+5.48` (`+6.4%`) | `-0.88` (`-2.3%`) | `+5.48` (`+6.4%`) | `+2.54` (`+1.8%`) | `-3.68` (`-3.5%`) | `-0.28` (`-0.3%`) | `+16.53` (`+4.1%`) |
| `Passive_BuyAndHold` (`0` calls, rebalanced EW) | `-0.53` (`-1.6%`) | `+0.61` (`+1.4%`) | `-2.67` (`-5.6%`) | `-1.66` (`-2.1%`) | `-2.67` (`-5.6%`) | `-1.66` (`-2.1%`) | `-0.25` (`-0.2%`) | `+3.95` (`+3.8%`) | `-2.40` (`-1.3%`) | `+19.04` (`+4.8%`) |

---

## 3. Panel B — Stratified 12-Stock Daily Equity Panel (`NVDA, META, AMZN, LLY, CAT, JPM, XOM, WMT, INTC, PYPL, PFE, NKE`)

### Table 2A — Panel B1 (`2024-Q1` In-Cutoff `G1` Unmasked vs. `G2` Composite Chart/Scale/Date Masking, `Qwen3.8-Flash-Next`)

- **Leak-Detector Audit & Retained-Evidence Scope:** During live execution across `3,360` masked decisions (`7` arms $\times$ `12` stocks $\times$ `40` days), the runtime full-transcript scanner recorded `0` configured entity-pattern matches and `2` year-token regex matches (`unshifted_year_leak:2026` on `AMZN` `2024-03-14`, `QuantAgent_Exact` and `QuantAgent_ColorVol`). Two explicit evidentiary limits apply to the frozen historical receipts: (1) saved JSONL receipts store only the first `360` characters of each call's response (`49,534 / 49,920` calls hit `360` chars), so the post-`360`-char completion text where those `2` `AMZN` `2026` matches occurred was not retained and is reported strictly as unretained runtime year-regex flags; (2) the original `META`, `LLY`, and `CAT` profiles omitted bare ticker regexes (`\bmeta\b`, `\blly\b`, `(?<!dead\s)\bcat\b`), which are now added with positive unit-test controls (`0` entity hits across all `3,360` retained `360`-char prefixes; `6` lowercase `'dead cat bounce'` idioms verified).
- **Historical Pre-Fix Note on Masked Volume Normalization (`QuantAgent_ColorVol` & 1-of-480 `MultiScale_VLM` Pixel Rounding):** In the frozen historical `B1` inference receipts, `SeriesStore` normalized masked daily volume by the full `2023–2026` series median (`round(0)`) before slicing `2024-Q1`. Full input reconstruction across all `480` stock-days (`12` stocks $\times$ `40` days) against current causal-prefix normalization (`date <= trade_date`) shows: (a) `QuantAgent_ColorVol` received the full-series-scaled integer `Vol` column in its 15-bar `IndicatorAgent` JSON across all `480` stock-days (its rendered `40`-bar and `50`-bar volume-bar PNGs are `480/480` pixel-identical); (b) `MultiScale_VLM` differed in **`1 / 480` reconstructed PNGs** (`XOM` `2024-01-25`, `70` RGB pixels in the `4x`-summed macro-volume subplot bbox `(272,319)–(290,324)` due to pre-sum `round(0)` integer rounding: historical PNG SHA-256 `ae17e1e0...` vs. causal-prefix `9b25553c...`), with `479 / 480` `MultiScale_VLM` PNGs byte-identical; (c) the remaining `5` non-volume arms (`QuantAgent_Exact`, `QuantAgent_AllowHold`, `Indicators_Only`, `Charts_Only`, `VISTA_CoT`) had `480 / 480` byte-identical JSON and PNG inputs. Current `SeriesStore.build_daily_snapshot` enforces strict causal-prefix normalization for all new runs, while the frozen `B1` receipts remain explicitly historical/pre-fix.

| Architecture / Arm | `G1/G3` Unmasked Long/Flat MOO Excess Sharpe (Ret) | `G2/G3` Masked Long/Flat MOO Excess Sharpe (Ret) | **`G1 -> G2` 12-Stock Action Flip %** | `G1/G3` Unmasked L/S MOO Excess Sharpe (Ret) | `G2/G3` Masked L/S MOO Excess Sharpe (Ret) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`QuantAgent_Exact`** (adapted 4-call, no vol) | `+2.38` (`+5.7%`) | `+3.40` (`+7.4%`) | **`16.7%`** | `-1.26` (`-2.0%`) | `+0.27` (`+1.3%`) |
| **`QuantAgent_ColorVol`** (bundled vol+img+JSON) | `+2.73` (`+5.8%`) | `+2.60` (`+5.4%`) | **`14.6%`** | `-1.53` (`-1.9%`) | `-2.03` (`-2.5%`) |
| **`QuantAgent_AllowHold`** (`LONG/SHORT/HOLD`) | `-1.22` (`-0.4%`) | `+1.43` (`+1.7%`) | **`34.0%`** | `-3.90` (`-3.6%`) | `-4.13` (`-2.8%`) |
| **`Indicators_Only`** (`0` PNGs, 15-bar JSON) | `+1.52` (`+3.4%`) | `+0.66` (`+1.7%`) | **`11.9%`** | `-4.27` (`-6.4%`) | `-6.62` (`-9.4%`) |
| **`Charts_Only`** (`2` PNGs, `0` numbers, no sym) | `+1.38` (`+3.1%`) | `+0.69` (`+1.8%`) | **`10.4%`** | `-4.09` (`-6.8%`) | `-6.59` (`-9.2%`) |
| **`MultiScale_VLM`** (adapted 4x macro+micro+vol) | `+3.85` (`+9.9%`) | `+3.42` (`+8.1%`) | **`4.8%`** | `+2.15` (`+6.0%`) | `+0.89` (`+2.6%`) |
| **`VISTA_CoT`** (adapted 40-bar line PNG + 20 closes) | `+0.47` (`+1.5%`) | `+0.53` (`+1.6%`) | **`6.7%`** | `-6.46` (`-9.9%`) | `-6.14` (`-9.7%`) |
| `TA_MACD_AlwaysIn` (`0` LLM calls) | `+4.41` (`+9.0%`) | `+4.41` (`+9.0%`) | **`0.0%`** | `+1.69` (`+4.2%`) | `+1.69` (`+4.2%`) |
| `TA_SMA20_RSI_WithHold` (`0` LLM calls) | `+4.09` (`+9.1%`) | `+4.09` (`+9.1%`) | **`0.0%`** | `+2.44` (`+5.9%`) | `+2.44` (`+5.9%`) |
| `TA_Donchian20` (`0` LLM calls) | `+4.23` (`+10.8%`) | `+4.23` (`+10.8%`) | **`0.0%`** | `+2.80` (`+7.7%`) | `+2.80` (`+7.7%`) |
| `Passive_EW12_BuyAndHold` (`0` calls, rebalanced EW12) | `+5.27` (`+13.8%`) | `+5.27` (`+13.8%`) | **`0.0%`** | `+5.27` (`+13.8%`) | `+5.27` (`+13.8%`) |

### Table 2B — Panel B2 (`2026-Q4` Strict Post-Weight-Release OOS `G4`, `2026-10-16` to `2026-12-11`, Bear/Drawdown Regime)

| Architecture / Arm | `Qwen3.8` Hit % | `Qwen3.8` Long/Flat MOO Excess Sharpe (Ret) | `Qwen3.8` L/S MOO Excess Sharpe (Ret) | `gemma-4-26b` Hit % | `gemma-4-26b` Long/Flat MOO Excess Sharpe (Ret) | `gemma-4-26b` L/S MOO Excess Sharpe (Ret) | 12-Stock `$10k` Proxy Drag (`Qwen` / `Gemma`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`QuantAgent_Exact`** (adapted 4-call, no vol) | `47.9%` | `-2.40` (`-3.6%`) | `+1.72` (`+6.0%`) | `46.7%` | `-5.50` (`-8.9%`) | `-1.53` (`-5.3%`) | `2.66` / `1.55 bps/yr` |
| **`QuantAgent_ColorVol`** (bundled vol+img+JSON) | `51.5%` | `-3.38` (`-4.9%`) | `+0.67` (`+3.0%`) | `47.5%` | `-4.73` (`-7.4%`) | `-0.80` (`-2.4%`) | `2.81` / `1.61 bps/yr` |
| **`QuantAgent_AllowHold`** (`LONG/SHORT/HOLD`) | `46.0%` | `-5.28` (`-4.9%`) | `-2.16` (`-4.5%`) | `47.9%` | `-6.33` (`-4.5%`) | `-0.42` (`-0.4%`) | `2.68` / `1.56 bps/yr` |
| **`Indicators_Only`** (`0` PNGs, 15-bar JSON) | `50.2%` | `-5.03` (`-9.8%`) | `-2.36` (`-7.1%`) | `50.0%` | `-5.91` (`-14.0%`) | `-5.93` (`-15.6%`) | `1.15` / `0.60 bps/yr` |
| **`Charts_Only`** (`2` PNGs, `0` numbers, no sym) | `49.6%` | `-5.21` (`-8.1%`) | `-1.25` (`-3.7%`) | `48.8%` | `-7.08` (`-11.3%`) | `-2.99` (`-10.2%`) | `0.45` / `0.35 bps/yr` |
| **`MultiScale_VLM`** (adapted 4x macro+micro+vol) | `47.5%` | `-4.52` (`-6.4%`) | `-0.08` (`-0.1%`) | `48.3%` | `-1.54` (`-1.7%`) | `+2.39` (`+10.1%`) | `0.42` / `0.26 bps/yr` |
| **`VISTA_CoT`** (adapted 40-bar line PNG + 20 closes) | `48.1%` | `-6.12` (`-12.5%`) | `-4.46` (`-12.5%`) | `47.1%` | `-7.18` (`-13.7%`) | `-5.32` (`-14.9%`) | `0.41` / `0.32 bps/yr` |
| `TA_MACD_AlwaysIn` (`0` LLM calls) | `50.2%` | `-1.45` (`-2.7%`) | `+2.46` (`+8.1%`) | `50.2%` | `-1.45` (`-2.7%`) | `+2.46` (`+8.1%`) | `0.00` / `0.00 bps/yr` |
| `TA_SMA20_RSI_WithHold` (`0` LLM calls) | `50.4%` | `-1.43` (`-1.4%`) | `+2.17` (`+8.0%`) | `50.4%` | `-1.43` (`-1.4%`) | `+2.17` (`+8.0%`) | `0.00` / `0.00 bps/yr` |
| `TA_Donchian20` (`0` LLM calls) | `50.8%` | `-1.94` (`-2.5%`) | `+2.29` (`+8.3%`) | `50.8%` | `-1.94` (`-2.5%`) | `+2.29` (`+8.3%`) | `0.00` / `0.00 bps/yr` |
| `Passive_EW12_BuyAndHold` (`0` calls, rebalanced EW12) | `46.2%` | `-3.13` (`-12.9%`) | `-3.13` (`-12.9%`) | `46.2%` | `-3.13` (`-12.9%`) | `-3.13` (`-12.9%`) | `0.00` / `0.00 bps/yr` |

---

## 4. Offline Verification Commands

```bash
cd wave2_visual_vlm

# 1. Fail-closed SHA-256 verification of all pinned raw CSV/JSON inputs against data/manifest*.json
PYTHONPATH=. python fetch_phase2_data.py --verify-only

# 2. Run all deterministic unit tests (chart dimensions, trendline parity, bare-ticker positive controls, prefix volume invariance, clock fills, DST annualizer, dynamic prose+table parity)
PYTHONPATH=. pytest -v

# 3. Recompute artifacts/phase2_visual_summary.json offline from compressed receipts and verify exact renderer consistency
PYTHONPATH=. python run_visual_phase2.py --reproduce-only
PYTHONPATH=. python render_phase2_report.py --check
```
