# Do Vision LLMs Actually Read Charts? (`qfin-audit` Wave 2: Visual Candlestick & Indicator VLM Audit)

Clean-room MIT reproduction package for **Wave 2** of [`qfin-audit`](../README.md), auditing adapted visual candlestick and technical-indicator Vision-Language Model (VLM) trading policies across **21,840 bar-level decisions** (**49,920 multimodal VLM/LLM calls**, **57.5M tokens**, `0` hidden thinking tokens) on two open-weight engines with immutable Hugging Face weight-commit timestamps:

- **`Qwen/Qwen3.8-Flash-Next-FP8`** (snapshot `970c569ada`, `T_weights = 2026-08-27T05:04Z`)
- **`google/gemma-4-26B-A4B-it`** (snapshot `4d7ae4984b`, `T_weights = 2026-07-20T16:42Z`)

- **Working paper (`alphaXiv` AI Track):** [`alphaxiv.org/abs/2612.qfin-audit-visual-candlestick-vlm-trading-agents`](https://www.alphaxiv.org/abs/2612.qfin-audit-visual-candlestick-vlm-trading-agents)
- **Research report (Signal Cabinet):** [`murdarch.com/reports/qfin-audit-visual-vlm/`](https://murdarch.com/reports/qfin-audit-visual-vlm/)

## Evaluated Arms & Scope

All 7 evaluated VLM/LLM arms are standardized next-bar policy adapters inspired by three 2025–2026 multimodal chart-trading papers (`QuantAgent` / `QuantHarness`, Xiong et al. `arXiv:2509.09995v4` at commit `2e64c7befa75`; `MultiScale_VLM`, Hu et al. `arXiv:2604.12659v1`; `VISTA_CoT`, Khezresmaeilzadeh et al. `arXiv:2505.18570v4`), benchmarked against 3 zero-LLM classical technical rules (`MACD`, `SMA20+RSI`, `Donchian-20`) and costed constant-weight `Passive_BuyAndHold` portfolios across:

1. **Panel A (`4h` & `1h` Strict Post-Weight Intraday OOS, `t > 2026-08-27`):** Calendar-synchronized US regular-session equity book (`SPY + QQQ`) plus native-calendar single-asset sleeves (`SPY`, `QQQ`, `BTC-USD`, `CL=F`), evaluated across `Same-Bar` look-ahead, `Signal-Close Fill` (`Close[t]`, `0 bps`), causal `Open[t+1]` (`10 bps`), and causal `Close[t+1]` (`lag2`, `10 bps`) with DST-aware constituent-`1h` venue-hours integration.
2. **Panel B1 (`2024-Q1` 12-Stock Daily Equity `G1` Unmasked vs. `G2` Composite Chart/Scale/Date Masking):** `100.00` price rebasing, `-4,018`-day weekday-preserving date shift (`2024 -> 2013`), and ticker aliasing (`ISSUER_A..ISSUER_12`) across `NVDA, META, AMZN, LLY, CAT, JPM, XOM, WMT, INTC, PYPL, PFE, NKE` (`480` stock-days/arm).
3. **Panel B2 (`2026-Q4` Strict Post-Weight-Release 12-Stock Daily OOS `G4`, `2026-10-16` to `2026-12-11`):** Evaluated on both `Qwen3.8-Flash-Next` and `gemma-4-26b` during a `-12.9%` equal-weight drawdown regime.

Full 5-table empirical exposition and adapter boundary disclosures live in [`artifacts/visual_vlm_audit_report.md`](artifacts/visual_vlm_audit_report.md), rendered programmatically from [`artifacts/phase2_visual_summary.json`](artifacts/phase2_visual_summary.json) via `render_phase2_report.py --check`.

## Quick Verification (`<2s` Offline, Zero Raw Bars Redistributed)

Zero raw market CSVs are redistributed (`data/raw/` is gitignored; `data/manifest_phase2.json` pins SHA-256 digests for all 23 public OHLCV series, and `artifacts/phase2_visual_receipts.jsonl.gz` archives all 21,840 bar-level VLM decision receipts).

```bash
cd wave2_visual_vlm

# 1. Verify all 21,840 decision receipts (49,920 VLM calls), JSON tables, and byte-for-byte report parity (<2s, no network)
PYTHONPATH=. python3 reproduce_visual_tables.py
PYTHONPATH=. python3 render_phase2_report.py --check

# 2. Run offline synthetic unit tests (or full empirical + DST + chart-rendering suite after step 3)
PYTHONPATH=. pytest -v

# 3. Fetch public Yahoo Finance OHLCV series into data/raw/ and verify SHA-256 pins against data/manifest_phase2.json
PYTHONPATH=. python3 fetch_phase2_data.py

# 4. Recompute artifacts/phase2_visual_summary.json from compressed receipts + local data/raw/ (<2s)
PYTHONPATH=. python3 run_visual_phase2.py --reproduce-only
```
