# Executable Finance Literature Audit (`qfin-audit`)

Clean-room rerun and stress-testing harness for quantitative and multimodal LLM/VLM trading strategy papers on `arXiv` (`q-fin.PM`, `q-fin.TR`, `q-fin.MF`, `cs.CE`), released under the MIT License by [Murdarch](https://murdarch.com).

## Released Waves

- **Wave 1 — 15-Paper Quantitative Trading & Backward-Panama Futures Audit (root directory):**
  - **Research report (Signal Cabinet):** [`murdarch.com/reports/qfin-audit/`](https://murdarch.com/reports/qfin-audit/)
  - **Working paper (`alphaXiv` AI Track):** [`alphaxiv.org/abs/2612.qfin-audit-executable-finance-literature-auditing`](https://www.alphaxiv.org/abs/2612.qfin-audit-executable-finance-literature-auditing)
  - **5-part SQL companion series (`stockql.ai`):** [*Building Your Backtest Bozo Filter*](https://stockql.ai/blog/building-your-backtest-bozo-filter.html) · [Lane A (ETF Regime Allocation)](https://stockql.ai/blog/qfin-audit-lane-a-etf-regime-allocation.html) · [Lane B (Factor & Sector Rotation)](https://stockql.ai/blog/qfin-audit-lane-b-factor-and-sector-rotation.html) · [Lane C (US Equity Cross-Section)](https://stockql.ai/blog/qfin-audit-lane-c-us-equity-cross-section.html) · [Lane D (Futures Roll Traps)](https://stockql.ai/blog/qfin-audit-lane-d-futures-roll-traps.html)
- **Wave 2 — Visual Candlestick & Technical-Indicator VLM Audit ([`wave2_visual_vlm/`](wave2_visual_vlm/)):**
  - **49,920 multimodal VLM/LLM calls (`21,840` bar decisions, `57.5M` tokens)** across `Qwen/Qwen3.8-Flash-Next-FP8` and `google/gemma-4-26B-A4B-it` strictly post-weight-release (`t > 2026-08-27`), testing `QuantAgent` (`arXiv:2509.09995v4` + dropped-volume restoration), `MultiScale_VLM` (`arXiv:2604.12659v1`), `VISTA` (`arXiv:2505.18570v4`), composite `100.00`-rebased chart masking, execution-clock cliffs, and zero-LLM technical baselines.
  - **Full five-table report & `<2s` offline receipt verifier:** [`wave2_visual_vlm/README.md`](wave2_visual_vlm/README.md) · [`wave2_visual_vlm/artifacts/visual_vlm_audit_report.md`](wave2_visual_vlm/artifacts/visual_vlm_audit_report.md)
  - **Working paper (`alphaXiv` AI Track):** [`alphaxiv.org/abs/2612.qfin-audit-visual-candlestick-vlm-trading-agents`](https://www.alphaxiv.org/abs/2612.qfin-audit-visual-candlestick-vlm-trading-agents)
  - **Research report (Signal Cabinet):** [`murdarch.com/reports/qfin-audit-visual-vlm/`](https://murdarch.com/reports/qfin-audit-visual-vlm/)

## What Wave 1 (Root Directory) Does

Most automated evaluations of quantitative finance papers either check corporate-finance regression tables or grade LLM paper text without running a backtest. `qfin-audit` **executes 15 recent `arXiv` trading strategies** (`#1–#15`) on SHA-256-pinned market, Treasury/FRED, Ken French, and SEC EDGAR series — plus a clean-room 27-root backward-Panama and individual-contract rollover state machine (`qfin_audit/dtn_futures_rolls.py`) constructed across `6,990` commercial futures contract histories (`4.27M` daily bars) — and decomposes every strategy across four sequential gates:

- **G1 — As Published (`[Exact-Panel]`, `[Cond-Exact]`, vs. `[Proxy]` explicitly badged):** Clean-room implementation under the authors' stated date window, transaction-cost rate, cash-rate convention, and universe. Only runs reproducing pinned author input/output files carry `[Exact-Panel]` (`#5`) or `[Cond-Exact]` (`#14`); whenever proprietary feeds, private code snapshots, or unarchived notebooks are unavailable, runs carry `[Proxy]` and evaluate our disclosed clean-room implementation without claiming defects in unavailable author code.
- **G2 — Execution-Clock Lag (`Next-Day MOO` & `Next-Day MOC`):** Self-financing multi-asset cash and holdings ledger (`qfin_audit.metrics.simulate_multi_asset`) testing what happens when a signal computed at today's close executes at tomorrow's opening auction (**MOO**, `Open[t+1]`) or tomorrow's closing auction (**MOC**, `Close[t+1]`). Books containing daily-NAV mutual funds (`#12`) or close-only academic factor series (`#6`) mark `MOO` `unavailable` rather than fabricating opening prints.
- **G3 — Point-in-Time & Institutional Accounting Hygiene:** Charges `10 bps` one-way turnover on drifted holdings, deducts T-bill collateral/hurdle rates (`rf_daily`) to measure excess Sharpe (`(R - Rf) / sigma`), enforces causal training-only feature/cluster/hyperparameter selection, and applies surviving-available point-in-time index-inclusion masks with explicit ticker-recycling quarantines (`34` recycled symbols + `26` predecessor intervals).
- **G4 — Retrospective Post-Cutoff (`G4a`) & Strict Post-Publication (`G4b`) Windows (`10` & `25 bps`):** Carries frozen G3 rules forward across both post-sample-cutoff dates (`G4a`) and dates strictly after the cited `arXiv` version submission or journal online-publication timestamp (`G4b`) at `10` and `25 bps` one-way costs.

## Offline Verification & Reproducibility

Zero raw proprietary or GPL market series are redistributed in this repository:
- Public/cached input integrity is pinned in `data/manifest.json` (`787` SHA-256-verified local series + `191` documented HTTP-404 delisted ticker probes + `23` empty/unquoted retail histories) and `wave2_visual_vlm/data/manifest_phase2.json` (`23` public intraday/daily series + `49,920` compressed VLM call receipts).
- Individual futures contract reconstructions (`qfin_audit/dtn_futures_rolls.py`, `run_lane_d_dtn_upgrade.py`) ship full roll/accounting source code, `77` deterministic unit and synthetic boundary tests, and sanitized RFC 8259 aggregate JSON receipts (`artifacts/lane_d_dtn_upgrade_results.json`), with `--dtn-dir` configurable via CLI or `QFIN_AUDIT_DTN_DIR` for licensed DTN IQFeed holders (`0` raw bars redistributed).

```bash
# Wave 1: Verify all 15-paper report & preprint table numbers offline (<1s) + run 77 unit tests
python3 reproduce_tables.py
PYTHONPATH=. pytest tests/ -v

# Wave 2: Verify all 21,840 VLM decisions (49,920 calls), report byte-parity, & offline synthetic tests (<2s)
cd wave2_visual_vlm
PYTHONPATH=. python3 reproduce_visual_tables.py
PYTHONPATH=. python3 render_phase2_report.py --check
PYTHONPATH=. pytest -v
```

## License

MIT License. See [`LICENSE`](LICENSE). Built by [Murdarch](https://murdarch.com) — research reports at [`murdarch.com/reports/`](https://murdarch.com/reports/).
