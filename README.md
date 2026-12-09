# Executable Finance Literature Audit (`qfin-audit`)

Clean-room rerun and four-gate stress-testing harness for quantitative trading strategy papers on `arXiv` (`q-fin.PM`, `q-fin.TR`, `q-fin.MF`), released under the MIT License by [Murdarch](https://murdarch.com).

- **Research report (Signal Cabinet):** [`murdarch.com/reports/qfin-audit/`](https://murdarch.com/reports/qfin-audit/)
- **Working paper (`alphaXiv` AI Track):** [`alphaxiv.org/abs/2612.qfin-audit-executable-finance-literature-auditing`](https://www.alphaxiv.org/abs/2612.qfin-audit-executable-finance-literature-auditing)
- **5-part SQL companion series (`stockql.ai`):** [*Building Your Backtest Bozo Filter*](https://stockql.ai/blog/building-your-backtest-bozo-filter.html) · [Lane A (ETF Regime Allocation)](https://stockql.ai/blog/qfin-audit-lane-a-etf-regime-allocation.html) · [Lane B (Factor & Sector Rotation)](https://stockql.ai/blog/qfin-audit-lane-b-factor-and-sector-rotation.html) · [Lane C (US Equity Cross-Section)](https://stockql.ai/blog/qfin-audit-lane-c-us-equity-cross-section.html) · [Lane D (Futures Roll Traps)](https://stockql.ai/blog/qfin-audit-lane-d-futures-roll-traps.html)

## What This Repository Does

Most automated evaluations of quantitative finance papers either check corporate-finance regression tables or grade LLM paper text without running a backtest. `qfin-audit` **executes 15 recent `arXiv` trading strategies** (`#1–#15`) on SHA-256-pinned market, Treasury/FRED, Ken French, and SEC EDGAR series — plus a clean-room 27-root backward-Panama and individual-contract rollover state machine (`qfin_audit/dtn_futures_rolls.py`) constructed across `6,990` commercial futures contract histories (`4.27M` daily bars) — and decomposes every strategy across four sequential gates:

- **G1 — As Published (`[Exact-Panel]`, `[Cond-Exact]`, vs. `[Proxy]` explicitly badged):** Clean-room implementation under the authors' stated date window, transaction-cost rate, cash-rate convention, and universe. Only runs reproducing pinned author input/output files carry `[Exact-Panel]` (`#5`) or `[Cond-Exact]` (`#14`); whenever proprietary feeds, private code snapshots, or unarchived notebooks are unavailable, runs carry `[Proxy]` and evaluate our disclosed clean-room implementation without claiming defects in unavailable author code.
- **G2 — Execution-Clock Lag (`Next-Day MOO` & `Next-Day MOC`):** Self-financing multi-asset cash and holdings ledger (`qfin_audit.metrics.simulate_multi_asset`) testing what happens when a signal computed at today's close executes at tomorrow's opening auction (**MOO**, `Open[t+1]`) or tomorrow's closing auction (**MOC**, `Close[t+1]`). Books containing daily-NAV mutual funds (`#12`) or close-only academic factor series (`#6`) mark `MOO` `unavailable` rather than fabricating opening prints.
- **G3 — Point-in-Time & Institutional Accounting Hygiene:** Charges `10 bps` one-way turnover on drifted holdings, deducts T-bill collateral/hurdle rates (`rf_daily`) to measure excess Sharpe (`(R - Rf) / sigma`), enforces causal training-only feature/cluster/hyperparameter selection, and applies surviving-available point-in-time index-inclusion masks with explicit ticker-recycling quarantines (`34` recycled symbols + `26` predecessor intervals).
- **G4 — Retrospective Post-Cutoff (`G4a`) & Strict Post-Publication (`G4b`) Windows (`10` & `25 bps`):** Carries frozen G3 rules forward across both post-sample-cutoff dates (`G4a`) and dates strictly after the cited `arXiv` version submission or journal online-publication timestamp (`G4b`) at `10` and `25 bps` one-way costs.

## Offline Verification & Reproducibility

Zero raw proprietary or GPL market series are redistributed in this repository:
- Public/cached input integrity is pinned in `data/manifest.json` (`787` SHA-256-verified local series + `191` documented HTTP-404 delisted ticker probes + `23` empty/unquoted retail histories).
- Individual futures contract reconstructions (`qfin_audit/dtn_futures_rolls.py`, `run_lane_d_dtn_upgrade.py`) ship full roll/accounting source code, `77` deterministic unit and synthetic boundary tests, and sanitized RFC 8259 aggregate JSON receipts (`artifacts/lane_d_dtn_upgrade_results.json`), with `--dtn-dir` configurable via CLI or `QFIN_AUDIT_DTN_DIR` for licensed DTN IQFeed holders (`0` raw bars redistributed).

```bash
# 1. Verify all published report & preprint table numbers offline (<1s, no network or data keys needed)
python3 reproduce_tables.py

# 2. Run the 77 deterministic unit, accounting, & futures rollover state-machine tests
PYTHONPATH=. pytest -v

# 3. Fetch public market/FRED/French/SEC series and verify SHA-256 pins against data/manifest.json
python3 fetch_data.py

# 4. Execute the full 15-paper public cohort waterfall sweep
PYTHONPATH=. python3 run_cohort_phase2.py

# 5. (Optional, licensed DTN IQFeed holders) Run the individual-contract Lane D futures upgrade
PYTHONPATH=. python3 run_lane_d_dtn_upgrade.py --dtn-dir /path/to/dtn-contracts
```

## License

MIT License. See [`LICENSE`](LICENSE). Built by [Murdarch](https://murdarch.com) — research reports at [`murdarch.com/reports/`](https://murdarch.com/reports/).
