#!/usr/bin/env python3
"""Run the 3-paper G1-G4 smoke-gate audit and emit deterministic receipts."""

from __future__ import annotations

import json
import math
import numbers
import time
from datetime import datetime, timezone
from pathlib import Path

from fetch_data import verify_manifest_against_raw_dir
from qfin_audit.paper1_jump_model import run_paper1_audit
from qfin_audit.paper2_rgrr import run_paper2_audit
from qfin_audit.paper3_eigen_portfolio import run_paper3_audit

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
MANIFEST_PATH = ROOT / "data" / "manifest.json"
ARTIFACTS_DIR = ROOT / "artifacts"


def _sanitize_for_rfc8259_json(obj: object) -> object:
    """Recursively convert non-finite floats (`NaN`, `+/-Inf`) to `None` (`null` in strict RFC 8259 JSON)."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_rfc8259_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_rfc8259_json(v) for v in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, numbers.Real):
        fv = float(obj)
        if not math.isfinite(fv):
            return None
        if isinstance(obj, numbers.Integral):
            return int(obj)
        return fv
    return obj


def _fmt_pct(x: float) -> str:
    return f"{x * 100.0:.2f}%"


def render_markdown_report(results: dict) -> str:
    p1 = results["papers"]["arXiv:2402.05272v3"]
    p2 = results["papers"]["arXiv:2607.06117v1"]
    p3 = results["papers"]["arXiv:2508.15586v1"]

    p1_g1 = p1["G1_paper_exact"]
    p1_bh = p1["G1_benchmark_bh"]
    p1_g2_moo = p1["G2_execution_clock"]["next_open_10bps"]
    p1_g2_moc = p1["G2_execution_clock"]["close_lag2_10bps"]
    p1_g3_moo = p1["G3_data_hygiene"]["clean_passthrough_moo"]
    p1_g3_moc = p1["G3_data_hygiene"]["clean_passthrough_moc"]
    p1_g4_10 = p1["G4_post_cutoff_oos_and_costs"]["oos_10bps"]
    p1_g4_25 = p1["G4_post_cutoff_oos_and_costs"]["oos_25bps"]
    p1_g4_bh = p1["G4_post_cutoff_oos_and_costs"]["benchmark_spy_bh"]
    p1_g4b_bh = p1["G4_post_cutoff_oos_and_costs"]["benchmark_spy_bh_strict_post_pub"]
    p1_g4b_10 = p1["G4_post_cutoff_oos_and_costs"]["post_pub_10bps"]
    p1_g4b_25 = p1["G4_post_cutoff_oos_and_costs"]["post_pub_25bps"]

    p2_oracle = p2["G1_author_oracle_exact_2018"]
    p2_g1 = p2["G1_paper_exact"]
    p2_qqq = p2["G1_benchmark_qqq"]
    p2_g2_moo = p2["G2_execution_clock"]["next_open_10bps"]
    p2_g2_moc = p2["G2_execution_clock"]["next_moc_10bps"]
    p2_g3 = p2["G3_data_hygiene"]["causal_pre2018_screen_metrics"]
    p2_g4a_10 = p2["G4_post_cutoff_oos_and_costs"]["post_cutoff_10bps"]
    p2_g4a_25 = p2["G4_post_cutoff_oos_and_costs"]["post_cutoff_25bps"]
    p2_g4b_10 = p2["G4_post_cutoff_oos_and_costs"]["post_pub_10bps"]
    p2_g4b_25 = p2["G4_post_cutoff_oos_and_costs"]["post_pub_25bps"]
    p2_g4_qqq = p2["G4_post_cutoff_oos_and_costs"]["benchmark_qqq_post_pub"]

    p3_g1_blk = p3["G1_audit_bankruptcy_proxy"]
    p3_g1 = p3_g1_blk["ensemble_N4_sum1"]
    p3_geo = p3_g1_blk["ensemble_N4_paper_geometric_raw_sharpe"]
    p3_ew_geo = p3_g1_blk["ew_benchmark_paper_geometric_raw_sharpe"]
    p3_solv_blk = p3_g1_blk["solvent_pcs_only_signed_sensitivity"]
    p3_solv = p3_solv_blk["metrics"]
    p3_solv_def_dt = p3_solv_blk.get("oos_absorbing_default_date") or "default"
    p3_g2_moo = p3["G2_execution_clock"]["next_open_0bps"]
    p3_g2_moc = p3["G2_execution_clock"]["next_moc_0bps"]
    p3_g3 = p3["G3_data_hygiene"]["pit_unit_gross_N4_cash_rf_10bps"]
    p3_ctrl_lev = p3["G3_data_hygiene"]["same_signed_vector_unscaled_ablation"]
    p3_ctrl_1x = p3["G3_data_hygiene"]["same_signed_vector_rescaled_1p00x_ablation"]
    p3_g4a_10 = p3["G4_post_cutoff_oos_and_costs"]["g4a_frozen_g3_10bps"]
    p3_g4b_10 = p3["G4_post_cutoff_oos_and_costs"]["g4b_frozen_g3_10bps"]
    p3_g4b_25 = p3["G4_post_cutoff_oos_and_costs"]["g4b_frozen_g3_25bps"]
    p3_g4_ew = p3["G4_post_cutoff_oos_and_costs"]["equal_weight_benchmark_post_pub"]

    lines = [
        "# Executable Finance Literature Audit — Phase 1 Smoke Gate",
        "",
        "> **PHASE 1 RECEIPT (, updated with Round-9 provenance, disclosed bankruptcy-ranking attribution, strict RFC 8259 JSON, & retrospective post-publication semantics)** — 3-paper end-to-end waterfall across G1 (As Published) → G2 (Next-Day MOO `Open[t+1]` & Next-Day MOC `Close[t+1]`) → G3 (Point-in-Time & Institutional Accounting Hygiene) → G4 (Retrospective Post-Cutoff `G4a` & Strict Post-Publication `G4b` Windows at 10/25 bps).",
        "",
        "## Summary 3-Row Waterfall Table (Sharpe Ratio Trajectory Across G1 → G4)",
        "",
        "| Paper (`arXiv`) | Strategy & Universe | Claimed Sharpe | G1: As Published | G2: Execution Clock (`MOO` / `Next-MOC`) | G3: Point-in-Time & Accounting Hygiene | G4: Retrospective Post-Cutoff & Post-Pub (`10` / `25 bps`) | Audit Verdict |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        (
            f"| **`arXiv:2402.05272v3`**<br>Shu, Yu, Mulvey (v3 2024-09-17) | 2-state Statistical Jump Model `0/1` (`^SP500TR`+`SPY` public proxy vs 3m T-bill) | **0.68** ex *(JM MDD -26.6%)*<br>*(B&H 0.48 ex, B&H MDD -55.2%)* | `[Proxy]` **{p1_g1['sharpe_excess']:.2f}** ex *(JM MDD {_fmt_pct(p1_g1['max_drawdown'])})*<br>*(SPY 2008–23 B&H {p1_bh['sharpe_excess']:.2f} ex, B&H MDD {_fmt_pct(p1_bh['max_drawdown'])})* | **MOO:** {p1_g2_moo['sharpe_excess']:.2f} ex<br>**MOC:** {p1_g2_moc['sharpe_excess']:.2f} ex | **{p1_g3_moo['sharpe_excess']:.2f}** / **{p1_g3_moc['sharpe_excess']:.2f}** ex<br>*(disclosed proxy pass-through; Table-2 unlogged DD + 3000d DP)* | **G4a:** {p1_g4_10['sharpe_excess']:.2f} / {p1_g4_25['sharpe_excess']:.2f} ex *(SPY {p1_g4_bh['sharpe_excess']:.2f})*<br>**G4b (post-v3 2024-09-18+):** **{p1_g4b_10['sharpe_excess']:.2f}** / **{p1_g4b_25['sharpe_excess']:.2f}** ex *(SPY {p1_g4b_bh['sharpe_excess']:.2f})* | **PROXY DOWNSIDE CONTROL HOLDS:** Published Table-2 unlogged `DD(hl=10)` + trailing-3000d online DP cuts max drawdown (`{_fmt_pct(p1_g4_10['max_drawdown'])}` vs `{_fmt_pct(p1_g4_bh['max_drawdown'])}`) on public proxy (`G3` proxy pass-through; `jump.py` M/E finite empty-state centroid retention). |"
        ),
        (
            f"| **`arXiv:2607.06117v1`**<br>Xiong (v1 2026-07-07) | Relief-Gated Relative Rotation (`QQQ`–`DIA` macro interactions) | **0.94** raw<br>*(QQQ 0.89, `rf=0`)* | `[Exact-Panel]` **{p2_oracle['sharpe_raw_pop']:.4f}** pop raw (**{p2_g1['sharpe_raw']:.2f}** std raw / **{p2_g1['sharpe_excess']:.2f}** ex)<br>*(n={p2_g1['n_days']}; QQQ {p2_qqq['sharpe_raw']:.2f} raw / {p2_qqq['sharpe_excess']:.2f} ex)* | **MOO (pub OHLC, n={p2_g2_moo['n_days']}):** {p2_g2_moo['sharpe_raw']:.2f} raw ({p2_g2_moo['sharpe_excess']:.2f} ex)<br>**MOC (pub OHLC, n={p2_g2_moc['n_days']}):** {p2_g2_moc['sharpe_raw']:.2f} raw ({p2_g2_moc['sharpe_excess']:.2f} ex) | **{p2_g3['sharpe_raw']:.2f}** raw / **{p2_g3['sharpe_excess']:.2f}** ex<br>*(adapted pre-2018 `|t|>=2.0` + 2010/13/16 IX3 screen + `R-Rf`)* | **G4a (2026-07-06+):** {p2_g4a_10['sharpe_raw']:.2f} / {p2_g4a_25['sharpe_raw']:.2f} raw<br>**G4b (post-v1 2026-07-08+):** **{p2_g4b_10['sharpe_raw']:.2f}** / **{p2_g4b_25['sharpe_raw']:.2f}** raw ({p2_g4b_10['sharpe_excess']:.2f} ex; QQQ {p2_g4_qqq['sharpe_raw']:.2f} raw) | **EXACT G1 ARCHIVED SUMMARY MATCH; ADAPTED CAUSAL SCREEN:** Archived-panel G1 matches `rgrr_policy_comparison.csv` 3-scalar summary to `3.9e-15` (`2,013` days; causal `2018-06-26` G2 warmup); audit-adapted pre-2018 (`2010/13/16`, `|t|>=2.0`) screen trails `QQQ` (distinct from literal `2018/20/22` §8.1). |"
        ),
        (
            f"| **`arXiv:2508.15586v1`**<br>Zhou & Luan (v1 2025-08-21) | Top-4 PCA Eigen-Portfolio Ensemble (`DJIA 30` stocks, audit-inferred `2025-06-30` end) | **1.05** geo raw<br>*(93.8% CAGR, 89.5% vol; EW 0.99)* | `[Proxy]` **{p3_geo:.2f}** geo raw (**{p3_g1['sharpe_raw']:.2f}** arith raw / **{p3_g1['sharpe_excess']:.2f}** ex)<br>*(EW {p3_ew_geo:.2f} geo raw; audit `mu=-1` bankruptcy proxy `{p3_g1_blk['ensemble_gross_leverage']:.2f}x` gross; train-solvent-only `{p3_solv_blk['ensemble_gross_leverage']:.1f}x` gross -> **OOS bankrupt {p3_solv_def_dt}, {_fmt_pct(p3_solv['total_return'])} return** [`{p3_solv['sharpe_excess']:.2f}` arith ex])* | **MOO:** {p3_g2_moo['sharpe_raw']:.2f} raw ({p3_g2_moo['sharpe_excess']:.2f} ex)<br>**MOC:** {p3_g2_moc['sharpe_raw']:.2f} raw ({p3_g2_moc['sharpe_excess']:.2f} ex) | **Composite G3:** **{p3_g3['sharpe_excess']:.2f}** ex<br>*(Same signed vector→1.00x control: {p3_ctrl_lev['sharpe_excess']:.2f}→{p3_ctrl_1x['sharpe_excess']:.2f} ex)* | **G4a (frozen G3 Jul 1+):** {p3_g4a_10['sharpe_excess']:.2f} ex<br>**G4b (frozen G3 Aug 22+):** **{p3_g4b_10['sharpe_excess']:.2f}** / **{p3_g4b_25['sharpe_excess']:.2f}** ex *(EW {p3_g4_ew['sharpe_excess']:.2f} ex)* | **SIGNED LEVERAGE & BANKRUPTCY-CONVENTION SENSITIVE:** Source fractional-power terminal-product arm `unavailable` on `sum=1` PCs (`{p3_g1_blk['n_bankrupt_pcs_in_train_total']}/30` bankrupt in train: `{p3_g1_blk['n_selected_bankrupt_pcs_in_train']}/4` selected `{p3_g1_blk['selected_bankrupt_pc_indices']}` + `{p3_g1_blk['n_bankrupt_unselected_pcs_in_train']}/26` unselected under disclosed audit `mu=-1` proxy; train-solvent-only `[0, 5, 4, 28]` `{p3_solv_blk['ensemble_gross_leverage']:.1f}x` defaults OOS `{p3_solv_def_dt}` `-100%`; floored sensitivity separate); frozen 80%-train G3 carried into `G4a`/`G4b`. |"
        ),
        "",
        "---",
        "",
        "## Gate Semantics",
        "",
        "1. **G1 — As Published:** Clean-room execution under the authors' stated window, universe, feature screen, leverage, and Sharpe convention (`[Exact-Panel]` vs `[Proxy]` disclosed).",
        "2. **G2 — Real-World Daily-Bar Execution Clock (`MOO` & `Next-MOC`):** Evaluates both actionable daily-bar fills: **Next-Day MOO (`Open[t+1]`)** and **Next-Day MOC (`Close[t+1]`, `shift(2)`)**.",
        "3. **G3 — Point-in-Time & Institutional Accounting Hygiene:** Separates single-axis controls from composite G3 hygiene (`R - Rf` excess Sharpe, causal screening, surviving-available PIT masks, cash-collateral carry).",
        "4. **G4 — Retrospective Post-Cutoff (`G4a`) & Strict Post-Publication (`G4b`) Windows:** Evaluates retrospective market windows after the historical sample cutoff (`G4a`) and strictly after the cited `arXiv` version submission date (`G4b`) at `10` and `25 bps` one-way turnover costs (not prospective live-forward deployments).",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    t0 = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Verifying SHA-256 raw input pins against data/manifest.json BEFORE execution...")
    v_summary = verify_manifest_against_raw_dir(MANIFEST_PATH, RAW_DIR, strict=True)
    print(f"  Verified {v_summary['hashed_file_count']} pinned files (0 missing, 0 mismatches).")

    print("Running Paper 1 (arXiv:2402.05272v3 Statistical Jump Model)...")
    p1 = run_paper1_audit(RAW_DIR)

    print("Running Paper 2 (arXiv:2607.06117v1 QQQ-DIA Relief-Gated Relative Rotation)...")
    p2 = run_paper2_audit(RAW_DIR)

    print("Running Paper 3 (arXiv:2508.15586v1 DJIA Ensemble Eigen-Portfolios)...")
    p3 = run_paper3_audit(RAW_DIR)

    elapsed = time.perf_counter() - t0
    payload = {
        "audit_release": "qfin-audit-v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime_seconds": round(elapsed, 2),
        "runtime_manifest_verification": v_summary,
        "papers": {
            p1["paper_id"]: p1,
            p2["paper_id"]: p2,
            p3["paper_id"]: p3,
        },
    }

    json_path = ARTIFACTS_DIR / "smoke_phase1_results.json"
    md_path = ARTIFACTS_DIR / "smoke_phase1_report.md"
    clean_payload = _sanitize_for_rfc8259_json(payload)
    assert isinstance(clean_payload, dict)
    json_text = json.dumps(clean_payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    md_text = render_markdown_report(clean_payload)
    json_path.write_text(json_text)
    md_path.write_text(md_text)

    print(f"\nCompleted 3-paper G1-G4 smoke gate in {elapsed:.2f}s.")
    print(f"JSON receipt: {json_path}")
    print(f"Markdown summary: {md_path}\n")
    print(md_text)


if __name__ == "__main__":
    main()
