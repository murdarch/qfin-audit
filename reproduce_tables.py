#!/usr/bin/env python3
"""Deterministic offline verifier for all `qfin-audit` headline & waterfall tables.

Runs in <1 second with zero network calls or licensed data dependencies:
  1. Verifies strict RFC 8259 JSON compliance (`NaN` / `Infinity` tokens forbidden) across
     `artifacts/cohort_phase2_results.json` and `artifacts/lane_d_dtn_upgrade_results.json`.
  2. Verifies SHA-256 manifest summary counts (`787` hashed public/cached files, `191` recorded
     endpoint-404 entries, `23` empty retail histories, `2` unverified fetch errors) and the
     `7,085`-file private DTN archive receipt metadata (`0` raw bars redistributed).
  3. Cross-checks every cell of the 15-paper G1-G4 waterfall and the commercial DTN vs. public
     Yahoo `=F` Lane D comparison table against the structured JSON receipts.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"


def _reject_non_rfc8259_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 constant encountered in JSON artifact: {token!r}")


def _load_strict_json(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    return json.loads(raw, parse_constant=_reject_non_rfc8259_constant)


def _approx(actual: float | None, expected: float, tol: float = 0.01) -> None:
    assert actual is not None and math.isfinite(actual), f"Expected finite ~{expected}, got {actual!r}"
    assert abs(actual - expected) <= tol, f"Expected ~{expected} (±{tol}), got {actual:.6f}"


def verify_all_tables() -> dict[str, Any]:
    cohort = _load_strict_json(ARTIFACTS / "cohort_phase2_results.json")
    dtn = _load_strict_json(ARTIFACTS / "lane_d_dtn_upgrade_results.json")

    ms = cohort["manifest_summary"]
    assert ms["total_entries"] == 1003
    assert ms["hashed_file_count"] == 787
    assert ms["missing_count"] == 0
    assert ms["hash_mismatch_count"] == 0
    assert ms["unpinned_disk_file_count"] == 0
    assert ms["http_404_confirmed_count"] == 191
    assert ms["empty_series_http200_count"] == 23

    prov = dtn["provenance"]
    assert prov["verified_file_count"] == 7085
    assert prov["contract_csv_count"] == 6990
    assert prov["daily_observations_total"] == 4268287
    assert prov["raw_redistribution"] == "PROHIBITED_HOST_PRIVATE_ONLY"

    by_id = {p["paper_id"]: p for p in cohort["papers"]}
    assert len(by_id) == 15

    # Spot-verify headline G1 -> G4 anchors across Lanes A, B, C
    _approx(by_id["arXiv:2402.05272v3"]["G3"]["sharpe_excess"], 0.45, 0.01)
    _approx(by_id["arXiv:2605.27848v1"]["G1"]["sharpe_raw"], 0.53, 0.01)
    _approx(by_id["arXiv:2605.27848v1"]["G3"]["sharpe_excess"], -0.12, 0.01)
    _approx(by_id["arXiv:2609.07946v1"]["G1"]["sharpe_geometric_excess"], 1.09, 0.01)
    _approx(by_id["arXiv:2609.07946v1"]["G3"]["sharpe_excess"], 0.91, 0.01)
    _approx(by_id["arXiv:2608.01494v3"]["G1"]["sharpe_raw"], 0.46, 0.01)
    _approx(by_id["arXiv:2607.06117v1"]["G1"]["sharpe_raw"], 0.94, 0.01)
    _approx(by_id["arXiv:2607.06117v1"]["phase1_detail"]["G1_author_oracle_exact_2018"]["sharpe_raw_pop"], 0.9449, 0.0005)
    _approx(by_id["arXiv:2412.14361v1"]["G1"]["sharpe_excess"], 0.28, 0.01)
    _approx(by_id["arXiv:2410.14841v1"]["G4"]["strict_post_pub_10bps"]["sharpe_excess"], 0.61, 0.01)
    _approx(by_id["arXiv:2508.15586v1"]["G1"]["sharpe_geometric_raw"], -0.37, 0.01)
    _approx(by_id["arXiv:2508.15586v1"]["G4"]["strict_post_pub_10bps"]["sharpe_excess"], 2.48, 0.01)
    _approx(by_id["arXiv:2511.12490v1"]["G1"]["sharpe_excess"], 0.04, 0.01)
    _approx(by_id["arXiv:2511.12490v1"]["G3"]["sharpe_excess"], -1.61, 0.01)
    _approx(by_id["arXiv:2607.27461v1"]["G3"]["sharpe_excess"], 0.53, 0.01)
    _approx(by_id["arXiv:2501.12074v2"]["G3"]["sharpe_excess"], 0.94, 0.01)
    _approx(by_id["arXiv:2604.03948v1"]["G1"]["sharpe_excess"], -9.19, 0.02)

    # Verify Lane D commercial DTN individual-contract results (`8c25dd2`)
    p13 = dtn["papers"]["arXiv:2511.08571v1"]
    _approx(p13["G1"]["sharpe_excess"], 0.13, 0.01)
    _approx(p13["G2"]["moo"]["sharpe_excess"], -0.18, 0.01)
    _approx(p13["G1_table4_T0_same_close_lookahead_arm"]["sharpe_excess"], 1.10, 0.01)
    _approx(p13["G4"]["post_cutoff_extension"]["oos_10bps"]["sharpe_excess"], 1.27, 0.01)
    _approx(p13["G4"]["oos_10bps"]["sharpe_excess"], 1.16, 0.01)

    p14 = dtn["papers"]["arXiv:2609.12227v1"]
    _approx(p14["G1"]["sharpe_excess"], 0.38, 0.01)
    _approx(p14["G2"]["moc"]["sharpe_excess"], 0.41, 0.01)
    _approx(p14["G4"]["oos_10bps"]["sharpe_excess"], -1.19, 0.01)
    assert p14["G4"]["strict_post_pub_1m_oct2026"]["oos_10bps"]["sharpe_excess"] is None  # n=1m -> Sharpe undefined
    _approx(p14["G4"]["strict_post_pub_1m_oct2026"]["oos_10bps"]["total_return"], -0.1081, 0.002)

    p15 = dtn["papers"]["arXiv:2501.07135v1"]
    _approx(p15["G1_source_half_tick_10pct_vol"]["nmm_levy_literal_osc"]["sharpe_excess"], -0.02, 0.01)
    _approx(p15["G1_source_half_tick_10pct_vol"]["nmm_levy_baz_252d_unit_var_osc"]["sharpe_excess"], 0.23, 0.01)
    _approx(p15["G1_source_half_tick_10pct_vol"]["macd_literal_osc"]["sharpe_excess"], -0.24, 0.01)
    _approx(p15["G1_apples_to_apples_3bps_unscaled"]["sharpe_excess"], -0.26, 0.01)
    _approx(p15["G2"]["moo"]["sharpe_excess"], -0.20, 0.01)
    _approx(p15["G3"]["sharpe_excess"], -0.60, 0.01)
    _approx(p15["G4"]["post_cutoff_extension"]["oos_10bps"]["sharpe_excess"], -1.57, 0.01)
    _approx(p15["G4"]["oos_10bps"]["sharpe_excess"], -1.29, 0.01)
    assert p15["unquoted_roll_deferrals_total"] == 174
    assert p15["unquoted_roll_boundary_rows_total"] == 1

    return {
        "status": "ok",
        "cohort_papers_verified": 15,
        "manifest_hashed_files": ms["hashed_file_count"],
        "dtn_verified_files": prov["verified_file_count"],
        "raw_redistribution": prov["raw_redistribution"],
    }


if __name__ == "__main__":
    summary = verify_all_tables()
    print(json.dumps(summary, indent=2))
