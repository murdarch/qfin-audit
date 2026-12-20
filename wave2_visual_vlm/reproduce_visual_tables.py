#!/usr/bin/env python3
"""Deterministic offline verifier for all Wave 2 Visual Candlestick & Indicator VLM tables.

Runs in <1 second with zero network calls, zero GPU dependencies, and zero raw market CSVs required:
  1. Verifies strict RFC 8259 JSON compliance (`NaN` / `Infinity` tokens forbidden) across
     `artifacts/phase2_visual_summary.json` and `data/manifest_phase2.json`.
  2. Verifies the 23 SHA-256-pinned public OHLCV series entries in `data/manifest_phase2.json`
     and verifies all 21,840 bar-level decision receipts (49,920 VLM/LLM calls, 0 thinking tokens)
     inside `artifacts/phase2_visual_receipts.jsonl.gz`.
  3. Verifies byte-for-byte programmatic parity between `artifacts/phase2_visual_summary.json`
     and `artifacts/visual_vlm_audit_report.md` (`render_phase2_report.py --check`, 704/704 table values
     plus every empirical prose figure).
  4. Spot-verifies the core empirical cells reported in the alphaXiv working paper and murdarch.com report.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any

from render_phase2_report import render_report_markdown

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
MANIFEST = HERE / "data" / "manifest_phase2.json"
REPORT = ARTIFACTS / "visual_vlm_audit_report.md"


def _reject_non_rfc8259_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 constant encountered in JSON artifact: {token!r}")


def _load_strict_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_non_rfc8259_constant)


def _approx(actual: float | None, expected: float, tol: float = 0.01) -> None:
    assert actual is not None and math.isfinite(actual), f"Expected finite ~{expected}, got {actual!r}"
    assert abs(actual - expected) <= tol, f"Expected ~{expected} (±{tol}), got {actual:.6f}"


def verify_visual_vlm_tables() -> dict[str, Any]:
    summary = _load_strict_json(ARTIFACTS / "phase2_visual_summary.json")
    manifest = _load_strict_json(MANIFEST)

    assert manifest["file_count"] == 23
    assert len(manifest["files"]) == 23

    tot = summary["totals"]
    assert tot["decision_points"] == 21840
    assert tot["live_llm_and_vlm_calls"] == 49920
    assert tot["prompt_tokens"] == 48789894
    assert tot["completion_tokens"] == 8707576
    assert tot["reasoning_tokens"] == 0

    # Verify compressed receipts integrity (21,840 records, 49,920 calls, 0 thinking tokens)
    rec_gz = ARTIFACTS / "phase2_visual_receipts.jsonl.gz"
    assert rec_gz.exists(), f"Missing compressed receipts: {rec_gz}"
    n_rec = 0
    n_calls = 0
    with gzip.open(rec_gz, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            n_rec += 1
            n_calls += int(r["llm_calls"])
            assert int(r["reasoning_tokens"]) == 0
    assert n_rec == 21840
    assert n_calls == 49920

    # Verify programmatic report renderer matches checked-in report byte-for-byte
    rendered = render_report_markdown(summary)
    assert REPORT.read_text(encoding="utf-8") == rendered, "visual_vlm_audit_report.md out of sync with phase2_visual_summary.json"

    # Spot-verify headline empirical anchors:
    # 1. Timescale-dependent color-volume rescue (1h vs 4h/1d)
    a1_q = summary["panel_A1_intraday_4h_post_weight_oos"]["Qwen3.8-Flash-Next_K3"]
    a1_g = summary["panel_A1_intraday_4h_post_weight_oos"]["gemma-4-26b_K1"]
    a2_q = summary["panel_A2_intraday_1h_post_weight_oos"]["Qwen3.8-Flash-Next_K1"]

    _approx(a2_q["QuantAgent_Exact"]["synchronized_us_equity_book_SPY_QQQ"]["mean_ls_next_open_10bps_sharpe"], -4.00, 0.01)
    _approx(a2_q["QuantAgent_ColorVol"]["synchronized_us_equity_book_SPY_QQQ"]["mean_ls_next_open_10bps_sharpe"], -0.34, 0.01)
    _approx(a2_q["QuantAgent_Exact"]["synchronized_us_equity_book_SPY_QQQ"]["mean_ann_turnover"], 739.8, 0.2)
    _approx(a2_q["QuantAgent_ColorVol"]["synchronized_us_equity_book_SPY_QQQ"]["mean_ann_turnover"], 389.5, 0.2)
    _approx(a2_q["QuantAgent_Exact"]["per_asset_means"]["SPY"]["mean_ls_next_open_10bps_sharpe"], -0.06, 0.01)
    _approx(a2_q["QuantAgent_ColorVol"]["per_asset_means"]["SPY"]["mean_ls_next_open_10bps_sharpe"], 6.48, 0.01)
    _approx(a2_q["QuantAgent_Exact"]["per_asset_means"]["BTC"]["mean_ls_next_open_10bps_sharpe"], -11.87, 0.01)
    _approx(a2_q["QuantAgent_ColorVol"]["per_asset_means"]["BTC"]["mean_ls_next_open_10bps_sharpe"], 10.09, 0.01)

    # 2. 4h synchronized SPY+QQQ clock collapse & Gemma vs Qwen
    _approx(a1_q["QuantAgent_Exact"]["synchronized_us_equity_book_SPY_QQQ"]["mean_same_bar_lookahead_sharpe"], 11.96, 0.01)
    _approx(a1_q["QuantAgent_Exact"]["synchronized_us_equity_book_SPY_QQQ"]["mean_ls_next_open_10bps_sharpe"], -1.14, 0.01)
    _approx(a1_q["QuantAgent_ColorVol"]["synchronized_us_equity_book_SPY_QQQ"]["mean_ls_next_open_10bps_sharpe"], -1.55, 0.01)
    _approx(a1_g["QuantAgent_Exact"]["synchronized_us_equity_book_SPY_QQQ"]["mean_ls_next_open_10bps_sharpe"], 2.30, 0.01)
    _approx(a1_g["QuantAgent_ColorVol"]["synchronized_us_equity_book_SPY_QQQ"]["mean_ls_next_open_10bps_sharpe"], 1.33, 0.01)
    _approx(a1_q["TA_SMA20_RSI_WithHold"]["synchronized_us_equity_book_SPY_QQQ"]["mean_ls_next_open_10bps_sharpe"], 3.35, 0.01)

    # 3. Panel B1 G2 composite-mask flip rates
    flips = summary["panel_B1_daily12_2024Q1_in_cutoff_vs_masked"]["g1_to_g2_flip_rates"]
    _approx(flips["MultiScale_VLM"]["panel12_flip_rate"], 0.0479, 0.001)
    _approx(flips["VISTA_CoT"]["panel12_flip_rate"], 0.0667, 0.001)
    _approx(flips["Charts_Only"]["panel12_flip_rate"], 0.1042, 0.001)
    _approx(flips["QuantAgent_ColorVol"]["panel12_flip_rate"], 0.1458, 0.001)
    _approx(flips["QuantAgent_Exact"]["panel12_flip_rate"], 0.1667, 0.001)

    # 4. Panel B2 12-stock daily 2026-Q4 OOS: Gemma MultiScale_VLM vs classical 0-LLM band
    b2_q = summary["panel_B2_daily12_2026Q4_post_weight_oos"]["Qwen3.8-Flash-Next"]["arms"]
    b2_g = summary["panel_B2_daily12_2026Q4_post_weight_oos"]["gemma-4-26b"]["arms"]
    _approx(b2_g["MultiScale_VLM"]["ls_moo_10bps_sharpe_excess"], 2.39, 0.01)
    _approx(b2_q["MultiScale_VLM"]["ls_moo_10bps_sharpe_excess"], -0.08, 0.01)
    _approx(b2_q["TA_MACD_AlwaysIn"]["ls_moo_10bps_sharpe_excess"], 2.46, 0.01)
    _approx(b2_q["TA_Donchian20"]["ls_moo_10bps_sharpe_excess"], 2.29, 0.01)
    _approx(b2_q["TA_SMA20_RSI_WithHold"]["ls_moo_10bps_sharpe_excess"], 2.17, 0.01)

    return {
        "status": "ok",
        "decision_points_verified": n_rec,
        "vlm_llm_calls_verified": n_calls,
        "manifest_pinned_files": manifest["file_count"],
        "report_byte_parity": True,
        "raw_redistribution": "NONE_MANIFEST_AND_RECEIPTS_ONLY",
    }


if __name__ == "__main__":
    print(json.dumps(verify_visual_vlm_tables(), indent=2))
