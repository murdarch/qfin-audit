#!/usr/bin/env python3
"""Fetch and SHA-256-pin offline intraday (1h/4h) and 12-stock stratified daily OHLCV panels
for `qfin-audit` Wave 2 Phase 2 (Visual Candlestick & Technical-Indicator Audit).

Zero raw proprietary series are redistributed (`data/raw/` is gitignored; `data/manifest_phase2.json`
commits exact SHA-256 checksums, row counts, and timestamp spans). Inside the evaluation loop,
zero live network calls are permitted — all chart renderers and indicator tools read strictly from
this SHA-256-pinned offline cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
MANIFEST_P2_PATH = ROOT / "data" / "manifest_phase2.json"

# Panel B: 12-stock stratified point-in-time daily equity panel + SPY/QQQ/IRX benchmarks
# (4 mega-cap trends: NVDA, META, AMZN, LLY; 4 cyclical/defensive mid-to-large: CAT, JPM, XOM, WMT;
#  4 historical drawdowns/laggards: INTC, PYPL, PFE, NKE).
DAILY_SERIES: dict[str, tuple[str, str, str]] = {
    "NVDA": ("NVDA", "2023-01-01", "2026-12-18"),
    "META": ("META", "2023-01-01", "2026-12-18"),
    "AMZN": ("AMZN", "2023-01-01", "2026-12-18"),
    "LLY": ("LLY", "2023-01-01", "2026-12-18"),
    "CAT": ("CAT", "2023-01-01", "2026-12-18"),
    "JPM": ("JPM", "2023-01-01", "2026-12-18"),
    "XOM": ("XOM", "2023-01-01", "2026-12-18"),
    "WMT": ("WMT", "2023-01-01", "2026-12-18"),
    "INTC": ("INTC", "2023-01-01", "2026-12-18"),
    "PYPL": ("PYPL", "2023-01-01", "2026-12-18"),
    "PFE": ("PFE", "2023-01-01", "2026-12-18"),
    "NKE": ("NKE", "2023-01-01", "2026-12-18"),
    "SPY": ("SPY", "2023-01-01", "2026-12-18"),
    "QQQ": ("QQQ", "2023-01-01", "2026-12-18"),
    "IRX": ("^IRX", "2023-01-01", "2026-12-18"),
}

# Panel A: QuantAgent / QuantHarness (`arXiv:2509.09995`) native multi-asset intraday instruments
# strictly after both `gemma-4-26b` (`2026-07-20`) and `Qwen3.8-Flash-Next` (`2026-08-27`) HF weight cutoffs!
INTRADAY_1H_SERIES: dict[str, tuple[str, str, str]] = {
    "SPY_1h": ("SPY", "2026-09-01", "2026-12-18"),
    "QQQ_1h": ("QQQ", "2026-09-01", "2026-12-18"),
    "BTC_1h": ("BTC-USD", "2026-09-01", "2026-12-18"),
    "CL_1h": ("CL=F", "2026-09-01", "2026-12-18"),
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_daily_csv(label: str, yf_sym: str, start: str, end: str) -> dict:
    df = yf.download(yf_sym, start=start, end=end, auto_adjust=False, progress=False)
    if df.empty:
        raise RuntimeError(f"Empty daily download for {yf_sym}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.reset_index()
    col_map = {
        "Date": "date",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    }
    df = df.rename(columns=col_map)
    if "adj_close" not in df.columns:
        df["adj_close"] = df["close"]
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = (
        df[["date", "open", "high", "low", "close", "adj_close", "volume"]]
        .dropna(subset=["open", "high", "low", "close", "adj_close"])
        .sort_values("date")
    )
    out_path = RAW_DIR / f"p2_daily_{label}.csv"
    csv_bytes = df.to_csv(index=False, float_format="%.6f").encode("utf-8")
    out_path.write_bytes(csv_bytes)
    return {
        "file": f"data/raw/p2_daily_{label}.csv",
        "source": f"yahoo:{yf_sym}:1d",
        "rows": int(len(df)),
        "start": str(df["date"].iloc[0]),
        "end": str(df["date"].iloc[-1]),
        "sha256": sha256_bytes(csv_bytes),
    }


def fetch_intraday_1h_and_4h(label_1h: str, yf_sym: str, start: str, end: str) -> list[dict]:
    df = yf.download(yf_sym, start=start, end=end, interval="1h", auto_adjust=False, progress=False)
    if df.empty:
        raise RuntimeError(f"Empty 1h download for {yf_sym}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.reset_index()
    ts_col = "Datetime" if "Datetime" in df.columns else ("Date" if "Date" in df.columns else df.columns[0])
    df = df.rename(
        columns={
            ts_col: "dt",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    dt_utc = pd.to_datetime(df["dt"], utc=True)
    df["date"] = dt_utc.dt.strftime("%Y-%m-%d %H:%M:%S")
    df["adj_close"] = df["close"]
    df = (
        df[["date", "open", "high", "low", "close", "adj_close", "volume"]]
        .dropna(subset=["open", "high", "low", "close"])
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )
    # Remove zero-range stale holiday ticks if any
    df = df[df["close"] > 0].reset_index(drop=True)

    out_1h = RAW_DIR / f"p2_{label_1h}.csv"
    b_1h = df.to_csv(index=False, float_format="%.6f").encode("utf-8")
    out_1h.write_bytes(b_1h)
    rec_1h = {
        "file": f"data/raw/p2_{label_1h}.csv",
        "source": f"yahoo:{yf_sym}:1h",
        "rows": int(len(df)),
        "start": str(df["date"].iloc[0]),
        "end": str(df["date"].iloc[-1]),
        "sha256": sha256_bytes(b_1h),
    }

    # Deterministically aggregate exact non-overlapping 4-hour bars from the pinned 1h bars
    # so 1h and 4h multi-scale views share identical underlying prints!
    label_4h = label_1h.replace("_1h", "_4h")
    tmp = df.copy()
    tmp["_ts"] = pd.to_datetime(tmp["date"], utc=True)
    tmp = tmp.set_index("_ts")
    agg = (
        tmp.resample("4h", closed="left", label="left")
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "adj_close": "last",
                "volume": "sum",
            }
        )
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )
    agg["date"] = agg["_ts"].dt.strftime("%Y-%m-%d %H:%M:%S")
    agg = agg[["date", "open", "high", "low", "close", "adj_close", "volume"]]

    out_4h = RAW_DIR / f"p2_{label_4h}.csv"
    b_4h = agg.to_csv(index=False, float_format="%.6f").encode("utf-8")
    out_4h.write_bytes(b_4h)
    rec_4h = {
        "file": f"data/raw/p2_{label_4h}.csv",
        "source": f"derived_4h_from:{yf_sym}:1h",
        "rows": int(len(agg)),
        "start": str(agg["date"].iloc[0]),
        "end": str(agg["date"].iloc[-1]),
        "sha256": sha256_bytes(b_4h),
    }
    return [rec_1h, rec_4h]


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch or SHA-256-verify Phase 2 market fixtures.")
    ap.add_argument(
        "--update-manifest",
        action="store_true",
        help="Explicitly write/update data/manifest_phase2.json instead of verifying existing pinned SHA-256 hashes.",
    )
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify local data/raw/ files strictly against data/manifest_phase2.json without making network requests.",
    )
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    prior_hashes: dict[str, str] = {}
    if MANIFEST_P2_PATH.exists():
        prior = json.loads(MANIFEST_P2_PATH.read_text())
        for e in prior.get("files", []):
            prior_hashes[e["file"]] = e["sha256"]

    if args.verify_only:
        if not prior_hashes:
            raise FileNotFoundError(f"Missing pinned manifest: {MANIFEST_P2_PATH}")
        mismatches = []
        for rel, exp in prior_hashes.items():
            fp = ROOT / rel
            if not fp.exists():
                mismatches.append(f"{rel}: MISSING")
            else:
                got = sha256_bytes(fp.read_bytes())
                if got != exp:
                    mismatches.append(f"{rel}: expected {exp}, got {got}")
        if mismatches:
            raise ValueError("Phase 2 manifest SHA-256 verification failed:\n  " + "\n  ".join(mismatches))
        print(f"Verified {len(prior_hashes)}/{len(prior_hashes)} Phase 2 files match {MANIFEST_P2_PATH} byte-for-byte.")
        return

    entries: list[dict] = []
    for label, (yf_sym, start, end) in DAILY_SERIES.items():
        rel = f"data/raw/p2_daily_{label}.csv"
        fpath = ROOT / rel
        if fpath.exists() and rel in prior_hashes:
            b = fpath.read_bytes()
            df = pd.read_csv(fpath)
            entries.append(
                {
                    "file": rel,
                    "source": f"yahoo:{yf_sym}:1d",
                    "rows": int(len(df)),
                    "start": str(df["date"].iloc[0]),
                    "end": str(df["date"].iloc[-1]),
                    "sha256": sha256_bytes(b),
                    "hash_verified_against_prior": sha256_bytes(b) == prior_hashes[rel],
                }
            )
        else:
            entries.append(fetch_daily_csv(label, yf_sym, start, end))

    for label_1h, (yf_sym, start, end) in INTRADAY_1H_SERIES.items():
        rel_1h = f"data/raw/p2_{label_1h}.csv"
        rel_4h = f"data/raw/p2_{label_1h.replace('_1h', '_4h')}.csv"
        f1 = ROOT / rel_1h
        f4 = ROOT / rel_4h
        if f1.exists() and f4.exists() and rel_1h in prior_hashes and rel_4h in prior_hashes:
            for rel_x, src_x, fx in [
                (rel_1h, f"yahoo:{yf_sym}:1h", f1),
                (rel_4h, f"derived_4h_from:{yf_sym}:1h", f4),
            ]:
                b = fx.read_bytes()
                df = pd.read_csv(fx)
                entries.append(
                    {
                        "file": rel_x,
                        "source": src_x,
                        "rows": int(len(df)),
                        "start": str(df["date"].iloc[0]),
                        "end": str(df["date"].iloc[-1]),
                        "sha256": sha256_bytes(b),
                        "hash_verified_against_prior": sha256_bytes(b) == prior_hashes[rel_x],
                    }
                )
        else:
            entries.extend(fetch_intraday_1h_and_4h(label_1h, yf_sym, start, end))

    if prior_hashes and not args.update_manifest:
        mismatches = [
            f"{e['file']}: expected {prior_hashes.get(e['file'])}, got {e['sha256']}"
            for e in entries
            if prior_hashes.get(e["file"]) != e["sha256"]
        ]
        if mismatches:
            raise ValueError(
                "Fetched public provider bytes differ from pinned data/manifest_phase2.json "
                "(upstream restatement/timestamp drift; pass --update-manifest only when intentionally repinning):\n  "
                + "\n  ".join(mismatches)
            )
        print(f"Verified {len(entries)}/{len(entries)} Phase 2 files match {MANIFEST_P2_PATH} byte-for-byte.")
        return

    manifest = {
        "schema": "qfin-audit-visual-manifest/v2",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evaluated_model_cutoffs": {
            "Qwen/Qwen3.8-Flash-Next-FP8": {
                "pinned_snapshot": "970c569adaca6b35532111fd6b27351b2baefe50",
                "hf_commit_utc": "2026-08-27T05:04:18Z",
                "strict_post_weight_start": "2026-08-28",
            },
            "google/gemma-4-26B-A4B-it": {
                "pinned_snapshot": "4d7ae4984b7d",
                "hf_commit_utc": "2026-07-20T16:42:12Z",
                "strict_post_weight_start": "2026-07-21",
            },
        },
        "panels": {
            "panel_a_intraday": ["SPY", "QQQ", "BTC", "CL"],
            "panel_b_daily_12": ["NVDA", "META", "AMZN", "LLY", "CAT", "JPM", "XOM", "WMT", "INTC", "PYPL", "PFE", "NKE"],
        },
        "file_count": len(entries),
        "files": entries,
    }
    MANIFEST_P2_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Pinned {len(entries)} Phase 2 files in {MANIFEST_P2_PATH}")
    for e in entries:
        print(f"  {e['file']}: rows={e['rows']} ({e['start']} -> {e['end']}) sha256={e['sha256'][:14]}...")


if __name__ == "__main__":
    main()
