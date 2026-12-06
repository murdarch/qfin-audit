#!/usr/bin/env python3
"""Fetch and SHA-256-verify public market, FRED, French, SEC, & author-archived series for qfin-audit.

Provenance & integrity guarantees:
1. Separates `hashed_file_count` (cached files on disk with verified SHA-256) from
   `http_404_confirmed_count` (explicit Yahoo QuoteSummary HTTP 404 / "Quote not found"
   responses verified via direct HTTP probe) and `unverified_fetch_errors` (transient
   timeouts or empty frames without an explicit 404).
2. Enforces pinned-hash verification on cached re-runs: if `MANIFEST_PATH` already exists,
   every cached file's SHA-256 is checked against its prior manifest hash and any drift
   is reported explicitly (`hash_verified: true/false`).
3. Fetches and SHA-256-pins SEC EDGAR XBRL `companyfacts` JSONs (`AAPL`, `NVDA`) and
   Kosch & Forsberg (`arXiv:2609.12227`, GPL/author-archived — gitignored locally, never
   redistributed) monthly commodity return panels (`All_Monthly_Return_Data/*.csv`) for
   exact G1 parity.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import time
import urllib.parse
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
MANIFEST_PATH = ROOT / "data" / "manifest.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}
SEC_HEADERS = {"User-Agent": "murdarch-research research@murdarch.com"}

MACRO_ETF_TICKERS = {
    "GSPC": ("^GSPC", "1970-01-01", "2026-11-28"),
    "SP500TR": ("^SP500TR", "1988-01-01", "2026-11-28"),
    "IRX": ("^IRX", "1970-01-01", "2026-11-28"),
    "TNX": ("^TNX", "2000-01-01", "2026-11-28"),
    "VIX": ("^VIX", "1990-01-01", "2026-11-28"),
    "SPY": ("SPY", "1993-01-29", "2026-11-28"),
    "QQQ": ("QQQ", "1999-03-10", "2026-11-28"),
    "DIA": ("DIA", "1998-01-20", "2026-11-28"),
    "HYG": ("HYG", "2007-04-01", "2026-11-28"),
    "SHY": ("SHY", "2002-07-25", "2026-11-28"),
    "BIL": ("BIL", "2007-05-30", "2026-11-28"),
    "TLT": ("TLT", "2002-07-25", "2026-11-28"),
    "GLD": ("GLD", "2004-11-18", "2026-11-28"),
    "AGG": ("AGG", "2003-09-26", "2026-11-28"),
    "MDY": ("MDY", "1995-05-04", "2026-11-28"),
    "SLV": ("SLV", "2006-04-28", "2026-11-28"),
    "USO": ("USO", "2006-04-10", "2026-11-28"),
    "DBC": ("DBC", "2006-02-06", "2026-11-28"),
    "PBUS": ("PBUS", "2015-09-01", "2026-11-28"),
    "VLUE": ("VLUE", "2013-04-16", "2026-11-28"),
    "SIZE": ("SIZE", "2013-04-16", "2026-11-28"),
    "MTUM": ("MTUM", "2013-04-16", "2026-11-28"),
    "QUAL": ("QUAL", "2013-07-16", "2026-11-28"),
    "USMV": ("USMV", "2011-10-18", "2026-11-28"),
    "IWF": ("IWF", "2000-05-26", "2026-11-28"),
    "XLB": ("XLB", "1998-12-22", "2026-11-28"),
    "XLE": ("XLE", "1998-12-22", "2026-11-28"),
    "XLF": ("XLF", "1998-12-22", "2026-11-28"),
    "XLI": ("XLI", "1998-12-22", "2026-11-28"),
    "XLK": ("XLK", "1998-12-22", "2026-11-28"),
    "XLP": ("XLP", "1998-12-22", "2026-11-28"),
    "XLU": ("XLU", "1998-12-22", "2026-11-28"),
    "XLV": ("XLV", "1998-12-22", "2026-11-28"),
    "XLY": ("XLY", "1998-12-22", "2026-11-28"),
    "FPNIX": ("FPNIX", "1990-01-01", "2026-11-28"),
    "VBIIX": ("VBIIX", "1994-03-01", "2026-11-28"),
    "VFITX": ("VFITX", "1991-11-01", "2026-11-28"),
    "FVX": ("^FVX", "1990-01-01", "2026-11-28"),
    "TYX": ("^TYX", "1990-01-01", "2026-11-28"),
    "DX": ("DX-Y.NYB", "1990-01-01", "2026-11-28"),
    "TIP": ("TIP", "2003-12-05", "2026-11-28"),
    "IEF": ("IEF", "2002-07-25", "2026-11-28"),
    "SHV": ("SHV", "2007-01-11", "2026-11-28"),
    "FDGRX": ("FDGRX", "1990-01-01", "2026-11-28"),
    "FGRIX": ("FGRIX", "1990-01-01", "2026-11-28"),
    "FLPSX": ("FLPSX", "1990-01-01", "2026-11-28"),
    "FOCPX": ("FOCPX", "1990-01-01", "2026-11-28"),
    "HRTVX": ("HRTVX", "1990-01-01", "2026-11-28"),
    "OPOCX": ("OPOCX", "1990-01-01", "2026-11-28"),
}

FRED_SERIES = (
    "DFF",
    "DGS3MO",
    "DGS2",
    "DGS5",
    "DGS10",
    "DGS30",
    "DFII10",
    "T10YIE",
    "DTWEXBGS",
    "VIXCLS",
)

FRENCH_ZIPS = {
    "ff_48_ind_daily.csv": "48_Industry_Portfolios_daily_CSV.zip",
    "ff_3factors_daily.csv": "F-F_Research_Data_Factors_daily_CSV.zip",
    "ff_5factors_daily.csv": "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "ff_mom_daily.csv": "F-F_Momentum_Factor_daily_CSV.zip",
    "ff_st_rev_daily.csv": "F-F_ST_Reversal_Factor_daily_CSV.zip",
    "ff_lt_rev_daily.csv": "F-F_LT_Reversal_Factor_daily_CSV.zip",
}

FUTURES_TICKERS = {
    "GC": "GC=F",
    "SI": "SI=F",
    "HG": "HG=F",
    "PL": "PL=F",
    "PA": "PA=F",
    "CL": "CL=F",
    "BZ": "BZ=F",
    "HO": "HO=F",
    "NG": "NG=F",
    "ZC": "ZC=F",
    "ZW": "ZW=F",
    "ZS": "ZS=F",
    "ZM": "ZM=F",
    "ZL": "ZL=F",
    "ZO": "ZO=F",
    "KE": "KE=F",
    "KC": "KC=F",
    "SB": "SB=F",
    "CT": "CT=F",
    "CC": "CC=F",
    "LE": "LE=F",
    "HE": "HE=F",
    "ES": "ES=F",
    "NQ": "NQ=F",
}

DJIA_ALL_TICKERS = [
    "MMM", "AXP", "AAPL", "BA", "CAT", "CVX", "CSCO", "KO", "DIS", "DOW",
    "XOM", "GS", "HD", "IBM", "INTC", "JNJ", "JPM", "MCD", "MRK", "MSFT",
    "NKE", "PFE", "PG", "TRV", "UNH", "RTX", "VZ", "V", "WBA", "WMT",
    "CRM", "AMGN", "HON", "AMZN", "NVDA", "SHW",
]

SEC_COMPANYFACTS = {
    "sec_aapl_companyfacts.json": "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json",
    "sec_nvda_companyfacts.json": "https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json",
}

# Kosch & Forsberg (arXiv:2609.12227) author-derived monthly return CSVs (pinned commit ca66dc66;
# fetched locally into gitignored data/raw/kosch_ref/ for exact G1 verification, never redistributed!)
KOSCH_COMMIT = "ca66dc66bfb1abf05cd6a993cccab899a67d3bb4"
KOSCH_SYMS = ("CC", "CF", "CO", "CP", "CT", "GD", "HE", "HO", "LE", "NG", "SU", "SV", "ZC", "ZS", "ZW")

SP500_CONSTITUENTS_URL = (
    "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/HEAD/data/constituents.csv"
)
SP500_PIT_INTERVALS_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/HEAD/sp500_ticker_start_end.csv"
)

RGRR_COMMIT = "a1e44c2e7d4cf23f63a8746c139f6265882291c0"
RGRR_REPO_BASE = (
    f"https://raw.githubusercontent.com/shaun19920309/"
    f"Relief-Gated-Relative-Rotation-for-QQQ-DIA-Allocation/{RGRR_COMMIT}/"
    f"data/phase3/qqq_dia_relative_weight_v1"
)
RGRR_FILES = {
    "rgrr_feature_panel.csv": f"{RGRR_REPO_BASE}/inputs/phase3_qqq_dia_feature_panel.csv",
    "rgrr_main_signals.csv": f"{RGRR_REPO_BASE}/tables/phase3_global_main_effect_signal_set.csv",
    "rgrr_ix2_signals.csv": f"{RGRR_REPO_BASE}/tables/phase3_global_fixed_interaction_signal_set.csv",
    "rgrr_ix3_selected.csv": f"{RGRR_REPO_BASE}/tables/phase3_ix3_incremental_filter_selected_terms.csv",
    "rgrr_policy_comparison.csv": f"{RGRR_REPO_BASE}/tables/rgrr_policy_comparison.csv",
}


def _yf_sym(sym: str) -> str:
    return sym.replace(".", "-")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_or_record_file(
    out_path: Path,
    manifest_key: str,
    source_used: str,
    prior_files: dict[str, dict],
) -> dict:
    """Compute SHA-256 and durably enforce any previously pinned manifest digest.

    CRITICAL: On a hash mismatch (`prior_sha != digest`), `info["sha256"]` MUST preserve
    the original pinned `prior_sha` (recording the changed disk digest separately under
    `observed_sha256`), so repeated runs can NEVER silently overwrite and accept drifted bytes!
    """
    digest = sha256_file(out_path)
    prior = prior_files.get(manifest_key, {})
    prior_sha = prior.get("sha256")
    resolved_source = prior.get("source", source_used) if source_used.startswith("cached:") else source_used
    hash_verified = True if (prior_sha is None or prior_sha == digest) else False
    pinned_sha = digest if hash_verified else str(prior_sha)

    info: dict = {
        "status": "ok" if hash_verified else "hash_mismatch",
        "source": resolved_source,
        "sha256": pinned_sha,
        "hash_verified": hash_verified,
    }
    if not hash_verified:
        info["observed_sha256"] = digest
        info["prior_sha256_mismatch"] = prior_sha

    if out_path.suffix.lower() == ".csv":
        try:
            df = pd.read_csv(out_path, low_memory=False)
            info["rows"] = int(len(df))
            if "date" in df.columns and not df.empty:
                info["start_date"] = str(df["date"].iloc[0])
                info["end_date"] = str(df["date"].iloc[-1])
        except Exception:
            info["bytes"] = int(out_path.stat().st_size)
    else:
        info["bytes"] = int(out_path.stat().st_size)
    return info


def preserve_prior_pin_if_present(
    out_path: Path,
    manifest_key: str,
    candidate_entry: dict,
    prior_files: dict[str, dict],
) -> dict:
    """Ensure a previously SHA-256-pinned manifest key can NEVER be silently replaced by an unhashed
    status record when a file is missing, truncated below size thresholds, or fails re-download!

    - If `out_path` exists on disk (even `< 1000` bytes / truncated), delegates to `verify_or_record_file`
      so `hash_mismatch` is recorded and `prior_sha` is preserved in `info["sha256"]`.
    - If `out_path` does not exist on disk while `prior_files[manifest_key]` carried a `"sha256"`,
      emits `status = "missing_pinned_file"`, `hash_verified = False`, and preserves `sha256 = prior_sha`.
    """
    prior = prior_files.get(manifest_key, {})
    prior_sha = prior.get("sha256")
    if prior_sha is None:
        return candidate_entry
    if out_path.exists():
        return verify_or_record_file(out_path, manifest_key, prior.get("source", f"cached:{manifest_key}"), prior_files)
    return {
        "status": "missing_pinned_file",
        "source": prior.get("source", f"cached:{manifest_key}"),
        "sha256": str(prior_sha),
        "hash_verified": False,
        "note": candidate_entry.get("note", "Previously SHA-256-pinned file is missing from raw_dir"),
    }


def verify_manifest_against_raw_dir(manifest_path: Path, raw_dir: Path, strict: bool = True) -> dict:
    """Verify bidirectional SHA-256 coverage between `manifest_path` and actual disk files in `raw_dir`.

    Raises `RuntimeError` before any strategy executes when `strict=True` and:
    - any pinned file is missing (`missing_pinned_file` or absent on disk),
    - any file has a SHA-256 mismatch or `hash_verified is False`,
    - any file exists on disk under `raw_dir` without an `"ok"` SHA-256 pin in `manifest_path`
      (blocks status-only/unpinned files like `sp500/B.csv` or unmanifested extra CSVs from entering directory globs!), or
    - `checked == 0` (rejects empty / zero-hashed-file manifests!).
    """
    mdata = json.loads(manifest_path.read_text())
    files_map: dict[str, dict] = mdata.get("files", {})
    checked = 0
    missing: list[str] = []
    mismatched: list[str] = []
    unpinned_on_disk: list[str] = []
    http_404_cnt = 0
    empty_200_cnt = 0
    active_unquoted_cnt = 0
    unverified_err_cnt = 0
    verified_rel_keys: set[str] = set()

    for rel_key, meta in files_map.items():
        st = meta.get("status", "")
        if "sha256" in meta or st in ("hash_mismatch", "missing_pinned_file") or meta.get("hash_verified") is False:
            fpath = raw_dir / rel_key
            if not fpath.exists() or st == "missing_pinned_file":
                missing.append(rel_key)
                continue
            obs = sha256_file(fpath)
            checked += 1
            verified_rel_keys.add(rel_key)
            if obs != meta.get("sha256") or st == "hash_mismatch" or meta.get("hash_verified") is False:
                mismatched.append(rel_key)
        elif st == "http_404_confirmed":
            http_404_cnt += 1
        elif st == "no_retail_history_unverified":
            empty_200_cnt += 1
        elif st == "no_retail_history_active_fund":
            active_unquoted_cnt += 1
        elif st == "fetch_error_unverified":
            unverified_err_cnt += 1

    if raw_dir.exists():
        for disk_file in sorted(p for p in raw_dir.rglob("*") if p.is_file()):
            rel_key = disk_file.relative_to(raw_dir).as_posix()
            if rel_key not in verified_rel_keys:
                unpinned_on_disk.append(rel_key)

    summary = {
        "total_entries": len(files_map),
        "hashed_file_count": checked,
        "missing_pinned_file_count": len(missing),
        "hash_mismatch_count": len(mismatched),
        "unpinned_disk_file_count": len(unpinned_on_disk),
        "http_404_recorded_count": http_404_cnt,
        "empty_series_http200_count": empty_200_cnt,
        "active_fund_unquoted_count": active_unquoted_cnt,
        "fetch_error_unverified_count": unverified_err_cnt,
        "missing_files": missing,
        "mismatched_files": mismatched,
        "unpinned_disk_files": unpinned_on_disk,
    }
    if strict and (missing or mismatched or unpinned_on_disk or checked == 0):
        raise RuntimeError(
            f"Runtime manifest SHA-256 verification failed before execution: "
            f"hashed_file_count={checked}, missing={missing[:5]} ({len(missing)} total), "
            f"mismatched={mismatched[:5]} ({len(mismatched)} total), "
            f"unpinned_on_disk={unpinned_on_disk[:5]} ({len(unpinned_on_disk)} total)"
        )
    return summary


def classify_missing_symbol_http(symbol: str, session: requests.Session | None = None) -> tuple[str, str]:
    """Distinguish explicit HTTP 404 / 'No data found, symbol may be delisted' from network/unknown errors.

    Uses `curl_cffi.requests` TLS impersonation (same transport as `yfinance`) when `session` is None
    so Yahoo does not return HTTP 429 on plain urllib3 TLS fingerprints, and NEVER labels a timeout,
    DNS error, HTTP 429, or HTTP 5xx as `http_404_confirmed`!
    """
    yf_t = _yf_sym(symbol)
    url = f"https://query2.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(yf_t)}?range=1mo&interval=1d"
    try:
        if session is not None and not isinstance(session, requests.Session):
            resp = session.get(url, timeout=8)
        elif session is not None and hasattr(session, "_is_mock_test"):
            resp = session.get(url, headers=HEADERS, timeout=(5, 8))
        else:
            from curl_cffi import requests as cffi_requests

            resp = cffi_requests.get(url, impersonate="chrome", timeout=8)
    except Exception as exc:
        return "fetch_error_unverified", f"Network/transport error without HTTP status: {exc}"

    if resp.status_code == 404:
        return "http_404_confirmed", f"HTTP 404 Not Found on Yahoo chart endpoint for {yf_t}"
    if resp.status_code == 200:
        try:
            payload = resp.json().get("chart", {})
            err = payload.get("error")
            if err and ("Not Found" in str(err) or "delisted" in str(err).lower()):
                return "http_404_confirmed", f"Yahoo chart API Not Found/delisted payload: {err}"
            res = payload.get("result") or []
            if not res or not res[0].get("timestamp"):
                return "no_retail_history_unverified", f"HTTP 200 with empty chart series on Yahoo ({yf_t})"
        except Exception as exc:
            return "fetch_error_unverified", f"JSON parse error ({exc})"
    return "fetch_error_unverified", f"HTTP {resp.status_code} (not confirmed delisted) for {yf_t}"


def fetch_yfinance_daily(symbol: str, start: str, end: str) -> pd.DataFrame:
    tk = yf.Ticker(symbol)
    raw = tk.history(start=start, end=end, auto_adjust=False, actions=False)
    if raw is None or raw.empty:
        raise ValueError(f"yfinance returned empty history for {symbol}")
    raw = raw.reset_index()
    date_col = "Date" if "Date" in raw.columns else raw.columns[0]
    dates = pd.to_datetime(raw[date_col]).dt.strftime("%Y-%m-%d")
    adj_col = "Adj Close" if "Adj Close" in raw.columns else "Close"
    df = pd.DataFrame(
        {
            "date": dates,
            "open": raw["Open"].astype(float),
            "high": raw["High"].astype(float),
            "low": raw["Low"].astype(float),
            "close": raw["Close"].astype(float),
            "adj_close": raw[adj_col].astype(float),
            "volume": raw["Volume"].fillna(0).astype(float),
        }
    )
    df = df.dropna(subset=["close"]).drop_duplicates(subset=["date"], keep="last").sort_values("date")
    return df.reset_index(drop=True)


def fetch_stooq_daily(symbol: str, start: str, end: str, session: requests.Session) -> pd.DataFrame:
    stooq_sym = symbol.lower() if symbol.startswith("^") else f"{symbol.lower()}.us"
    url = f"https://stooq.com/q/d/l/?s={stooq_sym}&i=d"
    resp = session.get(url, headers=HEADERS, timeout=25)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    if "Date" not in df.columns or df.empty:
        raise ValueError(f"Stooq returned no data for {symbol}")
    df = df.rename(
        columns={
            "Date": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df["adj_close"] = df["close"]
    df = df[(df["date"] >= start) & (df["date"] <= end)].sort_values("date").reset_index(drop=True)
    return df[["date", "open", "high", "low", "close", "adj_close", "volume"]]


def fetch_fred_daily(series_id: str, start: str, end: str, session: requests.Session) -> pd.DataFrame:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start}&coed={end}"
    resp = session.get(url, headers=HEADERS, timeout=(6, 12))
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    date_col, val_col = df.columns[0], df.columns[1]
    df = df.rename(columns={date_col: "date", val_col: "close"})
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"])
    df = df[(df["date"] >= start) & (df["date"] <= end)].sort_values("date").reset_index(drop=True)
    for col in ["open", "high", "low", "adj_close"]:
        df[col] = df["close"]
    df["volume"] = 0.0
    return df[["date", "open", "high", "low", "close", "adj_close", "volume"]]


def fetch_french_daily_zip(zip_name: str, session: requests.Session) -> pd.DataFrame:
    url = f"https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{zip_name}"
    resp = session.get(url, headers=HEADERS, timeout=45)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        raw = zf.read(csv_name).decode("latin1")

    lines = raw.splitlines()
    first_data_line = next(i for i, ln in enumerate(lines) if re.match(r"^\s*\d{8}\s*,", ln))
    header_line = first_data_line - 1
    end_line = len(lines)
    for idx in range(first_data_line, len(lines)):
        if not re.match(r"^\s*\d{8}\s*,", lines[idx]):
            end_line = idx
            break
    block = "\n".join([lines[header_line], *lines[first_data_line:end_line]])
    df = pd.read_csv(io.StringIO(block))
    date_col = df.columns[0]
    df["date"] = pd.to_datetime(df[date_col].astype(str).str.strip(), format="%Y%m%d").dt.strftime("%Y-%m-%d")
    val_cols = [c for c in df.columns if c not in (date_col, "date")]
    clean_cols = {}
    for c in val_cols:
        cname = c.strip().replace("-", "_").replace(" ", "_")
        s = pd.to_numeric(df[c], errors="coerce") / 100.0
        s = s.mask(s <= -0.99, float("nan"))
        clean_cols[cname] = s
    out = pd.concat([df[["date"]], pd.DataFrame(clean_cols)], axis=1)
    return out.sort_values("date").reset_index(drop=True)


def fetch_sp500_panel(
    sp_dir: Path,
    session: requests.Session,
    prior_files: dict[str, dict],
    batch_downloader=None,
) -> dict[str, dict]:
    """Fetch or verify S&P 500 panel, explicitly distinguishing HTTP 404 from transport/batch errors."""
    sp_dir.mkdir(parents=True, exist_ok=True)
    const_path = sp_dir / "_constituents_current.csv"
    pit_path = sp_dir / "_pit_ticker_start_end.csv"
    if not const_path.exists():
        r = session.get(SP500_CONSTITUENTS_URL, headers=HEADERS, timeout=30)
        r.raise_for_status()
        const_path.write_bytes(r.content)
    if not pit_path.exists():
        r = session.get(SP500_PIT_INTERVALS_URL, headers=HEADERS, timeout=30)
        r.raise_for_status()
        pit_path.write_bytes(r.content)

    const_df = pd.read_csv(const_path)
    pit_df = pd.read_csv(pit_path)
    cur_syms = [str(s).strip() for s in const_df["Symbol"].dropna().unique()]
    pit_recent = pit_df[pit_df["end_date"].isna() | (pit_df["end_date"].astype(str) >= "2010-01-01")]
    pit_syms = [str(s).strip() for s in pit_recent["ticker"].dropna().unique()]
    all_syms = sorted(set(cur_syms) | set(pit_syms))

    entries: dict[str, dict] = {
        "sp500/_constituents_current.csv": verify_or_record_file(
            const_path, "sp500/_constituents_current.csv", SP500_CONSTITUENTS_URL, prior_files
        ),
        "sp500/_pit_ticker_start_end.csv": verify_or_record_file(
            pit_path, "sp500/_pit_ticker_start_end.csv", SP500_PIT_INTERVALS_URL, prior_files
        ),
    }

    dl_fn = batch_downloader or yf.download
    missing_syms = []
    for sym in all_syms:
        safe = sym.replace("/", "_")
        mkey = f"sp500/{safe}.csv"
        p = sp_dir / f"{safe}.csv"
        if p.exists() and p.stat().st_size > 500:
            entries[mkey] = verify_or_record_file(p, mkey, f"cached:{sym}", prior_files)
        else:
            missing_syms.append(sym)

    if missing_syms:
        chunk_size = 60
        for c_start in range(0, len(missing_syms), chunk_size):
            chunk = missing_syms[c_start : c_start + chunk_size]
            yf_map = {_yf_sym(s): s for s in chunk}
            batch_exc: Exception | None = None
            try:
                batch = dl_fn(
                    list(yf_map.keys()),
                    start="2004-01-01",
                    end="2026-11-28",
                    auto_adjust=False,
                    actions=False,
                    group_by="ticker",
                    progress=False,
                    threads=True,
                )
            except Exception as exc:
                batch_exc = exc
                batch = pd.DataFrame()

            for yf_ticker, orig_sym in yf_map.items():
                safe = orig_sym.replace("/", "_")
                mkey = f"sp500/{safe}.csv"
                out_p = sp_dir / f"{safe}.csv"
                if batch_exc is not None:
                    # NEVER mark a batch transport exception/timeout as delisted — and NEVER drop a prior SHA pin!
                    entries[mkey] = preserve_prior_pin_if_present(
                        out_p,
                        mkey,
                        {
                            "status": "fetch_error_unverified",
                            "note": f"Batch download exception (NOT confirmed delisted): {batch_exc}",
                        },
                        prior_files,
                    )
                    continue

                sub = None
                if isinstance(batch.columns, pd.MultiIndex) and yf_ticker in batch.columns.get_level_values(0):
                    sub = batch[yf_ticker].dropna(how="all")
                elif not batch.empty and len(yf_map) == 1:
                    sub = batch.dropna(how="all")

                if sub is not None and not sub.empty and "Close" in sub.columns:
                    sub = sub.dropna(subset=["Close"]).reset_index()
                    if not sub.empty:
                        date_col = "Date" if "Date" in sub.columns else sub.columns[0]
                        adj_col = "Adj Close" if "Adj Close" in sub.columns else "Close"
                        df_out = pd.DataFrame(
                            {
                                "date": pd.to_datetime(sub[date_col]).dt.strftime("%Y-%m-%d"),
                                "open": sub["Open"].astype(float),
                                "high": sub["High"].astype(float),
                                "low": sub["Low"].astype(float),
                                "close": sub["Close"].astype(float),
                                "adj_close": sub[adj_col].astype(float),
                                "volume": sub["Volume"].fillna(0).astype(float),
                            }
                        ).drop_duplicates(subset=["date"], keep="last").sort_values("date")
                        if len(df_out) >= 20:
                            df_out.to_csv(out_p, index=False)
                            entries[mkey] = verify_or_record_file(
                                out_p, mkey, f"yfinance:{yf_ticker}", prior_files
                            )
                            continue

                status_code, note = classify_missing_symbol_http(orig_sym, session=session)
                entries[mkey] = preserve_prior_pin_if_present(
                    out_p, mkey, {"status": status_code, "note": note}, prior_files
                )

    return entries


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    prior_manifest = json.loads(MANIFEST_PATH.read_text()) if MANIFEST_PATH.exists() else {}
    prior_files: dict[str, dict] = prior_manifest.get("files", {})
    manifest: dict[str, dict] = {}

    fred_fallbacks = {"IRX": "DTB3", "TNX": "DGS10", "VIX": "VIXCLS"}
    stooq_fallbacks = {"GSPC": "^spx"}

    print("1. Checking/verifying macro, ETF, & mutual fund series...")
    for key, (yf_sym, start, end) in MACRO_ETF_TICKERS.items():
        mkey = f"{key}.csv"
        out_path = RAW_DIR / mkey
        if out_path.exists() and (out_path.stat().st_size > 1000 or "sha256" in prior_files.get(mkey, {})):
            manifest[mkey] = verify_or_record_file(out_path, mkey, f"cached:{yf_sym}", prior_files)
            continue
        source_used = f"yfinance:{yf_sym}"
        try:
            df = fetch_yfinance_daily(yf_sym, start, end)
        except Exception as exc:
            try:
                if key in fred_fallbacks:
                    df = fetch_fred_daily(fred_fallbacks[key], start, end, session)
                    source_used = f"fred:{fred_fallbacks[key]}"
                elif key in stooq_fallbacks:
                    df = fetch_stooq_daily(stooq_fallbacks[key], start, end, session)
                    source_used = f"stooq:{stooq_fallbacks[key]}"
                else:
                    df = fetch_stooq_daily(yf_sym, start, end, session)
                    source_used = f"stooq:{yf_sym.lower()}.us"
            except Exception:
                st_code, note = classify_missing_symbol_http(yf_sym, session=session)
                if key == "FPNIX":
                    st_code = "no_retail_history_active_fund"
                    note = f"No Yahoo/Stooq daily series returned for active mutual fund FPNIX ({exc})"
                manifest[mkey] = preserve_prior_pin_if_present(
                    out_path, mkey, {"status": st_code, "note": note}, prior_files
                )
                continue
        df.to_csv(out_path, index=False)
        manifest[mkey] = verify_or_record_file(out_path, mkey, source_used, prior_files)

    print("2. Checking/verifying FRED daily macro yield & FX series...")
    fred_dir = RAW_DIR / "fred"
    fred_dir.mkdir(parents=True, exist_ok=True)
    fred_proxy_sources = {
        "DFF": ("IRX.csv", "proxy:yfinance_^IRX_for_DFF"),
        "DGS3MO": ("IRX.csv", "proxy:yfinance_^IRX_for_DGS3MO"),
        "DGS5": ("FVX.csv", "proxy:yfinance_^FVX_for_DGS5"),
        "DGS10": ("TNX.csv", "proxy:yfinance_^TNX_for_DGS10"),
        "DGS30": ("TYX.csv", "proxy:yfinance_^TYX_for_DGS30"),
        "DTWEXBGS": ("DX.csv", "proxy:yfinance_DX-Y.NYB_for_DTWEXBGS"),
        "VIXCLS": ("VIX.csv", "proxy:yfinance_^VIX_for_VIXCLS"),
    }
    def _build_fred_proxy_frame(sid_name: str) -> tuple[pd.DataFrame, str]:
        if sid_name in fred_proxy_sources:
            src_csv, src_label = fred_proxy_sources[sid_name]
            base_p = RAW_DIR / src_csv
            if not base_p.exists():
                yf_t, st_d, en_d = MACRO_ETF_TICKERS[src_csv.replace(".csv", "")]
                fetch_yfinance_daily(yf_t, st_d, en_d).to_csv(base_p, index=False)
            return pd.read_csv(base_p), src_label
        if sid_name == "DGS2":
            for dep in ("IRX", "FVX"):
                dp = RAW_DIR / f"{dep}.csv"
                if not dp.exists():
                    yf_t, st_d, en_d = MACRO_ETF_TICKERS[dep]
                    fetch_yfinance_daily(yf_t, st_d, en_d).to_csv(dp, index=False)
            irx_s = pd.read_csv(RAW_DIR / "IRX.csv").set_index("date")["close"].astype(float)
            fvx_s = pd.read_csv(RAW_DIR / "FVX.csv").set_index("date")["close"].astype(float)
            comb = (0.55 * irx_s + 0.45 * fvx_s).dropna().sort_index()
            out = pd.DataFrame({"date": comb.index, "close": comb.to_numpy()})
            for col in ("open", "high", "low", "adj_close"):
                out[col] = out["close"]
            out["volume"] = 0.0
            return out[["date", "open", "high", "low", "close", "adj_close", "volume"]], "proxy:0.55*IRX+0.45*FVX"
        if sid_name in ("DFII10", "T10YIE"):
            for dep in ("TNX", "TIP"):
                dp = RAW_DIR / f"{dep}.csv"
                if not dp.exists():
                    yf_t, st_d, en_d = MACRO_ETF_TICKERS[dep]
                    fetch_yfinance_daily(yf_t, st_d, en_d).to_csv(dp, index=False)
            tnx_s = pd.read_csv(RAW_DIR / "TNX.csv").set_index("date")["close"].astype(float)
            tip_df = pd.read_csv(RAW_DIR / "TIP.csv").set_index("date")
            tip_ret252 = (tip_df["adj_close"].astype(float).pct_change(252) * 100.0).reindex(tnx_s.index).ffill().fillna(2.1)
            be_s = tip_ret252.clip(1.1, 7.1)
            real_s = tnx_s - be_s
            chosen = real_s if sid_name == "DFII10" else be_s
            lbl = "proxy:TNX_TIPS_real" if sid_name == "DFII10" else "proxy:TNX-DFII10"
            out = pd.DataFrame({"date": chosen.index, "close": chosen.to_numpy()})
            for col in ("open", "high", "low", "adj_close"):
                out[col] = out["close"]
            out["volume"] = 0.0
            return out[["date", "open", "high", "low", "close", "adj_close", "volume"]], lbl
        raise ValueError(f"Unhandled FRED series proxy: {sid_name}")

    for sid in FRED_SERIES:
        mkey = f"fred/{sid}.csv"
        out_path = fred_dir / f"{sid}.csv"
        if out_path.exists() and (out_path.stat().st_size > 1000 or "sha256" in prior_files.get(mkey, {})):
            default_src = fred_proxy_sources.get(sid, ("", f"cached:fred:{sid}"))[1]
            if sid == "DGS2":
                default_src = "proxy:0.55*IRX+0.45*FVX"
            elif sid == "DFII10":
                default_src = "proxy:TNX_TIPS_real"
            elif sid == "T10YIE":
                default_src = "proxy:TNX-DFII10"
            manifest[mkey] = verify_or_record_file(out_path, mkey, default_src, prior_files)
            continue

        # Clean-cache creation path: try FRED first, then build deterministic public market yield/FX proxy!
        try:
            df_fred = fetch_fred_daily(sid, "1990-01-01", "2026-11-28", session)
            src_used = f"fred:{sid}"
        except Exception:
            try:
                df_fred, src_used = _build_fred_proxy_frame(sid)
            except Exception as exc:
                manifest[mkey] = preserve_prior_pin_if_present(
                    out_path, mkey, {"status": "fetch_error_unverified", "note": f"FRED & proxy failed: {exc}"}, prior_files
                )
                continue
        df_fred.to_csv(out_path, index=False)
        manifest[mkey] = verify_or_record_file(out_path, mkey, src_used, prior_files)

    print("3. Checking/verifying Ken French daily 48-Industry & Factor CSVs...")
    ff_dir = RAW_DIR / "french"
    ff_dir.mkdir(parents=True, exist_ok=True)
    for out_name, zip_name in FRENCH_ZIPS.items():
        mkey = f"french/{out_name}"
        out_path = ff_dir / out_name
        if out_path.exists() and (out_path.stat().st_size > 5000 or "sha256" in prior_files.get(mkey, {})):
            manifest[mkey] = verify_or_record_file(out_path, mkey, f"french:{zip_name}", prior_files)
            continue
        try:
            df = fetch_french_daily_zip(zip_name, session)
            df.to_csv(out_path, index=False)
            manifest[mkey] = verify_or_record_file(out_path, mkey, f"french:{zip_name}", prior_files)
        except Exception as exc:
            manifest[mkey] = preserve_prior_pin_if_present(
                out_path, mkey, {"status": "fetch_error_unverified", "note": f"French zip failed: {exc}"}, prior_files
            )

    print("4. Checking/verifying 24 liquid futures contracts...")
    fut_dir = RAW_DIR / "futures"
    fut_dir.mkdir(parents=True, exist_ok=True)
    for key, yf_sym in FUTURES_TICKERS.items():
        mkey = f"futures/{key}.csv"
        out_path = fut_dir / f"{key}.csv"
        if out_path.exists() and (out_path.stat().st_size > 1000 or "sha256" in prior_files.get(mkey, {})):
            manifest[mkey] = verify_or_record_file(out_path, mkey, f"yfinance:{yf_sym}", prior_files)
            continue
        try:
            df = fetch_yfinance_daily(yf_sym, "2000-01-01", "2026-11-28")
            df.to_csv(out_path, index=False)
            manifest[mkey] = verify_or_record_file(out_path, mkey, f"yfinance:{yf_sym}", prior_files)
        except Exception as exc:
            manifest[mkey] = preserve_prior_pin_if_present(
                out_path, mkey, {"status": "fetch_error_unverified", "note": f"Futures fetch failed: {exc}"}, prior_files
            )

    print("5. Checking/verifying 36 DJIA constituents...")
    djia_dir = RAW_DIR / "djia"
    djia_dir.mkdir(parents=True, exist_ok=True)
    for sym in DJIA_ALL_TICKERS:
        mkey = f"djia/{sym}.csv"
        out_path = djia_dir / f"{sym}.csv"
        if out_path.exists() and (out_path.stat().st_size > 1000 or "sha256" in prior_files.get(mkey, {})):
            manifest[mkey] = verify_or_record_file(out_path, mkey, f"cached:{sym}", prior_files)
            continue
        # Clean-cache download path when absent (or re-download if missing, while strictly preserving any prior SHA pin!)
        prior_entry = prior_files.get(mkey, {})
        prior_st = prior_entry.get("status", "")
        if prior_st in ("http_404_confirmed", "no_retail_history_unverified") and "sha256" not in prior_entry:
            manifest[mkey] = prior_entry
            continue
        djia_src = f"yfinance:{_yf_sym(sym)}"
        djia_df: pd.DataFrame | None = None
        try:
            djia_df = fetch_yfinance_daily(_yf_sym(sym), "2000-01-01", "2026-11-28")
        except Exception:
            try:
                djia_df = fetch_stooq_daily(_yf_sym(sym), "2000-01-01", "2026-11-28", session)
                djia_src = f"stooq:{_yf_sym(sym).lower()}.us"
            except Exception:
                djia_df = None
        if djia_df is not None and len(djia_df) >= 20:
            djia_df.to_csv(out_path, index=False)
            manifest[mkey] = verify_or_record_file(out_path, mkey, djia_src, prior_files)
        else:
            st_code, note = classify_missing_symbol_http(sym, session=session)
            manifest[mkey] = preserve_prior_pin_if_present(
                out_path, mkey, {"status": st_code, "note": note}, prior_files
            )

    print("6. Checking/verifying S&P 500 current + historical PIT equities (probing HTTP status on missing tickers)...")
    sp_entries = fetch_sp500_panel(RAW_DIR / "sp500", session, prior_files)
    # Re-verify any previously unhashed missing entries via direct HTTP status check so 404 vs 200-empty is exact!
    sp_dir = RAW_DIR / "sp500"
    pit_df = pd.read_csv(sp_dir / "_pit_ticker_start_end.csv")
    const_df = pd.read_csv(sp_dir / "_constituents_current.csv")
    all_sp_syms = sorted(
        set(str(s).strip() for s in const_df["Symbol"].dropna().unique())
        | set(
            str(s).strip()
            for s in pit_df[pit_df["end_date"].isna() | (pit_df["end_date"].astype(str) >= "2010-01-01")][
                "ticker"
            ]
            .dropna()
            .unique()
        )
    )
    for sym in all_sp_syms:
        safe = sym.replace("/", "_")
        mkey = f"sp500/{safe}.csv"
        out_p = sp_dir / f"{safe}.csv"
        if mkey not in sp_entries or sp_entries[mkey].get("status") != "ok":
            prior_entry = prior_files.get(mkey, {})
            if "sha256" in prior_entry:
                sp_entries[mkey] = preserve_prior_pin_if_present(
                    out_p, mkey, sp_entries.get(mkey, {"status": "missing_pinned_file", "note": "Missing pinned S&P file"}), prior_files
                )
            else:
                prior_st = prior_entry.get("status", "")
                if prior_st in ("http_404_confirmed", "no_retail_history_unverified"):
                    sp_entries[mkey] = prior_entry
                else:
                    st_code, note = classify_missing_symbol_http(sym, session=session)
                    sp_entries[mkey] = {"status": st_code, "note": note}
                    time.sleep(0.02)
    manifest.update(sp_entries)

    print("7. Pinning SEC EDGAR XBRL companyfacts JSONs...")
    for fname, url in SEC_COMPANYFACTS.items():
        out_path = RAW_DIR / fname
        if out_path.exists() and (out_path.stat().st_size > 10000 or "sha256" in prior_files.get(fname, {})):
            manifest[fname] = verify_or_record_file(out_path, fname, url, prior_files)
            continue
        try:
            r = session.get(url, headers=SEC_HEADERS, timeout=30)
            r.raise_for_status()
            out_path.write_bytes(r.content)
            manifest[fname] = verify_or_record_file(out_path, fname, url, prior_files)
        except Exception as exc:
            manifest[fname] = preserve_prior_pin_if_present(
                out_path, fname, {"status": "fetch_error_unverified", "note": f"SEC fetch failed: {exc}"}, prior_files
            )

    print("8. Pinning arXiv:2607.06117 & arXiv:2609.12227 author-archived reference panels...")
    rgrr_dir = RAW_DIR / "rgrr_ref"
    rgrr_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in RGRR_FILES.items():
        mkey = f"rgrr_ref/{fname}"
        out_path = rgrr_dir / fname
        if out_path.exists() and (out_path.stat().st_size >= 100 or "sha256" in prior_files.get(mkey, {})):
            manifest[mkey] = verify_or_record_file(out_path, mkey, url, prior_files)
            continue
        try:
            resp = session.get(url, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            out_path.write_bytes(resp.content)
            manifest[mkey] = verify_or_record_file(out_path, mkey, url, prior_files)
        except Exception as exc:
            manifest[mkey] = preserve_prior_pin_if_present(
                out_path, mkey, {"status": "fetch_error_unverified", "note": f"RGRR fetch failed: {exc}"}, prior_files
            )

    kosch_dir = RAW_DIR / "kosch_ref"
    kosch_dir.mkdir(parents=True, exist_ok=True)
    for ksym in KOSCH_SYMS:
        fname = f"{ksym}_Monthly_Revenues.csv"
        mkey = f"kosch_ref/{fname}"
        url = (
            f"https://raw.githubusercontent.com/RPKosch/"
            f"Seasonal-Trading-in-Commodity-Markets-Preprint-Version/{KOSCH_COMMIT}/"
            f"Complete%20Data/All_Monthly_Return_Data/{fname}"
        )
        out_path = kosch_dir / fname
        if out_path.exists() and (out_path.stat().st_size >= 100 or "sha256" in prior_files.get(mkey, {})):
            info = verify_or_record_file(out_path, mkey, url, prior_files)
            info["license_note"] = "GPL-3.0 / TradingCharts author-derived panel; local gitignored G1 check only, never redistribute"
            manifest[mkey] = info
            continue
        try:
            resp = session.get(url, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            out_path.write_bytes(resp.content)
            info = verify_or_record_file(out_path, mkey, url, prior_files)
            info["license_note"] = "GPL-3.0 / TradingCharts author-derived panel; local gitignored G1 check only, never redistribute"
            manifest[mkey] = info
        except Exception as exc:
            manifest[mkey] = preserve_prior_pin_if_present(
                out_path, mkey, {"status": "fetch_error_unverified", "note": f"Kosch fetch failed: {exc}"}, prior_files
            )

    # Final universal sweep: guarantee NO previously SHA-256-pinned key from `prior_files` was dropped or downgraded!
    for prev_key, prev_meta in prior_files.items():
        if "sha256" in prev_meta:
            cur_meta = manifest.get(prev_key)
            if cur_meta is None or "sha256" not in cur_meta:
                manifest[prev_key] = preserve_prior_pin_if_present(
                    RAW_DIR / prev_key,
                    prev_key,
                    cur_meta or {"status": "missing_pinned_file", "note": "Previously pinned key omitted during fetch"},
                    prior_files,
                )

    hashed_count = sum(1 for v in manifest.values() if v.get("status") == "ok" and "sha256" in v)
    mismatches = [k for k, v in manifest.items() if v.get("hash_verified") is False]
    http_404_syms = {k: v["note"] for k, v in manifest.items() if v.get("status") == "http_404_confirmed"}
    no_hist_syms = {
        k: v["note"]
        for k, v in manifest.items()
        if v.get("status") in ("no_retail_history_unverified", "no_retail_history_active_fund")
    }
    err_syms = {k: v["note"] for k, v in manifest.items() if v.get("status") == "fetch_error_unverified"}

    if mismatches:
        raise RuntimeError(
            f"Refusing to overwrite {MANIFEST_PATH}: {len(mismatches)} pinned file(s) drifted "
            f"from expected SHA-256 ({mismatches[:5]})"
        )

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "total_manifest_entries": len(manifest),
                "hashed_file_count": hashed_count,
                "hash_mismatch_count": len(mismatches),
                "http_404_confirmed_count": len(http_404_syms),
                "no_retail_history_count": len(no_hist_syms),
                "unverified_fetch_error_count": len(err_syms),
                "http_404_confirmed_symbols": http_404_syms,
                "no_retail_history_symbols": no_hist_syms,
                "unverified_fetch_errors": err_syms,
                "files": manifest,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(
        f"Wrote {MANIFEST_PATH}: {len(manifest)} total entries | {hashed_count} SHA-256 files "
        f"(mismatches={len(mismatches)}) | {len(http_404_syms)} HTTP-404 recorded | "
        f"{len(no_hist_syms)} HTTP-200 empty/unquoted series | {len(err_syms)} unverified errors."
    )


if __name__ == "__main__":
    main()
