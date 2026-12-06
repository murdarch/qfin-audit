"""Commercial DTN IQFeed individual futures contract roll mechanics & provenance verification.

Implements deterministic, zero-lookahead roll constructions for Lane D (`#13`, `#14`, `#15`) from
per-contract daily OHLCV/open-interest CSVs stored in private host storage (outside git and outside
`data/raw/`, so licensed DTN bars NEVER enter git or public redistribution bundles!):

1. **Paper #13 (`arXiv:2511.08571v1`, Singha et al. — COMEX Gold `GC`):**
   - Methodological Clarifications roll rule: continuous front-month CME Gold (`GC`) futures,
     rolled **two business days before First Notice Day (`FND`)**, with close-to-close futures total
     returns (`r_cc[t]` on the currently held active contract across `Close[t-1] -> Close[t]`, zero
     roll-gap jump injection) AND ratio-adjusted OHLC (`open`, `high`, `low`, `close`) + raw unadjusted
     close/volume for `ATR(14)`, EMA/momentum signals, and fill-time-aligned capacity checks.
   - Rulebook calendar proxy: **joint NYMEX/COMEX Chapter 7 Rule 706.C** (applicable via COMEX Gold
     Chapter 113 delivery procedures, with Chapter 113 establishing the `100` troy oz unit) sets First
     Notice Day to the **last business day of the calendar month preceding the delivery month** on active
     benchmark delivery months `G, J, M, Q, V, Z`. Explicitly qualified as an observed-bar / `BMonthEnd`
     calendar-formula proxy because historical vendor FND/LTD fields are blank and `BMonthEnd`/`BDay`
     at the right edge is not a certified historical CME holiday calendar.

2. **Paper #14 (`arXiv:2609.12227v1`, Kosch & Forsberg — 15-Commodity Delivery-Avoidance Seasonality):**
   - Conditional source-rule construction (§2.1.1 + pinned `ca66dc66` `Compute_Monthly_Returns.py`):
     for each commodity `i` and calendar month `M`, an eligible contract must:
       (a) carry nominal delivery month `>= observation_month + 2`,
       (b) contain observed price coverage through at least `14` calendar days after month-end
           (a **retrospective** coverage screen matching `ca66dc66`, NOT an unqualified Day-1 PIT screen), and
       (c) satisfy pinned `ca66dc66` `find_contract` average in-month daily volume `>= min_avg_volume` (`1,000` lots).
   - Preserves exact first/last observed monthly trading dates and clock-specific quote validity without
     deleting boundary rows:
     * `r_oc_month`: `(Close[last_trading_day_of_M] / Open[first_trading_day_of_M]) - 1.0` (`NaN` if either quote invalid),
     * `r_nmoc_month`: `(Close[last_trading_day_of_M] / Close[first_trading_day_of_M]) - 1.0` (`NaN` if either quote invalid).

3. **Paper #15 (`arXiv:2501.07135v1`, Li & Ferreira — Backward-Panama Network Momentum across 27/28 roots):**
   - Section 4.1 **backward Panama canal** backadjusted price series (`P_panama[t]`) constructed from
     individual contract closes using root-specific exchange lifecycle formulas (ICE Brent Rule M.1(b) `M - 2`
     last BD from Mar 2016 onward with M.1(b)(ii) Christmas/New-Year-predecessor step-back, and Rule M.1(a)
     BD immediately preceding 15th calendar day before `M` through Feb 2016; NYMEX WTI `25th - 3 BD` of `M - 1`;
     NYMEX NG `last BD of M - 1 - 2 BD`; ICE Coffee `KC` `7 BD` before 1st BD of `M`; ICE Cocoa `CC` `10 BD`
     before 6th BD of `M`; ICE Cotton `CT` `5 BD` before 1st BD of `M`; ICE FCOJ `OJ` 1st BD of `M`; ICE Sugar `SB`
     last BD of `M - 1`; 3rd Friday of `M` for cash-settled equity indices across canonical & vendor roots;
     CME Milk last BD of `M`; and CBOT/MGEX/COMEX/NYMEX prior-month-end FND/LTD formula for grains/metals/ULSD,
     explicitly qualified as observed-bar/weekday calendar proxies rather than certified historical exchange holiday tables).
   - Supports exchange reference multipliers `F_m` and daily FX conversion `E_{t,m}` (`EURUSD`), pricing
     every rebalance at its actual execution timestamp (`Close[t]` price & FX on `close_lag2` when trading `|X_{t-1} - X_{t-2}|`).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MONTH_CODE_TO_INT: dict[str, int] = {
    "F": 1,
    "G": 2,
    "H": 3,
    "J": 4,
    "K": 5,
    "M": 6,
    "N": 7,
    "Q": 8,
    "U": 9,
    "V": 10,
    "X": 11,
    "Z": 12,
}

# Standard COMEX Gold benchmark active delivery months (Feb, Apr, Jun, Aug, Oct, Dec):
COMEX_GC_BENCHMARK_MONTHS: frozenset[int] = frozenset({2, 4, 6, 8, 10, 12})

# Authoritative exchange contract multipliers (`F_m`, local currency per 1.0 quoted price unit)
# and quote currencies for Li & Ferreira (2025) Table 5 contracts:
AUTHORITATIVE_CONTRACT_SPECS: dict[str, tuple[float, str, str]] = {
    # Ags (14) — note US grain/soy/rice/cocoa/coffee/sugar/cotton/OJ quote units on CME/ICE:
    "BO": (600.0, "USD", "CBOT Soybean Oil (cents/lb -> $600 per 1.00 cent; $60,000 per $1/lb)"),
    "ZL": (600.0, "USD", "CBOT Soybean Oil"),
    "SM": (100.0, "USD", "CBOT Soybean Meal ($/short ton x 100 tons)"),
    "ZM": (100.0, "USD", "CBOT Soybean Meal"),
    "SB": (1120.0, "USD", "ICE Sugar #11 (cents/lb x 112,000 lbs -> $1,120 per 1.00 cent)"),
    "RR": (2000.0, "USD", "CBOT Rough Rice ($/cwt x 2,000 cwt)"),
    "ZR": (2000.0, "USD", "CBOT Rough Rice"),
    "O": (50.0, "USD", "CBOT Oats (cents/bu x 5,000 bu -> $50 per 1.00 cent)"),
    "ZO": (50.0, "USD", "CBOT Oats"),
    "MW": (50.0, "USD", "MGEX Hard Red Spring Wheat (cents/bu x 5,000 bu -> $50 per 1.00 cent)"),
    "KW": (50.0, "USD", "KCBT HRW Wheat (cents/bu x 5,000 bu -> $50 per 1.00 cent)"),
    "KE": (50.0, "USD", "KCBT HRW Wheat"),
    "KC": (375.0, "USD", "ICE Coffee C (cents/lb x 37,500 lbs -> $375 per 1.00 cent)"),
    "JO": (150.0, "USD", "ICE FCOJ-A Orange Juice (cents/lb x 15,000 lbs -> $150 per 1.00 cent)"),
    "OJ": (150.0, "USD", "ICE FCOJ-A Orange Juice"),
    "W": (50.0, "USD", "CBOT Soft Red Winter Wheat (cents/bu x 5,000 bu -> $50 per 1.00 cent)"),
    "ZW": (50.0, "USD", "CBOT Soft Red Winter Wheat"),
    "C": (50.0, "USD", "CBOT Corn (cents/bu x 5,000 bu -> $50 per 1.00 cent)"),
    "ZC": (50.0, "USD", "CBOT Corn"),
    "CC": (10.0, "USD", "ICE Cocoa ($/metric ton x 10 metric tons)"),
    "DA": (2000.0, "USD", "CME Class III Milk ($/cwt x 2,000 cwt)"),
    "DC": (2000.0, "USD", "CME Class III Milk"),
    "CT": (500.0, "USD", "ICE Cotton #2 (cents/lb x 50,000 lbs -> $500 per 1.00 cent)"),
    # Energy (3):
    "CL": (1000.0, "USD", "NYMEX WTI Light Sweet Crude Oil ($/bbl x 1,000 bbl)"),
    "QCL": (1000.0, "USD", "NYMEX WTI Light Sweet Crude Oil"),
    "CO": (1000.0, "USD", "ICE Brent Crude Oil ($/bbl x 1,000 bbl)"),
    "EB": (1000.0, "USD", "ICE Brent Crude Oil"),
    "BZ": (1000.0, "USD", "NYMEX Brent Crude Oil Last Day Financial ($/bbl x 1,000 bbl)"),
    "QBZ": (1000.0, "USD", "NYMEX Brent Crude Oil"),
    "NG": (10000.0, "USD", "NYMEX Henry Hub Natural Gas ($/MMBtu x 10,000 MMBtu)"),
    "QNG": (10000.0, "USD", "NYMEX Henry Hub Natural Gas"),
    # Equity Indices (6 — HKFE HSI unavailable on DTN):
    "CF": (10.0, "EUR", "Euronext CAC 40 Index Future (EUR 10 x index point)"),
    "MT": (10.0, "EUR", "Euronext CAC 40 Index Future (EUR 10 x index point)"),
    "NQ": (20.0, "USD", "CME E-mini Nasdaq-100 Index Future ($20 x index point)"),
    "VG": (10.0, "EUR", "Eurex EURO STOXX 50 Index Future FESX (authoritative EUR 10 x index point)"),
    "EX": (10.0, "EUR", "Eurex EURO STOXX 50 Index Future FESX (authoritative EUR 10 x index point)"),
    "GX": (25.0, "EUR", "Eurex DAX Index Future FDAX (EUR 25 x index point)"),
    "ES": (50.0, "USD", "CME E-mini S&P 500 Index Future ($50 x index point)"),
    # Metals (5):
    "PA": (100.0, "USD", "NYMEX Palladium ($/troy oz x 100 oz)"),
    "QPA": (100.0, "USD", "NYMEX Palladium"),
    "PL": (50.0, "USD", "NYMEX Platinum ($/troy oz x 50 oz)"),
    "QPL": (50.0, "USD", "NYMEX Platinum"),
    "HG": (25000.0, "USD", "COMEX Copper ($/lb x 25,000 lbs; auto-detected if quoted in cents/lb)"),
    "QHG": (25000.0, "USD", "COMEX Copper"),
    "SI": (5000.0, "USD", "COMEX Silver ($/troy oz x 5,000 oz)"),
    "QSI": (5000.0, "USD", "COMEX Silver"),
    "GC": (100.0, "USD", "COMEX Gold 100 Troy Ounces ($/troy oz x 100 oz)"),
    "QGC": (100.0, "USD", "COMEX Gold 100 Troy Ounces"),
}


@dataclass(frozen=True)
class ContractSeries:
    """Single futures delivery contract history with parsed delivery year/month and optional exchange dates."""

    root: str
    symbol: str
    expiry_year: int
    expiry_month: int
    df: pd.DataFrame  # DatetimeIndex `date`; columns: open, high, low, close, volume, open_interest
    expiration_date: pd.Timestamp | None = None
    first_notice_date: pd.Timestamp | None = None

    @property
    def ym_int(self) -> int:
        return self.expiry_year * 12 + self.expiry_month


def parse_contract_symbol_ym(symbol: str) -> tuple[str, int, int]:
    """Parse IQFeed / standard futures contract symbol (e.g. `QGCG24`, `ESZ05`, `@ESH26`, `GCG2024`)
    into `(root, expiry_year, expiry_month)`."""
    clean = symbol.strip().lstrip("@")
    m4 = re.match(r"^([A-Z0-9]+?)([FGHJKMNQUVXZ])(\d{4})$", clean)
    if m4:
        root, mcode, y4 = m4.group(1), m4.group(2), int(m4.group(3))
        return root, y4, MONTH_CODE_TO_INT[mcode]
    m2 = re.match(r"^([A-Z0-9]+?)([FGHJKMNQUVXZ])(\d{2})$", clean)
    if m2:
        root, mcode, y2 = m2.group(1), m2.group(2), int(m2.group(3))
        year = (2000 + y2) if y2 <= 79 else (1900 + y2)
        return root, year, MONTH_CODE_TO_INT[mcode]
    raise ValueError(f"Cannot parse futures contract expiry year/month from symbol: {symbol!r}")


def sha256_bytes_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_dtn_archive_manifest(dtn_root: Path, sha256sums_file: Path | None = None) -> dict[str, object]:
    """Verify every file inside a private extracted DTN archive against `SHA256SUMS` before any ingestion."""
    sums_path = sha256sums_file if sha256sums_file is not None else (dtn_root / "SHA256SUMS")
    if not sums_path.exists():
        raise RuntimeError(f"Missing required SHA256SUMS manifest in private DTN root: {sums_path}")

    expected: dict[str, str] = {}
    for raw_line in sums_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise RuntimeError(f"Malformed SHA256SUMS line in {sums_path}: {raw_line!r}")
        digest, rel = parts[0].strip().lower(), parts[1].strip().lstrip("*").lstrip("./")
        expected[rel] = digest

    if not expected:
        raise RuntimeError(f"Empty SHA256SUMS manifest at {sums_path}")

    missing: list[str] = []
    mismatched: list[str] = []
    for rel, exp_sha in sorted(expected.items()):
        fp = dtn_root / rel
        if not fp.exists():
            missing.append(rel)
            continue
        obs_sha = sha256_bytes_of_file(fp)
        if obs_sha != exp_sha:
            mismatched.append(rel)

    extra_files: list[str] = []
    sums_rel = sums_path.resolve().relative_to(dtn_root.resolve()).as_posix() if sums_path.resolve().is_relative_to(dtn_root.resolve()) else ""
    for disk_f in sorted(dtn_root.rglob("*")):
        if not disk_f.is_file():
            continue
        rel_d = disk_f.resolve().relative_to(dtn_root.resolve()).as_posix()
        if rel_d == sums_rel:
            continue
        if rel_d not in expected:
            extra_files.append(rel_d)

    if missing or mismatched or extra_files:
        raise RuntimeError(
            f"Private DTN archive integrity failure in {dtn_root}: "
            f"missing={len(missing)}, mismatched={len(mismatched)}, unpinned_extra={len(extra_files)}"
        )
    return {
        "verified_file_count": len(expected),
        "missing_count": 0,
        "mismatch_count": 0,
        "unpinned_extra_count": 0,
    }


def _last_bday_of_ym(year: int, month: int, trading_calendar: pd.DatetimeIndex | None = None) -> pd.Timestamp:
    """Return deterministic weekday last business day (`BMonthEnd`) of `(year, month)`, independent of observed
    archive rows (`trading_calendar` retained for API compatibility only) so future archive rows or quote gaps
    never rewrite historical lifecycle anchors ( R1-D)."""
    _ = trading_calendar
    return pd.Timestamp(pd.Timestamp(year=year, month=month, day=1) + pd.offsets.BMonthEnd(0))


def _nth_bday_of_ym(
    year: int,
    month: int,
    zero_based_idx: int,
    trading_calendar: pd.DatetimeIndex | None = None,
) -> pd.Timestamp:
    """Return deterministic `(zero_based_idx + 1)`-th weekday business day of `(year, month)`, independent of
    archive contents so lifecycle schedules remain strictly prefix-invariant ( R1-D)."""
    _ = trading_calendar
    d1 = pd.Timestamp(year=year, month=month, day=1)
    bdays = pd.bdate_range(d1, d1 + pd.offsets.MonthEnd(0))
    return pd.Timestamp(bdays[min(zero_based_idx, len(bdays) - 1)])


def _bday_on_or_before(target_dt: pd.Timestamp, trading_calendar: pd.DatetimeIndex | None = None) -> pd.Timestamp:
    """Return `target_dt` if it is a weekday business day, otherwise the immediately preceding weekday (`<= target_dt`)."""
    _ = trading_calendar
    return pd.Timestamp(target_dt) if target_dt.day_of_week < 5 else pd.Timestamp(target_dt - pd.offsets.BDay(1))


def _preceding_bday_strictly_before(
    target_dt: pd.Timestamp,
    trading_calendar: pd.DatetimeIndex | None = None,
) -> pd.Timestamp:
    """Return the weekday business day strictly preceding `target_dt` (`< target_dt`)."""
    _ = trading_calendar
    return pd.Timestamp(target_dt - pd.offsets.BDay(1))


def compute_comex_gc_first_notice_date(
    expiry_year: int,
    expiry_month: int,
    trading_calendar: pd.DatetimeIndex | None = None,
) -> pd.Timestamp:
    """Rulebook-formula pre-delivery-month First Notice Day proxy (`last business day of the calendar month
    preceding the delivery month`, per **joint NYMEX/COMEX Chapter 7 Rule 706.C**, applicable through COMEX
    Gold Chapter 113 delivery procedures; Chapter 113 establishes the `100` troy oz contract unit).

    Explicit calendar qualification: uses archive-independent deterministic weekday `BMonthEnd` arithmetic so
    arbitrary quote gaps or future archive rows never rewrite historical FND anchors (`BMonthEnd`/`BDay` is a
    weekday calendar-formula proxy, not a certified historical CME holiday calendar).
    """
    if expiry_month == 1:
        prev_y, prev_m = expiry_year - 1, 12
    else:
        prev_y, prev_m = expiry_year, expiry_month - 1
    return _last_bday_of_ym(prev_y, prev_m, trading_calendar)


def _subtract_bdays_on_calendar(
    anchor: pd.Timestamp,
    n_bdays: int,
    trading_calendar: pd.DatetimeIndex | None = None,
) -> pd.Timestamp:
    """Subtract `n_bdays` deterministic weekday business days (`BDay`) from `anchor`, independent of archive
    bars so roll cutoffs remain strictly prefix-invariant ( R1-D)."""
    _ = trading_calendar
    if n_bdays <= 0:
        return pd.Timestamp(anchor)
    return pd.Timestamp(anchor - pd.offsets.BDay(n_bdays))


def compute_comex_gc_roll_date_2bd_before_fnd(
    fnd: pd.Timestamp,
    trading_calendar: pd.DatetimeIndex | None = None,
) -> pd.Timestamp:
    """Singha et al. (2025) Methodological Clarifications: roll **two business days before First Notice Day**
    (evaluated under our disclosed NYMEX/COMEX Rule 706.C weekday calendar-formula FND proxy when historical FND metadata is blank)."""
    return _subtract_bdays_on_calendar(fnd, 2, trading_calendar)


CASH_SETTLED_THIRD_FRIDAY_INDEX_ROOTS: frozenset[str] = frozenset(
    {"ES", "NQ", "CAC40", "CF", "MT", "FCE", "FESX", "VG", "EX", "ESX", "FDAX", "GX", "XG", "DAX", "HI", "HSI"}
)
CASH_SETTLED_MONTH_END_ROOTS: frozenset[str] = frozenset({"DA", "DC"})
ICE_BRENT_ROOTS: frozenset[str] = frozenset({"BZ", "CO", "EB", "BRN"})
NYMEX_WTI_ROOTS: frozenset[str] = frozenset({"CL", "QCL"})
NYMEX_NG_ROOTS: frozenset[str] = frozenset({"NG", "QNG"})
NYMEX_HO_ROOTS: frozenset[str] = frozenset({"HO", "QHO"})
ICE_COFFEE_ROOTS: frozenset[str] = frozenset({"KC"})
ICE_COCOA_ROOTS: frozenset[str] = frozenset({"CC"})
ICE_COTTON_ROOTS: frozenset[str] = frozenset({"CT"})
ICE_FCOJ_ROOTS: frozenset[str] = frozenset({"OJ", "JO"})
ICE_SUGAR_ROOTS: frozenset[str] = frozenset({"SB"})
CME_LEAN_HOGS_ROOTS: frozenset[str] = frozenset({"HE"})


def compute_contract_lifecycle_anchor_date(
    root: str,
    expiry_year: int,
    expiry_month: int,
    trading_calendar: pd.DatetimeIndex,
) -> pd.Timestamp:
    """Deterministic root-specific exchange expiry / First-Notice lifecycle ceiling ( R1),
    never peeking at arbitrary future CSV truncation dates (qualified as observed-bar / weekday calendar-formula proxies
    rather than certified historical exchange holiday tables):
    - Cash-settled equity indices (`ES`, `NQ`, `CAC40`/`CF`/`MT`/`FCE`, `FESX`/`VG`/`EX`/`ESX`, `FDAX`/`GX`/`XG`/`DAX`, `HI`/`HSI`):
      3rd Friday of `expiry_month` (Eurex/CME/Euronext quarterly/monthly index specification).
    - CME Class III Milk (`DA`, `DC`): last business day of `expiry_month`.
    - ICE Brent Crude (`BZ`, `CO`, `EB`, `BRN`):
      * From March 2016 contract (`2016-03`) onward (ICE Futures Europe Rule M.1(b), Circular 15/235 Att. 1):
        last business day of the **second month preceding** the delivery month (`M - 2`), with explicit **Rule M.1(b)(ii)**
        exception: if that day would be the business day immediately preceding Christmas Day (`Dec 25`) or New Year's Day
        (`Jan 1`), trading ceases on the **next preceding business day** (e.g., `Feb 2017` -> `2016-12-29`).
      * Through February 2016 (`<= 2016-02`, ICE Rule M.1(a), Circular 13/165 Att. 1):
        the business day **immediately preceding** either (i) the `15th` calendar day before the first calendar day of the
        contract month if such `15th` day is a business day, or (ii) if not a business day, the next preceding business day
        (e.g., `Jan 2016` -> `2015-12-16`; `Feb 2016` -> `2016-01-14`).
    - NYMEX WTI Light Sweet Crude (`CL`, `QCL`): 3 business days prior to the 25th calendar day of `M - 1`
      (if the 25th is not a business day, 3 business days prior to the business day immediately preceding the 25th).
    - NYMEX Henry Hub Natural Gas (`NG`, `QNG`): 3 business days prior to the 1st of `M` (`last BD of M - 1 minus 2 BD`).
    - Product-specific ICE Futures U.S. Softs First Notice / Last Trade rules:
      * Coffee "C" (`KC`): **7 business days** prior to the **1st business day** of `expiry_month`.
      * Cocoa (`CC`): **10 business days** prior to the **6th business day** (First Delivery Day) of `expiry_month`.
      * Cotton No. 2 (`CT`): **5 business days** prior to the **1st business day** of `expiry_month`.
      * FCOJ-A Orange Juice (`OJ`, `JO`): **1st business day** of `expiry_month`.
      * Sugar No. 11 (`SB`): Last Trading Day = **last business day** of `M - 1`.
    - CME Lean Hogs (`HE`): cash-settled on **10th business day** of `expiry_month`.
    - CBOT/KCBT/MGEX Grains & Oilseeds (`ZC, ZW, KE, MW, ZO, ZS, ZM, ZL, ZR`), COMEX/NYMEX Metals (`GC, SI, HG, PL, PA`),
      NYMEX ULSD (`HO`), & CME Live Cattle (`LE` pre-delivery ceiling): last business day of `M - 1` (Rule 706.C / CBOT FND proxy).
    """
    r = root.strip().lstrip("@").upper()
    cal_sorted = trading_calendar.sort_values() if len(trading_calendar) > 0 else trading_calendar
    ym = expiry_year * 12 + expiry_month

    if r in CASH_SETTLED_THIRD_FRIDAY_INDEX_ROOTS:
        d1 = pd.Timestamp(year=expiry_year, month=expiry_month, day=1)
        fridays = pd.date_range(d1, d1 + pd.offsets.MonthEnd(0), freq="W-FRI")
        return pd.Timestamp(fridays[2]) if len(fridays) >= 3 else _last_bday_of_ym(expiry_year, expiry_month, cal_sorted)

    if r in CASH_SETTLED_MONTH_END_ROOTS:
        return _last_bday_of_ym(expiry_year, expiry_month, cal_sorted)

    if r in ICE_BRENT_ROOTS:
        if ym >= 2016 * 12 + 3:
            if expiry_month <= 2:
                m2_y, m2_m = expiry_year - 1, expiry_month + 10
            else:
                m2_y, m2_m = expiry_year, expiry_month - 2
            cand = _last_bday_of_ym(m2_y, m2_m, cal_sorted)
            if m2_m == 12:
                bd_before_xmas = _preceding_bday_strictly_before(pd.Timestamp(year=m2_y, month=12, day=25), cal_sorted)
                bd_before_nyd = _preceding_bday_strictly_before(pd.Timestamp(year=m2_y + 1, month=1, day=1), cal_sorted)
                if cand == bd_before_xmas or cand == bd_before_nyd:
                    cand = _preceding_bday_strictly_before(cand, cal_sorted)
            return cand

        # ICE Rule M.1(a) (contracts through Feb 2016): Business Day immediately preceding
        # (15th calendar day before 1st of M if BD, else next preceding BD):
        first_of_m = pd.Timestamp(year=expiry_year, month=expiry_month, day=1)
        d15_before = first_of_m - pd.Timedelta(days=15)
        ref_bd = _bday_on_or_before(d15_before, cal_sorted)
        return _preceding_bday_strictly_before(ref_bd, cal_sorted)

    if r in NYMEX_WTI_ROOTS:
        prev_y, prev_m = (expiry_year - 1, 12) if expiry_month == 1 else (expiry_year, expiry_month - 1)
        d25 = pd.Timestamp(year=prev_y, month=prev_m, day=25)
        if d25.day_of_week < 5:
            return _subtract_bdays_on_calendar(d25, 3, cal_sorted)
        b_prev = pd.Timestamp(d25 - pd.offsets.BDay(1))
        return _subtract_bdays_on_calendar(b_prev, 3, cal_sorted)

    if r in NYMEX_NG_ROOTS:
        last_prev = compute_comex_gc_first_notice_date(expiry_year, expiry_month, cal_sorted)
        return _subtract_bdays_on_calendar(last_prev, 2, cal_sorted)

    if r in ICE_COFFEE_ROOTS:
        first_bd = _nth_bday_of_ym(expiry_year, expiry_month, 0, cal_sorted)
        return _subtract_bdays_on_calendar(first_bd, 7, cal_sorted)

    if r in ICE_COCOA_ROOTS:
        sixth_bd = _nth_bday_of_ym(expiry_year, expiry_month, 5, cal_sorted)
        return _subtract_bdays_on_calendar(sixth_bd, 10, cal_sorted)

    if r in ICE_COTTON_ROOTS:
        first_bd = _nth_bday_of_ym(expiry_year, expiry_month, 0, cal_sorted)
        return _subtract_bdays_on_calendar(first_bd, 5, cal_sorted)

    if r in ICE_FCOJ_ROOTS:
        return _nth_bday_of_ym(expiry_year, expiry_month, 0, cal_sorted)

    if r in ICE_SUGAR_ROOTS:
        return compute_comex_gc_first_notice_date(expiry_year, expiry_month, cal_sorted)

    if r in CME_LEAN_HOGS_ROOTS:
        return _nth_bday_of_ym(expiry_year, expiry_month, 9, cal_sorted)

    return compute_comex_gc_first_notice_date(expiry_year, expiry_month, cal_sorted)


def build_cme_gold_fnd_rolled_series(
    contracts: list[ContractSeries],
    benchmark_months_only: bool = True,
    start_date: str = "2004-01-01",
    end_date: str = "2026-11-30",
    roll_bdays_before_fnd: int = 2,
) -> dict[str, object]:
    """Construct COMEX Gold (`GC`) continuous front-month series rolled `roll_bdays_before_fnd` (default `2`)
    business days before First Notice Day with:
    1. Held-contract close-to-close / open-to-close / close-to-open percentage returns (`r_cc`, `r_co`, `r_oc`)
       free of roll-price-jump distortion (`on day t after roll at Close[t-1], r_cc[t] = C_new[t] / C_new[t-1] - 1`),
    2. Ratio-adjusted true OHLC (`open`, `high`, `low`, `close`) + raw unadjusted active `raw_close`, `volume`, and
       `Close[t-1]` fill-aligned contract price/ADV columns so `ATR(14)`, EMA/momentum features, roll-offset sensitivities
       (`roll_bdays_before_fnd=5`), and execution-time capacity checks preserve full OHLCV fidelity ( R6 & R10).
    """
    elig = [
        c
        for c in contracts
        if (not benchmark_months_only or c.expiry_month in COMEX_GC_BENCHMARK_MONTHS) and len(c.df) > 0
    ]
    if not elig:
        raise ValueError("No eligible COMEX GC contracts supplied to build_cme_gold_fnd_rolled_series")
    elig = sorted(elig, key=lambda c: (c.expiry_year, c.expiry_month, c.symbol))

    all_dates = sorted({ts for c in elig for ts in c.df.index})
    cal = pd.DatetimeIndex(all_dates).sort_values()
    cal = cal[(cal >= pd.Timestamp(start_date)) & (cal <= pd.Timestamp(end_date))]
    if len(cal) < 2:
        raise ValueError("Insufficient trading dates in COMEX GC contract set")

    roll_cutoffs: list[tuple[ContractSeries, pd.Timestamp, pd.Timestamp]] = []
    for c in elig:
        fnd = (
            c.first_notice_date
            if c.first_notice_date is not None
            else compute_comex_gc_first_notice_date(c.expiry_year, c.expiry_month, cal)
        )
        roll_dt = _subtract_bdays_on_calendar(fnd, roll_bdays_before_fnd, cal)
        roll_cutoffs.append((c, fnd, roll_dt))

    held_after_close: list[ContractSeries] = []
    valid_dates: list[pd.Timestamp] = []
    current_contract: ContractSeries | None = None
    current_roll_dt: pd.Timestamp | None = None
    unquoted_roll_deferrals = 0

    for dt in cal:
        if current_contract is not None and current_roll_dt is not None and dt < current_roll_dt:
            if dt in current_contract.df.index and np.isfinite(current_contract.df.loc[dt, "close"]) and current_contract.df.loc[dt, "close"] > 0:
                valid_dates.append(dt)
                held_after_close.append(current_contract)
            continue

        # Quote-supported roll guard:
        # An already-held outgoing contract CANNOT be rolled at `Close[dt]` unless `current_contract` itself prints a
        # finite positive `Close[dt]`. Notice ( R1/4): inspecting `current_contract.df.loc[dt:end_date]`
        # to distinguish temporary holiday-stub deferrals (`QGCZ04` on `2004-11-29` vs `QGCG05`) from permanent archive
        # truncation is a **retrospective archive-availability classification** over `[start_date, end_date]` (not a
        # prefix-invariant causal decision, unlike the weekday calendar FND formula itself). If `current_contract` never
        # prints again in `[dt, end_date]`, emit `dt` on `current_contract` as an explicit `unavailable` (`NaN`) bar first
        # before advancing to the successor on subsequent sessions, and preserve `NaN` across adjusted OHLCV and consumers!
        if current_contract is not None:
            has_out_today = (
                dt in current_contract.df.index
                and np.isfinite(current_contract.df.loc[dt, "close"])
                and float(current_contract.df.loc[dt, "close"]) > 0.0
            )
            if not has_out_today:
                later_out = current_contract.df.loc[dt : pd.Timestamp(end_date), "close"]
                has_later_out = bool((later_out.notna() & np.isfinite(later_out) & (later_out > 0.0)).any())
                if has_later_out:
                    unquoted_roll_deferrals += 1
                    continue

        min_ym = (current_contract.ym_int + 1) if current_contract is not None else -1
        chosen: ContractSeries | None = None
        chosen_r_dt: pd.Timestamp | None = None
        for c, _fnd, r_dt in roll_cutoffs:
            if c.ym_int < min_ym:
                continue
            if dt < r_dt and dt in c.df.index and np.isfinite(c.df.loc[dt, "close"]) and c.df.loc[dt, "close"] > 0:
                vol_t = float(c.df.loc[dt].get("volume", 0.0))
                oi_t = float(c.df.loc[dt].get("open_interest", 0.0))
                if (np.isfinite(vol_t) and vol_t > 0.0) or (np.isfinite(oi_t) and oi_t > 0.0):
                    chosen = c
                    chosen_r_dt = r_dt
                    break
        if chosen is None:
            for c, _fnd, r_dt in roll_cutoffs:
                if c.ym_int < min_ym:
                    continue
                if dt < r_dt and dt in c.df.index and np.isfinite(c.df.loc[dt, "close"]) and c.df.loc[dt, "close"] > 0:
                    chosen = c
                    chosen_r_dt = r_dt
                    break
        if chosen is not None and chosen_r_dt is not None:
            current_contract = chosen
            current_roll_dt = chosen_r_dt
            valid_dates.append(dt)
            held_after_close.append(chosen)

    idx = pd.DatetimeIndex(valid_dates, name="date")
    n = len(idx)
    if n < 2:
        raise RuntimeError("Fewer than 2 valid rolled GC dates constructed")

    earned_contracts: list[ContractSeries] = [held_after_close[0]] + held_after_close[:-1]

    raw_o = np.zeros(n, dtype=float)
    raw_h = np.zeros(n, dtype=float)
    raw_l = np.zeros(n, dtype=float)
    raw_c = np.zeros(n, dtype=float)
    vol_arr = np.zeros(n, dtype=float)
    fill_c_prev = np.full(n, np.nan, dtype=float)
    fill_adv20_prev = np.full(n, np.nan, dtype=float)
    out_c_prev = np.full(n, np.nan, dtype=float)
    out_adv20_prev = np.full(n, np.nan, dtype=float)
    roll_at_prev = np.zeros(n, dtype=bool)
    r_cc = np.zeros(n, dtype=float)
    r_co = np.zeros(n, dtype=float)
    r_oc = np.zeros(n, dtype=float)
    dp_held = np.zeros(n, dtype=float)
    roll_count = 0
    unquoted_outgoing_roll_count = 0
    syms_earned: list[str] = []

    def _contract_adv20_at(c_obj: ContractSeries, asof_dt: pd.Timestamp) -> float:
        if "volume" not in c_obj.df.columns:
            return np.nan
        v_hist = c_obj.df.loc[:asof_dt, "volume"].dropna()
        v_tail = v_hist.iloc[-20:]
        return float(v_tail.mean()) if len(v_tail) >= 5 else np.nan

    for i in range(n):
        dt = idx[i]
        c_earn = earned_contracts[i]
        syms_earned.append(c_earn.symbol)
        has_earn_today = (
            dt in c_earn.df.index
            and np.isfinite(c_earn.df.loc[dt, "close"])
            and float(c_earn.df.loc[dt, "close"]) > 0.0
        )
        if not has_earn_today:
            # Earned contract permanently stopped printing before `dt`: NEVER copy an earlier day's
            # close into `dt`! Mark return/OHLC/fill fields on `dt` as `NaN` (`unavailable`) if no quote exists.
            raw_o[i] = raw_h[i] = raw_l[i] = raw_c[i] = np.nan
            vol_arr[i] = np.nan
            if i > 0:
                prev_dt = idx[i - 1]
                is_roll = earned_contracts[i].symbol != earned_contracts[i - 1].symbol
                roll_at_prev[i] = is_roll
                if is_roll:
                    roll_count += 1
                    c_out = earned_contracts[i - 1]
                    if prev_dt in c_out.df.index and np.isfinite(c_out.df.loc[prev_dt, "close"]) and c_out.df.loc[prev_dt, "close"] > 0:
                        out_c_prev[i] = float(c_out.df.loc[prev_dt, "close"])
                        out_adv20_prev[i] = _contract_adv20_at(c_out, prev_dt)
                    else:
                        unquoted_outgoing_roll_count += 1
                r_cc[i] = r_co[i] = r_oc[i] = dp_held[i] = np.nan
            continue

        row = c_earn.df.loc[dt]
        o_t = float(row["open"]) if np.isfinite(row["open"]) and row["open"] > 0 else float(row["close"])
        h_t = float(row["high"]) if np.isfinite(row["high"]) and row["high"] > 0 else max(o_t, float(row["close"]))
        l_t = float(row["low"]) if np.isfinite(row["low"]) and row["low"] > 0 else min(o_t, float(row["close"]))
        c_t = float(row["close"])
        raw_o[i], raw_h[i], raw_l[i], raw_c[i] = o_t, h_t, l_t, c_t
        vol_arr[i] = float(row.get("volume", 0.0)) if np.isfinite(row.get("volume", 0.0)) else 0.0
        fill_c_prev[i] = c_t

        if i > 0:
            prev_dt = idx[i - 1]
            is_roll = earned_contracts[i].symbol != earned_contracts[i - 1].symbol
            roll_at_prev[i] = is_roll
            if is_roll:
                roll_count += 1
                c_out = earned_contracts[i - 1]
                # Require an OBSERVED positive outgoing close on `prev_dt`: NEVER certify a stale
                # last-prior close as an exact `Close[t-1]` outgoing execution quote!
                if prev_dt in c_out.df.index and np.isfinite(c_out.df.loc[prev_dt, "close"]) and c_out.df.loc[prev_dt, "close"] > 0:
                    out_c_prev[i] = float(c_out.df.loc[prev_dt, "close"])
                    out_adv20_prev[i] = _contract_adv20_at(c_out, prev_dt)
                else:
                    out_c_prev[i] = np.nan
                    out_adv20_prev[i] = np.nan
                    unquoted_outgoing_roll_count += 1

            has_prev_same = (
                prev_dt in c_earn.df.index
                and np.isfinite(c_earn.df.loc[prev_dt, "close"])
                and float(c_earn.df.loc[prev_dt, "close"]) > 0.0
            )
            if has_prev_same:
                c_prev_same = float(c_earn.df.loc[prev_dt, "close"])
                fill_c_prev[i] = c_prev_same
                fill_adv20_prev[i] = _contract_adv20_at(c_earn, prev_dt)
            else:
                prior_rows = c_earn.df.loc[:prev_dt, "close"].dropna()
                prior_pos = prior_rows[prior_rows > 0.0]
                c_prev_same = float(prior_pos.iloc[-1]) if len(prior_pos) > 0 else np.nan
                fill_c_prev[i] = np.nan
                fill_adv20_prev[i] = np.nan

            if np.isfinite(c_prev_same) and c_prev_same > 0.0:
                dp_held[i] = c_t - c_prev_same
                r_cc[i] = (c_t / c_prev_same) - 1.0
                r_co[i] = (o_t / c_prev_same) - 1.0
                r_oc[i] = (c_t / o_t) - 1.0
            else:
                dp_held[i] = r_cc[i] = r_co[i] = r_oc[i] = np.nan

    c_ratio = np.full(n, np.nan, dtype=float)
    fin_idx = np.flatnonzero(np.isfinite(raw_c) & (raw_c > 0.0))
    if len(fin_idx) > 0:
        # Backward ratio stitch strictly over finite observed-close indices ( R1/1):
        # NEVER assign a finite `c_ratio[i]` when `raw_c[i]` is `NaN` (`unavailable`), and NEVER bridge across an
        # unquoted permanent-truncation roll (`roll_at_prev` with missing `out_c_prev`) with a fictitious roll-gap jump!
        c_ratio[int(fin_idx[-1])] = raw_c[int(fin_idx[-1])]
        for k_pos in range(len(fin_idx) - 2, -1, -1):
            i_cur = int(fin_idx[k_pos])
            i_nxt = int(fin_idx[k_pos + 1])
            if (
                i_nxt == i_cur + 1
                and np.isfinite(r_cc[i_nxt])
                and (1.0 + r_cc[i_nxt]) > 0.0
                and np.isfinite(c_ratio[i_nxt])
                and not (bool(roll_at_prev[i_nxt]) and not np.isfinite(out_c_prev[i_nxt]))
            ):
                c_ratio[i_cur] = c_ratio[i_nxt] / (1.0 + r_cc[i_nxt])
            else:
                # If an unquoted permanent truncation intervened (`i_nxt > i_cur + 1` or `out_c_prev[i_nxt]` is `NaN`),
                # keep the unavailable bar(s) strictly `NaN` (`c_ratio[i_cur + 1 : i_nxt] == NaN`) and anchor the pre-gap
                # segment from `raw_c[i_cur]` so pre-gap within-contract returns stay exact without inventing a roll jump:
                c_ratio[i_cur] = raw_c[i_cur]
    scale_fac = np.where(np.isfinite(raw_c) & (raw_c > 0.0) & np.isfinite(c_ratio), c_ratio / raw_c, np.nan)
    o_ratio = raw_o * scale_fac
    h_ratio = raw_h * scale_fac
    l_ratio = raw_l * scale_fac

    c_panama = np.full(n, np.nan, dtype=float)
    if len(fin_idx) > 0:
        c_panama[int(fin_idx[-1])] = raw_c[int(fin_idx[-1])]
        for k_pos in range(len(fin_idx) - 2, -1, -1):
            i_cur = int(fin_idx[k_pos])
            i_nxt = int(fin_idx[k_pos + 1])
            if (
                i_nxt == i_cur + 1
                and np.isfinite(dp_held[i_nxt])
                and np.isfinite(c_panama[i_nxt])
                and not (bool(roll_at_prev[i_nxt]) and not np.isfinite(out_c_prev[i_nxt]))
            ):
                c_panama[i_cur] = c_panama[i_nxt] - dp_held[i_nxt]
            else:
                c_panama[i_cur] = raw_c[i_cur]

    panel_df = pd.DataFrame(
        {
            "date": idx.strftime("%Y-%m-%d"),
            "open": o_ratio,
            "high": h_ratio,
            "low": l_ratio,
            "close": c_ratio,
            "raw_close": raw_c,
            "fill_close_prev": fill_c_prev,
            "fill_adv20_prev": fill_adv20_prev,
            "outgoing_close_prev": out_c_prev,
            "outgoing_adv20_prev": out_adv20_prev,
            "roll_at_prev_close": roll_at_prev,
            "panama_close": c_panama,
            "dp_held": dp_held,
            "r_cc": r_cc,
            "r_co": r_co,
            "r_oc": r_oc,
            "volume": vol_arr,
            "active_contract": syms_earned,
        }
    )
    return {
        "df": panel_df,
        "roll_count": roll_count,
        "unquoted_roll_deferrals_count": unquoted_roll_deferrals,
        "unquoted_outgoing_roll_count": unquoted_outgoing_roll_count,
        "n_bars": n,
        "start_date": str(idx[0].date()),
        "end_date": str(idx[-1].date()),
    }


def build_kosch_delivery_avoidance_monthly_panel(
    contracts_by_root: dict[str, list[ContractSeries]],
    obs_start_ym: str = "2001-01",
    obs_end_ym: str = "2026-10",
    min_post_month_coverage_days: int = 14,
    min_avg_volume: float = 1000.0,
    pit_electronic_oi_fallback_min: float | None = None,
) -> dict[str, object]:
    """Conditional Kosch & Forsberg (`arXiv:2609.12227v1`, §2.1.1 & pinned `ca66dc66` `Compute_Monthly_Returns.py`)
    monthly delivery-avoidance construction ( R4 & R5).

    Contract selection rules (matching `ca66dc66` `find_contract`):
    1. Nominal delivery month `>= observation_month + 2` (`(c.expiry_year * 12 + c.expiry_month) - obs_ym >= 2`).
    2. Retrospective observed post-month-end coverage `>= min_post_month_coverage_days` (`14` calendar days;
       explicitly disclosed as a retrospective source coverage condition rather than a Day-1 PIT screen).
    3. Average in-month daily volume `>= min_avg_volume` (`1,000.0` lots by default, matching `ca66dc66`).
       (When `pit_electronic_oi_fallback_min` is explicitly passed for a labeled vendor pit-to-Globex volume-field
       sensitivity, open interest `>= pit_electronic_oi_fallback_min` is checked ONLY if zero contracts reach `min_avg_volume`.)
    4. Exact monthly boundary date & clock-specific quote preservation:
       `in_m.iloc[0]` (first observed trading day of `M`) and `in_m.iloc[-1]` (last observed trading day of `M`)
       are NEVER shifted inward to interior dates; if `Open[Day 1]` is valid while `Close[Day 1] <= 0` (or `NaN`),
       `R_oc` preserves `(Close[last] / Open[Day 1]) - 1` while `R_nmoc` is marked `NaN` (`unavailable`).
    """
    periods = pd.period_range(obs_start_ym, obs_end_ym, freq="M")
    r_oc_dict: dict[str, pd.Series] = {}
    r_nmoc_dict: dict[str, pd.Series] = {}
    selected_contracts_dict: dict[str, dict[str, str]] = {}
    oi_fallback_months: list[str] = []

    for root, clist in sorted(contracts_by_root.items()):
        ordered = sorted(clist, key=lambda c: (c.expiry_year, c.expiry_month, c.symbol))
        oc_vals = np.full(len(periods), np.nan, dtype=float)
        nmoc_vals = np.full(len(periods), np.nan, dtype=float)
        sel_map: dict[str, str] = {}

        for p_idx, per in enumerate(periods):
            obs_ym = per.year * 12 + per.month
            m_end = pd.Timestamp(per.end_time.date())
            req_cov_dt = m_end + pd.Timedelta(days=min_post_month_coverage_days)

            chosen: ContractSeries | None = None
            chosen_in_m: pd.DataFrame | None = None
            for c in ordered:
                if (c.ym_int - obs_ym) < 2:
                    continue
                if len(c.df) == 0 or c.df.index.max() < req_cov_dt:
                    continue
                in_m = c.df[(c.df.index.year == per.year) & (c.df.index.month == per.month)]
                if len(in_m) < 2:
                    continue
                avg_vol = float(in_m["volume"].mean()) if "volume" in in_m.columns else np.nan
                if np.isfinite(avg_vol) and avg_vol >= min_avg_volume:
                    chosen = c
                    chosen_in_m = in_m
                    break

            if chosen is None and pit_electronic_oi_fallback_min is not None:
                for c in ordered:
                    if (c.ym_int - obs_ym) < 2:
                        continue
                    if len(c.df) == 0 or c.df.index.max() < req_cov_dt:
                        continue
                    in_m = c.df[(c.df.index.year == per.year) & (c.df.index.month == per.month)]
                    if len(in_m) < 2:
                        continue
                    avg_oi = float(in_m["open_interest"].mean()) if "open_interest" in in_m.columns else np.nan
                    if np.isfinite(avg_oi) and avg_oi >= pit_electronic_oi_fallback_min:
                        chosen = c
                        chosen_in_m = in_m
                        oi_fallback_months.append(f"{root}:{per}")
                        break

            if chosen is not None and chosen_in_m is not None:
                sel_map[str(per)] = chosen.symbol
                o1 = float(chosen_in_m["open"].iloc[0])
                c1 = float(chosen_in_m["close"].iloc[0])
                clast = float(chosen_in_m["close"].iloc[-1])
                if np.isfinite(o1) and np.isfinite(clast) and o1 > 0.0 and clast > 0.0:
                    oc_vals[p_idx] = (clast / o1) - 1.0
                if np.isfinite(c1) and np.isfinite(clast) and c1 > 0.0 and clast > 0.0:
                    nmoc_vals[p_idx] = (clast / c1) - 1.0

        r_oc_dict[root] = pd.Series(oc_vals, index=periods, name=root)
        r_nmoc_dict[root] = pd.Series(nmoc_vals, index=periods, name=root)
        selected_contracts_dict[root] = sel_map

    return {
        "R_oc": pd.DataFrame(r_oc_dict).sort_index(),
        "R_nmoc": pd.DataFrame(r_nmoc_dict).sort_index(),
        "selected_contracts": selected_contracts_dict,
        "oi_fallback_months": oi_fallback_months,
    }


def build_backward_panama_series(
    contracts: list[ContractSeries],
    start_date: str = "2002-01-01",
    end_date: str = "2026-11-30",
    roll_days_before_end: int = 5,
) -> dict[str, object]:
    """Construct Li & Ferreira (`arXiv:2501.07135v1`, §4.1) **backward Panama canal** backadjusted futures series
    from individual delivery contracts using root-specific exchange lifecycle schedules ( R1).

    Roll rule (prefix-invariant weekday lifecycle cutoffs; retrospective `[dt, end_date]` archive-availability classification):
    - Each contract `c` has a lifecycle ceiling `anchor_dt` from `compute_contract_lifecycle_anchor_date`
      (ICE Brent `M - 2` last BD from March 2016 onward; NYMEX WTI `25th - 3 BD` of `M - 1`; NYMEX NG `last BD of M - 1 - 2 BD`;
      3rd Friday of `M` for cash-settled equity indices under both canonical `CAC40/FESX/FDAX` and vendor `MT/EX/GX/XG` roots;
      CME Milk last BD of `M`; and Rule 706.C prior-month-end FND ceiling for physical metals/ags/softs).
      When explicit `first_notice_date` / `expiration_date` metadata is supplied, `anchor_dt` respects the explicit date
      while capping physical prior-month-FND contracts at `min(expiration_date, schedule_anchor)` so a delivery-month
      Last Trade Date never holds a physical contract past First Notice Day.
    - `cutoff_dt = anchor_dt - roll_days_before_end business days` (prefix-invariant on weekday calendar).
    - Before `cutoff_dt`, single-day exchange holidays (`dt not in current_contract.df.index`) skip `dt` without jumping
      into deferred stubs; once `dt >= cutoff_dt`, an unquoted outgoing close is classified over `[dt, end_date]` as a
      deferred roll if the outgoing contract prints a later close in `[dt, end_date]`, or as an explicit permanent
      archive-truncation forced roll (`unquoted_permanent_truncation_roll=True` whenever `has_c` is False on the outgoing
      liquidation session, including `Open`-only terminal bars) so held valuation fails closed (`unavailable`).
    """
    elig = [c for c in contracts if len(c.df) > 0]
    if not elig:
        raise ValueError("Empty contract list passed to build_backward_panama_series")
    elig = sorted(elig, key=lambda c: (c.expiry_year, c.expiry_month, c.symbol))

    quote_dates = sorted({ts for c in elig for ts in c.df.index})
    q_cal = pd.DatetimeIndex(quote_dates).sort_values()
    q_cal = q_cal[(q_cal >= pd.Timestamp(start_date)) & (q_cal <= pd.Timestamp(end_date))]
    if len(q_cal) < 2:
        raise ValueError(f"Insufficient trading dates for {elig[0].root}")

    non_fnd_roots = (
        CASH_SETTLED_THIRD_FRIDAY_INDEX_ROOTS
        | CASH_SETTLED_MONTH_END_ROOTS
        | ICE_BRENT_ROOTS
        | NYMEX_WTI_ROOTS
        | NYMEX_NG_ROOTS
        | NYMEX_HO_ROOTS
        | ICE_SUGAR_ROOTS
        | CME_LEAN_HOGS_ROOTS
    )

    cutoffs: list[tuple[ContractSeries, pd.Timestamp]] = []
    for c in elig:
        sched_anchor = compute_contract_lifecycle_anchor_date(c.root, c.expiry_year, c.expiry_month, q_cal)
        r_clean = c.root.strip().lstrip("@").upper()
        if c.first_notice_date is not None:
            cands = [d for d in (c.first_notice_date, c.expiration_date) if d is not None]
            anchor = min(cands)
        elif c.expiration_date is not None:
            anchor = c.expiration_date if (r_clean in non_fnd_roots) else min(c.expiration_date, sched_anchor)
        else:
            anchor = sched_anchor

        cut_dt = _subtract_bdays_on_calendar(anchor, roll_days_before_end, q_cal)
        cutoffs.append((c, cut_dt))

    # Scheduled & terminal state events exist independently of later root quotes or successor arrival
    # ( #1 #1, &):
    # Include inside `[start_date, end_date]` alongside observed quote dates:
    # 1) each contract's scheduled `cut_dt` (so an unquoted permanent outgoing cutoff emits directly on `cut_dt`), AND
    # 2) the first business session (`+1 BDay`) after ANY final observed finite `close` of contract `c` in `[start_date, end_date]`
    #    occurring at or after `cut_dt` (`last_obs_c_dt >= cut_dt`), so if an outgoing contract prints on `cut_dt` OR on any
    #    later post-cutoff session(s) (`cut_dt + k`, without a successor rolling it at that close) and then permanently stops
    #    printing, its missing outgoing state is emitted immediately on `last_obs_c_dt + 1 BDay` independently of whether or
    #    when a successor later quotes (while preserving every valid observed outgoing quote/return through `last_obs_c_dt`)!
    ts_lo = pd.Timestamp(start_date)
    ts_hi = pd.Timestamp(end_date)
    sched_state_dates: set[pd.Timestamp] = set()
    for c, cut_dt in cutoffs:
        if ts_lo <= cut_dt <= ts_hi:
            sched_state_dates.add(cut_dt)
        c_sub = c.df.loc[(c.df.index >= ts_lo) & (c.df.index <= ts_hi), "close"]
        c_valid = c_sub[c_sub.notna() & np.isfinite(c_sub)]
        if len(c_valid) > 0:
            last_obs_c_dt = pd.Timestamp(c_valid.index[-1])
            if last_obs_c_dt >= cut_dt:
                post_term_dt = pd.Timestamp(last_obs_c_dt + pd.offsets.BDay(1)).normalize()
                if ts_lo <= post_term_dt <= ts_hi:
                    sched_state_dates.add(post_term_dt)
    cal = pd.DatetimeIndex(sorted(set(q_cal).union(sched_state_dates))).sort_values()

    earned: list[ContractSeries] = []
    valid_dates: list[pd.Timestamp] = []
    current_contract: ContractSeries | None = None
    current_cutoff: pd.Timestamp | None = None
    pending_trunc_min_ym: int | None = None
    unquoted_roll_deferrals = 0
    unquoted_permanent_truncation_rolls = 0

    def _has_any_quote(c_obj: ContractSeries, d: pd.Timestamp) -> bool:
        if d not in c_obj.df.index:
            return False
        rw = c_obj.df.loc[d]
        has_c = bool(np.isfinite(rw["close"]))
        has_o = ("open" in rw.index) and bool(np.isfinite(rw["open"]) and float(rw["open"]) > 0.0)
        return has_c or has_o

    def _has_close_quote(c_obj: ContractSeries, d: pd.Timestamp) -> bool:
        return (d in c_obj.df.index) and bool(np.isfinite(c_obj.df.loc[d, "close"]))

    def _select_successor(min_ym_val: int, d: pd.Timestamp, allow_open_only: bool = False) -> tuple[ContractSeries | None, pd.Timestamp | None]:
        for c, cut_dt in cutoffs:
            if c.ym_int < min_ym_val:
                continue
            if d < cut_dt and _has_close_quote(c, d):
                vol_t = float(c.df.loc[d].get("volume", 0.0))
                oi_t = float(c.df.loc[d].get("open_interest", 0.0))
                if (np.isfinite(vol_t) and vol_t > 0.0) or (np.isfinite(oi_t) and oi_t > 0.0):
                    return c, cut_dt
        for c, cut_dt in cutoffs:
            if c.ym_int < min_ym_val:
                continue
            if d < cut_dt and _has_close_quote(c, d):
                return c, cut_dt
        if allow_open_only:
            for c, cut_dt in cutoffs:
                if c.ym_int < min_ym_val:
                    continue
                if d < cut_dt and _has_any_quote(c, d):
                    return c, cut_dt
        return None, None

    forced_unquoted_close_roll_at_dt: list[bool] = []
    pre_open_trunc_at_dt: list[bool] = []
    term_open_trunc_at_dt: list[bool] = []
    for dt in cal:
        # 1) After an already-emitted outgoing permanent truncation (`pending_trunc_min_ym is not None`),
        #    expose the first genuinely quoted successor directly at its first quoted session `dt` ( R1),
        #    without waiting an extra `earned` lag bar or inventing quotes on intervening unquoted days:
        if pending_trunc_min_ym is not None:
            chosen, chosen_cut = _select_successor(pending_trunc_min_ym, dt, allow_open_only=True)
            if chosen is not None and chosen_cut is not None:
                current_contract = chosen
                current_cutoff = chosen_cut
                pending_trunc_min_ym = None
                valid_dates.append(dt)
                earned.append(chosen)
                forced_unquoted_close_roll_at_dt.append(False)
                pre_open_trunc_at_dt.append(False)
                term_open_trunc_at_dt.append(False)
            continue

        # 2) Initial inception before any active contract:
        if current_contract is None:
            chosen, chosen_cut = _select_successor(-1, dt, allow_open_only=True)
            if chosen is not None and chosen_cut is not None:
                current_contract = chosen
                current_cutoff = chosen_cut
                valid_dates.append(dt)
                earned.append(chosen)
                forced_unquoted_close_roll_at_dt.append(False)
                pre_open_trunc_at_dt.append(False)
                term_open_trunc_at_dt.append(False)
            continue

        # 3) Active contract strictly prior to its roll cutoff `current_cutoff`:
        if current_cutoff is not None and dt < current_cutoff:
            if _has_any_quote(current_contract, dt):
                valid_dates.append(dt)
                earned.append(current_contract)
                forced_unquoted_close_roll_at_dt.append(False)
                pre_open_trunc_at_dt.append(False)
                term_open_trunc_at_dt.append(False)
            continue

        # 4) Active contract at or after `current_cutoff` (`dt >= current_cutoff`):
        # Quote-supported rollover identity & successor-independent truncation guard ( R1):
        # - `current_contract` is STILL the contract held coming into `dt` (`earned` on `dt` is `current_contract`)!
        # - If `current_contract` lacks an observed `close` on `dt` (`not _has_close_quote(current_contract, dt)`):
        #   * Retrospective archive-availability check: if `current_contract` prints a finite `close` on ANY later session
        #     `<= end_date` (e.g. holiday stub / multi-day outgoing gap), defer the roll (`unquoted_roll_deferrals += 1`),
        #     preserving observed `open` on `dt` if present so MOO clock quotes are retained without switching contracts.
        #   * Otherwise (`current_contract` NEVER prints a finite `close` again through `end_date` — including a terminal
        #     `Open`-only cutoff bar where `Open[dt]` is observed while `Close[dt]` is `NaN`, REGARDLESS of whether any
        #     successor quotes on `dt`!), emit the terminal truncation event on `dt` immediately (`earned = current_contract`,
        #     `forced_unquoted_close_roll_at_dt = True`). If a successor already has a close quote on `dt`, transition
        #     `current_contract` for subsequent dates (`> dt`); otherwise set `pending_trunc_min_ym` so the first later
        #     session where a successor quotes exposes that successor directly without a 1-bar lag!
        out_c = current_contract
        min_ym = out_c.ym_int + 1
        if not _has_close_quote(out_c, dt):
            later_closes = out_c.df.loc[dt : pd.Timestamp(end_date), "close"]
            if bool(later_closes.notna().any() and np.isfinite(later_closes.dropna()).any()):
                unquoted_roll_deferrals += 1
                if _has_any_quote(out_c, dt):
                    valid_dates.append(dt)
                    earned.append(out_c)
                    forced_unquoted_close_roll_at_dt.append(False)
                    pre_open_trunc_at_dt.append(False)
                    term_open_trunc_at_dt.append(False)
                continue

            # Permanent outgoing close truncation on `dt` ( R1 & #1-#2):
            # - If `dt == current_cutoff` (the scheduled cutoff bar itself, where `out_c` had NOT printed on `current_cutoff`),
            #   `dt` owns the unquoted outgoing state (`earned = out_c`, `raw_open = NaN` if absent or terminal `Open` if `has_o`,
            #   `raw_close = NaN`), never fabricating executable quotes on an unquoted cutoff day ( R1-C), and
            #   transitions to `chosen` after `dt` (or `pending_trunc_min_ym` so the first later quoted successor session
            #   exposes `chosen` directly on `dt_next`!).
            # - If `dt > current_cutoff` and `out_c` has NO quote at all on `dt` (`~has_o` and `~has_c` — meaning `out_c` WAS
            #   quoted on `current_cutoff` without a successor on `current_cutoff`, and then disappeared after `current_cutoff`),
            #   separate the missing pre-open outgoing state (`pre_open_trunc_at_dt = True`) from executable successor quote
            #   ownership on `dt`: if a successor already quotes on `dt` (`allow_open_only=True`), `dt` exposes the successor's
            #   valid quote (`earned = chosen_any`) for flat pending entries while ALSO recording `pre_open_trunc_at_dt = True`
            #   so any nonzero carried outgoing inventory fails closed BEFORE `Open[dt]`!
            unquoted_permanent_truncation_rolls += 1
            has_any_out = _has_any_quote(out_c, dt)
            if has_any_out or (current_cutoff is not None and dt == current_cutoff):
                valid_dates.append(dt)
                earned.append(out_c)
                forced_unquoted_close_roll_at_dt.append(True)
                pre_open_trunc_at_dt.append(not has_any_out)
                term_open_trunc_at_dt.append(has_any_out)
                chosen, chosen_cut = _select_successor(min_ym, dt, allow_open_only=False)
                if chosen is not None and chosen_cut is not None:
                    current_contract = chosen
                    current_cutoff = chosen_cut
                    pending_trunc_min_ym = None
                else:
                    current_contract = None
                    current_cutoff = None
                    pending_trunc_min_ym = min_ym
            else:
                chosen_any, chosen_cut_any = _select_successor(min_ym, dt, allow_open_only=True)
                if chosen_any is not None and chosen_cut_any is not None:
                    current_contract = chosen_any
                    current_cutoff = chosen_cut_any
                    pending_trunc_min_ym = None
                    valid_dates.append(dt)
                    earned.append(chosen_any)
                    forced_unquoted_close_roll_at_dt.append(True)
                    pre_open_trunc_at_dt.append(True)
                    term_open_trunc_at_dt.append(False)
                else:
                    current_contract = None
                    current_cutoff = None
                    pending_trunc_min_ym = min_ym
                    valid_dates.append(dt)
                    earned.append(out_c)
                    forced_unquoted_close_roll_at_dt.append(True)
                    pre_open_trunc_at_dt.append(True)
                    term_open_trunc_at_dt.append(False)
            continue

        # `out_c` HAS an observed close quote on `dt`: `out_c` is earned across `dt`, and rolls at `Close[dt]`
        # into `chosen` if a quote-supported successor is available on `dt` (otherwise retains `out_c`):
        chosen, chosen_cut = _select_successor(min_ym, dt, allow_open_only=False)
        valid_dates.append(dt)
        earned.append(out_c)
        forced_unquoted_close_roll_at_dt.append(False)
        pre_open_trunc_at_dt.append(False)
        term_open_trunc_at_dt.append(False)
        if chosen is not None and chosen_cut is not None:
            current_contract = chosen
            current_cutoff = chosen_cut

    idx = pd.DatetimeIndex(valid_dates, name="date")
    n = len(idx)
    if n < 2:
        raise RuntimeError(f"Fewer than 2 valid Panama-rolled dates for {elig[0].root}")
    raw_o = np.full(n, np.nan, dtype=float)
    raw_c = np.full(n, np.nan, dtype=float)
    obs_close = np.zeros(n, dtype=bool)
    obs_open = np.zeros(n, dtype=bool)
    perm_trunc_roll = np.zeros(n, dtype=bool)
    perm_trunc_pre_open = np.array(pre_open_trunc_at_dt, dtype=bool)
    perm_trunc_term_open = np.array(term_open_trunc_at_dt, dtype=bool)
    dp_held = np.zeros(n, dtype=float)
    dp_co = np.zeros(n, dtype=float)
    dp_oc = np.zeros(n, dtype=float)
    r_cc = np.full(n, np.nan, dtype=float)
    r_co = np.full(n, np.nan, dtype=float)
    r_oc = np.full(n, np.nan, dtype=float)
    r_cc[0] = 0.0
    r_co[0] = 0.0
    r_oc[0] = 0.0
    roll_count = 0
    unquoted_earned_rows = 0
    open_only_rows = 0
    syms_earned: list[str] = []

    last_close_basis_by_sym: dict[str, float] = {}
    last_moo_mark_by_sym: dict[str, float] = {}

    for i in range(n):
        dt = idx[i]
        c_earn = earned[i]
        sym = c_earn.symbol
        syms_earned.append(sym)
        if i > 0 and earned[i].symbol != earned[i - 1].symbol:
            roll_count += 1

        in_df = dt in c_earn.df.index
        has_c = in_df and bool(np.isfinite(c_earn.df.loc[dt, "close"]))
        has_o = (
            in_df
            and ("open" in c_earn.df.columns)
            and bool(np.isfinite(c_earn.df.loc[dt, "open"]) and float(c_earn.df.loc[dt, "open"]) > 0.0)
        )

        if forced_unquoted_close_roll_at_dt[i]:
            perm_trunc_roll[i] = True

        if not has_c and not has_o:
            # Earned contract had NEITHER an open nor a close quote on `dt`, which occurs ONLY when the outgoing
            # contract permanently stopped printing before `dt` (`unquoted_permanent_truncation_roll=True`):
            unquoted_earned_rows += 1
            perm_trunc_roll[i] = True
            continue

        row = c_earn.df.loc[dt]
        o_t = float(row["open"]) if has_o else np.nan
        c_t = float(row["close"]) if has_c else np.nan
        raw_o[i] = o_t
        raw_c[i] = c_t
        obs_open[i] = has_o
        obs_close[i] = has_c
        if has_o and not has_c:
            open_only_rows += 1

        if i == 0:
            if has_c:
                last_close_basis_by_sym[sym] = c_t
                last_moo_mark_by_sym[sym] = c_t
            elif has_o:
                last_moo_mark_by_sym[sym] = o_t
            continue

        prev_dt = idx[i - 1]
        # Prior close basis on `c_earn` for close-to-close (`dp_held`) and MOO overnight (`dp_co`):
        if sym in last_close_basis_by_sym and (i > 0 and earned[i - 1].symbol == sym):
            c_prev_close = last_close_basis_by_sym[sym]
        else:
            prior_c = c_earn.df.loc[:prev_dt, "close"].dropna() if len(c_earn.df.loc[:prev_dt]) > 0 else pd.Series(dtype=float)
            c_prev_close = float(prior_c.iloc[-1]) if len(prior_c) > 0 else np.nan

        if sym in last_moo_mark_by_sym and (i > 0 and earned[i - 1].symbol == sym):
            c_prev_moo = last_moo_mark_by_sym[sym]
        else:
            c_prev_moo = c_prev_close

        if has_c:
            if np.isfinite(c_prev_close):
                dp_held[i] = c_t - c_prev_close
                if c_prev_close > 0.0 and c_t > 0.0:
                    r_cc[i] = (c_t / c_prev_close) - 1.0
            last_close_basis_by_sym[sym] = c_t

        # Clock-specific MOO (`dp_co`, `dp_oc`) accounting:
        # - Preserves observed `Open` even when `Close` is `NaN` (`has_o and not has_c`), marking `H_co` to `o_t`
        #   and setting `last_moo_mark_by_sym[sym] = o_t` so when `Close` resumes on a subsequent day (`o_next, c_next`),
        #   `dp_co + dp_oc` telescopes `o_t -> o_next -> c_next` with zero lost or double-counted points!
        if has_o and has_c:
            dp_co[i] = (o_t - c_prev_moo) if np.isfinite(c_prev_moo) else 0.0
            dp_oc[i] = c_t - o_t
            last_moo_mark_by_sym[sym] = c_t
            if np.isfinite(c_prev_moo) and c_prev_moo > 0.0 and o_t > 0.0 and c_t > 0.0:
                r_co[i] = (o_t / c_prev_moo) - 1.0
                r_oc[i] = (c_t / o_t) - 1.0
        elif has_o and not has_c:
            dp_co[i] = (o_t - c_prev_moo) if np.isfinite(c_prev_moo) else 0.0
            dp_oc[i] = 0.0
            last_moo_mark_by_sym[sym] = o_t
            if np.isfinite(c_prev_moo) and c_prev_moo > 0.0 and o_t > 0.0:
                r_co[i] = (o_t / c_prev_moo) - 1.0
        elif has_c and not has_o:
            dp_co[i] = (c_t - c_prev_moo) if np.isfinite(c_prev_moo) else 0.0
            dp_oc[i] = 0.0
            last_moo_mark_by_sym[sym] = c_t

    finite_c = raw_c[np.isfinite(raw_c)]
    if len(finite_c) == 0:
        raise RuntimeError(f"No finite observed held closes for {elig[0].root}")
    panama_c = np.empty(n, dtype=float)
    panama_c[-1] = float(raw_c[-1]) if np.isfinite(raw_c[-1]) else float(finite_c[-1])
    for i in range(n - 2, -1, -1):
        panama_c[i] = panama_c[i + 1] - dp_held[i + 1]
    panama_o = panama_c - dp_oc

    return {
        "df": pd.DataFrame(
            {
                "date": idx.strftime("%Y-%m-%d"),
                "panama_open": panama_o,
                "panama_close": panama_c,
                "raw_open": raw_o,
                "raw_close": raw_c,
                "observed_open": obs_open,
                "observed_close": obs_close,
                "unquoted_permanent_truncation_roll": perm_trunc_roll,
                "permanent_truncation_pre_open": perm_trunc_pre_open,
                "permanent_truncation_terminal_open": perm_trunc_term_open,
                "dp": dp_held,
                "dp_co": dp_co,
                "dp_oc": dp_oc,
                "r_cc": r_cc,
                "r_co": r_co,
                "r_oc": r_oc,
                "active_contract": syms_earned,
            },
            index=idx,
        ),
        "roll_count": roll_count,
        "unquoted_roll_deferrals_count": unquoted_roll_deferrals,
        "unquoted_permanent_truncation_rolls_count": unquoted_permanent_truncation_rolls,
        "unquoted_earned_rows_count": unquoted_earned_rows,
        "open_only_rows_count": open_only_rows,
        "n_bars": n,
        "any_nonpositive_raw_held_close": bool(np.any(finite_c <= 0.0)),
        "any_nonpositive_panama_close": bool(np.any(panama_c <= 0.0)),
        "start_date": str(idx[0].date()),
        "end_date": str(idx[-1].date()),
    }
