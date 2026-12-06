"""Security-identity quarantine & corporate-action boundaries for historical S&P 500 PIT CSVs.

Why this module exists (`Review §2.3 & §3`):
Retail chart endpoints (`Yahoo Finance`) key quote histories by **current ticker symbol** rather than
permanent security identifier (`PERMNO` / `FIGI` / `CUSIP`). When a historical S&P 500 constituent
was acquired, taken private, merged away, or liquidated and its ticker string was later reused by a
different issuer (an ETF, OTC shell, new IPO, or re-tickered company), joining `_pit_ticker_start_end.csv`
to `sp500/{sym}.csv` by ticker string alone substitutes a different security's return history into
historical cross-sectional ranks, normalizations, and portfolio weights.

Every non-current and multi-interval symbol in our 640-file `sp500/*.csv` cache was screened into an
**explicit hardcoded security-identity quarantine & surviving-issuer date-floor table** (`Review §3.4`
qualification: quote SHA-256 hashes guarantee byte reproducibility, not exhaustive permanent-ID/CUSIP
proof across every unquarantined series; the audit enforces the explicit configured exclusions and
interval floors below on surviving-available histories):
1. `QUARANTINED_REUSED_OR_MISMATCHED_SP500_SYMBOLS` (`34` non-current symbols): current chart history
   belongs to a different issuer, ETF, post-receivership OTC shell, or post-LBO/reorg listing rather
   than the historical S&P 500 constituent. Quarantined BEFORE feature calculation, normalization,
   or portfolio construction.
2. `SURVIVING_ISSUER_MIN_PIT_DATE`: for current S&P 500 companies that adopted a ticker previously
   used by an earlier different S&P 500 company while the current company's own chart history already
   existed (`CB`, `IR`, `JCI`, `SKYD`), restricts PIT S&P 500 eligibility to dates on or after the
   surviving issuer's verified S&P 500 entry / merger date.
3. `QUARANTINED_HISTORICAL_PIT_INTERVALS`: specific `(start_date, end_date)` rows in `_pit_ticker_start_end.csv`
   that belonged to a different predecessor company under the same symbol (`TT` `2002-05-13..2008-06-06`
   American Standard / Trane Inc. vs Ingersoll-Rand plc -> Trane Technologies plc).
4. In addition, `_load_sp500_panel` enforces two **causal row-level** invariants on every loaded CSV:
   - no PIT interval is ever marked eligible prior to the CSV's own first valid bar date (`first_bar_dt`), and
   - non-positive or non-finite OHLC/adjusted-close quotes trigger **causal forward-only quarantine**
     starting at the offending bar `t_bad` (`t >= t_bad` masked out while preserving all strictly valid
     prior history `< t_bad` invariant to any future quote corruption!), with zero independent leg clipping
     so `(1 + r_co) * (1 + r_oc) == 1 + r_cc` holds identically across every bar.
"""

from __future__ import annotations

# 34 non-current symbols in `data/raw/sp500/` whose current Yahoo chart history belongs to a reused/different
# issuer, ETF, OTC shell, or post-LBO/post-reorg listing rather than the historical S&P 500 constituent:
QUARANTINED_REUSED_OR_MISMATCHED_SP500_SYMBOLS: dict[str, str] = {
    "ADT": "Post-Apollo-LBO 2018 IPO (ADT Inc., ft=2018-01-19) vs historical The ADT Corp (2012-10-02..2016-05-02)",
    "APC": "ARKO Petroleum Corp. (ft=2026-02-12) vs historical Anadarko Petroleum Corp. (1997-07-28..2019-08-09)",
    "BBBY": "Rebranded Overstock/Beyond Inc. (ft=2026-07-17) vs historical Bed Bath & Beyond Inc. (1999-10-01..2017-07-26)",
    "BBT": "Beacon Financial Corp. / former BHLB (ft=2000-06-28) vs historical BB&T Corp. (1997-12-04..2019-12-09, now TFC)",
    "BEAM": "Beam Therapeutics Inc. (ft=2020-02-06) vs historical Beam Inc. spirits (1996-01-02..2014-05-01)",
    "CAM": "AB California Intermediate Municipal ETF (ft=2025-10-06) vs historical Cameron International (2008-01-29..2016-04-04)",
    "CPWR": "Ocean Thermal Energy Corp. OTC (ft=2006-12-04) vs historical Compuware Corp. (1999-01-04..2012-01-03, taken private 2014-12-15)",
    "CSRA": "Cohen & Steers Real Assets Active ETF (ft=2026-08-12) vs historical CSRA Inc. (2015-11-30..2018-04-04)",
    "EMC": "Global X Emerging Markets Great Consumer ETF (ft=2023-05-15) vs historical EMC Corp. (1996-03-28..2016-09-07)",
    "EP": "Empire Petroleum Corp. ASE (ft=1999-10-27) vs historical El Paso Corp. (1999-10-26..2012-05-25)",
    "FB": "ProShares S&P 500 Dynamic Daily Buffer ETF (ft=2025-06-26) vs historical Meta/Facebook (2013-12-23..2022-06-09, now META)",
    "GENZ": "VanEck Digital Native Economy ETF (ft=2008-01-24) vs historical Genzyme Corp. (2001-12-14..2011-04-04)",
    "INFO": "Harbor PanAgora Dynamic Large Cap Core ETF (ft=2024-10-10) vs historical IHS Markit Ltd. (2017-06-02..2022-03-02)",
    "JAVA": "JPMorgan Active Value ETF (ft=2021-10-05) vs historical Sun Microsystems Inc. (1996-01-02..2010-01-27)",
    "KG": "Kestrel Group Ltd. (ft=2008-05-06) vs historical King Pharmaceuticals Inc. (2000-10-03..2010-12-20)",
    "LB": "LandBridge Corp. (ft=2024-06-28) vs historical L Brands Inc. (1996-01-02..2021-08-03, now BBWI)",
    "LIFE": "Ethos Technologies Inc. (ft=2026-01-29) vs historical Life Technologies Corp. (2008-11-24..2014-01-24)",
    "MI": "NFT Limited ASE (ft=2015-11-25) vs historical Marshall & Ilsley Corp. (2002-02-11..2011-07-06)",
    "MMI": "Marcus & Millichap Inc. (ft=2013-10-31) vs historical Motorola Mobility Holdings (2011-01-04..2012-05-22)",
    "NE": "Post-reorg Noble Corp. plc (ft=2021-06-09) vs historical Noble Corp. (2001-01-16..2015-07-20)",
    "NFX": "Corgi NFLX 2x Daily ETF (ft=2026-07-07) vs historical Newfield Exploration Co. (2010-12-20..2019-02-15)",
    "PARA": "Parabolic Technologies Inc. (ft=2021-02-12, negative adj_close artifact) vs historical Paramount Global (2022-02-17..2025-08-06)",
    "PCL": "PGIM Corporate Bond 10+ Year ETF (ft=2025-08-05) vs historical Plum Creek Timber Co. (2002-01-17..2016-02-22)",
    "POM": "Pomdoctor Limited (ft=2025-10-08) vs historical Pepco Holdings Inc. (2007-11-09..2016-03-24)",
    "S": "SentinelOne Inc. (ft=2021-06-30) vs historical Sprint Nextel Corp. (1996-01-02..2013-07-09)",
    "SATS": "Strive Inc. (ft=2026-10-20) vs historical EchoStar Corp. (2026-03-23..2026-06-24)",
    "SBNY": "Post-receivership OTC SBNY series (ft=2024-08-15) vs historical Signature Bank (2021-12-20..2023-03-15)",
    "SE": "Sea Limited ADR (ft=2017-10-20) vs historical Spectra Energy Corp. (2007-01-03..2017-02-27)",
    "SHLD": "Global X Defense Tech ETF (ft=2023-09-14) vs historical Sears Holdings Corp. (2005-03-28..2012-09-05)",
    "SII": "Sprott Inc. (ft=2010-02-22) vs historical Smith International Inc. (2006-10-02..2010-08-27)",
    "SPLS": "PIMCO US Stocks PLUS Active Bond ETF (ft=2026-01-16) vs historical Staples Inc. (1998-10-07..2017-09-13)",
    "STI": "Solidion Technology Inc. (ft=2022-05-02) vs historical SunTrust Banks Inc. (1996-01-02..2019-12-09, now TFC)",
    "SUN": "Sunoco LP MLP (ft=2012-09-20) vs historical Sunoco Inc. refiner (1996-01-02..2012-10-05)",
    "TE": "T1 Energy Inc. (ft=2020-01-10) vs historical TECO Energy Inc. (2001-10-10..2016-07-01)",
}

# Current S&P 500 constituents whose chart history represents the surviving acquirer/spin-in that later adopted
# a predecessor's ticker: PIT eligibility starts no earlier than the surviving entity's own S&P 500 entry date!
SURVIVING_ISSUER_MIN_PIT_DATE: dict[str, tuple[str, str]] = {
    "CB": ("2010-07-15", "ACE Limited joined S&P 500 on 2010-07-15 and adopted ticker CB after acquiring old Chubb Corp in Jan 2016"),
    "IR": ("2020-03-03", "Gardner Denver (IPO 2017-05-12) merged with Ingersoll-Rand Industrial and entered S&P 500 under ticker IR on 2020-03-03"),
    "JCI": ("2010-08-27", "Tyco International re-entered S&P 500 on 2010-08-27 and adopted ticker JCI upon Sep 2016 reverse merger"),
    "SKYD": ("2025-08-07", "Paramount Skydance post-merger ticker (2025-08-07+); legacy 1994-09-30 constituent date not applied retroactively"),
}

# Specific historical `(start_date, end_date)` rows in `_pit_ticker_start_end.csv` belonging to a different issuer:
QUARANTINED_HISTORICAL_PIT_INTERVALS: dict[tuple[str, str, str], str] = {
    ("TT", "2002-05-13", "2008-06-06"): "Pre-2008 TT was American Standard / Trane Inc., whereas TT.csv is Ingersoll-Rand plc -> Trane Technologies plc",
}
