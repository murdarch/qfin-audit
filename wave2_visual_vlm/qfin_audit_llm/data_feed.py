"""Offline point-in-time market, indicator, SEC fundamental, and disclosure feed (`0` live network calls).

Provides identical underlying economic signals in both:
- `masked=False` (`G1`, `G3`, `G4` unmasked real ticker/name/dates/dollar scale), and
- `masked=True` (`G2` entity-masked, `-4018`-day weekday-shifted, `100.00`-rebased price & fundamental ratios),
so the ONLY difference between `G1` and `G2` is whether the LLM can recognize the historical company & era!
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .masking import (
    DEFAULT_DATE_SHIFT_DAYS,
    ENTITY_PROFILES,
    EntityMaskProfile,
    rebase_ohlcv_panel,
    scrub_text,
    shift_date_iso,
)

SEC_8K_ITEM_DESCRIPTIONS: dict[str, str] = {
    "1.01": "Entry into a Material Definitive Agreement",
    "1.02": "Termination of a Material Definitive Agreement",
    "2.01": "Completion of Acquisition or Disposition of Assets",
    "2.02": "Results of Operations and Financial Condition (Quarterly Earnings Release)",
    "2.03": "Creation of a Direct Financial Obligation",
    "2.05": "Costs Associated with Exit or Disposal Activities (Restructuring)",
    "2.06": "Material Impairments",
    "5.02": "Departure/Appointment of Directors or Certain Officers",
    "5.03": "Amendments to Articles of Incorporation or Bylaws",
    "5.07": "Submission of Matters to a Vote of Security Holders",
    "7.01": "Regulation FD Disclosure (Investor Presentation / Guidance Update)",
    "8.01": "Other Material Corporate Events",
    "9.01": "Financial Statements and Exhibits",
}


def compute_technical_indicators(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Compute deterministic technical indicators used across visual candlestick and technical-indicator architectures."""
    df = ohlcv.copy()
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    vol = df["volume"].astype(float)

    df["ret_1d"] = close.pct_change(1)
    df["ret_5d"] = close.pct_change(5)
    df["ret_20d"] = close.pct_change(20)

    df["ema_10"] = close.ewm(span=10, adjust=False).mean()
    df["sma_20"] = close.rolling(20, min_periods=5).mean()
    df["sma_50"] = close.rolling(50, min_periods=10).mean()
    df["sma_200"] = close.rolling(200, min_periods=20).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macds"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macdh"] = df["macd"] - df["macds"]
    # Scale-invariant MACD (% of close) so G1 vs G2 can also inspect normalized momentum
    df["macd_pct"] = (df["macd"] / close) * 100.0

    # Wilder RSI-14
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    df["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # Bollinger Bands (20, 2)
    std20 = close.rolling(20, min_periods=5).std(ddof=1)
    df["boll_mid"] = df["sma_20"]
    df["boll_ub"] = df["boll_mid"] + 2.0 * std20
    df["boll_lb"] = df["boll_mid"] - 2.0 * std20

    # ATR-14
    prev_c = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_c).abs(),
            (low - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr_14"] = tr.rolling(14, min_periods=5).mean()

    # ROC-10, Stochastic (14, 3), Williams %R-14 (QuantHarness indicator toolkit)
    df["roc_10"] = close.pct_change(10) * 100.0
    low14 = low.rolling(14, min_periods=5).min()
    high14 = high.rolling(14, min_periods=5).max()
    denom14 = (high14 - low14).replace(0.0, np.nan)
    df["stoch_k"] = (((close - low14) / denom14) * 100.0).fillna(50.0)
    df["stoch_d"] = df["stoch_k"].rolling(3, min_periods=1).mean()
    df["willr_14"] = (((high14 - close) / denom14) * -100.0).fillna(-50.0)

    # VWMA-20
    pv = (close * vol).rolling(20, min_periods=5).sum()
    vv = vol.rolling(20, min_periods=5).sum().replace(0.0, np.nan)
    df["vwma_20"] = (pv / vv).fillna(close)

    return df


def _extract_quarterly_xbrl(facts_json: dict) -> list[dict]:
    """Extract point-in-time quarterly/annual fundamental snapshots keyed strictly by SEC `filed` date."""
    gaap = facts_json.get("facts", {}).get("us-gaap", {})

    def _collect(concepts: tuple[str, ...], duration_filter: bool = False) -> dict[tuple[str, str, str], float]:
        out: dict[tuple[str, str, str], float] = {}
        for concept in concepts:
            entries = gaap.get(concept, {}).get("units", {}).get("USD", [])
            for item in entries:
                form = str(item.get("form", ""))
                if form not in ("10-Q", "10-K"):
                    continue
                filed = item.get("filed")
                end = item.get("end")
                start = item.get("start")
                val = item.get("val")
                if not filed or not end or val is None:
                    continue
                if duration_filter and start:
                    days = (pd.Timestamp(end) - pd.Timestamp(start)).days
                    # Prefer ~quarterly (75-110d) for 10-Q or annual (340-380d) for 10-K if no quarterly exists
                    if form == "10-Q" and not (70 <= days <= 115):
                        continue
                    if form == "10-K" and not (70 <= days <= 385):
                        continue
                key = (str(filed), str(end), form)
                if key not in out:
                    out[key] = float(val)
        return out

    rev = _collect(("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"), duration_filter=True)
    gp = _collect(("GrossProfit",), duration_filter=True)
    opinc = _collect(("OperatingIncomeLoss",), duration_filter=True)
    netinc = _collect(("NetIncomeLoss",), duration_filter=True)
    assets = _collect(("Assets",), duration_filter=False)
    equity = _collect(("StockholdersEquity",), duration_filter=False)
    cash = _collect(("CashAndCashEquivalentsAtCarryingValue",), duration_filter=False)
    debt = _collect(("LongTermDebtNoncurrent",), duration_filter=False)

    all_keys = sorted(set(rev) | set(equity) | set(assets))
    records = []
    max_end = ""
    for filed, end, form in all_keys:
        if filed < "2022-06-01":
            continue
        if end < max_end:
            continue
        r_val = rev.get((filed, end, form))
        a_val = assets.get((filed, end, form))
        e_val = equity.get((filed, end, form))
        if r_val is None and a_val is None:
            continue
        max_end = end
        records.append(
            {
                "filed": filed,
                "period_end": end,
                "form": form,
                "revenue_usd": r_val,
                "gross_profit_usd": gp.get((filed, end, form)),
                "operating_income_usd": opinc.get((filed, end, form)),
                "net_income_usd": netinc.get((filed, end, form)),
                "assets_usd": a_val,
                "equity_usd": e_val,
                "cash_usd": cash.get((filed, end, form)),
                "long_term_debt_usd": debt.get((filed, end, form)),
            }
        )
    return records


def _extract_sec_events(submissions_json: dict, company_label: str, ticker_label: str) -> list[dict]:
    """Extract point-in-time 8-K, 10-Q, and 10-K event disclosures from SEC EDGAR submissions."""
    rec = submissions_json.get("filings", {}).get("recent", {})
    events = []
    for dt, form, items in zip(
        rec.get("filingDate", []),
        rec.get("form", []),
        rec.get("items", []),
    ):
        if form not in ("8-K", "10-Q", "10-K"):
            continue
        if dt < "2023-01-01":
            continue
        if form == "8-K":
            item_codes = [x.strip() for x in str(items).split(",") if x.strip()]
            descs = [SEC_8K_ITEM_DESCRIPTIONS.get(c, f"Item {c}") for c in item_codes if c != "9.01"]
            if not descs:
                descs = ["Material Corporate Filing (Exhibit 9.01)"]
            summary = f"{company_label} ({ticker_label}) filed Form 8-K: " + "; ".join(descs) + "."
        elif form == "10-Q":
            summary = f"{company_label} ({ticker_label}) filed Form 10-Q Quarterly Financial Report."
        else:
            summary = f"{company_label} ({ticker_label}) filed Form 10-K Annual Financial Report."
        events.append({"date": str(dt), "form": str(form), "items": str(items), "headline": summary})
    events.sort(key=lambda x: x["date"])
    return events


@dataclass
class DayContextSnapshot:
    """Point-in-time information bundle visible to an agent at decision date `trade_date`."""

    real_ticker: str
    real_date: str
    display_ticker: str
    display_company: str
    display_date: str
    masked: bool
    ohlcv_window: pd.DataFrame
    indicators_latest: dict[str, float]
    fundamentals_report_md: str
    events_report_md: str
    market_summary_md: str


class OfflineMarketFixture:
    """SHA-256-verified offline fixture loader for NVDA, INTC, SPY, and IRX."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.raw_dir = self.root_dir / "data" / "raw"
        self.manifest_path = self.root_dir / "data" / "manifest.json"
        self.verify_manifest()

        self.prices_raw: dict[str, pd.DataFrame] = {}
        for sym in ("NVDA", "INTC", "SPY", "IRX"):
            df = pd.read_csv(self.raw_dir / f"{sym}.csv").dropna(
                subset=["open", "high", "low", "close", "adj_close"]
            ).reset_index(drop=True)
            # Build clean split-adjusted OHLC so even unmasked G1/G3/G4 indicators don't have artificial 10:1 split cliffs
            adj_ratio = df["adj_close"].astype(float) / df["close"].astype(float)
            clean = pd.DataFrame(
                {
                    "date": df["date"].astype(str),
                    "real_date": df["date"].astype(str),
                    "open": (df["open"].astype(float) * adj_ratio).round(6),
                    "high": (df["high"].astype(float) * adj_ratio).round(6),
                    "low": (df["low"].astype(float) * adj_ratio).round(6),
                    "close": df["adj_close"].astype(float).round(6),
                    "adj_close": df["adj_close"].astype(float).round(6),
                    "volume": df["volume"].astype(float),
                }
            )
            self.prices_raw[sym] = compute_technical_indicators(clean)

        self.xbrl_pit: dict[str, list[dict]] = {}
        self.sec_events: dict[str, list[dict]] = {}
        company_names = {"NVDA": "NVIDIA Corporation", "INTC": "Intel Corporation"}
        for sym in ("NVDA", "INTC"):
            facts = json.loads((self.raw_dir / f"sec_{sym.lower()}_companyfacts.json").read_text())
            subs = json.loads((self.raw_dir / f"sec_{sym.lower()}_submissions.json").read_text())
            self.xbrl_pit[sym] = _extract_quarterly_xbrl(facts)
            self.sec_events[sym] = _extract_sec_events(subs, company_names[sym], sym)

    def verify_manifest(self) -> None:
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Missing manifest: {self.manifest_path}")
        manifest = json.loads(self.manifest_path.read_text())
        for item in manifest.get("files", []):
            fpath = self.root_dir / item["file"]
            if not fpath.exists():
                raise FileNotFoundError(f"Missing pinned data file: {fpath}")
            digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
            if digest != item["sha256"]:
                raise ValueError(f"SHA-256 mismatch on {fpath}: expected {item['sha256']}, got {digest}")

    def rf_daily_series(self) -> pd.Series:
        """Daily Treasury bill rate (`^IRX` annualized % / 100 / 252)."""
        irx = self.prices_raw["IRX"].copy()
        idx = pd.to_datetime(irx["real_date"])
        # ^IRX close is annualized yield in percent (e.g. 5.25 -> 5.25%)
        rf = (irx["close"].astype(float).clip(lower=0.0) / 100.0) / 252.0
        return pd.Series(rf.to_numpy(dtype=float), index=idx).sort_index()

    def trading_dates(self, start_date: str, end_date: str) -> list[str]:
        df = self.prices_raw["NVDA"]
        sub = df[(df["real_date"] >= start_date) & (df["real_date"] <= end_date)]
        return list(sub["real_date"])

    def build_snapshot(
        self,
        real_ticker: str,
        real_date: str,
        masked: bool = False,
        lookback_bars: int = 50,
    ) -> DayContextSnapshot:
        """Construct strictly point-in-time snapshot up to `real_date` (inclusive)."""
        profile: EntityMaskProfile = ENTITY_PROFILES[real_ticker]
        real_company = "NVIDIA Corporation" if real_ticker == "NVDA" else "Intel Corporation"

        full_df = self.prices_raw[real_ticker]
        pit_df = full_df[full_df["real_date"] <= real_date].copy()
        if len(pit_df) < lookback_bars:
            raise ValueError(f"Insufficient history for {real_ticker} at {real_date}: {len(pit_df)} bars")

        if masked:
            # Strictly causal prefix invariance: anchor price at row 0 of `pit_df` (`2023-01-03`)
            # and compute median volume strictly from `pit_df` (`real_date <= trade_date`, never future rows)!
            rebased_pit, _ = rebase_ohlcv_panel(pit_df, anchor_base=100.0, shift_days=DEFAULT_DATE_SHIFT_DAYS)
            rebased_ind = compute_technical_indicators(rebased_pit)
            pit_view = rebased_ind.tail(lookback_bars).copy()
            disp_ticker = profile.masked_ticker
            disp_company = profile.masked_company_name
            disp_date = shift_date_iso(real_date, DEFAULT_DATE_SHIFT_DAYS)
        else:
            pit_view = pit_df.tail(lookback_bars).copy()
            disp_ticker = real_ticker
            disp_company = real_company
            disp_date = real_date

        last = pit_view.iloc[-1]
        ind_dict = {
            "close": round(float(last["close"]), 4),
            "ret_1d_pct": round(float(last["ret_1d"]) * 100.0, 3),
            "ret_5d_pct": round(float(last["ret_5d"]) * 100.0, 3),
            "ret_20d_pct": round(float(last["ret_20d"]) * 100.0, 3),
            "ema_10": round(float(last["ema_10"]), 4),
            "sma_20": round(float(last["sma_20"]), 4),
            "sma_50": round(float(last["sma_50"]), 4),
            "sma_200": round(float(last["sma_200"]), 4),
            "macd": round(float(last["macd"]), 4),
            "macds": round(float(last["macds"]), 4),
            "macdh": round(float(last["macdh"]), 4),
            "rsi_14": round(float(last["rsi_14"]), 2),
            "boll_ub": round(float(last["boll_ub"]), 4),
            "boll_mid": round(float(last["boll_mid"]), 4),
            "boll_lb": round(float(last["boll_lb"]), 4),
            "atr_14": round(float(last["atr_14"]), 4),
            "roc_10_pct": round(float(last["roc_10"]), 3),
            "stoch_k": round(float(last["stoch_k"]), 2),
            "stoch_d": round(float(last["stoch_d"]), 2),
            "willr_14": round(float(last["willr_14"]), 2),
            "vwma_20": round(float(last["vwma_20"]), 4),
        }

        # Point-in-time SEC XBRL fundamentals (`filed <= real_date`)
        pit_filings = [r for r in self.xbrl_pit[real_ticker] if r["filed"] <= real_date]
        recent_filings = pit_filings[-3:]
        fund_lines = [f"### Point-in-Time SEC Financial Filings for {disp_company} ({disp_ticker}) as of {disp_date}"]
        if not recent_filings:
            fund_lines.append("No 10-Q/10-K filings available on or before this date.")
        else:
            # In masked mode, scale dollar figures to index-units (`Revenue = 100.0` at oldest shown filing,
            # preserving exact QoQ/YoY growth %, gross margin %, operating margin %, net margin %, ROE %, and Debt/Equity!)
            base_rev = next((r["revenue_usd"] for r in recent_filings if r.get("revenue_usd")), None) or 1.0
            for f in recent_filings:
                f_date = shift_date_iso(f["filed"], DEFAULT_DATE_SHIFT_DAYS) if masked else f["filed"]
                p_end = shift_date_iso(f["period_end"], DEFAULT_DATE_SHIFT_DAYS) if masked else f["period_end"]
                rev = f.get("revenue_usd")
                gp = f.get("gross_profit_usd")
                op = f.get("operating_income_usd")
                ni = f.get("net_income_usd")
                eq = f.get("equity_usd")
                ast = f.get("assets_usd")
                dbt = f.get("long_term_debt_usd") or 0.0

                gm_pct = (gp / rev * 100.0) if (rev and gp is not None) else float("nan")
                om_pct = (op / rev * 100.0) if (rev and op is not None) else float("nan")
                nm_pct = (ni / rev * 100.0) if (rev and ni is not None) else float("nan")
                de_ratio = (dbt / eq) if (eq and eq > 0) else float("nan")

                if masked:
                    rev_str = f"{(rev / base_rev * 100.0):.2f} idx-units" if rev else "n/a"
                    eq_str = f"{(eq / base_rev * 100.0):.2f} idx-units" if eq else "n/a"
                    ast_str = f"{(ast / base_rev * 100.0):.2f} idx-units" if ast else "n/a"
                else:
                    rev_str = f"${rev / 1e9:.2f}B" if rev else "n/a"
                    eq_str = f"${eq / 1e9:.2f}B" if eq else "n/a"
                    ast_str = f"${ast / 1e9:.2f}B" if ast else "n/a"

                fund_lines.append(
                    f"- **{f['form']}** (filed `{f_date}`, period end `{p_end}`): "
                    f"Revenue={rev_str}, GrossMargin={gm_pct:.1f}%, OpMargin={om_pct:.1f}%, "
                    f"NetMargin={nm_pct:.1f}%, Equity={eq_str}, Assets={ast_str}, LT_Debt/Equity={de_ratio:.2f}"
                )
        fund_md = "\n".join(fund_lines)

        # Point-in-time SEC 8-K/10-Q/10-K event disclosures & market regime news in trailing 30 calendar days
        cutoff_low = (pd.Timestamp(real_date) - pd.Timedelta(days=35)).strftime("%Y-%m-%d")
        ev_sub = [e for e in self.sec_events[real_ticker] if cutoff_low <= e["date"] <= real_date]

        spy_pit = self.prices_raw["SPY"]
        spy_row = spy_pit[spy_pit["real_date"] <= real_date].iloc[-1]
        spy_r5 = float(spy_row["ret_5d"]) * 100.0
        spy_r20 = float(spy_row["ret_20d"]) * 100.0

        ev_lines = [f"### Point-in-Time Corporate Disclosures & Market Context (trailing 35d up to {disp_date})"]
        ev_lines.append(
            f"- Broad US Equity Benchmark 5-day return: `{spy_r5:+.2f}%`, 20-day return: `{spy_r20:+.2f}%` "
            f"(benchmark RSI-14: `{float(spy_row['rsi_14']):.1f}`)."
        )
        if not ev_sub:
            ev_lines.append(f"- No new SEC 8-K/10-Q/10-K filings by {disp_company} ({disp_ticker}) in the trailing 35 days.")
        else:
            for ev in ev_sub[-6:]:
                ev_dt = shift_date_iso(ev["date"], DEFAULT_DATE_SHIFT_DAYS) if masked else ev["date"]
                hl = scrub_text(ev["headline"], profile, DEFAULT_DATE_SHIFT_DAYS) if masked else ev["headline"]
                ev_lines.append(f"- `{ev_dt}` [{ev['form']}]: {hl}")

        # Price-action bulletin (last 5 daily closes & returns)
        recent5 = pit_view.tail(5)
        bar_strs = [
            f"`{row['date']}`: Close={float(row['close']):.2f} ({float(row['ret_1d']) * 100.0:+.2f}%)"
            for _, row in recent5.iterrows()
        ]
        mkt_md = (
            f"### Market & Technical Snapshot for {disp_company} ({disp_ticker}) on {disp_date}\n"
            f"- Recent 5 daily bars: " + ", ".join(bar_strs) + "\n"
            f"- Cumulative returns: 5-day `{ind_dict['ret_5d_pct']:+.2f}%`, 20-day `{ind_dict['ret_20d_pct']:+.2f}%`\n"
            f"- Moving averages: Close=`{ind_dict['close']:.2f}`, EMA-10=`{ind_dict['ema_10']:.2f}`, "
            f"SMA-20=`{ind_dict['sma_20']:.2f}`, SMA-50=`{ind_dict['sma_50']:.2f}`, SMA-200=`{ind_dict['sma_200']:.2f}`\n"
            f"- Momentum & Oscillators: RSI-14=`{ind_dict['rsi_14']:.1f}`, MACD=`{ind_dict['macd']:.4f}` "
            f"(Signal=`{ind_dict['macds']:.4f}`, Hist=`{ind_dict['macdh']:.4f}`), ROC-10=`{ind_dict['roc_10_pct']:+.2f}%`, "
            f"Stoch(%K/%D)=`{ind_dict['stoch_k']:.1f}/{ind_dict['stoch_d']:.1f}`, Will%R-14=`{ind_dict['willr_14']:.1f}`\n"
            f"- Volatility & Volume: Bollinger(20,2)=`[{ind_dict['boll_lb']:.2f}, {ind_dict['boll_mid']:.2f}, {ind_dict['boll_ub']:.2f}]`, "
            f"ATR-14=`{ind_dict['atr_14']:.4f}`, VWMA-20=`{ind_dict['vwma_20']:.2f}`"
        )

        events_md = "\n".join(ev_lines)
        if masked:
            fund_md = scrub_text(fund_md, profile, DEFAULT_DATE_SHIFT_DAYS)
            events_md = scrub_text(events_md, profile, DEFAULT_DATE_SHIFT_DAYS)
            mkt_md = scrub_text(mkt_md, profile, DEFAULT_DATE_SHIFT_DAYS)

        return DayContextSnapshot(
            real_ticker=real_ticker,
            real_date=real_date,
            display_ticker=disp_ticker,
            display_company=disp_company,
            display_date=disp_date,
            masked=masked,
            ohlcv_window=pit_view,
            indicators_latest=ind_dict,
            fundamentals_report_md=fund_md,
            events_report_md=events_md,
            market_summary_md=mkt_md,
        )
