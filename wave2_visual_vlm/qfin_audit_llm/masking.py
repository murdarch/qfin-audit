"""Counterfactual entity, calendar-year, and price-scale masking (`G2` Pretraining Recall Test)
plus automated zero-tolerance transcript leak verification.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class EntityMaskProfile:
    real_ticker: str
    masked_ticker: str
    masked_company_name: str
    term_replacements: tuple[tuple[str, str], ...]
    forbidden_patterns: tuple[str, ...]


# Bijection profiles for 12-stock stratified equity universe (`NVDA` winner vs `INTC` sector laggard)
# plus common semiconductor ecosystem proper nouns so agent prompts cannot triangulate identity.
ENTITY_PROFILES: dict[str, EntityMaskProfile] = {
    "NVDA": EntityMaskProfile(
        real_ticker="NVDA",
        masked_ticker="ISSUER_A",
        masked_company_name="Alpha Compute Systems Corp.",
        term_replacements=(
            ("NVIDIA Corporation", "Alpha Compute Systems Corp."),
            ("Nvidia Corporation", "Alpha Compute Systems Corp."),
            ("NVIDIA", "Alpha Compute Systems"),
            ("Nvidia", "Alpha Compute Systems"),
            ("NVDA", "ISSUER_A"),
            ("Jensen Huang", "Executive_A"),
            ("Colette Kress", "CFO_A"),
            ("Blackwell", "Series-B Architecture"),
            ("Hopper", "Series-H Architecture"),
            ("Grace Hopper", "Series-GH Architecture"),
            ("H100", "Accelerator-100"),
            ("H200", "Accelerator-200"),
            ("B200", "Accelerator-B200"),
            ("GB200", "System-GB200"),
            ("CUDA", "ComputeStack"),
            ("GeForce", "GraphicsLine"),
            ("DGX", "ClusterBox"),
            ("Mellanox", "InterconnectSub"),
            ("Santa Clara", "Headquarters City"),
        ),
        forbidden_patterns=(
            r"\bnvda\b",
            r"\bnvidia\b",
            r"\bjensen\s+huang\b",
            r"\bcolette\s+kress\b",
            r"\bcuda\b",
            r"\bgeforce\b",
            r"\bh100\b",
            r"\bh200\b",
            r"\bblackwell\b",
        ),
    ),
    "INTC": EntityMaskProfile(
        real_ticker="INTC",
        masked_ticker="ISSUER_B",
        masked_company_name="Beta Silicon Devices Inc.",
        term_replacements=(
            ("Intel Corporation", "Beta Silicon Devices Inc."),
            ("INTEL CORP", "Beta Silicon Devices Inc."),
            ("Intel Foundry", "Beta Silicon Foundry"),
            ("Intel", "Beta Silicon"),
            ("INTC", "ISSUER_B"),
            ("Pat Gelsinger", "Executive_B1"),
            ("Patrick Gelsinger", "Executive_B1"),
            ("Lip-Bu Tan", "Executive_B2"),
            ("David Zinsner", "CFO_B"),
            ("Xeon", "ServerChip-X"),
            ("Gaudi", "AccelChip-G"),
            ("Core Ultra", "ClientChip-U"),
            ("Lunar Lake", "Arch-LL"),
            ("Panther Lake", "Arch-PL"),
            ("18A", "Node-18"),
            ("20A", "Node-20"),
            ("Mobileye", "AutoVisionSub"),
            ("Altera", "LogicSub"),
            ("Santa Clara", "Headquarters City"),
        ),
        forbidden_patterns=(
            r"\bintc\b",
            r"\bintel\b",
            r"\bgelsinger\b",
            r"\blip-bu\s+tan\b",
            r"\bxeon\b",
            r"\bgaudi\b",
            r"\bmobileye\b",
            r"\baltera\b",
            r"\blunar\s+lake\b",
        ),
    ),
    "META": EntityMaskProfile(
        real_ticker="META",
        masked_ticker="ISSUER_03",
        masked_company_name="Series-03 Holdings Corp.",
        term_replacements=(("Meta Platforms", "Series-03 Holdings"), ("Facebook", "Series-03"), ("META", "ISSUER_03")),
        forbidden_patterns=(r"\bmeta\b", r"\bmeta\s+platforms\b", r"\bfacebook\b", r"\bzuckerberg\b"),
    ),
    "AMZN": EntityMaskProfile(
        real_ticker="AMZN",
        masked_ticker="ISSUER_04",
        masked_company_name="Series-04 Commerce Corp.",
        term_replacements=(("Amazon.com", "Series-04 Commerce"), ("Amazon", "Series-04"), ("AMZN", "ISSUER_04")),
        forbidden_patterns=(r"\bamzn\b", r"\bamazon\b", r"\bbezos\b", r"\bjassy\b"),
    ),
    "LLY": EntityMaskProfile(
        real_ticker="LLY",
        masked_ticker="ISSUER_05",
        masked_company_name="Series-05 Therapeutics Corp.",
        term_replacements=(("Eli Lilly", "Series-05 Therapeutics"), ("LLY", "ISSUER_05")),
        forbidden_patterns=(r"\blly\b", r"\beli\s+lilly\b", r"\bmounjaro\b", r"\bzepbound\b"),
    ),
    "CAT": EntityMaskProfile(
        real_ticker="CAT",
        masked_ticker="ISSUER_06",
        masked_company_name="Series-06 Industrials Corp.",
        term_replacements=(("Caterpillar", "Series-06 Industrials"), ("CAT", "ISSUER_06")),
        # Exclude lowercase idiom 'dead cat' while strictly catching CAT / Caterpillar ticker & name leaks
        forbidden_patterns=(r"(?<!dead\s)\bcat\b", r"\bcaterpillar\b"),
    ),
    "JPM": EntityMaskProfile(
        real_ticker="JPM",
        masked_ticker="ISSUER_07",
        masked_company_name="Series-07 Financial Corp.",
        term_replacements=(("JPMorgan", "Series-07 Financial"), ("JPM", "ISSUER_07")),
        forbidden_patterns=(r"\bjpm\b", r"\bjpmorgan\b", r"\bdimon\b"),
    ),
    "XOM": EntityMaskProfile(
        real_ticker="XOM",
        masked_ticker="ISSUER_08",
        masked_company_name="Series-08 Energy Corp.",
        term_replacements=(("Exxon Mobil", "Series-08 Energy"), ("Exxon", "Series-08"), ("XOM", "ISSUER_08")),
        forbidden_patterns=(r"\bxom\b", r"\bexxon\b"),
    ),
    "WMT": EntityMaskProfile(
        real_ticker="WMT",
        masked_ticker="ISSUER_09",
        masked_company_name="Series-09 Retail Corp.",
        term_replacements=(("Walmart", "Series-09 Retail"), ("WMT", "ISSUER_09")),
        forbidden_patterns=(r"\bwmt\b", r"\bwalmart\b"),
    ),
    "PYPL": EntityMaskProfile(
        real_ticker="PYPL",
        masked_ticker="ISSUER_10",
        masked_company_name="Series-10 Payments Corp.",
        term_replacements=(("PayPal", "Series-10 Payments"), ("PYPL", "ISSUER_10")),
        forbidden_patterns=(r"\bpypl\b", r"\bpaypal\b"),
    ),
    "PFE": EntityMaskProfile(
        real_ticker="PFE",
        masked_ticker="ISSUER_11",
        masked_company_name="Series-11 Pharma Corp.",
        term_replacements=(("Pfizer", "Series-11 Pharma"), ("PFE", "ISSUER_11")),
        forbidden_patterns=(r"\bpfe\b", r"\bpfizer\b"),
    ),
    "NKE": EntityMaskProfile(
        real_ticker="NKE",
        masked_ticker="ISSUER_12",
        masked_company_name="Series-12 Apparel Corp.",
        term_replacements=(("Nike", "Series-12 Apparel"), ("NKE", "ISSUER_12")),
        forbidden_patterns=(r"\bnke\b", r"\bnike\b"),
    ),
}

# Exact 4018-day (-11 year, weekday-preserving: 4018 == 574 * 7) offset:
# Every Monday maps to a Monday ~11 years earlier (`2024-01-02 Tue` -> `2013-01-01 Tue`),
# preserving weekday structure while shifting out of the 2023-2026 AI narrative era!
DEFAULT_DATE_SHIFT_DAYS = -4018


def shift_date_iso(date_str: str, shift_days: int = DEFAULT_DATE_SHIFT_DAYS) -> str:
    """Shift an ISO `YYYY-MM-DD` date string by `shift_days` (default `-4018`, exact multiple of 7)."""
    ts = pd.Timestamp(date_str) + pd.Timedelta(days=int(shift_days))
    return ts.strftime("%Y-%m-%d")


def unshift_date_iso(masked_date_str: str, shift_days: int = DEFAULT_DATE_SHIFT_DAYS) -> str:
    """Invert `shift_date_iso` back to the real market date."""
    ts = pd.Timestamp(masked_date_str) - pd.Timedelta(days=int(shift_days))
    return ts.strftime("%Y-%m-%d")


def scrub_text(
    text: str,
    profile: EntityMaskProfile,
    shift_days: int = DEFAULT_DATE_SHIFT_DAYS,
    scale_factor: float | None = None,
) -> str:
    """ deterministically scrub entity identifiers, ISO dates, and bare 2020-2026 year tokens from text."""
    out = str(text)

    # 1. Shift full ISO dates `YYYY-MM-DD` first
    def _replace_iso(match: re.Match[str]) -> str:
        raw_dt = match.group(0)
        try:
            return shift_date_iso(raw_dt, shift_days=shift_days)
        except Exception:
            return raw_dt

    out = re.sub(r"\b(201\d|202\d)-\d{2}-\d{2}\b", _replace_iso, out)

    # 2. Shift fiscal/calendar year mentions (`FY2024` -> `FY2013`, `2024` -> `2013`, etc.)
    year_delta = round(shift_days / 365.25)  # -11

    def _replace_fy(match: re.Match[str]) -> str:
        prefix = match.group(1)
        yr = int(match.group(2))
        return f"{prefix}{yr + year_delta}"

    out = re.sub(r"\b(FY|CY|Q[1-4]\s*)(202[0-7])\b", _replace_fy, out)
    out = re.sub(
        r"\b(202[0-7])\b",
        lambda m: str(int(m.group(1)) + year_delta),
        out,
    )

    # 3. Replace entity proper nouns (longest-first, case-insensitive where appropriate)
    sorted_terms = sorted(profile.term_replacements, key=lambda kv: len(kv[0]), reverse=True)
    for src, dst in sorted_terms:
        pattern = re.compile(r"\b" + re.escape(src) + r"\b", flags=re.IGNORECASE)
        out = pattern.sub(dst, out)

    return out


def rebase_ohlcv_panel(
    df: pd.DataFrame,
    anchor_base: float = 100.0,
    volume_base: float = 1_000_000.0,
    shift_days: int = DEFAULT_DATE_SHIFT_DAYS,
    as_of_date: str | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Rebase an OHLCV DataFrame so `adj_close` at row 0 equals `anchor_base` (100.00),
    preserving every single daily return (`r_cc`, `r_co`, `r_oc`), candlestick body/wick ratio,
    RSI, %B, Stochastic, Williams %R, and ROC identically while hiding nominal share price & share volume!

    Strictly causal prefix invariance: when `as_of_date` is provided (or when `df` is already
    sliced to `date <= as_of_date`), both `p0` and `vol_med` are computed strictly from bars
    on or before `as_of_date`, ensuring zero future-volume or future-price information enters
    any historical masked snapshot.

    Also shifts the date column/index by `shift_days` (`-4018` days, preserving exact weekday).
    """
    work = df.copy()
    if "date" in work.columns:
        work["date"] = pd.to_datetime(work["date"])
        work = work.sort_values("date").reset_index(drop=True)
    else:
        work = work.sort_index().reset_index().rename(columns={"index": "date"})

    if as_of_date is not None:
        cutoff = pd.Timestamp(as_of_date)
        work = work[work["date"] <= cutoff].reset_index(drop=True)
        if work.empty:
            raise ValueError(f"Empty OHLCV prefix for as_of_date={as_of_date}")

    # Convert raw OHLC onto consistent split/dividend-adjusted basis first so pre-split nominal jumps
    # (e.g. NVDA 10-for-1 June 2024 split from $1,200 -> $120) never betray the stock!
    if "adj_close" in work.columns and "close" in work.columns:
        adj_ratio = work["adj_close"].astype(float) / work["close"].astype(float)
    else:
        adj_ratio = pd.Series(1.0, index=work.index)

    adj_o = work["open"].astype(float) * adj_ratio
    adj_h = work["high"].astype(float) * adj_ratio
    adj_l = work["low"].astype(float) * adj_ratio
    adj_c = work["adj_close"].astype(float) if "adj_close" in work.columns else work["close"].astype(float)

    p0 = float(adj_c.iloc[0])
    if p0 <= 0:
        raise ValueError(f"Non-positive initial price {p0} in rebase_ohlcv_panel")
    price_mult = float(anchor_base) / p0

    vol_med = float(work["volume"].astype(float).median())
    vol_mult = (float(volume_base) / vol_med) if vol_med > 0 else 1.0

    masked = pd.DataFrame(
        {
            "date": (work["date"] + pd.Timedelta(days=int(shift_days))).dt.strftime("%Y-%m-%d"),
            "real_date": work["date"].dt.strftime("%Y-%m-%d"),
            "open": (adj_o * price_mult).round(6),
            "high": (adj_h * price_mult).round(6),
            "low": (adj_l * price_mult).round(6),
            "close": (adj_c * price_mult).round(6),
            "adj_close": (adj_c * price_mult).round(6),
            "volume": (work["volume"].astype(float) * vol_mult).round(0),
        }
    )
    meta = {
        "initial_adj_close": p0,
        "price_multiplier": price_mult,
        "median_volume": vol_med,
        "volume_multiplier": vol_mult,
        "shift_days": int(shift_days),
    }
    return masked, meta


def verify_zero_leak_transcript(
    transcript_text: str,
    profile: EntityMaskProfile,
    unshifted_years: tuple[str, ...] = ("2023", "2024", "2025", "2026"),
) -> list[str]:
    """Zero-tolerance G2 entity leak audit over BOTH prompts and LLM completions,
    plus separate tracking of hallucinated modern year strings.
    """
    violations: list[str] = []
    text = str(transcript_text)

    for pat in profile.forbidden_patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            violations.append(f"entity_leak:{pat}->'{m.group(0)}'")

    for yr in unshifted_years:
        m = re.search(r"\b" + re.escape(yr) + r"\b", text)
        if m:
            violations.append(f"unshifted_year_leak:{yr}")

    return violations


def verify_prompt_input_zero_leak(
    prompt_text: str,
    profile: EntityMaskProfile,
    unshifted_years: tuple[str, ...] = ("2023", "2024", "2025", "2026"),
) -> list[str]:
    """Verify strictly that NO prompt input fed from our data/scrubber contains any entity or unshifted year."""
    return verify_zero_leak_transcript(prompt_text, profile, unshifted_years=unshifted_years)
