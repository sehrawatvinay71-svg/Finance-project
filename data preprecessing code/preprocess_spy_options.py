"""Clean the Kaggle SPY 2010-2023 EOD option-chain Parquet files.

Outputs one processed Parquet file per year. The raw source is in a wide
format (call and put columns on the same row); the processed data keeps the
out-of-the-money side of each strike and converts it to one option per row.

The script also downloads historical SPY dividends and the 13-week Treasury
bill yield (^IRX) through yfinance. These are cached in daily_market_inputs.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yfinance as yf


YEARS = tuple(range(2010, 2024))
TRAIN_YEARS = set(range(2010, 2021))
VALIDATION_YEARS = {2021, 2022}
TEST_YEARS = {2023}

SOURCE_COLUMNS = [
    "[QUOTE_DATE]",
    "[UNDERLYING_LAST]",
    "[EXPIRE_DATE]",
    "[DTE]",
    "[STRIKE]",
    "[C_BID]",
    "[C_ASK]",
    "[C_LAST]",
    "[C_VOLUME]",
    "[C_IV]",
    "[C_DELTA]",
    "[C_GAMMA]",
    "[C_VEGA]",
    "[C_THETA]",
    "[C_RHO]",
    "[P_BID]",
    "[P_ASK]",
    "[P_LAST]",
    "[P_VOLUME]",
    "[P_IV]",
    "[P_DELTA]",
    "[P_GAMMA]",
    "[P_VEGA]",
    "[P_THETA]",
    "[P_RHO]",
]

FINAL_COLUMNS = [
    "contract_id",
    "option_symbol_key",
    "ticker",
    "quote_date",
    "expiration",
    "option_type",
    "split",
    "spot",
    "strike",
    "moneyness",
    "log_moneyness",
    "maturity_days",
    "maturity_years",
    "risk_free_rate",
    "dividend_yield",
    "initial_volatility",
    "initial_variance",
    "target_price",
    "bs_price",
    "absolute_spot",
    "absolute_strike",
    "bid",
    "ask",
    "mid_price",
    "last_price",
    "volume",
    "market_implied_volatility",
    "delta",
    "gamma",
    "vega",
    "theta",
    "rho",
    "relative_spread",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Folder containing spy_eod_2010.parquet ... spy_eod_2023.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Output folder; defaults to the script folder",
    )
    parser.add_argument("--min-dte", type=int, default=7)
    parser.add_argument("--max-dte", type=int, default=365)
    parser.add_argument("--min-moneyness", type=float, default=0.80)
    parser.add_argument("--max-moneyness", type=float, default=1.20)
    parser.add_argument("--max-relative-spread", type=float, default=0.25)
    parser.add_argument("--min-iv", type=float, default=0.03)
    parser.add_argument("--max-iv", type=float, default=2.00)
    return parser.parse_args()


def normal_cdf(x: np.ndarray) -> np.ndarray:
    """Fast normal CDF approximation without a SciPy dependency."""
    x = np.asarray(x, dtype=float)
    z = np.abs(x)
    t = 1.0 / (1.0 + 0.2316419 * z)
    polynomial = t * (
        0.319381530
        + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))
    )
    density = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    positive = 1.0 - density * polynomial
    return np.where(x >= 0.0, positive, 1.0 - positive)


def black_scholes_price(
    spot: np.ndarray,
    strike: np.ndarray,
    maturity: np.ndarray,
    rate: np.ndarray,
    dividend_yield: np.ndarray,
    sigma: np.ndarray,
    option_type: np.ndarray,
) -> np.ndarray:
    spot = np.maximum(np.asarray(spot, dtype=float), 1e-12)
    strike = np.maximum(np.asarray(strike, dtype=float), 1e-12)
    maturity = np.maximum(np.asarray(maturity, dtype=float), 1e-8)
    rate = np.asarray(rate, dtype=float)
    dividend_yield = np.asarray(dividend_yield, dtype=float)
    sigma = np.maximum(np.asarray(sigma, dtype=float), 1e-6)
    sqrt_t = np.sqrt(maturity)
    d1 = (
        np.log(spot / strike)
        + (rate - dividend_yield + 0.5 * sigma * sigma) * maturity
    ) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    discounted_spot = spot * np.exp(-dividend_yield * maturity)
    discounted_strike = strike * np.exp(-rate * maturity)
    call = discounted_spot * normal_cdf(d1) - discounted_strike * normal_cdf(d2)
    put = discounted_strike * normal_cdf(-d2) - discounted_spot * normal_cdf(-d1)
    return np.where(np.asarray(option_type) == "call", call, put)


def validate_inputs(input_dir: Path) -> list[Path]:
    paths = [input_dir / f"spy_eod_{year}.parquet" for year in YEARS]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing source files: {missing}")

    first_schema = pq.ParquetFile(paths[0]).schema_arrow
    inconsistent = [
        str(path)
        for path in paths[1:]
        if not pq.ParquetFile(path).schema_arrow.equals(first_schema)
    ]
    if inconsistent:
        raise ValueError(f"Parquet schemas are inconsistent: {inconsistent}")
    return paths


def collect_quote_dates(paths: list[Path]) -> pd.DatetimeIndex:
    date_parts: list[pd.Series] = []
    for path in paths:
        table = pq.read_table(path, columns=["[QUOTE_DATE]"])
        dates = pd.to_datetime(table.column(0).to_pandas(), errors="coerce")
        date_parts.append(pd.Series(dates.dropna().unique()))
    combined = pd.concat(date_parts, ignore_index=True)
    return pd.DatetimeIndex(combined.dropna().unique()).sort_values()


def download_market_inputs(
    quote_dates: pd.DatetimeIndex,
    output_path: Path,
) -> pd.DataFrame:
    if output_path.exists():
        cached = pd.read_parquet(output_path)
        cached["quote_date"] = pd.to_datetime(cached["quote_date"])
        if set(quote_dates.date).issubset(set(cached["quote_date"].dt.date)):
            print(f"Using cached market inputs: {output_path}")
            return cached

    start = (quote_dates.min() - pd.Timedelta(days=370)).strftime("%Y-%m-%d")
    end = (quote_dates.max() + pd.Timedelta(days=7)).strftime("%Y-%m-%d")

    print("Downloading SPY dividend history and ^IRX risk-free proxy...")
    spy = yf.Ticker("SPY").history(
        start=start,
        end=end,
        interval="1d",
        auto_adjust=False,
        actions=True,
    )
    irx = yf.Ticker("^IRX").history(
        start=start,
        end=end,
        interval="1d",
        auto_adjust=False,
        actions=False,
    )
    if spy.empty or irx.empty:
        raise RuntimeError("SPY or ^IRX historical market inputs could not be downloaded.")

    spy.index = pd.DatetimeIndex(spy.index).tz_localize(None).normalize()
    irx.index = pd.DatetimeIndex(irx.index).tz_localize(None).normalize()
    spy = spy[~spy.index.duplicated(keep="last")].sort_index()
    irx = irx[~irx.index.duplicated(keep="last")].sort_index()

    dividends = spy.get("Dividends", pd.Series(0.0, index=spy.index)).fillna(0.0)
    trailing_dividends = dividends.rolling("365D", min_periods=1).sum()

    result = pd.DataFrame({"quote_date": quote_dates})
    result = result.set_index("quote_date")
    result["spy_close"] = spy["Close"].reindex(quote_dates, method="ffill")
    result["trailing_12m_dividends"] = trailing_dividends.reindex(
        quote_dates, method="ffill"
    )
    result["risk_free_rate"] = (
        irx["Close"].reindex(quote_dates, method="ffill") / 100.0
    )
    result = result.reset_index()

    if result[["trailing_12m_dividends", "risk_free_rate"]].isna().any().any():
        raise RuntimeError("Market inputs contain missing dividend or risk-free values.")

    result.to_parquet(output_path, index=False)
    return result


def split_for_year(year: int) -> str:
    if year in TRAIN_YEARS:
        return "train"
    if year in VALIDATION_YEARS:
        return "validation"
    if year in TEST_YEARS:
        return "test"
    raise ValueError(f"No split configured for year {year}")


def read_source(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path, columns=SOURCE_COLUMNS)
    frame.columns = [column.strip().strip("[]") for column in frame.columns]
    frame["QUOTE_DATE"] = pd.to_datetime(frame["QUOTE_DATE"], errors="coerce")
    frame["EXPIRE_DATE"] = pd.to_datetime(frame["EXPIRE_DATE"], errors="coerce")
    numeric_columns = [column for column in frame.columns if column not in {"QUOTE_DATE", "EXPIRE_DATE"}]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def daily_initial_volatility(frame: pd.DataFrame) -> pd.Series:
    """Estimate each date's initial volatility from liquid near-ATM 20-45 DTE quotes."""
    moneyness = frame["STRIKE"] / frame["UNDERLYING_LAST"]
    is_call = frame["STRIKE"] >= frame["UNDERLYING_LAST"]
    iv = np.where(is_call, frame["C_IV"], frame["P_IV"])
    bid = np.where(is_call, frame["C_BID"], frame["P_BID"])
    ask = np.where(is_call, frame["C_ASK"], frame["P_ASK"])
    mid = (bid + ask) / 2.0
    relative_spread = (ask - bid) / np.where(mid > 0.0, mid, np.nan)

    candidates = pd.DataFrame(
        {
            "quote_date": frame["QUOTE_DATE"],
            "dte": frame["DTE"],
            "moneyness": moneyness,
            "iv": iv,
            "bid": bid,
            "ask": ask,
            "relative_spread": relative_spread,
        }
    )
    valid = candidates[
        candidates["dte"].between(20, 45)
        & candidates["moneyness"].between(0.97, 1.03)
        & candidates["iv"].between(0.03, 2.00)
        & (candidates["bid"] > 0.0)
        & (candidates["ask"] >= candidates["bid"])
        & (candidates["relative_spread"] <= 0.25)
    ]
    primary = valid.groupby("quote_date")["iv"].median()

    fallback_pool = candidates[
        candidates["dte"].between(7, 90)
        & candidates["moneyness"].between(0.90, 1.10)
        & candidates["iv"].between(0.03, 2.00)
        & (candidates["bid"] > 0.0)
        & (candidates["ask"] >= candidates["bid"])
    ].copy()
    fallback_pool["score"] = (
        np.abs(np.log(fallback_pool["moneyness"]))
        + np.abs(fallback_pool["dte"] - 30.0) / 365.0
    )
    fallback = (
        fallback_pool.sort_values(["quote_date", "score"])
        .groupby("quote_date", sort=False)["iv"]
        .first()
    )
    return primary.combine_first(fallback).rename("initial_volatility")


def process_year(
    source_path: Path,
    year: int,
    market_inputs: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, object]]:
    raw = read_source(source_path)
    raw_rows = len(raw)
    raw = raw.dropna(subset=["QUOTE_DATE", "EXPIRE_DATE", "UNDERLYING_LAST", "STRIKE", "DTE"])
    raw = raw[(raw["UNDERLYING_LAST"] > 0.0) & (raw["STRIKE"] > 0.0)].copy()
    raw["moneyness"] = raw["STRIKE"] / raw["UNDERLYING_LAST"]

    initial_vol = daily_initial_volatility(raw)

    base = raw[
        raw["DTE"].between(args.min_dte, args.max_dte)
        & raw["moneyness"].between(args.min_moneyness, args.max_moneyness)
    ].copy()
    is_call = base["STRIKE"] >= base["UNDERLYING_LAST"]
    base["option_type"] = np.where(is_call, "call", "put")

    side_columns = {
        "bid": ("C_BID", "P_BID"),
        "ask": ("C_ASK", "P_ASK"),
        "last_price": ("C_LAST", "P_LAST"),
        "volume": ("C_VOLUME", "P_VOLUME"),
        "market_implied_volatility": ("C_IV", "P_IV"),
        "delta": ("C_DELTA", "P_DELTA"),
        "gamma": ("C_GAMMA", "P_GAMMA"),
        "vega": ("C_VEGA", "P_VEGA"),
        "theta": ("C_THETA", "P_THETA"),
        "rho": ("C_RHO", "P_RHO"),
    }
    for destination, (call_column, put_column) in side_columns.items():
        base[destination] = np.where(is_call, base[call_column], base[put_column])

    base["mid_price"] = (base["bid"] + base["ask"]) / 2.0
    base["relative_spread"] = (base["ask"] - base["bid"]) / base["mid_price"]
    base["volume"] = base["volume"].fillna(0.0)

    clean = base[
        (base["bid"] > 0.0)
        & (base["ask"] >= base["bid"])
        & (base["mid_price"] > 0.0)
        & (base["relative_spread"] <= args.max_relative_spread)
        & base["market_implied_volatility"].between(args.min_iv, args.max_iv)
    ].copy()

    clean = clean.merge(
        initial_vol.reset_index(),
        left_on="QUOTE_DATE",
        right_on="quote_date",
        how="left",
        validate="many_to_one",
    ).drop(columns=["quote_date"])

    year_market = market_inputs.copy()
    year_market["quote_date"] = pd.to_datetime(year_market["quote_date"])
    clean = clean.merge(
        year_market[["quote_date", "trailing_12m_dividends", "risk_free_rate"]],
        left_on="QUOTE_DATE",
        right_on="quote_date",
        how="left",
        validate="many_to_one",
    ).drop(columns=["quote_date"])

    clean["dividend_yield"] = (
        clean["trailing_12m_dividends"] / clean["UNDERLYING_LAST"]
    ).clip(lower=0.0, upper=0.20)
    clean = clean.dropna(subset=["initial_volatility", "risk_free_rate", "dividend_yield"])

    clean["ticker"] = "SPY"
    clean["quote_date"] = clean["QUOTE_DATE"].dt.strftime("%Y-%m-%d")
    clean["expiration"] = clean["EXPIRE_DATE"].dt.strftime("%Y-%m-%d")
    clean["split"] = split_for_year(year)
    clean["absolute_spot"] = clean["UNDERLYING_LAST"]
    clean["absolute_strike"] = clean["STRIKE"]
    clean["spot"] = 1.0
    clean["strike"] = clean["moneyness"]
    clean["log_moneyness"] = np.log(clean["moneyness"])
    clean["maturity_days"] = clean["DTE"].round().astype("int16")
    clean["maturity_years"] = clean["maturity_days"] / 365.0
    clean["initial_variance"] = clean["initial_volatility"] ** 2
    clean["target_price"] = clean["mid_price"] / clean["absolute_spot"]
    clean["bs_price"] = black_scholes_price(
        clean["spot"].to_numpy(),
        clean["strike"].to_numpy(),
        clean["maturity_years"].to_numpy(),
        clean["risk_free_rate"].to_numpy(),
        clean["dividend_yield"].to_numpy(),
        clean["initial_volatility"].to_numpy(),
        clean["option_type"].to_numpy(),
    )

    strike_text = clean["absolute_strike"].map(lambda value: f"{value:.3f}")
    side_text = np.where(clean["option_type"] == "call", "C", "P")
    clean["option_symbol_key"] = (
        "SPY|" + clean["expiration"] + "|" + side_text + "|" + strike_text
    )
    clean["contract_id"] = (
        "SPY|"
        + clean["quote_date"]
        + "|"
        + clean["expiration"]
        + "|"
        + side_text
        + "|"
        + strike_text
    )

    clean = clean.sort_values(
        ["quote_date", "expiration", "absolute_strike", "option_type"],
        kind="stable",
    ).reset_index(drop=True)
    final = clean[FINAL_COLUMNS].copy()

    required = [
        "contract_id",
        "quote_date",
        "expiration",
        "option_type",
        "spot",
        "strike",
        "maturity_years",
        "risk_free_rate",
        "dividend_yield",
        "initial_variance",
        "target_price",
        "bs_price",
    ]
    if final[required].isna().any().any():
        raise ValueError(f"Required values are missing in processed year {year}")
    if not final["contract_id"].is_unique:
        raise ValueError(f"Duplicate observation IDs found in year {year}")
    if not ((final["bid"] > 0) & (final["ask"] >= final["bid"])).all():
        raise ValueError(f"Invalid bid/ask quote survived in year {year}")

    error = final["bs_price"] - final["target_price"]
    summary = {
        "year": year,
        "split": split_for_year(year),
        "raw_wide_rows": int(raw_rows),
        "clean_option_rows": int(len(final)),
        "unique_quote_dates": int(final["quote_date"].nunique()),
        "date_start": final["quote_date"].min(),
        "date_end": final["quote_date"].max(),
        "mean_initial_volatility": float(final["initial_volatility"].mean()),
        "black_scholes_mae_normalized": float(error.abs().mean()),
        "black_scholes_mae_dollars": float(
            (error.abs() * final["absolute_spot"]).mean()
        ),
    }
    return final, summary


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = validate_inputs(input_dir)
    quote_dates = collect_quote_dates(paths)
    market_inputs = download_market_inputs(
        quote_dates,
        output_dir / "daily_market_inputs.parquet",
    )

    yearly_summaries: list[dict[str, object]] = []
    for year, source_path in zip(YEARS, paths):
        print(f"Processing {year}: {source_path.name}")
        processed, summary = process_year(
            source_path,
            year,
            market_inputs,
            args,
        )
        split = split_for_year(year)
        output_path = output_dir / f"spy_options_{split}_{year}.parquet"
        processed.to_parquet(output_path, index=False, compression="zstd")
        yearly_summaries.append(summary)
        print(f"  saved {len(processed):,} rows -> {output_path.name}")

    total_clean = sum(item["clean_option_rows"] for item in yearly_summaries)
    summary = {
        "source": "Kaggle SPY EOD options Parquet archive, 2010-2023",
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "raw_format": "one row per quote-date/expiry/strike with call and put columns",
        "processed_format": "one out-of-the-money option quote per row",
        "filters": {
            "dte": [args.min_dte, args.max_dte],
            "moneyness": [args.min_moneyness, args.max_moneyness],
            "maximum_relative_spread": args.max_relative_spread,
            "implied_volatility": [args.min_iv, args.max_iv],
            "bid_rule": "bid > 0 and ask >= bid",
            "option_selection": "OTM call when strike >= spot, otherwise OTM put",
        },
        "splits": {
            "train": "2010-2020",
            "validation": "2021-2022",
            "test": "2023",
        },
        "initial_variance": (
            "square of the same-date median liquid near-ATM 20-45 DTE implied volatility; "
            "nearest liquid 7-90 DTE quote is fallback"
        ),
        "risk_free_rate": "daily ^IRX 13-week Treasury-bill yield divided by 100",
        "dividend_yield": "trailing-12-month SPY cash dividends divided by quote-date spot",
        "black_scholes_baseline": "European OTM option price using daily initial volatility",
        "total_clean_option_rows": int(total_clean),
        "yearly": yearly_summaries,
    }
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(f"\nCompleted: {total_clean:,} clean option observations")
    print(f"Outputs: {output_dir}")


if __name__ == "__main__":
    main()
