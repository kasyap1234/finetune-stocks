"""Builds condensed seed data for synthetic conversation generation.

Outputs fine-tuning/data/seed_data.json with:
- stock_profiles: per-company snapshot (valuation, growth, risk notes)
- sector_snapshots: aggregated benchmarks and qualitative notes
"""
from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yfinance as yf

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
TICKERS_FILE = DATA_DIR / "nifty50_tickers.json"
OUTPUT_FILE = DATA_DIR / "seed_data.json"

# Lightweight heuristics for sector commentary
SECTOR_NOTES = {
    "IT": "Export-heavy, trades at premium (24-30x P/E) when USD/INR weakens; sensitive to US tech demand.",
    "Financials": "Banks/NBFCs benefit from rising rates via NIM expansion but face credit-cycle risks.",
    "Consumer": "Steady demand, pricing power; valuations rich (35-45x P/E). Monitor rural recovery & monsoon.",
    "Energy": "Linked to crude/coal; PSU names offer yield but policy-sensitive.",
    "Automobile": "Cyclical; financing cost + commodity prices drive margins. EV capex a tailwind/drag.",
    "Pharma": "Exports + domestic demand; FDA observations drive volatility. Mid-20s P/E typical.",
    "Metals": "Global commodity cycle driven; high beta, low multiples (6-10x).",
}

def load_tickers() -> List[Dict[str, Any]]:
    with TICKERS_FILE.open() as f:
        data = json.load(f)
    return data["nifty50_stocks"]


def fetch_profile(ticker: str) -> Tuple[Dict[str, Any], str | None]:
    """Fetch minimal fundamentals for a ticker. Returns (profile, error)."""
    try:
        info = yf.Ticker(ticker)
        summary = info.info
        history = info.history(period="1y")
        price_return = None
        if not history.empty:
            start_price = history["Close"].iloc[0]
            last_price = history["Close"].iloc[-1]
            if start_price:
                price_return = (last_price - start_price) / start_price
        profile = {
            "market_cap": summary.get("marketCap"),
            "pe": summary.get("trailingPE"),
            "pb": summary.get("priceToBook"),
            "ev_ebitda": summary.get("enterpriseToEbitda"),
            "revenue_growth": summary.get("revenueGrowth"),
            "earnings_growth": summary.get("earningsGrowth"),
            "roe": summary.get("returnOnEquity"),
            "roa": summary.get("returnOnAssets"),
            "de_ratio": summary.get("debtToEquity"),
            "net_margin": summary.get("netMargins") or summary.get("profitMargins"),
            "ebit_margin": summary.get("ebitdaMargins"),
            "dividend_yield": summary.get("dividendYield"),
            "beta": summary.get("beta"),
            "price_return_1y": price_return,
        }
        return profile, None
    except Exception as exc:  # yfinance can fail intermittently
        return {}, str(exc)


def aggregate_sector_stats(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    by_sector: Dict[str, defaultdict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        sector = record["sector"]
        fundamentals = record.get("fundamentals", {})
        for key in ("pe", "pb", "roe", "net_margin"):
            value = fundamentals.get(key)
            if isinstance(value, (int, float)):
                by_sector[sector][key].append(value)
    snapshots: Dict[str, Dict[str, Any]] = {}
    for sector, metrics in by_sector.items():
        stats = {}
        for metric, values in metrics.items():
            if values:
                stats[f"median_{metric}"] = round(statistics.median(values), 2)
        stats["note"] = SECTOR_NOTES.get(sector, "No curated note yet; rely on latest management commentary and macro data.")
        snapshots[sector] = stats
    return snapshots


def main() -> None:
    print("=== Seed Data Builder ===")
    tickers = load_tickers()
    print(f"Total stocks: {len(tickers)}")

    stock_profiles: List[Dict[str, Any]] = []
    for idx, entry in enumerate(tickers, start=1):
        ticker = entry["ticker"]
        name = entry["name"]
        sector = entry.get("sector", "Unknown")
        profile, error = fetch_profile(ticker)
        stock_profiles.append(
            {
                "ticker": ticker,
                "name": name,
                "sector": sector,
                "industry": entry.get("industry"),
                "fundamentals": profile,
                "error": error,
            }
        )
        print(f"[{idx:02d}/{len(tickers)}] {ticker}: {'ok' if not error else 'error'}")
        time.sleep(0.4)  # avoid rate limits

    sector_snapshots = aggregate_sector_stats(stock_profiles)

    payload = {
        "generated_at": datetime.utcnow().isoformat(),
        "stock_profiles": stock_profiles,
        "sector_snapshots": sector_snapshots,
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w") as f:
        json.dump(payload, f, indent=2)
    print(f"Seed data written to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
