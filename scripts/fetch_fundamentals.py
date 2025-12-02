"""
Script to fetch Nifty 50 company fundamentals from yfinance.
Saves comprehensive financial data for all 50 stocks.
"""

import json
import time
from pathlib import Path
from typing import Dict, Any, List
import yfinance as yf
import pandas as pd
from datetime import datetime
import traceback

# Setup paths
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR.parent / "data"
TICKERS_FILE = DATA_DIR / "nifty50_tickers.json"
OUTPUT_DIR = DATA_DIR / "raw_fundamentals"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_tickers() -> List[Dict[str, str]]:
    """Load Nifty 50 tickers from JSON file."""
    with open(TICKERS_FILE, 'r') as f:
        data = json.load(f)
    return data['nifty50_stocks']


def fetch_stock_data(ticker: str, company_name: str, max_retries: int = 3) -> Dict[str, Any]:
    """
    Fetch comprehensive fundamental data for a single stock.
    
    Args:
        ticker: NSE ticker symbol (e.g., 'TCS.NS')
        company_name: Full company name
        max_retries: Number of retry attempts on failure
        
    Returns:
        Dictionary containing stock fundamentals or error info
    """
    print(f"Fetching data for {company_name} ({ticker})...", end=" ")
    
    for attempt in range(max_retries):
        try:
            # Create ticker object
            stock = yf.Ticker(ticker)
            
            # Fetch basic info
            info = stock.info
            
            # Fetch financials
            financials = stock.financials
            quarterly_financials = stock.quarterly_financials
            
            # Fetch balance sheet
            balance_sheet = stock.balance_sheet
            quarterly_balance = stock.quarterly_balance_sheet
            
            # Fetch cash flow
            cashflow = stock.cashflow
            quarterly_cashflow = stock.quarterly_cashflow
            
            # Fetch historical price data
            history = stock.history(period="max")
            
            # Prepare fundamental data
            stock_data = {
                "ticker": ticker,
                "company_name": company_name,
                "last_updated": datetime.now().isoformat(),
                "basic_info": {
                    "sector": info.get("sector"),
                    "industry": info.get("industry"),
                    "market_cap": info.get("marketCap"),
                    "52_week_high": info.get("fiftyTwoWeekHigh"),
                    "52_week_low": info.get("fiftyTwoWeekLow"),
                    "current_price": info.get("currentPrice"),
                    "currency": info.get("currency"),
                },
                "valuation_metrics": {
                    "pe_ratio": info.get("trailingPE"),
                    "peg_ratio": info.get("pegRatio"),
                    "pb_ratio": info.get("priceToBook"),
                    "ps_ratio": info.get("priceToSalesTrailing12Months"),
                    "ev_to_revenue": info.get("enterpriseToRevenue"),
                    "ev_to_ebitda": info.get("enterpriseToEbitda"),
                    "dividend_yield": info.get("dividendYield"),
                },
                "profitability": {
                    "profit_margin": info.get("profitMargins"),
                    "operating_margin": info.get("operatingMargins"),
                    "roe": info.get("returnOnEquity"),
                    "roa": info.get("returnOnAssets"),
                },
                "financial_health": {
                    "current_ratio": info.get("currentRatio"),
                    "quick_ratio": info.get("quickRatio"),
                    "debt_to_equity": info.get("debtToEquity"),
                    "total_debt": info.get("totalDebt"),
                    "total_cash": info.get("totalCash"),
                    "free_cash_flow": info.get("freeCashflow"),
                },
                "growth": {
                    "revenue_growth": info.get("revenueGrowth"),
                    "earnings_growth": info.get("earningsGrowth"),
                    "earnings_per_share": info.get("trailingEps"),
                    "book_value": info.get("bookValue"),
                },
                "trading_metrics": {
                    "beta": info.get("beta"),
                    "52_week_change": info.get("fiftyTwoWeekChange"),
                    "avg_volume": info.get("averageVolume"),
                    "avg_volume_10d": info.get("averageVolume10days"),
                },
                "other_metrics": {
                    "shares_outstanding": info.get("sharesOutstanding"),
                    "shares_float": info.get("floatShares"),
                    "employees": info.get("fullTimeEmployees"),
                    "founded_year": info.get("founded"),
                },
                "financial_statements": {
                    "financials_available": bool(len(financials) > 0),
                    "quarterly_financials_available": bool(len(quarterly_financials) > 0),
                    "balance_sheet_available": bool(len(balance_sheet) > 0),
                    "cashflow_available": bool(len(cashflow) > 0),
                    "price_history_years": len(history) // 252 if len(history) > 0 else 0,
                },
            }
            
            # Convert DataFrames to JSON-serializable format
            if len(financials) > 0:
                stock_data["latest_financials"] = {
                    "ttm": financials.iloc[:, 0].to_dict() if len(financials.columns) > 0 else {}
                }
            
            if len(history) > 0:
                # Get latest price history
                stock_data["latest_price_data"] = {
                    "current_date": history.index[-1].strftime("%Y-%m-%d"),
                    "close": float(history['Close'].iloc[-1]),
                    "high_52w": float(history['Close'].max()),
                    "low_52w": float(history['Close'].min()),
                }
            
            print("✓")
            return stock_data
            
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"Retry {attempt + 1}...", end=" ")
                time.sleep(2)
            else:
                print(f"✗ Error: {str(e)}")
                return {
                    "ticker": ticker,
                    "company_name": company_name,
                    "error": str(e),
                    "last_updated": datetime.now().isoformat(),
                }


def main():
    """Main execution function."""
    print("=" * 60)
    print("Nifty 50 Fundamentals Fetcher")
    print("=" * 60)
    print()
    
    # Load ticker list
    tickers = load_tickers()
    print(f"Found {len(tickers)} stocks to fetch\n")
    
    all_data = []
    successful = 0
    failed = 0
    
    # Fetch data for each stock
    for i, stock in enumerate(tickers, 1):
        ticker = stock['ticker']
        company_name = stock['name']
        sector = stock['sector']
        
        stock_data = fetch_stock_data(ticker, company_name)
        all_data.append(stock_data)
        
        if "error" not in stock_data:
            successful += 1
        else:
            failed += 1
        
        # Add delay between requests to avoid rate limiting
        if i < len(tickers):
            time.sleep(1)
        
        # Print progress
        if i % 10 == 0:
            print(f"Progress: {i}/{len(tickers)} ({successful} successful, {failed} failed)\n")
    
    # Save all data to JSON file
    output_file = OUTPUT_DIR / f"nifty50_fundamentals_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, 'w') as f:
        json.dump(all_data, f, indent=2)
    
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Total stocks: {len(tickers)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Data saved to: {output_file}")
    print("=" * 60)
    
    return all_data


if __name__ == "__main__":
    main()

