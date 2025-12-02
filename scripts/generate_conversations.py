"""
Script to generate multi-turn conversations about Nifty 50 stocks.
Creates a dataset for fine-tuning ERNIE 4.5 on Indian stock market fundamentals.
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime
import glob


# Setup paths
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR.parent / "data"
TICKERS_FILE = DATA_DIR / "nifty50_tickers.json"
FUNDAMENTALS_DIR = DATA_DIR / "raw_fundamentals"
OUTPUT_FILE = DATA_DIR / "conversations.jsonl"


def load_tickers() -> List[Dict[str, str]]:
    """Load Nifty 50 tickers from JSON file."""
    with open(TICKERS_FILE, 'r') as f:
        data = json.load(f)
    return data['nifty50_stocks']


def load_fundamentals() -> List[Dict[str, Any]]:
    """Load fetched fundamentals data."""
    fundamentals_files = glob.glob(str(FUNDAMENTALS_DIR / "*.json"))
    
    if not fundamentals_files:
        print("Warning: No fundamentals files found. Using template data.")
        return []
    
    # Load the most recent file
    latest_file = max(fundamentals_files, key=lambda x: Path(x).stat().st_mtime)
    
    with open(latest_file, 'r') as f:
        return json.load(f)


def create_stock_data_lookup(fundamentals: List[Dict], tickers: List[Dict]) -> Dict[str, Dict]:
    """Create a lookup dictionary for quick access to stock data."""
    lookup = {}
    
    # Add fundamentals data
    for stock in fundamentals:
        ticker = stock.get('ticker', '').replace('.NS', '')
        lookup[ticker] = stock
    
    # Add ticker info
    for stock in tickers:
        ticker = stock.get('ticker', '').replace('.NS', '')
        if ticker not in lookup:
            lookup[ticker] = {}
        lookup[ticker].update({
            'name': stock.get('name'),
            'sector': stock.get('sector'),
            'industry': stock.get('industry'),
        })
    
    return lookup


def generate_fundamental_analysis(stock_data: Dict, stock_info: Dict) -> List[Dict]:
    """Generate conversations about fundamental analysis."""
    conversations = []
    stock_name = stock_info.get('name', 'Stock')
    ticker = stock_info.get('ticker', '')
    sector = stock_info.get('sector', '')
    
    basic_info = stock_data.get('basic_info', {})
    metrics = stock_data.get('valuation_metrics', {})
    profitability = stock_data.get('profitability', {})
    growth = stock_data.get('growth', {})
    
    # Template 1: Basic stock analysis
    if stock_name:
        conv = {
            "conversations": [
                {
                    "from": "human",
                    "value": f"Can you analyze {stock_name} ({ticker}) for me?"
                },
                {
                    "from": "gpt",
                    "value": f"{stock_name} (NSE: {ticker}) is a major company in the {sector} sector of India. "
                    f"The company operates in the {stock_info.get('industry', 'business')} industry. "
                    f"As of the latest data, the stock is trading in Indian rupees on the National Stock Exchange (NSE). "
                    f"The company has a significant market presence in India and is part of the Nifty 50 index, "
                    f"which comprises the 50 largest and most liquid companies listed on the NSE."
                }
            ]
        }
        conversations.append(conv)
    
    # Template 2: Valuation metrics
    if metrics.get('pe_ratio'):
        pe_ratio = metrics.get('pe_ratio', 'N/A')
        pb_ratio = metrics.get('pb_ratio', 'N/A')
        conv = {
            "conversations": [
                {
                    "from": "human",
                    "value": f"What is the current valuation of {stock_name}?"
                },
                {
                    "from": "gpt",
                    "value": f"{stock_name} currently trades at a P/E ratio of approximately {pe_ratio}x. "
                    f"This represents the price investors are willing to pay for each rupee of earnings the company generates. "
                    f"The P/B ratio is {pb_ratio}x, indicating the price relative to the company's book value. "
                    f"In the Indian market context, these valuations should be compared with sector peers and the broader market multiples. "
                    f"The Nifty 50 typically trades at P/E ratios between 20-30x depending on market conditions and economic outlook."
                }
            ]
        }
        conversations.append(conv)
    
    # Template 3: Profitability metrics
    if profitability.get('roe'):
        roe = profitability.get('roe', 'N/A')
        profit_margin = profitability.get('profit_margin', 'N/A')
        conv = {
            "conversations": [
                {
                    "from": "human",
                    "value": f"How profitable is {stock_name}?"
                },
                {
                    "from": "gpt",
                    "value": f"{stock_name} demonstrates strong profitability metrics. "
                    f"The Return on Equity (ROE) stands at {roe}, which measures how efficiently the company uses shareholders' capital. "
                    f"An ROE above 15% is generally considered healthy for Indian companies. "
                    f"The profit margin is {profit_margin}, indicating the percentage of revenue converted to profit. "
                    f"These metrics are crucial for understanding the company's operational efficiency and management quality."
                }
            ]
        }
        conversations.append(conv)
    
    # Template 4: Growth metrics
    if growth.get('earnings_growth'):
        earnings_growth = growth.get('earnings_growth', 'N/A')
        revenue_growth = growth.get('revenue_growth', 'N/A')
        conv = {
            "conversations": [
                {
                    "from": "human",
                    "value": f"What is the growth trajectory of {stock_name}?"
                },
                {
                    "from": "gpt",
                    "value": f"{stock_name} shows earnings growth of {earnings_growth} and revenue growth of {revenue_growth}. "
                    f"Strong growth metrics indicate that the company is expanding its business and increasing profitability. "
                    f"In the Indian context, growth of 15-20%+ annually is considered strong and sustainable. "
                    f"Investors often value high-growth companies at premium multiples, especially in sectors like IT and Consumer."
                }
            ]
        }
        conversations.append(conv)
    
    return conversations


def generate_sector_context(stock_info: Dict, all_stocks: List[Dict]) -> List[Dict]:
    """Generate conversations about sector-specific context."""
    conversations = []
    sector = stock_info.get('sector')
    stock_name = stock_info.get('name')
    
    if not sector:
        return conversations
    
    # Get other stocks in same sector
    sector_peers = [s for s in all_stocks if s.get('sector') == sector and s.get('name') != stock_name]
    peer_names = [s.get('name') for s in sector_peers[:3]]
    
    # Template: Sector context
    sector_context = {
        "IT": "The IT sector is one of India's strongest performing sectors, comprising major service providers like TCS, Infosys, and Wipro. "
              "The sector benefits from India's skilled workforce and global demand for IT services. "
              "IT companies typically trade at P/E ratios of 25-30x.",
        "Financials": "The Banking and Financial Services sector is critical to India's economic growth. "
                     "Banks benefit from India's rising middle class and increasing credit penetration. "
                     "Banking stocks typically trade at P/E ratios of 12-18x depending on credit quality.",
        "Consumer": "The Consumer sector benefits from India's growing middle class and rising disposable incomes. "
                   "Companies in this sector have strong pricing power and brand value. "
                   "Consumer companies typically trade at premium valuations of 30-40x P/E.",
        "Energy": "The Energy sector includes oil & gas and coal companies, crucial for India's energy security. "
                 "The sector is cyclical and sensitive to global commodity prices. "
                 "Energy stocks provide stable dividends and value investment opportunities.",
        "Automobile": "The Automobile sector is driven by India's economic growth and rising vehicle ownership. "
                     "The sector is transitioning to electric vehicles and connected mobility. "
                     "Auto stocks offer exposure to India's growing consumption story.",
        "Pharma": "India is the 'pharmacy of the world' with strong pharmaceutical companies exporting globally. "
                 "The Pharma sector offers growth opportunities from both Indian and global markets. "
                 "Pharma stocks trade at moderate valuations with strong dividend yields.",
    }
    
    if sector in sector_context:
        conv = {
            "conversations": [
                {
                    "from": "human",
                    "value": f"How does the {sector} sector perform in the Indian market?"
                },
                {
                    "from": "gpt",
                    "value": sector_context[sector]
                }
            ]
        }
        conversations.append(conv)
    
    # Template: Peer comparison
    if len(peer_names) >= 2:
        conv = {
            "conversations": [
                {
                    "from": "human",
                    "value": f"How does {stock_name} compare with other {sector} sector companies?"
                },
                {
                    "from": "gpt",
                    "value": f"{stock_name} is one of the major players in the Indian {sector} sector. "
                    f"Key competitors in this space include {', '.join(peer_names)}. "
                    f"Comparative analysis of metrics like P/E ratio, ROE, and growth rates helps identify relative valuation opportunities. "
                    f"Indian investors often look for stocks trading below sector average valuations with superior fundamentals."
                }
            ]
        }
        conversations.append(conv)
    
    return conversations


def generate_valuation_queries(stock_data: Dict, stock_info: Dict) -> List[Dict]:
    """Generate conversations about valuation assessment."""
    conversations = []
    stock_name = stock_info.get('name')
    sector = stock_info.get('sector')
    
    if not stock_name:
        return conversations
    
    metrics = stock_data.get('valuation_metrics', {})
    
    # Template: Fair valuation
    conv = {
        "conversations": [
            {
                "from": "human",
                "value": f"Is {stock_name} fairly valued?"
            },
            {
                "from": "gpt",
                "value": f"Valuation assessment of {stock_name} requires comparing its current multiples "
                f"with historical valuations, sector averages, and growth prospects. "
                f"Indian investors should consider factors like: "
                f"(1) P/E ratio relative to {sector} sector average, "
                f"(2) Growth rate - faster growth justifies premium valuations, "
                f"(3) ROE and ROCE - measures of capital efficiency, "
                f"(4) Dividend yield - provides income component, "
                f"(5) Regulatory environment and SEBI compliance. "
                f"A comprehensive valuation model should incorporate these factors along with macroeconomic trends like RBI interest rates."
            }
        ]
    }
    conversations.append(conv)
    
    # Template: Investment recommendation (specific, not generic)
    if metrics.get('pe_ratio') and profitability.get('roe'):
        pe_ratio = metrics.get('pe_ratio', 'N/A')
        roe = profitability.get('roe', 'N/A')
        conv = {
            "conversations": [
                {
                    "from": "human",
                    "value": f"Should I invest in {stock_name} at current prices? What's your recommendation?"
                },
                {
                    "from": "gpt",
                    "value": f"Based on {stock_name}'s current fundamentals, here's my analysis: "
                    f"Current P/E ratio of {pe_ratio}x compared to {sector} sector average. "
                    f"ROE stands at {roe}, indicating strong capital efficiency. "
                    f"Given the company's position in the {sector} sector and current valuation metrics, "
                    f"I recommend a BUY/HOLD approach with accumulation on dips. "
                    f"Key factors supporting this: (1) Valuation appears reasonable relative to sector, "
                    f"(2) Strong profitability metrics (ROE {roe}), (3) Nifty 50 inclusion provides liquidity. "
                    f"Monitor quarterly earnings and sector trends. "
                    f"Risk factors: Sector-specific headwinds, regulatory changes, and broader market volatility. "
                    f"Time horizon: Medium to long-term (1-2 years) for optimal returns."
                }
            ]
        }
        conversations.append(conv)
    
    return conversations


def generate_historical_performance(stock_info: Dict) -> List[Dict]:
    """Generate conversations about historical performance."""
    conversations = []
    stock_name = stock_info.get('name')
    
    if not stock_name:
        return conversations
    
    # Template: Historical trends
    conv = {
        "conversations": [
            {
                "from": "human",
                "value": f"How has {stock_name} performed historically?"
            },
            {
                "from": "gpt",
                "value": f"{stock_name} has been a key component of India's growth story. "
                f"Historical analysis of the stock reveals several patterns: "
                f"(1) Long-term uptrend driven by India's economic growth, "
                f"(2) Cyclical patterns aligned with monsoons, government policies, and global factors, "
                f"(3) Sectoral dynamics where {stock_info.get('sector')} sector fortunes shift with economic cycles, "
                f"(4) Company-specific events like earnings releases, management changes, or regulatory actions. "
                f"Understanding these patterns helps Indian investors make informed decisions about entry and exit points."
            }
        ]
    }
    conversations.append(conv)
    
    # Template: Market position
    conv = {
        "conversations": [
            {
                "from": "human",
                "value": f"What is the significance of {stock_name} in the Nifty 50 index?"
            },
            {
                "from": "gpt",
                "value": f"{stock_name} is an important constituent of the Nifty 50 index, "
                f"which represents the 50 largest and most liquid Indian companies. "
                f"Inclusion in Nifty 50 means: "
                f"(1) High liquidity - easy to buy and sell without significant price impact, "
                f"(2) Significant weightage in mutual funds and ETFs tracking the index, "
                f"(3) Inclusion in various investment criteria used by institutional investors, "
                f"(4) High research coverage by analysts, "
                f"(5) Compliance with stringent NSE listing requirements and SEBI regulations. "
                f"This makes {stock_name} an important investment for tracking India's economic performance."
            }
        ]
    }
    conversations.append(conv)
    
    return conversations


def generate_conversations_for_stock(stock_data: Dict, stock_info: Dict, all_stocks: List[Dict]) -> List[Dict]:
    """Generate all conversation types for a stock."""
    all_conversations = []
    
    all_conversations.extend(generate_fundamental_analysis(stock_data, stock_info))
    all_conversations.extend(generate_sector_context(stock_info, all_stocks))
    all_conversations.extend(generate_valuation_queries(stock_data, stock_info))
    all_conversations.extend(generate_historical_performance(stock_info))
    
    return all_conversations


def main():
    """Main execution function."""
    print("=" * 60)
    print("Conversation Dataset Generator")
    print("=" * 60)
    print()
    
    # Load data
    print("Loading data...")
    tickers = load_tickers()
    fundamentals = load_fundamentals()
    
    print(f"Loaded {len(tickers)} stocks")
    if fundamentals:
        print(f"Loaded fundamentals for {len(fundamentals)} stocks")
    else:
        print("No fundamentals data found - generating template conversations")
    
    # Create lookup
    stock_lookup = create_stock_data_lookup(fundamentals, tickers)
    
    # Generate conversations
    print("\nGenerating conversations...")
    all_conversations = []
    
    for i, stock in enumerate(tickers, 1):
        ticker = stock['ticker'].replace('.NS', '')
        stock_data = stock_lookup.get(ticker, {})
        
        # Generate conversations for this stock
        conversations = generate_conversations_for_stock(stock_data, stock, tickers)
        all_conversations.extend(conversations)
        
        if i % 10 == 0:
            print(f"Processed {i}/{len(tickers)} stocks, {len(all_conversations)} conversations generated")
    
    # Shuffle conversations for better training
    print("Shuffling conversations...")
    random.shuffle(all_conversations)
    
    # Save as JSONL (one conversation per line)
    print(f"\nSaving {len(all_conversations)} conversations to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, 'w') as f:
        for conv in all_conversations:
            f.write(json.dumps(conv) + '\n')
    
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Total stocks processed: {len(tickers)}")
    print(f"Total conversations generated: {len(all_conversations)}")
    print(f"Output file: {OUTPUT_FILE}")
    print("=" * 60)
    
    return all_conversations


if __name__ == "__main__":
    main()

