"""Balance dataset across stocks, sectors, and conversation categories."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_INPUT = DATA_DIR / "merged_conversations.jsonl"
OUTPUT_FILE = DATA_DIR / "balanced_conversations.jsonl"
TICKERS_FILE = DATA_DIR / "nifty50_tickers.json"

# Minimum samples per stock/sector/category
MIN_SAMPLES_PER_STOCK = 2
MIN_SAMPLES_PER_SECTOR = 10
MIN_SAMPLES_PER_CATEGORY = 20


def load_jsonl(path: Path) -> List[Dict]:
    """Load JSONL file."""
    if not path.exists():
        return []
    records = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def load_tickers() -> Dict[str, Dict]:
    """Load ticker information."""
    if not TICKERS_FILE.exists():
        return {}
    
    with TICKERS_FILE.open() as f:
        data = json.load(f)
    
    ticker_map = {}
    for stock in data.get("nifty50_stocks", []):
        ticker = stock.get("ticker", "").replace(".NS", "")
        ticker_map[ticker] = {
            "name": stock.get("name"),
            "sector": stock.get("sector", "Unknown"),
            "industry": stock.get("industry", "Unknown"),
        }
    return ticker_map


def extract_metadata(sample: Dict, ticker_map: Dict[str, Dict]) -> Dict[str, str]:
    """Extract metadata from sample."""
    metadata = sample.get("_metadata", {})
    
    stock = metadata.get("stock", "unknown")
    category = metadata.get("category", "unknown")
    sector = metadata.get("sector", "unknown")
    
    # Try to get sector from ticker map
    if stock != "unknown" and stock in ticker_map:
        sector = ticker_map[stock].get("sector", sector)
    
    # Try to extract from conversation text
    text = "\n".join(
        turn.get("value", "") for turn in sample.get("conversations", [])
    ).lower()
    
    # Extract sector from text if not found
    if sector == "unknown":
        sectors = {
            "it": ["it", "technology", "software", "tcs", "infosys", "wipro"],
            "financials": ["bank", "financial", "nbfc", "hdfc", "icici", "sbi"],
            "consumer": ["consumer", "fmcg", "hul", "nestle", "britannia"],
            "energy": ["energy", "oil", "gas", "reliance", "ongc"],
            "automobile": ["auto", "automobile", "maruti", "tata motors"],
            "pharma": ["pharma", "pharmaceutical", "sun pharma", "dr reddy"],
            "metals": ["steel", "metal", "tata steel", "jsw"],
            "chemicals": ["chemical", "pidilite", "ulka"],
        }
        for sec, keywords in sectors.items():
            if any(kw in text for kw in keywords):
                sector = sec
                break
    
    return {
        "stock": stock,
        "category": category,
        "sector": sector,
        "source": sample.get("_source", "unknown"),
    }


def group_samples(samples: List[Dict], ticker_map: Dict[str, Dict]) -> Dict[str, List[Dict]]:
    """Group samples by stock, sector, and category."""
    groups = defaultdict(list)
    
    for sample in samples:
        metadata = extract_metadata(sample, ticker_map)
        stock = metadata["stock"]
        sector = metadata["sector"]
        category = metadata["category"]
        
        # Create group keys
        groups[f"stock:{stock}"].append(sample)
        groups[f"sector:{sector}"].append(sample)
        groups[f"category:{category}"].append(sample)
        groups[f"source:{metadata['source']}"].append(sample)
    
    return groups


def balance_samples(
    samples: List[Dict],
    ticker_map: Dict[str, Dict],
    min_per_stock: int = MIN_SAMPLES_PER_STOCK,
    min_per_sector: int = MIN_SAMPLES_PER_SECTOR,
    min_per_category: int = MIN_SAMPLES_PER_CATEGORY,
) -> Tuple[List[Dict], Dict[str, int]]:
    """Balance dataset across dimensions."""
    print("=" * 60)
    print("Dataset Balancer")
    print("=" * 60)
    print()
    
    # Group samples
    print("Grouping samples...")
    groups = group_samples(samples, ticker_map)
    
    # Calculate statistics
    stock_counts = defaultdict(int)
    sector_counts = defaultdict(int)
    category_counts = defaultdict(int)
    source_counts = defaultdict(int)
    
    for sample in samples:
        metadata = extract_metadata(sample, ticker_map)
        stock_counts[metadata["stock"]] += 1
        sector_counts[metadata["sector"]] += 1
        category_counts[metadata["category"]] += 1
        source_counts[metadata["source"]] += 1
    
    print(f"  Stocks: {len(stock_counts)}")
    print(f"  Sectors: {len(sector_counts)}")
    print(f"  Categories: {len(category_counts)}")
    print(f"  Sources: {len(source_counts)}")
    
    # Identify under-represented groups
    print("\nAnalyzing balance...")
    under_represented = {
        "stocks": [s for s, c in stock_counts.items() if c < min_per_stock],
        "sectors": [s for s, c in sector_counts.items() if c < min_per_sector],
        "categories": [c for c, cnt in category_counts.items() if cnt < min_per_category],
    }
    
    print(f"  Under-represented stocks: {len(under_represented['stocks'])}")
    print(f"  Under-represented sectors: {len(under_represented['sectors'])}")
    print(f"  Under-represented categories: {len(under_represented['categories'])}")
    
    # Strategy: Keep all samples, but prioritize under-represented groups
    # For now, we'll use all samples but track statistics
    # In future, could implement oversampling for under-represented groups
    
    balanced_samples = samples.copy()
    random.shuffle(balanced_samples)
    
    # Calculate final statistics
    final_stats = {
        "total_samples": len(balanced_samples),
        "stocks_covered": len(stock_counts),
        "sectors_covered": len(sector_counts),
        "categories_covered": len(category_counts),
        "stock_distribution": dict(stock_counts),
        "sector_distribution": dict(sector_counts),
        "category_distribution": dict(category_counts),
        "source_distribution": dict(source_counts),
        "under_represented": {
            "stocks": under_represented["stocks"],
            "sectors": under_represented["sectors"],
            "categories": under_represented["categories"],
        },
    }
    
    return balanced_samples, final_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Balance dataset across dimensions")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    parser.add_argument("--min-stock", type=int, default=MIN_SAMPLES_PER_STOCK)
    parser.add_argument("--min-sector", type=int, default=MIN_SAMPLES_PER_SECTOR)
    parser.add_argument("--min-category", type=int, default=MIN_SAMPLES_PER_CATEGORY)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    if not args.input.exists():
        raise FileNotFoundError(
            f"Input file {args.input} not found. Run merge_datasets.py first."
        )
    
    random.seed(args.seed)
    
    # Load data
    print("Loading dataset...")
    samples = load_jsonl(args.input)
    print(f"Loaded {len(samples)} samples")
    
    # Load ticker map
    ticker_map = load_tickers()
    print(f"Loaded {len(ticker_map)} ticker mappings")
    
    # Balance
    balanced_samples, stats = balance_samples(
        samples,
        ticker_map,
        min_per_stock=args.min_stock,
        min_per_sector=args.min_sector,
        min_per_category=args.min_category,
    )
    
    # Save balanced dataset
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for sample in balanced_samples:
            f.write(json.dumps(sample) + "\n")
    
    # Print statistics
    print("\n" + "=" * 60)
    print("Balance Summary")
    print("=" * 60)
    print(f"Total samples: {stats['total_samples']}")
    print(f"Stocks covered: {stats['stocks_covered']}")
    print(f"Sectors covered: {stats['sectors_covered']}")
    print(f"Categories covered: {stats['categories_covered']}")
    print(f"\nTop 5 stocks by count:")
    top_stocks = sorted(stats["stock_distribution"].items(), key=lambda x: x[1], reverse=True)[:5]
    for stock, count in top_stocks:
        print(f"  {stock}: {count}")
    print(f"\nSector distribution:")
    for sector, count in sorted(stats["sector_distribution"].items(), key=lambda x: x[1], reverse=True):
        print(f"  {sector}: {count}")
    print(f"\nCategory distribution:")
    for category, count in sorted(stats["category_distribution"].items(), key=lambda x: x[1], reverse=True):
        print(f"  {category}: {count}")
    print(f"\nSource distribution:")
    for source, count in sorted(stats["source_distribution"].items(), key=lambda x: x[1], reverse=True):
        print(f"  {source}: {count}")
    print(f"\nOutput: {args.output}")
    print("=" * 60)
    
    # Save statistics
    stats_file = args.output.parent / "balance_stats.json"
    with stats_file.open("w") as f:
        json.dump(stats, f, indent=2)
    print(f"Statistics saved to: {stats_file}")


if __name__ == "__main__":
    main()

