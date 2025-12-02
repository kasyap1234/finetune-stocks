"""Generate comprehensive dataset statistics and reports."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

try:
    from transformers import AutoTokenizer
    TOKENIZER_AVAILABLE = True
except ImportError:
    TOKENIZER_AVAILABLE = False

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_INPUT = DATA_DIR / "balanced_conversations.jsonl"
STATS_JSON = DATA_DIR / "dataset_stats.json"
STATS_MD = DATA_DIR / "dataset_report.md"
MODEL_NAME = "unsloth/ERNIE-4.5-21B-A3B-Thinking"
MAX_TOKENS = 4096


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


def get_conversation_text(sample: Dict) -> str:
    """Extract conversation text."""
    if "text" in sample:
        return sample["text"]
    conversations = sample.get("conversations", [])
    return "\n".join(turn.get("value", "") for turn in conversations)


def count_tokens(text: str, tokenizer) -> int:
    """Count tokens in text."""
    if not TOKENIZER_AVAILABLE or tokenizer is None:
        # Rough estimate: 1 token ≈ 0.75 words
        return int(len(text.split()) * 1.33)
    try:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        return len(tokens)
    except Exception:
        return int(len(text.split()) * 1.33)


def extract_metadata(sample: Dict) -> Dict[str, str]:
    """Extract metadata from sample."""
    metadata = sample.get("_metadata", {})
    return {
        "stock": metadata.get("stock", "unknown"),
        "category": metadata.get("category", "unknown"),
        "sector": metadata.get("sector", "unknown"),
        "source": sample.get("_source", "unknown"),
    }


def calculate_statistics(samples: List[Dict]) -> Dict:
    """Calculate comprehensive dataset statistics."""
    print("=" * 60)
    print("Dataset Statistics Generator")
    print("=" * 60)
    print()
    
    print("Loading tokenizer...")
    tokenizer = None
    if TOKENIZER_AVAILABLE:
        try:
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
            print("✓ Tokenizer loaded")
        except Exception as e:
            print(f"Warning: Could not load tokenizer: {e}")
            tokenizer = None
    
    print(f"\nAnalyzing {len(samples)} samples...")
    
    # Initialize counters
    word_counts = []
    token_counts = []
    stock_counter = Counter()
    sector_counter = Counter()
    category_counter = Counter()
    source_counter = Counter()
    samples_within_limit = 0
    samples_exceeding_limit = 0
    
    # Analyze each sample
    for i, sample in enumerate(samples):
        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{len(samples)} samples...")
        
        text = get_conversation_text(sample)
        words = len(text.split())
        tokens = count_tokens(text, tokenizer)
        
        word_counts.append(words)
        token_counts.append(tokens)
        
        if tokens <= MAX_TOKENS:
            samples_within_limit += 1
        else:
            samples_exceeding_limit += 1
        
        metadata = extract_metadata(sample)
        stock_counter[metadata["stock"]] += 1
        sector_counter[metadata["sector"]] += 1
        category_counter[metadata["category"]] += 1
        source_counter[metadata["source"]] += 1
    
    # Calculate statistics
    stats = {
        "volume_metrics": {
            "total_samples": len(samples),
            "total_words": sum(word_counts),
            "total_tokens": sum(token_counts),
            "avg_words": sum(word_counts) / len(word_counts) if word_counts else 0,
            "avg_tokens": sum(token_counts) / len(token_counts) if token_counts else 0,
            "min_words": min(word_counts) if word_counts else 0,
            "max_words": max(word_counts) if word_counts else 0,
            "min_tokens": min(token_counts) if token_counts else 0,
            "max_tokens": max(token_counts) if token_counts else 0,
        },
        "distribution": {
            "by_stock": dict(stock_counter.most_common(20)),
            "by_sector": dict(sector_counter),
            "by_category": dict(category_counter),
            "by_source": dict(source_counter),
        },
        "coverage": {
            "stocks_covered": len(stock_counter),
            "sectors_covered": len(sector_counter),
            "categories_covered": len(category_counter),
            "sources_covered": len(source_counter),
        },
        "training_readiness": {
            "samples_within_token_limit": samples_within_limit,
            "samples_exceeding_token_limit": samples_exceeding_limit,
            "percentage_within_limit": (
                samples_within_limit / len(samples) * 100 if samples else 0
            ),
        },
    }
    
    return stats


def generate_markdown_report(stats: Dict, output_file: Path) -> None:
    """Generate markdown report."""
    with output_file.open("w") as f:
        f.write("# Dataset Statistics Report\n\n")
        
        # Volume Metrics
        f.write("## Volume Metrics\n\n")
        vm = stats["volume_metrics"]
        f.write(f"- **Total Samples**: {vm['total_samples']:,}\n")
        f.write(f"- **Total Words**: {vm['total_words']:,}\n")
        f.write(f"- **Total Tokens**: {vm['total_tokens']:,}\n")
        f.write(f"- **Average Words**: {vm['avg_words']:.1f}\n")
        f.write(f"- **Average Tokens**: {vm['avg_tokens']:.1f}\n")
        f.write(f"- **Word Range**: {vm['min_words']} - {vm['max_words']}\n")
        f.write(f"- **Token Range**: {vm['min_tokens']} - {vm['max_tokens']}\n\n")
        
        # Coverage
        f.write("## Coverage\n\n")
        cov = stats["coverage"]
        f.write(f"- **Stocks Covered**: {cov['stocks_covered']}\n")
        f.write(f"- **Sectors Covered**: {cov['sectors_covered']}\n")
        f.write(f"- **Categories Covered**: {cov['categories_covered']}\n")
        f.write(f"- **Sources Covered**: {cov['sources_covered']}\n\n")
        
        # Distribution
        f.write("## Distribution\n\n")
        dist = stats["distribution"]
        
        f.write("### Top 10 Stocks\n\n")
        for stock, count in list(dist["by_stock"].items())[:10]:
            f.write(f"- {stock}: {count}\n")
        f.write("\n")
        
        f.write("### By Sector\n\n")
        for sector, count in sorted(dist["by_sector"].items(), key=lambda x: x[1], reverse=True):
            f.write(f"- {sector}: {count}\n")
        f.write("\n")
        
        f.write("### By Category\n\n")
        for category, count in sorted(dist["by_category"].items(), key=lambda x: x[1], reverse=True):
            f.write(f"- {category}: {count}\n")
        f.write("\n")
        
        f.write("### By Source\n\n")
        for source, count in sorted(dist["by_source"].items(), key=lambda x: x[1], reverse=True):
            f.write(f"- {source}: {count}\n")
        f.write("\n")
        
        # Training Readiness
        f.write("## Training Readiness\n\n")
        tr = stats["training_readiness"]
        f.write(f"- **Samples Within Token Limit**: {tr['samples_within_token_limit']:,}\n")
        f.write(f"- **Samples Exceeding Token Limit**: {tr['samples_exceeding_token_limit']:,}\n")
        f.write(f"- **Percentage Within Limit**: {tr['percentage_within_limit']:.1f}%\n\n")


def print_summary(stats: Dict) -> None:
    """Print summary to console."""
    print("\n" + "=" * 60)
    print("Statistics Summary")
    print("=" * 60)
    
    vm = stats["volume_metrics"]
    print(f"\nVolume Metrics:")
    print(f"  Total samples: {vm['total_samples']:,}")
    print(f"  Total tokens: {vm['total_tokens']:,}")
    print(f"  Avg tokens per sample: {vm['avg_tokens']:.1f}")
    print(f"  Token range: {vm['min_tokens']} - {vm['max_tokens']}")
    
    cov = stats["coverage"]
    print(f"\nCoverage:")
    print(f"  Stocks: {cov['stocks_covered']}")
    print(f"  Sectors: {cov['sectors_covered']}")
    print(f"  Categories: {cov['categories_covered']}")
    
    tr = stats["training_readiness"]
    print(f"\nTraining Readiness:")
    print(f"  Within token limit: {tr['samples_within_token_limit']:,} ({tr['percentage_within_limit']:.1f}%)")
    print(f"  Exceeding limit: {tr['samples_exceeding_token_limit']:,}")
    
    print("\n" + "=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dataset statistics")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--json-out", type=Path, default=STATS_JSON)
    parser.add_argument("--md-out", type=Path, default=STATS_MD)
    args = parser.parse_args()
    
    if not args.input.exists():
        raise FileNotFoundError(f"Input file {args.input} not found.")
    
    # Load samples
    samples = load_jsonl(args.input)
    if not samples:
        print("No samples found in input file.")
        return
    
    # Calculate statistics
    stats = calculate_statistics(samples)
    
    # Save JSON
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    with args.json_out.open("w") as f:
        json.dump(stats, f, indent=2)
    print(f"\nStatistics JSON saved to: {args.json_out}")
    
    # Generate markdown report
    generate_markdown_report(stats, args.md_out)
    print(f"Markdown report saved to: {args.md_out}")
    
    # Print summary
    print_summary(stats)


if __name__ == "__main__":
    main()

